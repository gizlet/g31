//! Interpret linked fragment clauses, including their physical source
//! selectors. A discard must suppress every export and preserve the
//! ordinary alpha value of the surviving fragments.
use super::*;

fn run(p: &Program, values: &[f32], input: [[f32; 4]; 3]) -> ([Option<[f32; 4]>; 8], Option<f32>) {
    let push = p.push(Stage::Fragment, [16; 2], values).unwrap();
    model_outputs(&p.code()[p.fragment_entry()..], &push, input)
}

fn instructions(p: &Program, opcode: u32, mask: u32) -> usize {
    let fs = &p.code()[p.fragment_entry()..];
    fs[..fs.len() - 112]
        .as_chunks::<16>()
        .0
        .iter()
        .filter(|clause| {
            let raw = u128::from_le_bytes(**clause);
            let add = ((raw >> 66) & 0x1ffff) | ((raw & 7) << 17);
            add as u32 & mask == opcode
        })
        .count()
}

#[test]
fn ordered_comparison_uses_inputs_live_only_in_the_condition() {
    for version in [
        "100", "110", "120", "140", "300 es", "310 es", "320 es", "330 core",
    ] {
        let legacy = matches!(version, "100" | "110" | "120");
        let precision = if version == "100" || version.ends_with("es") {
            "precision highp float;"
        } else {
            ""
        };
        let (attr, out, input, color, name) = if legacy {
            ("attribute", "varying", "varying", "", "gl_FragColor")
        } else {
            ("in", "out", "in", "out vec4 result;", "result")
        };
        let v = format!(
            "#version {version}\n{precision}{attr} vec2 pos;{out} vec4 tint;void main(){{tint=vec4(pos,0.0,1.0);gl_Position=vec4(pos,0.0,1.0);}}"
        );
        let f = format!(
            "#version {version}\n{precision}{input} vec4 tint;uniform float cutoff;{color}void main(){{if(tint.a<cutoff) discard;{name}=vec4(0.25,0.5,1.0,0.0);}}"
        );
        let p = pair(&v, &f);
        assert!(p.may_discard());
        assert_eq!(p.clip_distance_mask(), 0);
        assert_eq!(p.interpolator_count(), 1);
        assert_eq!(p.uniform_words(), 1);
        assert_eq!(p.uniforms()[0].name, "cutoff");
        assert!(p.uses_uniform(Stage::Fragment, 0));
        assert!(!p.uses_uniform(Stage::Vertex, 0));
        assert_eq!(instructions(&p, 0xc8c80, 0xfffc0), 1);
        for (alpha, cutoff, kill) in [
            (0.25, 0.5, true),
            (0.5, 0.5, false),
            (0.5, 0.25, false),
            (-0.0, 0.0, false),
            (0.0, -0.0, false),
            (f32::NAN, 0.5, false),
            (0.5, f32::NAN, false),
            (f32::NEG_INFINITY, 0.5, true),
            (f32::INFINITY, f32::INFINITY, false),
            (f32::from_bits(0x3eff_ffff), 0.5, true),
        ] {
            let (out, coverage) = run(&p, &[cutoff], [[1., 1., 1., alpha]; 3]);
            assert_eq!(out[0], (!kill).then_some([0.25, 0.5, 1., 0.]));
            assert_eq!(coverage, (!kill).then_some(0.));
        }
    }
}

#[test]
fn condition_and_first_color_share_one_texture_load_and_keep_block_inputs() {
    let v = compile_shader(Stage::Vertex, include_str!("../shaders/sampled.vert")).unwrap();
    for color in ["sampled", "vec4(1.0)"] {
        let source = format!(
            "#version 300 es
        precision highp float;
        in vec2 uv;uniform highp sampler2D tex;
        layout(std140) uniform Threshold {{vec4 dead;float cutoff;}} q;
        out vec4 result;
        void main(){{vec4 sampled=texture(tex,uv);if(sampled.a<q.cutoff)discard;result={color};}}"
        );
        let f = compile_sampled_fragment(&source).unwrap();
        let p = link(&v, &f).unwrap();
        assert_eq!(p.sampler(), Some("tex"));
        assert_eq!(p.blocks().words.len(), 1);
        assert_eq!(p.blocks().words[0].offset, 16);
        assert_eq!(instructions(&p, 0x58008, 0xfffff), 1);
        let input = [[0.25, 0.125, 0., 1.]; 3];
        assert_eq!(run(&p, &[0.75], input), ([None; 8], None));
        let kept = if color == "sampled" {
            [0.25, 0.125, 0.75, 0.5]
        } else {
            [1.; 4]
        };
        let (out, coverage) = run(&p, &[0.5], input);
        assert_eq!(out[0], Some(kept));
        assert_eq!(coverage, Some(kept[3]));
    }
}

#[test]
fn geometric_clipping_removes_only_the_clip_prefix_before_sparse_exports() {
    let vs = compile_shader(Stage::Vertex, include_str!("../shaders/clip.vert")).unwrap();
    let fs = compile_shader(
        Stage::Fragment,
        "#version 330 core
        in vec4 tint;uniform float cutoff;
        layout(location=2) out vec4 a;layout(location=6) out vec4 b;
        void main(){if(tint.a<cutoff)discard; a=tint; b=tint.bgra;}",
    )
    .unwrap();
    let p = link_with_clip_distances(&vs, &fs, 255).unwrap();
    let polygon = p.polygon().unwrap();
    assert!(!polygon.capture().may_discard());
    let expanded = polygon.raster();
    assert_eq!(expanded.clip_distance_mask(), 0);
    let color = [0.125, 0.25, 0.75, 0.5];
    for q in [&p, expanded] {
        assert!(q.may_discard());
        assert_eq!(
            instructions(q, 0xc8c80, 0xfffc0),
            1 + q.clip_distance_mask().count_ones() as usize
        );
        let kept = [color, [1.; 4], [1.; 4]];
        assert_eq!(run(q, &[0., 0., 0.75], kept), ([None; 8], None));
        let (colors, coverage) = run(q, &[0., 0., 0.25], kept);
        assert_eq!(coverage, Some(1.));
        assert_eq!(colors[2], Some(color));
        assert_eq!(colors[6], Some([0.75, 0.25, 0.125, 0.5]));
        let negative = [color, [1.; 4], [-1.; 4]];
        assert_eq!(
            run(q, &[0., 0., 0.25], negative).0[2].is_some(),
            q.polygon_input()
        );
    }
}

#[test]
fn discard_suppresses_both_sources_before_the_only_alpha_test() {
    let p = pair(
        "#version 330 core
        in vec2 p;out vec4 tint;
        void main(){tint=vec4(p,0.0,1.0);gl_Position=vec4(p,0.0,1.0);}",
        "#version 330 core
        in vec4 tint;uniform float cutoff;
        layout(index=1,location=0) out vec4 factor;layout(index=0,location=0) out vec4 base;
        void main(){if(tint.a*0.5<cutoff+0.125)discard;base=tint;factor=tint.abgr;}",
    );
    assert!(p.dual_source());
    assert_eq!(instructions(&p, 0xc8f41, 0xfffff), 1);
    for (threshold, keep) in [(0.125, true), (0.25, false)] {
        let color = [0.125, 0.25, 0.75, 0.5];
        let push = p.push(Stage::Fragment, [16; 2], &[threshold]).unwrap();
        let mut secondary = None;
        let (out, coverage) = model_exports(
            &p.code()[p.fragment_entry()..],
            &push,
            [color],
            |slot, v| {
                assert_eq!(slot, 0);
                assert!(secondary.replace(v).is_none());
            },
        );
        assert_eq!(out[0], keep.then_some(color));
        assert_eq!(secondary, keep.then_some([0.5, 0.75, 0.25, 0.125]));
        assert_eq!(coverage, keep.then_some(0.5));
    }
}

#[test]
fn computed_texture_alpha_and_the_second_interpolant_survive_a_reversed_test() {
    let (vs, _) = colored_sources("330");
    let p = colored_pair(
        &vs,
        "#version 330 core
        in vec2 fragTexCoord; in vec4 fragColor;
        uniform sampler2D source;
        uniform float cutoff;
        out vec4 base;
        layout(location=0,index=1) out vec4 factor;
        void main(){
            vec4 t=texture(source,fragTexCoord);
            float alpha=t.a*fragColor.a;
            if(cutoff>alpha){discard;}
            base=fragColor*t;
            factor=t.bgra*fragColor.abgr;
        }",
    );
    assert_eq!(instructions(&p, 0x58008, 0xfffff), 1);
    assert_eq!(p.interpolator_count(), 2);
    let input = [[0.25, 0.5, 0., 1.], [0.5, 0.25, 1., 0.5], [0.; 4]];
    for (cutoff, keep) in [(0.25, true), (0.5, false)] {
        let mut values = vec![0.; p.uniform_words()];
        let slot = p.uniforms().iter().find(|u| u.name == "cutoff").unwrap();
        values[slot.word as usize] = cutoff;
        let push = p.push(Stage::Fragment, [8; 2], &values).unwrap();
        let mut secondary = None;
        let (out, alpha) = model_exports(&p.code()[p.fragment_entry()..], &push, input, |_, v| {
            assert!(secondary.replace(v).is_none());
        });
        assert_eq!(out[0], keep.then_some([0.125, 0.125, 0.75, 0.25]));
        assert_eq!(secondary, keep.then_some([0.375, 0.5, 0.0625, 0.25]));
        assert_eq!(alpha, keep.then_some(0.25));
    }
}

#[test]
fn point_coord_used_only_to_discard_does_not_allocate_a_varying() {
    let p = pair(
        "#version 330 core\nin vec2 p;void main(){gl_Position=vec4(p,0.0,1.0);}",
        "#version 330 core\nuniform float cutoff;out vec4 result;
         void main(){if(gl_PointCoord.y<cutoff)discard;result=vec4(0.125);}",
    );
    assert_eq!(p.interpolator_count(), 0);
    assert!(p.reads_point_coord());
    let input = [[0.; 4]; 3];
    assert_eq!(run(&p, &[0.75], input).0[0], Some([0.125; 4]));
    assert_eq!(run(&p, &[1.], input), ([None; 8], None));
}

#[test]
fn discard_selectors_represent_both_orders_and_repeated_registers() {
    use g31_bifrost::isa::{
        DiscardComparison::*,
        GraphicsOp::{AlphaTest, Blend, Discard},
    };
    for (cmp, opcode) in [
        (Equal, 0xc8c00),
        (NotEqual, 0xc8c40),
        (Less, 0xc8c80),
        (LessEqual, 0xc8cc0),
    ] {
        // The decoder reads physical selectors and checks the no-write mode.
        for a in 0..16 {
            for b in 0..16 {
                let clause =
                    u128::from_le_bytes(Discard(cmp, a, b).encode(Some(AlphaTest)).unwrap());
                let add = ((clause >> 66) & 0x1ffff) | ((clause & 7) << 17);
                assert_eq!(add & !63, opcode);
                assert_eq!(clause >> 83, (3 << 11) | (1 << 16) | (1 << 30) | (13 << 40));
                let ports = [(clause >> 28) & 31, (clause >> 33) & 63];
                assert_eq!(ports[(add & 7) as usize], u128::from(a));
                assert_eq!(ports[((add >> 3) & 7) as usize], u128::from(b));
                let mode = (clause >> 39) & 15;
                if a == b {
                    assert_eq!((mode, ports[1]), (0, 32));
                } else {
                    assert_eq!(mode, 8);
                    assert!(ports[0] < ports[1]);
                }
            }
        }
        for op in [Discard(cmp, 16, 0), Discard(cmp, 1, 16)] {
            assert!(op.encode(Some(Blend)).is_err());
        }
        assert!(Discard(cmp, 0, 1).encode(None).is_err());
    }
}

#[test]
fn direct_texture_discard_matches_staging_and_leaves_alpha_unchanged() {
    let vs = compile_shader(Stage::Vertex, include_str!("../shaders/sampled.vert")).unwrap();
    for (cmp, clauses) in [
        ("t.a<cutoff", 6),
        ("cutoff<t.r", 6),
        ("t.g<t.r", 5),
        ("t.b<t.b", 5),
        ("t.r<0.25", 6),
        ("0.25<0.5", 7),
    ] {
        let source = format!(
            "#version 300 es
          precision highp float;
          in vec2 uv; uniform highp sampler2D tex; uniform float cutoff;
          out vec4 c;
          void main(){{vec4 t=texture(tex,uv);if({cmp})discard;c=t;}}"
        );
        let mut fs = compile_sampled_fragment(&source).unwrap();
        let direct = link(&vs, &fs).unwrap();
        fs.require_staged_discard();
        let staged = link(&vs, &fs).unwrap();
        let size = |p: &Program| (p.code().len() - p.fragment_entry() - 112) / 16;
        assert_eq!((size(&direct), size(&staged)), (clauses, 15), "{cmp}");
        assert_eq!(direct.uniforms(), staged.uniforms());
        assert_eq!(direct.output_mask(), staged.output_mask());
        assert_eq!(direct.sampler(), staged.sampler());
        for p in [&direct, &staged] {
            assert!(p.may_discard());
            assert_eq!(instructions(p, 0x58008, 0xfffff), 1);
            assert_eq!(instructions(p, 0xc8f41, 0xfffff), 1);
        }
        for cutoff in [-0., 0., 0.25, 0.5, 0.75, 1., f32::NAN] {
            let values = vec![cutoff; direct.uniform_words()];
            assert_eq!(
                direct.push(Stage::Fragment, [16; 2], &values).unwrap(),
                staged.push(Stage::Fragment, [16; 2], &values).unwrap()
            );
            for red in [0., 0.125, 0.25, 0.5, 0.75, 1.] {
                let input = [[red, 1. - red, 0., 1.]; 3];
                assert_eq!(
                    run(&direct, &values, input),
                    run(&staged, &values, input),
                    "{cmp}"
                );
            }
        }
    }
}

#[test]
fn computed_operands_transformed_texels_and_multiple_exports_keep_original_staging() {
    let vs = compile_shader(Stage::Vertex, include_str!("../shaders/sampled.vert")).unwrap();
    for (target, body) in [
        ("out vec4 c;", "if(t.a*0.5<cutoff)discard;c=t;"),
        ("out vec4 c;", "if(t.g<cutoff)discard;c=t.agbr;"),
        (
            "layout(location=3) out vec4 c;",
            "if(t.b<cutoff)discard;c=t;",
        ),
        (
            "layout(location=0) out vec4 c; layout(location=2) out vec4 d;",
            "if(t.r<cutoff)discard;c=t;d=t.bgra;",
        ),
    ] {
        let source = format!(
            "#version 300 es
          precision highp float;
          in vec2 uv; uniform highp sampler2D tex; uniform float cutoff;{target}
          void main(){{vec4 t=texture(tex,uv);{body}}}"
        );
        let mut fs = compile_sampled_fragment(&source).unwrap();
        let a = link(&vs, &fs).unwrap();
        fs.require_staged_discard();
        let b = link(&vs, &fs).unwrap();
        assert_eq!(a.code(), b.code(), "{body}");
    }
}

#[test]
fn six_float_relations_compare_source_values_before_coverage() {
    let vertex = "#version 330 core
        in vec2 p;out vec4 tint;
        void main(){tint=vec4(p,0.0,1.0);gl_Position=vec4(p,0.0,1.0);}";
    let values = [
        -0.0,
        0.0,
        0.5f32.next_down(),
        0.5,
        0.5f32.next_up(),
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::NAN,
    ];
    for cmp in ["<", "<=", ">", ">=", "==", "!="] {
        let f = format!(
            "#version 330 core
            in vec4 tint;uniform float cut;out vec4 rgba;
            void main(){{ if (tint.a {cmp} cut) {{discard;}} rgba=vec4(0.25); }}"
        );
        let p = pair(vertex, &f);
        for x in values {
            for y in values {
                let kill = match cmp {
                    "<" => x < y,
                    "<=" => x <= y,
                    ">" => x > y,
                    ">=" => x >= y,
                    "==" => x == y,
                    "!=" => x != y,
                    _ => unreachable!(),
                };
                let (colors, coverage) = run(&p, &[y], [[1.0, 0.0, 0.0, x]; 3]);
                assert_eq!(colors[0], (!kill).then_some([0.25; 4]), "{x:?} {cmp} {y:?}");
                assert_eq!(coverage, (!kill).then_some(0.25));
            }
        }
    }
}

#[test]
fn discard_statements_share_one_sample_and_keep_all_uniforms_live() {
    let vertex = compile_shader(Stage::Vertex, include_str!("../shaders/sampled.vert")).unwrap();
    let f = "#version 300 es
        precision highp float;
        uniform highp sampler2D s;in vec2 uv;
        uniform float lo; uniform float hi; uniform float cutoff;
        out vec4 c;
        void main(){
            vec4 t=texture(s,uv);
            if(t.r<lo || t.r>=hi) discard;
            c=t;
            if(cutoff!=t.a) {discard;}
        }";
    let fs = compile_sampled_fragment(f).unwrap();
    let p = link(&vertex, &fs).unwrap();
    assert_eq!(p.uniform_words(), 3);
    assert_eq!(instructions(&p, 0x58008, 0xfffff), 1);
    assert_eq!(instructions(&p, 0xc8c00, 0xfff00), 3);
    assert_eq!(instructions(&p, 0xc8f41, 0xfffff), 1);
    for red in [0., 0.25, 0.5, 0.75, 1.] {
        for alpha in [0.5, 0.49] {
            let (colors, coverage) = run(&p, &[0.25, 0.75, alpha], [[red, 0.125, 1., 1.]; 3]);
            let keep = (0.25..0.75).contains(&red) && alpha == 0.5;
            assert_eq!(colors[0], keep.then_some([red, 0.125, 0.75, 0.5]));
            assert_eq!(coverage, keep.then_some(0.5));
        }
    }
}

#[test]
fn one_texture_result_feeds_all_native_comparisons_without_losing_alpha() {
    let v = compile_shader(Stage::Vertex, include_str!("../shaders/sampled.vert")).unwrap();
    for cmp in ["<", "<=", ">", ">=", "==", "!="] {
        let source = format!(
            "#version 300 es
            precision highp float;
            uniform highp sampler2D s; in vec2 uv;
            uniform float cutoff; out vec4 c;
            void main(){{vec4 q=texture(s,uv); if(q.a{cmp}cutoff) discard;c=q;}}"
        );
        let mut fs = compile_sampled_fragment(&source).unwrap();
        let direct = link(&v, &fs).unwrap();
        fs.require_staged_discard();
        let staged = link(&v, &fs).unwrap();
        assert_eq!(direct.uniforms(), staged.uniforms());
        assert_eq!(instructions(&direct, 0x58008, 0xfffff), 1);
        for threshold in [0.5f32.next_down(), 0.5, 0.5f32.next_up(), f32::NAN] {
            let input = [[0.75, 0.25, 0., 0.]; 3];
            let kill = match cmp {
                "<" => 0.5 < threshold,
                "<=" => 0.5 <= threshold,
                ">" => 0.5 > threshold,
                ">=" => 0.5 >= threshold,
                "==" => 0.5 == threshold,
                "!=" => 0.5 != threshold,
                _ => unreachable!(),
            };
            for p in [&direct, &staged] {
                let (colors, coverage) = run(p, &[threshold], input);
                assert_eq!(colors[0], (!kill).then_some([0.75, 0.25, 0.75, 0.5]));
                assert_eq!(coverage, (!kill).then_some(0.5));
            }
        }
    }
}

#[test]
fn grouped_comparisons_preserve_arithmetic_and_reject_invalid_blocks() {
    let v = compile_shader(Stage::Vertex, include_str!("../shaders/sampled.vert")).unwrap();
    let code = |condition: &str| {
        format!(
            "#version 300 es
        precision highp float;uniform highp sampler2D tex;
        in vec2 uv;out vec4 c;
        void main(){{vec4 t=texture(tex,uv);{condition}c=t;}}"
        )
    };
    for (test, kill) in [
        ("discard;", true),
        ("if(true){discard;}", true),
        ("if((false)) discard;", false),
        ("if ((t.a) < (0.25) || ((t.b > 0.25))) discard;", true),
        ("if (((t.a*2.0)==(1.0))||false) {discard;}", true),
        ("if ((t.r < 0.25 || t.b < 0.25) || false) discard;", false),
        ("if (false || (t.g < 0.5))discard;", true),
    ] {
        let f = code(test);
        let s = compile_sampled_fragment(&f).unwrap();
        let p = link(&v, &s).unwrap();
        let (colors, coverage) = run(&p, &[], [[0.25, 0.1, 0., 1.]; 3]);
        assert_eq!(coverage, (!kill).then_some(0.5), "{test}");
        assert_eq!(colors[0], (!kill).then_some([0.25, 0.1, 0.75, 0.5]));
    }
    for bad in [
        "if(true||) discard;",
        "if(false && true) discard;",
        "if(t.a<0.5||t) discard;",
        "if(t.a<0.5){c=t;discard;}",
        "if(t.a<0.5)discard;else discard;",
        "discard(t.a);",
        "if(t.a)discard;",
    ] {
        assert!(compile_sampled_fragment(&code(bad)).is_err(), "{bad}");
    }
    let too_deep = format!("if({}false{})discard;", "(".repeat(128), ")".repeat(128));
    assert!(compile_sampled_fragment(&code(&too_deep)).is_err());
}

#[test]
fn coverage_only_fragments_end_with_opaque_atest_and_no_blend() {
    for (version, precision, attr) in [
        ("100", "precision highp float;", "attribute"),
        ("120", "", "attribute"),
        ("140", "", "in"),
        ("330 core", "", "in"),
        ("320 es", "precision highp float;", "in"),
    ] {
        let header = format!("#version {version}\n{precision}");
        let vs = format!("{header}{attr} vec2 pos;void main(){{gl_Position=vec4(pos,0.0,1.0);}}");
        let fs = |body: &str| format!("{header}void main(){{{body}}}");
        assert!(compile_shader(Stage::Fragment, &fs("")).is_err());
        for (body, keep) in [
            ("discard;", false),
            ("if(0.5<1.0) discard;", false),
            ("if(0.5>1.0) discard;", true),
            ("if((false)) {discard;}", true),
        ] {
            let p = pair(&vs, &fs(body));
            for shader in [&p, p.polygon().unwrap().raster()] {
                assert!(shader.may_discard());
                assert_eq!(shader.output_mask(), 0);
                assert_eq!(shader.targets().len(), 0);
                assert_eq!(shader.target(), None);
                assert!(!shader.dual_source());
                assert_eq!(instructions(shader, 0xca960, 0xfffff), 0);
                assert_eq!(instructions(shader, 0xc8f41, 0xfffff), 1);
                let code = shader.code();
                let end = code.len() - 112;
                let last = u128::from_le_bytes(code[end - 16..end].try_into().unwrap());
                assert_eq!(last >> 83, (13 << 35) | (60 << 18));
                assert_eq!(
                    run(shader, &[], [[0.; 4]; 3]),
                    ([None; 8], keep.then_some(1.0))
                );
            }
        }
    }
}

#[test]
fn coverage_only_sampler_and_cutoff_survive_with_an_unwritten_declared_output() {
    let vs = compile_shader(Stage::Vertex, include_str!("../shaders/sampled.vert")).unwrap();
    let fs = compile_sampled_fragment(
        "#version 300 es
        precision highp float; in vec2 uv; uniform sampler2D tex; uniform float cutoff;
        out vec4 untouched; void main(){if(texture(tex,uv).a<cutoff)discard;}",
    )
    .unwrap();
    let p = link(&vs, &fs).unwrap();
    assert_eq!(p.output_mask(), 0);
    assert_eq!(p.indexed_targets().len(), 0);
    assert_eq!(p.sampler(), Some("tex"));
    assert_eq!(p.uniforms()[0].name, "cutoff");
    for shader in [&p, p.polygon().unwrap().raster()] {
        assert_eq!(instructions(shader, 0x58008, 0xfffff), 1);
        for cutoff in [0.5, 0.75] {
            assert_eq!(
                run(shader, &[cutoff], [[0.; 4]; 3]),
                ([None; 8], (cutoff == 0.5).then_some(1.0))
            );
        }
    }
}
#[test]
fn occlusion_fixture_links_the_same_coverage_inputs_in_every_profile() {
    let fixture = include_str!("../../../egl/tests/occlusion.c");
    let source = |stage: &str| {
        let (_, body) = fixture
            .split_once(&format!("const char *{stage}[] = {{version,"))
            .unwrap();
        body.split_once("\"};")
            .unwrap()
            .0
            .split('"')
            .skip(1)
            .step_by(2)
            .collect::<String>()
    };
    for version in ["140", "320 es", "330 core"] {
        let precision = if version == "320 es" {
            "precision highp float;"
        } else {
            ""
        };
        let prefix = format!("#version {version}\n{precision}");
        let p = pair(
            &format!("{prefix}{}", source("vs")),
            &format!("{prefix}{}", source("fs")),
        );
        assert!(p.may_discard());
        assert_eq!(p.interpolator_count(), 1);
        assert_eq!(p.uniform_words(), 5);
        assert_eq!(instructions(&p, 0xc8c80, 0xfffc0), 1);
    }
}
