//! Observe actual BLEND descriptor FAUs and alpha-test order, including
//! complete clobbering of low registers after every export.
use super::*;
use g31_compiler::graphics::{
    clear_target, compile_compat_fragment, copy_target, depth_restore, link_with_broadcast,
    link_with_targets,
};

type Colors = [Option<[f32; 4]>; 8];
fn run(p: &Program, values: &[f32], inputs: [[f32; 4]; 3]) -> (Colors, Option<f32>) {
    let push = p.push(Stage::Fragment, [16, 16], values).unwrap();
    model_outputs(&p.code()[p.fragment_entry()..], &push, inputs)
}

const VS2: &str =
    "#version 330 core\nlayout(location=0) in vec2 p;void main(){gl_Position=vec4(p,0.0,1.0);}";
const UNDEFINED: [[f32; 4]; 3] = [[f32::NAN; 4]; 3];

#[test]
fn locations_reserve_explicit_then_api_then_automatic_and_omit_dead_outputs() {
    let vs = compile_shader(Stage::Vertex, VS2).unwrap();
    let source = "#version 330 core
        out vec4 first;
        out vec4 api;
        layout(location=0) out vec4 explicitZero;
        layout(location=4) out vec4 neverWritten;
        out vec4 last;
        uniform vec4 tint;
        uniform vec4 dead;
        void main(){
            last=tint.abgr;
            api=tint*0.5;
            explicitZero=vec4(0.25);
            first=vec4(0.75);
        }";
    let fs = compile_shader(Stage::Fragment, source).unwrap();
    let p = link_with_targets(
        &vs,
        &fs,
        0,
        &[
            ("api", 2),
            ("explicitZero", 5),
            ("api", 1),
            ("absent", 3),
            ("neverWritten", 7),
        ],
    )
    .unwrap();
    assert_eq!(
        p.targets().collect::<Vec<_>>(),
        [(0, "explicitZero"), (1, "api"), (2, "first"), (3, "last")]
    );
    assert_eq!(p.output_mask(), 15);
    assert_eq!(p.target(), Some("explicitZero"));
    assert_eq!(p.uniforms().len(), 1);
    assert_eq!(p.uniforms()[0].name, "tint");
    assert!(p.uses_uniform(Stage::Fragment, 0));
    assert!(!p.uses_uniform(Stage::Vertex, 0));
    let (out, alpha) = run(&p, &[0.25, 0.5, 0.75, 1.], UNDEFINED);
    assert_eq!(alpha, Some(0.25));
    assert_eq!(
        out[..4],
        [
            Some([0.25; 4]),
            Some([0.125, 0.25, 0.375, 0.5]),
            Some([0.75; 4]),
            Some([1., 0.75, 0.5, 0.25])
        ]
    );
    assert_eq!(out[4..], [None; 4]);
    for bad in [
        vec![("api", 0)],
        vec![("api", 7), ("first", 7)],
        vec![("last", 8)],
        vec![("last", u32::MAX)],
    ] {
        assert!(link_with_targets(&vs, &fs, 0, &bad).is_err());
    }
    assert!(link_with_targets(&vs, &fs, 0, &[("explicitZero", u32::MAX)]).is_ok());
    let conflict = source.replace("out vec4 api;", "layout(location=0) out vec4 api;");
    assert!(link(&vs, &compile_shader(Stage::Fragment, &conflict).unwrap()).is_err());
}

#[test]
fn all_eight_targets_emit_in_one_fragment_across_modern_dialects() {
    for version in ["300 es", "310 es", "320 es", "330 core"] {
        let mut frag = format!("#version {version}\nprecision mediump float;\n");
        let vertex = VS2.replace("330 core", version);
        for i in (0..8).rev() {
            frag += &format!("layout(location={i}) out vec4 c{i};\n");
        }
        frag += "void main(){";
        for i in (0..8).rev() {
            frag += &format!("c{i}=vec4({i}.0);");
        }
        frag += "}";
        let p = pair(&vertex, &frag);
        assert_eq!(p.output_mask(), 255);
        assert_eq!(p.targets().len(), 8);
        let (out, alpha) = run(&p, &[], UNDEFINED);
        assert_eq!(alpha, Some(0.));
        for (i, v) in out.iter().enumerate() {
            assert_eq!(*v, Some([i as f32; 4]));
        }
    }
}

#[test]
fn sparse_outputs_recompute_varyings_and_share_one_clip_decision() {
    let vs = compile_shader(Stage::Vertex, include_str!("../shaders/clip.vert")).unwrap();
    let fs = compile_shader(
        Stage::Fragment,
        "#version 330 core
        in vec4 tint;uniform vec4 color;
        layout(location=6) out vec4 a;
        layout(location=2) out vec4 b;
        layout(location=7) out vec4 c;
        void main(){a=tint*color;b=vec4(0.125);c=tint.bgra;}",
    )
    .unwrap();
    let p = link_with_clip_distances(&vs, &fs, 0xff).unwrap();
    assert_eq!(p.output_mask(), 0xc4);
    assert_eq!(p.interpolator_count(), 3);
    assert_eq!(p.varying(), Some("tint"));
    let args = [0., 0., 0.5, 1., 0.25, 0.5];
    let mut inputs = [[0.5, 0.25, 0.75, 1.], [1.; 4], [1.; 4]];
    let (out, alpha) = run(&p, &args, inputs);
    assert_eq!(alpha, Some(1.));
    assert_eq!(out[2], Some([0.125; 4]));
    assert_eq!(out[6], Some([0.25, 0.25, 0.1875, 0.5]));
    assert_eq!(out[7], Some([0.75, 0.25, 0.5, 1.]));
    assert_eq!(out.iter().flatten().count(), 3);
    inputs[2][3] = -1.;
    assert_eq!(run(&p, &args, inputs).0, [None; 8]);
}

#[test]
fn sampled_mrt_exports_survive_clobbers_and_preserve_color_interpolation() {
    let (vs, _) = colored_sources("300 es");
    let fs = "#version 300 es
        precision highp float;
        uniform vec4 wash; uniform float scale; uniform vec4 dead;
        uniform sampler2D tile;
        in vec2 fragTexCoord;in vec4 fragColor;
        layout(location=0) out vec4 flatColor;
        layout(location=3) out vec4 plain;
        layout(location=5) out vec4 tinted;
        layout(location=7) out vec4 swizzled;
        void main(){
            vec4 t=texture(tile,fragTexCoord);
            flatColor=wash;
            plain=t;
            tinted=t*fragColor*scale;
            swizzled=t.abgr;
        }";
    let p = colored_pair(&vs, fs);
    assert_eq!(p.output_mask(), 0xa9);
    assert_eq!(p.interpolator_count(), 2);
    assert_eq!(p.uniform_words(), 21);
    assert_eq!(p.sampler(), Some("tile"));
    let mut values = vec![0.; 16];
    values.extend([0., 0.5, 1., 0.25, 0.5]);
    let inputs = [[0.25, 0.5, 0., 1.], [0.5, 0.25, 1., 0.5], [0.; 4]];
    let (out, alpha) = run(&p, &values, inputs);
    assert_eq!(alpha, Some(0.25));
    assert_eq!(out[0], Some([0., 0.5, 1., 0.25]));
    assert_eq!(out[3], Some([0.25, 0.5, 0.75, 0.5]));
    assert_eq!(out[5], Some([0.0625, 0.0625, 0.375, 0.125]));
    assert_eq!(out[7], Some([0.5, 0.75, 0.5, 0.25]));
}

#[test]
fn compatibility_frag_data_is_indexed_and_only_desktop_frag_color_broadcasts() {
    for version in [100, 110, 120, 130, 140] {
        let storage = if version >= 130 { "in" } else { "attribute" };
        let vertex = format!(
            "#version {version}\n{storage} vec2 p;void main(){{gl_Position=vec4(p,0.0,1.0);}}"
        );
        let vs = compile_shader(Stage::Vertex, &vertex).unwrap();
        let precision = if version == 100 {
            "precision mediump float;"
        } else {
            ""
        };
        let color =
            format!("#version {version}\n{precision}void main(){{gl_FragColor=vec4(0.5);}}");
        let fs = if version == 100 {
            compile_shader(Stage::Fragment, &color)
        } else {
            compile_compat_fragment(&color)
        }
        .unwrap();
        let p = link_with_broadcast(&vs, &fs, 0, &[], 0x92).unwrap();
        let enabled = if version == 100 { 1 } else { 0x92 };
        assert_eq!(p.output_mask(), enabled);
        assert_eq!(p.broadcast_color(), version != 100);
        let (out, alpha) = run(&p, &[], UNDEFINED);
        assert_eq!(alpha, Some(0.5));
        for (i, color) in out.into_iter().enumerate() {
            assert_eq!(color, (enabled & (1 << i) != 0).then_some([0.5; 4]));
        }
        assert_eq!(
            link_with_broadcast(&vs, &fs, 0, &[], 0)
                .unwrap()
                .output_mask(),
            1
        );
        let data = color.replace(
            "gl_FragColor=vec4(0.5);",
            "gl_FragData[2]=vec4(0.5);gl_FragData[7]=vec4(0.25);",
        );
        assert!(compile_shader(Stage::Fragment, &data).is_err());
        if version == 100 {
            assert!(compile_compat_fragment(&data).is_err());
            continue;
        }
        let fs = compile_compat_fragment(&data).unwrap();
        let p = link_with_broadcast(&vs, &fs, 0, &[], 0xff).unwrap();
        assert_eq!(p.output_mask(), 0x84);
        assert!(!p.broadcast_color());
        assert_eq!(p.targets().len(), 0);
        let (out, alpha) = run(&p, &[], UNDEFINED);
        assert_eq!(alpha, Some(1.));
        assert_eq!(out[2], Some([0.5; 4]));
        assert_eq!(out[7], Some([0.25; 4]));
    }
}

#[test]
fn internal_copy_and_clear_select_exactly_one_target() {
    for i in 0..8 {
        let copy = copy_target(i).unwrap();
        let clear = clear_target(i).unwrap();
        let inputs = [[0.5, 0.25, 0., 1.]; 3];
        let color = [0.75, 0.5, 0.25, 0.125];
        for (p, values, expected) in [
            (&copy, &[][..], [0.5, 0.25, 0.75, 0.5]),
            (&clear, &color[..], color),
        ] {
            assert_eq!(p.output_mask(), 1 << i);
            let (output, alpha) = run(p, values, inputs);
            assert_eq!(alpha, Some(if i == 0 { expected[3] } else { 1. }));
            assert_eq!(output.iter().flatten().count(), 1);
            assert_eq!(output[i as usize], Some(expected));
        }
    }
    assert!(copy_target(8).is_err());
    assert!(clear_target(255).is_err());
    assert_eq!(depth_restore().unwrap().output_mask(), 0);
}

#[test]
fn reject_ambiguous_outputs_bad_indices_duplicate_names_and_truncations() {
    for body in [
        "gl_FragData[8]=vec4(1.0);",
        "gl_FragData[-1]=vec4(1.0);",
        "gl_FragData[idx]=vec4(1.0);",
        "gl_FragData[4294967295]=vec4(1.0);",
        "gl_FragData[1]=1.0;",
        "gl_FragData[2]=vec4(0.0);gl_FragData[2]=vec4(1.0);",
        "gl_FragColor=vec4(0.0);gl_FragData[0]=vec4(1.0);",
        "gl_Position=vec4(1.0);",
        "gl_FragColor=ftransform();",
    ] {
        let source = format!("#version 120\nvoid main(){{{body}}}");
        assert!(compile_compat_fragment(&source).is_err(), "{body}");
    }
    for decl in [
        "layout(location=8) out vec4 x;",
        "out vec3 x;",
        "out vec4 x;uniform vec4 x;",
        "out vec4 x;out vec4 x;",
    ] {
        let source = format!("#version 330 core\n{decl}void main(){{x=vec4(1.0);}}");
        assert!(compile_shader(Stage::Fragment, &source).is_err());
    }
    let comp = "#version 120\nvoid main(){gl_FragData[7]=vec4(1.0);}";
    for (i, _) in comp.char_indices() {
        assert!(compile_compat_fragment(&comp[..i]).is_err());
    }
    let core = "#version 330 core\nvoid main(){gl_FragData[1]=vec4(1.0);}";
    assert!(compile_compat_fragment(core).is_err());
}

#[test]
fn es_multiple_locations_must_be_explicit_even_for_unused_declarations() {
    for version in [300, 310, 320] {
        let valid = format!(
            "#version {version} es\nprecision highp float;\nlayout(location=3) out vec4 a;\nlayout(location=7) out vec4 b;void main(){{a=vec4(0.5);}}"
        );
        assert!(compile_shader(Stage::Fragment, &valid).is_ok());
        for replacement in ["", "layout(location=3) "] {
            let invalid = valid.replace("layout(location=7) ", replacement);
            assert_eq!(
                compile_shader(Stage::Fragment, &invalid).unwrap_err().line,
                4
            );
        }
        let single = valid
            .replace("layout(location=7) out vec4 b;", "")
            .replace("layout(location=3) ", "");
        assert!(compile_shader(Stage::Fragment, &single).is_ok());
    }
}
