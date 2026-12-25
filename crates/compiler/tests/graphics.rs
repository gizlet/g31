use g31_compiler::graphics::{
    Language, Program, Stage, compile_sampled_fragment, compile_shader, compile_uv_vertex, link,
    link_with_clip_distances,
};

#[path = "graphics/blocks.rs"]
mod blocks;
#[path = "graphics/discard.rs"]
mod discard;
#[path = "graphics/draw.rs"]
mod draw;
#[path = "graphics/dynamic.rs"]
mod dynamic;
#[path = "graphics/feedback.rs"]
mod feedback;
#[path = "graphics/generated.rs"]
mod generated;
#[path = "graphics/instance.rs"]
mod instance;
#[path = "graphics/keywords.rs"]
mod keywords;
#[path = "graphics/loops.rs"]
mod loops;
#[path = "graphics/math.rs"]
mod math;
#[path = "graphics/mrt.rs"]
mod mrt;
#[path = "graphics/points.rs"]
mod points;
#[path = "graphics/polygon.rs"]
mod polygon;
#[path = "graphics/samples.rs"]
mod samples;
#[path = "graphics/tint.rs"]
mod tint;

const VS: &str = include_str!("shaders/gradient.vert");
const FS: &str = include_str!("shaders/gradient.frag");
const DVS: &str = include_str!("shaders/flat.vert");
const DFS: &str = include_str!("shaders/flat.frag");

fn pair(v: &str, f: &str) -> Program {
    let vertex = compile_shader(Stage::Vertex, v).unwrap();
    let fragment = compile_shader(Stage::Fragment, f).unwrap();
    link(&vertex, &fragment).unwrap()
}

#[path = "graphics/clauses.rs"]
mod clauses;
use clauses::{model, model_all, model_exports, model_outputs};

#[test]
fn literal_operands_execute_with_every_push_word_occupied() {
    use g31_bifrost::isa::{Alu::*, GraphicsOp::*};
    let mut seed = 1u32;
    let mut value = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        f32::from_bits((seed & 0x807f_ffff) | 0x3f00_0000)
    };
    let mut push = [0xdeaf_beef; 64];
    for _ in 0..2048 {
        let [x, a, b, c, d] = std::array::from_fn(|_| value());
        push[63] = x.to_bits();
        let ops = [
            Push { dst: 0, word: 63 },
            Literal {
                dst: 1,
                bits: a.to_bits(),
            },
            ArithmeticLiteral {
                dst: 2,
                op: FSub(8, 1),
                src: 8,
                bits: b.to_bits(),
            },
            ArithmeticLiteral {
                dst: 3,
                op: Fma(0, 7, 2),
                src: 7,
                bits: c.to_bits(),
            },
            FmaLiterals {
                dst: 0,
                src: 3,
                mul: d.to_bits(),
                add: a.to_bits(),
            },
            AlphaTest,
            Blend,
        ];
        let mut code = Vec::new();
        for (i, &op) in ops.iter().enumerate() {
            let next = ops.get(i + 1).copied();
            if op.is_extended() {
                code.extend(op.encode_extended(next).unwrap());
            } else {
                code.extend(op.encode(next).unwrap());
            }
        }
        code.extend([0; 112]);
        let z = x.mul_add(c, b - a);
        let expected = [z.mul_add(d, a), a, b - a, z];
        let actual = model(&code, &push, [f32::NAN; 4])[0].unwrap();
        assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
    }
}

#[test]
fn es_link_executes_stage_expressions() {
    let p = pair(VS, FS);
    assert_eq!(
        (p.attribute(), p.varying(), p.target()),
        ("position", Some("tint"), Some("color"))
    );
    assert_eq!(p.uniform_words(), 6);
    assert_eq!(p.uniforms()[1].name, "gain");
    assert_eq!(p.uniforms()[1].word, 2);
    let args = [0.5, 1., 1., 0.5, 0.5, 1.];
    let (vertex, fragment) = p.code().split_at(p.fragment_entry());
    let values = model(
        vertex,
        &p.push(Stage::Vertex, [64, 32], &args).unwrap(),
        [0.5, -0.5, 0., 1.],
    );
    assert_eq!(values[0], Some([40., 8., 0.5, 1.]));
    assert_eq!(values[1], Some([0.75, 0.25, 0.25, 1.]));
    let result = model(
        fragment,
        &p.push(Stage::Fragment, [64, 32], &args).unwrap(),
        values[1].unwrap(),
    );
    assert_eq!(result, [Some([0.25, 0.125, 0.375, 1.]), None]);
}

#[test]
fn desktop_typed_reflection_and_new_draw_push_data() {
    let p = pair(DVS, DFS);
    assert_eq!(
        (p.attribute(), p.varying(), p.target()),
        ("pos", None, Some("target"))
    );
    let args = [0.25, -0.25, 1., 0.5, 0.25, 1.];
    let (vs, fs) = p.code().split_at(p.fragment_entry());
    let input = [0.5, -0.5, 0., 1.];
    assert_eq!(
        model(vs, &p.push(Stage::Vertex, [32, 64], &args).unwrap(), input)[0],
        Some([28., 8., 0.5, 1.])
    );
    assert_eq!(
        model(
            fs,
            &p.push(Stage::Fragment, [32, 64], &args).unwrap(),
            input
        )[0],
        Some([0.5, 0.25, 0.125, 1.])
    );
    assert_eq!(
        model(
            fs,
            &p.push(Stage::Fragment, [32, 64], &[0.; 6]).unwrap(),
            input
        )[0],
        Some([0.; 4])
    );
    assert!(p.push(Stage::Vertex, [0, 64], &args).is_err());
    assert!(p.push(Stage::Vertex, [32, 64], &[]).is_err());
}

#[test]
fn legacy_language_contracts() {
    for version in [100, 110, 120] {
        let vertex = format!(
            "#version {version}\nattribute vec2 p; varying vec4 v; void main(void){{v=vec4(1.0);gl_Position=vec4(p,0.0,1.0);}}"
        );
        let precision = if version == 100 {
            "precision highp float;"
        } else {
            ""
        };
        let fragment = format!(
            "#version {version}\n{precision} varying vec4 v;void main(){{gl_FragColor=v;}}"
        );
        let p = pair(&vertex, &fragment);
        assert_eq!(p.target(), None);
        assert_eq!(p.varying(), Some("v"));
    }
    for version in [130, 140, 150, 330] {
        let vertex = DVS
            .replace("330 core", &version.to_string())
            .replace("layout(location=0) ", "");
        let frag = DFS.replace("330 core", &version.to_string());
        assert_eq!(
            compile_shader(Stage::Vertex, &vertex).unwrap().language(),
            Language::Desktop(version)
        );
        assert_eq!(pair(&vertex, &frag).target(), Some("target"));
    }
}

#[test]
fn link_checks_language_varying_and_shared_uniforms() {
    let vs = compile_shader(Stage::Vertex, VS).unwrap();
    for bad in [
        FS.replace("tint", "other"),
        FS.replace("300 es", "320 es"),
        FS.replace("gain", "scale"),
    ] {
        let fs = compile_shader(Stage::Fragment, &bad).unwrap();
        assert!(link(&vs, &fs).is_err());
    }
    let fs = compile_shader(Stage::Fragment, FS).unwrap();
    assert!(link(&fs, &vs).is_err());
    let shared = FS
        .replace("uniform vec4 gain;", "uniform vec2 scale;")
        .replace("tint.bgra * gain", "tint.bgra * scale.x");
    assert_eq!(pair(VS, &shared).uniform_words(), 2);
}

#[test]
fn diagnostic_lines_and_graphics_input_limits() {
    for (before, after, line) in [
        ("location = 0", "location = 2", 2),
        ("out vec4 tint", "out vec2 tint", 7),
        ("position * scale", "position * other", 6),
        ("position * scale", "position.zw", 6),
        ("1.0);", "1.0, 2.0);", 6),
        ("scale;", "position;", 3),
        ("position * scale", "position.xg", 6),
        ("position * scale", "position * vec3(2.0)", 6),
    ] {
        let bad = VS.replace(before, after);
        let err = compile_shader(Stage::Vertex, &bad).unwrap_err();
        assert_eq!(err.line, line, "{before} -> {after}: {err}");
    }
    assert!(compile_shader(Stage::Vertex, &DVS.replace("330 core", "140")).is_err());
    assert!(compile_shader(Stage::Fragment, &FS.replace("precision highp float;", "")).is_err());
    for (stage, src) in [(Stage::Vertex, VS), (Stage::Fragment, DFS)] {
        for (i, _) in src.trim_end().char_indices() {
            assert!(compile_shader(stage, &src[..i]).is_err());
        }
    }
}

#[test]
fn inactive_uniforms_and_unused_varyings_do_not_consume_slots() {
    let v = VS.replace(
        "uniform vec2 scale;",
        "uniform vec4 unused; uniform vec2 scale;",
    );
    let f = FS.replace("tint.bgra * gain", "gain");
    let p = pair(&v, &f);
    assert_eq!(p.varying(), None);
    assert_eq!(p.uniforms().len(), 2);
    assert_eq!(p.uniforms()[0].name, "scale");
    let words = [1.0, 0.5, 0.25, 0.5, 0.75, 1.0];
    let vs = p.push(Stage::Vertex, [64, 64], &words).unwrap();
    assert_eq!(
        model(&p.code()[..p.fragment_entry()], &vs, [0., 1., 0., 1.])[0],
        Some([32., 48., 0.5, 1.])
    );
    assert!(compile_shader(Stage::Vertex, &v.replace("unused;", "vec4;")).is_err());
    let bad = compile_shader(
        Stage::Vertex,
        "#version 120\nattribute highp vec2 p;void main(){gl_Position=vec4(p,0.0,1.0);}",
    );
    assert!(bad.is_err());
}

#[test]
fn inactive_position_is_not_reflected_or_loaded() {
    let v = VS.replace("position * scale", "vec2(0.0)");
    let used = pair(&v, FS);
    assert_eq!(used.active_attribute(), Some("position"));
    let not_used = pair(&v, &FS.replace("tint.bgra * gain", "gain"));
    assert_eq!(not_used.active_attribute(), None);
    let vs = not_used.push(Stage::Vertex, [64, 64], &[1.; 4]).unwrap();
    let code = &not_used.code()[..not_used.fragment_entry()];
    assert_eq!(
        model(code, &vs, [f32::NAN; 4])[0],
        Some([32., 32., 0.5, 1.])
    );
}

const MVP: &str = include_str!("shaders/mvp.vert");
const M: [f32; 16] = [
    2., 1., 0., 0., 0., 1., -1., 0., 0., 0., 1., 0., -0.25, 0.125, 0.25, 2.,
];

fn vertex_result(program: &Program, matrix: &[f32]) -> [f32; 4] {
    let mut uniforms = matrix.to_vec();
    uniforms.extend([1.; 4]);
    let push = program.push(Stage::Vertex, [128, 64], &uniforms).unwrap();
    let vertex = &program.code()[..program.fragment_entry()];
    model(vertex, &push, [0.5, -0.25, 0., 1.])[0].unwrap()
}

#[test]
fn column_major_mvp_and_perspective_transform() {
    let p = pair(MVP, FS);
    assert_eq!(p.uniforms()[0].components, 16);
    assert_eq!(p.uniforms()[0].name, "mvp");
    assert_eq!(p.uniforms()[1].word, 16);
    // Independent dot products produce clip=(0.75, 0.375, 0.5, 2).
    assert_eq!(vertex_result(&p, &M), [88., 38., 0.625, 0.5]);
    let desktop = MVP.replace("300 es", "330 core");
    let d = pair(&desktop, DFS);
    assert_eq!(vertex_result(&d, &M), [88., 38., 0.625, 0.5]);
    let mut flipped = M;
    flipped[15] = -2.;
    assert_eq!(vertex_result(&p, &flipped), [40., 26., 0.375, -0.5]);
    let row = pair(
        &MVP.replace(
            "mvp * vec4(position, 0.0, 1.0)",
            "vec4(position, 0.0, 1.0) * mvp",
        ),
        FS,
    );
    let transpose: [f32; 16] = std::array::from_fn(|i| M[(i % 4) * 4 + i / 4]);
    assert_eq!(vertex_result(&row, &transpose), [88., 38., 0.625, 0.5]);
}

#[test]
fn compose_mat4_without_changing_the_order_of_dots() {
    let source = MVP
        .replace("uniform mat4 mvp;", "uniform mat4 mvp; uniform mat4 model;")
        .replace("mvp * vec4", "mvp * model * vec4");
    let p = pair(&source, FS);
    let mut data = M.to_vec();
    data.extend([
        1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., -0.25, 0.125, 0., 1.,
    ]);
    // model space (0.25,-0.125,0,1), then clip (0.25,0.25,0.375,2).
    assert_eq!(vertex_result(&p, &data), [72., 36., 0.59375, 0.5]);
    let nested = pair(
        &source.replace(
            "mvp * model * vec4(position, 0.0, 1.0)",
            "mvp * (model * vec4(position, 0.0, 1.0))",
        ),
        FS,
    );
    assert_eq!(vertex_result(&nested, &data), [72., 36., 0.59375, 0.5]);
}

#[test]
fn bounded_reciprocal_and_matrix_validation() {
    for (w, expected) in [
        ("0.0", 32768f32),
        ("-0.0", -32768f32),
        ("0.000001", 32768f32),
    ] {
        let source = VS.replace(
            "position * scale, 0.0, 1.0",
            &format!("position * scale, 0.0, {w}"),
        );
        let p = pair(&source, FS);
        let out = vertex_result(&p, &[0., 0.]);
        assert_eq!(out, [64., 32., 0.5, expected]);
    }
    assert!(
        compile_shader(
            Stage::Vertex,
            &MVP.replace("vec4(position, 0.0, 1.0)", "position")
        )
        .is_err()
    );
    assert!(compile_shader(Stage::Vertex, &MVP.replace("mvp * vec4", "mvp.x * vec4")).is_err());
    assert!(compile_shader(Stage::Vertex, &MVP.replace("in vec2", "in mat4")).is_err());
}

#[test]
fn opt_in_texture_shader_and_descriptor_contract() {
    let source = include_str!("shaders/sampled.frag");
    let vs = compile_shader(Stage::Vertex, include_str!("shaders/sampled.vert")).unwrap();
    assert!(compile_shader(Stage::Fragment, source).is_err());
    let fs = compile_sampled_fragment(source).unwrap();
    let p = link(&vs, &fs).unwrap();
    assert_eq!(p.sampler(), Some("source"));
    assert_eq!(p.sampled_binding(), None);
    assert_eq!(p.varying(), Some("uv"));
    assert_eq!(p.uniform_words(), 0);
    let frag = &p.code()[p.fragment_entry()..];
    let ops: Vec<_> = frag[..frag.len() - 112]
        .as_chunks::<16>()
        .0
        .iter()
        .map(|c| {
            let hi = u32::from_le_bytes(c[8..12].try_into().unwrap());
            ((u32::from(c[0]) & 7) << 17) | ((hi >> 2) & 0x1ffff)
        })
        .collect();
    assert_eq!(ops, [0x50304, 0x58008, 0xc8f41, 0xca960]);
    assert!(compile_sampled_fragment(&source.replace("source, uv", "other, uv")).is_err());
    assert!(compile_sampled_fragment(&source.replace("source, uv", "source, uv.xyz")).is_err());
    let swapped = source.replace("source, uv", "source, uv.yx");
    let permuted = link(&vs, &compile_sampled_fragment(&swapped).unwrap()).unwrap();
    let (colors, _) = clauses::model_samples(
        &permuted.code()[permuted.fragment_entry()..],
        &[],
        [[0.25, 0.75, 0., 0.]],
        |_, _| {},
        |slot, u, v| {
            assert_eq!((slot, u, v), (0, 0.75, 0.25));
            [u, v, 1., 1.]
        },
    );
    assert_eq!(colors[0], Some([0.75, 0.25, 1., 1.]));
    assert!(link(&compile_shader(Stage::Vertex, VS).unwrap(), &fs).is_err());
}

#[test]
fn user_uv_lanes_and_depth_range_slots_are_independent() {
    let source = include_str!("shaders/ui.vert");
    assert!(compile_shader(Stage::Vertex, source).is_err());
    let fs = compile_sampled_fragment(include_str!("shaders/sampled.frag")).unwrap();
    let vs = compile_uv_vertex(source).unwrap();
    let program = link(&vs, &fs).unwrap();
    assert_eq!(program.uv_attribute(), Some("vertexTexCoord"));
    assert_eq!(program.position_components(), 2);
    assert_eq!(program.color_attribute(), None);
    assert_eq!(program.attribute_locations(), [Some(0), Some(1), None]);
    let mut push = program.push(Stage::Vertex, [64, 64], &[]).unwrap();
    push[5] = 0.25f32.to_bits();
    let results = model(
        &program.code()[..program.fragment_entry()],
        &push,
        [-0.5, 0.5, 0.375, 0.75],
    );
    assert_eq!(results[0], Some([16., 48., 0.25, 1.]));
    assert_eq!(&results[1].unwrap()[..2], &[0.375, 0.75]);
    let shader = pair(VS, FS);
    let mut push = shader.push(Stage::Vertex, [64, 64], &[1.; 6]).unwrap();
    push[4] = 0.125f32.to_bits();
    push[5] = 0.75f32.to_bits();
    let results = model(
        &shader.code()[..shader.fragment_entry()],
        &push,
        [-0.5, 0.5, 0., 1.],
    );
    assert_eq!(results[0], Some([16., 48., 0.75, 1.]));
    assert_eq!(results[1], Some([0.25, 0.75, 0.25, 1.]));
}

#[test]
fn sampled_es100_and_desktop330_preserve_tint_product() {
    for (vertex, fragment, name) in [
        (
            include_str!("shaders/textured-v1.vert"),
            include_str!("shaders/textured-v1.frag"),
            "colDiffuse",
        ),
        (
            include_str!("shaders/textured-desktop.vert"),
            include_str!("shaders/textured-desktop.frag"),
            "color",
        ),
    ] {
        let vs = compile_uv_vertex(vertex).unwrap();
        let fs = compile_sampled_fragment(fragment).unwrap();
        let p = link(&vs, &fs).unwrap();
        assert_eq!(p.uv_attribute(), Some("texCoord"));
        let tint = p.uniforms().iter().find(|u| u.name == name).unwrap();
        assert_eq!(tint.components, 4);
        let mut values = vec![0.; p.uniform_words()];
        let word = tint.word as usize;
        values[word..word + 4].copy_from_slice(&[1., 0.5, 0.25, 0.75]);
        let push = p.push(Stage::Fragment, [64; 2], &values).unwrap();
        let out = model(&p.code()[p.fragment_entry()..], &push, [0.125, 0.5, 0., 0.]);
        assert_eq!(out[0], Some([0.125, 0.25, 0.1875, 0.375]));
        let unknown = fragment
            .replace("texture(", "textureX(")
            .replace("texture2D(", "texture2DX(");
        assert!(compile_sampled_fragment(&unknown).is_err());
    }
}

#[test]
fn enabled_clip_masks_pack_only_their_selected_scalar_distances() {
    let vs = compile_shader(Stage::Vertex, include_str!("shaders/clip.vert")).unwrap();
    let fs = compile_shader(Stage::Fragment, include_str!("shaders/clip.frag")).unwrap();
    assert_eq!(vs.clip_outputs(), 255);
    let base = link(&vs, &fs).unwrap();
    assert_eq!(base.clip_distance_mask(), 0);
    for mask in [0u8, 1, 128, 129, 255] {
        let p = link_with_clip_distances(&vs, &fs, mask).unwrap();
        assert_eq!(p.uniforms(), base.uniforms());
        assert_eq!(
            p.interpolator_count(),
            1 + (mask.count_ones() as usize).div_ceil(4)
        );
        let (v, f) = p.code().split_at(p.fragment_entry());
        let vs_push = p.push(Stage::Vertex, [64, 64], &[0.125, 0.25]).unwrap();
        let fs_push = p.push(Stage::Fragment, [64, 64], &[0.125, 0.25]).unwrap();
        for [x, y] in [[-1.0, -0.5], [0.5, 0.5], [0.125, 0.25], [0.375, 0.125]] {
            let out = model_all(v, &vs_push, [[x, y, 0., 1.]; 3]);
            let mut expected = [1.; 8];
            expected[0] = x - 0.125;
            expected[7] = 0.25 - y;
            let input = std::array::from_fn(|j| out[1 + j].unwrap_or([f32::NAN; 4]));
            for (lane, n) in (0..8).filter(|n| mask & (1 << n) != 0).enumerate() {
                assert_eq!(input[1 + lane / 4][lane % 4], expected[n]);
            }
            let pixel = model_all(f, &fs_push, input)[0];
            let inside = (mask & 1 == 0 || x >= 0.125) && (mask & 128 == 0 || y <= 0.25);
            assert_eq!(pixel, inside.then_some([1., 0., 0., 1.]));
        }
    }
}

#[test]
fn invalid_clip_outputs_and_unavailable_masks_fail_closed() {
    let vs = compile_shader(Stage::Vertex, DVS).unwrap();
    let fs = compile_shader(Stage::Fragment, DFS).unwrap();
    assert!(link_with_clip_distances(&vs, &fs, 1).is_err());
    let src = include_str!("shaders/clip.vert");
    for shader in [
        src.replace("[8];", "[7];"),
        src.replace("[0] =", "[8] ="),
        src.replace("[1] =", "[0] ="),
        src.replace("position.x - clip.x", "position"),
        src.replace("330 core", "300 es"),
        src.replace("[1] =", "[idx] ="),
    ] {
        assert!(compile_shader(Stage::Vertex, &shader).is_err());
    }
}

const COLORED_VS: &str = include_str!("shaders/colored.vert");
const COLORED_FS: &str = include_str!("shaders/colored.frag");
const HIGH_PRECISION: &str = "#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif";

fn colored_sources(version: &str) -> (String, String) {
    let mut vs = COLORED_VS.replace("#version 100", &format!("#version {version}"));
    let mut fs = COLORED_FS.replace("#version 100", &format!("#version {version}"));
    if matches!(version, "120" | "330") {
        vs = vs.replace("precision mediump float;", "");
        fs = fs.replace("precision mediump float;", "");
    }
    if matches!(version, "300 es" | "330") {
        vs = vs.replace("attribute", "in").replace("varying", "out");
        fs = fs
            .replace("varying", "in")
            .replace("texture2D", "texture")
            .replace("gl_FragColor", "finalColor")
            .replace(
                "uniform sampler2D",
                "out vec4 finalColor;\nuniform sampler2D",
            );
    }
    (vs, fs)
}

fn colored_pair(vs: &str, fs: &str) -> Program {
    link(
        &compile_uv_vertex(vs).unwrap(),
        &compile_sampled_fragment(fs).unwrap(),
    )
    .unwrap()
}

#[test]
fn independent_xyz_uv_and_color_survive_matrix_sampling_and_tint() {
    for version in ["100", "300 es", "120", "330"] {
        let (vs, fs) = colored_sources(version);
        let p = colored_pair(&vs, &fs);
        assert_eq!(p.attribute_locations(), [None; 3]);
        assert_eq!(p.active_attribute(), Some("vertexPosition"));
        assert_eq!(p.position_components(), 3);
        assert_eq!(p.uv_attribute(), Some("vertexTexCoord"));
        assert_eq!(p.color_attribute(), Some("vertexColor"));
        assert_eq!(p.interpolator_count(), 2);
        assert_eq!(p.varying(), Some("fragTexCoord"));
        assert_eq!(p.sampler(), Some("texture0"));
        assert_eq!(p.uniforms()[0].name, "mvp");
        assert_eq!(p.uniforms()[1].name, "colDiffuse");
        assert_eq!(p.uniforms()[1].word, 16);
        let mut values = M.to_vec();
        values.extend([0.5, 0.25, 1., 0.75]);
        let uv = [0.125, 0.5, 0., 1.];
        let rgba = [0.5, 0.25, 0.125, 0.5];
        let (vertex, fragment) = p.code().split_at(p.fragment_entry());
        let v = model_all(
            vertex,
            &p.push(Stage::Vertex, [128, 64], &values).unwrap(),
            [[0.5, -0.25, 0.25, 1.], uv, rgba],
        );
        // Matrix includes translation and a projective W of 2.
        assert_eq!(
            v,
            [Some([88., 38., 0.6875, 0.5]), Some(uv), Some(rgba), None]
        );
        let f = model_all(
            fragment,
            &p.push(Stage::Fragment, [128, 64], &values).unwrap(),
            [v[1].unwrap(), v[2].unwrap(), [f32::NAN; 4]],
        );
        assert_eq!(f[0], Some([0.03125, 0.03125, 0.09375, 0.1875]));
        if matches!(version, "100" | "300 es") {
            let conditional = fs.replace("precision mediump float;", HIGH_PRECISION);
            let highp_vs = vs.replace("precision mediump float;", "precision highp float;");
            assert_eq!(p.code(), colored_pair(&highp_vs, &conditional).code());
        }
    }
}

#[test]
fn varying_color_does_not_depend_on_a_live_uniform_tint() {
    let fs = COLORED_FS.replace("texelColor*colDiffuse*fragColor", "fragColor*texelColor");
    let p = colored_pair(COLORED_VS, &fs);
    assert_eq!(p.uniform_words(), 16);
    let push = p.push(Stage::Fragment, [32; 2], &M).unwrap();
    assert!(push.is_empty());
    let out = model_all(
        &p.code()[p.fragment_entry()..],
        &push,
        [[0.25, 0.5, 0., 1.], [0.5, 0.25, 1., 0.25], [f32::NAN; 4]],
    );
    assert_eq!(out[0], Some([0.125, 0.125, 0.75, 0.125]));
    // Legacy nonsampling code may still use texture as a variable.
    let legacy = "#version 120\nuniform vec4 texture;void main(){gl_FragColor=texture;}";
    compile_shader(Stage::Fragment, legacy).unwrap();
}

#[test]
fn order_and_identifiers_do_not_choose_gpu_descriptors() {
    let vs = "#version 330 core
        layout(location=9) in vec4 ink;
        out vec4 shade;
        layout(location=2) in vec2 coord;
        layout(location=5) in vec3 origin;
        out vec2 st;
        void main(void) {
            gl_Position = vec4(0.0, 0.0, origin.z, 1.0);
            shade = ink;
            st = coord;
        }";
    let fs = "#version 330 core
        layout(location=0) out vec4 surface;
        uniform vec4 wash;
        in vec4 shade;
        uniform sampler2D tile;
        in vec2 st;
        void main() {
            surface = (shade.bgra * wash) * texture(tile, st);
        }";
    let p = colored_pair(vs, fs);
    assert_eq!(p.attribute_locations(), [Some(5), Some(2), Some(9)]);
    assert_eq!(p.active_attribute(), Some("origin"));
    assert_eq!(p.uv_attribute(), Some("coord"));
    assert_eq!(p.color_attribute(), Some("ink"));
    assert_eq!(p.varying(), Some("st"));
    assert_eq!(p.sampler(), Some("tile"));
    assert_eq!(p.target(), Some("surface"));
    let rgba = [0.25, 0.5, 0.75, 1.];
    let uv = [0.5, 0.125, 0., 1.];
    let values = [0.5, 1., 0.25, 0.125];
    let (vertex, fragment) = p.code().split_at(p.fragment_entry());
    let v = model_all(
        vertex,
        &p.push(Stage::Vertex, [32; 2], &values).unwrap(),
        [[0., 0., -0.5, 1.], uv, rgba],
    );
    assert_eq!(v, [Some([16., 16., 0.25, 1.]), Some(uv), Some(rgba), None]);
    let f = model_all(
        fragment,
        &p.push(Stage::Fragment, [32; 2], &values).unwrap(),
        [uv, rgba, [f32::NAN; 4]],
    );
    assert_eq!(f[0], Some([0.1875, 0.0625, 0.046875, 0.0625]));
    assert!(compile_uv_vertex(&vs.replace("location=9", "location=16")).is_err());
}

#[test]
fn reject_incompatible_inputs_unsupported_stages_and_unbound_lookups() {
    let vs = compile_uv_vertex(COLORED_VS).unwrap();
    let fs = compile_sampled_fragment(COLORED_FS).unwrap();
    assert!(link_with_clip_distances(&vs, &fs, 1).is_err());
    for (from, to) in [
        ("vec3 vertexPosition", "vec2 vertexPosition"),
        ("vec4 vertexColor", "vec3 vertexColor"),
        ("fragColor = vertexColor;", ""),
        (
            "fragColor = vertexColor;",
            "fragColor = vertexColor; fragColor = vertexColor;",
        ),
        (
            "fragTexCoord = vertexTexCoord",
            "fragTexCoord = vertexPosition",
        ),
        ("fragColor = vertexColor", "fragColor = vertexTexCoord"),
        ("vec4(vertexPosition, 1.0)", "vertexColor"),
        ("vec4 vertexColor", "vec4 vertexPosition"),
    ] {
        assert!(
            compile_uv_vertex(&COLORED_VS.replace(from, to)).is_err(),
            "{from} => {to}"
        );
    }
    for (from, to) in [
        ("vec4 fragColor", "vec2 fragColor"),
        ("texture0, fragTexCoord", "texture0, fragColor"),
        ("texture0, fragTexCoord", "colDiffuse, fragTexCoord"),
        ("texture2D", "texture"),
        ("vec4 texelColor", "vec3 texelColor"),
        ("texelColor*colDiffuse", "unknown*colDiffuse"),
        ("texelColor*colDiffuse", "colDiffuse"),
        ("*colDiffuse", "*texture2D(texture0,fragTexCoord)"),
        ("vec4 texelColor", "vec4 fragColor"),
    ] {
        assert!(
            compile_sampled_fragment(&COLORED_FS.replace(from, to)).is_err(),
            "{from} => {to}"
        );
    }
    for name in ["fragTexCoord", "fragColor"] {
        let s = COLORED_FS.replace(name, "other");
        assert!(link(&vs, &compile_sampled_fragment(&s).unwrap()).is_err());
    }
    let (desktop, _) = colored_sources("330");
    assert!(
        compile_uv_vertex(&desktop.replace(
            "gl_Position =",
            "gl_ClipDistance[0]=vertexPosition.z; gl_Position ="
        ))
        .is_err()
    );
}

#[test]
fn precision_guard_accepts_only_balanced_non_nested_directives_preserving_lines() {
    let source = COLORED_FS.replace("precision mediump float;", HIGH_PRECISION);
    let selected = source.replace("precision mediump float;", "inactive tokens;");
    compile_sampled_fragment(&selected).unwrap();
    let active = source.replace("precision highp float;", "invalid tokens;");
    assert_eq!(compile_sampled_fragment(&active).unwrap_err().line, 3);
    let later = source.replace("texture0, fragTexCoord", "unknown, fragTexCoord");
    assert_eq!(compile_sampled_fragment(&later).unwrap_err().line, 12);
    for (from, to) in [
        ("#else", "#else\n#else"),
        ("#endif", ""),
        ("#endif", "#endif\n#endif"),
        ("#else", "#else extra"),
        ("#ifdef GL_FRAGMENT_PRECISION_HIGH", "#else"),
        ("#else", "unused; #else"),
    ] {
        assert!(
            compile_sampled_fragment(&source.replace(from, to)).is_err(),
            "{from} => {to}"
        );
    }
    for (from, to) in [
        ("#else", "#else\n#ifdef GL_FRAGMENT_PRECISION_HIGH\n#endif"),
        ("#ifdef GL_FRAGMENT_PRECISION_HIGH", "#ifdef INVALID"),
    ] {
        assert!(
            compile_sampled_fragment(&source.replace(from, to)).is_ok(),
            "{from} => {to}"
        );
    }
}

#[test]
fn vec3_position_alone_uses_attribute_zero_without_varying_exports() {
    let source = include_str!("shaders/position3.vert");
    let fs = include_str!("shaders/position3.frag");
    let p = pair(source, fs);
    let fragment = compile_shader(Stage::Fragment, fs).unwrap();
    let opt = link(&compile_uv_vertex(source).unwrap(), &fragment).unwrap();
    assert_eq!(p.code(), opt.code());
    assert_eq!(p.active_attribute(), Some("position"));
    assert_eq!(p.position_components(), 3);
    assert_eq!(p.attribute_locations(), [None; 3]);
    assert_eq!((p.uv_attribute(), p.color_attribute()), (None, None));
    assert_eq!((p.varying(), p.interpolator_count()), (None, 0));
    assert_eq!(p.uniform_words(), 20);
    let mut values = M.to_vec();
    values.extend([0.5, 0.25, 0.125, 1.]);
    let push = p.push(Stage::Vertex, [128, 64], &values).unwrap();
    let (vertex, fragment) = p.code().split_at(p.fragment_entry());
    let v = model_all(
        vertex,
        &push,
        [[0.5, -0.25, -0.75, f32::NAN], [f32::NAN; 4], [f32::NAN; 4]],
    );
    assert_eq!(v, [Some([88., 38., 0.4375, 0.5]), None, None, None]);
    let f = model_all(
        fragment,
        &p.push(Stage::Fragment, [128, 64], &values).unwrap(),
        [[f32::NAN; 4]; 3],
    );
    assert_eq!(f[0], Some([0.5, 0.25, 0.125, 1.]));
    let relocated = source.replace("in vec3", "layout(location=15) in highp vec3");
    let moved = pair(&relocated, fs);
    assert_eq!(moved.attribute_locations(), [Some(15), None, None]);
    assert_eq!(moved.code(), p.code());
    let inactive = pair(
        &source.replace("mvp * vec4(position, 1.0)", "vec4(1.0)"),
        fs,
    );
    assert_eq!(inactive.active_attribute(), None);
    for other in ["in vec2 uv;", "in vec4 ink;", "in vec3 p;"] {
        let partial = source.replace("uniform mat4", &format!("{other}\nuniform mat4"));
        assert!(compile_shader(Stage::Vertex, &partial).is_err());
        assert!(compile_uv_vertex(&partial).is_err());
    }
    let es100 = source
        .replace("300 es", "100")
        .replace("in vec3", "precision mediump float; attribute vec3");
    let legacy = fs
        .replace("300 es", "100")
        .replace("out vec4 color;", "")
        .replace("color =", "gl_FragColor =");
    assert_eq!(pair(&es100, &legacy).code(), p.code());
}

#[test]
fn last_color_lane_is_pinned_until_the_last_channel_and_pressure_fails_closed() {
    // Only .a of the color is read (slot 63). Keep other lanes NaN to
    // catch an off-by-one mask or a clobber of r15 by scalar temporaries.
    let src = COLORED_FS.replace(
        "texelColor*colDiffuse*fragColor",
        "(colDiffuse + texelColor.bgra) * (fragColor.aaaa + texelColor)",
    );
    let p = colored_pair(COLORED_VS, &src);
    let mut values = M.to_vec();
    values.extend([0.5, 0.25, 1., 0.75]);
    let push = p.push(Stage::Fragment, [32; 2], &values).unwrap();
    let out = model_all(
        &p.code()[p.fragment_entry()..],
        &push,
        [
            [0.125, 0.5, f32::NAN, f32::NAN],
            [f32::NAN, f32::NAN, f32::NAN, 0.25],
            [f32::NAN; 4],
        ],
    );
    assert_eq!(out[0], Some([0.46875, 0.5625, 1.125, 0.9375]));
    let full = COLORED_FS.replace(
        "texelColor*colDiffuse*fragColor",
        "(texelColor * fragColor) * (1.0 * (2.0 * (3.0 * (4.0 * 5.0))))",
    );
    let vs = compile_uv_vertex(COLORED_VS).unwrap();
    let fs = compile_sampled_fragment(&full).unwrap();
    assert!(
        link(&vs, &fs)
            .unwrap_err()
            .reason
            .contains("register pressure")
    );
}

const COMPAT_VS: &str = include_str!("shaders/compat.vert");
const COMPAT_FS: &str = include_str!("shaders/compat.frag");

fn compat_pair(vs: &str, version: u16) -> Program {
    use g31_compiler::graphics::compile_compat_vertex;
    let mut fs = COMPAT_FS.replace("120", &version.to_string());
    if version >= 130 {
        fs = fs
            .replace("void main", "out vec4 result; void main")
            .replace("gl_FragColor", "result");
    }
    link(
        &compile_compat_vertex(vs).unwrap(),
        &compile_shader(Stage::Fragment, &fs).unwrap(),
    )
    .unwrap()
}

#[test]
fn compatibility_transform_uses_draw_time_matrix_and_all_vertex_lanes() {
    use g31_compiler::graphics::{COMPAT_MVP, COMPAT_VERTEX};
    for version in [110, 120, 130, 140] {
        let vs = COMPAT_VS.replace("120", &version.to_string());
        let p = compat_pair(&vs, version);
        let direct = vs.replace("ftransform()", "gl_ModelViewProjectionMatrix * gl_Vertex");
        assert_eq!(p.code(), compat_pair(&direct, version).code());
        assert_eq!(p.active_attribute(), Some(COMPAT_VERTEX));
        assert_eq!(p.position_components(), 4);
        assert_eq!(p.attribute_locations(), [None; 3]);
        assert_eq!(p.interpolator_count(), 0);
        assert_eq!(p.uniform_words(), 20);
        let u = &p.uniforms()[0];
        assert_eq!((u.name.as_str(), u.components, u.word), (COMPAT_MVP, 16, 0));
        assert_eq!(p.uniforms()[1].word, 16);
        let vertex = &p.code()[..p.fragment_entry()];
        let mut values = M.to_vec();
        values.extend([0.5; 4]);
        let input = [0.5, -0.25, 0.25, 2.0];
        let before = p.push(Stage::Vertex, [128, 64], &values).unwrap();
        values[15] = 1.;
        let after = p.push(Stage::Vertex, [128, 64], &values).unwrap();
        // W=2 contributes twice the translation and changes the reciprocal.
        assert_eq!(
            model(vertex, &before, input),
            [Some([72., 36., 0.625, 0.25]), None]
        );
        assert_eq!(
            model(vertex, &after, input),
            [Some([80., 40., 0.75, 0.5]), None]
        );
        let plain = compat_pair(&vs.replace("ftransform()", "gl_Vertex"), version);
        assert_eq!(plain.uniform_words(), 4);
        let push = plain.push(Stage::Vertex, [128, 64], &[1.; 4]).unwrap();
        assert_eq!(
            model(&plain.code()[..plain.fragment_entry()], &push, input)[0],
            Some([80., 28., 0.5625, 0.5])
        );
    }
}

#[test]
fn compatibility_matrix_uses_linked_words_after_explicit_uniforms() {
    for (version, qualifier, ty, wide) in [
        (110, "attribute", "vec2", "vec4(p, 0.25, 1.0)"),
        (120, "attribute", "vec3", "vec4(p, 1.0)"),
        (130, "attribute", "vec2", "vec4(p, 0.25, 1.0)"),
        (140, "in", "vec3", "vec4(p, 1.0)"),
    ] {
        let vs = format!(
            "#version {version}
            {qualifier} {ty} p;
            uniform vec4 unused;
            uniform float scale;
            void main() {{
                mat4 transform = gl_ModelViewProjectionMatrix;
                gl_Position = (transform * {wide}) * scale;
            }}"
        );
        let p = compat_pair(&vs, version);
        assert_eq!(p.active_attribute(), Some("p"));
        assert_eq!(p.position_components(), if ty == "vec3" { 3 } else { 2 });
        assert_eq!(p.uniform_words(), 21);
        assert_eq!(p.uniforms()[0].name, "scale");
        assert_eq!(p.uniforms()[1].name, "gl_ModelViewProjectionMatrix");
        assert_eq!(p.uniforms()[1].word, 1);
        assert_eq!(p.uniforms()[2].word, 17);
        let mut values = vec![2.];
        values.extend(M);
        values.extend([0.; 4]);
        let push = p.push(Stage::Vertex, [128, 64], &values).unwrap();
        let input = [
            0.5,
            -0.25,
            if ty == "vec3" { 0.25 } else { f32::NAN },
            f32::NAN,
        ];
        let out = model(&p.code()[..p.fragment_entry()], &push, input);
        assert_eq!(out[0], Some([88., 38., 0.6875, 0.25]));
    }
    let repeated = COMPAT_VS.replace(
        "ftransform()",
        "(ftransform() + gl_ModelViewProjectionMatrix * gl_Vertex) * 0.5",
    );
    let p = compat_pair(&repeated, 120);
    assert_eq!(p.uniform_words(), 20);
    let dead = COMPAT_VS.replace(
        "gl_Position = ftransform();",
        "mat4 ignored = gl_ModelViewProjectionMatrix; gl_Position = gl_Vertex;",
    );
    assert_eq!(compat_pair(&dead, 120).uniform_words(), 4);
    let w_only = compat_pair(&COMPAT_VS.replace("ftransform()", "vec4(gl_Vertex.w)"), 120);
    assert_eq!(w_only.active_attribute(), Some("gl_Vertex"));
}

#[test]
fn compatibility_builtins_are_scoped_typed_and_read_only() {
    use g31_compiler::graphics::compile_compat_vertex;
    for source in [
        COMPAT_VS.to_owned(),
        COMPAT_VS.replace("ftransform()", "gl_Vertex"),
        COMPAT_VS.replace("ftransform()", "gl_ModelViewProjectionMatrix * gl_Vertex"),
        "#version 120\nattribute vec3 p;void main(){gl_Position=gl_ModelViewProjectionMatrix*vec4(p,1.0);}".into(),
    ] {
        assert!(compile_shader(Stage::Vertex, &source).is_err());
        assert!(compile_uv_vertex(&source).is_err());
        assert!(compile_compat_vertex(&source).is_ok());
        for version in ["100", "300 es", "320 es", "150", "330", "330 core"] {
            assert!(compile_compat_vertex(&source.replace("120",version)).is_err());
        }
    }
    for expr in [
        "ftransform",
        "ftransform(gl_Vertex)",
        "gl_Vertex()",
        "gl_Vertex.xy",
        "gl_ModelViewProjectionMatrix",
        "gl_ModelViewProjectionMatrix.w",
        "gl_Normal",
        "gl_ModelViewProjectionMatrix * gl_Vertex.xyz",
        "gl_VertexShadow",
    ] {
        assert!(
            compile_compat_vertex(&COMPAT_VS.replace("ftransform()", expr)).is_err(),
            "{expr}"
        );
    }
    for declaration in [
        "attribute vec2 gl_Vertex;",
        "uniform mat4 gl_ModelViewProjectionMatrix;",
        "uniform float ftransform;",
        "attribute vec2 p;",
        "attribute vec3 p;",
        "uniform mat4 a;uniform mat4 b;uniform mat4 c;",
    ] {
        let source = COMPAT_VS.replace("void main", &format!("{declaration}\nvoid main"));
        assert!(compile_compat_vertex(&source).is_err(), "{declaration}");
    }
    for statement in [
        "vec4 gl_Vertex = vec4(1.0);",
        "gl_Vertex = vec4(1.0);",
        "gl_ModelViewProjectionMatrix = gl_ModelViewProjectionMatrix;",
        "float ftransform = 0.0;",
    ] {
        let source = COMPAT_VS.replace("gl_Position", &format!("{statement}\ngl_Position"));
        assert!(compile_compat_vertex(&source).is_err(), "{statement}");
    }
    let bait = "#version 120\n// ftransform() gl_ModelViewProjectionMatrix gl_Vertex
        attribute vec2 xy;void main(){gl_Position=vec4(xy,0.0,1.0);}";
    let p = compat_pair(bait, 120);
    assert_eq!(p.uniform_words(), 4);
    assert_eq!(p.active_attribute(), Some("xy"));
    for (at, _) in COMPAT_VS.trim_end().char_indices() {
        assert!(compile_compat_vertex(&COMPAT_VS[..at]).is_err());
    }
}

#[test]
fn vulkan_spirv_graphics_emit_window_depth_and_typed_varying_from_position() {
    use g31_compiler::graphics::link_spirv;
    let words = |blob: &[u8]| {
        blob.as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect::<Vec<_>>()
    };
    let vs = words(include_bytes!("shaders/vulkan.vert.spv"));
    let fs = words(include_bytes!("shaders/vulkan.frag.spv"));
    let flat_vs = words(include_bytes!("shaders/vulkan-flat.vert.spv"));
    let flat_fs = words(include_bytes!("shaders/vulkan-flat.frag.spv"));
    let p = link_spirv(&vs, "main", &fs, "main").unwrap();
    assert_eq!(p.attribute_locations(), [Some(0), None, None]);
    assert_eq!(p.position_components(), 2);
    assert_eq!(p.uniform_words(), 0);
    assert_eq!(p.interpolator_count(), 1);
    assert!(p.active_attribute().is_some());
    let (vertex, fragment) = p.code().split_at(p.fragment_entry());
    let value = model(
        vertex,
        &p.push(Stage::Vertex, [64, 32], &[]).unwrap(),
        [-0.5, 0.75, f32::NAN, f32::NAN],
    );
    assert_eq!(
        value,
        [Some([16., 28., 0., 1.]), Some([0.25, 0.875, 0.25, 1.])]
    );
    let color = model(
        fragment,
        &p.push(Stage::Fragment, [64, 32], &[]).unwrap(),
        value[1].unwrap(),
    );
    assert_eq!(color, [value[1], None]);

    let p = link_spirv(&flat_vs, "main", &flat_fs, "main").unwrap();
    assert_eq!(p.interpolator_count(), 0);
    let (vertex, fragment) = p.code().split_at(p.fragment_entry());
    let window = model(
        vertex,
        &p.push(Stage::Vertex, [64, 32], &[]).unwrap(),
        [0.5, -0.5, f32::NAN, f32::NAN],
    );
    // Vulkan z=0.5 and W=2 give depth 0.25. Positive viewport height
    // preserves the sign of Y, without a GL origin transformation.
    assert_eq!(window, [Some([40., 12., 0.25, 0.5]), None]);
    assert_eq!(
        model(
            fragment,
            &p.push(Stage::Fragment, [64, 32], &[]).unwrap(),
            [f32::NAN; 4]
        ),
        [Some([1., 0.25, 0.5, 1.]), None]
    );
    // Different SPIR-V versions are allowed, and dead exports do not
    // induce interpolators. A live input must still have a producer.
    assert_eq!(
        link_spirv(&vs, "main", &flat_fs, "main")
            .unwrap()
            .interpolator_count(),
        0
    );
    assert!(link_spirv(&flat_vs, "main", &fs, "main").is_err());
}

#[test]
fn vulkan_sampling_uses_position_derived_uv_and_a_single_texture_message() {
    use g31_compiler::graphics::link_spirv;
    let words = |bytes: &[u8]| {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect::<Vec<_>>()
    };
    let vs = words(include_bytes!("shaders/vulkan-sampled.vert.spv"));
    let flip = words(include_bytes!("shaders/vulkan-sampled-y.vert.spv"));
    let wider = words(include_bytes!("shaders/vulkan.vert.spv"));
    let three = words(include_bytes!("shaders/vulkan-vec3.vert.spv"));
    let rgb = words(include_bytes!("shaders/vulkan-vec3.frag.spv"));
    let fs = words(include_bytes!("shaders/vulkan-sampled.frag.spv"));
    let signed = words(include_bytes!("shaders/vulkan-signed.frag.spv"));
    let numbered = words(include_bytes!("shaders/vulkan-binding.frag.spv"));
    for (vertex, v) in [
        (&vs, 0.875),
        (&flip, 0.125),
        (&wider, 0.875),
        (&three, 0.875),
    ] {
        for (fragment, binding, remap) in [
            (&fs, (0, 0), false),
            (&signed, (0, 0), true),
            (&numbered, (1, 3), false),
        ] {
            let p = link_spirv(vertex, "main", fragment, "main").unwrap();
            assert_eq!(p.sampled_binding(), Some(binding));
            assert!(p.sampler().is_some());
            assert_eq!(p.position_components(), 2);
            assert_eq!(p.attribute_locations(), [Some(0), None, None]);
            assert!(p.active_attribute().is_some());
            assert!(p.uv_attribute().is_none() && p.color_attribute().is_none());
            assert_eq!(p.interpolator_count(), 1);
            assert_eq!(p.uniform_words(), 0);
            let (vcode, fcode) = p.code().split_at(p.fragment_entry());
            let output = model(
                vcode,
                &p.push(Stage::Vertex, [64, 32], &[]).unwrap(),
                [-0.5, 0.75, f32::NAN, f32::NAN],
            );
            assert_eq!(output[0], Some([16., 28., 0., 1.]));
            assert_eq!(output[1].unwrap()[..2], [0.25, v]);
            let fpush = p.push(Stage::Fragment, [64, 32], &[]).unwrap();
            let ops: Vec<_> = fcode[..fcode.len() - 112]
                .as_chunks::<16>()
                .0
                .iter()
                .map(|c| {
                    let hi = u32::from_le_bytes(c[8..12].try_into().unwrap());
                    ((u32::from(c[0]) & 7) << 17) | ((hi >> 2) & 0x1ffff)
                })
                .collect();
            assert_eq!(&ops[..2], &[0x50304, 0x58008]);
            assert_eq!(ops.iter().filter(|&&op| op == 0x58008).count(), 1);
            for uv in [output[1].unwrap(), [-1., -0.25, f32::NAN, f32::NAN]] {
                let color = [uv[0], uv[1], 0.75, 0.5];
                let expected = if remap {
                    color.map(|x| x * 0.5 + 0.5)
                } else {
                    color
                };
                assert_eq!(model(fcode, &fpush, uv), [Some(expected), None]);
            }
        }
    }
    for (producer, blue) in [(&three, 0.375), (&wider, 0.25)] {
        let p = link_spirv(producer, "main", &rgb, "main").unwrap();
        assert!(p.sampled_binding().is_none());
        let (vcode, fcode) = p.code().split_at(p.fragment_entry());
        let output = model(
            vcode,
            &p.push(Stage::Vertex, [64, 32], &[]).unwrap(),
            [-0.5, 0.75, f32::NAN, f32::NAN],
        );
        let color = model(
            fcode,
            &p.push(Stage::Fragment, [64, 32], &[]).unwrap(),
            output[1].unwrap(),
        );
        assert_eq!(color, [Some([0.25, 0.875, blue, 1.]), None]);
    }
    assert!(link_spirv(&vs, "main", &rgb, "main").is_err());
}

#[test]
fn named_vulkan_entry_uses_typed_loads_swizzles_and_local_values() {
    use g31_compiler::graphics::link_spirv;
    let words = |blob: &[u8]| {
        blob.as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect::<Vec<_>>()
    };
    let vs = words(include_bytes!("shaders/vulkan-named.vert.spv"));
    let fs = words(include_bytes!("shaders/vulkan-named.frag.spv"));
    assert!(link_spirv(&vs, "main", &fs, "paint").is_err());
    assert!(link_spirv(&vs, "draw", &fs, "main").is_err());
    let p = link_spirv(&vs, "draw", &fs, "paint").unwrap();
    let (vertex, fragment) = p.code().split_at(p.fragment_entry());
    let value = model(
        vertex,
        &p.push(Stage::Vertex, [64, 32], &[]).unwrap(),
        [-0.75, 0.5, f32::NAN, f32::NAN],
    );
    assert_eq!(
        value,
        [Some([48., 4., 1., 1.]), Some([0.75, 0.5, 0.25, 1.])]
    );
    let pixel = model(
        fragment,
        &p.push(Stage::Fragment, [64, 32], &[]).unwrap(),
        value[1].unwrap(),
    );
    assert_eq!(pixel, [Some([0.25, 0.375, 0.75, 1.]), None]);
}

#[test]
fn fixed_function_mrt_elides_unchanged_literal_lanes_only_when_allowed() {
    use g31_compiler::graphics::{Stage, compile_general_shader, link};
    let vs_src = "#version 300 es
        layout(location = 0) in vec2 aPos;
        layout(location = 1) in vec2 aUv;
        uniform vec4 uPosScaleBias;
        uniform vec4 uUvLayer;
        uniform float uZ;
        out vec2 vUv;
        void main() {
            vUv = aUv * uUvLayer.zw + uUvLayer.xy;
            gl_Position = vec4(aPos * uPosScaleBias.xy + uPosScaleBias.zw, uZ, 1.0);
        }";
    let fs_src = "#version 300 es
        precision highp float;
        in vec2 vUv;
        uniform vec4 uParams;
        layout(location = 0) out vec4 mrt0;
        layout(location = 1) out vec4 mrt1;
        layout(location = 2) out vec4 mrt2;
        layout(location = 3) out vec4 mrt3;
        void main() {
            float p = 0.05 * fract(uParams.x);
            mrt0 = vec4(0.82 - p, 0.28 + p, 0.32, 1.0);
            mrt1 = vec4(0.26 + p, 0.78 - p, 0.42, 1.0);
            mrt2 = vec4(0.30, 0.44 + p, 0.86 - p, 1.0);
            mrt3 = vec4(2.0 + p, 3.0 - p, 0.0, 1.0);
        }";
    let vs = compile_general_shader(Stage::Vertex, vs_src).unwrap();
    let fs_conservative = compile_general_shader(Stage::Fragment, fs_src).unwrap();
    let p_cons = link(&vs, &fs_conservative).unwrap();
    assert!(!p_cons.mrt_preserves_regs());

    let mut fs_fixed = compile_general_shader(Stage::Fragment, fs_src).unwrap();
    fs_fixed.allow_fixed_function_mrt();
    let p_fixed = link(&vs, &fs_fixed).unwrap();
    assert!(p_fixed.mrt_preserves_regs());
    assert!(
        p_fixed.fragment_tuples() + 3 <= p_cons.fragment_tuples(),
        "expected >=3 fewer tuples with fixed-function MRT literal reuse: {} vs {}",
        p_fixed.fragment_tuples(),
        p_cons.fragment_tuples(),
    );

    let mut fs_blend_shader = compile_general_shader(Stage::Fragment, fs_src).unwrap();
    fs_blend_shader.allow_fixed_function_mrt();
    fs_blend_shader.require_fp32_blend();
    let p_bs = link(&vs, &fs_blend_shader).unwrap();
    assert!(!p_bs.mrt_preserves_regs());
    assert_eq!(p_bs.fragment_tuples(), p_cons.fragment_tuples());
}

#[test]
fn skinning_es2_idvs_stays_narrow_and_compact() {
    use g31_compiler::graphics::{Stage, compile_general_shader, link};
    let vs_src = "#version 100
        attribute vec3 aPos;
        attribute vec3 aNrm;
        attribute vec4 aBoneIdx;
        attribute vec4 aBoneW;
        attribute vec3 aColor;
        uniform vec4 uBones[96];
        varying vec3 vColor;
        vec3 xform(int b, vec3 p) {
            vec4 r0 = uBones[b * 3];
            vec4 r1 = uBones[b * 3 + 1];
            vec4 r2 = uBones[b * 3 + 2];
            return vec3(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w);
        }
        void main() {
            int b0 = int(aBoneIdx.x);
            int b1 = int(aBoneIdx.y);
            int b2 = int(aBoneIdx.z);
            int b3 = int(aBoneIdx.w);
            vec3 sp = xform(b0, aPos) * aBoneW.x
                    + xform(b1, aPos) * aBoneW.y
                    + xform(b2, aPos) * aBoneW.z
                    + xform(b3, aPos) * aBoneW.w;
            float diff = max(dot(normalize(aNrm), normalize(vec3(0.3, 0.4, 0.85))), 0.0);
            vColor = aColor * (0.35 + 0.65 * diff);
            gl_Position = vec4(sp.x, sp.y, sp.z, 1.0);
        }";
    let fs_src = "#version 100
        precision highp float;
        varying vec3 vColor;
        void main() { gl_FragColor = vec4(vColor, 1.0); }";
    let vs = compile_general_shader(Stage::Vertex, vs_src).unwrap();
    let fs = compile_general_shader(Stage::Fragment, fs_src).unwrap();
    let p = link(&vs, &fs).unwrap();
    assert!(!p.fragment_config().vs_wide_regs);
    assert!(p.idvs_entries().is_some());
    let (pos_off, var_off) = p.idvs_entries().unwrap();
    assert!(
        var_off - pos_off <= 1440,
        "IDVS pos VS regressed in size: {}B",
        var_off - pos_off
    );
}

#[path = "graphics/conditions.rs"]
mod conditions;
