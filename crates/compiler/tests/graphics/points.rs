use super::*;
use g31_compiler::graphics::link_with_feedback;

const V: &str = "layout(location=0) in vec3 p; uniform float scale;
void main(){gl_Position=vec4(p.xy,0.0,1.0);gl_PointSize=p.z*scale+1.0;}";
const F: &str = "layout(location=0) out vec4 color;
void main(){color=vec4(gl_PointCoord,0.0,1.0);}";

#[test]
fn point_size_is_clamped_only_for_tiler_and_xfb_captures_raw_lanes() {
    for header in [
        "#version 330 core\n",
        "#version 320 es\nprecision highp float;\n",
    ] {
        let vs = format!("{header}{V}");
        let fs = format!("{header}{F}");
        let v = compile_shader(Stage::Vertex, &vs).unwrap();
        let f = compile_shader(Stage::Fragment, &fs).unwrap();
        let p = link_with_feedback(
            &v,
            Some(&f),
            0,
            &[],
            1,
            &["gl_Position", "gl_PointSize"],
            true,
        )
        .unwrap();
        assert!(p.writes_point_size() && p.reads_point_coord());
        assert_eq!(p.interpolator_count(), 0);
        assert_eq!(p.active_attribute(), Some("p"));
        assert_eq!(p.uniform_words(), 1);
        assert!(p.uses_uniform(Stage::Vertex, 0));
        assert!(!p.uses_uniform(Stage::Fragment, 0));
        let fb = p.feedback().unwrap();
        assert_eq!(fb.strides(), [20]);
        assert_eq!(
            (fb.outputs()[1].offset, fb.outputs()[1].components),
            (16, 1)
        );
        let (vs, fs) = p.code().split_at(p.fragment_entry());
        for (scale, raw, clamped) in [(2., 7., 7.), (-2., -5., 1.), (2048., 6145., 4094.)] {
            let input = [0.25, 0.5, 3., 1.];
            let out = model(
                vs,
                &p.push(Stage::Vertex, [16, 16], &[scale]).unwrap(),
                input,
            );
            assert_eq!(out[0], Some([10., 12., 0.5, 1.]));
            assert_eq!(out[1].unwrap()[0], clamped);
            assert!(out[1].unwrap()[1].is_nan());
            let captured = model(fb.code(), &fb.push(&[scale]).unwrap(), input);
            assert_eq!(captured[0], Some([0.25, 0.5, 0., 1.]));
            assert_eq!(captured[1].unwrap()[0], raw);
            let color = model(
                fs,
                &p.push(Stage::Fragment, [16, 16], &[scale]).unwrap(),
                [9.; 4],
            );
            assert_eq!(color[0], Some([0.25, 0.75, 0., 1.]));
        }
    }
}

#[test]
fn point_coordinates_survive_clip_interpolation_and_each_blend() {
    let src = include_str!("../shaders/clip.vert").replace("tint =", "gl_PointSize=4.0; tint =");
    let v = compile_shader(Stage::Vertex, &src).unwrap();
    let f = compile_shader(
        Stage::Fragment,
        "#version 330 core
        in vec4 tint;out vec4 a;out vec4 b;
        void main(){a=tint+vec4(gl_PointCoord,0.0,0.0);b=vec4(gl_PointCoord.yx,tint.xy);}",
    )
    .unwrap();
    let p = link_with_clip_distances(&v, &f, 255).unwrap();
    assert_eq!(p.interpolator_count(), 3);
    let (vs, fs) = p.code().split_at(p.fragment_entry());
    let input = [[0.5, 0.25, 0.5, 1.]; 3];
    let (out, _) = model_outputs(
        vs,
        &p.push(Stage::Vertex, [8, 8], &[0., 2.]).unwrap(),
        input,
    );
    assert_eq!(out[4].unwrap()[0], 4.);
    assert_eq!(out[3], Some([1., 1., 1., 1.75]));
    let (out, _) = model_outputs(
        fs,
        &p.push(Stage::Fragment, [8, 8], &[0., 2.]).unwrap(),
        input,
    );
    assert_eq!(out[0], Some([0.75, 1., 0.5, 1.]));
    assert_eq!(out[1], Some([0.75, 0.25, 0.5, 0.25]));
}

#[test]
fn point_sampling_requires_no_uv_varying_and_inactive_builtins_add_no_export() {
    let v = compile_shader(Stage::Vertex, DVS).unwrap();
    let f = compile_sampled_fragment(
        "#version 330 core
        uniform sampler2D image; out vec4 outcolor;
        void main(){outcolor=texture(image,gl_PointCoord);}",
    )
    .unwrap();
    let p = link(&v, &f).unwrap();
    assert!(!p.writes_point_size());
    assert!(p.reads_point_coord());
    assert_eq!(p.interpolator_count(), 0);
    assert_eq!(p.sampler(), Some("image"));
    let result = model(&p.code()[p.fragment_entry()..], &[], [1.; 4]);
    assert_eq!(result[0], Some([0.25, 0.75, 0.75, 0.5]));
    let f = compile_shader(
        Stage::Fragment,
        "#version 330 core
        out vec4 c; void main(){vec2 dead=gl_PointCoord; c=vec4(1.0);}",
    )
    .unwrap();
    let p = link(&v, &f).unwrap();
    assert!(!p.reads_point_coord());
    assert!(!p.writes_point_size());
    assert!(link_with_feedback(&v, None, 0, &[], 1, &["gl_PointSize"], false).is_err());
}

#[test]
fn point_builtins_enforce_stage_type_and_bounds() {
    for expression in [
        "gl_PointSize=gl_PointCoord.x;",
        "gl_PointSize=p.xy;",
        "gl_PointSize=2.0;gl_PointSize=3.0;",
        "gl_PointCoord=p.xy;",
    ] {
        let bad = format!(
            "#version 330 core\nin vec2 p;void main(){{gl_Position=vec4(p,0.0,1.0);{expression}}}"
        );
        assert!(compile_shader(Stage::Vertex, &bad).is_err());
    }
    for expression in [
        "gl_PointCoord.z",
        "gl_PointSize",
        "gl_PointCoord.zy",
        "gl_PointCoord.xz",
    ] {
        let bad = format!(
            "#version 320 es\nprecision highp float;out vec4 c;void main(){{c=vec4({expression});}}"
        );
        assert!(compile_shader(Stage::Fragment, &bad).is_err());
    }
    assert!(
        compile_shader(
            Stage::Fragment,
            "#version 110\nvoid main(){gl_FragColor=vec4(gl_PointCoord,0.0,1.0);}"
        )
        .is_err()
    );
    assert!(
        compile_shader(
            Stage::Fragment,
            "#version 120\nvoid main(){gl_FragColor=vec4(gl_PointCoord,0.0,1.0);}"
        )
        .is_ok()
    );
}

fn add_opcodes(code: &[u8]) -> impl Iterator<Item = u32> + '_ {
    code[..code.len() - 112]
        .as_chunks::<16>()
        .0
        .iter()
        .map(|clause| {
            let a = u32::from_le_bytes(clause[..4].try_into().unwrap());
            let c = u32::from_le_bytes(clause[8..12].try_into().unwrap());
            (c >> 2) & 0x1ffff | (a & 7) << 17
        })
}

#[test]
fn flat_inputs_read_provoking_lanes_and_leave_vertex_exports_unchanged() {
    for header in [
        "#version 330 core\n",
        "#version 320 es\nprecision highp float;\n",
    ] {
        let vs = format!(
            "{header}layout(location=0) in vec3 p;
            uniform float scale;
            flat out vec4 tint;
            void main(){{
                gl_Position=vec4(p.xy,0.0,1.0);
                gl_PointSize=p.z*scale+1.0;
                tint=vec4(p.z*0.25,p.xy*0.5+0.5,1.0);
            }}"
        );
        let fs = format!(
            "{header}flat in vec4 tint;
            layout(location=0) out vec4 color;
            void main(){{color=tint;}}"
        );
        let v = compile_shader(Stage::Vertex, &vs).unwrap();
        let f = compile_shader(Stage::Fragment, &fs).unwrap();
        let names = ["gl_Position", "gl_PointSize", "tint"];
        let p = link_with_feedback(&v, Some(&f), 0, &[], 1, &names, true).unwrap();
        assert_eq!(p.flat_mask(), 1);
        assert_eq!(p.interpolator_count(), 1);
        assert!(p.writes_point_size());
        let (vcode, fcode) = p.code().split_at(p.fragment_entry());
        assert_eq!(add_opcodes(fcode).next(), Some(0x53b03));
        let fb = p.feedback().unwrap();
        assert_eq!(fb.strides(), [36]);
        let push = p.push(Stage::Vertex, [32, 32], &[2.]).unwrap();
        let fp = fb.push(&[2.]).unwrap();
        for (xy, z) in [
            ([-0.59375, -0.59375], 2.),
            ([0.53125, -0.59375], 3.),
            ([0.53125, 0.53125], 1.),
        ] {
            let p = [xy[0], xy[1], z, 1.];
            let color = [z * 0.25, xy[0] * 0.5 + 0.5, xy[1] * 0.5 + 0.5, 1.];
            let raw = model_all(fb.code(), &fp, [p; 3]);
            let render = model_all(vcode, &push, [p; 3]);
            assert_eq!(raw[0], Some([xy[0], xy[1], 0., 1.]));
            assert_eq!(raw[1].unwrap()[0], z * 2. + 1.);
            assert_eq!(raw[2], Some(color));
            assert_eq!(render[1], raw[2]);
            assert_eq!(render[2].unwrap()[0], raw[1].unwrap()[0]);
            assert_eq!(model(fcode, &[], color)[0], Some(color));
        }
        let smooth = pair(&vs.replace("flat ", ""), &fs.replace("flat ", ""));
        assert_eq!(smooth.flat_mask(), 0);
        assert_eq!(&smooth.code()[..smooth.fragment_entry()], vcode);
        assert_eq!(
            add_opcodes(&smooth.code()[smooth.fragment_entry()..]).next(),
            Some(0x50304)
        );
        for other in [fs.replace("flat ", ""), fs.replace("flat ", "smooth ")] {
            let other = compile_shader(Stage::Fragment, &other).unwrap();
            assert!(link(&v, &other).is_err());
        }
    }
}

#[test]
fn flat_flags_exclude_clips_xfb_only_lanes_and_dead_varyings() {
    let src = include_str!("../shaders/clip.vert").replace("out vec4 tint;", "flat out vec4 tint;");
    let v = compile_shader(Stage::Vertex, &src).unwrap();
    let f = compile_shader(
        Stage::Fragment,
        "#version 330 core
        flat in vec4 tint; out vec4 a; out vec4 b;
        void main(){a=tint;b=tint.wzyx;}",
    )
    .unwrap();
    let p = link_with_clip_distances(&v, &f, 255).unwrap();
    assert_eq!(p.flat_mask(), 1);
    assert_eq!(p.interpolator_count(), 3);
    let ops: Vec<_> = add_opcodes(&p.code()[p.fragment_entry()..])
        .filter(|&op| matches!(op, 0x53b03 | 0x5030c | 0x50314))
        .collect();
    assert_eq!(ops, [0x5030c, 0x50314, 0x53b03, 0x53b03]);
    let f = compile_shader(
        Stage::Fragment,
        "#version 330 core
        flat in vec4 tint;out vec4 a;void main(){a=vec4(1.0);}",
    )
    .unwrap();
    let p = link_with_feedback(&v, Some(&f), 0, &[], 1, &["tint"], false).unwrap();
    assert_eq!(p.flat_mask(), 0);
    assert_eq!(p.interpolator_count(), 0);
    assert_eq!(p.feedback().unwrap().strides(), [16]);
    let bad = compile_shader(
        Stage::Fragment,
        "#version 330 core
        in vec4 tint;out vec4 a;void main(){a=vec4(1.0);}",
    )
    .unwrap();
    assert!(link(&v, &bad).is_err());
}

#[test]
fn smooth_and_flat_qualifiers_follow_language_and_stage_rules() {
    let vs = "#version 320 es\nin vec2 p; smooth out vec2 uv;
        void main(){gl_Position=vec4(p,0.0,1.0);uv=p;}";
    let fs = "#version 320 es\nprecision highp float;in vec2 uv;
        out vec4 c;void main(){c=vec4(uv,0.0,1.0);}";
    assert_eq!(pair(vs, fs).flat_mask(), 0);
    assert_eq!(
        pair(
            &vs.replace("smooth out", "out flat"),
            &fs.replace("in vec2", "in flat vec2")
        )
        .flat_mask(),
        1
    );
    let vs = vs.replace("320 es", "330 core");
    let fs = fs.replace("320 es", "330 core");
    let v = compile_shader(Stage::Vertex, &vs).unwrap();
    let f = compile_shader(Stage::Fragment, &fs).unwrap();
    assert!(link(&v, &f).is_err());
    assert_eq!(
        pair(&vs, &fs.replace("in vec2", "smooth in vec2")).flat_mask(),
        0
    );
    for (stage,source) in [
        (Stage::Vertex,vs.replace("in vec2","flat in vec2")),
        (Stage::Vertex,vs.replace("smooth out","out flat")),
        (Stage::Vertex,vs.replace("smooth out","flat smooth out")),
        (Stage::Fragment,fs.replace("out vec4","flat out vec4")),
        (Stage::Fragment,fs.replace("in vec2","flat uniform vec2")),
        (Stage::Vertex,"#version 100\nattribute vec2 p;flat varying vec2 v;void main(){gl_Position=vec4(p,0.0,1.0);v=p;}".to_owned()),
    ]{
        assert!(compile_shader(stage,&source).is_err(),"{source}");
    }
}

#[test]
fn sampled_flat_color_and_uv_select_independent_hardware_slots() {
    let (vs, fs) = colored_sources("330");
    for (a, b, expected) in [("flat ", "", 1), ("", "flat ", 2), ("flat ", "flat ", 3)] {
        let vertex = vs
            .replace("out vec2", &format!("{a}out vec2"))
            .replace("out vec4", &format!("{b}out vec4"));
        let fragment = fs
            .replace("in vec2", &format!("{a}in vec2"))
            .replace("in vec4", &format!("{b}in vec4"));
        let v = compile_uv_vertex(&vertex).unwrap();
        let f = compile_sampled_fragment(&fragment).unwrap();
        let program = link(&v, &f).unwrap();
        assert_eq!(program.flat_mask(), expected);
        let ops: Vec<_> = add_opcodes(&program.code()[program.fragment_entry()..]).collect();
        assert_eq!(ops.contains(&0x53b03), expected & 1 != 0);
        assert_eq!(ops.contains(&0x53b0b), expected & 2 != 0);
    }
}
