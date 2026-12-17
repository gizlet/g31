use super::*;
use g31_compiler::graphics::link_with_feedback;

const EXPORTS: &str = "layout(location=0) in vec2 position; uniform vec4 shift;
out vec2 coord; out vec3 tri; out float scalar;
void main(){
    coord=position.yx;
    tri=vec3(position,1.0)*shift.xyz;
    scalar=position.x+shift.w;
    gl_Position=vec4(position,0.0,1.0)+shift;
}";

#[test]
fn alpha_reference_follows_capture_only_uniforms_and_precedes_block_data() {
    use g31_compiler::graphics::AlphaTest;
    let vs = compile_shader(
        Stage::Vertex,
        "#version 330 core
        in vec4 position;
        uniform float capture_only;
        layout(std140) uniform Values {float scale;};
        out float raw;
        void main(){raw=position.x*capture_only*scale; gl_Position=position;}",
    )
    .unwrap();
    let mut fs = compile_shader(
        Stage::Fragment,
        "#version 330 core
        uniform vec4 tint;
        layout(std140) uniform Values {float scale;};
        out vec4 result;
        void main(){if(tint.x<0.0)discard; result=tint*scale;}",
    )
    .unwrap();
    let build = |f: &g31_compiler::graphics::Shader<'_>| {
        link_with_feedback(&vs, Some(f), 0, &[], 1, &["raw"], true).unwrap()
    };
    let off = build(&fs);
    fs.set_alpha_test(Some(AlphaTest::Greater));
    let on = build(&fs);
    assert_eq!(off.uniforms(), on.uniforms());
    assert_eq!(off.blocks(), on.blocks());
    assert_eq!(on.uniforms()[0].name, "tint");
    assert_eq!(on.uniforms()[1].name, "capture_only");
    assert_eq!(on.uniform_words(), 7);
    let off_feedback = off.feedback().unwrap();
    let feedback = on.feedback().unwrap();
    assert_eq!(feedback.code(), off_feedback.code());
    let input = [8., 2., 0., 1.];
    for (red, r, pass) in [(1., 0.25, true), (1., 0.5, false), (-1., 0., false)] {
        let data = [red, 1., 0., 1., 3., r, 0.5];
        let push = feedback.push(&data).unwrap();
        assert_eq!(
            off_feedback.push(&[red, 1., 0., 1., 3., 0.5]).unwrap(),
            push
        );
        assert_eq!(model(feedback.code(), &push, input)[0].unwrap()[0], 12.);
        let fs = on.push(Stage::Fragment, [16, 16], &data).unwrap();
        let out = model(&on.code()[on.fragment_entry()..], &fs, input);
        assert_eq!(out[0], pass.then_some([0.5, 0.5, 0., 0.5]));
    }
}

#[test]
fn raw_vertex_exports_use_real_store_widths_and_caller_order() {
    for header in [
        "#version 330 core\n",
        "#version 320 es\nprecision highp float;\n",
    ] {
        let source = format!("{header}{EXPORTS}");
        let vs = compile_shader(Stage::Vertex, &source).unwrap();
        let fs_source = format!(
            "{header}layout(location=0) out vec4 color;void main(){{color=vec4(1.0,0.0,0.0,1.0);}}"
        );
        let fs = compile_shader(Stage::Fragment, &fs_source).unwrap();
        for combined in [true, false] {
            let names = ["scalar", "gl_Position", "coord", "tri"];
            let p = link_with_feedback(&vs, combined.then_some(&fs), 0, &[], 1, &names, combined)
                .unwrap();
            assert_eq!(p.vertex_only(), !combined);
            assert_eq!(p.output_mask(), u8::from(combined));
            assert_eq!(p.active_attribute(), Some("position"));
            assert_eq!(p.uniform_words(), 4);
            assert!(p.uses_uniform(Stage::Vertex, 0));
            assert!(!p.uses_uniform(Stage::Fragment, 0));
            let f = p.feedback().unwrap();
            assert_eq!(f.interleaved(), combined);
            assert!(f.varyings().iter().map(|v| v.name.as_str()).eq(names));
            assert_eq!(
                f.strides(),
                if combined {
                    &[40][..]
                } else {
                    &[4, 16, 8, 12][..]
                }
            );
            let mut offset = 0;
            for (i, (v, width)) in f.outputs().iter().zip([1, 4, 2, 3]).enumerate() {
                assert_eq!(v.components, width);
                assert_eq!(v.offset, if combined { offset } else { 0 });
                assert_eq!(v.buffer, if combined { 0 } else { i as u8 });
                offset += u32::from(width) * 4;
            }
            assert!(f.push(&[]).is_err());
            let push = f.push(&[2., 3., 4., 5.]).unwrap();
            let out = model_all(f.code(), &push, [[7., 8., 0., 1.]; 3]);
            assert_eq!(out[0].unwrap()[0], 12.);
            assert!(out[0].unwrap()[1].is_nan());
            assert_eq!(out[1], Some([9., 11., 4., 6.]));
            assert_eq!(out[2].unwrap()[..2], [8., 7.]);
            assert!(out[2].unwrap()[2].is_nan());
            assert_eq!(out[3].unwrap()[..3], [14., 24., 4.]);
            assert!(out[3].unwrap()[3].is_nan());
        }
    }
}

#[test]
fn feedback_link_checks_stage_names_and_limits() {
    let source = format!("#version 330 core\n{EXPORTS}");
    let v = compile_shader(Stage::Vertex, &source).unwrap();
    for names in [
        &[][..],
        &["missing"],
        &["shift"],
        &["coord", "coord"],
        &["gl_ClipDistance[0]"],
        &["tri", "scalar", "gl_Position", "coord", "fifth"],
    ] {
        assert!(link_with_feedback(&v, None, 0, &[], 1, names, false).is_err());
    }
}

#[test]
fn feedback_uses_raw_w_and_keeps_only_the_live_vertex_roots() {
    let vs=compile_shader(Stage::Vertex,"#version 330 core
        layout(location=9) in vec4 position;
        uniform float gain; uniform vec4 unused;
        out float raw; out vec4 shade; out vec4 dormant;
        void main(){raw=position.w*gain; shade=position.wzyx; dormant=unused; gl_Position=position;}").unwrap();
    let fs = compile_shader(
        Stage::Fragment,
        "#version 330 core
        in vec4 shade;out vec4 c;void main(){c=shade;}",
    )
    .unwrap();
    let p = link_with_feedback(&vs, Some(&fs), 0, &[], 1, &["gl_Position", "raw"], true).unwrap();
    assert_eq!(p.varying(), Some("shade"));
    assert_eq!(p.position_components(), 4);
    assert_eq!(p.attribute_locations(), [Some(9), None, None]);
    assert_eq!(p.uniform_words(), 1);
    assert_eq!(p.uniforms()[0].name, "gain");
    assert!(p.uses_uniform(Stage::Vertex, 0));
    assert!(!p.uses_uniform(Stage::Fragment, 0));
    let input = [2., 4., 6., 8.];
    let f = p.feedback().unwrap();
    let [pos, raw] = model(f.code(), &f.push(&[2.5]).unwrap(), input);
    assert_eq!(pos, Some(input));
    assert_eq!(raw.unwrap()[0], 20.);
    let raster = model(
        &p.code()[..p.fragment_entry()],
        &p.push(Stage::Vertex, [100, 100], &[2.5]).unwrap(),
        input,
    );
    assert_eq!(raster[0], Some([62.5, 75., 0.875, 0.125]));
    assert_eq!(raster[1], Some([8., 6., 4., 2.]));
    let plain = link(&vs, &fs).unwrap();
    assert_eq!(plain.uniform_words(), 0);
    assert_eq!(plain.code(), p.code());
    let bad = compile_shader(
        Stage::Fragment,
        "#version 330 core
        in vec2 shade;out vec4 c;void main(){c=vec4(shade,0.0,1.0);}",
    )
    .unwrap();
    assert!(link_with_feedback(&vs, Some(&bad), 0, &[], 1, &["raw"], true).is_err());
}

#[test]
fn capture_only_can_omit_position_but_cannot_export_it() {
    let v = compile_shader(
        Stage::Vertex,
        "#version 330 core
        in vec2 p; out vec2 v; void main(){v=p.yx;}",
    )
    .unwrap();
    let f = compile_shader(
        Stage::Fragment,
        "#version 330 core
        out vec4 c;void main(){c=vec4(1.0);}",
    )
    .unwrap();
    let program = link_with_feedback(&v, None, 0, &[], 1, &["v"], false).unwrap();
    assert!(program.vertex_only());
    assert!(program.push(Stage::Fragment, [1, 1], &[]).is_err());
    let push = program.push(Stage::Vertex, [1, 1], &[]).unwrap();
    assert_eq!(
        model(program.code(), &push, [3., 5., 0., 1.])[0].unwrap()[..2],
        [5., 3.]
    );
    assert!(link_with_feedback(&v, None, 0, &[], 1, &["gl_Position"], false).is_err());
    assert!(link_with_feedback(&v, Some(&f), 0, &[], 1, &["v"], false).is_err());
}

#[test]
fn clip_distance_array_reflection_is_distinct_from_physical_stores() {
    let v = compile_shader(Stage::Vertex, include_str!("../shaders/clip.vert")).unwrap();
    let f = compile_shader(Stage::Fragment, include_str!("../shaders/clip.frag")).unwrap();
    let p = link_with_feedback(
        &v,
        Some(&f),
        0x81,
        &[],
        1,
        &["gl_ClipDistance", "gl_Position"],
        true,
    )
    .unwrap();
    let fb = p.feedback().unwrap();
    assert_eq!(fb.strides(), [48]);
    assert_eq!(fb.outputs().len(), 3);
    assert!(fb.outputs().iter().map(|o| o.offset).eq([0, 16, 32]));
    assert_eq!(fb.varyings().len(), 2);
    assert_eq!((fb.varyings()[0].components, fb.varyings()[0].size), (1, 8));
    let input = [4., 5., 0., 1.];
    let out = model_all(fb.code(), &fb.push(&[2., 8.]).unwrap(), [input; 3]);
    assert_eq!(
        out,
        [
            Some([2., 1., 1., 1.]),
            Some([1., 1., 1., 3.]),
            Some(input),
            None
        ]
    );
    let p = link_with_feedback(
        &v,
        None,
        0,
        &[],
        1,
        &["gl_ClipDistance[7]", "gl_ClipDistance[0]"],
        false,
    )
    .unwrap();
    let fb = p.feedback().unwrap();
    assert_eq!(fb.strides(), [4, 4]);
    let out = model(fb.code(), &fb.push(&[2., 8.]).unwrap(), input);
    assert_eq!(out.map(|v| v.unwrap()[0]), [3., 2.]);
    for names in [
        &["gl_ClipDistance", "gl_ClipDistance[1]"][..],
        &["gl_ClipDistance[0]", "gl_ClipDistance"],
        &["gl_ClipDistance[8]"],
        &["gl_ClipDistance[x]"],
        &["gl_ClipDistance[-1]"],
    ] {
        assert!(link_with_feedback(&v, None, 0, &[], 1, names, true).is_err());
    }
    assert!(link_with_feedback(&v, None, 0, &[], 1, &["gl_ClipDistance"], false).is_err());
}

#[test]
fn packed_uv_and_separate_attribute_captures_preserve_inputs() {
    let source = "#version 300 es
        in vec2 p; in vec2 tex; out vec2 coord;
        void main(){coord=tex.yx;gl_Position=vec4(p,0.0,1.0);}";
    let v = compile_uv_vertex(source).unwrap();
    let p = link_with_feedback(&v, None, 0, &[], 1, &["coord"], true).unwrap();
    assert_eq!(p.active_attribute(), None);
    assert_eq!(p.uv_attribute(), Some("tex"));
    let f = p.feedback().unwrap();
    assert_eq!(
        model(f.code(), &f.push(&[]).unwrap(), [7., 8., 3., 4.])[0].unwrap()[..2],
        [4., 3.]
    );
    let v = compile_uv_vertex(include_str!("../shaders/colored.vert")).unwrap();
    let p = link_with_feedback(&v, None, 0, &[], 1, &["fragColor", "fragTexCoord"], false).unwrap();
    let f = p.feedback().unwrap();
    assert_eq!(p.uniform_words(), 0);
    let color = [7., 8., 3., 4.];
    let out = model_all(
        f.code(),
        &f.push(&[]).unwrap(),
        [[91.; 4], [12., 23., 0., 1.], color],
    );
    assert_eq!(out[0], Some(color));
    assert_eq!(out[1].unwrap()[..2], [12., 23.]);
}
