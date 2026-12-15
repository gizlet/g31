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
