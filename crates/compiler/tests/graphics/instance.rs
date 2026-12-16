use super::{Stage, compile_shader, link, model};
use g31_compiler::graphics::{compile_compat_fragment, compile_compat_vertex, link_with_feedback};

#[test]
fn gl_instance_signed_conversion_is_explicit_and_independent_of_primitive_and_vk_slots() {
    for version in ["140", "150 core", "330 core", "300 es", "310 es", "320 es"] {
        let es = version.ends_with(" es");
        let prefix = format!(
            "#version {version}\n{}",
            if es { "precision highp float;" } else { "" }
        );
        let v = format!(
            "{prefix}in vec2 position;out vec2 ordinal;
            void main(){{gl_Position=vec4(position.x+float(gl_InstanceID),position.y,0.0,1.0);
            ordinal=vec2(float(gl_InstanceID),float(gl_InstanceID));}}"
        );
        let primitive = matches!(version, "330 core" | "320 es");
        let f = format!(
            "{prefix}in vec2 ordinal;out vec4 result;void main(){{result=vec4(ordinal,{},1.0);}}",
            if primitive {
                "float(gl_PrimitiveID)"
            } else {
                "0.0"
            }
        );
        let (v, f) = if version == "140" {
            (compile_compat_vertex(&v), compile_compat_fragment(&f))
        } else {
            (
                compile_shader(Stage::Vertex, &v),
                compile_shader(Stage::Fragment, &f),
            )
        };
        let p = link(&v.unwrap(), &f.unwrap()).unwrap();
        assert!(p.reads_instance_id());
        assert_eq!(p.reads_primitive_id(), primitive);
        assert_eq!(p.draw_slots(), [None; 3]);
        assert_eq!(p.uniform_words(), 0);
        assert!(p.uniforms().is_empty());
        assert!(p.push(Stage::Vertex, [64; 2], &[]).is_err());
        assert!(
            p.push_for_primitive(Stage::Vertex, [64; 2], &[], 7)
                .is_err()
        );
        assert!(p.push_for_instance([64; 2], &[], 1 << 31).is_err());
        let (vertex, fragment) = p.code().split_at(p.fragment_entry());
        for id in [
            0,
            1,
            2,
            77,
            0xffffff,
            0x1000000,
            0x1000001,
            0x1000002,
            i32::MAX as u32,
        ] {
            let vp = p.push_for_instance([64; 2], &[], id).unwrap();
            assert_eq!(vp[6], id);
            let out = model(vertex, &vp, [-0.75, 0., 0., 1.]);
            if id < 100 {
                assert_eq!(out[0], Some([8. + 32. * id as f32, 32., 0.5, 1.]));
            }
            let bits = out[1].unwrap();
            assert_eq!(bits[..2], [id as f32; 2]);
            let fp = p
                .push_for_primitive(Stage::Fragment, [64; 2], &[], 9)
                .unwrap();
            assert_eq!(
                model(fragment, &fp, bits)[0],
                Some([id as f32, id as f32, if primitive { 9. } else { 0. }, 1.])
            );
        }
    }
}

#[test]
fn instance_id_rejects_invalid_dialects_types_and_unsupported_consumers() {
    let body = "in vec2 p;void main(){gl_Position=vec4(p,float(gl_InstanceID),1.0);}";
    for version in ["130", "120", "100"] {
        let input = if version == "130" { "in" } else { "attribute" };
        let shader = format!("#version {version}\n{}", body.replacen("in", input, 1));
        assert!(compile_shader(Stage::Vertex, &shader).is_err(), "{shader}");
    }
    for expr in [
        "gl_InstanceID",
        "float(gl_InstanceIndex)",
        "float(gl_InstanceID+1)",
        "float(gl_InstanceID,0.0)",
        "float(gl_VertexID)",
    ] {
        let shader = format!(
            "#version 330 core\n{}",
            body.replace("float(gl_InstanceID)", expr)
        );
        assert!(compile_shader(Stage::Vertex, &shader).is_err(), "{shader}");
    }
    let f = "#version 330 core\nout vec4 c;void main(){c=vec4(float(gl_InstanceID));}";
    assert!(compile_shader(Stage::Fragment, f).is_err());
    let src = format!("#version 330 core\n{body}");
    let v = compile_shader(Stage::Vertex, &src).unwrap();
    let f = compile_shader(
        Stage::Fragment,
        "#version 330 core\nout vec4 c;void main(){c=vec4(1.0);}",
    )
    .unwrap();
    for fragment in [Some(&f), None] {
        assert!(link_with_feedback(&v, fragment, 0, &[], 1, &["gl_Position"], true).is_err());
    }
    assert!(link(&v, &f).unwrap().polygon().is_none());
    let v = compile_shader(
        Stage::Vertex,
        "#version 330 core\nin vec2 p;void main(){
        float dead=float(gl_InstanceID);gl_Position=vec4(p,0.0,1.0);}",
    )
    .unwrap();
    let p = link(&v, &f).unwrap();
    assert!(!p.reads_instance_id());
    p.push(Stage::Vertex, [32; 2], &[]).unwrap();
    assert!(p.polygon().is_some());
}
