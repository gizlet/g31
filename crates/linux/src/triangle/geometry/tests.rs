use super::*;
use g31_compiler::{
    glsl::geometry::compile,
    graphics::{self, Stage as ShaderStage},
};

fn vertex(outputs: &[&str]) -> Program {
    let vs=graphics::compile_shader(ShaderStage::Vertex,
        "#version 330 core\nlayout(location=0)in vec2 p;uniform float z;void main(){gl_Position=vec4(p,z,1.);gl_PointSize=3.;}").unwrap();
    let fs = graphics::compile_shader(
        ShaderStage::Fragment,
        "#version 330 core\nout vec4 outColor;void main(){outColor=vec4(1.);}",
    )
    .unwrap();
    graphics::link_with_feedback(&vs, Some(&fs), 0, &[], 1, outputs, true).unwrap()
}

#[test]
fn geometry_contract_covers_one_odd_and_full_grids_and_padded_compaction() {
    let v = vertex(&["gl_Position"]);
    let wrong = vertex(&["gl_Position", "gl_PointSize"]);
    for (kind, width, maximum) in [
        ("points", 1, 1),
        ("line_strip", 2, 9),
        ("triangle_strip", 3, 25),
    ] {
        let text = format!(
            "#version 330 core\nlayout(triangles) in;layout({kind},max_vertices={maximum})out;out vec4 tint;void main(){{for(int i=0;i<3;++i){{gl_Position=gl_in[0].gl_Position;tint=vec4(float(i));EmitVertex();}} EndPrimitive();}}"
        );
        let text = if width == 1 {
            text.replace("i<3", "i<1")
        } else {
            text
        };
        let shader = compile(&text).unwrap();
        for count in [
            1,
            2,
            3,
            7,
            16,
            17,
            511,
            if width == 1 { 65535 } else { 769 },
        ] {
            let p = Pipeline::new(&shader, count).unwrap();
            let vertices = 3 * count as usize;
            let shape = Shape::validate(&p, &v, 1, vertices).unwrap();
            let steps = p.stages(71, 17).unwrap();
            shape.schedule(&steps, 71, 17).unwrap();
            assert_eq!(shape.sizes[index(Arena::Input)], count * 48);
            assert_eq!(
                shape.sizes[index(Arena::Segments)],
                count * (p.segment_stride() + HEADER)
            );
            assert_eq!(
                shape.sizes[index(Arena::Vertices)],
                count
                    * VERTEX
                    * match width {
                        1 => 1,
                        2 => 16,
                        _ => 128,
                    }
            );
            assert!(Shape::validate(&p, &wrong, 1, vertices).is_err());
            assert!(Shape::validate(&p, &v, 2, vertices).is_err());
            assert!(Shape::validate(&p, &v, 1, vertices - 1).is_err());
            assert!(shape.schedule(&steps, 72, 17).is_err());
            assert!(shape.schedule(&steps, 71, 0).is_err());
            assert!(shape.schedule(&steps[1..], 71, 17).is_err());
            for i in 0..steps.len() {
                let mut bad = p.stages(71, 17).unwrap();
                bad[i].input.offset += 16;
                assert!(shape.schedule(&bad, 71, 17).is_err());
                let mut bad = p.stages(71, 17).unwrap();
                bad[i].output.bytes -= 4;
                assert!(shape.schedule(&bad, 71, 17).is_err());
                let mut bad = p.stages(71, 17).unwrap();
                bad[i].output.arena = bad[i].input.arena;
                assert!(shape.schedule(&bad, 71, 17).is_err());
                let mut bad = p.stages(71, 17).unwrap();
                bad[i].groups += 1;
                assert!(shape.schedule(&bad, 71, 17).is_err());
            }
            let mut bad = p.stages(71, 17).unwrap();
            bad[2].uniforms[0] = 0.;
            assert!(shape.schedule(&bad, 71, 17).is_err());
        }
    }
}

#[test]
fn submission_is_ordered_and_never_publishes_an_incomplete_prefix() {
    use std::cell::Cell;
    for failure in 0..=9 {
        let capture = Cell::new(0);
        let mut trace = Vec::new();
        let result = submit_chain(
            (1..=8).collect(),
            || {
                capture.set(capture.get() + 1);
                if failure == 0 {
                    Err(io::ErrorKind::Interrupted.into())
                } else {
                    Ok(0)
                }
            },
            |ordinal, prev, last| {
                assert_eq!(*prev + 1, ordinal);
                assert_eq!(last, ordinal == 8);
                trace.push(ordinal);
                if ordinal == failure {
                    Err(io::ErrorKind::WouldBlock.into())
                } else {
                    Ok(ordinal)
                }
            },
        );
        assert_eq!(trace, (1..=failure.min(8)).collect::<Vec<_>>());
        assert_eq!(capture.get(), 1);
        assert_eq!(result.ok(), (failure > 8).then_some(8));
    }
    assert!(
        submit_chain::<usize, usize>(
            vec![],
            || panic!("unexpected capture"),
            |_, _, _| panic!("unexpected stage")
        )
        .is_err()
    );
}
