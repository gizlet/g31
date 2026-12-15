use super::*;
use g31_compiler::{
    glsl::geometry::compile,
    graphics::{self, Stage as ShaderStage},
};

pub(super) fn vertex(outputs: &[&str]) -> Program {
    let vs=graphics::compile_shader(ShaderStage::Vertex,
        "#version 330 core\nlayout(location=0)in vec2 p;uniform float z;void main(){gl_Position=vec4(p,z,1.);gl_PointSize=3.;}").unwrap();
    let fs = graphics::compile_shader(
        ShaderStage::Fragment,
        "#version 330 core\nout vec4 outColor;void main(){outColor=vec4(1.);}",
    )
    .unwrap();
    graphics::link_with_feedback(&vs, Some(&fs), 0, &[], 1, outputs, true).unwrap()
}

pub(super) fn check_graphs(shape: &Shape, steps: &[Stage<'_>]) {
    use g31_execution::Mapping;
    let mut device = crate::submit::faults::fixture().info().clone();
    device.thread_tls_alloc = 256;
    device.shader_present = 5;
    let map = |id: u32, bytes: u32| Mapping {
        handle: id,
        generation: u64::from(id),
        reservation: id.into(),
        file: 1,
        gpu_va: u64::from(id) << 28,
        size: bytes.into(),
        bda: false,
    };
    let arena = |a: Arena| map(index(a) as u32 + 5, shape.sizes[index(a)]);
    for s in steps {
        let plan = launch::Plan::compute(
            s.kernel,
            s.groups,
            &s.uniforms,
            &device,
            [s.input.offset, s.output.offset],
        )
        .unwrap();
        assert_eq!(
            (plan.input_bytes, plan.output_bytes),
            (s.input.bytes, s.output.bytes)
        );
        let src = arena(s.input.arena);
        let dst = arena(s.output.arena);
        let counter = s.kernel.uses_counter().then(|| map(4, 4));
        let (job, handles) = plan.checked_image(src, dst, counter).unwrap();
        let va = |at: usize| u64::from_le_bytes(job[at..at + 8].try_into().unwrap());
        assert_eq!(va(328), src.gpu_va + u64::from(s.input.offset));
        assert_eq!(va(320), dst.gpu_va + u64::from(s.output.offset));
        assert!(handles.contains(&src.handle) && handles.contains(&dst.handle));
        assert_eq!(handles.contains(&4), s.kernel.uses_counter());
        assert_eq!(
            handles.len(),
            4 + usize::from(s.kernel.uses_counter()) + usize::from(s.kernel.tls_per_thread() != 0)
        );
        if let Some(addr) = s.kernel.counter_offset() {
            assert_eq!(va(addr), counter.unwrap().gpu_va);
        }
        for (which, region, other) in [(src, s.input, dst), (dst, s.output, src)] {
            let bad = Mapping {
                size: u64::from(region.offset + region.bytes - 1),
                ..which
            };
            let result = if which == src {
                plan.checked_image(bad, other, counter)
            } else {
                plan.checked_image(other, bad, counter)
            };
            assert!(result.is_err());
        }
        assert!(
            plan.checked_image(
                src,
                Mapping {
                    reservation: src.reservation,
                    ..dst
                },
                counter
            )
            .is_err()
        );
    }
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
            if count == 17 {
                check_graphs(&shape, &steps);
            }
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
