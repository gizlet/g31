//! Exercise the same MRT cut decisions with an inert completion stream.
use super::*;
use crate::{BatchDraw, GeometryOutput, Primitive, Status, submit::faults, triangle::INPUT};
use g31_compiler::graphics::{self, Stage};

const BUDGET: Budget = Budget {
    active: 0b1011_0001,
    opaque: 0,
    depth: true,
    mode: SampleMode::Layered4,
    first: 0,
    next: 40,
};

fn slices(ops: &[MrtOp<'_>], barriers: &[usize], stepping: bool) -> Vec<(usize, usize)> {
    let mut slices = vec![];
    if !stepping {
        BUDGET
            .run(
                ops,
                &[] as &[&usize],
                barriers,
                |_| Ok(()),
                |batch, continued, count, _| {
                    assert_eq!(continued, !slices.is_empty());
                    slices.push((batch.len(), count));
                    Ok(slices.len())
                },
            )
            .unwrap();
        return slices;
    }
    let mut cursor = StreamCursor::default();
    let device = faults::fixture();
    let mut previous: Option<Fence> = None;
    loop {
        let kind = Kind::Mrt {
            samples: 4,
            barriers: barriers.len(),
        };
        let key = Identity::new(&device, kind, &[], None, false, ops.len());
        let rebuilt = ops.to_vec();
        let result = cursor
            .advance(key, previous.as_ref(), |pos, deps| {
                assert_eq!(deps.len(), usize::from(!slices.is_empty()));
                if deps.is_empty() {
                    BUDGET.validate(&rebuilt, barriers)?;
                }
                let (range, count) = BUDGET.cut(&rebuilt, barriers, !deps.is_empty(), pos, true)?;
                assert_eq!(range.start, slices.iter().map(|(n, _)| *n).sum::<usize>());
                slices.push((range.len(), count));
                Ok(faults::test_fence(&device, Status::Success))
            })
            .unwrap();
        let Some(f) = result else { break };
        previous = Some(f);
    }
    assert_eq!(slices.iter().map(|(n, _)| *n).sum::<usize>(), ops.len());
    slices
}

#[test]
fn sparse_restores_empty_segments_and_barriers_keep_synchronous_cut_points() {
    let mut ops = vec![
        MrtOp::Clear {
            clear: RectClear::default(),
            masks: [0; 8]
        };
        2210
    ];
    for (i, op) in ops.iter_mut().enumerate().take(548) {
        if i % 2 == 0 {
            *op = MrtOp::Clear {
                clear: RectClear {
                    depth: Some(0.5),
                    ..Default::default()
                },
                masks: [15; 8],
            };
        }
    }
    for (slice, barriers) in [
        (&ops[..0], &[][..]),
        (&ops[..0], &[0]),
        (&ops[..], &[0, 1, 2, 133, 492, 512, 2210]),
        (&ops[..], &[]),
        (&ops[548..], &[0, 1024, 1662]),
    ] {
        assert_eq!(
            slices(slice, barriers, true),
            slices(slice, barriers, false)
        );
    }
    assert_eq!(
        slices(&ops[..2], &[0, 1, 2], true),
        [(0, 0), (1, 48), (1, 40)]
    );
    assert_eq!(slices(&ops[548..], &[], true), [(1024, 0), (638, 40)]);
}

#[test]
fn gs_patch_cost_counts_contiguous_lanes_but_never_waits_inside_a_step() {
    let d = faults::fixture();
    let vs = graphics::compile_shader(
        Stage::Vertex,
        "#version 330 core\nlayout(location=0)in vec4 p;void main(){gl_Position=p;}",
    )
    .unwrap();
    let gs=g31_compiler::glsl::geometry::compile("#version 330 core\nlayout(points)in;layout(points,max_vertices=3)out;out vec4 tint;void main(){for(int i=0;i<3;++i){gl_Position=gl_in[0].gl_Position;gl_PointSize=2.;tint=vec4(float(i));EmitVertex();} EndPrimitive();}").unwrap();
    let fs = graphics::compile_shader(
        Stage::Fragment,
        "#version 330 core\nin vec4 tint;out vec4 a;void main(){a=tint;}",
    )
    .unwrap();
    let (_, program) =
        graphics::link_geometry(&vs, &gs, &fs, &[], &["gl_Position", "tint"], true).unwrap();
    let output = GeometryOutput::fixture(&d, 1, 65);
    let source = output.expanded(&program).unwrap();
    let item = |triangle| MrtOp::Expanded {
        draw: RasterDraw {
            extra: None,
            occlusion: None,
            draw: BatchDraw {
                program: &program,
                triangle: INPUT,
                uniforms: &[],
            },
            state: RasterState {
                primitive: Primitive::Points,
                programmable_point_size: true,
                ..Default::default()
            },
            texture: None,
        },
        blend: &[BlendMode::Replace; 8],
        masks: [15; 8],
        source: &source,
        triangle,
    };
    let contiguous: Vec<_> = (0..1040).map(|i| item(i % 65)).collect();
    assert_eq!(slices(&contiguous, &[], true), [(520, 520), (520, 560)]);
    assert_eq!(slices(&contiguous, &[], false), [(1024, 1024), (16, 56)]);
    let separate: Vec<_> = (0..65).map(|_| item(0)).collect();
    assert_eq!(
        slices(&separate, &[], true),
        [(16, 16), (16, 56), (16, 56), (16, 56), (1, 41)]
    );
    assert_eq!(
        slices(&separate[..17], &[0, 5, 17], true),
        [(0, 0), (5, 45), (12, 52)]
    );
    for change in 0..4 {
        let mut ops: Vec<_> = (0..33).map(item).collect();
        for op in ops.iter_mut().skip(1).step_by(2) {
            let MrtOp::Expanded { draw, .. } = op else {
                unreachable!()
            };
            match change {
                0 => draw.state.viewport = Some([0, 0, 16, 12]),
                1 => draw.state.scissor = Some([0, 0, 0, 1]),
                2 => draw.state.flip_y = !draw.state.flip_y,
                _ => draw.state.depth_range = [1., 0.],
            }
        }
        assert_eq!(slices(&ops, &[], true), [(16, 16), (16, 56), (1, 41)]);
    }
}
