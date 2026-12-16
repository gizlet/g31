use super::*;

fn target(n: u64) -> Target {
    Target {
        outputs: Outputs {
            file: 1,
            color: n,
            depth: Some(n + 1),
        },
        generation: n,
        depth_generation: Some(n + 1),
        size: [320, 240],
        offset: 0,
        stride: 1280,
        aspects: (true, true),
    }
}

#[test]
fn reuse_requires_the_complete_view_and_no_cross_plane_hazard() {
    let a = target(13);
    let b = target(15);
    let c = target(17);
    assert!(matches!(select([a].into_iter(), b), Action::Begin));
    assert!(matches!(select([a, b].into_iter(), a), Action::Append(0)));
    assert!(matches!(select([a, b].into_iter(), b), Action::Append(1)));
    for conflict in [
        c,
        target(14),
        Target { generation: 2, ..a },
        Target {
            depth_generation: Some(100),
            ..a
        },
        Target { offset: 64, ..a },
        Target { stride: 1344, ..a },
        Target {
            size: [319, 240],
            ..a
        },
        Target {
            aspects: (true, false),
            ..a
        },
        Target {
            outputs: Outputs {
                depth: b.outputs.depth,
                ..a.outputs
            },
            ..a
        },
        Target {
            outputs: Outputs {
                file: 2,
                ..a.outputs
            },
            ..a
        },
    ] {
        assert!(matches!(
            select([a, b].into_iter(), conflict),
            Action::Drain
        ));
    }
}

fn clear(red: u8) -> RectClear {
    RectClear {
        color: [red, 0, 0, 255],
        color_mask: 15,
        depth: Some(f32::from(red) / 255.),
        stencil: Some((red, 255)),
        scissor: None,
    }
}

#[test]
fn each_intermediate_clear_precedes_its_draws_and_keeps_depth_and_stencil() {
    let (_ctx, error) = capture::open([0, 1, 3]);
    let mut draws = Draws::default();
    for (n, red) in [(2, 101), (6, 102), (3, 103)] {
        begin(red.into());
        // SAFETY: all attributes are constant values in the owned test context.
        unsafe { arrays(TRIANGLES, 0, n * 3) };
        assert_eq!(error(), 0);
        current(|c| {
            assert!(draws.accepts([32, 32], &c.inputs));
            draws.reserve(1)?;
            draws.append(&mut c.inputs, vec![None], clear(red));
            assert!(!has_work(c));
            assert_eq!(c.inputs.operation_count(), 0);
            Ok(())
        });
    }
    assert_eq!(
        draws
            .packets
            .iter()
            .map(Packet::primitives)
            .collect::<Vec<_>>(),
        [2, 6, 3]
    );
    assert_eq!(draws.images.len(), 3);
    assert_eq!(draws.triangles, 11);
    // Per-triangle sentinels exercise exactly the same splice as real draws.
    let mut ops: Vec<_> = (0..11).map(|n| RenderOp::Clear(clear(n))).collect();
    draws.insert_clears(&mut ops).unwrap();
    let sequence: Vec<_> = ops
        .iter()
        .map(|o| {
            let RenderOp::Clear(rect) = o else {
                panic!("sentinel missing")
            };
            let n = rect.color[0];
            assert_eq!(rect.depth, clear(n).depth);
            assert_eq!(rect.stencil, Some((n, 255)));
            n
        })
        .collect();
    assert_eq!(sequence, [0, 1, 102, 2, 3, 4, 5, 6, 7, 103, 8, 9, 10]);
    assert_eq!(draws.insert_clears(&mut ops[..8].to_vec()), Err(LOST));
}

#[test]
fn budget_declines_without_consuming_the_current_pass() {
    let (_ctx, error) = capture::open([0, 1, 3]);
    begin(0xff000001);
    // SAFETY: the disabled arrays resolve to context-local constants.
    unsafe { arrays(TRIANGLES, 0, 6) };
    assert_eq!(error(), 0);
    current(|c| {
        let mut draws = Draws::default();
        assert!(draws.accepts([16, 16], &c.inputs));
        assert!(!draws.accepts([16384, 16384], &c.inputs));
        draws.bytes = MAX_BYTES;
        assert!(!draws.accepts([16, 16], &c.inputs));
        draws.bytes = 0;
        draws.triangles = MAX_TRIANGLES - 1;
        assert!(!draws.accepts([16, 16], &c.inputs));
        assert_eq!(c.inputs.pending.len(), 1);
        assert_eq!(c.inputs.operation_count(), 2);
        assert_eq!(c.inputs.clear, Some(0xff000001));
        Ok(())
    });
}
