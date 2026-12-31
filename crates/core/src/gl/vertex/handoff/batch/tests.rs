use super::*;

mod continuation;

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
    assert!(matches!(select([a].into_iter(), b, false), Action::Begin));
    assert!(matches!(
        select([a, b].into_iter(), a, false),
        Action::Append(0)
    ));
    assert!(matches!(
        select([a, b].into_iter(), b, false),
        Action::Append(1)
    ));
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
            select([a, b].into_iter(), conflict, false),
            Action::Drain
        ));
    }
}

#[test]
fn only_a_successful_continuation_can_carry_history_across_a_capacity_split() {
    let slots = OpenBatches::default();
    let a = target(13);
    let cost = Cost {
        ordinary: 140,
        clipped: 110,
        corners: 110,
        triangles: 2,
        packets: 1,
        bytes: 64,
    };
    let mut history = History::default();
    for _ in 0..4 {
        assert_eq!(history.observe(a, cost, [4, 5, 5]), Bound::Clipped);
    }
    assert!(slots.history.take().is_none());
    slots.history.set(Some(history));
    // The original four-pass window fills either schedule equally.
    slots.submit(true).unwrap();
    let mut observed = slots.history.take().unwrap();
    assert_eq!(observed.observe(a, cost, [4, 5, 5]), Bound::Ordinary);
    // Simulate an empty prefix after the target has been detached. If
    // the following reservation fails there is no replacement history.
    slots.history.set(Some(observed));
    slots.submit(false).unwrap();
    assert!(slots.history.take().is_none());
}

fn clear(red: u8) -> RectClear {
    RectClear {
        color: [red, 0, 0, 255].into(),
        color_mask: 15,
        depth: Some(f32::from(red) / 255.),
        stencil: Some((red, 255)),
        ..RectClear::default()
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
    draws.insert_clears(&mut ops, false).unwrap();
    let sequence: Vec<_> = ops
        .iter()
        .map(|o| {
            let RenderOp::Clear(rect) = o else {
                panic!("sentinel missing")
            };
            let n = rect.color.to_unorm()[0];
            assert_eq!(rect.depth, clear(n).depth);
            assert_eq!(rect.stencil, Some((n, 255)));
            n
        })
        .collect();
    assert_eq!(sequence, [0, 1, 102, 2, 3, 4, 5, 6, 7, 103, 8, 9, 10]);
    assert_eq!(
        draws.insert_clears(&mut ops[..8].to_vec(), false),
        Err(LOST)
    );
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
        assert_eq!(c.inputs.clear, Some([1, 0, 0, 255].into()));
        Ok(())
    });
}

fn texture_program() -> (capture::Session, extern "C" fn() -> u32) {
    let vs = "#version 300 es\nprecision highp float; in vec2 vertexPosition; in vec2 vertexTexCoord; out vec2 uv; void main(){uv=vertexTexCoord;gl_Position=vec4(vertexPosition,0.0,1.0);}";
    let fs="#version 300 es\nprecision highp float; in vec2 uv;uniform sampler2D a;uniform sampler2D b;uniform vec4 s;uniform vec4 t;uniform vec4 f;out vec4 color;
    void main(){vec2 x=uv*s.xy;vec2 y=uv*s.zw;vec4 c=texture(a,x+t.xy)+texture(a,x+t.zw)+texture(b,y+f.xy)+texture(b,y+f.zw);color=vec4(c.rgb*0.25,1.0);}";
    capture::open_program(0x30a0, [0, 1, 0], vs, fs, true)
}

#[test]
#[cfg_attr(
    not(debug_assertions),
    ignore = "release builds of g31-linux allow larger batches"
)]
fn extending_a_frozen_batch_requires_every_triangle_in_clip_and_keeps_the_old_stop() {
    let (_ctx, error) = texture_program();
    let points = [
        [-1f32, -1.],
        [1., -1.],
        [1., 1.],
        [-1., -1.],
        [1., 1.],
        [-1., 1.],
    ];
    let mut draws = Draws::default();
    let size = [640, 480];
    configure(size[0], size[1], true);
    // SAFETY: all six XY vertices remain live throughout all six draws.
    unsafe {
        attribute(0, 2, 0x1406, 0, 0, points.as_ptr().cast());
    }
    enabled(0);
    for n in 1..=6 {
        begin(n);
        // SAFETY: use the full client attribute range set above.
        unsafe { arrays(TRIANGLES, 0, 6) };
        assert_eq!(error(), 0);
        current(|c| {
            let i = &mut c.inputs;
            let (cost, limits) = Cost::estimate(size, i, false).unwrap();
            let (detailed, all) = Cost::estimate(size, i, true).unwrap();
            assert_eq!(all, [4, 5, 6]);
            assert_eq!(detailed.clipped, cost.clipped);
            assert!(detailed.corners < detailed.clipped);
            draws.corner_budget = false;
            assert_eq!(limits, [4, 5, 5]);
            assert_eq!((cost.triangles, cost.packets), (2, 1));
            assert!(cost.ordinary > cost.clipped);
            draws.clip_budget = false;
            draws.clear_work = false;
            assert_eq!(draws.accepts(size, i), n <= 3);
            draws.clear_work = true;
            assert_eq!(draws.accepts(size, i), n <= 4, "pass {n}");
            draws.clip_budget = true;
            assert_eq!(draws.accepts(size, i), n <= 5, "clipped pass {n}");
            draws.corner_budget = true;
            assert!(draws.accepts(size, i));
            if n == 6 {
                let save = i.pending[0].vertices[1][2][1];
                i.pending[0].vertices[1][2][1] = save.next_down();
                assert!(!draws.accepts(size, i));
                i.pending[0].vertices[1][2][1] = save;
            }
            if n == 4 || n == 5 {
                let save = i.pending[0].vertices[1][2][1];
                i.pending[0].vertices[1][2][1] = 1.001;
                assert!(!draws.accepts(size, i));
                assert!(Cost::estimate(size, i, false).is_none());
                i.pending[0].vertices[1][2][1] = save;
                let prior = draws.packets[0].vertices[0][0][0];
                draws.packets[0].vertices[0][0][0] = -2.;
                assert!(!draws.accepts(size, i));
                draws.packets[0].vertices[0][0][0] = prior;
            }
            if n < 6 {
                draws.reserve(1)?;
                draws.append(i, vec![None], clear(n as u8));
            } else {
                assert_eq!(i.pending.len(), 1);
                assert_eq!(draws.triangles, 10);
                assert_eq!(draws.clears.len(), 4);
            }
            Ok(())
        });
    }
}

// The CPU schedule keeps independent targets apart. Count every application
// quad, each in-stream clear and the first load clear of each physical job.
#[test]
#[cfg_attr(
    not(debug_assertions),
    ignore = "release builds of g31-linux allow larger batches"
)]
fn repeated_texture_draws_keep_their_clears_and_bound_the_recording_window() {
    let (_ctx, error) = texture_program();
    let points = [
        [-1f32, -1.],
        [1., -1.],
        [1., 1.],
        [-1., -1.],
        [1., 1.],
        [-1., 1.],
    ];
    let size = [640, 480];
    configure(size[0], size[1], true);
    // SAFETY: the array remains live through the last capture.
    unsafe { attribute(0, 2, 0x1406, 0, 0, points.as_ptr().cast()) };
    enabled(0);
    for (targets, pairs, clip_budget, corner_budget) in
        [(2, 6), (4, 8), (6, 6), (8, 8), (12, 12), (24, 24)]
            .into_iter()
            .flat_map(|(n, k)| {
                [
                    (n, k, false, false),
                    (n, k, true, false),
                    (n, if n <= 4 { 4 } else { k }, true, true),
                ]
            })
    {
        for retain in [false, true] {
            let mut pending = Vec::<(Target, Draws, u8)>::new();
            let mut actual = vec![Vec::new(); targets];
            let mut jobs = 0;
            let mut drain = |pending: &mut Vec<(Target, Draws, u8)>| {
                jobs += pending.len();
                for (key, draws, red) in pending.drain(..) {
                    let index = (key.outputs.color as usize - 1) / 2;
                    let out = &mut actual[index];
                    assert_eq!(draws.triangles, 2 * draws.packets.len());
                    assert_eq!(draws.packets.len(), 1 + draws.clears.len());
                    assert_eq!(draws.images.len(), draws.packets.len());
                    if corner_budget {
                        assert!(draws.packets.len() <= 6);
                        assert!(draws.triangles + 2 * draws.clears.len() <= MAX_TRIANGLES);
                    }
                    out.push(red);
                    for (i, (at, r)) in draws.clears.iter().enumerate() {
                        assert_eq!(*at, (i + 1) * 2);
                        assert_eq!(r.stencil, clear(r.color.to_unorm()[0]).stencil);
                        out.push(r.color.to_unorm()[0]);
                    }
                }
            };
            for frame in 0..24u8 {
                let mut next = target(1 + 2 * (frame as usize % targets) as u64);
                next.size = size;
                begin(u32::from(frame));
                // SAFETY: the recorded array spans all six vertices.
                unsafe { arrays(TRIANGLES, 0, 6) };
                assert_eq!(error(), 0);
                current(|c| {
                    let i = &mut c.inputs;
                    let (action, _) = choose(
                        pending.iter().map(|(t, d, _)| (*t, d)),
                        i,
                        next,
                        retain,
                        false,
                    )?;
                    let index = if let Action::Append(index) = action {
                        index
                    } else {
                        if matches!(action, Action::Drain) {
                            drain(&mut pending);
                        }
                        let fresh = Draws {
                            clear_work: true,
                            clip_budget,
                            corner_budget,
                            ..Draws::default()
                        };
                        assert!(fresh.accepts(size, i));
                        pending.push((next, fresh, frame));
                        pending.len() - 1
                    };
                    let draws = &mut pending[index].1;
                    draws.reserve(1)?;
                    draws.append(i, vec![None], clear(frame));
                    Ok(())
                });
            }
            drain(&mut pending);
            assert_eq!(
                jobs,
                if retain || targets == 2 { pairs } else { 24 },
                "targets={targets} retain={retain} clip={clip_budget} corners={corner_budget}"
            );
            for (index, stream) in actual.into_iter().enumerate() {
                let expected: Vec<_> = (index as u8..24).step_by(targets).collect();
                assert_eq!(stream, expected);
            }
        }
    }
}

#[test]
fn additional_targets_cannot_alias_a_tail_or_exceed_the_original_total_budgets() {
    let active: Vec<_> = (0..lane::MAX_TARGETS)
        .map(|i| target(2 * i as u64 + 1))
        .collect();
    let select_next = |next| select(active.iter().copied(), next, true);
    let tail = *active.last().unwrap();
    assert!(matches!(select_next(tail), Action::Append(i) if i == active.len() - 1));
    assert!(matches!(select_next(target(500)), Action::Drain));
    for alias in [
        target(tail.outputs.color - 1),
        target(tail.outputs.color + 1),
        Target {
            generation: 0,
            ..tail
        },
        Target {
            depth_generation: None,
            ..tail
        },
    ] {
        // At twelve distinct targets, space alone cannot trigger a drain.
        let current = active.iter().rev().take(12).copied();
        assert!(matches!(
            select(current.clone(), target(500), true),
            Action::Begin
        ));
        assert!(matches!(select(current, alias, true), Action::Drain));
    }
    let (_ctx, error) = capture::open([0, 1, 3]);
    begin(1);
    // SAFETY: constant attributes in a live test context.
    unsafe { arrays(TRIANGLES, 0, 6) };
    current(|c| {
        let i = &c.inputs;
        let mut full = Draws::default();
        let next = target(99);
        let decide = |d: &Draws| {
            choose(
                [(target(1), d), (target(5), d)].into_iter(),
                i,
                next,
                true,
                false,
            )
        };
        assert!(matches!(decide(&full)?, (Action::Begin, _)));
        full.bytes = MAX_BYTES - i.packet_bytes();
        assert!(matches!(decide(&full)?, (Action::Drain, _)));
        full.bytes = 0;
        full.triangles = MAX_TRIANGLES - 1;
        full.clears.push((1, clear(3)));
        assert!(matches!(decide(&full)?, (Action::Drain, _)));
        assert_eq!(i.pending.len(), 1);
        assert_eq!(i.operation_count(), 2);
        Ok(())
    });
    assert_eq!(error(), 0);
}

#[test]
#[cfg_attr(
    not(debug_assertions),
    ignore = "release builds of g31-linux allow larger batches"
)]
fn a_full_target_still_causes_an_internal_split_at_the_global_storage_limit() {
    let (_ctx, error) = texture_program();
    let points = [
        [-1f32, -1.],
        [1., -1.],
        [1., 1.],
        [-1., -1.],
        [1., 1.],
        [-1., 1.],
        [-1., -1.],
        [1., -1.],
        [1., 1.],
    ];
    let size = [640, 320];
    configure(size[0], size[1], true);
    // SAFETY: all nine vertices remain valid throughout the captures.
    unsafe { attribute(0, 2, 0x1406, 0, 0, points.as_ptr().cast()) };
    enabled(0);
    let mut pending = Vec::<(Target, Draws)>::new();
    for frame in 0..=54 {
        let mut next = target(1 + 2 * (frame % 9) as u64);
        next.size = size;
        begin(frame);
        unsafe { arrays(TRIANGLES, 0, 9) };
        assert_eq!(error(), 0);
        current(|c| {
            let i = &mut c.inputs;
            let (cost, limits) = Cost::estimate(size, i, true).unwrap();
            assert_eq!(limits, [4, 5, 6]);
            assert_eq!((cost.triangles, cost.packets), (3, 1));
            assert_eq!(lane::forecast_limit(cost, limits[2]), 9);
            let (action, external) =
                choose(pending.iter().map(|(t, d)| (*t, d)), i, next, true, false)?;
            if frame == 54 {
                // 9 * (6*3 + 5*2) = 252 resident triangles. Appending a
                // further pass would need 257. A global drain would also
                // fit the split, but it must not seal the history.
                assert!(!lane::fits(pending.iter().map(|(_, d)| d), i, true));
                assert!(!pending[0].1.accepts(size, i));
                assert!(matches!(action, Action::Drain));
                assert!(!external);
                return Ok(());
            }
            let at = match action {
                Action::Begin => {
                    let fresh = Draws {
                        clear_work: true,
                        clip_budget: true,
                        corner_budget: true,
                        ..Default::default()
                    };
                    assert!(fresh.accepts(size, i));
                    pending.push((next, fresh));
                    pending.len() - 1
                }
                Action::Append(index) => index,
                Action::Drain | Action::Continue(_) => panic!("early split at {frame}"),
            };
            let draws = &mut pending[at].1;
            draws.reserve(1)?;
            draws.append(i, vec![None], clear(frame as u8));
            Ok(())
        });
    }
}
