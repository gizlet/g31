use super::*;

#[test]
#[cfg_attr(
    not(debug_assertions),
    ignore = "release builds of g31-linux allow larger batches"
)]
fn only_the_newest_segment_stays_open_and_each_keeps_its_load_clear() {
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
    // SAFETY: all six vertices stay live through the last capture.
    unsafe { attribute(0, 2, 0x1406, 0, 0, points.as_ptr().cast()) };
    enabled(0);
    let targets = [target(1), target(3)].map(|t| Target {
        size,
        stride: 4 * size[0],
        ..t
    });
    let mut lanes: [Vec<(Target, Draws, u8)>; 2] = Default::default();
    for frame in 0..24u8 {
        begin(frame.into());
        // SAFETY: the enabled array contains six XY vertices.
        unsafe { arrays(TRIANGLES, 0, 6) };
        assert_eq!(error(), 0);
        let slot = usize::from(frame % 2);
        let next = targets[slot];
        current(|c| {
            let i = &mut c.inputs;
            let entries = lanes.iter().flatten().map(|(t, d, _)| (*t, d));
            let (action, external) = choose(entries.clone(), i, next, true, true)?;
            assert!(!external);
            let at = lanes[0].len() * slot + lanes[slot].len();
            match (frame, &action) {
                (0 | 1, Action::Begin) => (),
                (12 | 13, Action::Continue(index)) => {
                    assert_eq!(index + 1, at);
                    // A disabled diagnostic still calls for an immediate split.
                    assert!(matches!(
                        choose(entries, i, next, true, false)?,
                        (Action::Drain, false)
                    ));
                }
                (_, Action::Append(index)) if frame > 1 && !matches!(frame, 12 | 13) => {
                    assert_eq!(index + 1, at);
                }
                _ => panic!("unexpected segment selection at frame {frame}"),
            }
            if !matches!(action, Action::Append(_)) {
                let fresh = Draws {
                    clear_work: true,
                    clip_budget: true,
                    corner_budget: true,
                    ..Default::default()
                };
                assert!(fresh.accepts(size, i));
                lanes[slot].push((next, fresh, frame));
            }
            let d = &mut lanes[slot].last_mut().unwrap().1;
            d.reserve(1)?;
            d.append(i, vec![None], clear(frame));
            Ok(())
        });
    }
    // Each joined target has 24 original triangles and 11 explicit
    // clears. The original per-segment clear at each head is a load.
    for lane in &lanes {
        assert_eq!(
            bands::capacity(lane.iter().map(|(t, d, _)| (*t, d))),
            Some(35)
        );
        let (a, d, _) = &lane[0];
        assert_eq!(
            bands::capacity([(*a, d), (Target { offset: 64, ..*a }, d)].into_iter()),
            None
        );
        // Five full segments expand to 118 triangles, six require 142.
        assert_eq!(bands::capacity(std::iter::repeat_n((*a, d), 5)), Some(89));
        assert_eq!(bands::capacity(std::iter::repeat_n((*a, d), 6)), None);
    }
    for (slot, lane) in lanes.into_iter().enumerate() {
        assert_eq!(lane.len(), 2);
        let mut order = Vec::new();
        for (_, d, first) in lane {
            assert_eq!(d.packets.len(), 6);
            assert_eq!(d.triangles + 2 * d.clears.len(), 22);
            order.push(first);
            for (i, (at, op)) in d.clears.iter().enumerate() {
                assert_eq!(*at, (i + 1) * 2);
                order.push(op.color.to_unorm()[0]);
            }
        }
        assert_eq!(order, (slot as u8..24).step_by(2).collect::<Vec<_>>());
    }
}

#[test]
fn segment_limits_and_conflicts_drain_before_consuming_the_packet() {
    let (_ctx, error) = capture::open([0, 1, 3]);
    begin(0xff000001);
    // SAFETY: the disabled arrays resolve to constant attributes.
    unsafe { arrays(TRIANGLES, 0, 6) };
    current(|c| {
        let i = &c.inputs;
        let a = target(1);
        let full = Draws {
            bytes: MAX_BYTES,
            ..Draws::default()
        };
        let empty = Draws::default();
        let choose_next = |b: &Draws, n, t| {
            let prior = std::iter::repeat_n((a, b), n);
            choose(prior.chain([(a, &full)]), i, t, true, true)
        };
        assert!(matches!(
            choose_next(&empty, lane::MAX_TARGETS - 2, a)?,
            (Action::Continue(_), false)
        ));
        assert!(matches!(
            choose_next(&empty, lane::MAX_TARGETS - 1, a)?,
            (Action::Drain, true)
        ));
        assert!(matches!(choose_next(&full, 1, a)?, (Action::Drain, true)));
        let busy = Draws {
            triangles: MAX_TRIANGLES,
            ..Draws::default()
        };
        assert!(matches!(choose_next(&busy, 2, a)?, (Action::Drain, true)));
        for next in [
            target(2),
            Target {
                generation: 14,
                ..a
            },
            Target { offset: 64, ..a },
        ] {
            assert!(matches!(
                choose_next(&empty, 1, next)?,
                (Action::Drain, true)
            ));
        }
        assert_eq!(i.pending.len(), 1);
        assert_eq!(i.operation_count(), 2);
        assert_eq!(i.clear, Some([1, 0, 0, 255].into()));
        Ok(())
    });
    assert_eq!(error(), 0);
}
