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

#[test]
fn only_a_successful_continuation_can_carry_history_across_a_capacity_split() {
    let mut slots = OpenBatches::default();
    let a = target(13);
    let cost = Cost {
        ordinary: 140,
        clipped: 110,
        triangles: 2,
        packets: 1,
        bytes: 64,
    };
    let mut history = History::default();
    for _ in 0..4 {
        assert!(history.observe(a, cost, 4, 5));
    }
    let cell = slots.history.get_or_insert_with(Default::default);
    cell.set(history);
    // The original four-pass window fills either schedule equally.
    slots.submit(true).unwrap();
    let mut observed = slots.history.as_ref().unwrap().get();
    assert!(!observed.observe(a, cost, 4, 5));
    // Simulate an empty prefix after the target has been detached. If
    // the following reservation fails there is no replacement history.
    slots.submit(false).unwrap();
    assert!(slots.history.as_ref().unwrap().get().observe(a, cost, 4, 5));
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

#[test]
fn extending_a_frozen_batch_requires_every_triangle_in_clip_and_keeps_the_old_stop() {
    let vs = "#version 300 es\nprecision highp float; in vec2 vertexPosition; in vec2 vertexTexCoord; out vec2 uv; void main(){uv=vertexTexCoord;gl_Position=vec4(vertexPosition,0.0,1.0);}";
    let fs="#version 300 es\nprecision highp float; in vec2 uv;uniform sampler2D a;uniform sampler2D b;uniform vec4 s;uniform vec4 t;uniform vec4 f;out vec4 color;
    void main(){vec2 x=uv*s.xy;vec2 y=uv*s.zw;vec4 c=texture(a,x+t.xy)+texture(a,x+t.zw)+texture(b,y+f.xy)+texture(b,y+f.zw);color=vec4(c.rgb*0.25,1.0);}";
    let (_ctx, error) = capture::open_program(0x30a0, [0, 1, 0], vs, fs, true);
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
            let (cost, normal, clipped) = Cost::estimate(size, i).unwrap();
            assert_eq!((normal, clipped), (4, 5));
            assert_eq!((cost.triangles, cost.packets), (2, 1));
            assert!(cost.ordinary > cost.clipped);
            draws.clip_budget = false;
            draws.clear_work = false;
            assert_eq!(draws.accepts(size, i), n <= 3);
            draws.clear_work = true;
            assert_eq!(draws.accepts(size, i), n <= 4, "pass {n}");
            draws.clip_budget = true;
            assert_eq!(draws.accepts(size, i), n <= 5, "clipped pass {n}");
            if n == 4 || n == 5 {
                let save = i.pending[0].vertices[1][2][1];
                i.pending[0].vertices[1][2][1] = 1.001;
                assert!(!draws.accepts(size, i));
                assert!(Cost::estimate(size, i).is_none());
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
