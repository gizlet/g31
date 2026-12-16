//! Exercise actual command entry points, admission and fence ordering. The
//! fake gather records the GPU request only. It never maps client data.
use super::*;
mod bind2;
pub(super) mod indirect;
use g31_abi::{GATHER_OFFSET, GraphicsIndexed, VertexGather};
use vk::{BufferUsageFlags as Usage, IndexType as Index};

pub(super) extern "C" fn table() -> *const Graphics {
    static TABLE: OnceLock<GraphicsIndexed> = OnceLock::new();
    ptr::from_ref(TABLE.get_or_init(|| {
        // SAFETY: the negotiated table is immutable and contains only
        // callbacks. Ordinary jobs use the same recorder as the short table.
        let mut t = unsafe { ptr::read(original().graphics_indexed().unwrap()) };
        t.base.base.submit = draw1;
        t.base.base.submit4 = draw4;
        t.gather = gather;
        t
    }))
    .cast()
}

unsafe extern "C" fn gather(
    device: Token,
    indices: Token,
    vertices: Token,
    scratch: Token,
    request: *const VertexGather,
) -> Token {
    let call = Call::Gather {
        indices: indices.addr(),
        vertices: vertices.addr(),
        scratch: scratch.addr(),
        request: unsafe { request.read() },
    };
    unsafe { post(device, call) }
}

struct Indices<'a>(&'a ash::Device, vk::Buffer);
impl<'a> Indices<'a> {
    fn new(c: &'a Client, size: u64, binding: Option<(vk::DeviceMemory, u64)>) -> Self {
        unsafe {
            let b =
                c.d.create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(size)
                        .usage(Usage::INDEX_BUFFER),
                    None,
                )
                .unwrap();
            if let Some((m, start)) = binding {
                c.d.bind_buffer_memory(b, m, start).unwrap();
            }
            Self(&c.d, b)
        }
    }
    fn shared(c: &'a Client) -> Self {
        Self::new(c, 24, Some((c.memory, 512)))
    }
}
impl Drop for Indices<'_> {
    fn drop(&mut self) {
        unsafe {
            self.0.destroy_buffer(self.1, None);
        }
    }
}

fn indexed(samples: Samples) -> Client {
    Client::configured(true, 24, 4, samples, None, true)
}

#[test]
fn indexed_then_partial_direct_then_indexed_reuses_the_large_stream_with_distinct_offsets() {
    for samples in [Samples::TYPE_1, Samples::TYPE_4] {
        let app = indexed(samples);
        let d = &app.d;
        let ib = Indices::shared(&app);
        app.commands(|cmd| unsafe {
            d.cmd_bind_index_buffer(cmd, ib.1, 2, Index::UINT16);
            d.cmd_draw_indexed(cmd, 3, 2, 2, -15, 47);
            d.cmd_draw(cmd, 3, 1, 1, 0);
            d.cmd_bind_index_buffer(cmd, ib.1, 4, Index::UINT32);
            d.cmd_draw_indexed(cmd, 4, 1, 1, 7, 9);
        })
        .unwrap();
        app.run().unwrap();
        let log = app.log.lock().unwrap();
        assert!(!log.raced);
        let Call::Gather { scratch, .. } = log.calls[0] else {
            panic!()
        };
        let src = app.source();
        assert_ne!(scratch, src);
        let gather = |width, index_offset, base| Call::Gather {
            indices: src,
            vertices: src,
            scratch,
            request: VertexGather {
                index_offset,
                vertex_offset: 132,
                vertex_bytes: 20,
                width,
                count: 3,
                base,
                attribute: 4,
                stride: 4,
                robust: 1,
            },
        };
        let draw = |start, clear| Call::Draw {
            source: scratch,
            start,
            stride: 8,
            count: 3,
            clear,
            mask: if samples == Samples::TYPE_4 { 5 } else { 1 },
            alpha: u32::from(samples == Samples::TYPE_4),
        };
        assert_eq!(
            log.calls,
            [
                gather(2, 518, -15),
                draw(GATHER_OFFSET, Some(CLEAR)),
                draw(GATHER_OFFSET, None),
                Call::Fill(scratch, 0, 24, 0),
                Call::Copy(src, 140, scratch, 0, 8),
                Call::Copy(src, 144, scratch, 8, 8),
                draw(0, None),
                gather(4, 520, 7),
                draw(GATHER_OFFSET, None),
            ]
        );
    }
}

#[test]
fn simultaneous_submissions_keep_both_scratch_sizes_private_to_each_admission() {
    let app = indexed(Samples::TYPE_1);
    let d = &app.d;
    let ib = Indices::shared(&app);
    app.commands(|cmd| unsafe {
        d.cmd_draw(cmd, 3, 1, 1, 0);
        d.cmd_bind_index_buffer(cmd, ib.1, 2, Index::UINT16);
        d.cmd_draw_indexed(cmd, 3, 1, 0, 0, 0);
        d.cmd_draw(cmd, 3, 1, 1, 0);
    })
    .unwrap();
    let log = app.log.clone();
    log.lock().unwrap().stall = true;
    app.submit().unwrap();
    app.submit().unwrap();
    {
        let mut state = log.lock().unwrap();
        state.stall = false;
        assert_eq!(state.allocations, 6); // source, destination and two sizes per submit
    }
    unsafe {
        d.queue_wait_idle(app.q).unwrap();
    }
    let calls = log.lock().unwrap().calls.clone();
    let mut allocations = Vec::new();
    assert_eq!(calls.len(), 20);
    for pass in calls.as_chunks::<10>().0 {
        let Call::Fill(first, 0, 24, 0) = pass[0] else {
            panic!()
        };
        let Call::Gather { scratch, .. } = pass[4] else {
            panic!()
        };
        assert_ne!(first, scratch);
        assert!(matches!(pass[3],Call::Draw{source,clear:Some(CLEAR),..} if source==first));
        assert!(
            matches!(pass[5],Call::Draw{source,start:GATHER_OFFSET,clear:None,..} if source==scratch)
        );
        assert_eq!(pass[6], Call::Fill(scratch, 0, 24, 0));
        assert!(matches!(pass[9],Call::Draw{source,start:0,clear:None,..} if source==scratch));
        allocations.extend([first, scratch]);
    }
    allocations.sort_unstable();
    allocations.dedup();
    assert_eq!(allocations.len(), 4);
    drop(ib);
    drop(app);
    let state = log.lock().unwrap();
    assert_eq!((state.active, state.allocations), (0, 0));
    assert!(!state.raced);
}

#[test]
fn reject_missing_unbound_foreign_and_mistyped_indices_before_admission() {
    for case in 0..8 {
        let app = indexed(Samples::TYPE_1);
        let other = indexed(Samples::TYPE_1);
        let foreign = Indices::shared(&other);
        let unbound = Indices::new(&app, 24, None);
        let ib = Indices::shared(&app);
        let d = &app.d;
        let record = app.commands(|cmd| unsafe {
            match case {
                0 => (), // no index binding
                1 => d.cmd_bind_index_buffer(cmd, unbound.1, 0, Index::UINT16),
                2 => d.cmd_bind_index_buffer(cmd, foreign.1, 0, Index::UINT16),
                3 => d.cmd_bind_index_buffer(cmd, app.src, 0, Index::UINT16), // VERTEX only
                4 => d.cmd_bind_index_buffer(cmd, ib.1, 0, Index::UINT8_EXT),
                5 => d.cmd_bind_index_buffer(cmd, ib.1, 1, Index::UINT16),
                6 => d.cmd_bind_index_buffer(cmd, ib.1, 2, Index::UINT32),
                _ => d.cmd_bind_index_buffer(cmd, ib.1, 24, Index::UINT16),
            }
            d.cmd_draw_indexed(cmd, 3, 1, 0, 0, 0);
        });
        assert!(record.is_err(), "invalid binding {case}");
        assert!(app.log.lock().unwrap().calls.is_empty());
    }
    let old = Client::new(true, 24, 4, Samples::TYPE_1, None);
    let ib = Indices::shared(&old);
    assert_eq!(
        old.commands(|cmd| unsafe { old.d.cmd_bind_index_buffer(cmd, ib.1, 0, Index::UINT16) }),
        Err(UNSUPPORTED)
    );
}

#[test]
fn command_bounds_include_incomplete_triangles_and_reject_target_overlap() {
    for (first, count, offset) in [(u32::MAX, 3, 0), (0, u32::MAX, 0), (0, 4, 12), (1, 3, 12)] {
        let app = indexed(Samples::TYPE_1);
        let ib = Indices::shared(&app);
        assert_eq!(
            app.commands(|cmd| unsafe {
                app.d
                    .cmd_bind_index_buffer(cmd, ib.1, offset, Index::UINT32);
                app.d.cmd_draw_indexed(cmd, count, 1, first, -4, 9);
            }),
            Err(INVALID)
        );
        assert!(app.log.lock().unwrap().calls.is_empty());
    }
    let app = indexed(Samples::TYPE_1);
    let ib = Indices::new(&app, 24, Some((app.backing, 0)));
    assert_eq!(
        app.commands(|cmd| unsafe {
            app.d.cmd_bind_index_buffer(cmd, ib.1, 0, Index::UINT16);
            app.d.cmd_draw_indexed(cmd, 3, 1, 0, 0, 0);
        }),
        Err(INVALID)
    );
}

#[test]
fn stale_index_handle_cannot_replay_through_a_live_alias() {
    let app = indexed(Samples::TYPE_1);
    let ib = Indices::shared(&app);
    app.commands(|cmd| unsafe {
        app.d.cmd_bind_index_buffer(cmd, ib.1, 0, Index::UINT32);
        app.d.cmd_draw_indexed(cmd, 3, 1, 3, 0, 0);
    })
    .unwrap();
    app.run().unwrap();
    drop(ib);
    let _replacement = Indices::shared(&app);
    assert!(app.submit().is_err());
    assert_eq!(app.log.lock().unwrap().calls.len(), 2);
}

#[test]
fn failed_gather_or_draw_stops_later_commands_and_releases_scratch() {
    for fail_step in [1, 2, 3] {
        let app = indexed(Samples::TYPE_1);
        let ib = Indices::shared(&app);
        app.commands(|cmd| unsafe {
            app.d.cmd_bind_index_buffer(cmd, ib.1, 0, Index::UINT32);
            app.d.cmd_draw_indexed(cmd, 3, 2, 0, -2, 0);
        })
        .unwrap();
        let log = app.log.clone();
        log.lock().unwrap().fail_alloc = true;
        assert_eq!(app.submit(), Err(OOM));
        {
            let mut state = log.lock().unwrap();
            assert!(state.calls.is_empty());
            assert_eq!(state.allocations, 2);
            state.fail_alloc = false;
            state.fail_step = fail_step;
        }
        assert_eq!(app.run(), Err(LOST));
        drop(ib);
        drop(app);
        let state = log.lock().unwrap();
        assert_eq!(state.calls.len(), fail_step);
        assert_eq!((state.allocations, state.active), (0, 0));
    }
}

#[test]
fn consecutive_indexed_commands_and_replays_each_own_their_gather() {
    for (samples, robust) in [
        (Samples::TYPE_1, false),
        (Samples::TYPE_1, true),
        (Samples::TYPE_4, true),
    ] {
        let app = Client::configured(robust, 96, 12, samples, None, true);
        let ib = Indices::new(&app, 2112, Some((app.memory, 512)));
        let d = &app.d;
        app.commands(|cmd| unsafe {
            d.cmd_bind_index_buffer(cmd, ib.1, 0, Index::UINT16);
            // Same range, state and arguments. The second API draw must
            // still schedule its own gather, even with no intervening op.
            for _ in 0..2 {
                d.cmd_draw_indexed(cmd, 1056, 68, 0, 0, 9);
            }
        })
        .unwrap();
        for _ in 0..2 {
            app.run().unwrap();
            let calls = std::mem::take(&mut app.log.lock().unwrap().calls);
            assert_eq!(calls.len(), 138);
            for (batch, group) in calls.as_chunks::<69>().0.iter().enumerate() {
                let Call::Gather {
                    request, scratch, ..
                } = group[0]
                else {
                    panic!()
                };
                assert_eq!(
                    (request.width, request.count, request.robust),
                    (2, 1056, u32::from(robust))
                );
                for (n, cmd) in group[1..].iter().enumerate() {
                    assert!(
                        matches!(cmd,Call::Draw{source,start:GATHER_OFFSET,stride:8,count:1056,clear,..}
                        if *source==scratch&&*clear==(batch==0&&n==0).then_some(CLEAR))
                    );
                }
            }
            assert!(!app.log.lock().unwrap().raced);
        }
    }
}

#[test]
fn indexed_slices_and_same_allocation_targets_keep_all_gathers() {
    let app = indexed(Samples::TYPE_1);
    let d = &app.d;
    let memory = unsafe {
        d.allocate_memory(
            &vk::MemoryAllocateInfo::default().allocation_size(8192),
            None,
        )
        .unwrap()
    };
    let ib = Indices::new(&app, 6144, Some((memory, 0)));
    app.commands(|cmd| unsafe {
        d.cmd_bind_index_buffer(cmd, ib.1, 0, Index::UINT16);
        d.cmd_draw_indexed(cmd, 3072, 3, 0, 0, 0);
    })
    .unwrap();
    app.run().unwrap();
    let calls = std::mem::take(&mut app.log.lock().unwrap().calls);
    assert_eq!(calls.len(), 12);
    for (i, pair) in calls.as_chunks::<2>().0.iter().enumerate() {
        let Call::Gather { request, .. } = pair[0] else {
            panic!()
        };
        let (n, off) = if i % 2 == 0 { (3066, 0) } else { (6, 6132) };
        assert_eq!((request.count, request.index_offset), (n, off));
        assert!(matches!(pair[1],Call::Draw{count,..} if count==n));
    }
    drop(ib);
    unsafe { d.free_memory(memory, None) };
    let app = Client::configured(true, 24, 4, Samples::TYPE_1, Some(2048), true);
    let ib = Indices::shared(&app);
    app.commands(|cmd| unsafe {
        app.d.cmd_bind_index_buffer(cmd, ib.1, 0, Index::UINT16);
        app.d.cmd_draw_indexed(cmd, 3, 2, 0, 0, 0);
    })
    .unwrap();
    app.run().unwrap();
    let calls = std::mem::take(&mut app.log.lock().unwrap().calls);
    assert!(matches!(
        &calls[..],
        [
            Call::Gather { .. },
            Call::Draw { .. },
            Call::Gather { .. },
            Call::Draw { .. }
        ]
    ));
}

#[test]
fn a_fill_between_draws_forces_another_gather_before_raster() {
    let app = indexed(Samples::TYPE_1);
    let d = &app.d;
    let ib = unsafe {
        let buffer = d
            .create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(24)
                    .usage(Usage::INDEX_BUFFER | Usage::TRANSFER_DST),
                None,
            )
            .unwrap();
        d.bind_buffer_memory(buffer, app.memory, 512).unwrap();
        Indices(d, buffer)
    };
    app.commands(|cmd| unsafe {
        use vk::{AccessFlags as Access, PipelineStageFlags as Stage};
        d.cmd_bind_index_buffer(cmd, ib.1, 0, Index::UINT32);
        d.cmd_draw_indexed(cmd, 3, 2, 0, 0, 0);
        d.cmd_end_rendering(cmd);
        let barrier = |from, to, src, dst| {
            d.cmd_pipeline_barrier(
                cmd,
                from,
                to,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(src)
                    .dst_access_mask(dst)],
                &[],
                &[],
            );
        };
        barrier(
            Stage::VERTEX_INPUT,
            Stage::TRANSFER,
            Access::INDEX_READ,
            Access::TRANSFER_WRITE,
        );
        d.cmd_fill_buffer(cmd, ib.1, 0, 12, 1);
        barrier(
            Stage::TRANSFER,
            Stage::VERTEX_INPUT,
            Access::TRANSFER_WRITE,
            Access::INDEX_READ,
        );
        let attachments = [vk::RenderingAttachmentInfo::default()
            .image_view(app.view)
            .image_layout(Layout::GENERAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE)];
        d.cmd_begin_rendering(
            cmd,
            &vk::RenderingInfo::default()
                .render_area(AREA)
                .layer_count(1)
                .color_attachments(&attachments),
        );
        d.cmd_draw_indexed(cmd, 3, 2, 0, 0, 0);
    })
    .unwrap();
    app.run().unwrap();
    let calls = std::mem::take(&mut app.log.lock().unwrap().calls);
    assert!(
        matches!(
            &calls[..],
            [
                Call::Gather { .. },
                Call::Draw {
                    clear: Some(CLEAR),
                    ..
                },
                Call::Draw { clear: None, .. },
                Call::Fill(_, 512, 12, 1),
                Call::Gather { .. },
                Call::Draw { clear: None, .. },
                Call::Draw { clear: None, .. }
            ]
        ),
        "{calls:?}"
    );
    assert!(!app.log.lock().unwrap().raced);
}
