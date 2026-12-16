//! Exercise the command PFNs and real queue retirement on the host.
//! Only static ABI fields are observable. No command BO is mapped.
use super::*;
mod count;
use g31_abi::{
    CountDraw, GraphicsCount, GraphicsDraw, GraphicsIndirect, GraphicsSampling, IndirectDraw,
};

pub(in crate::device::graphics::robust::tests) extern "C" fn table() -> *const Graphics {
    static TABLE: OnceLock<GraphicsCount> = OnceLock::new();
    ptr::from_ref(TABLE.get_or_init(|| GraphicsCount {
        submit_count,
        base: GraphicsIndirect {
            // SAFETY: the immutable fixture prefix contains only function pointers.
            base: unsafe { ptr::read(super::table().cast::<GraphicsIndexed>()) },
            submit_indirect: submit,
        },
    }))
    .cast()
}
unsafe extern "C" fn submit(
    device: Token,
    program: Token,
    draw: *const GraphicsDraw,
    command: *const IndirectDraw,
    sample: *const GraphicsSampling,
) -> Token {
    unsafe { capture(device, program, draw, command, sample, None) }
}
unsafe extern "C" fn submit_count(
    device: Token,
    program: Token,
    draw: *const GraphicsDraw,
    request: *const CountDraw,
    sample: *const GraphicsSampling,
) -> Token {
    let Some(r) = (unsafe { request.as_ref() }) else {
        return ptr::null_mut();
    };
    unsafe {
        capture(
            device,
            program,
            draw,
            &r.base,
            sample,
            Some((r.count_buffer.addr(), r.count_offset)),
        )
    }
}
unsafe fn capture(
    device: Token,
    program: Token,
    draw: *const GraphicsDraw,
    command: *const IndirectDraw,
    sample: *const GraphicsSampling,
    counter: Option<(usize, u64)>,
) -> Token {
    if program.is_null() || !sample.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: only this fixture installs the callback. Copy immutable
    // fields during the call, without retaining the borrowed records.
    unsafe {
        let (d, r) = (&*draw, &*command);
        post(
            device,
            Call::Indirect {
                counter,
                argument: r.arguments.addr(),
                at: r.argument_offset,
                draw: r.draw_index,
                enabled: r.first_instance,
                robust: r.robust,
                indices: r.indices.addr(),
                width: r.index_width,
                index_at: r.index_offset,
                index_bytes: r.index_bytes,
                vertex: d.vertices.addr(),
                vertex_at: d.vertex_offset,
                vertex_bytes: r.vertex_bytes,
                stride: d.vertex_stride,
                lane: r.first_lane,
                count: r.count,
                instance: r.instance,
                clear: !d.clear.is_null(),
            },
        )
    }
}

fn app(multi: bool, first: bool, robust: bool) -> Client {
    Client::with_indirect(
        robust,
        128,
        12,
        Samples::TYPE_1,
        None,
        true,
        Some([multi, first, false]),
    )
}

fn arguments(c: &Client, size: u64, bind: Option<(vk::DeviceMemory, u64)>) -> Indices<'_> {
    unsafe {
        let buffer =
            c.d.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(Usage::INDIRECT_BUFFER),
                None,
            )
            .unwrap();
        if let Some((memory, offset)) = bind {
            c.d.bind_buffer_memory(buffer, memory, offset).unwrap();
        }
        Indices(&c.d, buffer)
    }
}

#[test]
fn ranges_include_last_record_and_ignore_singleton_stride() {
    let range = graphics::indirect::range;
    for bytes in [16, 20] {
        for n in 0..=65u32 {
            for step in [0, 1, 4, 16, 20, 24, 28, u32::MAX] {
                let end = if n == 0 {
                    0
                } else {
                    12 + u64::from(n - 1) * u64::from(step) + bytes
                };
                let valid = n <= 64 && (n <= 1 || (step % 4 == 0 && u64::from(step) >= bytes));
                assert_eq!(range(end, 12, n, step, bytes, true).is_ok(), valid);
                assert_eq!(range(end, 12, n, step, bytes, false).is_ok(), n <= 1);
                if n != 0 {
                    assert!(range(end - 1, 12, n, step, bytes, true).is_err());
                }
            }
        }
        assert!(range(u64::MAX, u64::MAX - 3, 1, 0, bytes, true).is_err());
    }
}

#[test]
fn no_feature_or_invalid_source_never_reaches_the_private_abi() {
    for case in 0..13 {
        let c = if case == 0 {
            Client::configured(false, 128, 12, Samples::TYPE_1, None, true)
        } else {
            app(case != 1, false, false)
        };
        let other = app(true, true, false);
        let source = arguments(&c, 64, Some((c.memory, 512)));
        let unbound = arguments(&c, 64, None);
        let foreign = arguments(&other, 64, Some((other.memory, 512)));
        let ib = Indices::shared(&c);
        let d = &c.d;
        let result = c.commands(|cmd| unsafe {
            if case != 7 {
                d.cmd_bind_index_buffer(cmd, ib.1, 0, Index::UINT16);
            }
            let args = source.1;
            match case {
                0 => d.cmd_draw_indirect(cmd, args, 0, 1, 0),
                1 => d.cmd_draw_indirect(cmd, args, 0, 2, 16),
                2 => d.cmd_draw_indexed_indirect(cmd, args, 2, 1, 0),
                3 => d.cmd_draw_indexed_indirect(cmd, args, 0, 2, 16),
                4 => d.cmd_draw_indirect(cmd, args, 0, 2, 17),
                5 => d.cmd_draw_indirect(cmd, args, u64::MAX - 3, 1, 0),
                6 => d.cmd_draw_indexed_indirect(cmd, args, 48, 1, 20),
                7 => d.cmd_draw_indexed_indirect(cmd, args, 0, 1, 20),
                8 => d.cmd_draw_indirect(cmd, unbound.1, 0, 1, 0),
                9 => d.cmd_draw_indirect(cmd, foreign.1, 0, 1, 0),
                10 => d.cmd_draw_indirect(cmd, c.src, 0, 1, 0),
                11 => d.cmd_draw_indirect(cmd, args, 52, 1, 1),
                _ => d.cmd_draw_indirect(cmd, args, 0, u32::MAX, u32::MAX),
            }
        });
        assert!(result.is_err(), "case {case}");
        assert!(c.log.lock().unwrap().calls.is_empty());
    }
}

#[test]
fn single_record_gates_are_independent_and_no_input_words_are_needed() {
    for multi in [false, true] {
        for first in [false, true] {
            for robust in [false, true] {
                let c = app(multi, first, robust);
                // The two read-only subranges share an underlying BO.
                let args = arguments(&c, 64, Some((c.memory, 512)));
                let ib = Indices::shared(&c);
                let d = &c.d;
                c.commands(|cmd| unsafe {
                    d.cmd_bind_vertex_buffers2(cmd, 0, &[c.src], &[9], Some(&[0]), None);
                    d.cmd_bind_index_buffer(cmd, ib.1, 2, Index::UINT16);
                    d.cmd_draw_indexed_indirect(cmd, args.1, 0, 0, 1);
                    d.cmd_draw_indexed_indirect(cmd, args.1, 44, 1, u32::MAX);
                })
                .unwrap();
                assert!(c.log.lock().unwrap().calls.is_empty());
                for _ in 0..2 {
                    c.run().unwrap();
                    let trace = std::mem::take(&mut c.log.lock().unwrap().calls);
                    assert_eq!(trace.len(), 8);
                    let token = c.source();
                    for (i, call) in trace.into_iter().enumerate() {
                        let lane = if i % 2 == 0 { 0 } else { 3066 };
                        assert_eq!(
                            call,
                            Call::Indirect {
                                counter: None,
                                argument: token,
                                at: 556,
                                draw: 0,
                                enabled: first.into(),
                                robust: robust.into(),
                                indices: token,
                                width: 2,
                                index_at: 514,
                                index_bytes: 22,
                                vertex: token,
                                vertex_at: 137,
                                vertex_bytes: 0,
                                stride: 12,
                                lane,
                                count: if lane == 0 { 3066 } else { 6 },
                                instance: (i / 2) as u32,
                                clear: i == 0,
                            }
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn dead_arguments_indices_vertices_and_pipeline_invalidate_the_entire_replay() {
    for which in 0..4 {
        let c = app(true, true, true);
        let d = &c.d;
        let index = Indices::shared(&c);
        let args = arguments(&c, 96, Some((c.memory, 1024)));
        let a = args.1;
        // Keep a different generation sharing the same memory and
        // compiler token live, so pointer equality alone cannot suffice.
        let alias = unsafe {
            let v = d
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(128)
                        .usage(Usage::VERTEX_BUFFER),
                    None,
                )
                .unwrap();
            d.bind_buffer_memory(v, c.memory, 128).unwrap();
            v
        };
        let pipe = pipeline(d, c.layout, 12, Samples::TYPE_1);
        c.commands(|cmd| unsafe {
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
            d.cmd_bind_vertex_buffers(cmd, 0, &[alias], &[4]);
            d.cmd_draw_indirect(cmd, a, 0, 1, 0);
            d.cmd_bind_index_buffer(cmd, index.1, 0, Index::UINT32);
            d.cmd_draw_indexed_indirect(cmd, a, 4, 3, 28);
        })
        .unwrap();
        c.run().unwrap();
        assert_eq!(std::mem::take(&mut c.log.lock().unwrap().calls).len(), 32);
        let mut args = Some(args);
        let mut ib = Some(index);
        match which {
            0 => drop(args.take()),
            1 => drop(ib.take()),
            2 => unsafe {
                d.destroy_buffer(alias, None);
            },
            _ => unsafe {
                d.destroy_pipeline(pipe, None);
            },
        }
        assert!(c.submit().is_err());
        assert!(c.log.lock().unwrap().calls.is_empty());
        unsafe {
            if which != 2 {
                d.destroy_buffer(alias, None);
            }
            if which != 3 {
                d.destroy_pipeline(pipe, None);
            }
        }
    }
}

#[test]
fn target_alias_and_late_failure_never_publish_a_later_slice() {
    for at in [0, 500, 512] {
        let c = app(true, true, true);
        let args = arguments(&c, 64, Some((c.backing, at)));
        let result = c.commands(|cmd| unsafe { c.d.cmd_draw_indirect(cmd, args.1, 0, 1, 0) });
        if at < 512 {
            assert!(result.is_err());
        } else {
            result.unwrap();
        }
        assert!(c.log.lock().unwrap().calls.is_empty());
    }
    let c = app(true, false, true);
    let args = arguments(&c, 64, Some((c.memory, 512)));
    c.commands(|cmd| unsafe { c.d.cmd_draw_indirect(cmd, args.1, 0, 3, 20) })
        .unwrap();
    c.log.lock().unwrap().fail_step = 3;
    assert_eq!(c.run(), Err(LOST));
    let state = c.log.lock().unwrap();
    assert_eq!(state.calls.len(), 3);
    assert!(!state.raced);
}
