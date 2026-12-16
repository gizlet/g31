//! Keep CPU argument changes outside the sealed command stream. The loader
//! only captures the final ABI inputs and never produces vertex results.
use super::*;

#[derive(Clone, Copy)]
pub(in crate::device::tests) enum ModeKind {
    Empty,
    Single,
    ZeroRange,
    Multi,
    Count,
}

fn arguments(width: u32, b: bool, multi: bool) -> [[u32; 4]; 7] {
    let mut words = [[GUARD; 4]; 7];
    let mut put = |at: usize, count, instances, first, base: i32, instance| {
        let data = words.as_flattened_mut();
        data[at..at + 3].copy_from_slice(&[count, instances, first]);
        let last = if width == 0 {
            at + 3
        } else {
            data[at + 3] = base as u32;
            at + 4
        };
        data[last] = if multi { instance } else { 0 };
    };
    let indexed = width != 0;
    put(
        0,
        if b { 6 } else { 0 },
        1,
        if indexed { 3 } else { 0 },
        -15,
        17,
    );
    put(
        7,
        6,
        if b { 3 } else { 0 },
        if indexed { 14 } else { 11 },
        11,
        65,
    );
    put(
        14,
        if b { 5 } else { 3072 },
        1,
        if indexed { 83 } else { 73 },
        23,
        if b { 147 } else { 0x0100_0003 },
    );
    put(21, 6, 1, if indexed { 51 } else { 49 }, 0, 0xffff_fed7);
    words
}

pub(in crate::device::tests) fn run(d: &ash::Device, width: u32, msaa: bool, mode: ModeKind) {
    let format = vk::Format::R8G8B8A8_UNORM;
    let indexed = width != 0;
    let counted = matches!(mode, ModeKind::Count);
    let multi = matches!(mode, ModeKind::Multi) || counted;
    let data = if indexed {
        geometry().to_vec()
    } else {
        super::super::vertices(false)
    };
    let vertex = Storage::new(
        d,
        1,
        8,
        (data.len() * 16) as u64,
        vk::BufferUsageFlags::VERTEX_BUFFER,
    );
    vertex.initialize(&data);
    let ib = indexed.then(|| {
        let values = indices(width == 4, false);
        let ib = Storage::new(
            d,
            1,
            12,
            (values.len() * 16) as u64,
            vk::BufferUsageFlags::INDEX_BUFFER,
        );
        ib.initialize(&values);
        (ib, values)
    });
    let args = Storage::new(d, 1, 12, 112, vk::BufferUsageFlags::INDIRECT_BUFFER);
    args.initialize(&[]);
    let counter =
        counted.then(|| Storage::new(d, 1, 20, 16, vk::BufferUsageFlags::INDIRECT_BUFFER));
    if let Some(word) = &counter {
        word.initialize(&[]);
    }
    // SAFETY: all recorded resources live through every fence. Only the
    // indirect records change, after retirement and before the next submit.
    unsafe {
        let target = Image::allocate(d, format, Mode::Attachment, msaa, 1, false, None);
        let pass = vk::RenderPass::null();
        let code = if multi {
            MODULES[7]
        } else {
            include_bytes!("../../../../../../../compiler/tests/shaders/vulkan.vert.spv")
        };
        let (layout, pipeline) = build_modules(
            d,
            pass,
            format,
            msaa.then_some((5, true)),
            code,
            FRAGMENT,
            |i| {
                d.create_graphics_pipelines(vk::PipelineCache::null(), &[*i], None)
                    .unwrap()[0]
            },
        );
        let pool = d.create_command_pool(&Default::default(), None).unwrap();
        let cmds = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1),
            )
            .unwrap();
        let c = cmds[0];
        d.begin_command_buffer(c, &Default::default()).unwrap();
        if let Some((ib, _)) = &ib {
            record_indices(d, c, ib, None, width == 4);
        }
        begin(d, c, &target, pass, vk::Framebuffer::null());
        d.cmd_bind_pipeline(c, vk::PipelineBindPoint::GRAPHICS, pipeline);
        let bound = if matches!(mode, ModeKind::ZeroRange) {
            0
        } else {
            vertex.size
        };
        d.cmd_bind_vertex_buffers2(
            c,
            0,
            &[vertex.buffer],
            &[vertex.offset],
            Some(&[bound]),
            None,
        );
        let draw = |at, count, stride| {
            if indexed {
                d.cmd_draw_indexed_indirect(c, args.buffer, args.offset + at, count, stride)
            } else {
                d.cmd_draw_indirect(c, args.buffer, args.offset + at, count, stride)
            }
        };
        if let Some(word) = &counter {
            let count = |at, src, offset, max| {
                if indexed {
                    d.cmd_draw_indexed_indirect_count(
                        c,
                        args.buffer,
                        args.offset + at,
                        src,
                        offset,
                        max,
                        28,
                    )
                } else {
                    d.cmd_draw_indirect_count(
                        c,
                        args.buffer,
                        args.offset + at,
                        src,
                        offset,
                        max,
                        28,
                    )
                }
            };
            count(0, word.buffer, word.offset + 4, 0);
            count(0, word.buffer, word.offset + 4, 3);
            // The singleton count occupies padding past the final record.
            count(84, args.buffer, args.offset + 104, 1);
        } else {
            draw(0, 0, 1);
            if multi {
                draw(0, 3, 28);
            }
            match mode {
                ModeKind::Empty => (),
                ModeKind::ZeroRange => draw(0, 1, 0),
                _ => draw(84, 1, 0),
            }
        }
        finish(d, c, &target, true);
        d.end_command_buffer(c).unwrap();
        let queue = d.get_device_queue(0, 0);
        let fence = d.create_fence(&Default::default(), None).unwrap();
        for &b in if multi {
            &[false, true, false][..]
        } else {
            &[false][..]
        } {
            let mut input = arguments(width, b, multi);
            let words = [[GUARD, if b { 2 } else { 0 }, GUARD, GUARD]];
            if let Some(word) = &counter {
                word.initialize(&words);
                input.as_flattened_mut()[26] = if b { 0 } else { 5 };
            }
            args.initialize(&input);
            d.queue_submit(
                queue,
                &[vk::SubmitInfo::default().command_buffers(&cmds)],
                fence,
            )
            .unwrap();
            d.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
            d.reset_fences(&[fence]).unwrap();
            args.verify(&input);
            if let Some(word) = &counter {
                word.verify(&words);
            }
            vertex.verify(&data);
            if let Some((ibo, records)) = &ib {
                ibo.verify(records);
            }
        }
        d.destroy_fence(fence, None);
        d.destroy_command_pool(pool, None);
        d.destroy_pipeline(pipeline, None);
        d.destroy_pipeline_layout(layout, None);
        target.destroy(d)
    }
}
