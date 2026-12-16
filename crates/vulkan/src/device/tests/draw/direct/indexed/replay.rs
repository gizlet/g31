//! Both ordinary and indirect inputs reuse identical render setup,
//! submission ordering, completion checks and guarded image storage.
use super::*;

pub(super) struct Replay<'a> {
    pub(super) d: &'a ash::Device,
    pub(super) coherent: u32,
    pub(super) format: vk::Format,
    pub(super) dynamic: bool,
    pub(super) bits: u32,
}

impl Replay<'_> {
    pub(super) fn run(
        self,
        vbo: &Storage<'_>,
        before: impl Fn(vk::CommandBuffer),
        draws: impl Fn(vk::CommandBuffer, Option<vk::QueryPool>),
        upload: impl Fn(bool),
        inspect: impl Fn(usize, bool, &Image),
    ) {
        let Self {
            d,
            coherent,
            format,
            dynamic,
            bits,
        } = self;
        // SAFETY: one test device, coherent allocations and no
        // mutation of any resource while its submission is pending.
        unsafe {
            let image = Image::allocate(d, format, Mode::Attachment, false, coherent, true, None);
            let pass = if dynamic {
                vk::RenderPass::null()
            } else {
                render_pass(d, format)
            };
            let fb = if dynamic {
                vk::Framebuffer::null()
            } else {
                d.create_framebuffer(
                    &vk::FramebufferCreateInfo::default()
                        .render_pass(pass)
                        .attachments(&[image.view])
                        .width(16)
                        .height(8)
                        .layers(1),
                    None,
                )
                .unwrap()
            };
            let pool = d
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .unwrap();
            let c = d
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .command_buffer_count(1),
                )
                .unwrap()[0];
            let queue = d.get_device_queue(0, 0);
            let fence = d.create_fence(&Default::default(), None).unwrap();
            let mut ty =
                vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
            let progress = d
                .create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ty), None)
                .unwrap();
            let queries = (bits != 0).then(|| {
                d.create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(4),
                    None,
                )
                .unwrap()
            });
            let mut step = 0;
            for (module, code) in MODULES.into_iter().enumerate() {
                let (layout, pipeline) =
                    build_modules(d, pass, format, None, code, FRAGMENT, |info| {
                        d.create_graphics_pipelines(vk::PipelineCache::null(), &[*info], None)
                            .unwrap()[0]
                    });
                d.begin_command_buffer(c, &Default::default()).unwrap();
                before(c);
                if let Some(q) = queries {
                    d.cmd_reset_query_pool(c, q, 0, 4);
                    d.cmd_write_timestamp(c, vk::PipelineStageFlags::TOP_OF_PIPE, q, 0);
                }
                begin(d, c, &image, pass, fb);
                d.cmd_bind_pipeline(c, vk::PipelineBindPoint::GRAPHICS, pipeline);
                d.cmd_bind_vertex_buffers(c, 0, &[vbo.buffer], &[vbo.offset]);

                draws(c, queries);
                finish(d, c, &image, dynamic);
                if let Some(q) = queries {
                    d.cmd_write_timestamp2(c, Stage::BOTTOM_OF_PIPE, q, 3);
                }
                d.end_command_buffer(c).unwrap();
                for mirror in [false, true, false] {
                    upload(mirror);
                    step += 1;
                    let cmds = [vk::CommandBufferSubmitInfo::default().command_buffer(c)];
                    let signals = [vk::SemaphoreSubmitInfo::default()
                        .semaphore(progress)
                        .value(step)
                        .stage_mask(Stage::ALL_COMMANDS)];
                    d.queue_submit2(
                        queue,
                        &[vk::SubmitInfo2::default()
                            .command_buffer_infos(&cmds)
                            .signal_semaphore_infos(&signals)],
                        fence,
                    )
                    .unwrap();
                    d.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
                    // Observe both synchronization primitives independently.
                    // Lavapipe can retire the fence before its host counter updates.
                    d.wait_semaphores(
                        &vk::SemaphoreWaitInfo::default()
                            .semaphores(&[progress])
                            .values(&[step]),
                        5_000_000_000,
                    )
                    .unwrap();
                    assert_eq!(d.get_semaphore_counter_value(progress).unwrap(), step);
                    d.reset_fences(&[fence]).unwrap();
                    if let Some(q) = queries {
                        let mut values = [[0u64; 2]; 4];
                        d.get_query_pool_results(
                            q,
                            0,
                            &mut values,
                            vk::QueryResultFlags::TYPE_64
                                | vk::QueryResultFlags::WITH_AVAILABILITY
                                | vk::QueryResultFlags::WAIT,
                        )
                        .unwrap();
                        let mask = u64::MAX >> (64 - bits);
                        for [tick, available] in values {
                            assert_ne!(available, 0);
                            assert_eq!(tick & !mask, 0);
                        }
                        for pair in values.windows(2) {
                            assert!(pair[1][0].wrapping_sub(pair[0][0]) & mask <= mask / 2);
                        }
                    }
                    inspect(module, mirror, &image);
                }
                d.reset_command_buffer(c, vk::CommandBufferResetFlags::empty())
                    .unwrap();
                d.destroy_pipeline(pipeline, None);
                d.destroy_pipeline_layout(layout, None);
            }
            assert_eq!(step, 24);
            d.destroy_fence(fence, None);
            d.destroy_semaphore(progress, None);
            d.destroy_command_pool(pool, None);
            if let Some(q) = queries {
                d.destroy_query_pool(q, None);
            }
            if !dynamic {
                d.destroy_framebuffer(fb, None);
                d.destroy_render_pass(pass, None);
            }
            image.destroy(d);
        }
    }
}
