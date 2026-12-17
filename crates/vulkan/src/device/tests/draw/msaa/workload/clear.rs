//! Identical commands on the loader recorder, Lavapipe and G31. Replay A/B/A
//! to expose stale commands. The recorder observes ABI calls only.
use super::*;
use vk::SampleCountFlags as Samples;

fn rect(x: i32, y: i32, width: u32, height: u32) -> vk::ClearRect {
    vk::ClearRect::default().layer_count(1).rect(vk::Rect2D {
        offset: vk::Offset2D { x, y },
        extent: vk::Extent2D { width, height },
    })
}

unsafe fn paint(
    d: &ash::Device,
    cmd: vk::CommandBuffer,
    color: [f32; 4],
    rects: &mut [vk::ClearRect],
) {
    let mut args = [vk::ClearAttachment::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .clear_value(vk::ClearValue {
            color: vk::ClearColorValue { float32: color },
        })];
    // SAFETY: the arrays live through the command. Overwrite them before
    // ending the primary so no implementation can depend on their storage.
    unsafe { d.cmd_clear_attachments(cmd, &args, rects) };
    args.fill(vk::ClearAttachment::default());
    rects.fill(vk::ClearRect::default());
    let _ = std::hint::black_box((args, rects));
}

// Seed the source and resolve destination independently. A whole-image
// resolve would copy the red perimeter over the blue one.
struct Seed {
    pass: vk::RenderPass,
    framebuffer: vk::Framebuffer,
    color: vk::ClearValue,
}
impl Seed {
    unsafe fn new(d: &ash::Device, image: &Image, format: vk::Format, multi: bool) -> Self {
        // SAFETY: one live image view with the matching format and sample count.
        unsafe {
            let samples = if multi {
                Samples::TYPE_4
            } else {
                Samples::TYPE_1
            };
            let pass = pass(d, format, samples, false);
            let framebuffer = d
                .create_framebuffer(
                    &vk::FramebufferCreateInfo::default()
                        .render_pass(pass)
                        .attachments(&[image.view])
                        .width(EXTENT.width)
                        .height(EXTENT.height)
                        .layers(1),
                    None,
                )
                .unwrap();
            let color = vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: if multi {
                        [1., 0., 0., 1.]
                    } else {
                        [0., 0., 1., 1.]
                    },
                },
            };
            Self {
                pass,
                framebuffer,
                color,
            }
        }
    }
    unsafe fn record(&self, d: &ash::Device, c: vk::CommandBuffer) {
        unsafe {
            d.cmd_begin_render_pass(
                c,
                &vk::RenderPassBeginInfo::default()
                    .render_pass(self.pass)
                    .framebuffer(self.framebuffer)
                    .render_area(AREA)
                    .clear_values(&[self.color]),
                vk::SubpassContents::INLINE,
            );
            d.cmd_end_render_pass(c);
        }
    }
    unsafe fn destroy(self, d: &ash::Device) {
        unsafe {
            d.destroy_framebuffer(self.framebuffer, None);
            d.destroy_render_pass(self.pass, None);
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(in crate::device::tests) enum ClipCase {
    Full,
    Both,
    Horizontal,
    Vertical,
}
impl ClipCase {
    fn rect(self, dynamic: bool, step: usize) -> vk::Rect2D {
        let b = dynamic && step == 1;
        match self {
            Self::Full => AREA,
            Self::Both if b => rect(7, 3, 5, 3).rect,
            Self::Both => rect(6, 2, 4, 3).rect,
            Self::Horizontal if b => rect(7, 1, 5, 6).rect,
            Self::Horizontal => rect(6, 1, 4, 6).rect,
            Self::Vertical if b => rect(2, 3, 12, 3).rect,
            Self::Vertical => rect(2, 2, 12, 3).rect,
        }
    }
}
use ClipCase::*;
fn verify_pixels(
    pixels: Pixels,
    bgra: bool,
    multi: bool,
    alternate: bool,
    case: ClipCase,
    dynamic: bool,
) {
    let partial = case != Full;
    for (i, pixel) in pixels.into_iter().enumerate() {
        let (x, y) = (i % 16, i / 16);
        let cols = if case == Vertical { 2..14 } else { 3..13 };
        if partial && !(cols.contains(&x) && (1..7).contains(&y)) {
            assert_eq!(
                pixel,
                if bgra {
                    [255, 0, 0, 255]
                } else {
                    [0, 0, 255, 255]
                },
                "outside renderArea ({x},{y})"
            );
            continue;
        }
        let mut base = if (4..10).contains(&x) && (1..6).contains(&y) {
            [255, 0, if alternate { 255 } else { 0 }, 255]
        } else {
            CLEAR
        };
        let over = ((5..7).contains(&x) && (2..5).contains(&y))
            || (x, y) == if partial { (12, 6) } else { (15, 7) };
        if over {
            base = [0, if alternate { 255 } else { 0 }, 255, 255];
        }
        if bgra {
            base.swap(0, 2);
        }
        let b = dynamic && alternate;
        let horizontal = if b { 7..12 } else { 6..10 };
        let vertical = if b { 3..6 } else { 2..5 };
        let visible = match case {
            Full => true,
            Horizontal => horizontal.contains(&x),
            Vertical => vertical.contains(&y),
            Both => horizontal.contains(&x) && vertical.contains(&y),
        };
        let n = if over || !visible {
            0
        } else if multi {
            coverage(x, y, if case == Vertical { 3 } else { 5 })
        } else {
            4 * u32::from(expected(x, y, bgra) != CLEAR)
        };
        let fg = tint(2 * x as i32 + 1, 2 * y as i32 + 1, bgra);
        for lane in 0..4 {
            let value = (n * u32::from(fg[lane]) + (4 - n) * u32::from(base[lane]) + 2) / 4;
            let tolerance = u8::from(multi && n > 0 && n < 4);
            assert!(
                pixel[lane].abs_diff(value as u8) <= tolerance,
                "clear ({x},{y}) channel={lane} expected={value} got={pixel:?} bgra={bgra} multi={multi} alternate={alternate} case={case:?} dynamic={dynamic}"
            );
        }
    }
}

pub(in crate::device::tests) fn exercise_attachments(
    d: &ash::Device,
    dynamic: bool,
    format: vk::Format,
    multi: bool,
    readback: bool,
    coherent: u32,
    case: ClipCase,
) {
    // SAFETY: all handles outlive both immutable primaries and their
    // repeated submissions. Host reads follow a barrier and successful wait.
    unsafe {
        let partial = case != Full;
        let mode = Mode::Attachment;
        let dst = Image::new(d, format, mode, false, coherent, readback);
        let extra = multi.then(|| Image::new(d, format, mode, true, coherent, false));
        let src = extra.as_ref().unwrap_or(&dst);
        let count = if multi { 2 } else { 1 };
        let samples = if multi {
            Samples::TYPE_4
        } else {
            Samples::TYPE_1
        };
        let area = if case == Vertical {
            rect(2, 1, 12, 6).rect
        } else if partial {
            rect(3, 1, 10, 6).rect
        } else {
            AREA
        };
        let seeds = [
            partial.then(|| Seed::new(d, &dst, format, false)),
            (partial && multi).then(|| Seed::new(d, src, format, true)),
        ];
        let initial = if partial { L::GENERAL } else { L::UNDEFINED };
        let (pass, fb) = if dynamic {
            (vk::RenderPass::null(), vk::Framebuffer::null())
        } else {
            let rp = pass_from(d, format, samples, multi, initial);
            let fb = d
                .create_framebuffer(
                    &vk::FramebufferCreateInfo::default()
                        .render_pass(rp)
                        .attachments(&[src.view, dst.view][..count])
                        .width(EXTENT.width)
                        .height(EXTENT.height)
                        .layers(1),
                    None,
                )
                .unwrap();
            (rp, fb)
        };
        let coverage = multi.then_some((if case == Vertical { 3 } else { 5 }, false));
        let (layout, pipeline) = if partial && !dynamic {
            build_pipeline(
                d,
                pass,
                format,
                coverage,
                include_bytes!(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../compiler/tests/shaders/vulkan.frag.spv"
                )),
                |p| {
                    let rects = [case.rect(false, 0)];
                    let view = (*p.p_viewport_state).scissors(&rects);
                    let mut info = *p;
                    info.p_viewport_state = &view;
                    d.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
                        .unwrap()[0]
                },
            )
        } else {
            load_pipeline(d, pass, format, coverage, |_| {})
        };
        let (vertices, memory) = vertex_buffer(d, coherent);
        let pool = d
            .create_command_pool(&vk::CommandPoolCreateInfo::default(), None)
            .unwrap();
        let commands = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(2),
            )
            .unwrap();
        let active = L::COLOR_ATTACHMENT_OPTIMAL;
        for (step, &cmd) in commands.iter().enumerate() {
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
                .unwrap();
            for seed in seeds.iter().flatten() {
                seed.record(d, cmd);
            }
            if partial {
                let accesses = Access::COLOR_ATTACHMENT_WRITE | Access::COLOR_ATTACHMENT_READ;
                let barriers = [src, &dst].map(|image| {
                    image.barrier(
                        L::GENERAL,
                        if dynamic { active } else { L::GENERAL },
                        Stage::COLOR_ATTACHMENT_OUTPUT,
                        Stage::COLOR_ATTACHMENT_OUTPUT,
                        Access::COLOR_ATTACHMENT_WRITE,
                        accesses,
                    )
                });
                d.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&barriers[..count]),
                );
            }
            if dynamic {
                if !partial {
                    let barriers = [src, &dst].map(|image| {
                        image.barrier(
                            L::UNDEFINED,
                            active,
                            Stage::TOP_OF_PIPE,
                            Stage::COLOR_ATTACHMENT_OUTPUT,
                            Access::empty(),
                            Access::COLOR_ATTACHMENT_WRITE,
                        )
                    });
                    d.cmd_pipeline_barrier2(
                        cmd,
                        &vk::DependencyInfo::default().image_memory_barriers(&barriers[..count]),
                    );
                }
                let mut a = vk::RenderingAttachmentInfo::default()
                    .image_view(src.view)
                    .image_layout(active)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(COLOR);
                if multi {
                    a = a
                        .resolve_mode(vk::ResolveModeFlags::AVERAGE)
                        .resolve_image_view(dst.view)
                        .resolve_image_layout(active);
                }
                d.cmd_begin_rendering(
                    cmd,
                    &vk::RenderingInfo::default()
                        .render_area(area)
                        .layer_count(1)
                        .color_attachments(&[a]),
                );
                d.cmd_set_viewport(
                    cmd,
                    0,
                    &[vk::Viewport::default().width(16.).height(8.).max_depth(1.)],
                );
                let mut scissor = if partial { case.rect(true, step) } else { AREA };
                d.cmd_set_scissor(cmd, 0, std::slice::from_ref(&scissor));
                scissor = AREA;
                let _ = std::hint::black_box(scissor);
            } else {
                d.cmd_begin_render_pass(
                    cmd,
                    &vk::RenderPassBeginInfo::default()
                        .render_pass(pass)
                        .framebuffer(fb)
                        .render_area(area)
                        .clear_values(&[COLOR]),
                    vk::SubpassContents::INLINE,
                );
            }
            // The first rectangle must survive under uncovered samples of
            // the draw. The final two must ignore the pipeline sample mask.
            paint(d, cmd, [1., 0., step as f32, 1.], &mut [rect(4, 1, 6, 5)]);
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
            d.cmd_bind_vertex_buffers(cmd, 0, &[vertices], &[8]);
            d.cmd_draw(cmd, 3, 1, 1, 0);
            paint(
                d,
                cmd,
                [0., step as f32, 1., 1.],
                &mut [
                    rect(5, 2, 2, 3),
                    if partial {
                        rect(12, 6, 1, 1)
                    } else {
                        rect(15, 7, 1, 1)
                    },
                ],
            );
            if dynamic {
                d.cmd_end_rendering(cmd);
            } else {
                d.cmd_end_render_pass(cmd);
            }
            let ready = dst.barrier(
                if dynamic { active } else { L::GENERAL },
                L::GENERAL,
                Stage::COLOR_ATTACHMENT_OUTPUT,
                Stage::HOST,
                Access::COLOR_ATTACHMENT_WRITE,
                Access::HOST_READ,
            );
            d.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&[ready]),
            );
            d.end_command_buffer(cmd).unwrap();
        }
        for step in [0, 1, 0] {
            let f = d
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .unwrap();
            d.queue_submit(
                d.get_device_queue(0, 0),
                &[vk::SubmitInfo::default().command_buffers(&commands[step..=step])],
                f,
            )
            .unwrap();
            d.wait_for_fences(&[f], true, 5_000_000_000).unwrap();
            if readback {
                verify_pixels(
                    dst.read(d),
                    format == vk::Format::B8G8R8A8_UNORM,
                    multi,
                    step == 1,
                    case,
                    dynamic,
                );
            }
            d.destroy_fence(f, None);
        }
        d.destroy_command_pool(pool, None);
        d.destroy_pipeline(pipeline, None);
        d.destroy_pipeline_layout(layout, None);
        d.destroy_buffer(vertices, None);
        d.free_memory(memory, None);
        if !dynamic {
            d.destroy_framebuffer(fb, None);
            d.destroy_render_pass(pass, None);
        }
        for seed in seeds.into_iter().flatten() {
            seed.destroy(d);
        }
        if let Some(src) = extra {
            src.destroy(d);
        }
        dst.destroy(d);
    }
}
