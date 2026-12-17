//! Shared between the loader recorder, software reference and separately
//! gated hardware test. Only the last two read pixels. The 4x image remains opaque.
use super::*;
mod clear;
mod regions;
pub(in crate::device::tests) use clear::{ClipCase, exercise_attachments};

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(in crate::device::tests) enum Mode {
    Attachment,
    Regions,
}
impl Mode {
    pub(in crate::device::tests) fn source_usage(self) -> vk::ImageUsageFlags {
        let color = vk::ImageUsageFlags::COLOR_ATTACHMENT;
        match self {
            Self::Attachment => color,
            Self::Regions => color | vk::ImageUsageFlags::TRANSFER_SRC,
        }
    }
}

pub(in crate::device::tests::draw) struct Image {
    image: vk::Image,
    pub(in crate::device::tests::draw) view: vk::ImageView,
    memory: vk::DeviceMemory,
    base: u64,
    total: u64,
}

const GUARD: u8 = 0xa5;
const TAIL: u64 = 64;
pub(in crate::device::tests::draw) type Pixels = [[u8; 4]; 128];

impl Image {
    unsafe fn new(
        d: &ash::Device,
        format: vk::Format,
        mode: Mode,
        multi: bool,
        coherent: u32,
        readback: bool,
    ) -> Self {
        unsafe { Self::allocate(d, format, mode, multi, coherent, readback, None) }
    }

    pub(in crate::device::tests::draw) unsafe fn allocate(
        d: &ash::Device,
        format: vk::Format,
        mode: Mode,
        multi: bool,
        coherent: u32,
        readback: bool,
        imageless_base: Option<u64>,
    ) -> Self {
        // SAFETY: one allocation per image. All bindings start at a nonzero
        // aligned prefix and leave space after the entire memory requirement.
        unsafe {
            let transfer = mode == Mode::Regions && !multi;
            let extent = if transfer {
                vk::Extent2D {
                    width: DEST[0] as u32,
                    height: DEST[1] as u32,
                }
            } else {
                EXTENT
            };
            let mut image_info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D {
                    width: extent.width,
                    height: extent.height,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(if multi {
                    vk::SampleCountFlags::TYPE_4
                } else {
                    vk::SampleCountFlags::TYPE_1
                })
                .tiling(if multi {
                    vk::ImageTiling::OPTIMAL
                } else {
                    vk::ImageTiling::LINEAR
                })
                .initial_layout(if transfer {
                    L::PREINITIALIZED
                } else {
                    L::UNDEFINED
                })
                .usage(if multi {
                    mode.source_usage()
                } else if transfer {
                    vk::ImageUsageFlags::TRANSFER_DST
                } else {
                    vk::ImageUsageFlags::COLOR_ATTACHMENT
                });
            let formats = [format];
            let mut list = vk::ImageFormatListCreateInfo::default().view_formats(&formats);
            if imageless_base.is_some() {
                image_info = image_info.push_next(&mut list);
            }
            let image = d.create_image(&image_info, None).unwrap();
            let need = d.get_image_memory_requirements(image);
            let (base, total, info) = allocation(
                need,
                imageless_base.unwrap_or(if multi { 128 } else { 64 }),
                TAIL,
                if multi { u32::MAX } else { coherent },
            );
            let memory = d.allocate_memory(&info, None).unwrap();
            d.bind_image_memory(image, memory, base).unwrap();
            if !multi && readback {
                let p = d
                    .map_memory(memory, 0, total, vk::MemoryMapFlags::empty())
                    .unwrap();
                p.cast::<u8>().write_bytes(GUARD, total as usize);
                d.unmap_memory(memory);
            }
            let view = if transfer {
                vk::ImageView::null()
            } else {
                d.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .format(format)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .subresource_range(range()),
                    None,
                )
                .unwrap()
            };
            Self {
                image,
                view,
                memory,
                base,
                total,
            }
        }
    }
    pub(in crate::device::tests::draw) fn barrier(
        &self,
        old: L,
        new: L,
        src: Stage,
        dst: Stage,
        read: Access,
        write: Access,
    ) -> vk::ImageMemoryBarrier2<'static> {
        vk::ImageMemoryBarrier2::default()
            .image(self.image)
            .subresource_range(range())
            .old_layout(old)
            .new_layout(new)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .src_stage_mask(src)
            .dst_stage_mask(dst)
            .src_access_mask(read)
            .dst_access_mask(write)
    }
    pub(in crate::device::tests::draw) unsafe fn read(&self, d: &ash::Device) -> Pixels {
        // SAFETY: only called on a host-coherent linear resolve destination
        // after COLOR_ATTACHMENT_WRITE -> HOST_READ and a signalled fence.
        unsafe {
            let sub = d.get_image_subresource_layout(
                self.image,
                vk::ImageSubresource::default().aspect_mask(vk::ImageAspectFlags::COLOR),
            );
            let start = self.base + sub.offset;
            assert!(sub.row_pitch >= 64 && start + 7 * sub.row_pitch + 64 <= self.total - TAIL);
            let p = d
                .map_memory(self.memory, 0, self.total, vk::MemoryMapFlags::empty())
                .unwrap()
                .cast::<u8>();
            let bytes = std::slice::from_raw_parts(p, self.total as usize);
            // Padding inside the image itself has implementation-defined
            // contents. Verify only the two unbound allocation guards.
            assert!(
                bytes[..self.base as usize].iter().all(|b| *b == GUARD),
                "prefix overwritten"
            );
            assert!(
                bytes[(self.total - TAIL) as usize..]
                    .iter()
                    .all(|b| *b == GUARD),
                "suffix overwritten"
            );
            let result = std::array::from_fn(|i| {
                let offset = start as usize + (i / 16) * sub.row_pitch as usize + (i % 16) * 4;
                bytes[offset..offset + 4].try_into().unwrap()
            });
            d.unmap_memory(self.memory);
            result
        }
    }
    pub(in crate::device::tests::draw) unsafe fn destroy(self, d: &ash::Device) {
        // SAFETY: no framebuffers or pending commands reference these.
        unsafe {
            if self.view != vk::ImageView::null() {
                d.destroy_image_view(self.view, None);
            }
            d.destroy_image(self.image, None);
            d.free_memory(self.memory, None);
        }
    }
}

unsafe fn pass(
    d: &ash::Device,
    format: vk::Format,
    samples: vk::SampleCountFlags,
    resolve_color: bool,
) -> vk::RenderPass {
    unsafe { pass_from(d, format, samples, resolve_color, L::UNDEFINED) }
}
unsafe fn pass_from(
    d: &ash::Device,
    format: vk::Format,
    samples: vk::SampleCountFlags,
    resolve_color: bool,
    initial: L,
) -> vk::RenderPass {
    let attachment = vk::AttachmentDescription::default()
        .format(format)
        .store_op(vk::AttachmentStoreOp::STORE)
        .initial_layout(initial)
        .final_layout(L::GENERAL);
    let views = [
        attachment
            .samples(samples)
            .load_op(vk::AttachmentLoadOp::CLEAR),
        attachment
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::DONT_CARE),
    ];
    let color = [vk::AttachmentReference::default()
        .attachment(0)
        .layout(L::COLOR_ATTACHMENT_OPTIMAL)];
    let resolve = [vk::AttachmentReference::default()
        .attachment(1)
        .layout(L::COLOR_ATTACHMENT_OPTIMAL)];
    let mut sub = vk::SubpassDescription::default().color_attachments(&color);
    let count = if resolve_color {
        sub = sub.resolve_attachments(&resolve);
        2
    } else {
        1
    };
    let subpasses = [sub];
    // SAFETY: one graphics subpass references the live descriptions.
    unsafe {
        d.create_render_pass(
            &vk::RenderPassCreateInfo::default()
                .attachments(&views[..count])
                .subpasses(&subpasses),
            None,
        )
        .unwrap()
    }
}

fn verify(pixels: &Pixels, bgra: bool, mask: u32) {
    for (i, pixel) in pixels.iter().enumerate() {
        let (x, y) = (i % 16, i / 16);
        let want = resolved(x, y, bgra, mask);
        let tolerance = u8::from(want != CLEAR);
        assert!(
            pixel
                .iter()
                .zip(want)
                .all(|(&got, v)| got.abs_diff(v) <= tolerance),
            "mask {mask:#x} BGRA={bgra} pixel ({x},{y}) {pixel:?} expected {want:?}"
        );
    }
}

pub(in crate::device::tests) fn exercise(
    d: &ash::Device,
    dynamic: bool,
    format: vk::Format,
    mode: Mode,
    readback: bool,
    coherent: u32,
) {
    // SAFETY: all resources stay live until both submissions retire. Reuse
    // the 4x source after a fence and explicitly discard its prior layout.
    unsafe {
        let inline = mode == Mode::Attachment;
        let count = if inline { 2 } else { 1 };
        let src = Image::new(d, format, mode, true, coherent, false);
        let dest: Vec<_> = (0..count)
            .map(|_| Image::new(d, format, mode, false, coherent, readback))
            .collect();
        let pass = if dynamic {
            vk::RenderPass::null()
        } else {
            pass(d, format, vk::SampleCountFlags::TYPE_4, inline)
        };
        let (vertices, mem) = vertex_buffer(d, coherent);
        let pool = d
            .create_command_pool(&vk::CommandPoolCreateInfo::default(), None)
            .unwrap();
        let commands = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(count as u32),
            )
            .unwrap();
        let queue = d.get_device_queue(0, 0);
        let mut first = None;
        for (i, (mask, alpha)) in PASSES.into_iter().take(count).enumerate() {
            let dst = &dest[i];
            let cmd = commands[i];
            let (layout, pipeline) = load_pipeline(d, pass, format, Some((mask, alpha)), |_| {});
            let mut fb = vk::Framebuffer::null();
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
                .unwrap();
            if dynamic {
                let barriers = [&src, dst].map(|img| {
                    img.barrier(
                        L::UNDEFINED,
                        L::COLOR_ATTACHMENT_OPTIMAL,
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
                let mut attachment = vk::RenderingAttachmentInfo::default()
                    .image_view(src.view)
                    .image_layout(L::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(COLOR);
                if inline {
                    attachment = attachment
                        .resolve_mode(vk::ResolveModeFlags::AVERAGE)
                        .resolve_image_view(dst.view)
                        .resolve_image_layout(L::COLOR_ATTACHMENT_OPTIMAL);
                }
                let color = [attachment];
                d.cmd_begin_rendering(
                    cmd,
                    &vk::RenderingInfo::default()
                        .render_area(AREA)
                        .layer_count(1)
                        .color_attachments(&color),
                );
            } else {
                fb = d
                    .create_framebuffer(
                        &vk::FramebufferCreateInfo::default()
                            .render_pass(pass)
                            .attachments(&[src.view, dst.view][..count])
                            .width(EXTENT.width)
                            .height(EXTENT.height)
                            .layers(1),
                        None,
                    )
                    .unwrap();
                d.cmd_begin_render_pass(
                    cmd,
                    &vk::RenderPassBeginInfo::default()
                        .render_pass(pass)
                        .framebuffer(fb)
                        .render_area(AREA)
                        .clear_values(&[COLOR]),
                    vk::SubpassContents::INLINE,
                );
            }
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
            if dynamic {
                d.cmd_set_viewport(
                    cmd,
                    0,
                    &[vk::Viewport::default().width(16.).height(8.).max_depth(1.)],
                );
                d.cmd_set_scissor(cmd, 0, &[AREA]);
            }
            d.cmd_bind_vertex_buffers(cmd, 0, &[vertices], &[8]);
            d.cmd_draw(cmd, 3, 1, 1, 0);
            if dynamic {
                d.cmd_end_rendering(cmd);
            } else {
                d.cmd_end_render_pass(cmd);
            }
            let old = if dynamic {
                L::COLOR_ATTACHMENT_OPTIMAL
            } else {
                L::GENERAL
            };
            let (layout_before, stage, access) = if inline {
                (
                    old,
                    Stage::COLOR_ATTACHMENT_OUTPUT,
                    Access::COLOR_ATTACHMENT_WRITE,
                )
            } else {
                regions::record(d, cmd, &src, dst, dynamic, old);
                (
                    L::TRANSFER_DST_OPTIMAL,
                    Stage::ALL_TRANSFER,
                    Access::TRANSFER_WRITE,
                )
            };
            let ready = [dst.barrier(
                layout_before,
                L::GENERAL,
                stage,
                Stage::HOST,
                access,
                Access::HOST_READ,
            )];
            d.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&ready),
            );
            d.end_command_buffer(cmd).unwrap();
            let fence = d
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .unwrap();
            d.queue_submit(
                queue,
                &[vk::SubmitInfo::default().command_buffers(&[cmd])],
                fence,
            )
            .unwrap();
            d.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
            if readback && !inline {
                regions::verify(d, dst, format == vk::Format::B8G8R8A8_UNORM, mask);
            } else if readback {
                let pixels = dst.read(d);
                verify(&pixels, format == vk::Format::B8G8R8A8_UNORM, mask);
                if let Some(previous) = first {
                    assert_eq!(
                        previous,
                        dest[0].read(d),
                        "a second resolve modified the first result"
                    );
                    assert_ne!(previous, pixels, "the sample mask had no visible effect");
                } else {
                    first = Some(pixels);
                }
            }
            d.destroy_fence(fence, None);
            d.destroy_pipeline(pipeline, None);
            d.destroy_pipeline_layout(layout, None);
            if !dynamic {
                d.destroy_framebuffer(fb, None);
            }
        }
        d.destroy_command_pool(pool, None);
        if !dynamic {
            d.destroy_render_pass(pass, None);
        }
        d.destroy_buffer(vertices, None);
        d.free_memory(mem, None);
        for img in dest {
            img.destroy(d);
        }
        src.destroy(d);
    }
}
