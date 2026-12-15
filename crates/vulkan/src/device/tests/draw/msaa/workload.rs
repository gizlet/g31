//! Shared between the Vulkan loader recorder and the software oracle.
//! Only the latter reads resolved pixels. The 4x image remains opaque.
use super::*;

struct Image {
    image: vk::Image,
    view: vk::ImageView,
    memory: vk::DeviceMemory,
    base: u64,
    total: u64,
}

const GUARD: u8 = 0xa5;
const TAIL: u64 = 64;
type Pixels = [[u8; 4]; 128];

impl Image {
    unsafe fn new(
        d: &ash::Device,
        format: vk::Format,
        multi: bool,
        coherent: u32,
        readback: bool,
    ) -> Self {
        // SAFETY: one allocation per image. All bindings start at a nonzero
        // aligned prefix and leave space after the entire memory requirement.
        unsafe {
            let image = d
                .create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(format)
                        .extent(vk::Extent3D {
                            width: EXTENT.width,
                            height: EXTENT.height,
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
                        .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT),
                    None,
                )
                .unwrap();
            let need = d.get_image_memory_requirements(image);
            let (base, total, info) = allocation(
                need,
                if multi { 128 } else { 64 },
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
            let view = d
                .create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .format(format)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .subresource_range(range()),
                    None,
                )
                .unwrap();
            Self {
                image,
                view,
                memory,
                base,
                total,
            }
        }
    }
    fn barrier(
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
    unsafe fn read(&self, d: &ash::Device) -> Pixels {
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
    unsafe fn destroy(self, d: &ash::Device) {
        // SAFETY: no framebuffers or pending commands reference these.
        unsafe {
            d.destroy_image_view(self.view, None);
            d.destroy_image(self.image, None);
            d.free_memory(self.memory, None);
        }
    }
}

unsafe fn pass(d: &ash::Device, format: vk::Format) -> vk::RenderPass {
    let attachment = vk::AttachmentDescription::default()
        .format(format)
        .store_op(vk::AttachmentStoreOp::STORE)
        .initial_layout(L::UNDEFINED)
        .final_layout(L::GENERAL);
    let views = [
        attachment
            .samples(vk::SampleCountFlags::TYPE_4)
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
    let subpasses = [vk::SubpassDescription::default()
        .color_attachments(&color)
        .resolve_attachments(&resolve)];
    // SAFETY: one graphics subpass references the two live descriptions.
    unsafe {
        d.create_render_pass(
            &vk::RenderPassCreateInfo::default()
                .attachments(&views)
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
    readback: bool,
    coherent: u32,
) {
    // SAFETY: all resources stay live until both submissions retire. Reuse
    // the 4x source after a fence and explicitly discard its prior layout.
    unsafe {
        let src = Image::new(d, format, true, coherent, false);
        let dest = PASSES.map(|_| Image::new(d, format, false, coherent, readback));
        let pass = if dynamic {
            vk::RenderPass::null()
        } else {
            pass(d, format)
        };
        let (vertices, mem) = vertex_buffer(d, coherent);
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
        let queue = d.get_device_queue(0, 0);
        let mut first = None;
        for (i, (mask, alpha)) in PASSES.into_iter().enumerate() {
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
                    &vk::DependencyInfo::default().image_memory_barriers(&barriers),
                );
                let color = [vk::RenderingAttachmentInfo::default()
                    .image_view(src.view)
                    .image_layout(L::COLOR_ATTACHMENT_OPTIMAL)
                    .resolve_mode(vk::ResolveModeFlags::AVERAGE)
                    .resolve_image_view(dst.view)
                    .resolve_image_layout(L::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(COLOR)];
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
                            .attachments(&[src.view, dst.view])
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
            let ready = [dst.barrier(
                if dynamic {
                    L::COLOR_ATTACHMENT_OPTIMAL
                } else {
                    L::GENERAL
                },
                L::GENERAL,
                Stage::COLOR_ATTACHMENT_OUTPUT,
                Stage::HOST,
                Access::COLOR_ATTACHMENT_WRITE,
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
            if readback {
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
