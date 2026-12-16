//! One framebuffer and one pipeline per format and sample count. Attachment
//! identities are selected at begin, including a resolve in slot zero.
use super::*;
use msaa::{Image, Mode, Pixels};
use vk::SampleCountFlags as Samples;

const SOFTWARE: &str = "device::tests::draw::imageless::software_imageless_reference";
pub(in crate::device::tests) const FORMATS: [vk::Format; 2] =
    [vk::Format::R8G8B8A8_UNORM, vk::Format::B8G8R8A8_UNORM];
pub(in crate::device::tests) const COLORS: [[u8; 4]; 3] =
    [[255, 0, 0, 255], [0, 0, 255, 255], [0, 255, 0, 255]];
const MASK: u32 = 5;

fn device(run: impl FnOnce(&vk::DeviceCreateInfo<'_>)) {
    let queues = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.])];
    let mut enabled =
        vk::PhysicalDeviceImagelessFramebufferFeatures::default().imageless_framebuffer(true);
    let mut sync = vk::PhysicalDeviceSynchronization2Features::default().synchronization2(true);
    run(&vk::DeviceCreateInfo::default()
        .queue_create_infos(&queues)
        .push_next(&mut enabled)
        .push_next(&mut sync))
}

fn render_pass(d: &ash::Device, format: vk::Format, multi: bool) -> vk::RenderPass {
    let attachment = vk::AttachmentDescription::default()
        .format(format)
        .initial_layout(L::UNDEFINED)
        .final_layout(L::GENERAL)
        .store_op(vk::AttachmentStoreOp::STORE);
    let one = attachment.samples(Samples::TYPE_1);
    let mut slots = [
        one.load_op(vk::AttachmentLoadOp::CLEAR),
        attachment
            .samples(Samples::TYPE_4)
            .load_op(vk::AttachmentLoadOp::CLEAR),
    ];
    let c = u32::from(multi);
    let reference = |i| {
        vk::AttachmentReference::default()
            .attachment(i)
            .layout(L::COLOR_ATTACHMENT_OPTIMAL)
    };
    let color = [reference(c)];
    let resolve = [reference(0)];
    let mut sub = vk::SubpassDescription::default().color_attachments(&color);
    if multi {
        slots[0] = one.load_op(vk::AttachmentLoadOp::DONT_CARE);
        sub = sub.resolve_attachments(&resolve);
    }
    let descriptions = [sub];
    // SAFETY: the pass copies the selected attachment descriptions.
    unsafe {
        d.create_render_pass(
            &vk::RenderPassCreateInfo::default()
                .attachments(&slots[..=c as usize])
                .subpasses(&descriptions),
            None,
        )
        .unwrap()
    }
}

fn framebuffer(
    d: &ash::Device,
    pass: vk::RenderPass,
    format: vk::Format,
    multi: bool,
) -> vk::Framebuffer {
    let count = 1 + usize::from(multi);
    let mut formats = [format];
    let mut slots = [vk::FramebufferAttachmentImageInfo::default()
        .width(EXTENT.width)
        .height(EXTENT.height)
        .layer_count(1)
        .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
        .view_formats(&formats); 2];
    let mut meta =
        vk::FramebufferAttachmentsCreateInfo::default().attachment_image_infos(&slots[..count]);
    let info = vk::FramebufferCreateInfo::default()
        .flags(vk::FramebufferCreateFlags::IMAGELESS)
        .render_pass(pass)
        .attachment_count(count as u32)
        .width(EXTENT.width)
        .height(EXTENT.height)
        .layers(1)
        .push_next(&mut meta);
    // SAFETY: all nested storage lives until framebuffer creation returns.
    let handle = unsafe { d.create_framebuffer(&info, None) }.unwrap();
    slots.fill(vk::FramebufferAttachmentImageInfo::default());
    let _ = std::hint::black_box(slots);
    formats.fill(vk::Format::UNDEFINED);
    std::hint::black_box(formats);
    handle
}

fn verify(image: &Pixels, bgra: bool, multi: bool, mut clear: [u8; 4]) {
    if bgra {
        clear.swap(0, 2);
    }
    for (i, pixel) in image.iter().enumerate() {
        let (x, y) = (i % 16, i / 16);
        let n = if multi {
            msaa::coverage(x, y, MASK)
        } else {
            4 * u32::from(expected(x, y, bgra) != [0, 255, 0, 255])
        };
        let color = tint(2 * x as i32 + 1, 2 * y as i32 + 1, bgra);
        let want: [u8; 4] = std::array::from_fn(|lane| {
            ((u32::from(color[lane]) * n + u32::from(clear[lane]) * (4 - n) + 2) / 4) as u8
        });
        assert!(
            pixel
                .iter()
                .zip(want)
                .all(|(&a, b)| a.abs_diff(b) <= u8::from(n != 0)),
            "BGRA={bgra} 4x={multi} ({x},{y}) {pixel:?} expected {want:?}, clear={clear:?}"
        );
    }
}

pub(in crate::device::tests) fn exercise(
    d: &ash::Device,
    format: vk::Format,
    multi: bool,
    coherent: u32,
    readback: bool,
) {
    let bgra = format == vk::Format::B8G8R8A8_UNORM;
    let pass = render_pass(d, format, multi);
    // The framebuffer is created before either set of images exists.
    let fb = framebuffer(d, pass, format, multi);
    // SAFETY: resources live through both fence waits. No application array
    // is borrowed after its corresponding Vulkan call.
    unsafe {
        let images = [64, 256].map(|base| {
            Image::allocate(
                d,
                format,
                Mode::Attachment,
                false,
                coherent,
                readback,
                Some(base),
            )
        });
        let sources = multi.then(|| {
            [128, 320].map(|base| {
                Image::allocate(
                    d,
                    format,
                    Mode::Attachment,
                    true,
                    coherent,
                    false,
                    Some(base),
                )
            })
        });
        let (layout, pipeline) =
            load_pipeline(d, pass, format, multi.then_some((MASK, false)), |_| {});
        let (vertices, mem) = vertex_buffer(d, coherent);
        let pool = d
            .create_command_pool(&vk::CommandPoolCreateInfo::default(), None)
            .unwrap();
        let cmds = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(2),
            )
            .unwrap();
        // Record the final A first. The last recorded selection is B.
        // Using a mutable framebuffer slot at submit would draw into B.
        for (cmd, steps) in [(cmds[1], 2..3), (cmds[0], 0..2)] {
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
                .unwrap();
            for step in steps {
                let which = step % 2;
                let target = &images[which];
                let mut views = [target.view, vk::ImageView::null()];
                if let Some(ref src) = sources {
                    views[1] = src[which].view;
                }
                let c = usize::from(multi);
                let mut clear = [vk::ClearValue::default(); 2];
                clear[c].color = vk::ClearColorValue {
                    float32: COLORS[step].map(|v| f32::from(v) / 255.),
                };
                let mut select =
                    vk::RenderPassAttachmentBeginInfo::default().attachments(&views[..=c]);
                let begin = vk::RenderPassBeginInfo::default()
                    .render_pass(pass)
                    .framebuffer(fb)
                    .render_area(AREA)
                    .clear_values(&clear[..=c])
                    .push_next(&mut select);
                let second = step == 1;
                if second {
                    d.cmd_begin_render_pass2(cmd, &begin, &vk::SubpassBeginInfo::default());
                } else {
                    d.cmd_begin_render_pass(cmd, &begin, vk::SubpassContents::INLINE);
                }
                views.fill(vk::ImageView::null());
                clear.fill(vk::ClearValue::default());
                std::hint::black_box((views, clear));
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
                d.cmd_bind_vertex_buffers(cmd, 0, &[vertices], &[8]);
                d.cmd_draw(cmd, 3, 1, 1, 0);
                if second {
                    d.cmd_end_render_pass2(cmd, &vk::SubpassEndInfo::default());
                } else {
                    d.cmd_end_render_pass(cmd);
                }
                let ready = [target.barrier(
                    L::GENERAL,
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
            }
            d.end_command_buffer(cmd).unwrap();
        }
        let q = d.get_device_queue(0, 0);
        let mut previous = None;
        for (iteration, cmd) in cmds.into_iter().enumerate() {
            let fence = d
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .unwrap();
            d.queue_submit(
                q,
                &[vk::SubmitInfo::default().command_buffers(&[cmd])],
                fence,
            )
            .unwrap();
            d.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
            d.destroy_fence(fence, None);
            if readback {
                let a = images[0].read(d);
                let b = images[1].read(d);
                verify(&a, bgra, multi, COLORS[2 * iteration]);
                verify(&b, bgra, multi, COLORS[1]);
                if let Some((prior_a, prior_b)) = previous {
                    assert_ne!(a, prior_a);
                    assert_eq!(b, prior_b);
                }
                previous = Some((a, b));
            }
        }
        d.destroy_command_pool(pool, None);
        d.destroy_pipeline(pipeline, None);
        d.destroy_pipeline_layout(layout, None);
        d.destroy_buffer(vertices, None);
        d.free_memory(mem, None);
        d.destroy_framebuffer(fb, None);
        d.destroy_render_pass(pass, None);
        for image in images.into_iter().chain(sources.into_iter().flatten()) {
            image.destroy(d);
        }
    }
}

fn run(d: &ash::Device, coherent: u32, label: &str) {
    for multi in [false, true] {
        for format in FORMATS {
            exercise(d, format, multi, coherent, true);
        }
        let samples = if multi { 4 } else { 1 };
        eprintln!("{label} imageless samples={samples}, A/B/A pixels verified");
    }
}

#[test]
#[ignore = "requires isolated Lavapipe with Khronos validation"]
fn software_imageless_reference() {
    reference::reference(SOFTWARE, &[], |_, instance, p, name| unsafe {
        let mut enabled = vk::PhysicalDeviceImagelessFramebufferFeatures::default();
        let mut sync = vk::PhysicalDeviceSynchronization2Features::default();
        let mut supported = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut enabled)
            .push_next(&mut sync);
        instance.get_physical_device_features2(p, &mut supported);
        assert_eq!(
            (enabled.imageless_framebuffer, sync.synchronization2),
            (1, 1)
        );
        assert_eq!(
            instance
                .get_physical_device_properties(p)
                .limits
                .standard_sample_locations,
            1
        );
        let mem = instance.get_physical_device_memory_properties(p);
        let access = vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_VISIBLE;
        let coherent = mem.memory_types[..mem.memory_type_count as usize]
            .iter()
            .enumerate()
            .filter(|(_, ty)| ty.property_flags.contains(access))
            .fold(0, |mask, (i, _)| mask | 1 << i);
        device(|info| {
            let d = instance.create_device(p, info, None).unwrap();
            run(&d, coherent, &format!("software reference {name},"));
            d.destroy_device(None);
        });
    });
}

#[cfg(target_arch = "aarch64")]
#[test]
#[ignore = "requires an explicitly selected G31 and submits real draws"]
fn hardware_imageless_readback() {
    let physical = crate::physical::diagnostic().expect("select an explicit G31 render node");
    let p = vk::PhysicalDevice::from_raw(ptr::from_ref(&physical).expose_provenance() as u64);
    device(|info| unsafe {
        let mut device = vk::Device::null();
        assert_eq!(open(p, info, ptr::null(), &mut device), vk::Result::SUCCESS);
        let d = ash::Device::load_with(
            |n| proc_addr(device, n.as_ptr()).map_or(ptr::null(), |f| f as *const c_void),
            device,
        );
        run(&d, 1, "hardware");
        d.destroy_device(None);
    });
}
