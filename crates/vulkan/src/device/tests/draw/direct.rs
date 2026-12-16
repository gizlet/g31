//! Direct draws must keep their original shader-visible base values
//! across internal batches. The indirect tests also reuse these shaders.
use super::*;
use crate::device::tests::storage::{GUARD, Storage};
use msaa::{Image, Mode, Pixels};

pub(in crate::device::tests) mod indexed;
pub(in crate::device::tests) mod jm;
mod producer;

const TEST: &str = "device::tests::draw::direct::software_direct_reference";
pub(in crate::device::tests) const FRAGMENT: &[u8] =
    include_bytes!("../../../../../compiler/tests/shaders/vulkan.frag.spv");
macro_rules! shader {
    ($v:literal) => {
        include_bytes!(concat!(
            "../../../../../compiler/tests/shaders/draw/params-vulkan",
            $v,
            ".spv"
        ))
    };
}
pub(in crate::device::tests) const MODULES: [&[u8]; 8] = [
    shader!("1.0-raw"),
    shader!("1.0-opt"),
    shader!("1.1-raw"),
    shader!("1.1-opt"),
    shader!("1.2-raw"),
    shader!("1.2-opt"),
    shader!("1.3-raw"),
    shader!("1.3-opt"),
];

// The last logical draw has 1,024 triangles. The current 1x batch holds
// 1,022, reserving two triangles to restore prior attachment contents.
// Only the first and last two triangles are visible. gl_BaseVertex is
// still 73, including the six vertices after the split.
const FIRST: u32 = 73;
const SPLIT: u32 = 3066;
const CALLS: [[u32; 4]; 8] = [
    [6, 1, 0, 17],
    // Each instance sees the same base, even the final overdraw.
    [6, 3, 11, 65],
    [0, 1, 25, 53],
    [2, 1, 25, 61],
    [6, 0, 37, 43],
    [6, 1, 49, 0xffff_fed7],
    [6, 1, 61, 0x0100_0003],
    [SPLIT + 6, 1, FIRST, 143],
];

fn vertices(mirror: bool) -> Vec<[u32; 4]> {
    let words = (FIRST + SPLIT + 6) as usize * 3;
    let mut records = vec![[GUARD; 4]; words.div_ceil(4)];
    let data = records.as_flattened_mut();
    for row in data[..words].as_chunks_mut::<3>().0 {
        row[1..].fill((-2f32).to_bits());
    }
    for (i, first) in [0, 11, 25, 37, 49, 61, FIRST, FIRST + SPLIT]
        .into_iter()
        .enumerate()
    {
        let index = if mirror { 7 - i } else { i };
        let x = (index % 4) as f32 * 0.5 - 1.;
        let y = (index / 4) as f32 - 1.;
        for (j, (u, v)) in [
            (0., 0.),
            (0.5, 0.),
            (0., 1.),
            (0., 1.),
            (0.5, 0.),
            (0.5, 1.),
        ]
        .into_iter()
        .enumerate()
        {
            let at = 3 * (first as usize + j) + 1;
            data[at] = (x + u).to_bits();
            data[at + 1] = (y + v).to_bits();
        }
    }
    records
}

fn expected(index: usize, mirror: bool, bgra: bool) -> [u8; 4] {
    // In independent byte units the shader encodes BaseVertex + 16,
    // signed BaseInstance, DrawIndex and opaque alpha. Direct DrawIndex
    // is zero after every preceding direct command, including no-ops.
    const TILES: [[u8; 4]; 8] = [
        [16, 17, 0, 255],
        [27, 65, 0, 255],
        [0, 255, 0, 255],
        [0, 255, 0, 255],
        [65, 0, 0, 255],
        [77, 255, 0, 255],
        [89, 143, 0, 255],
        [89, 143, 0, 255],
    ];
    let cell = (index / 64) * 4 + (index % 16) / 4;
    let mut pixel = TILES[if mirror { 7 - cell } else { cell }];
    if bgra {
        pixel.swap(0, 2);
    }
    pixel
}

fn incorrect(data: &Pixels, mirror: bool, bgra: bool) -> Option<usize> {
    data.iter()
        .enumerate()
        .position(|(i, &got)| got != expected(i, mirror, bgra))
}

#[test]
fn detect_stale_binding_draw_index_signedness_and_batch_origin() {
    let reference: Pixels = std::array::from_fn(|i| expected(i, false, false));
    assert!(incorrect(&reference, false, false).is_none());
    assert!(incorrect(&reference, true, false).is_some());
    assert!(incorrect(&reference, false, true).is_some());
    for (cell, wrong) in [
        (0, [17, 17, 0, 255]),   // an input fetch offset is not firstVertex
        (1, [27, 65, 1, 255]),   // command number is not DrawIndex
        (1, [27, 67, 0, 255]),   // InstanceIndex is not BaseInstance
        (2, [41, 53, 0, 255]),   // zero or incomplete vertices
        (3, [53, 43, 0, 255]),   // zero instances
        (4, [65, 255, 0, 255]),  // conversion from unsigned instead of signed
        (5, [77, 3, 0, 255]),    // low-byte truncation
        (7, [255, 143, 0, 255]), // internal batch start leaked to shader
        (7, [89, 143, 1, 255]),  // split is still one draw
    ] {
        let at = cell / 4 * 64 + cell % 4 * 4;
        let mut image = reference;
        image[at] = wrong;
        assert_eq!(incorrect(&image, false, false), Some(at));
    }
}

fn render_pass(d: &ash::Device, format: vk::Format) -> vk::RenderPass {
    let attachment = [vk::AttachmentDescription::default()
        .format(format)
        .samples(vk::SampleCountFlags::TYPE_1)
        .load_op(vk::AttachmentLoadOp::CLEAR)
        .store_op(vk::AttachmentStoreOp::STORE)
        .initial_layout(L::UNDEFINED)
        .final_layout(L::GENERAL)];
    let color = [vk::AttachmentReference::default().layout(L::COLOR_ATTACHMENT_OPTIMAL)];
    let sub = [vk::SubpassDescription::default().color_attachments(&color)];
    unsafe {
        d.create_render_pass(
            &vk::RenderPassCreateInfo::default()
                .attachments(&attachment)
                .subpasses(&sub),
            None,
        )
        .unwrap()
    }
}

unsafe fn begin(
    d: &ash::Device,
    c: vk::CommandBuffer,
    image: &Image,
    pass: vk::RenderPass,
    fb: vk::Framebuffer,
) {
    let dynamic = pass == vk::RenderPass::null();
    unsafe {
        if dynamic {
            d.cmd_pipeline_barrier2(
                c,
                &vk::DependencyInfo::default().image_memory_barriers(&[image.barrier(
                    L::UNDEFINED,
                    L::COLOR_ATTACHMENT_OPTIMAL,
                    Stage::TOP_OF_PIPE,
                    Stage::COLOR_ATTACHMENT_OUTPUT,
                    Access::empty(),
                    Access::COLOR_ATTACHMENT_WRITE,
                )]),
            );
            let attachment = [vk::RenderingAttachmentInfo::default()
                .image_view(image.view)
                .image_layout(L::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(COLOR)];
            d.cmd_begin_rendering(
                c,
                &vk::RenderingInfo::default()
                    .render_area(AREA)
                    .layer_count(1)
                    .color_attachments(&attachment),
            );
            d.cmd_set_viewport(
                c,
                0,
                &[vk::Viewport::default().width(16.).height(8.).max_depth(1.)],
            );
            d.cmd_set_scissor(c, 0, &[AREA]);
        } else {
            d.cmd_begin_render_pass(
                c,
                &vk::RenderPassBeginInfo::default()
                    .render_pass(pass)
                    .framebuffer(fb)
                    .render_area(AREA)
                    .clear_values(&[COLOR]),
                vk::SubpassContents::INLINE,
            );
        }
    }
}
unsafe fn finish(d: &ash::Device, c: vk::CommandBuffer, image: &Image, dynamic: bool) {
    unsafe {
        if dynamic {
            d.cmd_end_rendering(c)
        } else {
            d.cmd_end_render_pass(c)
        }
        d.cmd_pipeline_barrier2(
            c,
            &vk::DependencyInfo::default().image_memory_barriers(&[image.barrier(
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
            )]),
        );
    }
}

pub(in crate::device::tests) fn exercise(
    d: &ash::Device,
    coherent: u32,
    format: vk::Format,
    dynamic: bool,
    readback: bool,
) {
    let bgra = format == vk::Format::B8G8R8A8_UNORM;
    // The same command buffer and bindings run A/B/A. Host writes and
    // readback occur only between the preceding fence and next submit.
    unsafe {
        let image = Image::allocate(d, format, Mode::Attachment, false, coherent, readback, None);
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
        let [a, b] = [false, true].map(vertices);
        let input = Storage::new(
            d,
            coherent,
            8,
            a.len() as u64 * 16,
            vk::BufferUsageFlags::VERTEX_BUFFER,
        );
        let pool = d
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
            .unwrap();
        let cmds = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1),
            )
            .unwrap();
        let c = cmds[0];
        let queue = d.get_device_queue(0, 0);
        let fence = d.create_fence(&Default::default(), None).unwrap();
        for (version, code) in MODULES.into_iter().enumerate() {
            let (layout, pipeline) = build_modules(d, pass, format, None, code, FRAGMENT, |info| {
                d.create_graphics_pipelines(vk::PipelineCache::null(), &[*info], None)
                    .unwrap()[0]
            });
            d.begin_command_buffer(c, &Default::default()).unwrap();
            begin(d, c, &image, pass, fb);
            d.cmd_bind_pipeline(c, vk::PipelineBindPoint::GRAPHICS, pipeline);
            d.cmd_bind_vertex_buffers(c, 0, &[input.buffer], &[input.offset]);
            for [count, instances, first, base] in CALLS {
                d.cmd_draw(c, count, instances, first, base);
            }
            finish(d, c, &image, dynamic);
            d.end_command_buffer(c).unwrap();
            for (mirror, records) in [(false, &a), (true, &b), (false, &a)] {
                input.initialize(records);
                d.queue_submit(
                    queue,
                    &[vk::SubmitInfo::default().command_buffers(&cmds)],
                    fence,
                )
                .unwrap();
                d.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
                d.reset_fences(&[fence]).unwrap();
                input.verify(records);
                if !readback {
                    continue;
                }
                let pixels = image.read(d);
                if let Some(i) = incorrect(&pixels, mirror, bgra) {
                    panic!(
                        "module {version}, dynamic={dynamic}, BGRA={bgra}, mirror={mirror}, pixel ({},{}) {:?}, expected {:?}",
                        i % 16,
                        i / 16,
                        pixels[i],
                        expected(i, mirror, bgra)
                    );
                }
            }
            d.reset_command_buffer(c, vk::CommandBufferResetFlags::empty())
                .unwrap();
            d.destroy_pipeline(pipeline, None);
            d.destroy_pipeline_layout(layout, None);
        }
        d.destroy_fence(fence, None);
        d.destroy_command_pool(pool, None);
        if !dynamic {
            d.destroy_framebuffer(fb, None);
            d.destroy_render_pass(pass, None);
        }
        image.destroy(d)
    }
}

// The first triangle stays on the original BO. The second has two full
// vertices and half of a third attribute, so the exact G31 policy uses
// a transient triangle. Neither the second batch nor the second instance
// changes the logical draw's base values.
pub(in crate::device::tests) fn tail(d: &ash::Device, coherent: u32, readback: Option<bool>) {
    let format = vk::Format::R8G8B8A8_UNORM;
    let pass = vk::RenderPass::null();
    // SAFETY: all resources outlive the final fence, including the transfer
    // source data retained at recording and both image guards.
    unsafe {
        let image = Image::allocate(
            d,
            format,
            Mode::Attachment,
            false,
            coherent,
            readback.is_some(),
            None,
        );
        let (layout, pipeline) =
            build_modules(d, pass, format, None, MODULES[7], FRAGMENT, |info| {
                d.create_graphics_pipelines(vk::PipelineCache::null(), &[*info], None)
                    .unwrap()[0]
            });
        let pool = d
            .create_command_pool(&vk::CommandPoolCreateInfo::default(), None)
            .unwrap();
        let cmds = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1),
            )
            .unwrap();
        let c = cmds[0];
        d.begin_command_buffer(c, &Default::default()).unwrap();
        let (vertex, memory) = robust::Case::Half.vertices(d, c, coherent);
        begin(d, c, &image, pass, vk::Framebuffer::null());
        d.cmd_bind_pipeline(c, vk::PipelineBindPoint::GRAPHICS, pipeline);
        d.cmd_bind_vertex_buffers(c, 0, &[vertex], &[8]);
        d.cmd_draw(c, 6, 2, 1, 65);
        finish(d, c, &image, true);
        d.end_command_buffer(c).unwrap();
        let fence = d.create_fence(&Default::default(), None).unwrap();
        d.queue_submit(
            d.get_device_queue(0, 0),
            &[vk::SubmitInfo::default().command_buffers(&cmds)],
            fence,
        )
        .unwrap();
        d.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
        if let Some(strict) = readback {
            let clear = [0, 255, 0, 255];
            let drawn = [17, 65, 0, 255];
            for (i, pixel) in image.read(d).into_iter().enumerate() {
                let (x, y) = (i % 16, i / 16);
                let (u, v) = (2 * x as i32 + 1, 2 * y as i32 + 1);
                let first = super::expected(x, y, false) != clear;
                let second = v > 8 && v < 14 && (u - 16).abs() < 2 * (v - 8);
                // RBA1 may produce a different partial vertex. Every
                // covered fragment must still encode the same parameters.
                if strict || first {
                    assert_eq!(
                        pixel,
                        if first || second { drawn } else { clear },
                        "tail ({x},{y})"
                    );
                } else {
                    assert!(pixel == drawn || pixel == clear, "tail ({x},{y}) {pixel:?}");
                }
            }
        }
        d.destroy_fence(fence, None);
        d.destroy_command_pool(pool, None);
        d.destroy_pipeline(pipeline, None);
        d.destroy_pipeline_layout(layout, None);
        d.destroy_buffer(vertex, None);
        d.free_memory(memory, None);
        image.destroy(d);
    }
}

// Invalid use is restricted to the private ICD. The CPU reference and
// opted-in hardware runs always enable the feature before compiling.
pub(in crate::device::tests) fn reject_disabled(d: &ash::Device) {
    unsafe {
        for code in MODULES {
            let (layout, _) = build_modules(
                d,
                vk::RenderPass::null(),
                vk::Format::R8G8B8A8_UNORM,
                None,
                code,
                FRAGMENT,
                |pipe| {
                    let (handles, status) = d
                        .create_graphics_pipelines(vk::PipelineCache::null(), &[*pipe], None)
                        .unwrap_err();
                    assert_eq!(status, UNSUPPORTED);
                    assert_eq!(handles, [vk::Pipeline::null()]);
                    vk::Pipeline::null()
                },
            );
            d.destroy_pipeline_layout(layout, None);
        }
    }
}

fn features(p: vk::PhysicalDevice, get: vk::PFN_vkGetPhysicalDeviceFeatures2) {
    // SAFETY: the caller holds the physical device and its matching PFN.
    unsafe {
        let mut aggregate = vk::PhysicalDeviceVulkan11Features::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut features = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut aggregate)
            .push_next(&mut f13);
        get(p, &mut features);
        assert_eq!(features.features.robust_buffer_access, vk::TRUE);
        let mut single = vk::PhysicalDeviceShaderDrawParametersFeatures::default();
        get(
            p,
            &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut single),
        );
        assert_eq!(
            (
                aggregate.shader_draw_parameters,
                single.shader_draw_parameters,
                f13.dynamic_rendering,
                f13.synchronization2
            ),
            (1, 1, 1, 1)
        );
    }
}

fn readback(
    label: &str,
    coherent: u32,
    strict: bool,
    open: impl Fn(&vk::DeviceCreateInfo<'_>) -> ash::Device,
) {
    let queues = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.0])];
    for promoted in [false, true] {
        let mut standalone =
            vk::PhysicalDeviceShaderDrawParametersFeatures::default().shader_draw_parameters(true);
        let mut combined =
            vk::PhysicalDeviceVulkan11Features::default().shader_draw_parameters(true);
        let mut v13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true);
        let base = vk::PhysicalDeviceFeatures::default().robust_buffer_access(promoted);
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_features(&base)
            .push_next(&mut v13);
        let info = if promoted {
            info.push_next(&mut combined)
        } else {
            info.push_next(&mut standalone)
        };
        let d = open(&info);
        for dynamic in [false, true] {
            for format in [vk::Format::R8G8B8A8_UNORM, vk::Format::B8G8R8A8_UNORM] {
                exercise(&d, coherent, format, dynamic, true);
                eprintln!(
                    "{label} direct parameters promoted={promoted} dynamic={dynamic} format={} modules=8 submissions=24 pixels=3072 A/B/A base values and guards verified",
                    format.as_raw()
                );
            }
        }
        if promoted {
            tail(&d, coherent, Some(strict));
            eprintln!("{label} direct parameters robust tail, two instances and guards verified");
        }
        unsafe { d.destroy_device(None) };
    }
}

#[test]
#[ignore = "requires the isolated Lavapipe ICD and Khronos validation"]
fn software_direct_reference() {
    reference::reference(TEST, &[], |_, i, p, name| unsafe {
        features(p, i.fp_v1_1().get_physical_device_features2);
        let mem = i.get_physical_device_memory_properties(p);
        let need = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let coherent = mem.memory_types[..mem.memory_type_count as usize]
            .iter()
            .enumerate()
            .filter(|(_, ty)| ty.property_flags.contains(need))
            .fold(0, |mask, (j, _)| mask | 1 << j);
        readback(&format!("software {name},"), coherent, false, |info| {
            i.create_device(p, info, None).unwrap()
        });
    })
}

#[cfg(target_arch = "aarch64")]
#[test]
#[ignore = "requires a selected G31 render node and submits real draws"]
fn hardware_direct_readback() {
    let physical = crate::physical::diagnostic().expect("select a G31 render node");
    let p = vk::PhysicalDevice::from_raw(ptr::from_ref(&physical).expose_provenance() as u64);
    // SAFETY: the diagnostic physical device outlives the opened logical devices.
    unsafe {
        let get = crate::physical::lookup(b"vkGetPhysicalDeviceFeatures2").unwrap();
        features(
            p,
            std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkGetPhysicalDeviceFeatures2>(
                get,
            ),
        );
        readback("hardware", 1, true, |info| {
            let mut handle = vk::Device::null();
            assert_eq!(open(p, info, ptr::null(), &mut handle), vk::Result::SUCCESS);
            ash::Device::load_with(
                |name| proc_addr(handle, name.as_ptr()).map_or(ptr::null(), |f| f as *const c_void),
                handle,
            )
        });
    }
}
