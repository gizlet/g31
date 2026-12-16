//! One workload for the loader recorder, independent software reference
//! and explicitly selected board. The recorder never produces pixels.
#[cfg(target_os = "linux")]
pub(super) mod direct;
#[cfg(target_os = "linux")]
mod events;
#[cfg(target_os = "linux")]
pub(super) mod imageless;
pub(super) mod msaa;
#[cfg(target_os = "linux")]
pub(super) mod reference;
#[cfg(target_os = "linux")]
pub(super) mod robust;
pub(super) mod sampled;
use super::*;
#[cfg(target_os = "linux")]
use vk::{AccessFlags2 as Access, ImageLayout as L, PipelineStageFlags2 as Stage};

const EXTENT: vk::Extent2D = vk::Extent2D {
    width: 16,
    height: 8,
};
#[cfg(target_os = "linux")]
const COLOR: vk::ClearValue = vk::ClearValue {
    color: vk::ClearColorValue {
        float32: [0., 1., 0., 1.],
    },
};
const AREA: vk::Rect2D = vk::Rect2D {
    offset: vk::Offset2D { x: 0, y: 0 },
    extent: EXTENT,
};

fn expected(x: usize, y: usize, bgra: bool) -> [u8; 4] {
    // Pixel centers in half-pixel units. The three vertices transform to
    // (4,2), (28,2), (16,13). No sample center lies on an edge.
    let (u, v) = (2 * x as i32 + 1, 2 * y as i32 + 1);
    if v <= 2 || (u - 4) * 11 <= 12 * (v - 2) || (28 - u) * 11 <= 12 * (v - 2) {
        return [0, 255, 0, 255];
    }
    tint(u, v, bgra)
}

fn tint(u: i32, v: i32, bgra: bool) -> [u8; 4] {
    // The fragment inputs are normalized x/y, a constant quarter and one.
    let mut texel = [
        ((u * 255 + 16) / 32) as u8,
        ((v * 255 + 8) / 16) as u8,
        64,
        255,
    ];
    if bgra {
        texel.swap(0, 2)
    }
    texel
}

#[test]
fn reference_covers_every_row_and_both_channel_orders() {
    let counts: [usize; 8] = std::array::from_fn(|y| {
        (0..16)
            .filter(|&x| expected(x, y, false) != [0, 255, 0, 255])
            .count()
    });
    assert_eq!(counts, [0, 10, 8, 6, 4, 2, 0, 0]);
    assert_eq!(expected(8, 4, false), [135, 143, 64, 255]);
    assert_eq!(expected(8, 4, true), [64, 143, 135, 255]);
}
#[cfg(target_os = "linux")]
fn range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .level_count(1)
        .layer_count(1)
}

unsafe fn load_pipeline(
    d: &ash::Device,
    pass: vk::RenderPass,
    format: vk::Format,
    coverage: Option<(u32, bool)>,
    inspect: impl FnOnce(&vk::GraphicsPipelineCreateInfo<'_>),
) -> (vk::PipelineLayout, vk::Pipeline) {
    unsafe {
        build_pipeline(
            d,
            pass,
            format,
            coverage,
            include_bytes!("../../../../compiler/tests/shaders/vulkan.frag.spv"),
            |pipe| {
                inspect(pipe);
                d.create_graphics_pipelines(vk::PipelineCache::null(), &[*pipe], None)
                    .unwrap()[0]
            },
        )
    }
}

unsafe fn build_pipeline(
    d: &ash::Device,
    pass: vk::RenderPass,
    format: vk::Format,
    coverage: Option<(u32, bool)>,
    fragment: &[u8],
    create: impl FnOnce(&vk::GraphicsPipelineCreateInfo<'_>) -> vk::Pipeline,
) -> (vk::PipelineLayout, vk::Pipeline) {
    unsafe {
        build_modules(
            d,
            pass,
            format,
            coverage,
            include_bytes!("../../../../compiler/tests/shaders/vulkan.vert.spv"),
            fragment,
            create,
        )
    }
}

unsafe fn build_modules(
    d: &ash::Device,
    pass: vk::RenderPass,
    format: vk::Format,
    coverage: Option<(u32, bool)>,
    vertex: &[u8],
    fragment: &[u8],
    create: impl FnOnce(&vk::GraphicsPipelineCreateInfo<'_>) -> vk::Pipeline,
) -> (vk::PipelineLayout, vk::Pipeline) {
    // SAFETY: all host descriptor arrays and SPIR-V words stay live through
    // their creation call. The shader module handles are then released.
    unsafe {
        let modules = [vertex, fragment].map(|src| {
            let code: Vec<_> = src
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_le_bytes)
                .collect();
            d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)
                .unwrap()
        });
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(modules[0])
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(modules[1])
                .name(c"main"),
        ];
        let binding = [vk::VertexInputBindingDescription::default().stride(12)];
        let attr = [vk::VertexInputAttributeDescription::default()
            .offset(4)
            .format(vk::Format::R32G32_SFLOAT)];
        let input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&binding)
            .vertex_attribute_descriptions(&attr);
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewports = [vk::Viewport::default().width(16.).height(8.).max_depth(1.)];
        let scissors = [AREA];
        let view = vk::PipelineViewportStateCreateInfo::default()
            .viewports(&viewports)
            .scissors(&scissors);
        let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.);
        let mut samples = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let words;
        if let Some((mask, alpha)) = coverage {
            words = [mask];
            samples = samples
                .rasterization_samples(vk::SampleCountFlags::TYPE_4)
                .sample_mask(&words)
                .alpha_to_coverage_enable(alpha);
        }
        let write = [vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&write);
        let layout = d
            .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)
            .unwrap();
        let mut pipe = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&input)
            .input_assembly_state(&assembly)
            .viewport_state(&view)
            .rasterization_state(&raster)
            .multisample_state(&samples)
            .color_blend_state(&blend)
            .layout(layout)
            .render_pass(pass);
        let formats = [format];
        let mut color =
            vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
        let states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&states);
        if pass == vk::RenderPass::null() {
            pipe = pipe.push_next(&mut color).dynamic_state(&dynamic);
        }
        let p = create(&pipe);
        for module in modules {
            d.destroy_shader_module(module, None)
        }
        (layout, p)
    }
}

#[test]
fn graphics_creation_rejects_incompatible_states_without_leaking_partial_handles() {
    // SAFETY: no queue work or BO allocation. Only the real immutable core
    // shader compiler is used. The null device token is valid for close.
    unsafe {
        let api = g31_abi::resolve(
            g31_core::g31_get_api_v1,
            g31_abi::GRAPHICS_TABLE_FEATURES | g31_abi::COMPUTE | g31_abi::COMPUTE_1D,
        )
        .unwrap();
        let render = Arc::new(queue::Render {
            api,
            device: ptr::null_mut(),
        });
        let mut logical = Logical::new(
            queue::Queue::from_render(render, 4).unwrap(),
            &*(api.compute)(),
            false,
            true,
        );
        logical.dynamic_rendering = true;
        let h = vk::Device::new_handle(
            logical,
            Allocator::default(),
            vk::SystemAllocationScope::DEVICE,
        )
        .unwrap();
        let d = ash::Device::load_with(
            |name| proc_addr(h, name.as_ptr()).map_or(ptr::null(), |f| f as *const c_void),
            h,
        );
        let (layout, pipeline) = load_pipeline(
            &d,
            vk::RenderPass::null(),
            vk::Format::R8G8B8A8_UNORM,
            None,
            |pipe| {
                let reject = |p: vk::GraphicsPipelineCreateInfo<'_>| {
                    let (handles, _) = d
                        .create_graphics_pipelines(vk::PipelineCache::null(), &[p], None)
                        .unwrap_err();
                    assert_eq!(handles, [vk::Pipeline::null()]);
                };
                let mut bad = *pipe;
                bad.p_stages = ptr::null();
                reject(bad);
                bad = *pipe;
                bad.stage_count = 1;
                reject(bad);
                bad = *pipe;
                bad.p_next = ptr::null();
                reject(bad);
                let raster = (*pipe.p_rasterization_state).cull_mode(vk::CullModeFlags::BACK);
                bad = *pipe;
                bad.p_rasterization_state = &raster;
                reject(bad);
                let blend = (*pipe.p_color_blend_state).logic_op_enable(true);
                bad = *pipe;
                bad.p_color_blend_state = &blend;
                reject(bad);
                let input = *pipe.p_vertex_input_state;
                let format =
                    (*input.p_vertex_attribute_descriptions).format(vk::Format::R32G32B32_SFLOAT);
                let input = vk::PipelineVertexInputStateCreateInfo {
                    p_vertex_attribute_descriptions: &format,
                    ..input
                };
                bad = *pipe;
                bad.p_vertex_input_state = &input;
                reject(bad);
                let (handles, _) = d
                    .create_graphics_pipelines(vk::PipelineCache::null(), &[*pipe, bad], None)
                    .unwrap_err();
                assert_ne!(handles[0], vk::Pipeline::null());
                assert_eq!(handles[1], vk::Pipeline::null());
                d.destroy_pipeline(handles[0], None);
            },
        );
        d.destroy_pipeline(pipeline, None);
        d.destroy_pipeline_layout(layout, None);
        d.destroy_device(None);
    }
}

#[cfg(target_os = "linux")]
fn allocation(
    need: vk::MemoryRequirements,
    min: u64,
    tail: u64,
    types: u32,
) -> (u64, u64, vk::MemoryAllocateInfo<'static>) {
    let offset = min.next_multiple_of(need.alignment);
    let size = offset
        .checked_add(need.size)
        .unwrap()
        .checked_add(tail)
        .unwrap();
    let candidates = need.memory_type_bits & types;
    assert_ne!(candidates, 0);
    (
        offset,
        size,
        vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(candidates.trailing_zeros()),
    )
}

#[cfg(target_os = "linux")]
unsafe fn vertex_buffer(d: &ash::Device, coherent: u32) -> (vk::Buffer, vk::DeviceMemory) {
    // SAFETY: the binding includes the complete allocation requirement and
    // the mapped host-coherent store remains accessible through unmap.
    unsafe {
        let vertices = d
            .create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(96)
                    .usage(vk::BufferUsageFlags::VERTEX_BUFFER),
                None,
            )
            .unwrap();
        let (vertex_base, vertex_total, allocate) =
            allocation(d.get_buffer_memory_requirements(vertices), 32, 0, coherent);
        let mem = d.allocate_memory(&allocate, None).unwrap();
        d.bind_buffer_memory(vertices, mem, vertex_base).unwrap();
        let mut data = [f32::NAN; 24];
        // Aligned BO base + bind offset 8 + firstVertex 1 * 12 + attr 4.
        for (i, xy) in [[-0.75, -0.75], [0.75, -0.75], [0., 0.625]]
            .iter()
            .enumerate()
        {
            data[6 + i * 3..8 + i * 3].copy_from_slice(xy);
        }
        let bytes = d
            .map_memory(mem, 0, vertex_total, vk::MemoryMapFlags::empty())
            .unwrap()
            .cast::<u8>();
        ptr::copy_nonoverlapping(
            data.as_ptr().cast::<u8>(),
            bytes.add(vertex_base as usize),
            size_of_val(&data),
        );
        d.unmap_memory(mem);
        (vertices, mem)
    }
}

#[cfg(target_os = "linux")]
pub(super) fn exercise(d: &ash::Device, dynamic: bool, readback: bool, coherent: u32) {
    draw_case(d, dynamic, readback, coherent, false)
}

#[cfg(target_os = "linux")]
pub(super) fn draw_case(
    d: &ash::Device,
    dynamic: bool,
    readback: bool,
    coherent: u32,
    promoted: bool,
) {
    draw_with_vertices(d, dynamic, readback, coherent, promoted, None, None);
}

#[cfg(target_os = "linux")]
pub(super) fn timed(
    d: &ash::Device,
    dynamic: bool,
    readback: bool,
    coherent: u32,
    bits: u32,
) -> [u64; 6] {
    // SAFETY: draw_with_vertices waits for its submission before returning.
    unsafe {
        let pool = d
            .create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(6),
                None,
            )
            .unwrap();
        draw_with_vertices(d, dynamic, readback, coherent, false, None, Some(pool));
        let mut results = [[0u64; 2]; 6];
        d.get_query_pool_results(
            pool,
            0,
            &mut results,
            vk::QueryResultFlags::TYPE_64
                | vk::QueryResultFlags::WAIT
                | vk::QueryResultFlags::WITH_AVAILABILITY,
        )
        .unwrap();
        d.destroy_query_pool(pool, None);
        let mask = u64::MAX >> (64 - bits);
        let ticks = results.map(|[tick, available]| {
            assert!(available != 0 && tick & !mask == 0);
            tick
        });
        // HOST is a pseudo-stage. Do not infer GPU draw order from its two samples.
        for pair in ticks[..4].windows(2) {
            assert!(
                pair[1].wrapping_sub(pair[0]) & mask <= mask / 2,
                "unordered timestamp pair {pair:?}"
            );
        }
        ticks
    }
}

#[cfg(target_os = "linux")]
fn draw_with_vertices(
    d: &ash::Device,
    dynamic: bool,
    readback: bool,
    coherent: u32,
    promoted: bool,
    robust: Option<(robust::Case, bool)>,
    timestamps: Option<vk::QueryPool>,
) {
    let vertices_case = robust.map(|c| c.0);
    let format = if dynamic {
        vk::Format::B8G8R8A8_UNORM
    } else {
        vk::Format::R8G8B8A8_UNORM
    };
    // SAFETY: binding offsets and map ranges are within the allocations.
    // All GPU-visible objects stay live until completion of the final fence.
    unsafe {
        let pool = d
            .create_command_pool(&vk::CommandPoolCreateInfo::default(), None)
            .unwrap();
        let cmd = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1),
            )
            .unwrap()[0];
        let image = d
            .create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width: 16,
                        height: 8,
                        depth: 1,
                    })
                    .array_layers(1)
                    .mip_levels(1)
                    .tiling(vk::ImageTiling::LINEAR)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT),
                None,
            )
            .unwrap();
        let (base, total, allocate) =
            allocation(d.get_image_memory_requirements(image), 64, 0, coherent);
        let storage = d.allocate_memory(&allocate, None).unwrap();
        d.bind_image_memory(image, storage, base).unwrap();
        let sub = d.get_image_subresource_layout(
            image,
            vk::ImageSubresource::default().aspect_mask(vk::ImageAspectFlags::COLOR),
        );
        let origin = usize::try_from(base.checked_add(sub.offset).unwrap()).unwrap();
        let pitch = usize::try_from(sub.row_pitch).unwrap();
        assert!(pitch >= 64 && origin + 7 * pitch + 64 <= total as usize);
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
        let mut pass = vk::RenderPass::null();
        let mut fb = vk::Framebuffer::null();
        if !dynamic {
            let attachment = [vk::AttachmentDescription::default()
                .format(format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .initial_layout(L::UNDEFINED)
                .final_layout(L::GENERAL)];
            let refs = [vk::AttachmentReference::default().layout(L::COLOR_ATTACHMENT_OPTIMAL)];
            let subpasses = [vk::SubpassDescription::default().color_attachments(&refs)];
            pass = d
                .create_render_pass(
                    &vk::RenderPassCreateInfo::default()
                        .attachments(&attachment)
                        .subpasses(&subpasses),
                    None,
                )
                .unwrap();
            fb = d
                .create_framebuffer(
                    &vk::FramebufferCreateInfo::default()
                        .render_pass(pass)
                        .attachments(&[view])
                        .width(16)
                        .height(8)
                        .layers(1),
                    None,
                )
                .unwrap();
        }
        // The vertex shader supplies vec4. The alternate fragment consumes
        // xyz and restores the original opaque alpha. Its pixels must match
        // the ordinary gradient, including all untouched background bytes.
        let (layout, pipeline) = if promoted {
            build_pipeline(
                d,
                pass,
                format,
                None,
                include_bytes!("../../../../compiler/tests/shaders/vulkan-vec3.frag.spv"),
                |pipe| {
                    super::promotion::round_trip(d, !readback, |cache, flags, report| {
                        let mut out = vk::PipelineCreationFeedbackCreateInfo::default()
                            .pipeline_creation_feedback(report);
                        let info = pipe.flags(flags).push_next(&mut out);
                        d.create_graphics_pipelines(cache, &[info], None)
                    })
                },
            )
        } else {
            load_pipeline(d, pass, format, None, |_| {})
        };
        d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
            .unwrap();
        if let Some(q) = timestamps {
            d.cmd_reset_query_pool(cmd, q, 0, 6);
            d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, q, 0);
        }
        let (vertices, mem) = match vertices_case {
            None => vertex_buffer(d, coherent),
            Some(case) => case.vertices(d, cmd, coherent),
        };
        let barrier = |old, new, src, dst, read, write| {
            vk::ImageMemoryBarrier2::default()
                .image(image)
                .subresource_range(range())
                .old_layout(old)
                .new_layout(new)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .src_stage_mask(src)
                .dst_stage_mask(dst)
                .src_access_mask(read)
                .dst_access_mask(write)
        };
        if dynamic {
            d.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&[barrier(
                    L::UNDEFINED,
                    L::COLOR_ATTACHMENT_OPTIMAL,
                    Stage::TOP_OF_PIPE,
                    Stage::COLOR_ATTACHMENT_OUTPUT,
                    Access::empty(),
                    Access::COLOR_ATTACHMENT_WRITE,
                )]),
            );
            let attachments = [vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(L::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(COLOR)];
            d.cmd_begin_rendering(
                cmd,
                &vk::RenderingInfo::default()
                    .render_area(AREA)
                    .layer_count(1)
                    .color_attachments(&attachments),
            );
        } else {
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
        if let Some(q) = timestamps {
            d.cmd_write_timestamp2(cmd, Stage::COLOR_ATTACHMENT_OUTPUT, q, 1);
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
        d.cmd_draw(cmd, vertices_case.map_or(3, robust::Case::count), 1, 1, 0);
        if let Some(q) = timestamps {
            d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::ALL_GRAPHICS, q, 2);
        }
        if dynamic {
            d.cmd_end_rendering(cmd)
        } else {
            d.cmd_end_render_pass(cmd)
        }
        if let Some(q) = timestamps {
            d.cmd_write_timestamp2(cmd, Stage::BOTTOM_OF_PIPE, q, 3);
            d.cmd_write_timestamp(cmd, vk::PipelineStageFlags::HOST, q, 4);
            d.cmd_write_timestamp2(cmd, Stage::HOST, q, 5);
        }
        d.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().image_memory_barriers(&[barrier(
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
        d.end_command_buffer(cmd).unwrap();
        let fence = d
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .unwrap();
        d.queue_submit(
            d.get_device_queue(0, 0),
            &[vk::SubmitInfo::default().command_buffers(&[cmd])],
            fence,
        )
        .unwrap();
        d.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
        if readback {
            let p = d
                .map_memory(storage, 0, total, vk::MemoryMapFlags::empty())
                .unwrap()
                .cast::<u8>();
            let img = std::slice::from_raw_parts(p, total as usize);
            for y in 0..8 {
                for x in 0..16 {
                    let at = origin + y * pitch + 4 * x;
                    if let Some(case) = vertices_case {
                        case.verify(x, y, dynamic, &img[at..at + 4], robust.is_some_and(|c| c.1));
                        continue;
                    }
                    let want = expected(x, y, dynamic);
                    let tolerance = if want == [0, 255, 0, 255] { 0 } else { 1 };
                    let pixel = &img[at..at + 4];
                    assert!(
                        pixel
                            .iter()
                            .zip(want)
                            .all(|(&got, channel)| got.abs_diff(channel) <= tolerance),
                        "pixel ({x},{y}) {pixel:?}, expected {want:?}"
                    );
                }
            }
            d.unmap_memory(storage);
        }
        d.destroy_fence(fence, None);
        d.destroy_command_pool(pool, None);
        d.destroy_pipeline(pipeline, None);
        d.destroy_pipeline_layout(layout, None);
        d.destroy_buffer(vertices, None);
        d.free_memory(mem, None);
        if !dynamic {
            d.destroy_framebuffer(fb, None);
            d.destroy_render_pass(pass, None);
        }
        d.destroy_image_view(view, None);
        d.destroy_image(image, None);
        d.free_memory(storage, None);
    }
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
#[test]
#[ignore = "requires an explicit diagnostic G31 render node and submits real GPU draws"]
fn hardware_graphics_readback() {
    hardware(|api, dynamic| exercise(api, dynamic, true, 1));
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
#[test]
#[ignore = "requires an explicit diagnostic G31 render node and submits real GPU resolves"]
fn hardware_msaa_readback() {
    hardware(|api, dynamic| {
        for format in [vk::Format::R8G8B8A8_UNORM, vk::Format::B8G8R8A8_UNORM] {
            for mode in [msaa::Mode::Attachment, msaa::Mode::Regions] {
                msaa::exercise(api, dynamic, format, mode, true, 1);
            }
        }
    });
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
fn hardware(work: impl Fn(&ash::Device, bool)) {
    hardware_with_sampling(false, work)
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
fn hardware_with_sampling(sampled: bool, work: impl Fn(&ash::Device, bool)) {
    hardware_features(sampled, false, work)
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
fn hardware_features(sampled: bool, robust: bool, work: impl Fn(&ash::Device, bool)) {
    let physical = crate::physical::diagnostic()
        .expect("set G31_DIAGNOSTIC and G31_RENDER_NODE on a real G31 board");
    let p = vk::PhysicalDevice::from_raw(ptr::from_ref(&physical).expose_provenance() as u64);
    let mut request = vk::PhysicalDeviceFeatures::default().robust_buffer_access(robust);
    if sampled {
        let raw = crate::physical::lookup(b"vkGetPhysicalDeviceFeatures").unwrap();
        let mut supported = vk::PhysicalDeviceFeatures::default();
        // SAFETY: the registered Vulkan PFN operates on the diagnostic
        // physical device. Its storage lives until all devices are closed.
        unsafe {
            let query = std::mem::transmute::<
                unsafe extern "system" fn(),
                vk::PFN_vkGetPhysicalDeviceFeatures,
            >(raw);
            query(p, &mut supported);
        }
        assert_eq!(supported.texture_compression_etc2, vk::TRUE);
        assert_eq!(supported.texture_compression_astc_ldr, vk::TRUE);
        request = request
            .texture_compression_etc2(true)
            .texture_compression_astc_ldr(true)
            .texture_compression_bc(supported.texture_compression_bc != 0);
    }
    for dynamic in [false, true] {
        let queues = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.])];
        let mut features = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(dynamic)
            .synchronization2(true);
        let mut info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .push_next(&mut features);
        if sampled || robust {
            info = info.enabled_features(&request);
        }
        unsafe {
            let mut d = vk::Device::null();
            assert_eq!(open(p, &info, ptr::null(), &mut d), vk::Result::SUCCESS);
            let api = ash::Device::load_with(
                |name| proc_addr(d, name.as_ptr()).map_or(ptr::null(), |f| f as *const c_void),
                d,
            );
            work(&api, dynamic);
            api.destroy_device(None);
        }
    }
}
