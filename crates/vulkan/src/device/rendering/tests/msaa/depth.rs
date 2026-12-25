//! Use the real shader compiler, image allocator metadata, command recorder
//! and queue collector. Only hardware submission is absent on this fixture.
use super::*;
use g31_execution::Stage;
use pipeline::creation::tests::{fixture, shader};
use std::sync::OnceLock;

const ZS: F = F::D24_UNORM_S8_UINT;
const DEPTH_LAYOUT: L = L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

fn recorder(msaa: bool) -> App {
    static NEW: OnceLock<g31_abi::Api> = OnceLock::new();
    static OLD: OnceLock<g31_abi::Api> = OnceLock::new();
    unsafe extern "C" fn close(_: g31_abi::Handle) {}
    let api = fixture(false, false, |logical, core| {
        let table = if msaa { &NEW } else { &OLD };
        let api = table.get_or_init(|| {
            // SAFETY: copy the process-lifetime callbacks. This token has no
            // device, so neither the submit nor device close callback can run.
            let mut api = unsafe { ptr::read(core) };
            api.close = close;
            if !msaa {
                api.header.features &= !g31_abi::GRAPHICS_VK_MSAA;
            }
            api
        });
        logical.queue.backend.render = Some(Arc::new(queue::Render {
            api,
            device: ptr::from_ref(api).cast_mut().cast(),
        }));
        logical.vk_fast = true;
        assert_eq!(logical.msaa_support(), msaa);
    });
    App::with_api(RGBA, api)
}

fn pass_with_depth(api: &ash::Device, modern: bool, samples: Samples) -> Result<vk::RenderPass> {
    pass_with_stores(api, modern, samples, Store::DONT_CARE, Store::DONT_CARE)
}

fn pass_with_stores(
    api: &ash::Device,
    modern: bool,
    samples: Samples,
    color_store: Store,
    depth_store: Store,
) -> Result<vk::RenderPass> {
    let [color, resolve] = descriptions(RGBA);
    let attachments = [
        color.store_op(color_store).final_layout(ACTIVE),
        attachment(ZS)
            .samples(samples)
            .stencil_load_op(Load::CLEAR)
            .store_op(depth_store)
            .stencil_store_op(Store::DONT_CARE)
            .final_layout(DEPTH_LAYOUT),
        resolve.final_layout(ACTIVE),
    ];
    // SAFETY: attachment reference arrays and descriptions live through creation.
    unsafe {
        if modern {
            let attachments = attachments.map(|a| {
                vk::AttachmentDescription2::default()
                    .format(a.format)
                    .samples(a.samples)
                    .load_op(a.load_op)
                    .store_op(a.store_op)
                    .stencil_load_op(a.stencil_load_op)
                    .stencil_store_op(a.stencil_store_op)
                    .initial_layout(a.initial_layout)
                    .final_layout(a.final_layout)
            });
            let color = [vk::AttachmentReference2::default()
                .attachment(0)
                .layout(ACTIVE)];
            let depth = vk::AttachmentReference2::default()
                .attachment(1)
                .layout(DEPTH_LAYOUT);
            let resolve = [vk::AttachmentReference2::default()
                .attachment(2)
                .layout(ACTIVE)];
            let subpasses = [vk::SubpassDescription2::default()
                .color_attachments(&color)
                .depth_stencil_attachment(&depth)
                .resolve_attachments(&resolve)];
            api.create_render_pass2(
                &vk::RenderPassCreateInfo2::default()
                    .attachments(&attachments)
                    .subpasses(&subpasses),
                None,
            )
        } else {
            let color = [vk::AttachmentReference::default()
                .attachment(0)
                .layout(ACTIVE)];
            let depth = vk::AttachmentReference::default()
                .attachment(1)
                .layout(DEPTH_LAYOUT);
            let resolve = [vk::AttachmentReference::default()
                .attachment(2)
                .layout(ACTIVE)];
            let subpasses = [vk::SubpassDescription::default()
                .color_attachments(&color)
                .depth_stencil_attachment(&depth)
                .resolve_attachments(&resolve)];
            api.create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&attachments)
                    .subpasses(&subpasses),
                None,
            )
        }
    }
}

fn transient(format: F, usage: U) -> vk::ImageCreateInfo<'static> {
    image(format)
        .tiling(vk::ImageTiling::OPTIMAL)
        .samples(FOUR)
        .usage(usage | U::TRANSIENT_ATTACHMENT)
}

#[test]
fn old_core_keeps_color_only_resolve_and_rejects_four_sample_depth() {
    let app = recorder(false);
    let api = &app.api;
    assert!(
        unsafe { api.create_image(&transient(ZS, U::DEPTH_STENCIL_ATTACHMENT), None) }.is_err()
    );
    for modern in [false, true] {
        assert!(pass_with_depth(api, modern, FOUR).is_err());
        let pass = pass_handle(api, modern, descriptions(RGBA), [0, 1]).unwrap();
        unsafe { api.destroy_render_pass(pass, None) };
    }
}

fn pipelines(
    api: &ash::Device,
    pass: vk::RenderPass,
    layout: vk::PipelineLayout,
) -> Vec<vk::Pipeline> {
    // SAFETY: compiler inputs stay live through the synchronous creation calls.
    unsafe {
        let vs = shader(
            api,
            include_bytes!("../../../../../../compiler/tests/shaders/vulkan.vert.spv"),
        );
        let fs = shader(
            api,
            include_bytes!("../../../../../../compiler/tests/shaders/vulkan.frag.spv"),
        );
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vs)
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fs)
                .name(c"main"),
        ];
        let bindings = [vk::VertexInputBindingDescription::default().stride(8)];
        let attrs = [vk::VertexInputAttributeDescription::default().format(F::R32G32_SFLOAT)];
        let vertex = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bindings)
            .vertex_attribute_descriptions(&attrs);
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.);
        let viewport = [vk::Viewport::default()
            .width(SIZE.width as f32)
            .height(SIZE.height as f32)
            .max_depth(1.)];
        let scissor = [AREA];
        let vp = vk::PipelineViewportStateCreateInfo::default()
            .viewports(&viewport)
            .scissors(&scissor);
        let depth = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(true)
            .depth_compare_op(vk::CompareOp::LESS);
        let read_only = depth.depth_write_enable(false);
        let opaque = [vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let alpha = [opaque[0]
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)];
        let replace = vk::PipelineColorBlendStateCreateInfo::default().attachments(&opaque);
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&alpha);
        let all = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(FOUR);
        let mask = [0xffff_fff5];
        let partial = all.sample_mask(&mask).alpha_to_coverage_enable(true);
        let base = vk::GraphicsPipelineCreateInfo::default()
            .render_pass(pass)
            .layout(layout)
            .stages(&stages)
            .vertex_input_state(&vertex)
            .input_assembly_state(&assembly)
            .rasterization_state(&raster)
            .viewport_state(&vp)
            .depth_stencil_state(&depth)
            .color_blend_state(&replace)
            .multisample_state(&all);
        let cache = vk::PipelineCache::null();
        for bad in [
            all.rasterization_samples(ONE),
            all.sample_shading_enable(true),
            all.alpha_to_one_enable(true),
        ] {
            assert!(
                api.create_graphics_pipelines(cache, &[base.multisample_state(&bad)], None)
                    .is_err()
            );
        }
        let mut missing = base;
        missing.p_depth_stencil_state = ptr::null();
        assert!(
            api.create_graphics_pipelines(cache, &[missing], None)
                .is_err()
        );
        let result = api
            .create_graphics_pipelines(
                cache,
                &[
                    base,
                    base.depth_stencil_state(&read_only)
                        .color_blend_state(&blend)
                        .multisample_state(&partial),
                ],
                None,
            )
            .unwrap();
        api.destroy_shader_module(vs, None);
        api.destroy_shader_module(fs, None);
        result
    }
}

#[test]
fn both_pass_apis_capture_depth_blend_and_coverage_then_resolve_the_full_image() {
    let app = recorder(true);
    let api = &app.api;
    // SAFETY: all referenced objects remain live until collection, and no
    // commands are submitted to the device-less host recorder.
    unsafe {
        let color_image = api
            .create_image(&transient(RGBA, U::COLOR_ATTACHMENT), None)
            .unwrap();
        api.bind_image_memory(color_image, app.memory, AFTER)
            .unwrap();
        let color = api
            .create_image_view(&view(color_image, RGBA), None)
            .unwrap();
        let depth_image = api
            .create_image(&transient(ZS, U::DEPTH_STENCIL_ATTACHMENT), None)
            .unwrap();
        assert_eq!(api.get_image_memory_requirements(depth_image).size, 1536);
        let zs_mem = memory::fixture(128 + 1536);
        assert!(api.bind_image_memory(depth_image, zs_mem, 192).is_err());
        api.bind_image_memory(depth_image, zs_mem, 128).unwrap();
        let mut depth_info = view(depth_image, ZS);
        depth_info.subresource_range.aspect_mask =
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
        let depth = api.create_image_view(&depth_info, None).unwrap();
        let vertex = api
            .create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(64)
                    .usage(vk::BufferUsageFlags::VERTEX_BUFFER),
                None,
            )
            .unwrap();
        api.bind_buffer_memory(vertex, app.memory, 2048).unwrap();
        let layout = api
            .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)
            .unwrap();
        for modern in [false, true] {
            assert!(pass_with_depth(api, modern, ONE).is_err());
            let rp = pass_with_depth(api, modern, FOUR).unwrap();
            let fb = framebuffer(api, rp, &[color, depth, app.view]).unwrap();
            let pipes = pipelines(api, rp, layout);
            let clears = [
                COLOR,
                vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: 0.75,
                        stencil: 7,
                    },
                },
            ];
            let info = app
                .begin()
                .render_pass(rp)
                .framebuffer(fb)
                .clear_values(&clears);
            let mut scope = pass::scope(api.handle(), &info, vk::SubpassContents::INLINE).unwrap();
            let accesses = scope
                .vk
                .take()
                .unwrap()
                .finish()
                .attachment_accesses()
                .unwrap();
            assert_eq!(accesses.len(), 2);
            assert_eq!(accesses[0].stage, Stage::ColorOutput);
            assert_eq!(accesses[0].bytes, AFTER..1984);
            assert_eq!(accesses[1].stage, Stage::DepthStencil);
            assert_eq!(accesses[1].bytes, 128..1664);
            assert_eq!(accesses[1].mode, Mode::Write);
            assert_ne!(accesses[0].allocation, accesses[1].allocation);
            for draws in [false, true] {
                app.record(|| {
                    api.cmd_begin_render_pass(app.cmd, &info, vk::SubpassContents::INLINE);
                    if draws {
                        api.cmd_bind_vertex_buffers(app.cmd, 0, &[vertex], &[0]);
                        for (i, &p) in pipes.iter().enumerate() {
                            api.cmd_bind_pipeline(app.cmd, vk::PipelineBindPoint::GRAPHICS, p);
                            api.cmd_draw(app.cmd, 3, 1, i as u32 * 3, 0);
                        }
                    }
                    api.cmd_end_render_pass(app.cmd);
                })
                .unwrap();
                let (pass, resolve) = queue::inspect_msaa_resolve(&stream(&app)).unwrap();
                // This fixture suballocates the source and resolve in one BO.
                assert!(pass.tile_destination(&resolve).is_none());
                check_order(&[resolve], false);
                pass.with_pass_desc(17, |desc, samples| {
                    assert_eq!(desc.submit_id, 17);
                    assert_eq!(desc.color_count, 1);
                    assert_eq!((*desc.colors).offset, AFTER);
                    assert_eq!((*desc.colors).clear_rgba, [255, 128, 0, 255]);
                    let z = &*desc.depth;
                    assert_eq!(
                        (z.offset, z.stride, z.clear_depth, z.clear_stencil),
                        (128, 128, 0.75, 7)
                    );
                    let samples = samples.unwrap();
                    assert_eq!(desc.draw_count, if draws { 2 } else { 0 });
                    assert_eq!(samples.len(), desc.draw_count as usize);
                    if draws {
                        let opaque = &*desc.draws;
                        let alpha = &*desc.draws.add(1);
                        assert_eq!(
                            (
                                opaque.depth_test,
                                opaque.depth_write,
                                opaque.blends[0].enable
                            ),
                            (1, 1, 0)
                        );
                        assert_eq!(
                            (alpha.depth_test, alpha.depth_write, alpha.blends[0].enable),
                            (1, 0, 1)
                        );
                        assert_eq!(
                            (
                                samples[0].mask,
                                samples[1].mask,
                                samples[1].alpha_to_coverage
                            ),
                            (15, 5, 1)
                        );
                    }
                    Ok(())
                })
                .unwrap();
            }
            api.destroy_framebuffer(fb, None);
            assert!(queue::inspect_msaa_resolve(&stream(&app)).is_err());
            for p in pipes {
                api.destroy_pipeline(p, None);
            }
            api.destroy_render_pass(rp, None);
        }
        api.destroy_pipeline_layout(layout, None);
        api.destroy_buffer(vertex, None);
        api.destroy_image_view(depth, None);
        api.destroy_image(depth_image, None);
        api.free_memory(zs_mem, None);
        api.destroy_image_view(color, None);
        api.destroy_image(color_image, None);
    }
}

#[test]
fn only_discarded_full_transient_draws_can_consume_their_matching_resolve() {
    let app = recorder(true);
    let api = &app.api;
    // SAFETY: all native objects are borrowed through collection. This test
    // builds the ordinary render and resolve jobs without submitting them.
    unsafe {
        let mut images = Vec::new();
        for (format, usage, aspects) in [
            (RGBA, U::COLOR_ATTACHMENT, vk::ImageAspectFlags::COLOR),
            (
                ZS,
                U::DEPTH_STENCIL_ATTACHMENT,
                vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
            ),
        ] {
            let image = api.create_image(&transient(format, usage), None).unwrap();
            let memory = memory::fixture(2048);
            api.bind_image_memory(image, memory, 64).unwrap();
            let mut desc = view(image, format);
            desc.subresource_range.aspect_mask = aspects;
            images.push((image, api.create_image_view(&desc, None).unwrap(), memory));
        }
        let vertex = api
            .create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(64)
                    .usage(vk::BufferUsageFlags::VERTEX_BUFFER),
                None,
            )
            .unwrap();
        let vertex_mem = memory::fixture(256);
        api.bind_buffer_memory(vertex, vertex_mem, 0).unwrap();
        let layout = api
            .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)
            .unwrap();
        for (color, depth, tile) in [
            (Store::STORE, Store::DONT_CARE, false),
            (Store::DONT_CARE, Store::STORE, false),
            (Store::DONT_CARE, Store::DONT_CARE, true),
        ] {
            let rp = pass_with_stores(api, false, FOUR, color, depth).unwrap();
            let fb = framebuffer(api, rp, &[images[0].1, images[1].1, app.view]).unwrap();
            let pipes = pipelines(api, rp, layout);
            let clears = [
                COLOR,
                vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: 1.0,
                        stencil: 0,
                    },
                },
            ];
            let info = app
                .begin()
                .render_pass(rp)
                .framebuffer(fb)
                .clear_values(&clears);
            for draw in [false, true] {
                app.record(|| {
                    api.cmd_begin_render_pass(app.cmd, &info, vk::SubpassContents::INLINE);
                    if draw {
                        api.cmd_bind_vertex_buffers(app.cmd, 0, &[vertex], &[0]);
                        api.cmd_bind_pipeline(app.cmd, vk::PipelineBindPoint::GRAPHICS, pipes[0]);
                        api.cmd_draw(app.cmd, 3, 1, 0, 0);
                    }
                    api.cmd_end_render_pass(app.cmd);
                })
                .unwrap();
                let (pass, resolve) = queue::inspect_msaa_resolve(&stream(&app)).unwrap();
                assert_eq!(pass.tile_destination(&resolve).is_some(), tile && draw);
                if tile && draw {
                    let scope =
                        pass::scope(api.handle(), &info, vk::SubpassContents::INLINE).unwrap();
                    // Even with the same image identities, a regional resolve
                    // must preserve the surrounding pixels.
                    let partial = graphics::Recorded::resolve_color(
                        scope.capture(),
                        scope.resolve.as_ref().unwrap().references.clone(),
                        Some([0, 0, 8, 2]),
                    )
                    .resolve()
                    .unwrap()
                    .unwrap();
                    assert!(pass.tile_destination(&partial).is_none());
                }
            }
            for p in pipes {
                api.destroy_pipeline(p, None);
            }
            api.destroy_framebuffer(fb, None);
            api.destroy_render_pass(rp, None);
        }
        api.destroy_pipeline_layout(layout, None);
        api.destroy_buffer(vertex, None);
        api.free_memory(vertex_mem, None);
        for (image, view, memory) in images {
            api.destroy_image_view(view, None);
            api.destroy_image(image, None);
            api.free_memory(memory, None);
        }
    }
}
