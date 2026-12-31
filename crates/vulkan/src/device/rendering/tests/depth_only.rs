//! Host-only D16 and D24S8 pass recording. No queue submission or GPU allocation.
use super::subpass::{recorder, recorder_with_d16};
use super::*;
use g31_abi::vk as abi;
use vk::{AccessFlags as Access, ImageAspectFlags as Aspect, PipelineStageFlags as Stage};

const ZS: F = F::D24_UNORM_S8_UINT;
const ACTIVE: L = L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
const READ: L = L::SHADER_READ_ONLY_OPTIMAL;

fn dependencies() -> [vk::SubpassDependency; 2] {
    let tests = Stage::EARLY_FRAGMENT_TESTS | Stage::LATE_FRAGMENT_TESTS;
    let rw = Access::DEPTH_STENCIL_ATTACHMENT_READ | Access::DEPTH_STENCIL_ATTACHMENT_WRITE;
    [
        vk::SubpassDependency::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .dst_subpass(0)
            .src_stage_mask(Stage::FRAGMENT_SHADER)
            .src_access_mask(Access::SHADER_READ)
            .dst_stage_mask(tests)
            .dst_access_mask(rw),
        vk::SubpassDependency::default()
            .src_subpass(0)
            .dst_subpass(vk::SUBPASS_EXTERNAL)
            .src_stage_mask(tests)
            .src_access_mask(Access::DEPTH_STENCIL_ATTACHMENT_WRITE)
            .dst_stage_mask(Stage::FRAGMENT_SHADER)
            .dst_access_mask(Access::SHADER_READ),
    ]
}

fn create(
    d: &ash::Device,
    a: vk::AttachmentDescription,
    deps: &[vk::SubpassDependency],
) -> Result<vk::RenderPass> {
    let depth = vk::AttachmentReference::default()
        .attachment(0)
        .layout(ACTIVE);
    let sub = [vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .depth_stencil_attachment(&depth)];
    // SAFETY: all borrowed arrays remain alive through creation.
    unsafe {
        d.create_render_pass(
            &vk::RenderPassCreateInfo::default()
                .attachments(&[a])
                .subpasses(&sub)
                .dependencies(deps),
            None,
        )
    }
}

fn attachment_depth() -> vk::AttachmentDescription {
    attachment(ZS)
        .stencil_load_op(Load::DONT_CARE)
        .stencil_store_op(Store::DONT_CARE)
        .final_layout(READ)
}

#[test]
fn unsupported_or_inconsistent_depth_passes_are_rejected_before_recording() {
    let old = App::new(RGBA, false);
    let a = attachment_depth();
    assert!(create(&old.api, a, &dependencies()).is_err());
    let app = recorder();
    let d = &app.api;
    for bad in [
        a.format(F::D16_UNORM).samples(Samples::TYPE_4),
        a.format(F::D16_UNORM).load_op(Load::LOAD),
        a.format(RGBA),
        a.samples(Samples::TYPE_4),
        a.load_op(Load::LOAD),
        a.initial_layout(ACTIVE).stencil_load_op(Load::LOAD),
    ] {
        assert!(create(d, bad, &dependencies()).is_err());
    }
    let mut deps = dependencies();
    deps[0].dst_stage_mask = Stage::FRAGMENT_SHADER;
    assert!(create(d, a, &deps).is_err());
    let sub =
        [vk::SubpassDescription::default().pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)];
    // SAFETY: malformed attachment combinations have valid object lifetimes.
    unsafe {
        assert!(
            d.create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&[a])
                    .subpasses(&sub),
                None
            )
            .is_err()
        );
        let attachment = vk::AttachmentDescription2::default()
            .format(ZS)
            .samples(Samples::TYPE_1)
            .load_op(Load::CLEAR)
            .store_op(Store::STORE)
            .stencil_load_op(Load::DONT_CARE)
            .stencil_store_op(Store::DONT_CARE)
            .initial_layout(L::UNDEFINED)
            .final_layout(READ);
        let z = vk::AttachmentReference2::default()
            .attachment(0)
            .layout(ACTIVE);
        let sub = vk::SubpassDescription2::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .depth_stencil_attachment(&z);
        for format in [ZS, F::D16_UNORM] {
            let pass = d
                .create_render_pass2(
                    &vk::RenderPassCreateInfo2::default()
                        .attachments(&[attachment.format(format)])
                        .subpasses(&[sub]),
                    None,
                )
                .unwrap();
            let (colors, depth, samples, _) = pass_vk_info(d.handle(), pass, 0).unwrap();
            assert!(colors.is_empty() && depth == Some(format) && samples == Samples::TYPE_1);
            d.destroy_render_pass(pass, None);
        }
    }
}

fn pipeline(d: &ash::Device, pass: vk::RenderPass, layout: vk::PipelineLayout) -> vk::Pipeline {
    // The fragment shader writes location zero. The depth-only pass has no
    // client color target and the color blend state contains zero entries.
    let vs = include_bytes!("../../../../../compiler/tests/shaders/vulkan.vert.spv");
    let fs = include_bytes!("../../../../../compiler/tests/shaders/vulkan.frag.spv");
    // SAFETY: module words and create structures outlive each respective call.
    unsafe {
        let stages = [
            (vk::ShaderStageFlags::VERTEX, vs.as_slice()),
            (vk::ShaderStageFlags::FRAGMENT, fs.as_slice()),
        ]
        .map(|(stage, bytes)| {
            let words: Vec<_> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&v| u32::from_le_bytes(v))
                .collect();
            let module = d
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                .unwrap();
            vk::PipelineShaderStageCreateInfo::default()
                .stage(stage)
                .module(module)
                .name(c"main")
        });
        let attrs = [vk::VertexInputAttributeDescription::default().format(F::R32G32_SFLOAT)];
        let bindings = [vk::VertexInputBindingDescription::default().stride(8)];
        let vi = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bindings)
            .vertex_attribute_descriptions(&attrs);
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport = [vk::Viewport::default()
            .width(SIZE.width as f32)
            .height(SIZE.height as f32)
            .max_depth(1.0)];
        let vp = vk::PipelineViewportStateCreateInfo::default()
            .viewports(&viewport)
            .scissors(&[AREA]);
        let rs = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(Samples::TYPE_1);
        let ds = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(true)
            .depth_compare_op(vk::CompareOp::LESS);
        let blend = vk::PipelineColorBlendStateCreateInfo::default();
        let info = vk::GraphicsPipelineCreateInfo::default()
            .layout(layout)
            .render_pass(pass)
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .depth_stencil_state(&ds)
            .color_blend_state(&blend);
        if pass_vk_info(d.handle(), pass, 0).unwrap().1 == Some(F::D16_UNORM) {
            let stencil = ds.stencil_test_enable(true);
            let invalid = info.depth_stencil_state(&stencil);
            assert!(
                d.create_graphics_pipelines(vk::PipelineCache::null(), &[invalid], None)
                    .is_err()
            );
        }
        let p = d
            .create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
            .unwrap()[0];
        for stage in stages {
            d.destroy_shader_module(stage.module, None);
        }
        p
    }
}

#[test]
fn depth_only_clear_draw_and_shader_read_transition_preserve_one_real_target() {
    for (format, aspects, pitch, tag) in [
        (ZS, Aspect::DEPTH | Aspect::STENCIL, 128, abi::DEPTH_D24S8),
        (F::D16_UNORM, Aspect::DEPTH, 64, abi::DEPTH_D16),
    ] {
        record_depth_only(format, aspects, pitch, tag);
    }
}

fn record_depth_only(format: F, aspects: Aspect, pitch: u32, tag: u8) {
    let app = recorder();
    let d = &app.api;
    let cmd = app.cmd;
    // SAFETY: the recorder owns all handles. No GPU commands are submitted.
    unsafe {
        let mut description = attachment_depth().format(format);
        if format == F::D16_UNORM {
            // An ignored stencil LOAD cannot invalidate a depth CLEAR from UNDEFINED.
            description = description
                .stencil_load_op(Load::LOAD)
                .stencil_store_op(Store::STORE);
        }
        let rp = create(d, description, &dependencies()).unwrap();
        let img = image(format)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(U::DEPTH_STENCIL_ATTACHMENT | U::SAMPLED);
        let make_view = |image, aspects| {
            d.create_image_view(
                &view(image, format).subresource_range(
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(aspects)
                        .level_count(1)
                        .layer_count(1),
                ),
                None,
            )
        };
        let make_fb = |view| {
            d.create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(rp)
                    .attachments(&[view])
                    .width(SIZE.width)
                    .height(SIZE.height)
                    .layers(1),
                None,
            )
        };
        let depth = d.create_image(&img, None).unwrap();
        let required = d.get_image_memory_requirements(depth);
        let memory = memory::fixture(required.size + required.alignment);
        d.bind_image_memory(depth, memory, 0).unwrap();
        let attachment = make_view(depth, aspects).unwrap();
        let sampled = make_view(depth, Aspect::DEPTH).unwrap();
        let binding = sampled.get().unwrap().sample_vk(d.handle()).unwrap();
        assert_eq!(binding.stride, u64::from(pitch));
        assert!(binding.sample_in_place());
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(Aspect::DEPTH)
            .level_count(1)
            .layer_count(1);
        let transition = |r, old, new, sync2| {
            image_ops::validate_transition(d.handle(), depth, r, old, new, sync2)
        };
        assert!(transition(range, ACTIVE, READ, false).is_ok());
        assert!(transition(range, READ, L::ATTACHMENT_OPTIMAL, true).is_ok());
        assert!(transition(range, READ, L::ATTACHMENT_OPTIMAL, false).is_err());
        assert!(transition(range, L::ATTACHMENT_OPTIMAL, L::READ_ONLY_OPTIMAL, true).is_ok());
        assert!(transition(range, READ, L::COLOR_ATTACHMENT_OPTIMAL, true).is_err());
        if format == F::D16_UNORM {
            assert_eq!(binding.level(0).unwrap().bytes, 3 * 64);
            assert_eq!(required.size, 3 * 64);
            assert!(!binding.afbc);
            assert!(transition(range.aspect_mask(Aspect::STENCIL), READ, ACTIVE, false).is_err());
            assert!(make_view(depth, Aspect::STENCIL).is_err());
            assert!(make_view(depth, Aspect::DEPTH | Aspect::STENCIL).is_err());
            assert!(make_view(depth, Aspect::COLOR).is_err());
            assert!(attachment.get().unwrap().sample_vk(d.handle()).is_ok());
        } else {
            assert!(attachment.get().unwrap().sample_vk(d.handle()).is_err());
        }
        assert!(make_fb(app.view).is_err());
        let fb = make_fb(attachment).unwrap();
        let clear = [vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue {
                depth: 0.875,
                stencil: 0x55,
            },
        }];
        let begin = vk::RenderPassBeginInfo::default()
            .render_pass(rp)
            .framebuffer(fb)
            .render_area(AREA)
            .clear_values(&clear);
        let scope = pass::scope(d.handle(), &begin, vk::SubpassContents::INLINE).unwrap();
        assert!(Arc::ptr_eq(&scope.target, &binding));
        assert!(
            scope.initial.is_none() && scope.active == ACTIVE && scope.final_layout == Some(READ)
        );
        assert!(scope.clear.is_none() && scope.extra_layouts.is_empty());
        let vk_scope = scope.vk.as_ref().unwrap();
        assert!(vk_scope.required);
        assert_eq!(vk_scope.inside.slot.waits(0), (true, true));
        drop(scope);
        let partial = begin.render_area(vk::Rect2D {
            extent: vk::Extent2D {
                width: 1,
                height: 1,
            },
            ..AREA
        });
        assert!(pass::scope(d.handle(), &partial, vk::SubpassContents::INLINE).is_err());
        let missing = begin.clear_values(&[]);
        assert!(pass::scope(d.handle(), &missing, vk::SubpassContents::INLINE).is_err());
        let layout = d
            .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)
            .unwrap();
        let pipe = pipeline(d, rp, layout);
        let vb = d
            .create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(24)
                    .usage(vk::BufferUsageFlags::VERTEX_BUFFER),
                None,
            )
            .unwrap();
        d.bind_buffer_memory(vb, app.memory, 2048).unwrap();
        app.record(|| {
            d.cmd_begin_render_pass(cmd, &begin, vk::SubpassContents::INLINE);
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
            d.cmd_bind_vertex_buffers(cmd, 0, &[vb], &[0]);
            d.cmd_draw(cmd, 3, 1, 0, 0);
            if format == F::D16_UNORM {
                let edge = vk::ClearRect::default().layer_count(1).rect(vk::Rect2D {
                    offset: vk::Offset2D { x: 16, y: 2 },
                    extent: vk::Extent2D {
                        width: 1,
                        height: 1,
                    },
                });
                d.cmd_clear_attachments(cmd, &[depth_clear(0.5)], &[edge.rect(AREA), edge]);
            }
            d.cmd_draw(cmd, 3, 2, 0, 0);
            d.cmd_end_render_pass(cmd);
        })
        .unwrap();
        let stream = &cmd.get().unwrap().stream;
        let recorded = queue::inspect_vk_passes(stream).unwrap();
        assert_eq!(recorded.len(), 1);
        if format == F::D16_UNORM {
            assert_eq!(
                recorded[0].depth_clears(),
                &[
                    abi::DepthClear {
                        before_draw: 1,
                        rect: [0, 0, 17, 3],
                        depth: 0.5
                    },
                    abi::DepthClear {
                        before_draw: 1,
                        rect: [16, 2, 1, 1],
                        depth: 0.5
                    },
                ]
            );
        } else {
            assert!(recorded[0].depth_clears().is_empty());
        }
        recorded[0]
            .with_pass_desc(0, |pass, coverage| {
                assert!(coverage.is_none());
                assert_eq!((pass.color_count, pass.draw_count), (0, 2));
                let z = pass.depth.as_ref().unwrap();
                assert_eq!((z.format, z.stride, z.offset), (tag, pitch, 0));
                assert_eq!(z.reserved, [0; 2]);
                assert_eq!(z.load_op, abi::LOAD_OP_CLEAR);
                assert_eq!(z.clear_depth, 0.875);
                assert_eq!(
                    (z.stencil_load_op, z.clear_stencil),
                    (abi::LOAD_OP_DONT_CARE, 0)
                );
                for draw in std::slice::from_raw_parts(pass.draws, 2) {
                    assert_eq!(
                        (draw.depth_write, draw.depth_test, draw.stencil_test),
                        (1, 1, 0)
                    );
                }
                Ok(())
            })
            .unwrap();
        drop(recorded);
        d.destroy_image_view(attachment, None);
        assert!(queue::inspect_vk_passes(stream).is_err());
        d.destroy_buffer(vb, None);
        d.destroy_pipeline(pipe, None);
        d.destroy_pipeline_layout(layout, None);
        d.destroy_framebuffer(fb, None);
        d.destroy_image_view(sampled, None);
        d.destroy_image(depth, None);
        let shifted = d.create_image(&img, None).unwrap();
        d.bind_image_memory(shifted, memory, required.alignment)
            .unwrap();
        let shifted_view = make_view(shifted, aspects).unwrap();
        let offset_fb = make_fb(shifted_view).unwrap();
        let shifted_begin = begin.framebuffer(offset_fb);
        let scope = pass::scope(d.handle(), &shifted_begin, vk::SubpassContents::INLINE).unwrap();
        assert_eq!(scope.target.backing.offset, required.alignment);
        drop(scope);
        let load_pass = create(
            d,
            description
                .initial_layout(READ)
                .load_op(Load::LOAD)
                .stencil_load_op(Load::DONT_CARE),
            &dependencies(),
        )
        .unwrap();
        let load_begin = shifted_begin.render_pass(load_pass).clear_values(&[]);
        let scope = pass::scope(d.handle(), &load_begin, vk::SubpassContents::INLINE).unwrap();
        let loaded = scope.vk.unwrap().finish().resolve(None).unwrap();
        loaded
            .with_pass_desc(0, |pass, coverage| {
                assert!(coverage.is_none());
                let z = pass.depth.as_ref().unwrap();
                assert_eq!(
                    (z.format, z.stride, z.offset),
                    (tag, pitch, required.alignment)
                );
                assert_eq!(
                    (z.load_op, z.stencil_load_op),
                    (abi::LOAD_OP_LOAD, abi::LOAD_OP_DONT_CARE)
                );
                Ok(())
            })
            .unwrap();
        drop(loaded);
        d.destroy_render_pass(load_pass, None);
        d.destroy_framebuffer(offset_fb, None);
        d.destroy_image_view(shifted_view, None);
        d.destroy_image(shifted, None);
        d.free_memory(memory, None);
        d.destroy_render_pass(rp, None);
    }
}

#[test]
fn older_vulkan_provider_keeps_d16_sampling_and_d24s8_attachments() {
    let app = recorder_with_d16(false);
    let d = &app.api;
    assert!(create(d, attachment_depth().format(F::D16_UNORM), &dependencies()).is_err());
    let img = image(F::D16_UNORM).tiling(vk::ImageTiling::OPTIMAL);
    // SAFETY: valid near-current ABI fixture, recording without a GPU.
    unsafe {
        let z = d
            .create_image(&img.usage(U::SAMPLED | U::TRANSFER_DST), None)
            .unwrap();
        d.destroy_image(z, None);
        assert!(
            d.create_image(&img.usage(U::SAMPLED | U::DEPTH_STENCIL_ATTACHMENT), None)
                .is_err()
        );
        let pass = create(d, attachment_depth(), &dependencies()).unwrap();
        d.destroy_render_pass(pass, None);
    }
}

#[test]
fn d16_color_subpasses_clear_once_then_load_without_stencil() {
    let app = recorder();
    let d = &app.api;
    let z = vk::AttachmentReference::default()
        .attachment(1)
        .layout(ACTIVE);
    let c = [vk::AttachmentReference::default()
        .attachment(0)
        .layout(L::COLOR_ATTACHMENT_OPTIMAL)];
    let sub = vk::SubpassDescription::default()
        .color_attachments(&c)
        .depth_stencil_attachment(&z);
    let desc = [
        attachment(RGBA),
        attachment_depth()
            .format(F::D16_UNORM)
            .stencil_load_op(Load::CLEAR),
    ];
    let img = image(F::D16_UNORM)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(U::DEPTH_STENCIL_ATTACHMENT | U::SAMPLED);
    // SAFETY: all handles belong to this recorder. The disjoint shared memory
    // fixture exercises admission and never reaches a GPU command queue.
    unsafe {
        let rp = d
            .create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&desc)
                    .subpasses(&[sub, sub]),
                None,
            )
            .unwrap();
        let make_z = |memory, at| {
            let depth = d.create_image(&img, None).unwrap();
            d.bind_image_memory(depth, memory, at).unwrap();
            let range = vk::ImageSubresourceRange::default()
                .aspect_mask(Aspect::DEPTH)
                .level_count(1)
                .layer_count(1);
            let zv = d
                .create_image_view(&view(depth, F::D16_UNORM).subresource_range(range), None)
                .unwrap();
            (depth, zv)
        };
        let make_fb = |depth| {
            d.create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(rp)
                    .attachments(&[app.view, depth])
                    .width(SIZE.width)
                    .height(SIZE.height)
                    .layers(1),
                None,
            )
        };
        // Color and depth can come from one memory object, but not overlap.
        for (at, accepted) in [(256, false), (512, true)] {
            let (shared, view) = make_z(app.memory, at);
            let fb = make_fb(view);
            assert_eq!(fb.is_ok(), accepted);
            if let Ok(fb) = fb {
                d.destroy_framebuffer(fb, None);
            }
            d.destroy_image_view(view, None);
            d.destroy_image(shared, None);
        }
        let memory = memory::fixture(4096);
        let (depth, view) = make_z(memory, 128);
        let fb = make_fb(view).unwrap();
        let values = [
            COLOR,
            vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 0.375,
                    stencil: 0x93,
                },
            },
        ];
        let begin = vk::RenderPassBeginInfo::default()
            .framebuffer(fb)
            .render_pass(rp)
            .render_area(AREA)
            .clear_values(&values);
        let mut first = pass::scope(d.handle(), &begin, vk::SubpassContents::INLINE).unwrap();
        let second = first.remaining.pop_front().unwrap();
        for (scope, op) in [(first, abi::LOAD_OP_CLEAR), (second, abi::LOAD_OP_LOAD)] {
            assert_eq!(scope.extra_layouts.len(), 1);
            let recorded = scope.vk.unwrap().finish();
            let resolved = recorded.resolve(None).unwrap();
            resolved
                .with_pass_desc(0, |pass, coverage| {
                    assert_eq!(pass.color_count, 1);
                    assert!(coverage.is_none());
                    let z = pass.depth.as_ref().unwrap();
                    assert_eq!((z.format, z.stride, z.offset), (abi::DEPTH_D16, 64, 128));
                    assert_eq!(z.load_op, op);
                    assert_eq!(
                        (z.stencil_load_op, z.clear_stencil),
                        (abi::LOAD_OP_DONT_CARE, 0)
                    );
                    if op == abi::LOAD_OP_CLEAR {
                        assert_eq!(z.clear_depth, 0.375);
                    }
                    Ok(())
                })
                .unwrap();
        }
        d.destroy_framebuffer(fb, None);
        d.destroy_image_view(view, None);
        d.destroy_image(depth, None);
        d.free_memory(memory, None);
        d.destroy_render_pass(rp, None);
    }
}

fn depth_clear(depth: f32) -> vk::ClearAttachment {
    vk::ClearAttachment::default()
        .aspect_mask(Aspect::DEPTH)
        .clear_value(vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue { depth, stencil: 0 },
        })
}

#[test]
fn d16_clear_load_rectangles_and_pitched_transfer_record_without_draws() {
    for (w, h) in [(64, 64), (97, 63)] {
        let app = recorder();
        let d = &app.api;
        let cmd = app.cmd;
        let rect = |[x, y, width, height]: [u32; 4]| vk::Rect2D {
            offset: vk::Offset2D {
                x: x as i32,
                y: y as i32,
            },
            extent: vk::Extent2D { width, height },
        };
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(Aspect::DEPTH)
            .layer_count(1)
            .level_count(1);
        let extent = vk::Extent3D {
            width: w,
            height: h,
            depth: 1,
        };
        let size = u64::from(2 * w * h + 64);
        let tests = Stage::EARLY_FRAGMENT_TESTS | Stage::LATE_FRAGMENT_TESTS;
        let write = Access::DEPTH_STENCIL_ATTACHMENT_WRITE;
        let clears = [
            abi::DepthClear {
                before_draw: 0,
                rect: [3, 5, 41, 33],
                depth: 0.25,
            },
            abi::DepthClear {
                before_draw: 0,
                rect: [22, 9, 21, 35],
                depth: 0.625,
            },
        ];
        // SAFETY: all descriptors remain live through recording and collection.
        // This fixture uses no native GPU and cannot execute a hardware job.
        unsafe {
            let image = d
                .create_image(
                    &image(F::D16_UNORM)
                        .extent(extent)
                        .tiling(vk::ImageTiling::OPTIMAL)
                        .usage(U::DEPTH_STENCIL_ATTACHMENT | U::SAMPLED | U::TRANSFER_SRC),
                    None,
                )
                .unwrap();
            let mem = memory::fixture(d.get_image_memory_requirements(image).size);
            d.bind_image_memory(image, mem, 0).unwrap();
            let view = d
                .create_image_view(&view(image, F::D16_UNORM).subresource_range(range), None)
                .unwrap();
            let dst = d
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(size)
                        .usage(vk::BufferUsageFlags::TRANSFER_DST),
                    None,
                )
                .unwrap();
            let bmem = memory::fixture(d.get_buffer_memory_requirements(dst).size);
            d.bind_buffer_memory(dst, bmem, 0).unwrap();
            let passes = [Load::CLEAR, Load::LOAD].map(|load| {
                let rp = create(
                    d,
                    attachment_depth()
                        .format(F::D16_UNORM)
                        .load_op(load)
                        .initial_layout(if load == Load::LOAD {
                            ACTIVE
                        } else {
                            L::UNDEFINED
                        })
                        .final_layout(ACTIVE),
                    &[],
                )
                .unwrap();
                let fb = d
                    .create_framebuffer(
                        &vk::FramebufferCreateInfo::default()
                            .render_pass(rp)
                            .attachments(&[view])
                            .width(w)
                            .height(h)
                            .layers(1),
                        None,
                    )
                    .unwrap();
                (rp, fb)
            });
            let initial = [depth_clear(0.875).clear_value];
            let begin = |i: usize| {
                vk::RenderPassBeginInfo::default()
                    .render_pass(passes[i].0)
                    .framebuffer(passes[i].1)
                    .render_area(rect([0, 0, w, h]))
                    .clear_values(&initial)
            };
            let region = |area| vk::ClearRect::default().rect(rect(area)).layer_count(1);
            for (patch, invalid) in [
                (depth_clear(f32::NAN), region([0, 0, 1, 1])),
                (depth_clear(0.1), region([w, h - 1, 1, 1])),
                (depth_clear(0.1), region([0, 0, 1, 1]).base_array_layer(1)),
                (
                    depth_clear(0.1).aspect_mask(Aspect::STENCIL),
                    region([0, 0, 1, 1]),
                ),
            ] {
                assert!(
                    app.record(|| {
                        d.cmd_begin_render_pass(cmd, &begin(0), vk::SubpassContents::INLINE);
                        d.cmd_clear_attachments(cmd, &[patch], &[region([0, 0, 1, 1]), invalid]);
                        d.cmd_end_render_pass(cmd);
                    })
                    .is_err()
                );
            }
            app.record(|| {
                for (i, c) in clears.iter().enumerate() {
                    d.cmd_begin_render_pass(cmd, &begin(i), vk::SubpassContents::INLINE);
                    d.cmd_clear_attachments(cmd, &[depth_clear(c.depth)], &[region(c.rect)]);
                    d.cmd_end_render_pass(cmd);
                    let (stage, access, next) = if i == 0 {
                        (tests, write | Access::DEPTH_STENCIL_ATTACHMENT_READ, ACTIVE)
                    } else {
                        (
                            Stage::TRANSFER,
                            Access::TRANSFER_READ,
                            L::TRANSFER_SRC_OPTIMAL,
                        )
                    };
                    let barrier = vk::ImageMemoryBarrier::default()
                        .src_access_mask(write)
                        .dst_access_mask(access)
                        .old_layout(ACTIVE)
                        .new_layout(next)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(image)
                        .subresource_range(range);
                    d.cmd_pipeline_barrier(
                        cmd,
                        tests,
                        stage,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[barrier],
                    );
                }
                let copy = vk::BufferImageCopy::default()
                    .buffer_offset(32)
                    .image_extent(extent)
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(Aspect::DEPTH)
                            .layer_count(1),
                    );
                d.cmd_copy_image_to_buffer(cmd, image, L::TRANSFER_SRC_OPTIMAL, dst, &[copy]);
                d.cmd_pipeline_barrier(
                    cmd,
                    Stage::TRANSFER,
                    Stage::HOST,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier::default()
                        .src_access_mask(Access::TRANSFER_WRITE)
                        .dst_access_mask(Access::HOST_READ)],
                    &[],
                    &[],
                );
            })
            .unwrap();
            let (jobs, readback) = queue::inspect_vk_readback(&cmd.get().unwrap().stream).unwrap();
            let cp = readback.descriptor();
            assert_eq!((cp.upload, cp.bpp, cp.buffer_offset), (0, 2, 32));
            assert_eq!((cp.width, cp.height, cp.buffer_row_pitch), (w, h, 2 * w));
            assert_eq!(cp.image_row_pitch, (2 * w).next_multiple_of(64));
            assert_eq!(
                cp.buffer_offset + u64::from(cp.buffer_row_pitch * cp.height),
                size - 32
            );
            assert_eq!(jobs.len(), 2);
            for (i, job) in jobs.iter().enumerate() {
                assert_eq!(job.depth_clears(), &clears[i..i + 1]);
                job.with_pass_desc(0, |p, _| {
                    assert_eq!((p.color_count, p.draw_count), (0, 0));
                    let z = p.depth.as_ref().unwrap();
                    assert_eq!(z.format, abi::DEPTH_D16);
                    assert_eq!(z.stride, (2 * w).next_multiple_of(64));
                    assert_eq!(z.load_op, [abi::LOAD_OP_CLEAR, abi::LOAD_OP_LOAD][i]);
                    Ok(())
                })
                .unwrap();
            }
            drop((jobs, readback));
            for (rp, fb) in passes {
                d.destroy_framebuffer(fb, None);
                d.destroy_render_pass(rp, None);
            }
            d.destroy_buffer(dst, None);
            d.free_memory(bmem, None);
            d.destroy_image_view(view, None);
            d.destroy_image(image, None);
            d.free_memory(mem, None);
        }
    }
}
