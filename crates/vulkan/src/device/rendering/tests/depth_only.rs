//! Host-only D24S8 pass recording. No queue submission or GPU allocation.
use super::subpass::recorder;
use super::*;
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
        a.format(F::D16_UNORM),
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
        let pass = d
            .create_render_pass2(
                &vk::RenderPassCreateInfo2::default()
                    .attachments(&[attachment])
                    .subpasses(&[sub]),
                None,
            )
            .unwrap();
        let (colors, depth, samples, _) = pass_vk_info(d.handle(), pass, 0).unwrap();
        assert!(colors.is_empty() && depth == Some(ZS) && samples == Samples::TYPE_1);
        d.destroy_render_pass(pass, None);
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
    let app = recorder();
    let d = &app.api;
    let cmd = app.cmd;
    // SAFETY: the recorder owns all handles. No GPU commands are submitted.
    unsafe {
        let rp = create(d, attachment_depth(), &dependencies()).unwrap();
        let img = image(ZS)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(U::DEPTH_STENCIL_ATTACHMENT | U::SAMPLED);
        let make_view = |image, aspects| {
            d.create_image_view(
                &view(image, ZS).subresource_range(
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(aspects)
                        .level_count(1)
                        .layer_count(1),
                ),
                None,
            )
            .unwrap()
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
        let attachment = make_view(depth, Aspect::DEPTH | Aspect::STENCIL);
        let sampled = make_view(depth, Aspect::DEPTH);
        let binding = sampled.get().unwrap().sample_vk(d.handle()).unwrap();
        assert!(attachment.get().unwrap().sample_vk(d.handle()).is_err());
        assert!(make_fb(app.view).is_err());
        let fb = make_fb(attachment).unwrap();
        let clear = [vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue {
                depth: 1.0,
                stencil: 0,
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
        assert_eq!(vk_scope.slot.waits(0), (true, true));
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
            d.cmd_end_render_pass(cmd);
        })
        .unwrap();
        let stream = &cmd.get().unwrap().stream;
        assert_eq!(queue::inspect_vk_passes(stream).unwrap().len(), 1);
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
        let shifted_view = make_view(shifted, Aspect::DEPTH | Aspect::STENCIL);
        let offset_fb = make_fb(shifted_view).unwrap();
        let shifted_begin = begin.framebuffer(offset_fb);
        let scope = pass::scope(d.handle(), &shifted_begin, vk::SubpassContents::INLINE).unwrap();
        assert_eq!(scope.target.backing.offset, required.alignment);
        drop(scope);
        d.destroy_framebuffer(offset_fb, None);
        d.destroy_image_view(shifted_view, None);
        d.destroy_image(shifted, None);
        d.free_memory(memory, None);
        d.destroy_render_pass(rp, None);
    }
}
