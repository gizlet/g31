use super::*;
use pipeline::creation::tests::{configured, layout, shader};
use vk::{
    PipelineCreateFlags as Flags, PipelineCreationFeedback as Feedback,
    PipelineCreationFeedbackFlags as Report,
};

const VS: &[u8] = include_bytes!("../../../../../compiler/tests/shaders/vulkan-sampled.vert.spv");
const WIDE: &[u8] = include_bytes!("../../../../../compiler/tests/shaders/vulkan.vert.spv");
const THREE: &[u8] = include_bytes!("../../../../../compiler/tests/shaders/vulkan-vec3.vert.spv");
const RGB: &[u8] = include_bytes!("../../../../../compiler/tests/shaders/vulkan-vec3.frag.spv");
const FS: &[u8] = include_bytes!("../../../../../compiler/tests/shaders/vulkan-sampled.frag.spv");

unsafe fn view<'a>(h: vk::Pipeline) -> &'a Pipeline {
    let pipeline::Pipeline::Graphics(p) = (unsafe { h.get() }).unwrap() else {
        panic!("expected graphics pipeline")
    };
    p
}

#[test]
fn shader_reuse_preserves_graphics_state_and_respects_maintenance4() {
    // SAFETY: all pipeline descriptions and output records live through
    // the PFN calls. The immutable core compiler needs no render device.
    unsafe {
        for enabled in [false, true] {
            let d = configured(true, enabled, enabled, true);
            let cache = d
                .create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
                .unwrap();
            let normal = shader(&d, VS);
            let wide = shader(&d, WIDE);
            let three = shader(&d, THREE);
            let rgb = shader(&d, RGB);
            let fs = shader(&d, FS);
            let sampled = layout(&d, true, 0);
            let missing = d
                .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)
                .unwrap();
            let stage = |s, m| {
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(s)
                    .module(m)
                    .name(c"main")
            };
            let v = stage(vk::ShaderStageFlags::VERTEX, normal);
            let f = stage(vk::ShaderStageFlags::FRAGMENT, fs);
            let plain = [v, f];
            let reversed = [f, v];
            let large = [v.module(wide), f];
            let attributes = [
                vk::VertexInputAttributeDescription::default().format(vk::Format::R32G32_SFLOAT)
            ];
            let narrow = [vk::VertexInputBindingDescription::default().stride(8)];
            let padded = [vk::VertexInputBindingDescription::default().stride(16)];
            let input = vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_attribute_descriptions(&attributes);
            let input1 = input.vertex_binding_descriptions(&narrow);
            let input2 = input.vertex_binding_descriptions(&padded);
            let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let viewport = [vk::Viewport::default().width(16.).height(8.).max_depth(1.)];
            let scissor = [vk::Rect2D::default().extent(vk::Extent2D {
                width: 16,
                height: 8,
            })];
            let viewports = vk::PipelineViewportStateCreateInfo::default()
                .viewports(&viewport)
                .scissors(&scissor);
            let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.);
            let samples = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let write = [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::RGBA)];
            let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&write);
            let base = vk::GraphicsPipelineCreateInfo::default()
                .layout(sampled)
                .stages(&plain)
                .vertex_input_state(&input1)
                .input_assembly_state(&assembly)
                .viewport_state(&viewports)
                .rasterization_state(&raster)
                .multisample_state(&samples)
                .color_blend_state(&blend);
            let rgba = [vk::Format::R8G8B8A8_UNORM];
            let bgra = [vk::Format::B8G8R8A8_UNORM];
            let render = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&rgba);
            let mut first_target = render;
            let mut fresh = Feedback::default();
            let mut report = vk::PipelineCreationFeedbackCreateInfo::default()
                .pipeline_creation_feedback(&mut fresh);
            let initial = base.push_next(&mut first_target).push_next(&mut report);
            let first = d
                .create_graphics_pipelines(cache, &[initial], None)
                .unwrap()[0];
            assert_eq!(fresh.flags.as_raw(), Report::VALID.as_raw());

            let mut hit = Feedback::default();
            let mut per_stage = [Feedback::default().flags(Report::VALID); 2];
            let mut report = vk::PipelineCreationFeedbackCreateInfo::default()
                .pipeline_creation_feedback(&mut hit)
                .pipeline_stage_creation_feedbacks(&mut per_stage);
            let mut second_target = render.color_attachment_formats(&bgra);
            let fail = Flags::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
            let next = base
                .stages(&reversed)
                .vertex_input_state(&input2)
                .flags(fail)
                .push_next(&mut report)
                .push_next(&mut second_target);
            let second = d.create_graphics_pipelines(cache, &[next], None).unwrap()[0];
            assert_eq!(
                hit.flags.as_raw(),
                (Report::VALID | Report::APPLICATION_PIPELINE_CACHE_HIT).as_raw()
            );
            assert!(per_stage.iter().all(|r| r.flags.is_empty()));
            assert_ne!(first, second);
            assert!(Arc::ptr_eq(&view(first).program, &view(second).program));
            assert_eq!(view(first).stride, 8);
            assert_eq!(view(second).stride, 16);
            assert!(view(second).format == bgra[0] && view(first).format == rgba[0]);
            assert_eq!(view(second).sampled, Some(0));

            // Size control applies to the stage flags, including on a cache
            // hit. Explicit size requests and full groups are compute-only.
            for stage in 0..2 {
                let mut sized = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                    .required_subgroup_size(g31_abi::SUBGROUP_SIZE);
                let mut modified = plain;
                let mut target = render;
                let build =
                    |stages: &[vk::PipelineShaderStageCreateInfo<'_>],
                     target: &mut vk::PipelineRenderingCreateInfo<'_>| {
                        let pipeline = base.flags(fail).stages(stages).push_next(target);
                        d.create_graphics_pipelines(cache, &[pipeline], None)
                    };
                modified[stage] = plain[stage]
                    .flags(vk::PipelineShaderStageCreateFlags::ALLOW_VARYING_SUBGROUP_SIZE);
                let varying = build(&modified, &mut target);
                if enabled {
                    let varying = varying.unwrap()[0];
                    assert!(Arc::ptr_eq(&view(first).program, &view(varying).program));
                    d.destroy_pipeline(varying, None);
                } else {
                    assert_eq!(varying.unwrap_err().1, UNSUPPORTED);
                }
                modified[stage] =
                    plain[stage].flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
                assert_eq!(build(&modified, &mut target).unwrap_err().1, UNSUPPORTED);
                modified[stage] = plain[stage].push_next(&mut sized);
                assert_eq!(build(&modified, &mut target).unwrap_err().1, UNSUPPORTED);
            }

            let mut gone = render;
            let warmed = base.flags(fail).push_next(&mut gone);
            let (handles, err) = d
                .create_graphics_pipelines(cache, &[warmed.layout(missing), warmed], None)
                .unwrap_err();
            assert_eq!(err, INVALID);
            assert!(handles[0].is_null() && !handles[1].is_null());
            d.destroy_pipeline(handles[1], None);
            let stop = warmed
                .stages(&large)
                .flags(fail | Flags::EARLY_RETURN_ON_FAILURE);
            let (handles, err) = d
                .create_graphics_pipelines(cache, &[warmed, stop, warmed], None)
                .unwrap_err();
            assert_eq!(
                err,
                if enabled {
                    vk::Result::PIPELINE_COMPILE_REQUIRED
                } else {
                    UNSUPPORTED
                }
            );
            assert!(!handles[0].is_null() && handles[1].is_null() && handles[2].is_null());
            d.destroy_pipeline(handles[0], None);
            for (producer, consumer, needs_feature) in [
                (wide, fs, true),
                (three, fs, true),
                (wide, rgb, true),
                (three, rgb, false),
            ] {
                let pair = [v.module(producer), f.module(consumer)];
                let built = d.create_graphics_pipelines(
                    cache,
                    &[warmed.stages(&pair).flags(Flags::empty())],
                    None,
                );
                if enabled || !needs_feature {
                    let large = built.unwrap()[0];
                    assert_eq!(view(large).sampled, (consumer == fs).then_some(0));
                    assert!(!Arc::ptr_eq(&view(large).program, &view(first).program));
                    d.destroy_pipeline(large, None);
                } else {
                    let (handles, e) = built.unwrap_err();
                    assert_eq!(e, UNSUPPORTED);
                    assert!(handles[0].is_null());
                }
            }
            let mut total = Feedback::default();
            let mut wrong = [Feedback::default()];
            let mut bad = vk::PipelineCreationFeedbackCreateInfo::default()
                .pipeline_creation_feedback(&mut total)
                .pipeline_stage_creation_feedbacks(&mut wrong);
            let (handles, e) = d
                .create_graphics_pipelines(cache, &[warmed.push_next(&mut bad)], None)
                .unwrap_err();
            assert_eq!(e, INVALID);
            assert!(handles[0].is_null());
            d.destroy_pipeline_cache(cache, None);
            for m in [normal, wide, three, rgb, fs] {
                d.destroy_shader_module(m, None);
            }
            for l in [sampled, missing] {
                d.destroy_pipeline_layout(l, None);
            }
            d.destroy_pipeline(first, None);
            d.destroy_pipeline(second, None);
            d.destroy_device(None);
        }
    }
}
