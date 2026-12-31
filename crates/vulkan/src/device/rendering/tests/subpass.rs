//! Run the real compiler and command collector without submitting hardware jobs.
use super::*;
use std::sync::OnceLock;
use vk::{AccessFlags as Access, PipelineStageFlags as Stage, SubpassContents as Contents};

pub(super) fn recorder() -> App {
    recorder_with_d16(true)
}

pub(super) fn recorder_with_d16(d16: bool) -> App {
    // The token is used only to enable the immutable compiler table. No native
    // device or BO is allocated and no job can be executed on this queue.
    unsafe extern "C" fn close(_: g31_abi::Handle) {}
    static API: [OnceLock<g31_abi::Api>; 2] = [const { OnceLock::new() }; 2];
    unsafe {
        let api = API[usize::from(d16)].get_or_init(|| {
            let root =
                g31_abi::resolve(g31_core::g31_get_api_v1, g31_abi::GRAPHICS_VK_FEATURES).unwrap();
            let mut api = g31_abi::Api {
                close,
                ..ptr::read(root)
            };
            if !d16 {
                api.header.features &= !g31_abi::GRAPHICS_VK_D16;
            }
            api
        });
        let mut queue = queue::host_fixture();
        let render = Arc::new(queue::Render {
            api,
            device: ptr::from_ref(api).cast_mut().cast(),
        });
        let enabled = graphics::input_attachments(&render);
        assert!(enabled);
        queue.render = Some(render);
        let mut logical = Logical::new(queue, &*(api.compute)(), false, false);
        logical.vk_fast = true;
        logical.input_attachments = enabled;
        let d = vk::Device::new_handle(
            logical,
            Allocator::default(),
            vk::SystemAllocationScope::DEVICE,
        )
        .unwrap();
        App::with_api(
            RGBA,
            ash::Device::load_with(
                |name| proc_addr(d, name.as_ptr()).map_or(ptr::null(), |p| p as *const c_void),
                d,
            ),
        )
    }
}

// SPIR-V 1.0. The input slot, descriptor binding and attachment number are
// deliberately distinct. No sampler or interpolated coordinate is present.
fn fragment(slot: u32, sample: bool, x: u32) -> Vec<u32> {
    let mut words = vec![0x07230203, 0x00010000, 0, 24, 0];
    let mut op = |code, args: &[u32]| {
        words.push((((args.len() + 1) as u32) << 16) | code);
        words.extend_from_slice(args);
    };
    op(17, &[1]);
    op(17, &[40]);
    op(14, &[0, 1]);
    op(15, &[4, 10, 0x6e69616d, 0, 7]);
    op(16, &[10, 7]);
    op(71, &[7, 30, 0]);
    op(71, &[16, 34, 0]);
    op(71, &[16, 33, 7]);
    op(71, &[16, 43, slot]);
    op(19, &[1]);
    op(33, &[2, 1]);
    op(22, &[3, 32]);
    op(23, &[4, 3, 4]);
    op(32, &[6, 3, 4]);
    op(59, &[6, 7, 3]);
    op(25, &[11, 3, 6, 0, 0, u32::from(sample), 2, 0]);
    op(32, &[14, 0, 11]);
    op(59, &[14, 16, 0]);
    op(21, &[12, 32, 1]);
    op(23, &[13, 12, 2]);
    op(43, &[12, 17, x]);
    op(43, &[12, 18, 0]);
    op(44, &[13, 19, 17, 18]);
    op(54, &[1, 10, 0, 2]);
    op(248, &[20]);
    op(61, &[11, 21, 16]);
    op(98, &[4, 22, 21, 19]);
    op(62, &[7, 22]);
    op(253, &[]);
    op(56, &[]);
    words
}

pub(super) fn pipeline(
    d: &ash::Device,
    pass: vk::RenderPass,
    subpass: u32,
    layout: vk::PipelineLayout,
    frag: &[u32],
    dynamic_scissor: bool,
) -> Result<vk::Pipeline> {
    let vs = include_bytes!("../../../../../compiler/tests/shaders/vulkan.vert.spv")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&w| u32::from_le_bytes(w))
        .collect::<Vec<_>>();
    unsafe {
        let stages = [
            (vk::ShaderStageFlags::VERTEX, vs.as_slice()),
            (vk::ShaderStageFlags::FRAGMENT, frag),
        ]
        .map(|(stage, code)| {
            let m = d
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None)
                .unwrap();
            vk::PipelineShaderStageCreateInfo::default()
                .stage(stage)
                .module(m)
                .name(c"main")
        });
        let attr = [vk::VertexInputAttributeDescription::default().format(F::R32G32_SFLOAT)];
        let bindings = [vk::VertexInputBindingDescription::default().stride(8)];
        let input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bindings)
            .vertex_attribute_descriptions(&attr);
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let v = [vk::Viewport::default()
            .width(SIZE.width as f32)
            .height(SIZE.height as f32)
            .max_depth(1.)];
        let vp = vk::PipelineViewportStateCreateInfo::default()
            .viewports(&v)
            .scissors(&[AREA]);
        let rs = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.);
        let samples = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(Samples::TYPE_1);
        let write = [vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&write);
        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&input)
            .input_assembly_state(&assembly)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&samples)
            .color_blend_state(&blend)
            .layout(layout)
            .render_pass(pass)
            .subpass(subpass);
        let dynamic = vk::PipelineDynamicStateCreateInfo::default()
            .dynamic_states(&[vk::DynamicState::SCISSOR]);
        if dynamic_scissor {
            info = info.dynamic_state(&dynamic);
        }
        let result = d.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None);
        for stage in stages {
            d.destroy_shader_module(stage.module, None);
        }
        result.map(|p| p[0]).map_err(|(_, e)| e)
    }
}

fn dependency(from: u32, to: u32) -> vk::SubpassDependency {
    let stages = Stage::FRAGMENT_SHADER | Stage::COLOR_ATTACHMENT_OUTPUT;
    let access = Access::COLOR_ATTACHMENT_WRITE | Access::INPUT_ATTACHMENT_READ;
    vk::SubpassDependency::default()
        .src_subpass(from)
        .dst_subpass(to)
        .src_stage_mask(stages)
        .dst_stage_mask(stages)
        .src_access_mask(access)
        .dst_access_mask(access)
        .dependency_flags(vk::DependencyFlags::BY_REGION)
}

#[test]
fn reads_previous_output_at_fragment_coordinates_and_loads_each_attachment_once() {
    let app = recorder();
    let d = &app.api;
    let cmd = app.cmd;
    unsafe {
        let images = [512, 1024].map(|offset| {
            let im = d
                .create_image(
                    &image(RGBA).usage(U::COLOR_ATTACHMENT | U::INPUT_ATTACHMENT),
                    None,
                )
                .unwrap();
            d.bind_image_memory(im, app.memory, offset).unwrap();
            im
        });
        let views = images.map(|im| d.create_image_view(&view(im, RGBA), None).unwrap());
        let desc = [
            attachment(RGBA).final_layout(L::GENERAL),
            attachment(RGBA).final_layout(L::SHADER_READ_ONLY_OPTIMAL),
        ];
        let color = [0, 1].map(|attachment| {
            [vk::AttachmentReference {
                attachment,
                layout: L::COLOR_ATTACHMENT_OPTIMAL,
            }]
        });
        let input = [0, 1].map(|attachment| {
            [
                vk::AttachmentReference {
                    attachment: vk::ATTACHMENT_UNUSED,
                    layout: L::UNDEFINED,
                },
                vk::AttachmentReference {
                    attachment,
                    layout: L::SHADER_READ_ONLY_OPTIMAL,
                },
            ]
        });
        let sub =
            vk::SubpassDescription::default().pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS);
        let passes = [
            sub.color_attachments(&color[0]),
            sub.color_attachments(&color[1])
                .input_attachments(&input[0]),
            sub.color_attachments(&color[0])
                .input_attachments(&input[1]),
        ];
        let deps = [dependency(0, 1), dependency(1, 2)];
        let info = vk::RenderPassCreateInfo::default()
            .attachments(&desc)
            .subpasses(&passes)
            .dependencies(&deps);
        assert!(
            d.create_render_pass(&info.dependencies(&[dependency(2, 0)]), None)
                .is_err()
        );
        assert!(
            d.create_render_pass(&info.dependencies(&[dependency(0, 3)]), None)
                .is_err()
        );
        assert!(
            d.create_render_pass(
                &info.dependencies(&[dependency(0, 1).dst_stage_mask(Stage::VERTEX_SHADER)]),
                None
            )
            .is_err()
        );
        let pass = d.create_render_pass(&info, None).unwrap();
        let fb_info = vk::FramebufferCreateInfo::default()
            .width(SIZE.width)
            .height(SIZE.height)
            .layers(1)
            .render_pass(pass)
            .attachments(&views);
        assert!(
            d.create_framebuffer(&fb_info.attachments(&[app.view, views[1]]), None)
                .is_err()
        );
        let fb = d.create_framebuffer(&fb_info, None).unwrap();
        let ty = vk::DescriptorType::INPUT_ATTACHMENT;
        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(7)
            .descriptor_type(ty)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
        let dsl = d
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
            .unwrap();
        let layout = d
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&[dsl]),
                None,
            )
            .unwrap();
        let sizes = [vk::DescriptorPoolSize::default().ty(ty).descriptor_count(2)];
        let pool = d
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .pool_sizes(&sizes)
                    .max_sets(3),
                None,
            )
            .unwrap();
        let sets = d
            .allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&[dsl, dsl]),
            )
            .unwrap();
        assert!(
            d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&[dsl])
            )
            .is_err()
        );
        let bind = |i: usize, v, layout| {
            let images = [vk::DescriptorImageInfo::default()
                .image_view(v)
                .image_layout(layout)];
            d.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(sets[i])
                    .dst_binding(7)
                    .descriptor_type(ty)
                    .image_info(&images)],
                &[],
            );
        };
        for (i, &v) in views.iter().enumerate() {
            bind(i, v, L::SHADER_READ_ONLY_OPTIMAL);
        }
        let frag = fragment(1, false, 0);
        for bad in [
            fragment(0, false, 0),
            fragment(1, true, 0),
            fragment(1, false, 1),
        ] {
            assert!(pipeline(d, pass, 1, layout, &bad, false).is_err());
        }
        assert!(pipeline(d, pass, 0, layout, &frag, false).is_err());
        let pipes = [1, 2].map(|i| pipeline(d, pass, i, layout, &frag, false).unwrap());
        let vb = d
            .create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(24)
                    .usage(vk::BufferUsageFlags::VERTEX_BUFFER),
                None,
            )
            .unwrap();
        d.bind_buffer_memory(vb, app.memory, 2048).unwrap();
        let clears = [COLOR, COLOR];
        let begin = vk::RenderPassBeginInfo::default()
            .render_pass(pass)
            .framebuffer(fb)
            .render_area(AREA)
            .clear_values(&clears);
        let scope = pass::scope(d.handle(), &begin, Contents::INLINE).unwrap();
        assert_eq!(scope.remaining.len(), 2);
        assert!(
            scope.clear.is_some()
                && scope.remaining[0].clear.is_some()
                && scope.remaining[1].clear.is_none()
        );
        assert!(scope.remaining[1].final_layout == Some(L::GENERAL));
        assert!(scope.remaining[1].initial == Some(L::SHADER_READ_ONLY_OPTIMAL));
        let slot = &scope.remaining[0].vk.as_ref().unwrap().slot;
        assert_eq!(slot.waits(1 << 1), (false, false));
        assert_eq!(slot.waits(0), (true, false));
        drop(scope);
        assert!(
            app.record(|| {
                d.cmd_begin_render_pass(cmd, &begin, Contents::INLINE);
                d.cmd_end_render_pass(cmd);
            })
            .is_err()
        );
        assert!(
            app.record(|| d.cmd_next_subpass(cmd, Contents::INLINE))
                .is_err()
        );
        let record = |swap: bool| {
            app.record(|| {
                d.cmd_begin_render_pass(cmd, &begin, Contents::INLINE);
                d.cmd_bind_vertex_buffers(cmd, 0, &[vb], &[0]);
                for (i, &pipe) in pipes.iter().enumerate() {
                    if i == 0 {
                        d.cmd_next_subpass(cmd, Contents::INLINE);
                    } else {
                        d.cmd_next_subpass2(
                            cmd,
                            &vk::SubpassBeginInfo::default().contents(Contents::INLINE),
                            &vk::SubpassEndInfo::default(),
                        );
                    }
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
                    d.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        layout,
                        0,
                        &[sets[i ^ usize::from(swap)]],
                        &[],
                    );
                    d.cmd_draw(cmd, 3, 1, 0, 0);
                }
                d.cmd_end_render_pass(cmd);
            })
        };
        let stream = &cmd.get().unwrap().stream;
        record(true).unwrap();
        assert!(queue::inspect_vk_passes(stream).is_err());
        record(false).unwrap();
        let work = queue::inspect_vk_passes(stream).unwrap();
        assert_eq!(work.len(), 3);
        assert_eq!(work[0].sampled_parts().count(), 0);
        for (i, job) in work[1..].iter().enumerate() {
            let (image, parts, layout) = job.sampled_parts().next().unwrap();
            assert_eq!(image.backing.offset, 512 * (i as u64 + 1));
            assert_eq!(parts, image.parts_of(0..1, 0..1));
            assert!(layout == L::SHADER_READ_ONLY_OPTIMAL);
        }
        drop(work);
        bind(1, views[1], L::GENERAL);
        record(false).unwrap();
        assert!(queue::inspect_vk_passes(stream).is_err());
        d.destroy_buffer(vb, None);
        for pipe in pipes {
            d.destroy_pipeline(pipe, None);
        }
        d.destroy_descriptor_pool(pool, None);
        d.destroy_pipeline_layout(layout, None);
        d.destroy_descriptor_set_layout(dsl, None);
        d.destroy_framebuffer(fb, None);
        d.destroy_render_pass(pass, None);
        for v in views {
            d.destroy_image_view(v, None);
        }
        for im in images {
            d.destroy_image(im, None);
        }
    }
}

#[test]
fn general_graphics_preserves_viewport_and_intersects_render_area_for_every_draw() {
    let app = recorder();
    let d = &app.api;
    let cmd = app.cmd;
    let area = vk::Rect2D {
        offset: vk::Offset2D { x: 3, y: 1 },
        extent: vk::Extent2D {
            width: 9,
            height: 2,
        },
    };
    let frag = include_bytes!("../../../../../compiler/tests/shaders/vulkan.frag.spv")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&w| u32::from_le_bytes(w))
        .collect::<Vec<_>>();
    unsafe {
        let pass = create_pass(
            d,
            attachment(RGBA)
                .load_op(Load::LOAD)
                .initial_layout(L::GENERAL)
                .final_layout(L::GENERAL),
            L::COLOR_ATTACHMENT_OPTIMAL,
        )
        .unwrap();
        let layout = d
            .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)
            .unwrap();
        let pipes =
            [false, true].map(|dynamic| pipeline(d, pass, 0, layout, &frag, dynamic).unwrap());
        let vb = d
            .create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(24)
                    .usage(vk::BufferUsageFlags::VERTEX_BUFFER),
                None,
            )
            .unwrap();
        d.bind_buffer_memory(vb, app.memory, 2048).unwrap();
        let begin = app.begin().render_pass(pass).render_area(area);
        let stream = &cmd.get().unwrap().stream;
        app.record(|| {
            let transition = vk::ImageMemoryBarrier::default()
                .image(app.image)
                .old_layout(L::UNDEFINED)
                .new_layout(L::GENERAL)
                .dst_access_mask(Access::COLOR_ATTACHMENT_READ | Access::COLOR_ATTACHMENT_WRITE)
                .subresource_range(view(app.image, RGBA).subresource_range);
            d.cmd_pipeline_barrier(
                cmd,
                Stage::TOP_OF_PIPE,
                Stage::COLOR_ATTACHMENT_OUTPUT,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[transition],
            );
            d.cmd_begin_render_pass(cmd, &begin, Contents::INLINE);
            d.cmd_bind_vertex_buffers(cmd, 0, &[vb], &[0]);
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipes[0]);
            d.cmd_draw(cmd, 3, 1, 0, 0);
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipes[1]);
            for (x, width) in [(6, 20), (0, 3)] {
                d.cmd_set_scissor(
                    cmd,
                    0,
                    &[vk::Rect2D {
                        offset: vk::Offset2D { x, y: 0 },
                        extent: vk::Extent2D { width, height: 2 },
                    }],
                );
                d.cmd_draw(cmd, 3, 1, 0, 0);
            }
            d.cmd_end_render_pass(cmd);
        })
        .unwrap();
        let jobs = queue::inspect_vk_passes(stream).unwrap();
        assert_eq!(jobs.len(), 1);
        let viewport = [0., 0., SIZE.width as f32, SIZE.height as f32];
        assert_eq!(
            jobs[0].draw_rectangles(),
            [(viewport, [3, 1, 9, 2]), (viewport, [6, 1, 6, 1])]
        );
        drop(jobs);
        // A partial CLEAR uses one independent rectangle. Subsequent general
        // draws must not turn it into a second, full-target native clear.
        let clears = [COLOR];
        let clear = app.begin().render_area(area).clear_values(&clears);
        let mut scope = pass::scope(d.handle(), &clear, Contents::INLINE).unwrap();
        app.record(|| {
            scope.begin_load(stream, d.handle().get().unwrap()).unwrap();
        })
        .unwrap();
        assert!(scope.clear.is_none());
        assert_eq!(
            scope.vk.as_ref().unwrap().color_load(),
            g31_abi::vk::LOAD_OP_LOAD
        );
        assert_eq!(queue::inspect_graphics(stream).unwrap().len(), 1);
        // With depth, or for a format that only the general pass has, the
        // clear is the first command of the pass.
        let mut required = pass::scope(d.handle(), &clear, Contents::INLINE).unwrap();
        required.vk.as_mut().unwrap().required = true;
        required
            .begin_load(stream, d.handle().get().unwrap())
            .unwrap();
        assert!(required.clear.is_none());
        assert_eq!(queue::inspect_graphics(stream).unwrap().len(), 1);
        let batch = required.vk.unwrap();
        assert_eq!(batch.color_load(), g31_abi::vk::LOAD_OP_LOAD);
        let [cleared] = batch.inline_clears()[..] else {
            panic!("one clear")
        };
        assert_eq!(cleared.rect, required.area);
        let color = clear_word(COLOR).unwrap().to_le_bytes();
        assert_eq!(cleared.color, Some((0, color)));
        assert_eq!((cleared.depth, cleared.stencil), (None, None));
        d.destroy_buffer(vb, None);
        for pipe in pipes {
            d.destroy_pipeline(pipe, None);
        }
        d.destroy_pipeline_layout(layout, None);
        d.destroy_render_pass(pass, None);
    }
}
