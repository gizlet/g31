//! The sampled draw path uses the existing two-float VBO ABI. Each
//! of the two draws has its own set. Only the late-binding test rewrites them.
use super::*;

pub(super) struct Draw {
    pass: vk::RenderPass,
    fb: [vk::Framebuffer; 2],
    targets: [vk::ImageView; 2],
    views: [vk::ImageView; 2],
    samplers: [vk::Sampler; 2],
    pool: vk::DescriptorPool,
    set_layout: vk::DescriptorSetLayout,
    sets: [vk::DescriptorSet; 2],
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    partial: bool,
}

impl Draw {
    pub(super) unsafe fn new(
        d: &ash::Device,
        format: F,
        source: vk::Image,
        dsts: [vk::Image; 2],
        dynamic: bool,
        op: &Operation,
    ) -> Self {
        // SAFETY: all image memory is bound, and the fixture keeps every
        // image, view, descriptor and pipeline alive through the last fence.
        unsafe {
            let late = *op == Operation::UpdateAfterBind;
            let partial = *op == Operation::Partial;
            let view = |image, format, base, count| {
                d.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .format(format)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .subresource_range(range().base_mip_level(base).level_count(count)),
                    None,
                )
                .unwrap()
            };
            let targets = dsts.map(|image| view(image, F::R8G8B8A8_UNORM, 0, 1));
            let views = [view(source, format, 0, 2), view(source, format, 1, 1)];
            let samplers = [vk::Filter::NEAREST, vk::Filter::LINEAR].map(|filter| {
                let edge = vk::SamplerAddressMode::CLAMP_TO_EDGE;
                d.create_sampler(
                    &vk::SamplerCreateInfo::default()
                        .min_filter(filter)
                        .mag_filter(filter)
                        .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                        .address_mode_u(edge)
                        .address_mode_v(edge)
                        .address_mode_w(edge)
                        .min_lod(0.)
                        .max_lod(0.),
                    None,
                )
                .unwrap()
            });
            let ty = vk::DescriptorType::COMBINED_IMAGE_SAMPLER;
            let binding = [vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(ty)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
            let flags = [vk::DescriptorBindingFlags::UPDATE_AFTER_BIND];
            let mut extra =
                vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
            let mut set_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding);
            if late {
                set_info = set_info
                    .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
                    .push_next(&mut extra);
            }
            let set_layout = d.create_descriptor_set_layout(&set_info, None).unwrap();
            let counts = [vk::DescriptorPoolSize {
                ty,
                descriptor_count: 2,
            }];
            let mut pool_info = vk::DescriptorPoolCreateInfo::default()
                .max_sets(2)
                .pool_sizes(&counts);
            if late {
                pool_info = pool_info.flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND);
            }
            let pool = d.create_descriptor_pool(&pool_info, None).unwrap();
            let sets: [vk::DescriptorSet; 2] = d
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(&[set_layout; 2]),
                )
                .unwrap()
                .try_into()
                .unwrap();
            let layout = d
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().set_layouts(&[set_layout]),
                    None,
                )
                .unwrap();
            let mut pass = vk::RenderPass::null();
            let mut fb = [vk::Framebuffer::null(); 2];
            if !dynamic {
                let color = L::COLOR_ATTACHMENT_OPTIMAL;
                let attachment = [vk::AttachmentDescription::default()
                    .format(F::R8G8B8A8_UNORM)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .initial_layout(color)
                    .final_layout(color)];
                let refs = [vk::AttachmentReference::default().layout(color)];
                let subpasses = [vk::SubpassDescription::default().color_attachments(&refs)];
                pass = d
                    .create_render_pass(
                        &vk::RenderPassCreateInfo::default()
                            .attachments(&attachment)
                            .subpasses(&subpasses),
                        None,
                    )
                    .unwrap();
                fb = targets.map(|v| {
                    d.create_framebuffer(
                        &vk::FramebufferCreateInfo::default()
                            .render_pass(pass)
                            .attachments(&[v])
                            .width(EXTENT.width)
                            .height(EXTENT.height)
                            .layers(1),
                        None,
                    )
                    .unwrap()
                });
            }
            let pipeline = sample_pipeline(d, layout, pass, pattern::signed(format), partial);
            let draw = Self {
                pass,
                fb,
                targets,
                views,
                samplers,
                pool,
                set_layout,
                sets,
                layout,
                pipeline,
                partial,
            };
            draw.write(d, late);
            draw
        }
    }

    pub(super) unsafe fn write(&self, d: &ash::Device, swapped: bool) {
        for (i, &set) in self.sets.iter().enumerate() {
            let slot = if swapped { 1 - i } else { i };
            let data = [vk::DescriptorImageInfo::default()
                .image_view(self.views[slot])
                .sampler(self.samplers[slot])
                .image_layout(L::SHADER_READ_ONLY_OPTIMAL)];
            // SAFETY: the image and sampler handles remain alive. The second
            // update is permitted only on a flagged set, before submission.
            unsafe {
                d.update_descriptor_sets(
                    &[vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&data)],
                    &[],
                );
            }
        }
    }

    pub(super) unsafe fn record(
        &self,
        d: &ash::Device,
        cmd: vk::CommandBuffer,
        (vertices, offset): (vk::Buffer, u64),
        i: usize,
    ) {
        // SAFETY: the caller transitioned both attachment and sampled mips.
        unsafe {
            let dynamic = self.pass == vk::RenderPass::null();
            let area = if self.partial {
                rect(2, 1, 12, 6)
            } else {
                AREA
            };
            if dynamic {
                let color = [vk::RenderingAttachmentInfo::default()
                    .image_view(self.targets[i])
                    .image_layout(L::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(COLOR)];
                d.cmd_begin_rendering(
                    cmd,
                    &vk::RenderingInfo::default()
                        .render_area(area)
                        .layer_count(1)
                        .color_attachments(&color),
                );
            } else {
                d.cmd_begin_render_pass(
                    cmd,
                    &vk::RenderPassBeginInfo::default()
                        .render_pass(self.pass)
                        .framebuffer(self.fb[i])
                        .render_area(area)
                        .clear_values(&[COLOR]),
                    vk::SubpassContents::INLINE,
                );
            }
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            d.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.layout,
                0,
                &[self.sets[i]],
                &[],
            );
            if dynamic {
                d.cmd_set_viewport(cmd, 0, &[viewport()]);
                let scissor = if self.partial {
                    rect(3, 2, 10, 4)
                } else {
                    AREA
                };
                d.cmd_set_scissor(cmd, 0, &[scissor]);
            }
            d.cmd_bind_vertex_buffers(cmd, 0, &[vertices], &[offset]);
            if self.partial {
                d.cmd_bind_index_buffer(cmd, vertices, pattern::INDEX, vk::IndexType::UINT16);
                let (start, base, instance) = [(1, -2, 1), (4, 1, 2)][i];
                d.cmd_draw_indexed(cmd, 3, 1, start, base, instance);
            } else {
                d.cmd_draw(cmd, 3, 1, 0, 0);
            }
            if dynamic {
                d.cmd_end_rendering(cmd)
            } else {
                d.cmd_end_render_pass(cmd)
            }
        }
    }
    pub(super) unsafe fn destroy(self, d: &ash::Device) {
        // SAFETY: command buffers are retired and freed by the caller.
        unsafe {
            d.destroy_pipeline(self.pipeline, None);
            if self.pass != vk::RenderPass::null() {
                for fb in self.fb {
                    d.destroy_framebuffer(fb, None);
                }
                d.destroy_render_pass(self.pass, None);
            }
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_pool(self.pool, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
            for sampler in self.samplers {
                d.destroy_sampler(sampler, None);
            }
            for view in self.targets.into_iter().chain(self.views) {
                d.destroy_image_view(view, None);
            }
        }
    }
}

fn rect(x: i32, y: i32, width: u32, height: u32) -> vk::Rect2D {
    vk::Rect2D {
        offset: vk::Offset2D { x, y },
        extent: vk::Extent2D { width, height },
    }
}
fn viewport() -> vk::Viewport {
    vk::Viewport::default().width(16.).height(8.).max_depth(1.)
}

unsafe fn sample_pipeline(
    d: &ash::Device,
    layout: vk::PipelineLayout,
    pass: vk::RenderPass,
    signed: bool,
    partial: bool,
) -> vk::Pipeline {
    // SAFETY: all arrays and extension structs outlive the creation call.
    unsafe {
        let vertex = if partial {
            include_bytes!("../../../../../../compiler/tests/shaders/draw/sampled.vert.spv")
                .as_slice()
        } else {
            include_bytes!("../../../../../../compiler/tests/shaders/vulkan-sampled.vert.spv")
                .as_slice()
        };
        let fragment = if signed {
            include_bytes!("../../../../../../compiler/tests/shaders/vulkan-signed.frag.spv")
                .as_slice()
        } else {
            include_bytes!("../../../../../../compiler/tests/shaders/vulkan-sampled.frag.spv")
                .as_slice()
        };
        let modules = [vertex, fragment].map(|data| {
            let code: Vec<_> = data
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_le_bytes)
                .collect();
            d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)
                .unwrap()
        });
        let stages = [vk::ShaderStageFlags::VERTEX, vk::ShaderStageFlags::FRAGMENT];
        let shader = [0, 1].map(|i| {
            vk::PipelineShaderStageCreateInfo::default()
                .module(modules[i])
                .stage(stages[i])
                .name(c"main")
        });
        let binding = [vk::VertexInputBindingDescription::default().stride(8)];
        let attr = [vk::VertexInputAttributeDescription::default().format(F::R32G32_SFLOAT)];
        let vertex = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&binding)
            .vertex_attribute_descriptions(&attr);
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = [viewport()];
        let area = [if partial { rect(4, 2, 8, 4) } else { AREA }];
        let view = vk::PipelineViewportStateCreateInfo::default()
            .viewports(&vp)
            .scissors(&area);
        let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.);
        let samples = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let write = [vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&write);
        let mut pipe = vk::GraphicsPipelineCreateInfo::default()
            .stages(&shader)
            .vertex_input_state(&vertex)
            .input_assembly_state(&assembly)
            .viewport_state(&view)
            .rasterization_state(&raster)
            .multisample_state(&samples)
            .color_blend_state(&blend)
            .layout(layout)
            .render_pass(pass);
        let formats = [F::R8G8B8A8_UNORM];
        let mut color =
            vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
        let dyns = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyns);
        if pass == vk::RenderPass::null() {
            pipe = pipe.push_next(&mut color).dynamic_state(&dynamic);
        }
        let id = d
            .create_graphics_pipelines(vk::PipelineCache::null(), &[pipe], None)
            .unwrap()[0];
        for module in modules {
            d.destroy_shader_module(module, None);
        }
        id
    }
}
