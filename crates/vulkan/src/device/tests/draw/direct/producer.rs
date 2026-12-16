//! Shared one-set compute writer used by the two indirect-draw scenes.
use super::*;
pub(super) struct Producer<'a> {
    d: &'a ash::Device,
    pub(super) args: Storage<'a>,
    schema: vk::DescriptorSetLayout,
    descriptors: vk::DescriptorPool,
    set: vk::DescriptorSet,
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
}

impl<'a> Producer<'a> {
    pub(super) fn new(
        d: &'a ash::Device,
        coherent: u32,
        alignment: u64,
        size: u64,
        code: &[u8],
    ) -> Self {
        let args = Storage::new(
            d,
            coherent,
            256u64.next_multiple_of(alignment),
            size,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::INDIRECT_BUFFER
                | vk::BufferUsageFlags::TRANSFER_DST,
        );
        // SAFETY: all create structures are borrowed only during their calls.
        // The caller waits for the last submission before dropping the owner.
        unsafe {
            let kind = vk::DescriptorType::STORAGE_BUFFER;
            let stage = vk::ShaderStageFlags::COMPUTE;
            let schema = d
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&[
                        vk::DescriptorSetLayoutBinding::default()
                            .descriptor_count(1)
                            .descriptor_type(kind)
                            .stage_flags(stage),
                    ]),
                    None,
                )
                .unwrap();
            let descriptors = d
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .pool_sizes(&[vk::DescriptorPoolSize::default()
                            .ty(kind)
                            .descriptor_count(1)])
                        .max_sets(1),
                    None,
                )
                .unwrap();
            let set = d
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(descriptors)
                        .set_layouts(&[schema]),
                )
                .unwrap()[0];
            let view = [vk::DescriptorBufferInfo::default()
                .buffer(args.buffer)
                .offset(args.offset)
                .range(args.size)];
            d.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .descriptor_type(kind)
                    .buffer_info(&view)],
                &[],
            );
            let layout = d
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&[schema])
                        .push_constant_ranges(&[vk::PushConstantRange::default()
                            .stage_flags(stage)
                            .size(8)]),
                    None,
                )
                .unwrap();
            let words = code
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_le_bytes)
                .collect::<Vec<_>>();
            let module = d
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                .unwrap();
            let shader = vk::PipelineShaderStageCreateInfo::default()
                .stage(stage)
                .module(module)
                .name(c"main");
            let pipeline = d
                .create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default()
                        .layout(layout)
                        .stage(shader)],
                    None,
                )
                .unwrap()[0];
            d.destroy_shader_module(module, None);
            Self {
                d,
                args,
                schema,
                descriptors,
                set,
                pipeline,
                layout,
            }
        }
    }

    pub(super) fn device(&self) -> &ash::Device {
        self.d
    }
    pub(super) unsafe fn bind(&self, c: vk::CommandBuffer, words: [u32; 2]) {
        let d = self.d;
        unsafe {
            let point = vk::PipelineBindPoint::COMPUTE;
            d.cmd_bind_pipeline(c, point, self.pipeline);
            d.cmd_bind_descriptor_sets(c, point, self.layout, 0, &[self.set], &[]);
            let config = words.map(u32::to_ne_bytes);
            d.cmd_push_constants(
                c,
                self.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                config.as_flattened(),
            );
        }
    }
}
impl Drop for Producer<'_> {
    fn drop(&mut self) {
        unsafe {
            let d = self.d;
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_pool(self.descriptors, None);
            d.destroy_descriptor_set_layout(self.schema, None);
        }
    }
}
