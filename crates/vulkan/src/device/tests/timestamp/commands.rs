//! One compute pipeline and two disjoint caller-owned output buffers.
use super::*;
use vk::{AccessFlags as Access, BufferUsageFlags as Usage, ShaderStageFlags as Shader};

pub(super) struct Commands<'a> {
    d: &'a ash::Device,
    pool: vk::CommandPool,
    cmds: [vk::CommandBuffer; 5],
    descriptors: vk::DescriptorPool,
    schema: vk::DescriptorSetLayout,
    set: vk::DescriptorSet,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    fence: vk::Fence,
    pub(super) queries: vk::QueryPool,
    pub(super) output: Storage<'a>,
    pub(super) copies: Storage<'a>,
}
#[derive(Clone, Copy)]
pub(super) enum Op {
    ResetAll,
    ResetFirst,
    Direct,
    Queued,
    Copy,
}

impl<'a> Commands<'a> {
    pub(super) fn new(target: Target<'a>) -> Self {
        let d = target.device;
        let output = Storage::new(
            d,
            target.coherent,
            68u64.next_multiple_of(target.storage_align),
            u64::from(WORDS) * 4,
            Usage::STORAGE_BUFFER,
        );
        let copies = Storage::new(d, target.coherent, 64, 96, Usage::TRANSFER_DST);
        // SAFETY: all descriptions borrow live arrays only for their Vulkan
        // calls. The returned owner retains resources through fence retirement.
        unsafe {
            let queries = d
                .create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(4),
                    None,
                )
                .unwrap();
            let pool = d
                .create_command_pool(&vk::CommandPoolCreateInfo::default(), None)
                .unwrap();
            let cmds = d
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .command_buffer_count(5),
                )
                .unwrap()
                .try_into()
                .unwrap();
            let fence = d.create_fence(&Default::default(), None).unwrap();
            let kind = vk::DescriptorType::STORAGE_BUFFER;
            let schema = d
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&[
                        vk::DescriptorSetLayoutBinding::default()
                            .descriptor_type(kind)
                            .descriptor_count(1)
                            .stage_flags(Shader::COMPUTE),
                    ]),
                    None,
                )
                .unwrap();
            let descriptors = d
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&[vk::DescriptorPoolSize::default()
                            .ty(kind)
                            .descriptor_count(1)]),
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
                .buffer(output.buffer)
                .offset(output.offset)
                .range(output.size)];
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
                            .stage_flags(Shader::COMPUTE)
                            .size(8)]),
                    None,
                )
                .unwrap();
            let code = include_bytes!("../../../../../compiler/tests/shaders/indexed-vk.spv");
            let words: Vec<_> = code
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_le_bytes)
                .collect();
            let module = d
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                .unwrap();
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(Shader::COMPUTE)
                .module(module)
                .name(c"main");
            let pipeline = d
                .create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default()
                        .layout(layout)
                        .stage(stage)],
                    None,
                )
                .unwrap()[0];
            d.destroy_shader_module(module, None);
            Self {
                d,
                pool,
                cmds,
                descriptors,
                schema,
                set,
                layout,
                pipeline,
                fence,
                queries,
                output,
                copies,
            }
        }
    }

    pub(super) fn record(&self, op: Op) {
        let (d, c, p) = (self.d, self.cmds[op as usize], self.queries);
        // SAFETY: each operation is recorded once and replayed only after
        // the previous submission has completed. Every copy has a writer.
        unsafe {
            d.begin_command_buffer(c, &Default::default()).unwrap();
            match op {
                Op::ResetAll => d.cmd_reset_query_pool(c, p, 0, 4),
                Op::ResetFirst => d.cmd_reset_query_pool(c, p, 1, 1),
                Op::Direct | Op::Queued => {
                    let queued = matches!(op, Op::Queued);
                    if queued {
                        d.cmd_reset_query_pool(c, p, 1, 2);
                        d.cmd_write_timestamp2(c, vk::PipelineStageFlags2::TOP_OF_PIPE, p, 1);
                    } else {
                        d.cmd_write_timestamp(c, Stage::TOP_OF_PIPE, p, 1);
                    }
                    let point = vk::PipelineBindPoint::COMPUTE;
                    d.cmd_bind_descriptor_sets(c, point, self.layout, 0, &[self.set], &[]);
                    d.cmd_bind_pipeline(c, point, self.pipeline);
                    let [factor, bias] = if queued { QUEUED } else { HOST };
                    let push = [factor.to_ne_bytes(), bias.to_ne_bytes()];
                    d.cmd_push_constants(c, self.layout, Shader::COMPUTE, 0, push.as_flattened());
                    d.cmd_dispatch(c, GROUPS, 1, 1);
                    if queued {
                        d.cmd_write_timestamp(c, Stage::BOTTOM_OF_PIPE, p, 2);
                    } else {
                        d.cmd_write_timestamp2(c, vk::PipelineStageFlags2::BOTTOM_OF_PIPE, p, 2);
                    }
                    d.cmd_copy_query_pool_results(
                        c,
                        p,
                        1,
                        2,
                        self.copies.buffer,
                        self.copies.offset,
                        32,
                        Flags::TYPE_64 | Flags::WITH_AVAILABILITY | Flags::WAIT,
                    );
                }
                Op::Copy => {
                    // Without WAIT the preceding submission's fence must
                    // already have established completion of both writers.
                    d.cmd_copy_query_pool_results(
                        c,
                        p,
                        1,
                        2,
                        self.copies.buffer,
                        self.copies.offset + 64,
                        16,
                        Flags::WITH_AVAILABILITY,
                    );
                }
            }
            if matches!(op, Op::Direct | Op::Queued | Op::Copy) {
                d.cmd_pipeline_barrier(
                    c,
                    Stage::COMPUTE_SHADER | Stage::TRANSFER,
                    Stage::HOST,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier::default()
                        .src_access_mask(Access::SHADER_WRITE | Access::TRANSFER_WRITE)
                        .dst_access_mask(Access::HOST_READ)],
                    &[],
                    &[],
                );
            }
            d.end_command_buffer(c).unwrap();
        }
    }
    pub(super) fn submit(&self, op: Op) {
        unsafe {
            let queue = self.d.get_device_queue(0, 0);
            self.d
                .queue_submit(
                    queue,
                    &[vk::SubmitInfo::default().command_buffers(&[self.cmds[op as usize]])],
                    self.fence,
                )
                .unwrap()
        }
    }
    pub(super) fn finish(&self) {
        unsafe {
            self.d
                .wait_for_fences(&[self.fence], true, 5_000_000_000)
                .unwrap();
            self.d.reset_fences(&[self.fence]).unwrap()
        }
    }
}
impl Drop for Commands<'_> {
    fn drop(&mut self) {
        unsafe {
            let d = self.d;
            d.destroy_command_pool(self.pool, None);
            d.destroy_fence(self.fence, None);
            d.destroy_query_pool(self.queries, None);
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_pool(self.descriptors, None);
            d.destroy_descriptor_set_layout(self.schema, None);
        }
    }
}
