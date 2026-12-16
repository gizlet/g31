use super::*;

pub(super) struct Runner<'a> {
    d: &'a ash::Device,
    schema: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    descriptors: vk::DescriptorPool,
    set: vk::DescriptorSet,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    pipeline: vk::Pipeline,
    pub output: Storage<'a>,
    shift: u32,
}
impl<'a> Runner<'a> {
    pub fn new(target: Target<'a>, input: Input, bytes: u64) -> Self {
        Self::with_shift(target, input, bytes, 0)
    }
    pub fn with_shift(target: Target<'a>, input: Input, bytes: u64, shift: u32) -> Self {
        Self::bindings(target, input, bytes, shift, false)
    }
    pub fn bindings(target: Target<'a>, input: Input, bytes: u64, shift: u32, late: bool) -> Self {
        let push = if let Input::Push(n) = input { n } else { 0 };
        Self::configured(target, input, bytes, shift, late, push)
    }
    pub fn configured(
        target: Target<'a>,
        input: Input,
        bytes: u64,
        shift: u32,
        late: bool,
        push: u32,
    ) -> Self {
        assert!(!late || input == Input::Buffer && shift == 0);
        let d = target.device;
        let offset = 68u64.next_multiple_of(target.storage_align) + u64::from(shift);
        let storage = if shift == 0 {
            Descriptor::STORAGE_BUFFER
        } else {
            Descriptor::STORAGE_BUFFER_DYNAMIC
        };
        let output = Storage::new(d, target.coherent, offset, bytes, Usage::STORAGE_BUFFER);
        let binding = |id, ty, n| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(id)
                .descriptor_type(ty)
                .descriptor_count(n)
                .stage_flags(Stages::COMPUTE)
        };
        let size = |ty, n| vk::DescriptorPoolSize::default().ty(ty).descriptor_count(n);
        let mut bindings = vec![binding(0, storage, 1)];
        let mut sizes = vec![size(storage, 1)];
        if let Some((ty, n)) = input.binding() {
            if input == Input::Inline {
                // Preserve binding numbers without sparse inline gaps on
                // older Lavapipe. These entries allocate zero descriptors.
                bindings.extend([1, 2].map(|i| binding(i, Descriptor::UNIFORM_BUFFER, 0)));
            }
            bindings.push(binding(3, ty, n));
            sizes.push(size(ty, n));
        }
        // SAFETY: the fixture owns all handles until the last fence retires.
        unsafe {
            let flags = [vk::DescriptorBindingFlags::UPDATE_AFTER_BIND; 2];
            let mut extra =
                vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
            let schema = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
            let schema = if late {
                schema
                    .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
                    .push_next(&mut extra)
            } else {
                schema
            };
            let schema = d.create_descriptor_set_layout(&schema, None).unwrap();
            let mut inline = vk::DescriptorPoolInlineUniformBlockCreateInfo::default()
                .max_inline_uniform_block_bindings(1);
            let desc = vk::DescriptorPoolCreateInfo::default()
                .pool_sizes(&sizes)
                .max_sets(1);
            let desc = if late {
                desc.flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
            } else {
                desc
            };
            let desc = if input == Input::Inline {
                desc.push_next(&mut inline)
            } else {
                desc
            };
            let descriptors = d.create_descriptor_pool(&desc, None).unwrap();
            let layouts = [schema];
            let set = d
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(descriptors)
                        .set_layouts(&layouts),
                )
                .unwrap()[0];
            let range;
            let layout = vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts);
            let layout = if push != 0 {
                range = [vk::PushConstantRange::default()
                    .size(push)
                    .stage_flags(Stages::COMPUTE)];
                layout.push_constant_ranges(&range)
            } else {
                layout
            };
            let layout = d.create_pipeline_layout(&layout, None).unwrap();
            let pool = d
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .unwrap();
            let cmd = d
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .command_buffer_count(1),
                )
                .unwrap()[0];
            let fence = d.create_fence(&Default::default(), None).unwrap();
            let runner = Self {
                d,
                schema,
                layout,
                descriptors,
                set,
                pool,
                cmd,
                fence,
                pipeline: vk::Pipeline::null(),
                output,
                shift,
            };
            runner.storage_range(bytes);
            runner
        }
    }

    pub fn storage_range(&self, bytes: u64) {
        let ty = if self.shift == 0 {
            Descriptor::STORAGE_BUFFER
        } else {
            Descriptor::STORAGE_BUFFER_DYNAMIC
        };
        let view = [vk::DescriptorBufferInfo::default()
            .buffer(self.output.buffer)
            .offset(self.output.offset - u64::from(self.shift))
            .range(bytes)];
        unsafe {
            self.d.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(self.set)
                    .descriptor_type(ty)
                    .buffer_info(&view)],
                &[],
            );
        }
    }
    pub fn uniform(&self, input: Input, buffer: vk::Buffer, offset: u64) {
        self.uniform_range(input, buffer, offset, 128);
    }
    pub fn uniform_range(&self, input: Input, buffer: vk::Buffer, offset: u64, bytes: u64) {
        let view = [vk::DescriptorBufferInfo::default()
            .buffer(buffer)
            .offset(offset)
            .range(bytes)];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.set)
            .dst_binding(3)
            .descriptor_type(input.binding().unwrap().0)
            .buffer_info(&view);
        unsafe { self.d.update_descriptor_sets(&[write], &[]) };
    }
    pub fn inline(&self, at: u32, data: &[u8]) {
        let mut block = vk::WriteDescriptorSetInlineUniformBlock::default().data(data);
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.set)
            .dst_binding(3)
            .dst_array_element(at)
            .descriptor_type(Descriptor::INLINE_UNIFORM_BLOCK)
            .descriptor_count(data.len() as u32)
            .push_next(&mut block);
        unsafe { self.d.update_descriptor_sets(&[write], &[]) };
    }
    pub fn compile(&mut self, code: &[u8], local: Option<u32>) {
        self.compile_flags(code, local, vk::PipelineShaderStageCreateFlags::empty());
    }
    pub fn compile_flags(
        &mut self,
        code: &[u8],
        local: Option<u32>,
        flags: vk::PipelineShaderStageCreateFlags,
    ) {
        self.specialize(code, local.map(|v| (5, v)), flags);
    }
    pub fn specialize(
        &mut self,
        code: &[u8],
        specialization: Option<(u32, u32)>,
        flags: vk::PipelineShaderStageCreateFlags,
    ) {
        let words: Vec<_> = code
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect();
        let (id, value) = specialization.unwrap_or_default();
        let data = value.to_ne_bytes();
        let entries = [vk::SpecializationMapEntry::default()
            .constant_id(id)
            .size(4)];
        let spec = vk::SpecializationInfo::default()
            .map_entries(&entries)
            .data(&data);
        unsafe {
            let module = self
                .d
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                .unwrap();
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(Stages::COMPUTE)
                .flags(flags)
                .module(module)
                .name(c"main");
            let stage = if specialization.is_some() {
                stage.specialization_info(&spec)
            } else {
                stage
            };
            let create = vk::ComputePipelineCreateInfo::default()
                .layout(self.layout)
                .stage(stage);
            let result =
                self.d
                    .create_compute_pipelines(vk::PipelineCache::null(), &[create], None);
            self.d.destroy_shader_module(module, None);
            let next = result.unwrap_or_else(|(_, e)| {
                panic!(
                    "shader {} bytes, specialization={specialization:?} failed with {e:?}",
                    code.len()
                )
            })[0];
            self.d.destroy_pipeline(self.pipeline, None);
            self.pipeline = next;
        }
    }
    pub fn record(&self, groups: u32, offsets: &[u32], push: &[u32]) {
        self.dispatch(groups, offsets, push, None);
    }
    pub fn dispatch(
        &self,
        groups: u32,
        offsets: &[u32],
        push: &[u32],
        indirect: Option<&Storage<'_>>,
    ) {
        let (d, cmd) = (self.d, self.cmd);
        let point = vk::PipelineBindPoint::COMPUTE;
        unsafe {
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .unwrap();
            d.begin_command_buffer(cmd, &Default::default()).unwrap();
            d.cmd_bind_descriptor_sets(cmd, point, self.layout, 0, &[self.set], offsets);
            d.cmd_bind_pipeline(cmd, point, self.pipeline);
            if !push.is_empty() {
                let mut bytes: Vec<_> = push.iter().flat_map(|w| w.to_ne_bytes()).collect();
                d.cmd_push_constants(cmd, self.layout, Stages::COMPUTE, 0, &bytes);
                bytes.fill(0xcc);
                std::hint::black_box(bytes);
            }
            if let Some(buffer) = indirect {
                d.cmd_dispatch_indirect(cmd, buffer.buffer, buffer.offset);
            } else {
                d.cmd_dispatch(cmd, groups, 1, 1);
            }
            let visible = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)];
            d.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &visible,
                &[],
                &[],
            );
            d.end_command_buffer(cmd).unwrap();
        }
    }
    pub fn submit(&self) {
        self.submit_with(&[]);
    }
    pub fn submit_with(&self, initial: &[[u32; 4]]) {
        self.output.initialize(initial);
        let d = self.d;
        unsafe {
            let queue = d.get_device_queue(0, 0);
            let cmds = [self.cmd];
            d.queue_submit(
                queue,
                &[vk::SubmitInfo::default().command_buffers(&cmds)],
                self.fence,
            )
            .unwrap();
            d.wait_for_fences(&[self.fence], true, 5_000_000_000)
                .unwrap();
            d.reset_fences(&[self.fence]).unwrap();
        }
    }
}
impl Drop for Runner<'_> {
    fn drop(&mut self) {
        unsafe {
            self.d.destroy_fence(self.fence, None);
            self.d.destroy_command_pool(self.pool, None);
            self.d.destroy_pipeline(self.pipeline, None);
            self.d.destroy_pipeline_layout(self.layout, None);
            self.d.destroy_descriptor_pool(self.descriptors, None);
            self.d.destroy_descriptor_set_layout(self.schema, None);
        }
    }
}
