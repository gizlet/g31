use super::*;

fn pipeline(d: &ash::Device, layout: vk::PipelineLayout, case: Case) -> vk::Pipeline {
    let code: Vec<_> = case
        .code
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    let (id, value) = case.spec.unwrap_or_default();
    // Reuse a map that also has an unrelated one-byte entry. Only the
    // reflected specialization may change the shader or cache identity.
    let entries = [
        vk::SpecializationMapEntry::default()
            .constant_id(71)
            .offset(4)
            .size(1),
        vk::SpecializationMapEntry::default()
            .constant_id(id)
            .size(4),
    ];
    let mut data = [0x5a; 5];
    data[..4].copy_from_slice(&value.to_ne_bytes());
    let spec = vk::SpecializationInfo::default()
        .map_entries(&entries[..1 + usize::from(case.spec.is_some())])
        .data(&data);
    unsafe {
        let module = d
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)
            .unwrap();
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .module(module)
            .stage(Stage::COMPUTE)
            .name(c"main")
            .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
            .specialization_info(&spec);
        let result = d.create_compute_pipelines(
            vk::PipelineCache::null(),
            &[vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(layout)],
            None,
        );
        d.destroy_shader_module(module, None);
        result.unwrap_or_else(|(_, e)| {
            panic!(
                "ballot module length={} spec={:?} requires={:#x} error={e:?}",
                case.code.len(),
                case.spec,
                case.requires
            )
        })[0]
    }
}

/// One descriptor set, pipeline and output buffer per shader. Change the
/// broadcast ID and the predicate without recompiling the shader.
fn execute(
    d: &ash::Device,
    case: Case,
    coherent: u32,
    align: u64,
    width: u32,
    recorder: bool,
) -> usize {
    let inputs = case.inputs(width);
    let ty = vk::DescriptorType::STORAGE_BUFFER;
    let point = vk::PipelineBindPoint::COMPUTE;
    let offset = 68u64.next_multiple_of(align);
    let storage = Storage::new(d, coherent, offset, case.bytes(), Usage::STORAGE_BUFFER);
    // SAFETY: the pipeline owns its code after module destruction. Each
    // use waits for retirement before reinitializing the storage or cmd.
    unsafe {
        let binding = [vk::DescriptorSetLayoutBinding::default()
            .descriptor_type(ty)
            .descriptor_count(1)
            .stage_flags(Stage::COMPUTE)];
        let schema = d
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding),
                None,
            )
            .unwrap();
        let sizes = [vk::DescriptorPoolSize::default().ty(ty).descriptor_count(1)];
        let pool = d
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&sizes),
                None,
            )
            .unwrap();
        let sets = d
            .allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&[schema]),
            )
            .unwrap();
        let descriptor = [vk::DescriptorBufferInfo::default()
            .buffer(storage.buffer)
            .offset(offset)
            .range(case.bytes())];
        d.update_descriptor_sets(
            &[vk::WriteDescriptorSet::default()
                .dst_set(sets[0])
                .descriptor_type(ty)
                .buffer_info(&descriptor)],
            &[],
        );
        let ranges = [vk::PushConstantRange::default()
            .stage_flags(Stage::COMPUTE)
            .offset(case.offset)
            .size(case.push_bytes() - case.offset)];
        let layout = d
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[schema])
                    .push_constant_ranges(&ranges),
                None,
            )
            .unwrap();
        let program = pipeline(d, layout, case);
        let commands = d
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
            .unwrap();
        let cmds = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(commands)
                    .command_buffer_count(1),
            )
            .unwrap();
        let cmd = cmds[0];
        let queue = d.get_device_queue(0, 0);
        let fence = d.create_fence(&Default::default(), None).unwrap();
        let dependency = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ)];
        for &(source, predicate) in &inputs {
            storage.initialize(&[]);
            d.begin_command_buffer(cmd, &Default::default()).unwrap();
            d.cmd_bind_pipeline(cmd, point, program);
            d.cmd_bind_descriptor_sets(cmd, point, layout, 0, &sets, &[]);
            let mut params = case.words(source, predicate);
            // A dead source must not be consulted by constant-ID shaders.
            if case.fixed.is_some() {
                params[0] = u32::MAX;
            }
            let mut data = params.map(u32::to_ne_bytes);
            for offset in (case.offset..case.push_bytes()).step_by(4).rev() {
                d.cmd_push_constants(
                    cmd,
                    layout,
                    Stage::COMPUTE,
                    offset,
                    &data[offset as usize / 4],
                );
            }
            data.fill([0xcc; 4]);
            std::hint::black_box(data);
            d.cmd_dispatch(cmd, case.groups(), 1, 1);
            d.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &dependency,
                &[],
                &[],
            );
            d.end_command_buffer(cmd).unwrap();
            d.queue_submit(
                queue,
                &[vk::SubmitInfo::default().command_buffers(&cmds)],
                fence,
            )
            .unwrap();
            d.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
            if !recorder {
                storage.inspect(|words| output::verify(words,case,width,source,predicate)
                    .unwrap_or_else(|e|panic!("width={width} local={} packed={} source={source} predicate={predicate:#x}: {e}",case.local,case.packed)));
            }
            d.reset_fences(&[fence]).unwrap();
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .unwrap();
        }
        d.destroy_fence(fence, None);
        d.destroy_command_pool(commands, None);
        d.destroy_pipeline(program, None);
        d.destroy_pipeline_layout(layout, None);
        d.destroy_descriptor_pool(pool, None);
        d.destroy_descriptor_set_layout(schema, None);
    }
    inputs.len()
}

pub(in crate::device::tests) fn exercise(
    d: &ash::Device,
    mode: Mode,
    width: u32,
    coherent: u32,
    align: u64,
    recorder: bool,
) -> usize {
    assert!(matches!(width, 4 | 8));
    cases(mode)
        .into_iter()
        .map(|case| execute(d, case, coherent, align, width, recorder))
        .sum()
}
