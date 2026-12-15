//! Run the actual SPIR-V module on the explicit software reference ICD.
//! This is an independent answer for the workload, never board evidence.
use super::draw::reference::reference;
use ash::vk;
use std::ops::Range;

const LOCAL: u32 = 7;
const GUARD: u32 = 0x6b3a_2715;
const CASES: [(u32, [u32; 2]); 3] = [
    (1, [3, u32::MAX - 4]),
    (19, [0xffff_fffb, 13]),
    (4093, [0x83a7_1bd3, 0xffff_fff1]),
];

fn check(
    words: &[u32],
    output: Range<usize>,
    [factor, bias]: [u32; 2],
) -> Result<(), (usize, u32, u32)> {
    assert!(output.start > 0 && !output.is_empty() && output.end < words.len());
    for (i, &got) in words.iter().enumerate() {
        let want = if output.contains(&i) {
            let x = u32::try_from(i - output.start).unwrap();
            x.wrapping_mul(factor).wrapping_add(bias)
        } else {
            GUARD
        };
        if got != want {
            return Err((i, got, want));
        }
    }
    Ok(())
}

#[test]
fn detects_mutations_before_inside_and_after_the_store_range() {
    let words = [GUARD, 0xffff_fffb, 0xffff_fffe, 1, 4, 7, 10, 13, GUARD];
    let verify = |data: &[u32]| check(data, 1..8, CASES[0].1);
    assert_eq!(verify(&words), Ok(()));
    for index in 0..words.len() {
        let mut corrupt = words;
        corrupt[index] ^= 0x8000_0000;
        assert_eq!(verify(&corrupt), Err((index, corrupt[index], words[index])));
    }
    // No valid lane may be indistinguishable from an untouched word.
    for (groups, [factor, bias]) in CASES {
        for x in 0..groups * LOCAL {
            assert_ne!(x.wrapping_mul(factor).wrapping_add(bias), GUARD);
        }
    }
}

fn run(device: &ash::Device, coherent: u32, alignment: u64, groups: u32, push: [u32; 2]) {
    dispatch(device, coherent, alignment, groups, push, None);
}
pub(super) fn specialized(
    d: &ash::Device,
    coherent: u32,
    alignment: u64,
    local: u32,
    recorder: bool,
) {
    dispatch(
        d,
        coherent,
        alignment,
        super::promotion::GROUPS,
        super::promotion::PARAMS,
        Some((local, recorder)),
    );
}
fn dispatch(
    device: &ash::Device,
    coherent: u32,
    alignment: u64,
    groups: u32,
    push: [u32; 2],
    special: Option<(u32, bool)>,
) {
    let (local, recorder) = special.unwrap_or((LOCAL, false));
    let count = u64::from(groups) * u64::from(local);
    let range = count * 4;
    // Exercise both nonzero vkBindBufferMemory and descriptor offsets.
    // The middle case additionally has an independently aligned dynamic offset.
    let offset = 64u64.next_multiple_of(alignment);
    let dynamic = groups == 19;
    let extra = if dynamic { 2 * offset } else { 0 };
    let size = offset + extra + range + 17 * 4;
    let ty = if dynamic {
        vk::DescriptorType::STORAGE_BUFFER_DYNAMIC
    } else {
        vk::DescriptorType::STORAGE_BUFFER
    };
    let stage = vk::ShaderStageFlags::COMPUTE;
    let point = vk::PipelineBindPoint::COMPUTE;
    // SAFETY: all host slices are retained through their calls. The
    // allocation is coherent and host accesses bracket the queue submission.
    // The fence retires all referenced Vulkan objects before destruction.
    unsafe {
        let d = device;
        let buffer = d
            .create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(vk::BufferUsageFlags::STORAGE_BUFFER),
                None,
            )
            .unwrap();
        let req = d.get_buffer_memory_requirements(buffer);
        let base = 256u64.next_multiple_of(req.alignment);
        let total = base.checked_add(req.size).unwrap();
        let choices = coherent & req.memory_type_bits;
        assert_ne!(choices, 0);
        let allocation = vk::MemoryAllocateInfo::default()
            .allocation_size(total)
            .memory_type_index(choices.trailing_zeros());
        let memory = d.allocate_memory(&allocation, None).unwrap();
        d.bind_buffer_memory(buffer, memory, base).unwrap();
        let mapped = d
            .map_memory(memory, 0, total, vk::MemoryMapFlags::empty())
            .unwrap()
            .cast::<u32>();
        // Include all words before the binding and the buffer's suffix,
        // leaving any implementation-defined allocation padding alone.
        let words = usize::try_from((base + size) / 4).unwrap();
        let first = usize::try_from((base + offset + extra) / 4).unwrap();
        let end = first + usize::try_from(count).unwrap();
        for i in 0..words {
            mapped.add(i).write(GUARD);
        }

        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(ty)
            .descriptor_count(1)
            .stage_flags(stage)];
        let schema = d
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
            .unwrap();
        let schemas = [schema];
        let constants = [vk::PushConstantRange::default().stage_flags(stage).size(8)];
        let layout = d
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&schemas)
                    .push_constant_ranges(&constants),
                None,
            )
            .unwrap();
        let spv: &[u8] = if special.is_some() {
            include_bytes!("../../../../compiler/tests/shaders/local-size-id.spv")
        } else {
            include_bytes!("../../../../compiler/tests/shaders/indexed-vk.spv")
        };
        let (chunks, rest) = spv.as_chunks::<4>();
        assert!(rest.is_empty());
        let code: Vec<_> = chunks.iter().copied().map(u32::from_le_bytes).collect();
        assert_eq!(
            code[1],
            if special.is_some() {
                0x0001_0600
            } else {
                0x0001_0300
            }
        );
        let module = d
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)
            .unwrap();
        let shader = vk::PipelineShaderStageCreateInfo::default()
            .module(module)
            .stage(stage)
            .name(c"main");
        let pipeline = if special.is_some() {
            let value = local.to_ne_bytes();
            let entries = [vk::SpecializationMapEntry::default().constant_id(5).size(4)];
            let spec = vk::SpecializationInfo::default()
                .map_entries(&entries)
                .data(&value);
            let shader = shader.specialization_info(&spec);
            super::promotion::round_trip(d, recorder, |cache, flags, report| {
                let mut out = vk::PipelineCreationFeedbackCreateInfo::default()
                    .pipeline_creation_feedback(report);
                let pipe = vk::ComputePipelineCreateInfo::default()
                    .stage(shader)
                    .layout(layout)
                    .flags(flags)
                    .push_next(&mut out);
                d.create_compute_pipelines(cache, &[pipe], None)
            })
        } else {
            d.create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default()
                    .stage(shader)
                    .layout(layout)],
                None,
            )
            .unwrap()[0]
        };
        d.destroy_shader_module(module, None);
        let layout = if special.is_some() {
            // The pipeline retains its layout definition. Bind with a
            // new, identically defined layout after releasing the original.
            d.destroy_pipeline_layout(layout, None);
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&schemas)
                    .push_constant_ranges(&constants),
                None,
            )
            .unwrap()
        } else {
            layout
        };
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
                    .set_layouts(&schemas),
            )
            .unwrap();
        let storage = [vk::DescriptorBufferInfo::default()
            .buffer(buffer)
            .offset(offset)
            .range(range)];
        let writes = [vk::WriteDescriptorSet::default()
            .dst_set(sets[0])
            .dst_binding(0)
            .descriptor_type(ty)
            .buffer_info(&storage)];
        d.update_descriptor_sets(&writes, &[]);
        let commands = d
            .create_command_pool(&vk::CommandPoolCreateInfo::default(), None)
            .unwrap();
        let cmd = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(commands)
                    .command_buffer_count(1),
            )
            .unwrap()[0];
        d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
            .unwrap();
        d.cmd_bind_pipeline(cmd, point, pipeline);
        let offsets = dynamic.then(|| u32::try_from(extra).unwrap());
        d.cmd_bind_descriptor_sets(cmd, point, layout, 0, &sets, offsets.as_slice());
        let params = push.map(u32::to_ne_bytes);
        d.cmd_push_constants(cmd, layout, stage, 0, params.as_flattened());
        d.cmd_dispatch(cmd, groups, 1, 1);
        let barrier = vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(buffer)
            .size(size);
        d.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[],
            &[barrier],
            &[],
        );
        d.end_command_buffer(cmd).unwrap();
        let fence = d
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .unwrap();
        d.queue_submit(
            d.get_device_queue(0, 0),
            &[vk::SubmitInfo::default().command_buffers(&[cmd])],
            fence,
        )
        .unwrap();
        d.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
        let result = if recorder {
            Ok(())
        } else {
            check(std::slice::from_raw_parts(mapped, words), first..end, push)
        };
        d.unmap_memory(memory);
        d.destroy_fence(fence, None);
        d.destroy_command_pool(commands, None);
        d.destroy_pipeline(pipeline, None);
        d.destroy_pipeline_layout(layout, None);
        d.destroy_descriptor_pool(pool, None);
        d.destroy_descriptor_set_layout(schema, None);
        d.destroy_buffer(buffer, None);
        d.free_memory(memory, None);
        if let Err((i, got, want)) = result {
            panic!(
                "groups={groups} output={first}..{end} word {i}: got {got:#010x}, expected {want:#010x}"
            );
        }
    }
}

#[test]
#[ignore = "requires explicit Lavapipe ICD and Khronos validation layer, never a board"]
fn software_indexed_reference() {
    reference(
        "device::tests::indexed::software_indexed_reference",
        &[],
        |_, instance, p, name| {
            // SAFETY: the reference harness owns the physical device and
            // instance until all queues and this device have been destroyed.
            unsafe {
                let families = instance.get_physical_device_queue_family_properties(p);
                assert!(families[0].queue_flags.contains(vk::QueueFlags::COMPUTE));
                let limits = instance.get_physical_device_properties(p).limits;
                let heaps = instance.get_physical_device_memory_properties(p);
                let flags =
                    vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_VISIBLE;
                let coherent = heaps.memory_types[..heaps.memory_type_count as usize]
                    .iter()
                    .enumerate()
                    .filter(|(_, ty)| ty.property_flags.contains(flags))
                    .fold(0u32, |mask, (i, _)| mask | (1 << i));
                let queues = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.])];
                let create = vk::DeviceCreateInfo::default().queue_create_infos(&queues);
                let d = instance.create_device(p, &create, None).unwrap();
                for (groups, push) in CASES {
                    run(
                        &d,
                        coherent,
                        limits.min_storage_buffer_offset_alignment,
                        groups,
                        push,
                    );
                    eprintln!(
                        "software reference {name}, groups={groups} local=7 indexed dispatch and guards verified"
                    );
                }
                d.destroy_device(None);
            }
        },
    );
}
