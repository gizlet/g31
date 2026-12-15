//! A single real queue and a single fence for transfer -> VK-04 -> transfer.
//! The host-only test exercises the reference bytes, without creating an ICD
//! device, mapping a BO or substituting any command callbacks.

const ALLOCATION: usize = 1792;
const SIZE: usize = 1536;
const WORK: usize = 32;
const RESULT: usize = 80;
const FILL: usize = 32;
const FILL_BYTES: usize = 516; // two full groups of words and one last word
const PATTERN: u32 = 0x3412_2896;
const UPDATE: usize = 96;
const UPDATE_BYTES: usize = 260;
const WORD: usize = 188;
const UNALIGNED: usize = 13;
const COPIED: usize = 519;
const ALIGNED: usize = 768;
const LAST: usize = SIZE - 3;
const PUSH: [u32; 3] = [91, 37, 12];
const BIAS: u32 = 13;

fn payload() -> [u8; UPDATE_BYTES] {
    std::array::from_fn(|i| (i * 73 + 29) as u8)
}

// Derive each byte directly from the final source interval. Do not depend
// on the ICD's recording, job split, or queue implementation.
fn reference() -> [[u8; ALLOCATION]; 2] {
    let mad = PUSH[0]
        .wrapping_mul(PUSH[1])
        .wrapping_add(PUSH[2])
        .wrapping_sub(BIAS);
    let bytes = payload();
    let work = |i| {
        if (WORD..WORD + 4).contains(&i) {
            mad.to_le_bytes()[i - WORD]
        } else if (UPDATE..UPDATE + UPDATE_BYTES).contains(&i) {
            bytes[i - UPDATE]
        } else if (FILL..FILL + FILL_BYTES).contains(&i) {
            PATTERN.to_le_bytes()[(i - FILL) % 4]
        } else {
            0xa5
        }
    };
    let mut images = [[0xa5; ALLOCATION], [0xc3; ALLOCATION]];
    for i in 0..SIZE {
        images[0][WORK + i] = work(i);
        images[1][RESULT + i] = if (UNALIGNED..UNALIGNED + COPIED).contains(&i) {
            work(FILL - 1 + i - UNALIGNED)
        } else if (ALIGNED..ALIGNED + UPDATE_BYTES).contains(&i) {
            work(UPDATE + i - ALIGNED)
        } else if i >= LAST {
            work(WORD + i - LAST)
        } else {
            0xc3
        };
    }
    images
}

#[test]
fn transfer_reference_checks_each_boundary_and_little_endian_mad() {
    let [a, b] = reference();
    let source = &a[WORK..];
    let target = &b[RESULT..];
    assert!(a[..WORK].iter().chain(&source[SIZE..]).all(|&v| v == 0xa5));
    assert!(
        b[..RESULT]
            .iter()
            .chain(&target[SIZE..])
            .all(|&v| v == 0xc3)
    );
    assert_eq!(&source[31..37], &[0xa5, 0x96, 0x28, 0x12, 0x34, 0x96]);
    assert_eq!(&source[95..98], &[0x34, 29, 102]);
    assert_eq!(&source[355..357], &[248, 0x96]);
    assert_eq!(&source[544..549], &[0x96, 0x28, 0x12, 0x34, 0xa5]);
    assert_eq!(&source[188..192], &[0x26, 0x0d, 0, 0]);
    assert_eq!(&target[12..15], &[0xc3, 0xa5, 0x96]);
    assert_eq!(&target[529..533], &[0x34, 0xa5, 0xa5, 0xc3]);
    assert_eq!(&target[170..174], &source[188..192]);
    assert_eq!(&target[860..864], &source[188..192]);
    assert_eq!(&target[768..1028], &source[96..356]);
    assert_eq!((target[767], target[1028]), (0xc3, 0xc3));
    assert_eq!(&target[1532..1537], &[0xc3, 0x26, 0x0d, 0, 0xc3]);
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
#[test]
#[ignore = "submits real GPU work, requires G31_DIAGNOSTIC=1 and G31_RENDER_NODE"]
fn hardware_transfer_compute_readback() {
    use ash::vk::{self, AccessFlags as Access, Handle, PipelineStageFlags as Stages};
    use std::{ffi::OsStr, ptr};
    assert_eq!(
        std::env::var_os("G31_DIAGNOSTIC").as_deref(),
        Some(OsStr::new("1"))
    );
    assert!(std::env::var_os("G31_RENDER_NODE").is_some_and(|path| !path.is_empty()));
    let physical = crate::physical::diagnostic().expect("explicit, core-validated Mali-G31 node");
    assert_ne!(
        physical.render.api.header.features & g31_abi::BUFFER_TRANSFER,
        0
    );
    let handle = vk::PhysicalDevice::from_raw(ptr::from_ref(&physical).expose_provenance() as u64);
    let priorities = [1.0];
    let queues = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(0)
        .queue_priorities(&priorities)];
    let info = vk::DeviceCreateInfo::default().queue_create_infos(&queues);
    let mut device = vk::Device::null();
    // SAFETY: physical stays live until device destruction. All PFNs are
    // resolved from the ICD's real device table. No host fixture is enabled.
    let (work, result) = unsafe {
        let create: vk::PFN_vkCreateDevice = super::super::open;
        let resolve: vk::PFN_vkGetDeviceProcAddr = super::super::proc_addr;
        assert_eq!(
            create(handle, &info, ptr::null(), &mut device),
            vk::Result::SUCCESS
        );
        let d = ash::Device::load_with(
            |name| resolve(device, name.as_ptr()).map_or(ptr::null(), |p| p as *const _),
            device,
        );
        let queue = d.get_device_queue(0, 0);
        assert_ne!(queue, vk::Queue::null());
        let usage = vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::STORAGE_BUFFER;
        let buffer = vk::BufferCreateInfo::default()
            .size(SIZE as u64)
            .usage(usage);
        // Memory type zero is HOST_VISIBLE | HOST_COHERENT. Initialize
        // both complete allocations, including bytes outside VkBuffer.
        let allocate = |offset: usize, sentinel: u8| {
            let b = d.create_buffer(&buffer, None).unwrap();
            let req = d.get_buffer_memory_requirements(b);
            assert!(req.memory_type_bits & 1 != 0 && (offset as u64).is_multiple_of(req.alignment));
            assert!(req.size + offset as u64 <= ALLOCATION as u64);
            let alloc = vk::MemoryAllocateInfo::default()
                .allocation_size(ALLOCATION as u64)
                .memory_type_index(0);
            let m = d.allocate_memory(&alloc, None).unwrap();
            d.bind_buffer_memory(b, m, offset as u64).unwrap();
            let mapped = d
                .map_memory(m, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                .unwrap();
            mapped.cast::<u8>().write_bytes(sentinel, ALLOCATION);
            d.unmap_memory(m);
            (b, m)
        };
        let (a, ma) = allocate(WORK, 0xa5);
        let (b, mb) = allocate(RESULT, 0xc3);

        let storage = vk::DescriptorType::STORAGE_BUFFER;
        let compute = vk::ShaderStageFlags::COMPUTE;
        let bind = vk::PipelineBindPoint::COMPUTE;
        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_count(1)
            .descriptor_type(storage)
            .stage_flags(compute)];
        let schema = d
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
            .unwrap();
        let ranges = [vk::PushConstantRange::default()
            .stage_flags(compute)
            .size(12)];
        let layout = d
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[schema])
                    .push_constant_ranges(&ranges),
                None,
            )
            .unwrap();
        let pools = [vk::DescriptorPoolSize {
            ty: storage,
            descriptor_count: 1,
        }];
        let descriptors = d
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&pools),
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
        let view = [vk::DescriptorBufferInfo {
            buffer: a,
            offset: WORD as u64,
            range: 4,
        }];
        d.update_descriptor_sets(
            &[vk::WriteDescriptorSet::default()
                .dst_set(set)
                .descriptor_type(storage)
                .buffer_info(&view)],
            &[],
        );
        let spirv = include_bytes!("../../../../compiler/tests/shaders/mad.spv")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect::<Vec<_>>();
        let shader = d
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spirv), None)
            .unwrap();
        let map = [vk::SpecializationMapEntry {
            constant_id: 3,
            offset: 0,
            size: 4,
        }];
        let bias = BIAS.to_le_bytes();
        let spec = vk::SpecializationInfo::default()
            .map_entries(&map)
            .data(&bias);
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(compute)
            .module(shader)
            .name(c"main")
            .specialization_info(&spec);
        let pipeline = d
            .create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default()
                    .stage(stage)
                    .layout(layout)],
                None,
            )
            .unwrap()[0];
        d.destroy_shader_module(shader, None);

        let pool = d
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(0),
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
        d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
            .unwrap();
        let barrier = |src, dst, from, to| {
            let m = vk::MemoryBarrier::default()
                .src_access_mask(from)
                .dst_access_mask(to);
            d.cmd_pipeline_barrier(cmd, src, dst, vk::DependencyFlags::empty(), &[m], &[], &[]);
        };
        let t = Stages::TRANSFER;
        let c = Stages::COMPUTE_SHADER;
        let writes = Access::TRANSFER_WRITE;
        barrier(Stages::HOST, t, Access::HOST_WRITE, writes);
        d.cmd_fill_buffer(cmd, a, FILL as u64, FILL_BYTES as u64, PATTERN);
        barrier(t, t, writes, writes);
        let mut update = payload();
        d.cmd_update_buffer(cmd, a, UPDATE as u64, &update);
        update.fill(0); // the driver must already own the inline snapshot
        barrier(t, c, writes, Access::SHADER_WRITE);
        d.cmd_bind_pipeline(cmd, bind, pipeline);
        d.cmd_bind_descriptor_sets(cmd, bind, layout, 0, &[set], &[]);
        d.cmd_push_constants(
            cmd,
            layout,
            compute,
            0,
            PUSH.map(u32::to_le_bytes).as_flattened(),
        );
        d.cmd_dispatch(cmd, 1, 1, 1);
        barrier(
            c | t,
            t,
            Access::SHADER_WRITE | writes,
            Access::TRANSFER_READ,
        );
        d.cmd_copy_buffer(
            cmd,
            a,
            b,
            &[
                vk::BufferCopy {
                    src_offset: (FILL - 1) as u64,
                    dst_offset: UNALIGNED as u64,
                    size: COPIED as u64,
                },
                vk::BufferCopy {
                    src_offset: UPDATE as u64,
                    dst_offset: ALIGNED as u64,
                    size: UPDATE_BYTES as u64,
                },
            ],
        );
        barrier(t, t, writes, Access::TRANSFER_READ);
        d.cmd_copy_buffer(
            cmd,
            b,
            b,
            &[vk::BufferCopy {
                src_offset: (UNALIGNED + WORD - (FILL - 1)) as u64,
                dst_offset: LAST as u64,
                size: 3,
            }],
        );
        barrier(
            c | t,
            Stages::HOST,
            Access::SHADER_WRITE | writes,
            Access::HOST_READ,
        );
        d.end_command_buffer(cmd).unwrap();
        let fence = d
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .unwrap();
        d.queue_submit(
            queue,
            &[vk::SubmitInfo::default().command_buffers(&[cmd])],
            fence,
        )
        .unwrap();
        d.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
        assert!(d.get_fence_status(fence).unwrap());
        let read = |memory| {
            let mapped = d
                .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                .unwrap();
            let bytes = mapped.cast::<[u8; ALLOCATION]>().read();
            d.unmap_memory(memory);
            bytes
        };
        let results = (read(ma), read(mb));
        d.destroy_fence(fence, None);
        d.destroy_command_pool(pool, None);
        d.destroy_pipeline(pipeline, None);
        d.destroy_descriptor_pool(descriptors, None);
        d.destroy_pipeline_layout(layout, None);
        d.destroy_descriptor_set_layout(schema, None);
        for (buffer, memory) in [(a, ma), (b, mb)] {
            d.destroy_buffer(buffer, None);
            d.free_memory(memory, None);
        }
        d.destroy_device(None);
        results
    };
    for (i, (actual, expected)) in [work, result].iter().zip(reference()).enumerate() {
        for (offset, (&byte, want)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(byte, want, "GPU buffer {i} at allocation byte {offset}");
        }
    }
}
