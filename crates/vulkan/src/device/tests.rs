//! Invoke the actual PFN signatures. This private recorder fixture has no
//! render device. The opt-in Linux loader test records dispatches without
//! executing a shader or writing an output word.
use super::*;
#[cfg(target_os = "linux")]
mod address;
#[cfg(target_os = "linux")]
mod address_reference;
#[cfg(target_os = "linux")]
mod ballots;
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
mod board;
#[cfg(target_os = "linux")]
mod compute_cases;
mod draw;
mod image_board;
#[cfg(target_os = "linux")]
mod indexed;
#[cfg(target_os = "linux")]
mod objects;
#[cfg(target_os = "linux")]
mod promotion;
#[cfg(target_os = "linux")]
mod requirements;
#[cfg(target_os = "linux")]
mod storage;
#[cfg(target_os = "linux")]
mod subgroups;
#[cfg(target_os = "linux")]
mod timestamp;
mod transfer_board;
#[cfg(target_os = "linux")]
mod uniform;
#[cfg(target_os = "linux")]
mod uniform_reference;
#[cfg(target_os = "linux")]
mod visibility;
mod workgroup;

thread_local! {
    static LOADER: std::cell::Cell<Option<vk::PFN_vkGetDeviceProcAddr>> = const {std::cell::Cell::new(None)};
}

fn host() -> vk::Device {
    let api = unsafe {
        g31_abi::resolve(
            g31_core::g31_get_api_v1,
            g31_abi::COMPUTE | g31_abi::COMPUTE_1D,
        )
    }
    .unwrap();
    let compute = unsafe { (api.compute)().as_ref() }.unwrap();
    let logical = Logical::new(queue::host_fixture(), compute, true, true);
    vk::Device::new_handle(
        logical,
        Allocator::default(),
        vk::SystemAllocationScope::DEVICE,
    )
    .unwrap()
}

// Recover the exact C signature from the private dispatch table. This also
// catches accidentally unregistered commands in release builds.
macro_rules! call {
    ($d:expr,$name:literal,$ty:ident $(,$arg:expr)* $(,)?) => {{
        let resolve=LOADER.get().unwrap_or(proc_addr);
        let p=resolve($d,$name.as_ptr()).expect(stringify!($ty));
        let f=std::mem::transmute::<unsafe extern "system" fn(),vk::$ty>(p);
        f($($arg),*)
    }};
}

#[test]
fn timeline_can_be_signaled_after_the_ffi_submit_returns() {
    let d = host();
    let null = ptr::null();
    unsafe {
        let mut queue = vk::Queue::null();
        call!(
            d,
            c"vkGetDeviceQueue",
            PFN_vkGetDeviceQueue,
            d,
            0,
            0,
            &mut queue
        );
        assert_ne!(queue, vk::Queue::null());
        let mut f = vk::Fence::null();
        assert_eq!(
            call!(
                d,
                c"vkCreateFence",
                PFN_vkCreateFence,
                d,
                &vk::FenceCreateInfo::default(),
                null,
                &mut f
            ),
            vk::Result::SUCCESS
        );
        let mut t =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let info = vk::SemaphoreCreateInfo::default().push_next(&mut t);
        let mut sem = vk::Semaphore::null();
        assert_eq!(
            call!(
                d,
                c"vkCreateSemaphore",
                PFN_vkCreateSemaphore,
                d,
                &info,
                null,
                &mut sem
            ),
            vk::Result::SUCCESS
        );
        let mut waits = [sem];
        let mut values = [u64::from(u32::MAX) + 1];
        let mut times = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&values);
        let submit = vk::SubmitInfo::default()
            .wait_semaphores(&waits)
            .wait_dst_stage_mask(&[vk::PipelineStageFlags::COMPUTE_SHADER])
            .push_next(&mut times);
        assert_eq!(
            call!(d, c"vkQueueSubmit", PFN_vkQueueSubmit, queue, 1, &submit, f),
            vk::Result::SUCCESS
        );
        waits.fill(vk::Semaphore::null());
        values.fill(0);
        assert_eq!(
            call!(d, c"vkWaitForFences", PFN_vkWaitForFences, d, 1, &f, 1, 0),
            vk::Result::TIMEOUT
        );
        let signal = vk::SemaphoreSignalInfo::default()
            .semaphore(sem)
            .value(1u64 << 32);
        assert_eq!(
            call!(d, c"vkSignalSemaphore", PFN_vkSignalSemaphore, d, &signal),
            vk::Result::SUCCESS
        );
        assert_eq!(
            call!(
                d,
                c"vkWaitForFences",
                PFN_vkWaitForFences,
                d,
                1,
                &f,
                1,
                3_000_000_000
            ),
            vk::Result::SUCCESS
        );
        let mut value = 0;
        assert_eq!(
            call!(
                d,
                c"vkGetSemaphoreCounterValue",
                PFN_vkGetSemaphoreCounterValue,
                d,
                sem,
                &mut value
            ),
            vk::Result::SUCCESS
        );
        assert_eq!(value, 1u64 << 32);
        assert_eq!(
            call!(d, c"vkResetFences", PFN_vkResetFences, d, 1, &f),
            vk::Result::SUCCESS
        );
        assert_eq!(
            call!(d, c"vkGetFenceStatus", PFN_vkGetFenceStatus, d, f),
            vk::Result::NOT_READY
        );
        assert_eq!(
            call!(
                d,
                c"vkQueueSubmit",
                PFN_vkQueueSubmit,
                queue,
                0,
                ptr::null(),
                f
            ),
            vk::Result::SUCCESS
        );
        assert_eq!(
            call!(d, c"vkDeviceWaitIdle", PFN_vkDeviceWaitIdle, d),
            vk::Result::SUCCESS
        );
        assert_eq!(
            call!(d, c"vkGetFenceStatus", PFN_vkGetFenceStatus, d, f),
            vk::Result::SUCCESS
        );
        call!(
            d,
            c"vkDestroySemaphore",
            PFN_vkDestroySemaphore,
            d,
            sem,
            null
        );
        call!(d, c"vkDestroyFence", PFN_vkDestroyFence, d, f, null);
        call!(d, c"vkDestroyDevice", PFN_vkDestroyDevice, d, null);
    }
}

#[test]
fn c_abi_compute_late_updates_and_dynamic_offsets() {
    for (dynamic, mode) in CASES {
        compute_case(host(), dynamic, false, mode, None);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Scalar,
    Direct,
    Indirect,
}
const CASES: [(bool, Mode); 6] = [
    (false, Mode::Scalar),
    (true, Mode::Scalar),
    (false, Mode::Direct),
    (true, Mode::Direct),
    (false, Mode::Indirect),
    (true, Mode::Indirect),
];

fn compute_case(d: vk::Device, dynamic: bool, hardware: bool, mode: Mode, bad_count: Option<u32>) {
    assert!(bad_count.is_none() || (!hardware && mode == Mode::Indirect && LOADER.get().is_some()));
    let indexed = mode != Mode::Scalar;
    let push_bytes = if indexed { 8 } else { 12 };
    let elements = if indexed { 3 * 7 } else { 1 };
    // Both commands are disjoint from the largest output [52,136).
    // Their contents are deliberately not valid during recording.
    let mut expected = [0x3cu8; 256];
    let submitting = hardware || LOADER.get().is_some();
    let alloc = ptr::null();
    let mut pipeline = vk::Pipeline::null();
    let mut layout = vk::PipelineLayout::null();
    let mut schema = vk::DescriptorSetLayout::null();
    let mut shader = vk::ShaderModule::null();
    let mut descriptor_pool = vk::DescriptorPool::null();
    let mut set = vk::DescriptorSet::null();
    let mut buffer = vk::Buffer::null();
    let memory = if submitting {
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(256)
            .memory_type_index(0);
        let mut handle = vk::DeviceMemory::null();
        unsafe {
            assert_eq!(
                call!(
                    d,
                    c"vkAllocateMemory",
                    PFN_vkAllocateMemory,
                    d,
                    &info,
                    alloc,
                    &mut handle
                ),
                vk::Result::SUCCESS
            );
            let mut p = ptr::null_mut();
            assert_eq!(
                call!(
                    d,
                    c"vkMapMemory",
                    PFN_vkMapMemory,
                    d,
                    handle,
                    0,
                    vk::WHOLE_SIZE,
                    vk::MemoryMapFlags::empty(),
                    &mut p
                ),
                vk::Result::SUCCESS
            );
            p.cast::<u8>().write_bytes(0x3c, 256);
            call!(d, c"vkUnmapMemory", PFN_vkUnmapMemory, d, handle);
        }
        handle
    } else {
        memory::fixture(256)
    };
    let mut pool = vk::CommandPool::null();
    let mut cmd = vk::CommandBuffer::null();
    let stage = vk::ShaderStageFlags::COMPUTE;
    let point = vk::PipelineBindPoint::COMPUTE;
    let ty = if dynamic {
        vk::DescriptorType::STORAGE_BUFFER_DYNAMIC
    } else {
        vk::DescriptorType::STORAGE_BUFFER
    };
    unsafe {
        let bytes: &[u8] = if indexed {
            include_bytes!("../../../compiler/tests/shaders/indexed-vk.spv")
        } else {
            include_bytes!("../../../compiler/tests/shaders/mad.spv")
        };
        let mut code = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| u32::from_le_bytes(*v))
            .collect::<Vec<_>>();
        let source = vk::ShaderModuleCreateInfo::default().code(&code);
        assert_eq!(
            call!(
                d,
                c"vkCreateShaderModule",
                PFN_vkCreateShaderModule,
                d,
                &source,
                alloc,
                &mut shader
            ),
            vk::Result::SUCCESS
        );
        code.fill(0);
        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .descriptor_type(ty)
            .descriptor_count(1)
            .stage_flags(stage)];
        let flags = [vk::DescriptorBindingFlags::UPDATE_AFTER_BIND];
        let mut update =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
        let mut create = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        if !dynamic {
            create = create
                .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
                .push_next(&mut update);
        }
        assert_eq!(
            call!(
                d,
                c"vkCreateDescriptorSetLayout",
                PFN_vkCreateDescriptorSetLayout,
                d,
                &create,
                alloc,
                &mut schema
            ),
            vk::Result::SUCCESS
        );
        let schemas = [schema];
        let range = [vk::PushConstantRange::default()
            .stage_flags(stage)
            .size(push_bytes)];
        let create = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&schemas)
            .push_constant_ranges(&range);
        assert_eq!(
            call!(
                d,
                c"vkCreatePipelineLayout",
                PFN_vkCreatePipelineLayout,
                d,
                &create,
                alloc,
                &mut layout
            ),
            vk::Result::SUCCESS
        );
        let data = [255, 13, 0, 0, 0];
        let spec_entries = [vk::SpecializationMapEntry {
            constant_id: 3,
            offset: 1,
            size: 4,
        }];
        let specs = vk::SpecializationInfo::default()
            .map_entries(&spec_entries)
            .data(&data);
        let mut compute = vk::PipelineShaderStageCreateInfo::default()
            .stage(stage)
            .name(c"main")
            .module(shader);
        if !indexed {
            compute = compute.specialization_info(&specs);
        }
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(compute)
            .layout(layout);
        assert_eq!(
            call!(
                d,
                c"vkCreateComputePipelines",
                PFN_vkCreateComputePipelines,
                d,
                vk::PipelineCache::null(),
                1,
                &info,
                alloc,
                &mut pipeline
            ),
            vk::Result::SUCCESS
        );
        call!(
            d,
            c"vkDestroyShaderModule",
            PFN_vkDestroyShaderModule,
            d,
            shader,
            alloc
        );
        let sizes = [vk::DescriptorPoolSize {
            ty,
            descriptor_count: 1,
        }];
        let create = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&sizes)
            .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND);
        assert_eq!(
            call!(
                d,
                c"vkCreateDescriptorPool",
                PFN_vkCreateDescriptorPool,
                d,
                &create,
                alloc,
                &mut descriptor_pool
            ),
            vk::Result::SUCCESS
        );
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(&schemas);
        assert_eq!(
            call!(
                d,
                c"vkAllocateDescriptorSets",
                PFN_vkAllocateDescriptorSets,
                d,
                &info,
                &mut set
            ),
            vk::Result::SUCCESS
        );
        let mut second = vk::DescriptorSet::null();
        assert_eq!(
            call!(
                d,
                c"vkAllocateDescriptorSets",
                PFN_vkAllocateDescriptorSets,
                d,
                &info,
                &mut second
            ),
            vk::Result::ERROR_OUT_OF_POOL_MEMORY
        );
        let mut usage = vk::BufferUsageFlags::STORAGE_BUFFER;
        if mode == Mode::Indirect {
            usage |= vk::BufferUsageFlags::INDIRECT_BUFFER;
        }
        let info = vk::BufferCreateInfo::default().size(128).usage(usage);
        assert_eq!(
            call!(
                d,
                c"vkCreateBuffer",
                PFN_vkCreateBuffer,
                d,
                &info,
                alloc,
                &mut buffer
            ),
            vk::Result::SUCCESS
        );
        if !submitting {
            assert_ne!(
                call!(
                    d,
                    c"vkBindBufferMemory",
                    PFN_vkBindBufferMemory,
                    d,
                    buffer,
                    memory,
                    132
                ),
                vk::Result::SUCCESS
            );
        }
        assert_eq!(
            call!(
                d,
                c"vkBindBufferMemory",
                PFN_vkBindBufferMemory,
                d,
                buffer,
                memory,
                32
            ),
            vk::Result::SUCCESS
        );
        let write = |offset| {
            let binding = [vk::DescriptorBufferInfo {
                buffer,
                offset,
                range: elements * 4,
            }];
            let patch = vk::WriteDescriptorSet::default()
                .dst_set(set)
                .descriptor_type(ty)
                .buffer_info(&binding);
            call!(
                d,
                c"vkUpdateDescriptorSets",
                PFN_vkUpdateDescriptorSets,
                d,
                1,
                &patch,
                0,
                ptr::null()
            );
        };
        write(8);
        let create = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        assert_eq!(
            call!(
                d,
                c"vkCreateCommandPool",
                PFN_vkCreateCommandPool,
                d,
                &create,
                alloc,
                &mut pool
            ),
            vk::Result::SUCCESS
        );
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .command_buffer_count(1);
        assert_eq!(
            call!(
                d,
                c"vkAllocateCommandBuffers",
                PFN_vkAllocateCommandBuffers,
                d,
                &info,
                &mut cmd
            ),
            vk::Result::SUCCESS
        );
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE);
        assert_eq!(
            call!(
                d,
                c"vkBeginCommandBuffer",
                PFN_vkBeginCommandBuffer,
                cmd,
                &begin
            ),
            vk::Result::SUCCESS
        );
        call!(
            d,
            c"vkCmdBindPipeline",
            PFN_vkCmdBindPipeline,
            cmd,
            point,
            pipeline
        );
        let mut offset = 4;
        call!(
            d,
            c"vkCmdBindDescriptorSets",
            PFN_vkCmdBindDescriptorSets,
            cmd,
            point,
            layout,
            0,
            1,
            &set,
            dynamic as u32,
            &offset
        );
        offset = 120;
        assert_eq!(offset, 120);
        let mut values = [91u32, 37, 12];
        call!(
            d,
            c"vkCmdPushConstants",
            PFN_vkCmdPushConstants,
            cmd,
            layout,
            stage,
            0,
            push_bytes,
            values.as_ptr().cast()
        );
        if mode == Mode::Indirect {
            for offset in [104, 116] {
                call!(
                    d,
                    c"vkCmdDispatchIndirect",
                    PFN_vkCmdDispatchIndirect,
                    cmd,
                    buffer,
                    offset
                );
            }
        } else {
            call!(
                d,
                c"vkCmdDispatch",
                PFN_vkCmdDispatch,
                cmd,
                if indexed { 3 } else { 1 },
                1,
                1
            );
        }
        call!(d, c"vkCmdDispatch", PFN_vkCmdDispatch, cmd, 0, 1, 1);
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ);
        call!(
            d,
            c"vkCmdPipelineBarrier",
            PFN_vkCmdPipelineBarrier,
            cmd,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            1,
            &barrier,
            0,
            ptr::null(),
            0,
            ptr::null()
        );
        values.fill(0);
        assert_eq!(
            call!(d, c"vkEndCommandBuffer", PFN_vkEndCommandBuffer, cmd),
            vk::Result::SUCCESS
        );
        if !dynamic {
            write(20);
        }
        if submitting {
            if mode == Mode::Indirect {
                let mut p = ptr::null_mut();
                assert_eq!(
                    call!(
                        d,
                        c"vkMapMemory",
                        PFN_vkMapMemory,
                        d,
                        memory,
                        0,
                        vk::WHOLE_SIZE,
                        vk::MemoryMapFlags::empty(),
                        &mut p
                    ),
                    vk::Result::SUCCESS
                );
                for (dest, word) in expected[136..160].as_chunks_mut::<4>().0.iter_mut().zip([
                    bad_count.unwrap_or(3),
                    1,
                    1,
                    0,
                    1,
                    1,
                ]) {
                    dest.copy_from_slice(&word.to_le_bytes());
                }
                ptr::copy_nonoverlapping(expected.as_ptr().add(136), p.cast::<u8>().add(136), 24);
                call!(d, c"vkUnmapMemory", PFN_vkUnmapMemory, d, memory);
            }
            let mut q = vk::Queue::null();
            call!(
                d,
                c"vkGetDeviceQueue",
                PFN_vkGetDeviceQueue,
                d,
                0,
                0,
                &mut q
            );
            let mut fence = vk::Fence::null();
            assert_eq!(
                call!(
                    d,
                    c"vkCreateFence",
                    PFN_vkCreateFence,
                    d,
                    &vk::FenceCreateInfo::default(),
                    alloc,
                    &mut fence
                ),
                vk::Result::SUCCESS
            );
            let mut submit_commands = [cmd];
            let submit = vk::SubmitInfo::default().command_buffers(&submit_commands);
            assert_eq!(
                call!(d, c"vkQueueSubmit", PFN_vkQueueSubmit, q, 1, &submit, fence),
                vk::Result::SUCCESS
            );
            submit_commands.fill(vk::CommandBuffer::null());
            assert_eq!(
                call!(
                    d,
                    c"vkWaitForFences",
                    PFN_vkWaitForFences,
                    d,
                    1,
                    &fence,
                    1,
                    5_000_000_000
                ),
                if bad_count.is_some() {
                    LOST
                } else {
                    vk::Result::SUCCESS
                }
            );
            if bad_count.is_some() {
                // The queue had already accepted the packet. Neither a late
                // range failure nor an impossible grid can be retried.
                assert_eq!(
                    call!(d, c"vkGetFenceStatus", PFN_vkGetFenceStatus, d, fence),
                    LOST
                );
                assert_eq!(call!(d, c"vkQueueWaitIdle", PFN_vkQueueWaitIdle, q), LOST);
                assert_eq!(call!(d, c"vkDeviceWaitIdle", PFN_vkDeviceWaitIdle, d), LOST);
                assert_eq!(
                    call!(
                        d,
                        c"vkQueueSubmit",
                        PFN_vkQueueSubmit,
                        q,
                        0,
                        ptr::null(),
                        vk::Fence::null()
                    ),
                    LOST
                );
            } else {
                let mut p = ptr::null_mut();
                assert_eq!(
                    call!(
                        d,
                        c"vkMapMemory",
                        PFN_vkMapMemory,
                        d,
                        memory,
                        0,
                        vk::WHOLE_SIZE,
                        vk::MemoryMapFlags::empty(),
                        &mut p
                    ),
                    vk::Result::SUCCESS
                );
                let offset = if dynamic { 44 } else { 52 };
                if hardware && indexed {
                    for i in 0..elements as usize {
                        let start = offset + i * 4;
                        expected[start..start + 4]
                            .copy_from_slice(&(i as u32 * 91 + 37).to_le_bytes());
                    }
                } else if hardware {
                    expected[offset..offset + 4]
                        .copy_from_slice(&(91u32 * 37 + 12 - 13).to_le_bytes());
                }
                assert_eq!(std::slice::from_raw_parts(p.cast::<u8>(), 256), expected);
                call!(d, c"vkUnmapMemory", PFN_vkUnmapMemory, d, memory);
            }
            call!(d, c"vkDestroyFence", PFN_vkDestroyFence, d, fence, alloc);
        } else {
            let stream = &cmd.get().unwrap().stream;
            let first = queue::inspect_dispatches(stream).unwrap();
            assert_eq!(first.len(), if mode == Mode::Indirect { 2 } else { 1 });
            assert_eq!(
                first[0].push,
                [91, 0, 0, 0, 37, 0, 0, 0, 12, 0, 0, 0][..push_bytes as usize]
            );
            assert_eq!(
                first[0].groups_x,
                match mode {
                    Mode::Scalar => 1,
                    Mode::Direct => 3,
                    Mode::Indirect => 0,
                }
            );
            assert_eq!(first[0].offset(), if dynamic { 44 } else { 52 });
            write(28);
            if dynamic {
                assert!(queue::inspect_dispatches(stream).is_err());
            } else {
                let second = queue::inspect_dispatches(stream).unwrap();
                assert_eq!(second[0].offset(), 60);
                assert_eq!(first[0].offset(), 52);
                assert!(!ptr::eq(first[0].push.as_ptr(), second[0].push.as_ptr()));
                write(128);
                assert!(queue::inspect_dispatches(stream).is_err());
            }
            assert!(matches!(first[0].start(), Err(Error::DeviceLost)));
        }
        call!(
            d,
            c"vkDestroyCommandPool",
            PFN_vkDestroyCommandPool,
            d,
            pool,
            alloc
        );
        call!(
            d,
            c"vkDestroyPipeline",
            PFN_vkDestroyPipeline,
            d,
            pipeline,
            alloc
        );
        call!(
            d,
            c"vkDestroyPipelineLayout",
            PFN_vkDestroyPipelineLayout,
            d,
            layout,
            alloc
        );
        call!(
            d,
            c"vkDestroyDescriptorPool",
            PFN_vkDestroyDescriptorPool,
            d,
            descriptor_pool,
            alloc
        );
        call!(
            d,
            c"vkDestroyDescriptorSetLayout",
            PFN_vkDestroyDescriptorSetLayout,
            d,
            schema,
            alloc
        );
        call!(d, c"vkDestroyBuffer", PFN_vkDestroyBuffer, d, buffer, alloc);
        call!(d, c"vkFreeMemory", PFN_vkFreeMemory, d, memory, alloc);
        call!(d, c"vkDestroyDevice", PFN_vkDestroyDevice, d, alloc);
    }
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
#[test]
#[ignore = "real GPU work, requires G31_DIAGNOSTIC=1 and G31_RENDER_NODE"]
fn hardware_spirv_readback() {
    let physical =
        crate::physical::diagnostic().expect("explicitly selected, core-validated G31 node");
    let handle = vk::PhysicalDevice::from_raw(ptr::from_ref(&physical).expose_provenance() as u64);
    let priority = [1.0];
    let queue = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(0)
        .queue_priorities(&priority)];
    for (dynamic, mode) in CASES {
        let mut indexing = vk::PhysicalDeviceDescriptorIndexingFeatures::default()
            .descriptor_binding_storage_buffer_update_after_bind(true);
        let create = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue)
            .push_next(&mut indexing);
        let mut d = vk::Device::null();
        unsafe {
            let open: vk::PFN_vkCreateDevice = super::open;
            assert_eq!(
                open(handle, &create, ptr::null(), &mut d),
                vk::Result::SUCCESS
            );
        }
        compute_case(d, dynamic, true, mode, None);
    }
}

#[cfg(target_os = "linux")]
pub(crate) mod loader;

#[test]
fn partial_admission_loses_device_and_wakes_an_unattached_fence() {
    let d = host();
    unsafe {
        let mut q = vk::Queue::null();
        call!(
            d,
            c"vkGetDeviceQueue",
            PFN_vkGetDeviceQueue,
            d,
            0,
            0,
            &mut q
        );
        let mut typ =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let mut timeline = vk::Semaphore::null();
        let semaphore = vk::SemaphoreCreateInfo::default().push_next(&mut typ);
        assert_eq!(
            call!(
                d,
                c"vkCreateSemaphore",
                PFN_vkCreateSemaphore,
                d,
                &semaphore,
                ptr::null(),
                &mut timeline
            ),
            vk::Result::SUCCESS
        );
        let mut fence = vk::Fence::null();
        assert_eq!(
            call!(
                d,
                c"vkCreateFence",
                PFN_vkCreateFence,
                d,
                &vk::FenceCreateInfo::default(),
                ptr::null(),
                &mut fence
            ),
            vk::Result::SUCCESS
        );
        let mut times = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&[1]);
        let sems = [timeline];
        let batches = [vk::SubmitInfo::default()
            .wait_semaphores(&sems)
            .wait_dst_stage_mask(&[vk::PipelineStageFlags::COMPUTE_SHADER])
            .push_next(&mut times); 9];
        // The fixture has eight logical slots. All eight jobs depend on the
        // same future host signal, so none can retire before the ninth fails.
        assert_eq!(
            call!(
                d,
                c"vkQueueSubmit",
                PFN_vkQueueSubmit,
                q,
                batches.len() as u32,
                batches.as_ptr(),
                fence
            ),
            LOST
        );
        assert_eq!(
            call!(d, c"vkGetFenceStatus", PFN_vkGetFenceStatus, d, fence),
            LOST
        );
        assert_eq!(
            call!(
                d,
                c"vkWaitForFences",
                PFN_vkWaitForFences,
                d,
                1,
                &fence,
                1,
                10_000_000
            ),
            LOST
        );
        assert_eq!(call!(d, c"vkDeviceWaitIdle", PFN_vkDeviceWaitIdle, d), LOST);
        let mut stale = 44;
        assert_eq!(
            call!(
                d,
                c"vkGetSemaphoreCounterValue",
                PFN_vkGetSemaphoreCounterValue,
                d,
                timeline,
                &mut stale
            ),
            LOST
        );
        assert_eq!(stale, 44);
        call!(
            d,
            c"vkDestroyFence",
            PFN_vkDestroyFence,
            d,
            fence,
            ptr::null()
        );
        call!(
            d,
            c"vkDestroySemaphore",
            PFN_vkDestroySemaphore,
            d,
            timeline,
            ptr::null()
        );
        call!(d, c"vkDestroyDevice", PFN_vkDestroyDevice, d, ptr::null());
    }
}

#[test]
fn failed_pool_allocations_release_only_the_new_children_on_the_calling_thread() {
    use std::{
        alloc::{Layout, alloc, dealloc},
        collections::BTreeMap,
        thread,
    };
    struct Trace {
        thread: thread::ThreadId,
        fail_at: usize,
        calls: usize,
        invalid: bool,
        live: BTreeMap<usize, Layout>,
    }
    unsafe extern "system" fn allocate(
        user: *mut c_void,
        size: usize,
        alignment: usize,
        scope: vk::SystemAllocationScope,
    ) -> *mut c_void {
        let trace = unsafe { &mut *user.cast::<Trace>() };
        trace.invalid |=
            trace.thread != thread::current().id() || scope != vk::SystemAllocationScope::OBJECT;
        trace.calls += 1;
        if trace.calls == trace.fail_at {
            return ptr::null_mut();
        }
        let Ok(layout) = Layout::from_size_align(size, alignment) else {
            return ptr::null_mut();
        };
        let data = unsafe { alloc(layout) };
        if !data.is_null() {
            trace.live.insert(data as usize, layout);
        }
        data.cast()
    }
    unsafe extern "system" fn free(user: *mut c_void, data: *mut c_void) {
        let trace = unsafe { &mut *user.cast::<Trace>() };
        trace.invalid |= trace.thread != thread::current().id();
        if let Some(layout) = trace.live.remove(&(data as usize)) {
            unsafe { dealloc(data.cast(), layout) };
        } else {
            trace.invalid = true;
        }
    }
    let mut trace = Trace {
        thread: thread::current().id(),
        fail_at: 4,
        calls: 0,
        invalid: false,
        live: BTreeMap::new(),
    };
    let callback = vk::AllocationCallbacks::default()
        .user_data(ptr::from_mut(&mut trace).cast())
        .pfn_allocation(Some(allocate))
        .pfn_free(Some(free))
        .pfn_reallocation(Some(crate::tests::reallocate));
    let d = host();
    unsafe {
        let mut pool = vk::CommandPool::null();
        assert_eq!(
            call!(
                d,
                c"vkCreateCommandPool",
                PFN_vkCreateCommandPool,
                d,
                &vk::CommandPoolCreateInfo::default(),
                &callback,
                &mut pool
            ),
            vk::Result::SUCCESS
        );
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .command_buffer_count(1);
        let mut original = vk::CommandBuffer::null();
        assert_eq!(
            call!(
                d,
                c"vkAllocateCommandBuffers",
                PFN_vkAllocateCommandBuffers,
                d,
                &info,
                &mut original
            ),
            vk::Result::SUCCESS
        );
        let mut handles = [original; 3];
        let info = info.command_buffer_count(3);
        assert_eq!(
            call!(
                d,
                c"vkAllocateCommandBuffers",
                PFN_vkAllocateCommandBuffers,
                d,
                &info,
                handles.as_mut_ptr()
            ),
            OOM
        );
        assert_eq!(handles, [vk::CommandBuffer::null(); 3]);
        assert_eq!(trace.live.len(), 2);
        assert_eq!(
            call!(
                d,
                c"vkBeginCommandBuffer",
                PFN_vkBeginCommandBuffer,
                original,
                &vk::CommandBufferBeginInfo::default()
            ),
            vk::Result::SUCCESS
        );
        assert_eq!(
            call!(d, c"vkEndCommandBuffer", PFN_vkEndCommandBuffer, original),
            vk::Result::SUCCESS
        );
        assert_eq!(
            call!(
                d,
                c"vkAllocateCommandBuffers",
                PFN_vkAllocateCommandBuffers,
                d,
                &info,
                handles.as_mut_ptr()
            ),
            vk::Result::SUCCESS
        );
        assert_eq!(trace.live.len(), 5);
        call!(
            d,
            c"vkDestroyCommandPool",
            PFN_vkDestroyCommandPool,
            d,
            pool,
            &callback
        );
        assert!(trace.live.is_empty());
        let mut schema = vk::DescriptorSetLayout::null();
        assert_eq!(
            call!(
                d,
                c"vkCreateDescriptorSetLayout",
                PFN_vkCreateDescriptorSetLayout,
                d,
                &vk::DescriptorSetLayoutCreateInfo::default(),
                ptr::null(),
                &mut schema
            ),
            vk::Result::SUCCESS
        );
        let mut descriptors = vk::DescriptorPool::null();
        let info = vk::DescriptorPoolCreateInfo::default().max_sets(3);
        assert_eq!(
            call!(
                d,
                c"vkCreateDescriptorPool",
                PFN_vkCreateDescriptorPool,
                d,
                &info,
                &callback,
                &mut descriptors
            ),
            vk::Result::SUCCESS
        );
        trace.fail_at = trace.calls + 2;
        let schemas = [schema; 3];
        let allocation = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptors)
            .set_layouts(&schemas);
        let mut sets = [vk::DescriptorSet::from_raw(1); 3];
        assert_eq!(
            call!(
                d,
                c"vkAllocateDescriptorSets",
                PFN_vkAllocateDescriptorSets,
                d,
                &allocation,
                sets.as_mut_ptr()
            ),
            OOM
        );
        assert_eq!(sets, [vk::DescriptorSet::null(); 3]);
        assert_eq!(trace.live.len(), 1);
        assert_eq!(
            call!(
                d,
                c"vkAllocateDescriptorSets",
                PFN_vkAllocateDescriptorSets,
                d,
                &allocation,
                sets.as_mut_ptr()
            ),
            vk::Result::SUCCESS
        );
        assert_eq!(trace.live.len(), 4);
        call!(
            d,
            c"vkDestroyDescriptorPool",
            PFN_vkDestroyDescriptorPool,
            d,
            descriptors,
            &callback
        );
        call!(
            d,
            c"vkDestroyDescriptorSetLayout",
            PFN_vkDestroyDescriptorSetLayout,
            d,
            schema,
            ptr::null()
        );
        call!(d, c"vkDestroyDevice", PFN_vkDestroyDevice, d, ptr::null());
    }
    assert!(trace.live.is_empty() && !trace.invalid);
}
