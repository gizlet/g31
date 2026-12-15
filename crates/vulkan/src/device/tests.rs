//! Invoke the actual PFN signatures. This private recorder fixture has no
//! render device and no GPU fallback. Only zero-work submits can succeed.
use super::*;

fn host() -> vk::Device {
    let api = unsafe { g31_abi::resolve(g31_core::g31_get_api_v1, g31_abi::COMPUTE) }.unwrap();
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
        let p=proc_addr($d,$name.as_ptr()).unwrap();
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
    for dynamic in [false, true] {
        compute_case(host(), dynamic, false);
    }
}

fn compute_case(d: vk::Device, dynamic: bool, hardware: bool) {
    let alloc = ptr::null();
    let mut pipeline = vk::Pipeline::null();
    let mut layout = vk::PipelineLayout::null();
    let mut schema = vk::DescriptorSetLayout::null();
    let mut shader = vk::ShaderModule::null();
    let mut descriptor_pool = vk::DescriptorPool::null();
    let mut set = vk::DescriptorSet::null();
    let mut buffer = vk::Buffer::null();
    let memory = if hardware {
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
        let mut code = include_bytes!("../../../compiler/tests/shaders/mad.spv")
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
        let range = [vk::PushConstantRange::default().stage_flags(stage).size(12)];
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
        let compute = vk::PipelineShaderStageCreateInfo::default()
            .stage(stage)
            .name(c"main")
            .module(shader)
            .specialization_info(&specs);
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
        let info = vk::BufferCreateInfo::default()
            .size(128)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER);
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
        if !hardware {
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
                range: 4,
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
            12,
            values.as_ptr().cast()
        );
        call!(d, c"vkCmdDispatch", PFN_vkCmdDispatch, cmd, 1, 1, 1);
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
        let stream = &cmd.get().unwrap().stream;
        let first = queue::inspect_dispatches(stream).unwrap();
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].push, [91, 0, 0, 0, 37, 0, 0, 0, 12, 0, 0, 0]);
        assert_eq!(first[0].offset(), if dynamic { 44 } else { 52 });
        if hardware {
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
                vk::Result::SUCCESS
            );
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
            let mut expected = [0x3c; 256];
            let offset = if dynamic { 44 } else { 52 };
            expected[offset..offset + 4].copy_from_slice(&(91u32 * 37 + 12 - 13).to_le_bytes());
            assert_eq!(std::slice::from_raw_parts(p.cast::<u8>(), 256), expected);
            call!(d, c"vkUnmapMemory", PFN_vkUnmapMemory, d, memory);
            call!(d, c"vkDestroyFence", PFN_vkDestroyFence, d, fence, alloc);
        } else {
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
    for dynamic in [false, true] {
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
        compute_case(d, dynamic, true);
    }
}
