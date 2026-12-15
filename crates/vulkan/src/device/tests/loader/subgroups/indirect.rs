//! Deliberate range violation confined to the G31 direct-loader recorder.
//! The shared Lavapipe and physical-device workload only uses valid grids.
use super::*;
use crate::device::tests::storage::{GUARD, Storage};

pub(super) fn exercise(
    physical: vk::PhysicalDevice,
    gpa: vk::PFN_vkGetDeviceProcAddr,
    open: vk::PFN_vkCreateDevice,
) {
    assert!(ENABLED.get(), "requires the private loader recorder");
    assert!(TRACE.lock().unwrap().is_empty());
    assert!(COMMANDS.lock().unwrap().is_empty());
    let case = workload::cases(
        workload::Mode {
            control: false,
            full: false,
        },
        4,
    )
    .into_iter()
    .find(|c| c.indirect && c.local == 7)
    .unwrap();
    let queues = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.0])];
    let mut features = vk::PhysicalDeviceMaintenance4Features::default().maintenance4(true);
    let info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queues)
        .push_next(&mut features);
    let mut device = vk::Device::null();
    // SAFETY: the isolated loader passes its own physical device and PFNs.
    // The invalid replay loses only this disposable logical device.
    unsafe {
        assert_eq!(
            open(physical, &info, ptr::null(), &mut device),
            vk::Result::SUCCESS
        );
        let d = ash::Device::load_with(
            |name| gpa(device, name.as_ptr()).map_or(ptr::null(), |p| p as *const c_void),
            device,
        );
        let queue = d.get_device_queue(0, 0);
        let fence = d.create_fence(&Default::default(), None).unwrap();
        let pool = d.create_command_pool(&Default::default(), None).unwrap();
        let cmds = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1),
            )
            .unwrap();
        let ty = vk::DescriptorType::STORAGE_BUFFER;
        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .descriptor_type(ty)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)];
        let schema = d
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
            .unwrap();
        let schemas = [schema];
        let layout = d
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&schemas),
                None,
            )
            .unwrap();
        let program = workload::pipeline(&d, layout, case, 4);
        let sizes = [vk::DescriptorPoolSize::default().ty(ty).descriptor_count(1)];
        let descriptors = d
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
                    .descriptor_pool(descriptors)
                    .set_layouts(&schemas),
            )
            .unwrap();

        // Keep the BO large enough for four groups to distinguish a check
        // against the descriptor range from one against allocation capacity.
        const RANGE: u64 = 3 * 7 * 32;
        let out = Storage::new(&d, 1, 68, 4 * 7 * 32, vk::BufferUsageFlags::STORAGE_BUFFER);
        let args = Storage::new(&d, 1, 12, 16, vk::BufferUsageFlags::INDIRECT_BUFFER);
        let view = [vk::DescriptorBufferInfo::default()
            .buffer(out.buffer)
            .offset(out.offset)
            .range(RANGE)];
        d.update_descriptor_sets(
            &[vk::WriteDescriptorSet::default()
                .dst_set(sets[0])
                .descriptor_type(ty)
                .buffer_info(&view)],
            &[],
        );
        let cmd = cmds[0];
        let point = vk::PipelineBindPoint::COMPUTE;
        d.begin_command_buffer(cmd, &Default::default()).unwrap();
        d.cmd_bind_descriptor_sets(cmd, point, layout, 0, &sets, &[]);
        d.cmd_bind_pipeline(cmd, point, program);
        d.cmd_dispatch_indirect(cmd, args.buffer, args.offset);
        d.end_command_buffer(cmd).unwrap();
        assert!(COMMANDS.lock().unwrap().is_empty());

        let commands = [vk::SubmitInfo::default().command_buffers(&cmds)];
        args.initialize(&[[3, 1, 1, GUARD]]);
        d.queue_submit(queue, &commands, fence).unwrap();
        d.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
        assert_eq!(std::mem::take(&mut *COMMANDS.lock().unwrap()), [268]);
        assert_eq!(
            std::mem::take(&mut *TRACE.lock().unwrap()),
            [Call {
                info: SubgroupInfo {
                    set: 0,
                    binding: 0,
                    local_x: 7
                },
                offset: 324,
                groups: 3,
                range: RANGE,
            }]
        );

        // Only change the GPU command data, after the first fence. An
        // execution using a cached count or a 4/16-byte stride would dispatch.
        d.reset_fences(&[fence]).unwrap();
        args.initialize(&[[4, 1, 1, GUARD]]);
        d.queue_submit(queue, &commands, fence).unwrap();
        let lost = vk::Result::ERROR_DEVICE_LOST;
        assert_eq!(d.wait_for_fences(&[fence], true, 5_000_000_000), Err(lost));
        assert_eq!(d.get_fence_status(fence), Err(lost));
        assert_eq!(d.queue_wait_idle(queue), Err(lost));
        assert_eq!(std::mem::take(&mut *COMMANDS.lock().unwrap()), [268]);
        assert!(TRACE.lock().unwrap().is_empty());

        d.destroy_fence(fence, None);
        d.destroy_command_pool(pool, None);
        d.destroy_pipeline(program, None);
        d.destroy_descriptor_pool(descriptors, None);
        d.destroy_pipeline_layout(layout, None);
        d.destroy_descriptor_set_layout(schema, None);
        drop((out, args));
        d.destroy_device(None);
    }
    assert!(PROGRAMS.lock().unwrap().is_empty());
    assert_eq!(LIVE.load(Ordering::SeqCst), 0);
    eprintln!(
        "loader subgroup indirect replay 3 -> 4 reread the command and rejected the short range before submit"
    );
}
