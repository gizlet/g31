//! Complete the typed ABI inventory using real SPIR-V pipelines and one
//! replayed command per disposable logical device. The final dimensions
//! deliberately lose only that recorder device.
use super::*;
use crate::device::tests::storage::{GUARD, Storage};

struct Case {
    slot: u8,
    code: &'static [u8],
    words: &'static [u32],
    range: u64,
}

macro_rules! shader {
    ($name:literal) => {
        include_bytes!(concat!(
            "../../../../../../compiler/tests/shaders/",
            $name,
            ".spv"
        ))
    };
}

pub(super) fn exercise(
    physical: vk::PhysicalDevice,
    gpa: vk::PFN_vkGetDeviceProcAddr,
    open: vk::PFN_vkCreateDevice,
) {
    for case in [
        Case {
            slot: 0,
            code: shader!("mad"),
            words: &[5, 7, 13],
            range: 3,
        },
        Case {
            slot: 1,
            code: shader!("visibility-producer-family"),
            words: &[3, 17, 7],
            range: 113,
        },
        Case {
            slot: 3,
            code: shader!("ballot/ballot-vulkan1.2-opt"),
            words: &[0, u32::MAX],
            range: 1027,
        },
        Case {
            slot: 5,
            code: shader!("workgroup/wls-vulkan1.2-opt"),
            words: &[0xffff_ffef],
            range: 59,
        },
    ] {
        // SAFETY: the negative grid is confined to the fake core callbacks
        // and the private ICD. No invalid command reaches a native device.
        unsafe {
            let queues = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.])];
            let base = vk::PhysicalDeviceFeatures::default().robust_buffer_access(true);
            let mut v12 = vk::PhysicalDeviceVulkan12Features::default()
                .vulkan_memory_model(true)
                .subgroup_broadcast_dynamic_id(true);
            let mut v13 = vk::PhysicalDeviceVulkan13Features::default()
                .compute_full_subgroups(true)
                .shader_zero_initialize_workgroup_memory(true);
            let info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queues)
                .enabled_features(&base)
                .push_next(&mut v12)
                .push_next(&mut v13);
            let mut device = vk::Device::null();
            assert_eq!(
                open(physical, &info, ptr::null(), &mut device),
                vk::Result::SUCCESS
            );
            let d = ash::Device::load_with(
                |name| gpa(device, name.as_ptr()).map_or(ptr::null(), |p| p as *const c_void),
                device,
            );
            case.run(&d);
            d.destroy_device(None);
            assert_eq!(LIVE.load(Ordering::SeqCst), 0);
        }
    }
}

impl Case {
    fn run(&self, d: &ash::Device) {
        let output = Storage::new(d, 1, 68, 4096, vk::BufferUsageFlags::STORAGE_BUFFER);
        let args = Storage::new(d, 1, 12, 16, vk::BufferUsageFlags::INDIRECT_BUFFER);
        let stage = vk::ShaderStageFlags::COMPUTE;
        let kind = vk::DescriptorType::STORAGE_BUFFER;
        let mut push = self
            .words
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect::<Vec<_>>();
        unsafe {
            let schema = d
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&[
                        vk::DescriptorSetLayoutBinding::default()
                            .descriptor_type(kind)
                            .descriptor_count(1)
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
            let sets = d
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(descriptors)
                        .set_layouts(&[schema]),
                )
                .unwrap();
            let view = [vk::DescriptorBufferInfo::default()
                .buffer(output.buffer)
                .offset(output.offset)
                .range(self.range)];
            d.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(sets[0])
                    .descriptor_type(kind)
                    .buffer_info(&view)],
                &[],
            );
            let layout = d
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&[schema])
                        .push_constant_ranges(&[vk::PushConstantRange::default()
                            .size(push.len() as u32)
                            .stage_flags(stage)]),
                    None,
                )
                .unwrap();
            let words = self
                .code
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_le_bytes)
                .collect::<Vec<_>>();
            let shader = d
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                .unwrap();
            let mut compute = vk::PipelineShaderStageCreateInfo::default()
                .module(shader)
                .stage(stage)
                .name(c"main");
            if self.slot == 3 {
                compute = compute.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
            }
            let pipeline = d
                .create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default()
                        .layout(layout)
                        .stage(compute)],
                    None,
                )
                .unwrap()[0];
            d.destroy_shader_module(shader, None);
            let pool = d.create_command_pool(&Default::default(), None).unwrap();
            let cmds = d
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .command_buffer_count(1),
                )
                .unwrap();
            let c = cmds[0];
            let point = vk::PipelineBindPoint::COMPUTE;
            // Poison all words before recording. No group count is fixed yet.
            args.initialize(&[[GUARD; 4]]);
            output.initialize(&[]);
            d.begin_command_buffer(c, &Default::default()).unwrap();
            d.cmd_bind_pipeline(c, point, pipeline);
            d.cmd_bind_descriptor_sets(c, point, layout, 0, &sets, &[]);
            d.cmd_push_constants(c, layout, stage, 0, &push);
            push.fill(0xcc);
            std::hint::black_box(push);
            d.cmd_dispatch_indirect(c, args.buffer, args.offset);
            d.end_command_buffer(c).unwrap();
            assert!(COMMANDS.lock().unwrap().is_empty());
            let commands = [vk::SubmitInfo::default().command_buffers(&cmds)];
            let fence = d.create_fence(&Default::default(), None).unwrap();
            let queue = d.get_device_queue(0, 0);
            let x = if self.slot == 0 { 1 } else { 3 };
            let invalid = match self.slot {
                // The scalar program has one logical consumer.
                0 => [2, 1, 1],
                3 => [1, 2, 1],
                _ => [1, 1, 2],
            };
            let mut identity = None;
            for [a, b, c] in [
                [1, 1, 1],
                [0, 1, 1],
                [1, 0, 1],
                [1, 1, 0],
                [x, 1, 1],
                invalid,
            ] {
                let data = [[a, b, c, GUARD]];
                args.initialize(&data);
                d.queue_submit(queue, &commands, fence).unwrap();
                let result = d.wait_for_fences(&[fence], true, 5_000_000_000);
                let got = *COMPLETED.lock().unwrap().last().unwrap();
                assert_eq!(
                    (got.slot, got.at, got.offset, got.range, got.dims),
                    (self.slot, 268, 324, self.range, [a, b, c])
                );
                let ids = (got.program, got.args, got.output);
                assert_eq!(*identity.get_or_insert(ids), ids);
                if [a, b, c] == invalid {
                    assert_eq!(result, Err(LOST));
                    assert_eq!(d.get_fence_status(fence), Err(LOST));
                    assert_eq!(d.queue_wait_idle(queue), Err(LOST));
                } else {
                    result.unwrap();
                    assert!(d.get_fence_status(fence).unwrap());
                    args.verify(&data);
                    output.inspect(|words| assert!(words.iter().all(|&v| v == GUARD)));
                    d.reset_fences(&[fence]).unwrap();
                }
            }
            assert_eq!(std::mem::take(&mut *COMMANDS.lock().unwrap()), [268; 6]);
            robust::indirect_calls(self.slot, self.words, [1, x], self.range);
            d.destroy_fence(fence, None);
            d.destroy_command_pool(pool, None);
            d.destroy_descriptor_pool(descriptors, None);
            d.destroy_pipeline(pipeline, None);
            d.destroy_pipeline_layout(layout, None);
            d.destroy_descriptor_set_layout(schema, None);
        }
    }
}
