//! Bind through the ICD entry points. The recorder has no render device.
//! Both descriptor types allow updates until admission, so an empty set
//! must be distinguishable from a disturbed binding while recording.
use super::*;
use vk::PipelineBindPoint as Point;

struct Case {
    api: ash::Device,
    cmd: vk::CommandBuffer,
    point: Point,
    sets: [vk::DescriptorSet; 2],
    original: vk::PipelineLayout,
    alternate: vk::PipelineLayout,
    pushed: vk::PipelineLayout,
}

impl Case {
    fn bind(&self, layout: vk::PipelineLayout, first: u32, which: &[usize]) {
        let sets: Vec<_> = which.iter().map(|&i| self.sets[i]).collect();
        // SAFETY: all objects are owned by the fixture through recording.
        unsafe {
            self.api
                .cmd_bind_descriptor_sets(self.cmd, self.point, layout, first, &sets, &[]);
        }
    }

    fn slots(&self, point: Point) -> [Option<Bound>; MAX_SETS] {
        // SAFETY: access is serialized with the public bind calls.
        let state = unsafe { self.cmd.get().unwrap() }.state.lock().unwrap();
        assert_eq!(state.error, None);
        if point == Point::GRAPHICS {
            state.graphics.sets.clone()
        } else {
            state.sets.clone()
        }
    }

    fn check(&self, layout: vk::PipelineLayout, expected: [bool; 3]) {
        // SAFETY: the fixture owns the layout.
        let layout = unsafe { layout.get().unwrap() };
        let slots = self.slots(self.point);
        for (i, &live) in expected.iter().enumerate() {
            let bound = slots[i].as_ref();
            assert_eq!(
                bound.is_some_and(|b| b.valid_for(layout, i)),
                live,
                "slot {i}"
            );
            assert_eq!(bound.is_some_and(|b| b.live(layout, i)), live, "slot {i}");
        }
    }
}

fn both(test: impl Fn(&Case)) {
    for point in [Point::COMPUTE, Point::GRAPHICS] {
        let (ty, stage) = if point == Point::COMPUTE {
            (
                vk::DescriptorType::STORAGE_BUFFER,
                vk::ShaderStageFlags::COMPUTE,
            )
        } else {
            (
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                vk::ShaderStageFlags::FRAGMENT,
            )
        };
        // SAFETY: no command is submitted. All handles are allocated by this
        // ICD and destroyed after the test has dropped its recording snapshots.
        unsafe {
            let core = g31_abi::resolve(
                g31_core::g31_get_api_v1,
                g31_abi::COMPUTE | g31_abi::COMPUTE_1D,
            )
            .unwrap();
            let mut logical = Logical::new(queue::host_fixture(), &*(core.compute)(), true, true);
            logical.sampled = true;
            logical.sampled_update = true;
            let device = vk::Device::new_handle(
                logical,
                Allocator::default(),
                vk::SystemAllocationScope::DEVICE,
            )
            .unwrap();
            let api = ash::Device::load_with(
                |name| proc_addr(device, name.as_ptr()).map_or(ptr::null(), |p| p as *const c_void),
                device,
            );
            let commands = api
                .create_command_pool(&vk::CommandPoolCreateInfo::default(), None)
                .unwrap();
            let cmd = api
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(commands)
                        .command_buffer_count(1),
                )
                .unwrap()[0];
            let schemas = [0, 1, 0].map(|binding| {
                let bindings = [vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(ty)
                    .descriptor_count(1)
                    .stage_flags(stage)];
                let flags = [vk::DescriptorBindingFlags::UPDATE_AFTER_BIND];
                let mut extra =
                    vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
                api.create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default()
                        .bindings(&bindings)
                        .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
                        .push_next(&mut extra),
                    None,
                )
                .unwrap()
            });
            let layout = |indices: [usize; 3], push: bool| {
                let sets = indices.map(|i| schemas[i]);
                let ranges = [vk::PushConstantRange::default()
                    .size(4)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)];
                api.create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&sets)
                        .push_constant_ranges(&ranges[..usize::from(push)]),
                    None,
                )
                .unwrap()
            };
            let original = layout([0, 0, 0], false);
            let alternate = layout([2, 1, 2], false);
            let pushed = layout([0, 0, 0], true);
            let sizes = [vk::DescriptorPoolSize::default().ty(ty).descriptor_count(2)];
            let pool = api
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(2)
                        .pool_sizes(&sizes)
                        .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND),
                    None,
                )
                .unwrap();
            let sets = api
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(&schemas[..2]),
                )
                .unwrap()
                .try_into()
                .unwrap();
            api.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
                .unwrap();
            let case = Case {
                api,
                cmd,
                point,
                sets,
                original,
                alternate,
                pushed,
            };
            test(&case);
            case.api.end_command_buffer(cmd).unwrap();
            case.api.destroy_command_pool(commands, None);
            case.api.destroy_descriptor_pool(pool, None);
            for layout in [original, alternate, pushed] {
                case.api.destroy_pipeline_layout(layout, None);
            }
            for schema in schemas {
                case.api.destroy_descriptor_set_layout(schema, None);
            }
            case.api.destroy_device(None);
        }
    }
}

#[test]
fn incompatible_rebind_invalidates_higher_slots_only_at_this_bind_point() {
    both(|c| {
        let other = if c.point == Point::COMPUTE {
            Point::GRAPHICS
        } else {
            Point::COMPUTE
        };
        // SAFETY: same live set and layout as the main bind point.
        unsafe {
            c.api
                .cmd_bind_descriptor_sets(c.cmd, other, c.original, 2, &c.sets[..1], &[])
        };
        c.bind(c.original, 0, &[0, 0, 0]);
        let prior = c.slots(c.point);
        c.bind(c.alternate, 0, &[0]);
        c.check(c.original, [true, true, true]);
        c.bind(c.alternate, 1, &[1]);
        c.check(c.alternate, [true, true, false]);
        c.bind(c.original, 1, &[0]);
        c.check(c.original, [true, true, false]);
        // SAFETY: the layout remains live during the test.
        let layout = unsafe { c.original.get().unwrap() };
        assert!(prior[2].as_ref().unwrap().live(layout, 2));
        assert!(c.slots(other)[2].as_ref().unwrap().live(layout, 2));
        c.bind(c.original, 2, &[0]);
        c.check(c.original, [true, true, true]);
    });
}

#[test]
fn poisoned_lower_slot_remembers_the_disturbing_layout() {
    both(|c| {
        c.bind(c.original, 0, &[0, 0]);
        c.bind(c.alternate, 2, &[0]);
        c.check(c.alternate, [true, false, true]);
        c.check(c.original, [true, false, false]);
        // Slot 1 was disturbed under the alternate layout. Rebinding it
        // under the original layout now disturbs the otherwise valid slot 2.
        c.bind(c.original, 1, &[0]);
        c.check(c.alternate, [true, false, false]);
        c.check(c.original, [true, true, false]);
    });
}

#[test]
fn first_bind_is_distinct_from_rebind_and_push_ranges_matter() {
    both(|c| {
        c.bind(c.alternate, 2, &[0]);
        c.bind(c.original, 1, &[0]);
        c.check(c.alternate, [false, false, true]);
        c.bind(c.original, 0, &[0, 0, 0]);
        c.check(c.original, [true, true, true]);
        c.bind(c.pushed, 0, &[0, 0]);
        c.check(c.original, [false, false, false]);
        c.check(c.pushed, [true, true, false]);
        c.bind(c.original, 0, &[0]);
        c.check(c.original, [true, false, false]);
    });
}

#[test]
fn layout_definition_keeps_pool_flags_and_immutable_sampler_identity() {
    both(|c| {
        // SAFETY: all layouts are destroyed before either immutable sampler.
        unsafe {
            let [a, b] = [(); 2].map(|_| {
                c.api
                    .create_sampler(&vk::SamplerCreateInfo::default(), None)
                    .unwrap()
            });
            let layout = |sampler, flags| {
                let samplers = [sampler];
                let bindings = [vk::DescriptorSetLayoutBinding::default()
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                    .immutable_samplers(&samplers)];
                c.api
                    .create_descriptor_set_layout(
                        &vk::DescriptorSetLayoutCreateInfo::default()
                            .bindings(&bindings)
                            .flags(flags),
                        None,
                    )
                    .unwrap()
            };
            let none = vk::DescriptorSetLayoutCreateFlags::empty();
            let original = layout(a, none);
            let copy = layout(a, none);
            let other = layout(b, none);
            let update = layout(
                a,
                vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL,
            );
            assert!(original.get().unwrap() == copy.get().unwrap());
            assert!(original.get().unwrap() != update.get().unwrap());
            if a != b {
                assert!(original.get().unwrap() != other.get().unwrap());
            }
            for schema in [original, copy, other, update] {
                c.api.destroy_descriptor_set_layout(schema, None);
            }
            for sampler in [a, b] {
                c.api.destroy_sampler(sampler, None);
            }
        }
    });
}
