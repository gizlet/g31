//! One workload for the system loader, an isolated software ICD and the
//! explicit board test. Only the latter two paths consume shader results.
use super::storage::{GUARD, Storage};
use super::*;
use vk::{BufferUsageFlags as Usage, PipelineShaderStageCreateFlags as Flags};
mod output;
mod reference;

#[derive(Clone, Copy, Debug)]
pub(super) struct Mode {
    pub control: bool,
    pub full: bool,
}

pub(super) fn modes(mut run: impl FnMut(Mode, &vk::DeviceCreateInfo<'_>)) {
    let queue = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.0])];
    for control in [false, true] {
        for full in [false, true] {
            let mode = Mode { control, full };
            let mut aggregate = vk::PhysicalDeviceVulkan13Features::default()
                .maintenance4(true)
                .subgroup_size_control(control)
                .compute_full_subgroups(full);
            let mut separate = vk::PhysicalDeviceSubgroupSizeControlFeatures::default()
                .subgroup_size_control(control)
                .compute_full_subgroups(full);
            let mut maintenance =
                vk::PhysicalDeviceMaintenance4Features::default().maintenance4(true);
            let mut v12 = vk::PhysicalDeviceVulkan12Features::default().vulkan_memory_model(true);
            let info = vk::DeviceCreateInfo::default().queue_create_infos(&queue);
            let info = if control && full {
                info.push_next(&mut v12)
            } else {
                info
            };
            let info = if control == full {
                info.push_next(&mut aggregate)
            } else {
                info.push_next(&mut separate).push_next(&mut maintenance)
            };
            run(mode, &info);
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Case {
    code: &'static [u8],
    pub local: u32,
    specialized: bool,
    required: bool,
    flags: Flags,
    pub indirect: bool,
}

impl Case {
    pub fn groups(&self) -> u32 {
        // Keep every binding below the recorder's 4 KiB allocation cap.
        (96 / self.local).min(5)
    }
    pub fn submissions(self) -> impl Iterator<Item = u32> {
        // An indirect command is recorded once. Vary only the host-written
        // arguments, including a zero dispatch and a shorter active range.
        let groups = self.groups();
        [
            self.indirect.then_some(0),
            (self.indirect && groups > 1).then_some(1),
            Some(groups),
        ]
        .into_iter()
        .flatten()
    }

    pub fn bytes(&self) -> u64 {
        u64::from(self.local * self.groups()) * g31_abi::SUBGROUP_STRIDE
    }
}

pub(super) fn cases(mode: Mode, width: u32) -> Vec<Case> {
    macro_rules! shader {
        ($name:literal) => {
            include_bytes!(concat!(
                "../../../../compiler/tests/shaders/subgroup-",
                $name,
                ".spv"
            ))
            .as_slice()
        };
    }
    let mut result = Vec::new();
    for (code, local, specialized) in [
        (shader!("4"), 4, false),
        (shader!("7"), 7, false),
        (shader!("7-raw"), 7, false),
        (shader!("8"), 8, false),
        (shader!("16"), 16, false),
        (shader!("barrier"), 8, false),
        (shader!("id-raw"), 8, true),
        (shader!("id-raw"), 63, true),
        (shader!("id-legacy"), 32, true),
        (shader!("id-legacy"), 64, true),
    ]
    .into_iter()
    .chain((1..=64).map(|x| (shader!("id"), x, true)))
    .chain((mode.control && mode.full).then_some((shader!("vmm"), 8, false)))
    {
        let base = Case {
            code,
            local,
            specialized,
            required: false,
            flags: Flags::empty(),
            indirect: specialized && matches!(local, 1 | 2 | 7 | 32 | 64),
        };
        result.push(base);
        let varying = Flags::ALLOW_VARYING_SUBGROUP_SIZE;
        if mode.control {
            result.push(Case {
                required: true,
                ..base
            });
            result.push(Case {
                flags: varying,
                ..base
            });
        }
        if mode.full && local.is_multiple_of(width) {
            let flags = Flags::REQUIRE_FULL_SUBGROUPS;
            result.push(Case { flags, ..base });
            if mode.control {
                result.push(Case {
                    flags,
                    required: true,
                    ..base
                });
                result.push(Case {
                    flags: flags | varying,
                    ..base
                });
            }
        }
    }
    result
}

pub(super) fn pipeline(
    d: &ash::Device,
    layout: vk::PipelineLayout,
    case: Case,
    width: u32,
) -> vk::Pipeline {
    let data = case.local.to_ne_bytes();
    let entries = [vk::SpecializationMapEntry::default().constant_id(5).size(4)];
    let spec = vk::SpecializationInfo::default()
        .map_entries(&entries)
        .data(&data);
    let words: Vec<_> = case
        .code
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    unsafe {
        let module = d
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
            .unwrap();
        let mut required = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(width);
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .module(module)
            .name(c"main")
            .stage(vk::ShaderStageFlags::COMPUTE)
            .flags(case.flags);
        if case.specialized {
            stage = stage.specialization_info(&spec)
        }
        if case.required {
            stage = stage.push_next(&mut required)
        }
        let result = d.create_compute_pipelines(
            vk::PipelineCache::null(),
            &[vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(layout)],
            None,
        );
        d.destroy_shader_module(module, None);
        result.unwrap_or_else(|(_, error)| {
            panic!(
                "subgroup local={} required={} flags={} specialization={} error={error:?}",
                case.local,
                case.required,
                case.flags.as_raw(),
                case.specialized
            )
        })[0]
    }
}

#[derive(Clone, Copy)]
pub(super) enum Readback {
    Recorder,
    Software(u32),
    G31,
}

pub(super) fn exercise(
    d: &ash::Device,
    mode: Mode,
    width: u32,
    coherent: u32,
    alignment: u64,
    readback: Readback,
) -> usize {
    let cases = cases(mode, width);
    let ty = vk::DescriptorType::STORAGE_BUFFER;
    let compute = vk::ShaderStageFlags::COMPUTE;
    let point = vk::PipelineBindPoint::COMPUTE;
    // SAFETY: storage lives through submission and fence retirement.
    // The descriptor set and command buffer are rewritten only when idle.
    unsafe {
        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .descriptor_type(ty)
            .descriptor_count(1)
            .stage_flags(compute)];
        let schema = d
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
            .unwrap();
        let layout = d
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&[schema]),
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
        let indirect = Storage::new(d, coherent, 12, 16, Usage::INDIRECT_BUFFER);
        let offset = 68u64.next_multiple_of(alignment);
        for &case in &cases {
            let buf = Storage::new(d, coherent, offset, case.bytes(), Usage::STORAGE_BUFFER);
            let program = pipeline(d, layout, case, width);
            let desc = [vk::DescriptorBufferInfo::default()
                .buffer(buf.buffer)
                .offset(offset)
                .range(case.bytes())];
            d.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(sets[0])
                    .descriptor_type(ty)
                    .buffer_info(&desc)],
                &[],
            );
            d.begin_command_buffer(cmd, &Default::default()).unwrap();
            d.cmd_bind_descriptor_sets(cmd, point, layout, 0, &sets, &[]);
            d.cmd_bind_pipeline(cmd, point, program);
            if case.indirect {
                d.cmd_dispatch_indirect(cmd, indirect.buffer, indirect.offset);
            } else {
                d.cmd_dispatch(cmd, case.groups(), 1, 1);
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
            for groups in case.submissions() {
                buf.initialize(&[]);
                if case.indirect {
                    indirect.initialize(&[[groups, 1, 1, GUARD]]);
                }
                d.queue_submit(
                    queue,
                    &[vk::SubmitInfo::default().command_buffers(&cmds)],
                    fence,
                )
                .unwrap();
                d.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
                if !matches!(readback, Readback::Recorder) {
                    buf.inspect(|words| {
                        output::verify(words, case, groups, width, readback).unwrap()
                    });
                    if case.indirect {
                        indirect.verify(&[[groups, 1, 1, GUARD]]);
                    }
                }
                d.reset_fences(&[fence]).unwrap();
            }
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .unwrap();
            d.destroy_pipeline(program, None);
        }
        d.destroy_fence(fence, None);
        d.destroy_command_pool(commands, None);
        d.destroy_descriptor_pool(pool, None);
        d.destroy_pipeline_layout(layout, None);
        d.destroy_descriptor_set_layout(schema, None);
    }
    cases.len()
}
