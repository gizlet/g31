//! Real ICD and core compiler entry points, stopping before queue submission.
use super::*;
use creation::tests::{configured, layout, shader};
use vk::{PipelineCreationFeedbackFlags as Report, PipelineShaderStageCreateFlags as Flags};

macro_rules! spv {
    ($name:literal) => {
        include_bytes!(concat!(
            "../../../../compiler/tests/shaders/",
            $name,
            ".spv"
        ))
        .as_slice()
    };
}

const NONE: Flags = Flags::empty();
const FULL: Flags = Flags::REQUIRE_FULL_SUBGROUPS;
const VARY: Flags = Flags::ALLOW_VARYING_SUBGROUP_SIZE;
const COMPUTE: vk::ShaderStageFlags = vk::ShaderStageFlags::COMPUTE;
const FOUR: &[u8] = spv!("subgroup-4");
const SEVEN: &[u8] = spv!("subgroup-7");
const ID: &[u8] = spv!("subgroup-id");

struct Host {
    d: ash::Device,
    layout: vk::PipelineLayout,
    cache: vk::PipelineCache,
}

impl Host {
    fn new(control: bool, full: bool, data: &[u8]) -> Self {
        let d = configured(true, true, control, full);
        unsafe {
            let layout = layout(&d, false, 24);
            let cache = d
                .create_pipeline_cache(
                    &vk::PipelineCacheCreateInfo::default().initial_data(data),
                    None,
                )
                .unwrap();
            Self { d, layout, cache }
        }
    }

    fn pipeline(
        &self,
        bytes: &[u8],
        flags: Flags,
        required: &[u32],
        x: Option<u32>,
        warm: bool,
    ) -> Result<vk::Pipeline> {
        // SAFETY: each required size has its own live pNext storage. Both
        // specialization and feedback data are local to the create call.
        unsafe {
            let module = shader(&self.d, bytes);
            let mut stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(COMPUTE)
                .module(module)
                .name(c"main")
                .flags(flags);
            let mut sizes = [vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default(); 2];
            for (s, &value) in sizes[..required.len()].iter_mut().zip(required) {
                s.required_subgroup_size = value;
                stage = stage.push_next(s);
            }
            let entries = [vk::SpecializationMapEntry::default().constant_id(5).size(4)];
            let data = x.unwrap_or_default().to_ne_bytes();
            let spec = vk::SpecializationInfo::default()
                .map_entries(&entries)
                .data(&data);
            if x.is_some() {
                stage = stage.specialization_info(&spec);
            }
            let mut report = vk::PipelineCreationFeedback::default().flags(Report::VALID);
            let mut link = vk::PipelineCreationFeedbackCreateInfo::default()
                .pipeline_creation_feedback(&mut report);
            let mut info = vk::ComputePipelineCreateInfo::default()
                .layout(self.layout)
                .stage(stage)
                .push_next(&mut link);
            if warm {
                info.flags = vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
            }
            let result = self.d.create_compute_pipelines(self.cache, &[info], None);
            self.d.destroy_shader_module(module, None);
            match result {
                Ok(handles) => {
                    assert!(report.flags.contains(Report::VALID));
                    if warm {
                        assert!(
                            report
                                .flags
                                .contains(Report::APPLICATION_PIPELINE_CACHE_HIT)
                        );
                    }
                    assert!(!handles[0].is_null());
                    Ok(handles[0])
                }
                Err((handles, error)) => {
                    assert_eq!(handles, [vk::Pipeline::null()]);
                    assert!(report.flags.is_empty());
                    Err(error)
                }
            }
        }
    }

    // Address programs have their own private reflection record.
    fn check(
        &self,
        bytes: &[u8],
        flags: Flags,
        required: &[u32],
        x: Option<u32>,
        warm: bool,
    ) -> Result<Option<u32>> {
        let p = self.pipeline(bytes, flags, required, x, warm)?;
        unsafe {
            let value = match p.get().unwrap() {
                Pipeline::Compute(k) => Some(k.local_x),
                Pipeline::Address(_) => None,
                Pipeline::Graphics(_) | Pipeline::VkGraphics(_) => {
                    panic!("unexpected graphics pipeline")
                }
            };
            self.d.destroy_pipeline(p, None);
            Ok(value)
        }
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        unsafe {
            self.d.destroy_pipeline_cache(self.cache, None);
            self.d.destroy_pipeline_layout(self.layout, None);
            self.d.destroy_device(None);
        }
    }
}

#[test]
fn independent_feature_switches_are_rechecked_after_cache_import() {
    let data = {
        let h = Host::new(true, true, &[]);
        assert_eq!(
            h.check(FOUR, FULL, &[4], None, true),
            Err(vk::Result::PIPELINE_COMPILE_REQUIRED)
        );
        assert_eq!(h.check(FOUR, FULL, &[4], None, false), Ok(Some(4)));
        assert_eq!(h.check(SEVEN, VARY, &[], None, false), Ok(Some(7)));
        unsafe { h.d.get_pipeline_cache_data(h.cache).unwrap() }
    };
    for (control, full) in [(false, false), (false, true), (true, false), (true, true)] {
        let h = Host::new(control, full, &data);
        for (flags, sizes, enabled) in [
            (NONE, &[][..], true),
            (NONE, &[4], control),
            (VARY, &[], control),
            (FULL, &[], full),
            (FULL, &[4], control && full),
            (FULL | VARY, &[], control && full),
        ] {
            // The binary is identical. Device features and local size
            // validation must still run for each stage on a cache hit.
            for (bytes, local) in [(FOUR, 4), (SEVEN, 7)] {
                let expected = if !enabled {
                    Err(UNSUPPORTED)
                } else if flags.contains(FULL) && local == 7 {
                    Err(INVALID)
                } else {
                    Ok(Some(local))
                };
                assert_eq!(h.check(bytes, flags, sizes, None, true), expected);
            }
        }
    }
}

#[test]
fn required_size_chain_is_unique_and_excludes_varying_size() {
    let h = Host::new(true, true, &[]);
    assert_eq!(h.check(FOUR, NONE, &[], None, false), Ok(Some(4)));
    for bad in [0, 1, 2, 3, 5, 8, 128, u32::MAX] {
        assert_eq!(h.check(FOUR, NONE, &[bad], None, true), Err(UNSUPPORTED));
    }
    for flags in [NONE, FULL] {
        assert_eq!(h.check(FOUR, flags, &[4, 4], None, true), Err(INVALID));
        assert_eq!(h.check(FOUR, flags | VARY, &[4], None, true), Err(INVALID));
    }
    assert_eq!(
        h.check(FOUR, Flags::from_raw(1 << 31), &[], None, true),
        Err(UNSUPPORTED)
    );
    unsafe {
        // Unknown extension and cycle use readable, correctly aligned
        // storage and are deliberately submitted to the ICD without layers.
        let module = shader(&h.d, FOUR);
        let mut ext = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(4);
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(COMPUTE)
            .module(module)
            .name(c"main");
        for (ty, error) in [
            (vk::StructureType::COMMAND_POOL_CREATE_INFO, UNSUPPORTED),
            (ext.s_type, INVALID),
        ] {
            ext.s_type = ty;
            let link = &raw mut ext;
            (*link).p_next = link.cast();
            stage.p_next = link.cast();
            let info = vk::ComputePipelineCreateInfo::default()
                .layout(h.layout)
                .stage(stage);
            let (handles, result) =
                h.d.create_compute_pipelines(h.cache, &[info], None)
                    .unwrap_err();
            assert_eq!(handles, [vk::Pipeline::null()]);
            assert_eq!(result, error);
        }
        h.d.destroy_shader_module(module, None);
    }
}

#[test]
fn full_subgroups_use_the_specialized_size_in_every_compute_profile() {
    let h = Host::new(true, true, &[]);
    for (bytes, local) in [
        (spv!("mad"), Some(1)),
        (spv!("indexed-vk"), Some(7)),
        (spv!("visibility-producer"), Some(7)),
        (spv!("visibility-consumer"), Some(7)),
        (spv!("address-direct"), None),
        (spv!("address-publish"), None),
        (spv!("address-indirect"), None),
    ] {
        assert_eq!(h.check(bytes, NONE, &[4], None, false), Ok(local));
        assert_eq!(h.check(bytes, FULL, &[4], None, true), Err(INVALID));
        assert_eq!(h.check(bytes, FULL | VARY, &[], None, true), Err(INVALID));
    }
    for bytes in [
        ID,
        spv!("subgroup-id-raw"),
        spv!("subgroup-id-legacy"),
        spv!("local-size-id"),
    ] {
        for x in [1, 3, 4, 7, 8, 12, 63, 64] {
            assert_eq!(h.check(bytes, NONE, &[], Some(x), false), Ok(Some(x)));
            let expected = if x % 4 == 0 {
                Ok(Some(x))
            } else {
                Err(INVALID)
            };
            assert_eq!(h.check(bytes, FULL, &[], Some(x), true), expected);
        }
        for bad in [0, 65, u32::MAX] {
            assert_eq!(h.check(bytes, NONE, &[], Some(bad), false), Err(INVALID));
        }
    }
    for (bytes, x) in [(spv!("subgroup-barrier"), 8), (spv!("subgroup-16"), 16)] {
        assert_eq!(h.check(bytes, FULL | VARY, &[], None, false), Ok(Some(x)));
    }
    let data = unsafe { h.d.get_pipeline_cache_data(h.cache).unwrap() };
    let imported = Host::new(true, true, &data);
    assert_eq!(imported.check(ID, FULL, &[4], Some(7), true), Err(INVALID));
    assert_eq!(imported.check(ID, FULL, &[4], Some(12), true), Ok(Some(12)));
}

#[test]
fn recorder_checks_every_byte_of_the_specialized_output_stride() {
    const GROUPS: u32 = 3;
    const X: u32 = 7;
    const BYTES: u64 = GROUPS as u64 * X as u64 * 32;
    let h = Host::new(true, true, &[]);
    let d = &h.d;
    // SAFETY: CPU-backed descriptor capture only. The PFN calls own all
    // referenced objects until command recording and inspection complete.
    unsafe {
        let ty = vk::DescriptorType::STORAGE_BUFFER;
        let binding = [vk::DescriptorSetLayoutBinding::default()
            .descriptor_type(ty)
            .descriptor_count(1)
            .stage_flags(COMPUTE)];
        let schema = d
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding),
                None,
            )
            .unwrap();
        let pool = d
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&[vk::DescriptorPoolSize::default().ty(ty).descriptor_count(1)]),
                None,
            )
            .unwrap();
        let set = d
            .allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&[schema]),
            )
            .unwrap()[0];
        let commands = d
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
            .unwrap();
        let cmd = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(commands)
                    .command_buffer_count(1),
            )
            .unwrap()[0];
        let buffer = d
            .create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(BYTES + 12)
                    .usage(vk::BufferUsageFlags::STORAGE_BUFFER),
                None,
            )
            .unwrap();
        let allocation = memory::fixture(BYTES + 28);
        d.bind_buffer_memory(buffer, allocation, 16).unwrap();
        let pipeline = h.pipeline(ID, NONE, &[4], Some(X), false).unwrap();
        let record = |range| -> Result {
            let view = [vk::DescriptorBufferInfo {
                buffer,
                offset: 12,
                range,
            }];
            d.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .descriptor_type(ty)
                    .buffer_info(&view)],
                &[],
            );
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            let point = vk::PipelineBindPoint::COMPUTE;
            d.cmd_bind_descriptor_sets(cmd, point, h.layout, 0, &[set], &[]);
            d.cmd_bind_pipeline(cmd, point, pipeline);
            d.cmd_dispatch(cmd, GROUPS, 1, 1);
            d.end_command_buffer(cmd)
        };
        // The last three uint fields remain untouched but must still fit.
        for short in [BYTES / 8, BYTES - 12, BYTES - 1] {
            assert_eq!(record(short), Err(INVALID));
        }
        record(BYTES).unwrap();
        let work = queue::inspect_dispatches(&cmd.get().unwrap().stream).unwrap();
        assert_eq!(work.len(), 1);
        let dispatch = &work[0];
        let cache::Profile::Subgroup(info) = dispatch.kernel.program.profile else {
            panic!("missing subgroup executable")
        };
        assert_eq!((info.set, info.binding, info.local_x), (0, 0, X));
        assert_eq!(
            (
                dispatch.groups_x,
                dispatch.output.offset,
                dispatch.output.range
            ),
            (GROUPS, 28, BYTES)
        );
        assert_eq!(dispatch.kernel.required(GROUPS), Ok(BYTES));
        assert_eq!(dispatch.kernel.required(65535), Ok(65535 * 7 * 32));
        assert!(dispatch.push.is_empty() && dispatch.reads.is_empty());
        drop(work);
        d.destroy_command_pool(commands, None);
        d.destroy_pipeline(pipeline, None);
        d.destroy_descriptor_pool(pool, None);
        d.destroy_descriptor_set_layout(schema, None);
        d.destroy_buffer(buffer, None);
        d.free_memory(allocation, None);
    }
}
