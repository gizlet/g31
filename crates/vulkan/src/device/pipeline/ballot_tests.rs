//! Host PFNs through the actual ICD and compiler. Command inspection stops
//! before submission and the storage backing cannot be submitted to a GPU.
use super::*;
use creation::tests::{ballot_host, shader};
use g31_abi::{
    BALLOT_DYNAMIC as DYNAMIC, BALLOT_EXTENDED as EXT, BALLOT_FLOAT16 as F16, BALLOT_INT8 as I8,
    BALLOT_INT16 as I16, BALLOT_INT64 as I64, BALLOT_MAINTENANCE4 as M4, BallotInfo,
};
use vk::PipelineCreationFeedbackFlags as Feedback;

const WIDE: u32 = EXT | I8 | I16 | I64 | F16;
const ALL: u32 = WIDE | M4 | DYNAMIC;
const STAGE: vk::ShaderStageFlags = vk::ShaderStageFlags::COMPUTE;
const STORAGE: vk::DescriptorType = vk::DescriptorType::STORAGE_BUFFER;

macro_rules! spv {
    ($file:literal) => {
        include_bytes!(concat!(
            "../../../../compiler/tests/shaders/ballot/",
            $file,
            ".spv"
        ))
        .as_slice()
    };
}

const FIXED: &[u8] = spv!("fixed-vulkan1.1-opt");
const RAW_FIXED: &[u8] = spv!("fixed-vulkan1.2-raw");
const RAW_CONSTANT: &[u8] = spv!("runtime-constant-vulkan1.2-raw");
const DYNAMIC_ID: &[u8] = spv!("ballot-vulkan1.2-opt");
const TYPES: &[u8] = spv!("types-vulkan1.2-opt");
const SPECIALIZED: &[u8] = spv!("specialized-vulkan1.3-opt");
const STATIC: &[u8] = spv!("static-spec-vulkan1.2-opt");

struct Host {
    d: ash::Device,
    cache: vk::PipelineCache,
    schema: vk::DescriptorSetLayout,
    both: vk::PipelineLayout,
    source: vk::PipelineLayout,
    predicate: vk::PipelineLayout,
}

impl Host {
    fn new(mask: u32, data: &[u8]) -> Self {
        let d = ballot_host(mask);
        unsafe {
            let cache = d
                .create_pipeline_cache(
                    &vk::PipelineCacheCreateInfo::default().initial_data(data),
                    None,
                )
                .unwrap();
            let binding = [vk::DescriptorSetLayoutBinding::default()
                .descriptor_type(STORAGE)
                .descriptor_count(1)
                .stage_flags(STAGE)];
            let schema = d
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding),
                    None,
                )
                .unwrap();
            let layout = |offset, size| {
                let ranges = [vk::PushConstantRange::default()
                    .stage_flags(STAGE)
                    .offset(offset)
                    .size(size)];
                d.create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&[schema])
                        .push_constant_ranges(&ranges),
                    None,
                )
                .unwrap()
            };
            let (both, source, predicate) = (layout(0, 8), layout(0, 4), layout(4, 4));
            Self {
                d,
                cache,
                schema,
                both,
                source,
                predicate,
            }
        }
    }

    fn build(
        &self,
        bytes: &[u8],
        layout: vk::PipelineLayout,
        full: bool,
        spec: Option<[u32; 2]>,
        warm: bool,
    ) -> Result<vk::Pipeline> {
        // SAFETY: the shader words and pNext targets remain live throughout
        // the create call. No shader module is retained by the test.
        unsafe {
            let module = shader(&self.d, bytes);
            let mut stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(STAGE)
                .module(module)
                .name(c"main");
            if full {
                stage.flags = vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS;
            }
            let [id, value] = spec.unwrap_or_default();
            let entries = [vk::SpecializationMapEntry::default()
                .constant_id(id)
                .size(4)];
            let value = value.to_ne_bytes();
            let values = vk::SpecializationInfo::default()
                .map_entries(&entries)
                .data(&value);
            if spec.is_some() {
                stage = stage.specialization_info(&values);
            }
            let mut report = vk::PipelineCreationFeedback::default().flags(Feedback::VALID);
            let mut link = vk::PipelineCreationFeedbackCreateInfo::default()
                .pipeline_creation_feedback(&mut report);
            let mut info = vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(layout)
                .push_next(&mut link);
            if warm {
                info.flags = vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
            }
            let result = self.d.create_compute_pipelines(self.cache, &[info], None);
            self.d.destroy_shader_module(module, None);
            match result {
                Ok(handles) => {
                    assert!(report.flags.contains(Feedback::VALID));
                    if warm {
                        assert!(
                            report
                                .flags
                                .contains(Feedback::APPLICATION_PIPELINE_CACHE_HIT)
                        );
                    }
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

    fn check(
        &self,
        bytes: &[u8],
        full: bool,
        spec: Option<[u32; 2]>,
        warm: bool,
    ) -> Result<BallotInfo> {
        let handle = self.build(bytes, self.both, full, spec, warm)?;
        unsafe {
            let Pipeline::Compute(k) = handle.get().unwrap() else {
                panic!("expected compute")
            };
            let cache::Profile::Ballot(info) = k.program.profile else {
                panic!("missing ballot info")
            };
            assert_eq!((info.set, info.binding, info.local_x), (0, 0, k.local_x));
            assert_eq!(k.push_mask(), u64::from(info.push_mask));
            assert_eq!(k.bytes, info.push_bytes as usize);
            assert_eq!(
                k.required(3),
                Ok(3 * u64::from(k.local_x) * u64::from(info.stride))
            );
            self.d.destroy_pipeline(handle, None);
            Ok(info)
        }
    }

    fn merged(&mut self) -> Vec<u8> {
        unsafe {
            let cache = self
                .d
                .create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
                .unwrap();
            self.d.merge_pipeline_caches(cache, &[self.cache]).unwrap();
            self.d.destroy_pipeline_cache(self.cache, None);
            self.cache = cache;
            self.d.get_pipeline_cache_data(cache).unwrap()
        }
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        unsafe {
            for layout in [self.both, self.source, self.predicate] {
                self.d.destroy_pipeline_layout(layout, None);
            }
            self.d.destroy_descriptor_set_layout(self.schema, None);
            self.d.destroy_pipeline_cache(self.cache, None);
            self.d.destroy_device(None);
        }
    }
}

const GROUPS: u32 = 3;
const BYTES: u64 = 3 * 8 * 128;

impl Host {
    fn record(
        &self,
        bytes: &[u8],
        layout: vk::PipelineLayout,
        range: u64,
        writes: &[(u32, u32)],
    ) -> Result<Vec<u8>> {
        self.record_with(
            bytes,
            layout,
            range,
            writes.iter().map(|&(offset, word)| (layout, offset, word)),
        )
    }

    fn record_with(
        &self,
        bytes: &[u8],
        layout: vk::PipelineLayout,
        range: u64,
        writes: impl IntoIterator<Item = (vk::PipelineLayout, u32, u32)>,
    ) -> Result<Vec<u8>> {
        let d = &self.d;
        let pipeline = self.build(bytes, layout, true, None, false)?;
        // SAFETY: the test allocation has no backing render device. Capture
        // only the descriptor and push snapshot, then drop all references.
        unsafe {
            let pool = d
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&[vk::DescriptorPoolSize::default()
                            .ty(STORAGE)
                            .descriptor_count(1)]),
                    None,
                )
                .unwrap();
            let set = d
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(&[self.schema]),
                )
                .unwrap()[0];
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
            let view = [vk::DescriptorBufferInfo {
                buffer,
                offset: 12,
                range,
            }];
            d.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .descriptor_type(STORAGE)
                    .buffer_info(&view)],
                &[],
            );
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
                .unwrap();
            let point = vk::PipelineBindPoint::COMPUTE;
            d.cmd_bind_descriptor_sets(cmd, point, layout, 0, &[set], &[]);
            d.cmd_bind_pipeline(cmd, point, pipeline);
            for (writer, offset, word) in writes {
                d.cmd_push_constants(cmd, writer, STAGE, offset, &word.to_ne_bytes());
            }
            d.cmd_dispatch(cmd, GROUPS, 1, 1);
            let snapshot = d.end_command_buffer(cmd).map(|()| {
                let calls = queue::inspect_dispatches(&cmd.get().unwrap().stream).unwrap();
                assert_eq!(calls.len(), 1);
                let call = &calls[0];
                assert_eq!(
                    (call.groups_x, call.output.offset, call.output.range),
                    (GROUPS, 28, range)
                );
                assert!(call.reads.is_empty());
                call.push.clone()
            });
            d.destroy_command_pool(commands, None);
            d.destroy_pipeline(pipeline, None);
            d.destroy_descriptor_pool(pool, None);
            d.destroy_buffer(buffer, None);
            d.free_memory(allocation, None);
            snapshot
        }
    }
}

#[test]
fn pushed_predicate_can_stand_alone_only_for_a_fixed_source() {
    let h = Host::new(DYNAMIC, &[]);
    let predicate = 0xf0e0_d0a5u32;
    let expected = [0u32.to_ne_bytes(), predicate.to_ne_bytes()];
    // VUID-VkComputePipelineCreateInfo-layout-10069 covers the entire
    // declared block. The optimized module trimmed the first member while
    // preserving offset four. All three read only the predicate word.
    for bytes in [FIXED, RAW_FIXED, RAW_CONSTANT] {
        let info = h.check(bytes, false, None, false).unwrap();
        assert_eq!(info.push_mask, 2);
        let narrow = h.record(bytes, h.predicate, BYTES, &[(4, predicate)]);
        if bytes == FIXED {
            assert_eq!(info.declared_push_mask, 2);
            assert_eq!(narrow.unwrap(), expected.as_flattened());
            assert_eq!(h.record(bytes, h.predicate, BYTES, &[]), Err(INVALID));
        } else {
            assert_eq!(info.declared_push_mask, 3);
            assert_eq!(narrow, Err(INVALID));
            assert_eq!(h.build(bytes, h.predicate, false, None, true), Err(INVALID));
        }
        assert_eq!(
            h.record(bytes, h.both, BYTES, &[(4, predicate)]).unwrap(),
            expected.as_flattened()
        );
        assert_eq!(h.record(bytes, h.both, BYTES, &[]), Err(INVALID));
        // No source word is consumed even if the application happened to
        // initialize it to a value outside the physical lane range.
        assert_eq!(
            h.record(bytes, h.both, BYTES, &[(0, u32::MAX), (4, predicate)])
                .unwrap(),
            expected.as_flattened()
        );
        assert_eq!(h.record(bytes, h.source, BYTES, &[(0, 1)]), Err(INVALID));
        assert_eq!(
            h.record(bytes, h.predicate, BYTES, &[(0, 1), (4, 2)]),
            Err(INVALID)
        );
    }
    assert_eq!(
        h.record(DYNAMIC_ID, h.predicate, BYTES, &[(4, predicate)]),
        Err(INVALID)
    );
    for missing in [&[][..], &[(0, 3)], &[(4, predicate)]] {
        assert_eq!(h.record(DYNAMIC_ID, h.both, BYTES, missing), Err(INVALID));
    }
    for bad in [4, 255, u32::MAX] {
        assert_eq!(
            h.record(DYNAMIC_ID, h.both, BYTES, &[(0, bad), (4, predicate)]),
            Err(INVALID)
        );
    }
    let relaxed = Host::new(DYNAMIC | M4, &[]);
    assert_eq!(
        relaxed
            .record(DYNAMIC_ID, relaxed.both, BYTES, &[(4, predicate)])
            .unwrap(),
        expected.as_flattened()
    );
    assert_eq!(
        relaxed.record(DYNAMIC_ID, relaxed.predicate, BYTES, &[(4, predicate)]),
        Err(INVALID)
    );
}

#[test]
fn disjoint_pushes_preserve_values_and_validate_the_last_writer_per_word() {
    for mask in [DYNAMIC, DYNAMIC | M4] {
        let h = Host::new(mask, &[]);
        let a = (h.predicate, 4, 0x8f00_beef_u32);
        let b = (h.source, 0, 2);
        let both = (h.both, 4, 0xfeed_0005_u32);
        let expected = [0_u32.to_ne_bytes(), a.2.to_ne_bytes()];
        // A distinct, non-overlapping range must not discard A's predicate.
        assert_eq!(
            h.record_with(FIXED, h.predicate, BYTES, [a, b]).unwrap(),
            expected.as_flattened()
        );
        // Updating A's word with a different range makes its last writer
        // incompatible. B cannot hide the mismatch, even with maintenance4.
        assert_eq!(
            h.record_with(FIXED, h.predicate, BYTES, [a, both, b]),
            Err(INVALID)
        );
        assert_eq!(
            h.record_with(FIXED, h.predicate, BYTES, [both, a, b])
                .unwrap(),
            expected.as_flattened()
        );
        // Both words are accessed. A compatible final write to the upper
        // word cannot repair a conflicting lower-word write.
        let lower = (h.both, 0, 3);
        assert_eq!(
            h.record_with(DYNAMIC_ID, h.both, BYTES, [lower, b, both]),
            Err(INVALID)
        );
        let restored = [lower.2.to_ne_bytes(), both.2.to_ne_bytes()];
        assert_eq!(
            h.record_with(DYNAMIC_ID, h.both, BYTES, [both, b, lower])
                .unwrap(),
            restored.as_flattened()
        );
    }
}

#[test]
fn descriptor_must_cover_the_complete_stride_including_the_final_guards() {
    let h = Host::new(ALL ^ M4, &[]);
    for (bytes, layout, range, words) in [
        (DYNAMIC_ID, h.both, BYTES, &[(4, 0xabcd_0005), (0, 3)][..]),
        (TYPES, h.source, BYTES / 2, &[(0, 3)]),
    ] {
        assert_eq!(h.record(bytes, layout, range - 1, words), Err(INVALID));
        let push = h.record(bytes, layout, range, words).unwrap();
        let expected = [3u32.to_ne_bytes(), 0xabcd_0005u32.to_ne_bytes()];
        assert_eq!(push, &expected.as_flattened()[..4 * words.len()]);
    }
    assert_eq!(h.record(TYPES, h.source, BYTES / 2, &[]), Err(INVALID));
    assert_eq!(
        h.record(TYPES, h.source, BYTES / 2, &[(0, 4)]),
        Err(INVALID)
    );
    assert_eq!(
        h.record(TYPES, h.predicate, BYTES / 2, &[(4, 0)]),
        Err(INVALID)
    );
}

#[test]
fn cached_stages_require_exact_operand_and_type_features_on_the_importing_device() {
    let stages = [
        (FIXED, 0, 2, 2),
        (RAW_FIXED, 0, 2, 3),
        // SPIR-V 1.6 can still declare literal LocalSize. Only modules
        // that actually use LocalSizeId need maintenance4.
        (spv!("fixed-vulkan1.3-opt"), 0, 2, 2),
        (STATIC, 0, 2, 2),
        (DYNAMIC_ID, DYNAMIC, 3, 3),
        // Constant propagation removes the read, but only an actual
        // OpConstant operand removes the dynamic-ID feature requirement.
        (RAW_CONSTANT, DYNAMIC, 2, 3),
        (spv!("runtime-constant-vulkan1.2-opt"), 0, 2, 2),
        (TYPES, DYNAMIC | WIDE, 1, 1),
        (spv!("types-vulkan1.3-raw"), DYNAMIC | WIDE, 1, 1),
        (spv!("specialized-vulkan1.2-opt"), DYNAMIC, 3, 3),
        (SPECIALIZED, DYNAMIC | M4, 3, 3),
    ];
    let mut h = Host::new(ALL, &[]);
    for (bytes, requires, mask, declared) in stages {
        let info = h.check(bytes, true, None, false).unwrap();
        assert_eq!(
            (
                info.requires,
                info.push_mask,
                info.declared_push_mask,
                info.local_x
            ),
            (requires, mask, declared, 8)
        );
        let shape = if mask == 1 { (64, 4) } else { (128, 8) };
        assert_eq!((info.stride, info.push_bytes), shape);
    }
    let data = h.merged();
    for (bytes, _, _, declared) in stages {
        assert_eq!(
            h.check(bytes, false, None, true)
                .unwrap()
                .declared_push_mask,
            declared
        );
    }
    drop(h);
    for mask in [
        0,
        DYNAMIC,
        ALL,
        ALL ^ DYNAMIC,
        ALL ^ M4,
        ALL ^ EXT,
        ALL ^ I8,
        ALL ^ I16,
        ALL ^ I64,
        ALL ^ F16,
    ] {
        let imported = Host::new(mask, &data);
        for (bytes, needed, read, declared) in stages {
            if needed & !mask == 0 {
                let info = imported.check(bytes, false, None, true).unwrap();
                assert_eq!(
                    (info.requires, info.push_mask, info.declared_push_mask),
                    (needed, read, declared)
                );
            } else {
                for warm in [true, false] {
                    assert_eq!(imported.check(bytes, false, None, warm), Err(UNSUPPORTED));
                }
            }
        }
    }
}

#[test]
fn specialization_is_part_of_the_key_but_full_is_checked_after_reuse() {
    let mut h = Host::new(ALL, &[]);
    for x in [1, 4, 7, 12, 64] {
        let spec = Some([5, x]);
        assert_eq!(
            h.check(SPECIALIZED, false, spec, true),
            Err(vk::Result::PIPELINE_COMPILE_REQUIRED)
        );
        assert_eq!(h.check(SPECIALIZED, false, spec, false).unwrap().local_x, x);
    }
    let data = h.merged();
    for device in [&h, &Host::new(ALL, &data)] {
        for x in [1, 4, 7, 12, 64] {
            let pipeline = device.check(SPECIALIZED, true, Some([5, x]), true);
            if x % 4 == 0 {
                assert_eq!(pipeline.unwrap().local_x, x);
            } else {
                assert_eq!(pipeline, Err(INVALID));
            }
        }
    }
    let fixed = Host::new(0, &[]);
    for lane in 0..4 {
        let info = fixed.check(STATIC, true, Some([29, lane]), false).unwrap();
        assert_eq!((info.requires, info.push_mask), (0, 2));
    }
    for invalid in [4, u32::MAX] {
        assert_eq!(
            fixed.check(STATIC, true, Some([29, invalid]), false),
            Err(INVALID)
        );
    }
    for invalid in [0, 65, u32::MAX] {
        assert_eq!(
            h.check(SPECIALIZED, false, Some([5, invalid]), false),
            Err(INVALID)
        );
    }
    for bytes in [
        spv!("nonuniform-vulkan1.2-opt"),
        spv!("nonuniform-vulkan1.3-raw"),
    ] {
        assert_eq!(h.check(bytes, false, None, false), Err(INVALID));
    }
}

#[test]
fn reflection_rejects_impossible_stride_and_read_masks() {
    let h = Host::new(ALL, &[]);
    let device = unsafe { h.d.handle().get().unwrap() };
    for bytes in [FIXED, DYNAMIC_ID, TYPES] {
        let info = h.check(bytes, true, None, false).unwrap();
        assert_eq!(ballot::validate(device, info), Ok(()));
        for malformed in [
            BallotInfo {
                stride: info.stride - 1,
                ..info
            },
            BallotInfo {
                push_bytes: info.push_bytes + 4,
                ..info
            },
            BallotInfo {
                push_mask: 4,
                ..info
            },
            BallotInfo {
                push_mask: u32::MAX,
                ..info
            },
            BallotInfo {
                declared_push_mask: 0,
                ..info
            },
            BallotInfo {
                declared_push_mask: u32::MAX,
                ..info
            },
            BallotInfo {
                requires: info.requires ^ I8,
                ..info
            },
        ] {
            assert_eq!(ballot::validate(device, malformed), Err(INVALID));
        }
    }
    let dynamic = h.check(DYNAMIC_ID, false, None, true).unwrap();
    assert_eq!(
        ballot::validate(
            device,
            BallotInfo {
                declared_push_mask: 2,
                ..dynamic
            }
        ),
        Err(INVALID)
    );
    let fixed = h.check(FIXED, false, None, true).unwrap();
    for bad in [0, 1, 3] {
        assert_eq!(
            ballot::validate(
                device,
                BallotInfo {
                    push_mask: bad,
                    ..fixed
                }
            ),
            Err(INVALID)
        );
    }
}
