//! Exercise actual Vulkan PFNs and the core SPIR-V compiler. Only inspect
//! accepted command snapshots, never submit the fixture to a render node.
use super::*;
use creation::tests::{arithmetic_host, shader};
use g31_abi::DotInfo;
use vk::PipelineCreationFeedbackFlags as Feedback;

macro_rules! spv {
    ($file:literal) => {
        include_bytes!(concat!(
            "../../../../compiler/tests/shaders/dot/",
            $file,
            ".spv"
        ))
        .as_slice()
    };
}
const PACKED: &[u8] = spv!("packed-vulkan1.0-opt");
const VECTOR: &[u8] = spv!("v4i32-vulkan1.3-raw");
const LEGACY: &[u8] = spv!("specialized-vulkan1.2-raw");
const ID: &[u8] = spv!("specialized-vulkan1.3-opt");
const COMPUTE: vk::ShaderStageFlags = vk::ShaderStageFlags::COMPUTE;
const STORAGE: vk::DescriptorType = vk::DescriptorType::STORAGE_BUFFER;

struct Host {
    d: ash::Device,
    cache: vk::PipelineCache,
    schema: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
}
impl Host {
    fn new(features: [bool; 4], blob: &[u8]) -> Self {
        let [dot, int8, int16, maintenance4] = features;
        let d = arithmetic_host(false, dot, int8, int16, maintenance4);
        unsafe {
            let cache = d
                .create_pipeline_cache(
                    &vk::PipelineCacheCreateInfo::default().initial_data(blob),
                    None,
                )
                .unwrap();
            let bindings = [vk::DescriptorSetLayoutBinding::default()
                .descriptor_type(STORAGE)
                .descriptor_count(1)
                .stage_flags(COMPUTE)];
            let schema = d
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
                .unwrap();
            let layout = layout(&d, schema, 0, 36);
            Self {
                d,
                cache,
                schema,
                layout,
            }
        }
    }

    fn build(
        &self,
        bytes: &[u8],
        layout: vk::PipelineLayout,
        x: Option<u32>,
        full: bool,
        warm: bool,
    ) -> Result<vk::Pipeline> {
        // SAFETY: arrays, specializations and pNext storage stay alive
        // until the pipeline is returned. The shader is destroyed eagerly.
        unsafe {
            let module = shader(&self.d, bytes);
            let mut stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(COMPUTE)
                .module(module)
                .name(c"main");
            if full {
                stage.flags = vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS;
            }
            let map = [vk::SpecializationMapEntry::default().constant_id(5).size(4)];
            let data = x.unwrap_or_default().to_ne_bytes();
            let spec = vk::SpecializationInfo::default()
                .map_entries(&map)
                .data(&data);
            if x.is_some() {
                stage = stage.specialization_info(&spec);
            }
            let mut feedback = vk::PipelineCreationFeedback::default().flags(Feedback::VALID);
            let mut chain = vk::PipelineCreationFeedbackCreateInfo::default()
                .pipeline_creation_feedback(&mut feedback);
            let mut info = vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(layout)
                .push_next(&mut chain);
            if warm {
                info.flags = vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
            }
            let result = self.d.create_compute_pipelines(self.cache, &[info], None);
            self.d.destroy_shader_module(module, None);
            match result {
                Ok(handles) => {
                    assert!(feedback.flags.contains(Feedback::VALID));
                    if warm {
                        assert!(
                            feedback
                                .flags
                                .contains(Feedback::APPLICATION_PIPELINE_CACHE_HIT)
                        );
                    }
                    assert!(!handles[0].is_null());
                    Ok(handles[0])
                }
                Err((handles, error)) => {
                    assert_eq!(handles, [vk::Pipeline::null()]);
                    assert!(feedback.flags.is_empty());
                    Err(error)
                }
            }
        }
    }

    fn inspect(&self, bytes: &[u8], x: Option<u32>, full: bool, warm: bool) -> Result<DotInfo> {
        let p = self.build(bytes, self.layout, x, full, warm)?;
        unsafe {
            let Pipeline::Compute(k) = p.get().unwrap() else {
                panic!("expected compute")
            };
            let cache::Profile::Dot(info) = k.program.profile else {
                panic!("not a dot shader")
            };
            assert_eq!(
                (info.local_x, k.local_x, info.set, info.binding),
                (x.unwrap_or(7), x.unwrap_or(7), 0, 0)
            );
            let words = 2 * (info.width * info.components).div_ceil(32) + 1;
            assert_eq!(k.bytes, 4 * words as usize);
            assert_eq!(k.push_mask(), (1 << words) - 1);
            assert_eq!(k.required(65535), Ok(65535 * u64::from(info.local_x) * 32));
            self.d.destroy_pipeline(p, None);
            Ok(info)
        }
    }

    fn export(&self) -> Vec<u8> {
        unsafe { self.d.get_pipeline_cache_data(self.cache).unwrap() }
    }
}

unsafe fn layout(
    d: &ash::Device,
    schema: vk::DescriptorSetLayout,
    offset: u32,
    size: u32,
) -> vk::PipelineLayout {
    let ranges = [vk::PushConstantRange::default()
        .stage_flags(COMPUTE)
        .offset(offset)
        .size(size)];
    unsafe {
        d.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&[schema])
                .push_constant_ranges(&ranges),
            None,
        )
        .unwrap()
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        unsafe {
            self.d.destroy_pipeline_layout(self.layout, None);
            self.d.destroy_descriptor_set_layout(self.schema, None);
            self.d.destroy_pipeline_cache(self.cache, None);
            self.d.destroy_device(None);
        }
    }
}

#[test]
fn packed_words_and_actual_vector_capabilities_remain_distinct_after_import() {
    let programs = [
        (PACKED, 8, 4, true),
        (spv!("packed-vulkan1.3-raw"), 8, 4, true),
        (spv!("packed-core"), 8, 4, true),
        (spv!("v2i8-vulkan1.0-raw"), 8, 2, false),
        (spv!("v3i8-vulkan1.2-opt"), 8, 3, false),
        (spv!("v4i8-vulkan1.3-opt"), 8, 4, false),
        (spv!("v2i16-vulkan1.1-opt"), 16, 2, false),
        (spv!("v3i16-vulkan1.2-raw"), 16, 3, false),
        (spv!("v4i16-vulkan1.3-opt"), 16, 4, false),
        (spv!("v2i32-vulkan1.0-opt"), 32, 2, false),
        (spv!("v3i32-vulkan1.1-raw"), 32, 3, false),
        (VECTOR, 32, 4, false),
    ];
    let h = Host::new([true; 4], &[]);
    for (bytes, width, n, packed) in programs {
        assert_eq!(
            h.inspect(bytes, None, false, true),
            Err(vk::Result::PIPELINE_COMPILE_REQUIRED)
        );
        let cold = h.inspect(bytes, None, false, false).unwrap();
        assert_eq!(
            (cold.width, cold.components, cold.packed, cold.maintenance4),
            (width, n, packed as u32, 0)
        );
        assert_eq!(h.inspect(bytes, None, false, true), Ok(cold));
        assert_eq!(h.inspect(bytes, None, true, true), Err(INVALID));
    }
    let data = h.export();
    drop(h);
    for flags in [
        [false, true, true, true],
        [true, false, false, false],
        [true, false, true, false],
        [true, true, false, false],
        [true, true, true, false],
    ] {
        let imported = Host::new(flags, &data);
        for (bytes, width, n, packed) in programs {
            let allowed = flags[0]
                && (packed || width == 32 || width == 8 && flags[1] || width == 16 && flags[2]);
            if allowed {
                let info = imported.inspect(bytes, None, false, true).unwrap();
                assert_eq!(
                    (info.width, info.components, info.packed),
                    (width, n, packed as u32)
                );
            } else {
                for warm in [false, true] {
                    assert_eq!(imported.inspect(bytes, None, false, warm), Err(UNSUPPORTED));
                }
            }
        }
    }
}

#[test]
fn specializing_local_size_checks_full_groups_and_maintenance4_even_after_reuse() {
    let h = Host::new([true, false, false, true], &[]);
    for bytes in [LEGACY, ID] {
        for x in [1, 4, 7, 12, 64] {
            let got = h.inspect(bytes, Some(x), false, false).unwrap();
            assert_eq!(got.maintenance4, u32::from(bytes == ID));
            let required = h.inspect(bytes, Some(x), true, true);
            if x % 4 == 0 {
                assert_eq!(required, Ok(got));
            } else {
                assert_eq!(required, Err(INVALID));
            }
        }
        for bad in [0, 65, u32::MAX] {
            assert_eq!(h.inspect(bytes, Some(bad), false, false), Err(INVALID));
        }
    }
    let data = h.export();
    drop(h);
    for m4 in [true, false] {
        let d = Host::new([true, false, false, m4], &data);
        for bytes in [ID, LEGACY] {
            if !m4 && bytes == ID {
                for warm in [true, false] {
                    assert_eq!(d.inspect(bytes, Some(4), true, warm), Err(UNSUPPORTED));
                }
            } else {
                assert_eq!(d.inspect(bytes, Some(7), true, true), Err(INVALID));
                assert_eq!(d.inspect(bytes, Some(12), true, true).unwrap().local_x, 12);
            }
        }
    }
}

#[test]
fn cached_layout_must_cover_the_complete_parameter_prefix() {
    let h = Host::new([true, true, true, false], &[]);
    for (bytes, required) in [
        (PACKED, 12),
        (spv!("v3i16-vulkan1.2-opt"), 20),
        (VECTOR, 36),
    ] {
        h.inspect(bytes, None, false, false).unwrap();
        unsafe {
            let exact = layout(&h.d, h.schema, 0, required);
            let short = layout(&h.d, h.schema, 0, required - 4);
            let shifted = layout(&h.d, h.schema, 4, required - 4);
            let p = h.build(bytes, exact, None, false, true).unwrap();
            h.d.destroy_pipeline(p, None);
            for bad in [short, shifted] {
                assert_eq!(h.build(bytes, bad, None, false, true), Err(INVALID));
            }
            for l in [exact, short, shifted] {
                h.d.destroy_pipeline_layout(l, None);
            }
        }
    }
}

#[test]
fn captured_dispatch_needs_all_words_and_even_the_final_two_guard_words() {
    const GROUPS: u32 = 3;
    const SIZE: u64 = 3 * 7 * 32;
    let h = Host::new([true, true, true, false], &[]);
    let d = &h.d;
    // SAFETY: the captured backing has no render object or native BO and
    // every snapshot is discarded before the next descriptor update.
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
                    .set_layouts(&[h.schema]),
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
        let output = d
            .create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(SIZE + 12)
                    .usage(vk::BufferUsageFlags::STORAGE_BUFFER),
                None,
            )
            .unwrap();
        let allocation = memory::fixture(SIZE + 28);
        d.bind_buffer_memory(output, allocation, 16).unwrap();

        let words = [
            0x80ff_017fu32,
            0xff00_80aa,
            0x7fff_ffff,
            1,
            2,
            3,
            4,
            5,
            0x8000_0000,
        ];
        for (bytes, n) in [(PACKED, 3), (spv!("v3i16-vulkan1.2-opt"), 5), (VECTOR, 9)] {
            let p = h.build(bytes, h.layout, None, false, false).unwrap();
            let record = |range: u64, skip: Option<usize>| -> Result {
                let view = [vk::DescriptorBufferInfo {
                    buffer: output,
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
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
                let point = vk::PipelineBindPoint::COMPUTE;
                d.cmd_bind_descriptor_sets(cmd, point, h.layout, 0, &[set], &[]);
                d.cmd_bind_pipeline(cmd, point, p);
                for (i, w) in words[..n].iter().enumerate().rev() {
                    if skip != Some(i) {
                        let mut data = w.to_ne_bytes();
                        d.cmd_push_constants(cmd, h.layout, COMPUTE, (4 * i) as u32, &data);
                        data.fill(0);
                    }
                }
                d.cmd_dispatch(cmd, GROUPS, 1, 1);
                d.end_command_buffer(cmd)
            };
            for bad in [SIZE - 8, SIZE - 1] {
                assert_eq!(record(bad, None), Err(INVALID));
            }
            for hole in 0..n {
                assert_eq!(record(SIZE, Some(hole)), Err(INVALID));
            }
            record(SIZE, None).unwrap();
            let work = queue::inspect_dispatches(&cmd.get().unwrap().stream).unwrap();
            assert_eq!(work.len(), 1);
            let call = &work[0];
            assert_eq!(
                (call.groups_x, call.output.offset, call.output.range),
                (GROUPS, 28, SIZE)
            );
            assert_eq!(call.kernel.required(GROUPS), Ok(SIZE));
            assert_eq!(
                call.push,
                &words.map(u32::to_ne_bytes).as_flattened()[..4 * n]
            );
            assert!(call.reads.is_empty());
            drop(work);
            d.destroy_pipeline(p, None);
        }
        d.destroy_command_pool(commands, None);
        d.destroy_descriptor_pool(pool, None);
        d.destroy_buffer(output, None);
        d.free_memory(allocation, None);
    }
}
