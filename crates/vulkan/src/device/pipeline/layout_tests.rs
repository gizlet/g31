//! Compile the same declarations through the ICD and the actual core ABI.
//! Command inspection ends before execution. The test BO has no render fd.
use super::*;
use creation::tests::{fixture, shader};
use vk::{DescriptorType as Ty, PipelineCreationFeedbackFlags as Feedback};

const STAGE: vk::ShaderStageFlags = vk::ShaderStageFlags::COMPUTE;
const CACHED: vk::PipelineCreateFlags = vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
const BLOCK: &[u8] = include_bytes!(
    "../../../../compiler/tests/shaders/standard-layout/uint4-std430-vulkan1.2-opt.spv"
);

struct Host {
    d: ash::Device,
    cache: vk::PipelineCache,
    schema: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    ty: Ty,
    count: u32,
}
impl Host {
    fn new(enabled: bool, data: &[u8], ty: Ty, count: u32) -> Self {
        Self::configured(enabled, false, data, ty, count)
    }

    fn configured(enabled: bool, robust: bool, data: &[u8], ty: Ty, count: u32) -> Self {
        let d = fixture(true, true, |d, _| {
            d.arithmetic.standard_layout = enabled;
            d.inline = true;
            d.robust = robust;
        });
        let bindings = [(0, Ty::STORAGE_BUFFER, 1), (3, ty, count)].map(|(index, kind, n)| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(index)
                .descriptor_type(kind)
                .descriptor_count(n)
                .stage_flags(STAGE)
        });
        // SAFETY: this host fixture owns the handles and all backing arrays.
        unsafe {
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
            let cache = d
                .create_pipeline_cache(
                    &vk::PipelineCacheCreateInfo::default().initial_data(data),
                    None,
                )
                .unwrap();
            Self {
                d,
                cache,
                schema,
                layout,
                ty,
                count,
            }
        }
    }

    fn pipeline(&self, bytes: &[u8], hot: bool) -> Result<vk::Pipeline> {
        // SAFETY: all PFN inputs live through creation, including feedback.
        unsafe {
            let module = shader(&self.d, bytes);
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(STAGE)
                .module(module)
                .name(c"main");
            let mut report = vk::PipelineCreationFeedback::default();
            let mut feedback = vk::PipelineCreationFeedbackCreateInfo::default()
                .pipeline_creation_feedback(&mut report);
            let mut info = vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(self.layout)
                .push_next(&mut feedback);
            if hot {
                info.flags = CACHED;
            }
            let result = self.d.create_compute_pipelines(self.cache, &[info], None);
            self.d.destroy_shader_module(module, None);
            match result {
                Ok(handles) => {
                    assert!(report.flags.contains(Feedback::VALID));
                    if hot {
                        assert!(
                            report
                                .flags
                                .contains(Feedback::APPLICATION_PIPELINE_CACHE_HIT)
                        );
                    }
                    Ok(handles[0])
                }
                Err((handles, e)) => {
                    assert_eq!(handles, [vk::Pipeline::null()]);
                    assert!(report.flags.is_empty());
                    Err(e)
                }
            }
        }
    }

    fn check(&self, bytes: &[u8], hot: bool) -> Result<bool> {
        let pipeline = self.pipeline(bytes, hot)?;
        unsafe {
            let Pipeline::Compute(k) = pipeline.get().unwrap() else {
                panic!()
            };
            let compact = match k.program.profile {
                cache::Profile::Standard => false,
                cache::Profile::CompactUniform => true,
                _ => panic!("unexpected pipeline profile"),
            };
            assert_eq!((k.local_x, k.set, k.bytes, k.uniforms.len()), (7, 0, 0, 2));
            assert!(
                k.uniforms
                    .iter()
                    .all(|word| (word.set, word.binding) == (0, 3))
            );
            self.d.destroy_pipeline(pipeline, None);
            Ok(compact)
        }
    }

    fn merge(&mut self) -> Vec<u8> {
        unsafe {
            let dst = self
                .d
                .create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
                .unwrap();
            self.d.merge_pipeline_caches(dst, &[self.cache]).unwrap();
            self.d.destroy_pipeline_cache(self.cache, None);
            self.cache = dst;
            self.d.get_pipeline_cache_data(dst).unwrap()
        }
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        unsafe {
            self.d.destroy_pipeline_cache(self.cache, None);
            self.d.destroy_pipeline_layout(self.layout, None);
            self.d.destroy_descriptor_set_layout(self.schema, None);
            self.d.destroy_device(None);
        }
    }
}

#[test]
fn compact_feature_depends_on_the_entire_declared_uniform_graph() {
    let on = Host::new(true, &[], Ty::UNIFORM_BUFFER, 1);
    let off = Host::new(false, &[], Ty::UNIFORM_BUFFER, 1);
    let mut totals = [0; 3];
    for env in ["1.1", "1.2", "1.3"] {
        for mode in ["raw", "opt"] {
            for name in [
                "uint4", "uvec2", "nested", "rows", "tail", "straddle", "scalar", "aligned",
                "latent",
            ] {
                for layout in ["std140", "std430", "scalar"] {
                    if layout == "scalar" && name != "straddle" {
                        continue;
                    }
                    let file = format!("{name}-{layout}-vulkan{env}-{mode}.spv");
                    let bytes = std::fs::read(format!(
                        "{}/../compiler/tests/shaders/standard-layout/{file}",
                        env!("CARGO_MANIFEST_DIR")
                    ))
                    .unwrap();
                    if layout == "scalar" {
                        for d in [&on, &off] {
                            assert_eq!(d.check(&bytes, false), Err(INVALID), "{file}");
                        }
                        totals[2] += 1;
                        continue;
                    }
                    let compact = layout == "std430"
                        && match name {
                            "scalar" | "aligned" => false,
                            "latent" => mode == "raw",
                            _ => true,
                        };
                    assert_eq!(on.check(&bytes, false), Ok(compact), "{file}");
                    assert_eq!(
                        off.check(&bytes, false),
                        if compact { Err(UNSUPPORTED) } else { Ok(false) },
                        "{file}"
                    );
                    totals[usize::from(compact)] += 1;
                }
            }
        }
    }
    assert_eq!(totals, [69, 39, 6]);
}

#[test]
fn mixed_cache_import_skips_only_disabled_entries_and_rechecks_merged_hits() {
    const BEFORE: &[u8] = include_bytes!(
        "../../../../compiler/tests/shaders/standard-layout/uint4-std140-vulkan1.2-opt.spv"
    );
    const AFTER: &[u8] = include_bytes!(
        "../../../../compiler/tests/shaders/standard-layout/latent-std430-vulkan1.2-opt.spv"
    );
    const LATENT: &[u8] = include_bytes!(
        "../../../../compiler/tests/shaders/standard-layout/latent-std430-vulkan1.2-raw.spv"
    );
    let mut producer = Host::new(true, &[], Ty::UNIFORM_BUFFER, 1);
    let cases = [
        (BEFORE, false),
        (BLOCK, true),
        (LATENT, true),
        (AFTER, false),
    ];
    for (bytes, required) in cases {
        assert_eq!(producer.check(bytes, false), Ok(required));
    }
    let data = producer.merge();
    let mut disabled = Host::new(false, &data, Ty::INLINE_UNIFORM_BLOCK, 256);
    let _ = disabled.merge();
    let enabled = Host::new(true, &data, Ty::UNIFORM_BUFFER_DYNAMIC, 1);
    for (bytes, required) in cases {
        assert_eq!(producer.check(bytes, true), Ok(required));
        assert_eq!(enabled.check(bytes, true), Ok(required));
        if required {
            assert_eq!(
                disabled.check(bytes, true),
                Err(vk::Result::PIPELINE_COMPILE_REQUIRED)
            );
            assert_eq!(disabled.check(bytes, false), Err(UNSUPPORTED));
        } else {
            assert_eq!(disabled.check(bytes, true), Ok(false));
        }
    }
    // Exercise the internal hit gate with a stricter compiler policy and
    // a real cached executable. Cross-device caches cannot enter the public
    // API, so do not pass a foreign handle to a Vulkan command.
    unsafe {
        let merged = cache::resolve(producer.d.handle(), producer.cache).unwrap();
        let logical = disabled.d.handle().get().unwrap();
        for (bytes, compact) in cases {
            let words: Vec<_> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_le_bytes)
                .collect();
            let key = cache::Key::compute(&words, c"main", &[]).unwrap();
            let hit = cache::obtain(logical, merged, key, CACHED).map(|(_, hit)| hit);
            assert_eq!(hit, if compact { Err(UNSUPPORTED) } else { Ok(true) });
        }
    }
    // Re-exporting the filtered cache must not resurrect a skipped entry.
    let filtered = Host::new(true, &disabled.merge(), Ty::UNIFORM_BUFFER, 1);
    for (bytes, compact) in cases {
        assert_eq!(
            filtered.check(bytes, true),
            if compact {
                Err(vk::Result::PIPELINE_COMPILE_REQUIRED)
            } else {
                Ok(false)
            }
        );
    }
}

impl Host {
    fn record(&self, range: u64) -> Result {
        self.capture(BLOCK, range)
    }

    fn capture(&self, shader_bytes: &[u8], range: u64) -> Result {
        const BASE: u64 = 64;
        const OFFSET: u64 = 128;
        const WORDS: [u32; 4] = [0xdeadbeef, 0xfffffff9, 0x5a5a5a5a, 0x80000017];
        let d = &self.d;
        let pipeline = self.pipeline(shader_bytes, false)?;
        let inline = self.ty == Ty::INLINE_UNIFORM_BLOCK;
        let delta = (self.ty == Ty::UNIFORM_BUFFER_DYNAMIC).then_some(32u32);
        // SAFETY: inert allocation, retained through capture. Inspect only
        // the packed inline data or deferred BO windows, never execute them.
        unsafe {
            let sizes = [(Ty::STORAGE_BUFFER, 1), (self.ty, self.count)].map(|(ty, count)| {
                vk::DescriptorPoolSize::default()
                    .ty(ty)
                    .descriptor_count(count)
            });
            let mut next = vk::DescriptorPoolInlineUniformBlockCreateInfo::default()
                .max_inline_uniform_block_bindings(1);
            let mut create = vk::DescriptorPoolCreateInfo::default()
                .max_sets(1)
                .pool_sizes(&sizes);
            if inline {
                create = create.push_next(&mut next);
            }
            let pool = d.create_descriptor_pool(&create, None).unwrap();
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
                    &vk::BufferCreateInfo::default().size(256).usage(
                        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::UNIFORM_BUFFER,
                    ),
                    None,
                )
                .unwrap();
            let memory = memory::fixture(BASE + 256);
            d.bind_buffer_memory(buffer, memory, BASE).unwrap();
            let output = [vk::DescriptorBufferInfo {
                buffer,
                offset: 12,
                range: 84,
            }];
            let input = [vk::DescriptorBufferInfo {
                buffer,
                offset: OFFSET,
                range,
            }];
            let mut bytes = WORDS.map(u32::to_ne_bytes);
            let mut payload =
                vk::WriteDescriptorSetInlineUniformBlock::default().data(bytes.as_flattened());
            let param = vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(3)
                .descriptor_type(self.ty);
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .descriptor_type(Ty::STORAGE_BUFFER)
                    .buffer_info(&output),
                if inline {
                    param.descriptor_count(16).push_next(&mut payload)
                } else {
                    param.buffer_info(&input)
                },
            ];
            d.update_descriptor_sets(&writes, &[]);
            bytes.fill([0; 4]);
            std::hint::black_box(bytes);
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
                .unwrap();
            let point = vk::PipelineBindPoint::COMPUTE;
            d.cmd_bind_descriptor_sets(cmd, point, self.layout, 0, &[set], delta.as_slice());
            d.cmd_bind_pipeline(cmd, point, pipeline);
            d.cmd_dispatch(cmd, 3, 1, 1);
            let result = d.end_command_buffer(cmd).map(|()| {
                // An executable can be admitted repeatedly. Both captures
                // must retain the same effective offsets and zeroed tail.
                let stream = &cmd.get().unwrap().stream;
                let first = queue::inspect_dispatches(stream).unwrap();
                let second = queue::inspect_dispatches(stream).unwrap();
                for calls in [first, second] {
                    let [call] = calls.as_slice() else {
                        panic!("expected one dispatch")
                    };
                    assert_eq!(
                        (call.groups_x, call.output.offset, call.output.range),
                        (3, BASE + 12, 84)
                    );
                    if inline {
                        assert!(call.reads.is_empty());
                        assert_eq!(
                            call.push,
                            [WORDS[1], WORDS[3]].map(u32::to_ne_bytes).as_flattened()
                        );
                    } else {
                        assert_eq!(
                            call.reads.len(),
                            usize::from(range >= 8) + usize::from(range >= 16)
                        );
                        assert_eq!(call.push, [0; 8]);
                        for (i, (at, view)) in call.reads.iter().enumerate() {
                            let start = BASE + OFFSET + u64::from(delta.unwrap_or(0));
                            assert_eq!(
                                (*at, view.offset, view.range),
                                (i * 4, start + [4, 12][i], 4)
                            );
                            assert!(Arc::ptr_eq(&view.memory, &call.output.memory));
                        }
                    }
                }
            });
            d.destroy_command_pool(commands, None);
            d.destroy_pipeline(pipeline, None);
            d.destroy_descriptor_pool(pool, None);
            d.destroy_buffer(buffer, None);
            d.free_memory(memory, None);
            result
        }
    }
}

#[test]
fn compact_reads_require_the_last_word_after_each_descriptor_base() {
    for ty in [Ty::UNIFORM_BUFFER, Ty::UNIFORM_BUFFER_DYNAMIC] {
        let host = Host::new(true, &[], ty, 1);
        assert_eq!(host.record(16), Ok(()));
        assert_eq!(host.record(15), Err(INVALID));
    }
    // Inline binding counts are byte counts and must be multiples of 4.
    let inline = Host::new(true, &[], Ty::INLINE_UNIFORM_BLOCK, 16);
    assert_eq!(inline.record(16), Ok(()));
    let short = Host::new(true, &[], Ty::INLINE_UNIFORM_BLOCK, 12);
    assert_eq!(short.check(BLOCK, false), Err(INVALID));
}

// Grow the active array, append an unused array at a distant offset or
// add an unused scalar in the ordinary (no compact feature) profile.
// All three forms retain exactly two reads, at byte offsets 4 and 12.
#[derive(Clone, Copy)]
enum Growth {
    ActiveArray,
    InactiveArray,
    InactiveScalar,
}
fn sized_block(bytes: u32, growth: Growth) -> Vec<u8> {
    const PLAIN: &[u8] = include_bytes!(
        "../../../../compiler/tests/shaders/standard-layout/scalar-std140-vulkan1.2-opt.spv"
    );
    let plain = matches!(growth, Growth::InactiveScalar);
    let mut w: Vec<_> = if plain { PLAIN } else { BLOCK }
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    let mut i = 5;
    let mut array = 0;
    let mut length = 0;
    let mut block = 0;
    let mut decoration = 0;
    while i < w.len() {
        let n = (w[i] >> 16) as usize;
        match (w[i] as u16, n) {
            (28, 4) => {
                array = w[i + 1];
                length = w[i + 3];
            }
            (30, 3) if array != 0 && w[i + 2] == array => block = i,
            (30, 4) if plain => block = i,
            (72, 5) if plain && w[i + 3] == 35 && w[i + 2] == 1 => w[i + 4] = 12,
            (71, _) if decoration == 0 => decoration = i,
            _ => (),
        }
        i += n;
    }
    assert!(decoration != 0 && block != 0);
    if plain {
        let ty = w[block + 1];
        let first = (decoration..block)
            .find(|&i| w[i] == 5 << 16 | 72 && w[i + 1..i + 4] == [ty, 0, 35])
            .unwrap();
        w[first + 4] = 4;
        w[block] = 5 << 16 | 30;
        w.insert(block + 4, w[block + 2]);
        w.splice(decoration..decoration, [5 << 16 | 72, ty, 2, 35, bytes - 4]);
    } else if matches!(growth, Growth::InactiveArray) {
        let ty = w[block + 1];
        w[block] = 4 << 16 | 30;
        w.insert(block + 3, array);
        w.splice(
            decoration..decoration,
            [5 << 16 | 72, ty, 1, 35, bytes - 16],
        );
    } else {
        let mut i = 5;
        while i < block {
            if w[i] == 4 << 16 | 43 && w[i + 2] == length {
                assert_eq!(w[i + 3], 4);
                w[i + 3] = bytes / 4;
                break;
            }
            i += (w[i] >> 16) as usize;
        }
        assert!(i < block);
    }
    w.into_iter().flat_map(u32::to_le_bytes).collect()
}

#[test]
fn declared_limits_survive_merge_import_and_robust_descriptor_replay() {
    // Warm both legal inline sizes and UBO-only sizes together. Even an
    // executable compiled before layout rejection must be rechecked on hit.
    for growth in [
        Growth::ActiveArray,
        Growth::InactiveArray,
        Growth::InactiveScalar,
    ] {
        let compact = !matches!(growth, Growth::InactiveScalar);
        let [small, inline_over, full, buffer_over] =
            [256, 260, 16384, 16388].map(|size| sized_block(size, growth));
        let mut producer = Host::new(true, &[], Ty::UNIFORM_BUFFER, 1);
        for code in [&small, &inline_over, &full] {
            assert_eq!(producer.check(code, false), Ok(compact));
        }
        assert_eq!(producer.check(&buffer_over, false), Err(INVALID));
        let mixed = producer.merge();
        for robust in [false, true] {
            for ty in [
                Ty::UNIFORM_BUFFER,
                Ty::UNIFORM_BUFFER_DYNAMIC,
                Ty::INLINE_UNIFORM_BLOCK,
            ] {
                let inline = ty == Ty::INLINE_UNIFORM_BLOCK;
                let mut h =
                    Host::configured(compact, robust, &mixed, ty, if inline { 256 } else { 1 });
                for _ in 0..2 {
                    assert_eq!(h.check(&small, true), Ok(compact));
                    for code in [&inline_over, &full] {
                        assert_eq!(
                            h.check(code, true),
                            if inline { Err(INVALID) } else { Ok(compact) }
                        );
                    }
                    assert_eq!(h.check(&buffer_over, true), Err(INVALID));
                    h.merge();
                }
                // A short bound UBO and an oversized *declaration* are
                // independent. Only the former is affected by robustness.
                if inline {
                    assert_eq!(h.capture(&small, 16), Ok(()));
                    assert_eq!(h.capture(&inline_over, 16), Err(INVALID));
                } else {
                    assert_eq!(h.capture(&full, 16), Ok(()));
                    assert_eq!(
                        h.capture(&full, 15),
                        if robust { Ok(()) } else { Err(INVALID) }
                    );
                    assert_eq!(h.capture(&buffer_over, 16), Err(INVALID));
                }
                let cold = Host::configured(compact, robust, &[], ty, if inline { 256 } else { 1 });
                assert_eq!(
                    cold.check(if inline { &inline_over } else { &buffer_over }, false),
                    Err(INVALID)
                );
            }
        }
    }
}
