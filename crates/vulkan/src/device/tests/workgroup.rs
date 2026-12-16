//! Negative workgroup cases use only the host ICD and linked compiler. A
//! shader requiring a disabled feature must never reach the reference ICD.
use super::*;
use pipeline::creation::tests::{fixture, shader};

const FIXED: &[u8] =
    include_bytes!("../../../../compiler/tests/shaders/workgroup/wls-vulkan1.3-opt.spv");
const LEGACY: &[u8] =
    include_bytes!("../../../../compiler/tests/shaders/workgroup/specialized-vulkan1.2-opt.spv");
const LOCAL_ID: &[u8] =
    include_bytes!("../../../../compiler/tests/shaders/workgroup/specialized-vulkan1.3-raw.spv");

struct Host {
    d: ash::Device,
    cache: vk::PipelineCache,
    schema: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
}
impl Host {
    fn new(enabled: bool, m4: bool, robust: bool, data: &[u8]) -> Self {
        let d = fixture(true, m4, |d, _| {
            d.zero_workgroup = enabled;
            d.robust = robust;
        });
        // SAFETY: descriptor arrays and initial cache bytes are valid for the call.
        unsafe {
            let cache = d
                .create_pipeline_cache(
                    &vk::PipelineCacheCreateInfo::default().initial_data(data),
                    None,
                )
                .unwrap();
            let bindings = [vk::DescriptorSetLayoutBinding::default()
                .descriptor_count(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)];
            let schema = d
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
                .unwrap();
            let ranges = [vk::PushConstantRange::default()
                .size(4)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)];
            let layout = d
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&[schema])
                        .push_constant_ranges(&ranges),
                    None,
                )
                .unwrap();
            Self {
                d,
                cache,
                schema,
                layout,
            }
        }
    }

    fn pipeline(&self, code: &[u8], local: Option<u32>, hit: bool) -> Result<vk::Pipeline> {
        // SAFETY: specialization data is live until pipeline creation returns.
        unsafe {
            let module = shader(&self.d, code);
            let entries = [vk::SpecializationMapEntry::default().constant_id(5).size(4)];
            let bytes = local.unwrap_or_default().to_ne_bytes();
            let spec = vk::SpecializationInfo::default()
                .map_entries(&entries)
                .data(&bytes);
            let mut stage = vk::PipelineShaderStageCreateInfo::default()
                .module(module)
                .stage(vk::ShaderStageFlags::COMPUTE)
                .name(c"main");
            if local.is_some() {
                stage = stage.specialization_info(&spec);
            }
            let mut info = vk::ComputePipelineCreateInfo::default()
                .layout(self.layout)
                .stage(stage);
            if hit {
                info.flags = vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
            }
            let got = self.d.create_compute_pipelines(self.cache, &[info], None);
            self.d.destroy_shader_module(module, None);
            got.map(|v| v[0]).map_err(|(handles, error)| {
                assert_eq!(handles, [vk::Pipeline::null()]);
                error
            })
        }
    }
    fn check(&self, code: &[u8], local: Option<u32>, hit: bool) -> Result {
        let handle = self.pipeline(code, local, hit)?;
        unsafe {
            let pipeline::Pipeline::Compute(k) = handle.get().unwrap() else {
                panic!()
            };
            assert_eq!(
                (k.local_x, k.bytes, k.set, k.indexed),
                (local.unwrap_or(7), 4, 0, true)
            );
            self.d.destroy_pipeline(handle, None)
        }
        Ok(())
    }

    fn record(&self, local: Option<u32>, groups: u32, range: u64) -> Result {
        let d = &self.d;
        let pipeline = self.pipeline(if local.is_some() { LEGACY } else { FIXED }, local, false)?;
        // SAFETY: this backing has no GPU object. Stop at command inspection.
        unsafe {
            let pool = d
                .create_command_pool(&vk::CommandPoolCreateInfo::default(), None)
                .unwrap();
            let cmd = d
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .command_buffer_count(1),
                )
                .unwrap()[0];
            let sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)];
            let descriptors = d
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&sizes),
                    None,
                )
                .unwrap();
            let set = d
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(descriptors)
                        .set_layouts(&[self.schema]),
                )
                .unwrap()[0];
            let buffer = d
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(256)
                        .usage(vk::BufferUsageFlags::STORAGE_BUFFER),
                    None,
                )
                .unwrap();
            let memory = memory::fixture(320);
            d.bind_buffer_memory(buffer, memory, 64).unwrap();
            let view = [vk::DescriptorBufferInfo {
                buffer,
                offset: 28,
                range,
            }];
            d.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&view)],
                &[],
            );
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
                .unwrap();
            let point = vk::PipelineBindPoint::COMPUTE;
            d.cmd_bind_pipeline(cmd, point, pipeline);
            d.cmd_bind_descriptor_sets(cmd, point, self.layout, 0, &[set], &[]);
            let mut push = 0xffff_fff1u32.to_ne_bytes();
            d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
            push.fill(0);
            std::hint::black_box(push);
            d.cmd_dispatch(cmd, groups, 1, 1);
            let res = d.end_command_buffer(cmd).map(|()| {
                let stream = &cmd.get().unwrap().stream;
                for _ in 0..2 {
                    let calls = queue::inspect_dispatches(stream).unwrap();
                    if groups == 0 {
                        assert!(calls.is_empty());
                    } else {
                        let [call] = calls.as_slice() else { panic!() };
                        assert_eq!(
                            (call.groups_x, call.offset(), call.push.as_slice()),
                            (groups, 92, 0xffff_fff1u32.to_ne_bytes().as_slice())
                        );
                    }
                }
            });
            d.destroy_command_pool(pool, None);
            d.destroy_descriptor_pool(descriptors, None);
            d.destroy_buffer(buffer, None);
            d.free_memory(memory, None);
            d.destroy_pipeline(pipeline, None);
            res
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
fn imported_workgroup_programs_keep_initializer_and_local_size_feature_gates() {
    let host = Host::new(true, true, false, &[]);
    host.check(FIXED, None, false).unwrap();
    host.check(LEGACY, Some(7), false).unwrap();
    for x in 1..=64 {
        host.check(LOCAL_ID, Some(x), false).unwrap();
    }
    for bad in [0, 65, u32::MAX] {
        assert_eq!(host.check(LOCAL_ID, Some(bad), false), Err(INVALID));
    }
    let blob = unsafe { host.d.get_pipeline_cache_data(host.cache).unwrap() };
    for enabled in [false, true] {
        for m4 in [false, true] {
            let receiver = Host::new(enabled, m4, true, &blob);
            for (code, local, needs_m4) in [
                (FIXED, None, false),
                (LEGACY, Some(7), false),
                (LOCAL_ID, Some(1), true),
                (LOCAL_ID, Some(64), true),
            ] {
                for cached in [true, false] {
                    let required = enabled && (!needs_m4 || m4);
                    assert_eq!(
                        receiver.check(code, local, cached),
                        if required { Ok(()) } else { Err(UNSUPPORTED) }
                    );
                }
            }
        }
    }
}

#[test]
fn workgroup_cache_distinguishes_default_size_and_specialization_inputs() {
    let host = Host::new(true, true, false, &[]);
    for code in [LEGACY, LOCAL_ID] {
        // Omitting the specialization and explicitly passing the default
        // produce the same grid but use distinct shader input keys.
        for local in [None, Some(7), Some(3), Some(33)] {
            assert_eq!(
                host.check(code, local, true),
                Err(vk::Result::PIPELINE_COMPILE_REQUIRED)
            );
            host.check(code, local, false).unwrap();
            host.check(code, local, true).unwrap();
        }
    }
    let data = unsafe { host.d.get_pipeline_cache_data(host.cache).unwrap() };
    drop(host);
    let restored = Host::new(true, true, true, &data);
    for code in [LOCAL_ID, LEGACY] {
        for local in [Some(33), None, Some(3), Some(7)] {
            restored.check(code, local, true).unwrap();
        }
        assert_eq!(
            restored.check(code, Some(32), true),
            Err(vk::Result::PIPELINE_COMPILE_REQUIRED)
        );
    }
}

#[test]
fn truncating_a_peer_record_requires_robust_access() {
    for robust in [false, true] {
        let host = Host::new(true, false, robust, &[]);
        let short = if robust { Ok(()) } else { Err(INVALID) };
        for local in [None, Some(1), Some(3), Some(9)] {
            let full = 3 * u64::from(local.unwrap_or(7u32)) * 8;
            assert_eq!(host.record(local, 3, full), Ok(()));
            assert_eq!(host.record(local, 3, 228), Ok(()));
            for range in [1, 4, 7, 8, full - 4, full - 1] {
                assert_eq!(host.record(local, 3, range), short);
            }
        }
        assert_eq!(host.record(None, 3, 0), Err(INVALID));
        // Robust access does not relax the bounds of the binding itself.
        assert_eq!(host.record(None, 3, 229), Err(INVALID));
        assert_eq!(host.record(Some(64), 0, 1), Ok(()));
        assert_eq!(host.record(Some(64), 65535, 1), short);
        assert_eq!(host.record(Some(64), 65536, 1), Err(UNSUPPORTED));
    }
}
