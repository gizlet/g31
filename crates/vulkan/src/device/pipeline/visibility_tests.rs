//! Host-only Vulkan entry points. The ABI token is used for compilation
//! and reflection, and queue inspection stops before GPU execution.
use super::*;
use creation::tests::{layout, shader};
use vk::{PipelineCreateFlags as Flags, PipelineCreationFeedbackFlags as Report};

const PRODUCER: &[u8] =
    include_bytes!("../../../../compiler/tests/shaders/visibility-producer.spv");
const CONSUMER: &[u8] =
    include_bytes!("../../../../compiler/tests/shaders/visibility-consumer.spv");
const FAMILY: &[u8] =
    include_bytes!("../../../../compiler/tests/shaders/visibility-producer-family.spv");
const FAMILY_READ: &[u8] =
    include_bytes!("../../../../compiler/tests/shaders/visibility-consumer-family.spv");
const INDEXED: &[u8] = include_bytes!("../../../../compiler/tests/shaders/indexed-vk.spv");
macro_rules! scoped {
    ($name:literal) => {
        include_bytes!(concat!(
            "../../../../compiler/tests/shaders/visibility-",
            $name,
            ".spv"
        ))
    };
}
const ALL: [(&[u8], bool, bool); 12] = [
    (PRODUCER, true, true),
    (CONSUMER, false, true),
    (FAMILY, true, false),
    (FAMILY_READ, false, false),
    (scoped!("producer-raw"), true, true),
    (scoped!("consumer-raw"), false, true),
    (scoped!("producer-family-raw"), true, false),
    (scoped!("consumer-family-raw"), false, false),
    (scoped!("producer-barrier"), true, true),
    (scoped!("consumer-barrier"), false, true),
    (scoped!("producer-family-barrier"), true, false),
    (scoped!("consumer-family-barrier"), false, false),
];
const COMPUTE: vk::ShaderStageFlags = vk::ShaderStageFlags::COMPUTE;
const GROUPS: u32 = 3;
const RECORD_BYTES: u64 = GROUPS as u64 * 7 * 16;
const PUSH: [u32; 3] = [0xffff_fff9, 23, 0x8000_0043];

fn host(enabled: bool, device_scope: bool) -> ash::Device {
    // SAFETY: the static tables live for the process. The null native
    // token is permitted for close and never reaches a submit callback.
    unsafe {
        let api = g31_abi::resolve(g31_core::g31_get_api_v1, g31_abi::VISIBILITY_FEATURES).unwrap();
        let render = Arc::new(queue::Render {
            api,
            device: ptr::null_mut(),
        });
        let mut logical = Logical::new(
            queue::Queue::from_render(render, 4).unwrap(),
            &*(api.compute)(),
            false,
            true,
        );
        logical.cache_control = true;
        if enabled {
            logical.memory_model = Some(api.compute_visibility().unwrap());
        }
        logical.device_scope = device_scope;
        let handle = vk::Device::new_handle(
            logical,
            Allocator::default(),
            vk::SystemAllocationScope::DEVICE,
        )
        .unwrap();
        ash::Device::load_with(
            |name| proc_addr(handle, name.as_ptr()).map_or(ptr::null(), |f| f as *const c_void),
            handle,
        )
    }
}
unsafe fn application_cache(api: &ash::Device, bytes: &[u8]) -> vk::PipelineCache {
    unsafe {
        api.create_pipeline_cache(
            &vk::PipelineCacheCreateInfo::default().initial_data(bytes),
            None,
        )
        .unwrap()
    }
}
unsafe fn build(
    api: &ash::Device,
    cache: vk::PipelineCache,
    layout: vk::PipelineLayout,
    bytes: &[u8],
    only_hit: bool,
) -> Result<vk::Pipeline> {
    // SAFETY: all input arrays and feedback storage stay valid through
    // the PFN call. Module destruction exercises pipeline code ownership.
    unsafe {
        let module = shader(api, bytes);
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(COMPUTE)
            .module(module)
            .name(c"main");
        let mut feedback = vk::PipelineCreationFeedback::default().flags(Report::VALID);
        let mut detail = vk::PipelineCreationFeedbackCreateInfo::default()
            .pipeline_creation_feedback(&mut feedback);
        let mut info = vk::ComputePipelineCreateInfo::default()
            .layout(layout)
            .stage(stage)
            .push_next(&mut detail);
        if only_hit {
            info = info.flags(Flags::FAIL_ON_PIPELINE_COMPILE_REQUIRED);
        }
        let result = api.create_compute_pipelines(cache, &[info], None);
        api.destroy_shader_module(module, None);
        match result {
            Ok(p) => {
                assert_eq!(
                    feedback.flags.as_raw(),
                    if only_hit {
                        (Report::VALID | Report::APPLICATION_PIPELINE_CACHE_HIT).as_raw()
                    } else {
                        Report::VALID.as_raw()
                    }
                );
                assert!(!p[0].is_null());
                Ok(p[0])
            }
            Err((handles, err)) => {
                assert_eq!(handles, [vk::Pipeline::null()]);
                assert!(feedback.flags.is_empty());
                Err(err)
            }
        }
    }
}
unsafe fn kernel<'a>(p: vk::Pipeline) -> &'a Kernel {
    let Pipeline::Compute(k) = (unsafe { p.get() }).unwrap() else {
        panic!("not a compute handle")
    };
    k
}
fn check_profile(k: &Kernel, producer: bool, device_scope: bool) {
    let cache::Profile::Visibility(info) = k.program.profile else {
        panic!("incorrect pipeline profile")
    };
    assert_eq!((info.set, info.binding, info.local_x), (0, 0, 7));
    assert_eq!(
        (info.producer, info.device_scope),
        (producer as u32, device_scope as u32)
    );
    assert_eq!(
        (k.indexed, k.local_x, k.bytes),
        (true, 7, if producer { 12 } else { 0 })
    );
    assert_eq!(k.required(GROUPS), Ok(RECORD_BYTES));
}

#[test]
fn scopes_are_enforced_before_lookup_and_after_cache_merge_and_import() {
    unsafe {
        let full = host(true, true);
        let declared = layout(&full, false, 12);
        let src = application_cache(&full, &[]);
        let merged = application_cache(&full, &[]);
        for (bytes, producer, device) in ALL {
            assert_eq!(
                build(&full, src, declared, bytes, true),
                Err(vk::Result::PIPELINE_COMPILE_REQUIRED)
            );
            let cold = build(&full, src, declared, bytes, false).unwrap();
            let warm = build(&full, src, declared, bytes, true).unwrap();
            check_profile(kernel(cold), producer, device);
            assert!(Arc::ptr_eq(&kernel(cold).program, &kernel(warm).program));
            full.destroy_pipeline(cold, None);
            full.destroy_pipeline(warm, None);
        }
        full.merge_pipeline_caches(merged, &[src]).unwrap();
        full.destroy_pipeline_cache(src, None);
        for (bytes, producer, device) in ALL {
            let p = build(&full, merged, declared, bytes, true).unwrap();
            check_profile(kernel(p), producer, device);
            full.destroy_pipeline(p, None);
        }
        let data = full.get_pipeline_cache_data(merged).unwrap();
        assert!(data.len() > 32);
        full.destroy_pipeline_cache(merged, None);
        full.destroy_pipeline_layout(declared, None);
        full.destroy_device(None);

        for (enabled, device_scope) in [(false, false), (true, false), (true, true)] {
            let d = host(enabled, device_scope);
            let cache = application_cache(&d, &data);
            let declared = layout(&d, false, 12);
            for (bytes, producer, device) in ALL {
                if enabled && (!device || device_scope) {
                    let p = build(&d, cache, declared, bytes, true).unwrap();
                    check_profile(kernel(p), producer, device);
                    d.destroy_pipeline(p, None);
                } else {
                    for only_hit in [false, true] {
                        assert_eq!(
                            build(&d, cache, declared, bytes, only_hit),
                            Err(UNSUPPORTED)
                        );
                    }
                }
            }
            if !enabled {
                assert_eq!(d.get_pipeline_cache_data(cache).unwrap().len(), 32);
            }
            d.destroy_pipeline_layout(declared, None);
            d.destroy_pipeline_cache(cache, None);
            d.destroy_device(None);
        }
    }
}

#[test]
fn warm_executables_do_not_bypass_storage_or_push_layout_validation() {
    unsafe {
        let d = host(true, true);
        let cache = application_cache(&d, &[]);
        let full = layout(&d, false, 12);
        let short = layout(&d, false, 8);
        let none = layout(&d, false, 0);
        let missing = d
            .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)
            .unwrap();
        for bytes in [PRODUCER, CONSUMER] {
            let p = build(&d, cache, full, bytes, false).unwrap();
            d.destroy_pipeline(p, None);
            assert_eq!(build(&d, cache, missing, bytes, true), Err(INVALID));
        }
        for insufficient in [short, none] {
            assert_eq!(build(&d, cache, insufficient, PRODUCER, true), Err(INVALID));
        }
        let read = build(&d, cache, none, CONSUMER, true).unwrap();
        check_profile(kernel(read), false, true);
        d.destroy_pipeline(read, None);
        for l in [full, short, none, missing] {
            d.destroy_pipeline_layout(l, None);
        }
        d.destroy_pipeline_cache(cache, None);
        d.destroy_device(None);
    }
}

struct Fixture {
    d: ash::Device,
    schema: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    pipes: [vk::Pipeline; 3],
    cmd_pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
}
impl Fixture {
    fn new() -> Self {
        // SAFETY: the CPU-only test backing supports descriptor capture.
        // No queue submission or mapping is performed.
        unsafe {
            let d = host(true, true);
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
            let layout = layout(&d, false, 12);
            let sizes = [vk::DescriptorPoolSize::default().ty(ty).descriptor_count(1)];
            let pool = d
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
                        .descriptor_pool(pool)
                        .set_layouts(&[schema]),
                )
                .unwrap()[0];
            let cache = application_cache(&d, &[]);
            let pipes =
                [INDEXED, PRODUCER, CONSUMER].map(|s| build(&d, cache, layout, s, false).unwrap());
            d.destroy_pipeline_cache(cache, None);
            let cmd_pool = d
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .unwrap();
            let cmd = d
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(cmd_pool)
                        .command_buffer_count(1),
                )
                .unwrap()[0];
            let buf = d
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(RECORD_BYTES + 32)
                        .usage(vk::BufferUsageFlags::STORAGE_BUFFER),
                    None,
                )
                .unwrap();
            let mem = memory::fixture(RECORD_BYTES + 64);
            d.bind_buffer_memory(buf, mem, 16).unwrap();
            Self {
                d,
                schema,
                layout,
                pool,
                set,
                pipes,
                cmd_pool,
                cmd,
                buf,
                mem,
            }
        }
    }
    fn record(&self, range: u64, runs: &[(usize, usize)]) -> Result {
        let d = &self.d;
        unsafe {
            let view = [vk::DescriptorBufferInfo {
                buffer: self.buf,
                offset: 12,
                range,
            }];
            d.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(self.set)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&view)],
                &[],
            );
            d.begin_command_buffer(self.cmd, &vk::CommandBufferBeginInfo::default())?;
            let point = vk::PipelineBindPoint::COMPUTE;
            d.cmd_bind_descriptor_sets(self.cmd, point, self.layout, 0, &[self.set], &[]);
            for &(index, n) in runs {
                d.cmd_bind_pipeline(self.cmd, point, self.pipes[index]);
                if n > 0 {
                    let mut words = PUSH.map(u32::to_ne_bytes);
                    d.cmd_push_constants(
                        self.cmd,
                        self.layout,
                        COMPUTE,
                        0,
                        &words.as_flattened()[..n],
                    );
                    words.fill([0; 4]);
                }
                d.cmd_dispatch(self.cmd, GROUPS, 1, 1);
            }
            d.end_command_buffer(self.cmd)
        }
    }
    fn inspect(&self) -> Vec<Invocation> {
        queue::inspect_dispatches(&unsafe { self.cmd.get() }.unwrap().stream).unwrap()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        unsafe {
            self.d.destroy_command_pool(self.cmd_pool, None);
            for p in self.pipes {
                self.d.destroy_pipeline(p, None);
            }
            self.d.destroy_pipeline_layout(self.layout, None);
            self.d.destroy_descriptor_pool(self.pool, None);
            self.d.destroy_descriptor_set_layout(self.schema, None);
            self.d.destroy_buffer(self.buf, None);
            self.d.free_memory(self.mem, None);
            self.d.destroy_device(None);
        }
    }
}

#[test]
fn record_stride_and_push_coverage_follow_the_selected_pipeline() {
    let c = Fixture::new();
    let scalar = RECORD_BYTES / 4;
    c.record(scalar, &[(0, 8)]).unwrap();
    assert_eq!(c.inspect()[0].output.range, scalar);
    for (index, push) in [(1, 12), (2, 0)] {
        for short in [scalar, RECORD_BYTES - 4, RECORD_BYTES - 1] {
            assert_eq!(c.record(short, &[(index, push)]), Err(INVALID));
        }
        c.record(RECORD_BYTES, &[(index, push)]).unwrap();
        let work = c.inspect();
        check_profile(&work[0].kernel, index == 1, true);
        assert_eq!(work[0].push.len(), push);
    }
    assert_eq!(c.record(RECORD_BYTES, &[(1, 8)]), Err(INVALID));
    assert_eq!(c.record(RECORD_BYTES, &[(0, 8), (1, 0)]), Err(INVALID));
}

#[test]
fn switching_profiles_captures_independent_ranges_and_exact_argument_lengths() {
    let c = Fixture::new();
    c.record(RECORD_BYTES, &[(0, 8), (1, 12), (2, 0), (0, 0)])
        .unwrap();
    let work = c.inspect();
    assert_eq!(work.len(), 4);
    let params = PUSH.map(u32::to_ne_bytes);
    for (i, n) in [8, 12, 0, 8].into_iter().enumerate() {
        let w = &work[i];
        assert_eq!(w.push, &params.as_flattened()[..n]);
        assert_eq!(
            (w.groups_x, w.output.offset, w.output.range),
            (GROUPS, 28, RECORD_BYTES)
        );
        assert!(w.reads.is_empty());
        if i == 0 || i == 3 {
            assert!(matches!(w.kernel.program.profile, cache::Profile::Standard));
            assert_eq!(w.kernel.required(GROUPS), Ok(RECORD_BYTES / 4));
        } else {
            check_profile(&w.kernel, i == 1, true);
        }
    }
    assert!(Arc::ptr_eq(&work[0].kernel, &work[3].kernel));
}
