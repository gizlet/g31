//! Use the complete compute PFN path with the in-process submission recorder.
use super::*;
use std::time::{Duration, Instant};
const STAGE: vk::ShaderStageFlags = vk::ShaderStageFlags::COMPUTE;
const DIRECT: &[u8] = include_bytes!("../../../../../compiler/tests/shaders/address-direct.spv");
const TABLE: &[u8] = include_bytes!("../../../../../compiler/tests/shaders/address-indirect.spv");
const PUBLISH: &[u8] = include_bytes!("../../../../../compiler/tests/shaders/address-publish.spv");

struct Client {
    d: ash::Device,
    log: Trace,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    layout: vk::PipelineLayout,
    shader: vk::Pipeline,
}
impl Client {
    fn new(shader: &[u8]) -> Self {
        let log = Trace::default();
        let d = device(true, log.clone());
        unsafe {
            let pool = d
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .unwrap();
            let cmd = d
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .command_buffer_count(1),
                )
                .unwrap()[0];
            let layout = layout(&d);
            let shader = build(&d, layout, shader, vk::PipelineCache::null(), false).unwrap();
            Self {
                d,
                log,
                pool,
                cmd,
                layout,
                shader,
            }
        }
    }
    fn allocate(&self, address: bool) -> vk::DeviceMemory {
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(Flags::DEVICE_ADDRESS);
        let mut info = vk::MemoryAllocateInfo::default().allocation_size(2048);
        if address {
            info = info.push_next(&mut flags)
        }
        unsafe { self.d.allocate_memory(&info, None).unwrap() }
    }
    fn buffer(&self, size: u64, address: bool) -> (vk::Buffer, vk::DeviceMemory, u64) {
        unsafe {
            let usage = if address {
                Usage::SHADER_DEVICE_ADDRESS
            } else {
                Usage::INDIRECT_BUFFER
            };
            let buffer = self
                .d
                .create_buffer(
                    &vk::BufferCreateInfo::default().usage(usage).size(size),
                    None,
                )
                .unwrap();
            let memory = self.allocate(address);
            self.d.bind_buffer_memory(buffer, memory, 0).unwrap();
            let va = if address {
                self.d.get_buffer_device_address(
                    &vk::BufferDeviceAddressInfo::default().buffer(buffer),
                )
            } else {
                0
            };
            (buffer, memory, va)
        }
    }
    fn record(&self, a: u64, b: u64, c: u64, indirect: Option<vk::Buffer>) -> Result {
        unsafe {
            self.d.begin_command_buffer(
                self.cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE),
            )?;
            self.d
                .cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, self.shader);
            let mut bytes = [a, b, c].map(u64::to_le_bytes);
            self.d
                .cmd_push_constants(self.cmd, self.layout, STAGE, 0, bytes.as_flattened());
            bytes.fill([0xdd; 8]);
            std::hint::black_box(bytes);
            if let Some(buffer) = indirect {
                self.d.cmd_dispatch_indirect(self.cmd, buffer, 0);
            } else {
                self.d.cmd_dispatch(self.cmd, 1, 1, 1);
            }
            self.d.end_command_buffer(self.cmd)
        }
    }
    fn release(&self, b: (vk::Buffer, vk::DeviceMemory, u64)) {
        unsafe {
            self.d.destroy_buffer(b.0, None);
            self.d.free_memory(b.1, None);
        }
    }
    fn submit(&self) -> Result {
        unsafe {
            let q = self.d.get_device_queue(0, 0);
            self.d.queue_submit(
                q,
                &[vk::SubmitInfo::default().command_buffers(&[self.cmd])],
                vk::Fence::null(),
            )?;
            self.d.queue_wait_idle(q)
        }
    }
}
impl Drop for Client {
    fn drop(&mut self) {
        unsafe {
            self.d.destroy_command_pool(self.pool, None);
            self.d.destroy_pipeline(self.shader, None);
            self.d.destroy_pipeline_layout(self.layout, None);
            self.d.destroy_device(None);
        }
    }
}
fn layout(d: &ash::Device) -> vk::PipelineLayout {
    unsafe {
        d.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&[
                vk::PushConstantRange::default().stage_flags(STAGE).size(24),
            ]),
            None,
        )
        .unwrap()
    }
}
fn build(
    d: &ash::Device,
    layout: vk::PipelineLayout,
    shader: &[u8],
    cache: vk::PipelineCache,
    probe: bool,
) -> Result<vk::Pipeline> {
    let code: Vec<_> = shader
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    unsafe {
        let module = d
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)
            .unwrap();
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .module(module)
            .stage(STAGE)
            .name(c"main");
        let mut info = vk::ComputePipelineCreateInfo::default()
            .layout(layout)
            .stage(stage);
        if probe {
            info = info.flags(vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED);
        }
        let result = d.create_compute_pipelines(cache, &[info], None);
        d.destroy_shader_module(module, None);
        result.map(|list| list[0]).map_err(|(out, e)| {
            assert_eq!(out, [vk::Pipeline::null()]);
            e
        })
    }
}

#[test]
fn timeline_wait_refreshes_only_the_table_dispatch_and_retains_both_generations() {
    struct Resume(Arc<AtomicBool>);
    impl Drop for Resume {
        fn drop(&mut self) {
            self.0.store(false, Ordering::Release);
        }
    }
    let c = Client::new(TABLE);
    let root = c.buffer(512, true);
    let before = c.allocate(true);
    let plain = c.allocate(false);
    c.record(root.2 + 8, 1, 0, None).unwrap();
    // Deliberately leave table storage untouched. A host-side walk would
    // see no valid target. Only the captured kernel reference set is tested.
    unsafe {
        let d = &c.d;
        let domain = |m: vk::DeviceMemory| m.get().unwrap().address;
        let old = domain(before);
        let mut kind =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let gate = d
            .create_semaphore(
                &vk::SemaphoreCreateInfo::default().push_next(&mut kind),
                None,
            )
            .unwrap();
        let q = d.get_device_queue(0, 0);
        let f = d.create_fence(&Default::default(), None).unwrap();
        let mut timeline = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&[1]);
        let waits = [gate];
        let cmds = [c.cmd, c.cmd];
        let submit = vk::SubmitInfo::default()
            .command_buffers(&cmds)
            .wait_semaphores(&waits)
            .wait_dst_stage_mask(&[vk::PipelineStageFlags::COMPUTE_SHADER])
            .push_next(&mut timeline);
        d.queue_submit(q, &[submit], f).unwrap();
        assert!(!d.get_fence_status(f).unwrap());
        assert!(c.log.lock().unwrap().calls.is_empty());
        let after = c.allocate(true);
        let new = domain(after);
        let resume = Resume(c.log.lock().unwrap().stall.clone());
        resume.0.store(true, Ordering::Release);
        d.free_memory(before, None);
        assert!(c.log.lock().unwrap().dropped.is_empty());
        d.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(gate).value(1))
            .unwrap();
        let start = Instant::now();
        while c.log.lock().unwrap().calls.is_empty() {
            assert!(start.elapsed() < Duration::from_secs(3));
            std::thread::yield_now();
        }
        assert_eq!(d.wait_for_fences(&[f], true, 0), Err(vk::Result::TIMEOUT));
        assert_eq!(c.log.lock().unwrap().calls, [vec![root.2, old, new]]);
        assert!(c.log.lock().unwrap().dropped.is_empty());
        drop(resume);
        d.wait_for_fences(&[f], true, 5_000_000_000).unwrap();
        assert_eq!(
            c.log.lock().unwrap().calls,
            [vec![root.2, old, new], vec![root.2, old, new]]
        );
        d.destroy_fence(f, None);
        d.destroy_semaphore(gate, None);
        d.free_memory(after, None);
        d.free_memory(plain, None);
    }
    c.release(root);
}

#[test]
#[ignore = "release-mode timing of the Vulkan admission and dispatch snapshot without DRM"]
fn address_snapshot_profile() {
    for (op, code) in [("Direct", DIRECT), ("Table", TABLE)] {
        let c = Client::new(code);
        let first = c.buffer(256, true);
        let second = c.buffer(256, true);
        c.record(first.2, second.2, 0, None).unwrap();
        let mut owned = Vec::new();
        for (count, batch) in [(4, 256), (64, 128), (256, 32), (1024, 8), (4096, 2)] {
            while owned.len() + 2 < count {
                owned.push(c.allocate(true));
            }
            // Include validation and the final callback in every iteration.
            let execute = || unsafe {
                let mut packets = queue::inspect_addresses(&c.cmd.get().unwrap().stream).unwrap();
                let (api, fence) = packets[0].start().unwrap().unwrap();
                (api.fence_destroy)(fence);
                let handles = c.log.lock().unwrap().calls.pop().unwrap();
                assert_eq!(handles.len(), if op == "Direct" { 2 } else { count });
                assert!(handles.windows(2).all(|a| a[0] < a[1]));
            };
            for _ in 0..4 {
                execute()
            }
            let mut raw = Vec::with_capacity(31);
            for _ in 0..31 {
                let start = Instant::now();
                for _ in 0..batch {
                    execute()
                }
                raw.push(start.elapsed().as_nanos() / batch);
            }
            eprintln!("snapshot op={op} allocations={count} ns={raw:?}");
        }
        c.release(first);
        c.release(second);
        for m in owned {
            unsafe { c.d.free_memory(m, None) }
        }
    }
}

#[test]
fn physical_cache_entries_cannot_bypass_feature_enablement() {
    let d = fixture(true);
    let plain = fixture(false);
    unsafe {
        let cache = d.create_pipeline_cache(&Default::default(), None).unwrap();
        let l = layout(&d);
        let k = build(&d, l, DIRECT, cache, false).unwrap();
        let blob = d.get_pipeline_cache_data(cache).unwrap();
        let imported = vk::PipelineCacheCreateInfo::default().initial_data(&blob);
        let warm = d.create_pipeline_cache(&imported, None).unwrap();
        let same = build(&d, l, DIRECT, warm, true).unwrap();
        let foreign = plain.create_pipeline_cache(&imported, None).unwrap();
        let ll = layout(&plain);
        assert_eq!(plain.get_pipeline_cache_data(foreign).unwrap().len(), 32);
        for fast in [false, true] {
            assert_eq!(build(&plain, ll, DIRECT, foreign, fast), Err(UNSUPPORTED));
        }
        plain.destroy_pipeline_cache(foreign, None);
        plain.destroy_pipeline_layout(ll, None);
        plain.destroy_device(None);
        for p in [k, same] {
            d.destroy_pipeline(p, None);
        }
        for c in [cache, warm] {
            d.destroy_pipeline_cache(c, None);
        }
        d.destroy_pipeline_layout(l, None);
        d.destroy_device(None);
    }
}

#[test]
fn stale_va_cannot_select_a_new_allocation_or_escape_buffer_bounds() {
    let c = Client::new(DIRECT);
    let src = c.buffer(64, true);
    let dst = c.buffer(64, true);
    assert!(c.record(src.2 + 40, dst.2, 0, None).is_err());
    assert!(c.record(src.2 + 2, dst.2, 0, None).is_err());
    assert!(c.record(src.2, src.2 + 4, 0, None).is_err());
    assert!(c.record(0, dst.2, 0, None).is_err());
    c.record(src.2 + 36, dst.2 + 36, 0, None).unwrap();
    c.release(src);
    let reused = c.buffer(64, true);
    assert_eq!(reused.2, src.2);
    assert!(c.submit().is_err());
    assert!(c.log.lock().unwrap().calls.is_empty());
    c.record(reused.2, dst.2, 0, None).unwrap();
    c.submit().unwrap();
    assert_eq!(c.log.lock().unwrap().calls, [vec![reused.2, dst.2]]);
    c.release(reused);
    c.release(dst);
}

#[test]
fn zero_indirect_grid_never_reads_or_submits_a_physical_range() {
    let c = Client::new(DIRECT);
    let counts = c.buffer(12, false);
    let word = c.buffer(8, true);
    c.record(word.2, word.2 + 4, 0, Some(counts.0)).unwrap();
    c.submit().unwrap();
    c.record(0, 0, 0, Some(counts.0)).unwrap();
    c.submit().unwrap();
    assert_eq!(c.log.lock().unwrap().limits, [0, 0]);
    assert!(c.log.lock().unwrap().calls.is_empty());
    c.release(word);
    c.release(counts);
}

#[test]
fn indirect_stale_roots_allow_only_noops_and_never_rebind_the_same_address() {
    let c = Client::new(DIRECT);
    let counts = c.buffer(12, false);
    let src = c.buffer(64, true);
    let dst = c.buffer(64, true);
    c.record(src.2, dst.2, 0, Some(counts.0)).unwrap();
    c.release(src);
    let reused = c.buffer(64, true);
    assert_eq!(reused.2, src.2);
    c.submit().unwrap();
    unsafe {
        let p =
            c.d.map_memory(counts.1, 0, 12, vk::MemoryMapFlags::empty())
                .unwrap()
                .cast::<u32>();
        std::ptr::copy_nonoverlapping([1u32; 3].as_ptr(), p, 3);
        c.d.unmap_memory(counts.1);
    }
    assert_eq!(c.submit(), Err(LOST));
    assert_eq!(c.log.lock().unwrap().limits, [0, 0]);
    assert!(c.log.lock().unwrap().calls.is_empty());
    c.release(counts);
    c.release(dst);
    c.release(reused);
}

#[test]
fn indirect_table_capacity_excludes_unbound_allocations_and_dropped_aliases() {
    let c = Client::new(TABLE);
    let counts = c.buffer(12, false);
    let table = c.buffer(16, true);
    let large = c.allocate(true);
    c.record(table.2, 0, 0, Some(counts.0)).unwrap();
    c.submit().unwrap();
    let active = c.buffer(84, true);
    c.submit().unwrap();
    c.release(active);
    c.submit().unwrap();
    assert_eq!(c.log.lock().unwrap().limits, [0, 3, 0]);
    unsafe {
        c.d.free_memory(large, None);
    }
    c.release(table);
    c.release(counts);
}

#[test]
fn indirect_uses_bound_ranges_and_same_allocation_separation_on_each_replay() {
    let c = Client::new(DIRECT);
    let counts = c.buffer(12, false);
    let src = c.buffer(409, true);
    let dst = c.buffer(256, true);
    let write = |x: u32| unsafe {
        let p =
            c.d.map_memory(counts.1, 0, 12, vk::MemoryMapFlags::empty())
                .unwrap()
                .cast::<u32>();
        std::ptr::copy_nonoverlapping([x, 1, 1].as_ptr(), p, 3);
        c.d.unmap_memory(counts.1);
    };
    c.record(src.2 + 4, dst.2 + 28, 0, Some(counts.0)).unwrap();
    // Both allocations are 2048 bytes. The second binding leaves only
    // 228 bytes, so eight groups of seven u32 values fit.
    for x in [8, 0, 3] {
        write(x);
        c.submit().unwrap();
    }
    c.record(src.2 + 4, src.2 + 60, 0, Some(counts.0)).unwrap();
    for x in [2, 1, 0] {
        write(x);
        c.submit().unwrap();
    }
    c.record(dst.2 + 28, dst.2 + 28, 0, Some(counts.0)).unwrap();
    write(8);
    c.submit().unwrap();
    {
        let log = c.log.lock().unwrap();
        assert_eq!(log.limits, [8, 8, 8, 2, 2, 2, 8]);
        assert_eq!(log.calls.len(), 5);
    }
    write(9);
    assert_eq!(c.submit(), Err(LOST));
    assert_eq!(c.log.lock().unwrap().calls.len(), 5);
    c.release(src);
    c.release(dst);
    c.release(counts);
}

#[test]
fn publication_can_store_its_own_address_without_reading_its_contents() {
    let c = Client::new(PUBLISH);
    let table = c.buffer(16, true);
    c.record(table.2, table.2, table.2 + 4, None).unwrap();
    c.submit().unwrap();
    assert_eq!(c.log.lock().unwrap().calls, [vec![table.2]]);
    c.release(table);
}
