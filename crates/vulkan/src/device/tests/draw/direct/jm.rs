//! Two primary buffers execute the same simultaneous-use secondary before
//! either fence is waited. A seven-lane writer supported by this ICD emits
//! the next DispatchIndirect record, then both kinds of indirect draw data.
use super::producer::Producer;
use super::*;

const TEST: &str = "device::tests::draw::direct::jm::software_shared_secondary_reference";
const COMPUTE: &[u8] = include_bytes!("../../../../../../compiler/tests/shaders/indexed-vk.spv");
const SIZE: u64 = 32;
const ACTIVE: [u32; 7] = [4, 3, 2, 1, 0, u32::MAX, u32::MAX - 1];
const GREEN: [u8; 4] = [0, 255, 0, 255];

fn expected(indexed: bool, active: bool) -> [u8; 4] {
    if !active {
        GREEN
    } else if indexed {
        [17, 0, 0, 255]
    }
    // vertexOffset=1, firstInstance=0
    else {
        [18, 1, 0, 255]
    } // firstVertex=2, firstInstance=1
}

/// The loader fixture simulates the two producers and observes the
/// terminal draw arguments. It does not synthesize a color image.
pub(in crate::device::tests) fn capture(d: &ash::Device, counted: bool) {
    unsafe { exercise(d, 1, 256, 0, None, counted) }
}
unsafe fn exercise(
    d: &ash::Device,
    coherent: u32,
    alignment: u64,
    bits: u32,
    readback: Option<&str>,
    counted: bool,
) {
    // SAFETY: a private pool owns all three recordings. Both slots must
    // signal their timeline values before any readback or host mutation.
    unsafe {
        let queue = d.get_device_queue(0, 0);
        let inputs = Inputs::new(d, coherent, alignment);
        let format = vk::Format::R8G8B8A8_UNORM;
        let images = [0, 1]
            .map(|_| Image::allocate(d, format, Mode::Attachment, false, coherent, true, None));
        let (layout, pipeline) = build_modules(
            d,
            vk::RenderPass::null(),
            format,
            None,
            MODULES[0],
            FRAGMENT,
            |info| {
                d.create_graphics_pipelines(vk::PipelineCache::null(), &[*info], None)
                    .unwrap()[0]
            },
        );
        let pool = d
            .create_command_pool(&vk::CommandPoolCreateInfo::default(), None)
            .unwrap();
        let primary = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(2),
            )
            .unwrap();
        let secondary = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1)
                    .level(vk::CommandBufferLevel::SECONDARY),
            )
            .unwrap()[0];
        let event = d
            .create_event(
                &vk::EventCreateInfo::default().flags(vk::EventCreateFlags::DEVICE_ONLY),
                None,
            )
            .unwrap();
        let queries = (bits > 0).then(|| {
            d.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(4),
                None,
            )
            .unwrap()
        });
        // Only the G31 test build observes its own sealed command stream.
        let watch = (readback.is_none() || readback == Some("hardware"))
            .then(crate::queue::sealed::Watch::start);
        inputs.record(d, secondary, event, counted);
        if let Some(w) = &watch {
            w.verify();
        }
        for (slot, (&c, image)) in primary.iter().zip(&images).enumerate() {
            d.begin_command_buffer(c, &Default::default()).unwrap();
            if let Some(q) = queries {
                d.cmd_reset_query_pool(c, q, 2 * slot as u32, 2);
                d.cmd_write_timestamp2(c, Stage::TOP_OF_PIPE, q, 2 * slot as u32);
            }
            let regions = [vk::BufferCopy2::default()
                .src_offset(inputs.seeds.offset + slot as u64 * 16)
                .dst_offset(inputs.trigger.offset)
                .size(12)];
            d.cmd_copy_buffer2(
                c,
                &vk::CopyBufferInfo2::default()
                    .src_buffer(inputs.seeds.buffer)
                    .dst_buffer(inputs.trigger.buffer)
                    .regions(&regions),
            );
            d.cmd_execute_commands(c, &[secondary]);
            begin(d, c, image, vk::RenderPass::null(), vk::Framebuffer::null());
            d.cmd_bind_pipeline(c, vk::PipelineBindPoint::GRAPHICS, pipeline);
            d.cmd_bind_vertex_buffers(c, 0, &[inputs.vertices.buffer], &[inputs.vertices.offset]);
            let args = &inputs.draws.args;
            if slot != 0 {
                d.cmd_bind_index_buffer(
                    c,
                    inputs.indices.buffer,
                    inputs.indices.offset,
                    vk::IndexType::UINT16,
                );
            }
            let counter = &inputs.groups.args;
            match (slot == 0, counted) {
                (true, false) => d.cmd_draw_indirect(c, args.buffer, args.offset, 1, 0),
                (false, false) => d.cmd_draw_indexed_indirect(c, args.buffer, args.offset, 1, 0),
                (true, true) => d.cmd_draw_indirect_count(
                    c,
                    args.buffer,
                    args.offset,
                    counter.buffer,
                    counter.offset,
                    1,
                    16,
                ),
                (false, true) => d.cmd_draw_indexed_indirect_count(
                    c,
                    args.buffer,
                    args.offset,
                    counter.buffer,
                    counter.offset,
                    1,
                    20,
                ),
            }
            finish(d, c, image, true);
            let out = [vk::MemoryBarrier2::default()
                .src_stage_mask(Stage::COMPUTE_SHADER | Stage::ALL_TRANSFER)
                .src_access_mask(Access::SHADER_WRITE | Access::TRANSFER_WRITE)
                .dst_stage_mask(Stage::HOST)
                .dst_access_mask(Access::HOST_READ)];
            d.cmd_pipeline_barrier2(c, &vk::DependencyInfo::default().memory_barriers(&out));
            if let Some(q) = queries {
                d.cmd_write_timestamp2(c, Stage::BOTTOM_OF_PIPE, q, 2 * slot as u32 + 1);
            }
            d.end_command_buffer(c).unwrap();
        }
        let mut ty =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let progress = d
            .create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ty), None)
            .unwrap();
        let fence = d.create_fence(&Default::default(), None).unwrap();
        for (frame, swap) in [false, true, false].into_iter().enumerate() {
            inputs.upload(swap);
            let value = 2 * frame as u64 + 1;
            let point = |n| {
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(progress)
                    .value(n)
                    .stage_mask(Stage::ALL_COMMANDS)
            };
            let ready = [point(value)];
            let done = [point(value + 1)];
            let command = |i| [vk::CommandBufferSubmitInfo::default().command_buffer(primary[i])];
            let a = command(0usize);
            let b = command(1usize);
            let calls = [
                vk::SubmitInfo2::default()
                    .command_buffer_infos(&a)
                    .signal_semaphore_infos(&ready),
                vk::SubmitInfo2::default()
                    .command_buffer_infos(&b)
                    .wait_semaphore_infos(&ready)
                    .signal_semaphore_infos(&done),
            ];
            d.queue_submit2(queue, &calls, fence).unwrap();
            d.wait_for_fences(&[fence], true, 10_000_000_000).unwrap();
            d.wait_semaphores(
                &vk::SemaphoreWaitInfo::default()
                    .semaphores(&[progress])
                    .values(&[value + 1]),
                10_000_000_000,
            )
            .unwrap();
            assert_eq!(d.get_semaphore_counter_value(progress).unwrap(), value + 1);
            d.reset_fences(&[fence]).unwrap();
            if let Some(q) = queries {
                let mut values = [[0u64; 2]; 4];
                d.get_query_pool_results(
                    q,
                    0,
                    &mut values,
                    vk::QueryResultFlags::TYPE_64
                        | vk::QueryResultFlags::WITH_AVAILABILITY
                        | vk::QueryResultFlags::WAIT,
                )
                .unwrap();
                let mask = u64::MAX >> (64 - bits);
                assert!(values.iter().all(|pair| pair[1] != 0));
                for two in values.windows(2) {
                    assert!(two[1][0].wrapping_sub(two[0][0]) & mask <= mask / 2);
                }
            }
            if let Some(w) = &watch {
                w.verify();
            }
            inputs.inspect(swap, counted);
            if readback.is_none() {
                continue;
            }
            for (i, image) in images.iter().enumerate() {
                let color = expected(i == 1, (i == 1) == swap);
                for (pixel, actual) in image.read(d).iter().enumerate() {
                    assert_eq!(*actual, color, "frame {frame} slot {i} pixel {pixel}");
                }
            }
        }
        if watch.is_some() {
            eprintln!(
                "G31 shared secondary counted={counted} SHA-256 stable across 3 paired submissions"
            );
        }
        d.destroy_fence(fence, None);
        d.destroy_semaphore(progress, None);
        d.destroy_command_pool(pool, None);
        d.destroy_event(event, None);
        if let Some(q) = queries {
            d.destroy_query_pool(q, None);
        }
        d.destroy_pipeline(pipeline, None);
        d.destroy_pipeline_layout(layout, None);
        for image in images {
            image.destroy(d);
        }
        if let Some(label) = readback {
            eprintln!(
                "{label} shared secondary counted={counted} timestamp_bits={bits} primaries=2 executions=6 pixels=768 GPU dispatch and draw records, device event and timeline verified"
            );
        }
    }
}
fn run(
    label: &str,
    coherent: u32,
    alignment: u64,
    bits: u32,
    open: impl FnOnce(&vk::DeviceCreateInfo<'_>) -> ash::Device,
) {
    let queues = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.0])];
    let mut draw =
        vk::PhysicalDeviceShaderDrawParametersFeatures::default().shader_draw_parameters(true);
    let mut v12 = vk::PhysicalDeviceVulkan12Features::default()
        .timeline_semaphore(true)
        .draw_indirect_count(true);
    let mut v13 = vk::PhysicalDeviceVulkan13Features::default()
        .dynamic_rendering(true)
        .synchronization2(true);
    let base = vk::PhysicalDeviceFeatures::default().draw_indirect_first_instance(true);
    let d = open(
        &vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_features(&base)
            .push_next(&mut draw)
            .push_next(&mut v12)
            .push_next(&mut v13),
    );
    // SAFETY: open supplies a matching device and the run owns it until teardown.
    unsafe {
        for counted in [false, true] {
            exercise(&d, coherent, alignment, bits, Some(label), counted);
        }
        d.destroy_device(None);
    }
}

#[test]
#[ignore = "isolated Lavapipe and the validation layer"]
fn software_shared_secondary_reference() {
    reference::reference(TEST, &[], |_, i, p, name| unsafe {
        let limits = i.get_physical_device_properties(p).limits;
        let bits = i.get_physical_device_queue_family_properties(p)[0].timestamp_valid_bits;
        assert!(matches!(bits, 0 | 36..=64));
        let mem = i.get_physical_device_memory_properties(p);
        let need = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let coherent = mem.memory_types[..mem.memory_type_count as usize]
            .iter()
            .enumerate()
            .filter(|(_, ty)| ty.property_flags.contains(need))
            .fold(0, |mask, (j, _)| mask | 1 << j);
        run(
            &format!("software {name},"),
            coherent,
            limits.min_storage_buffer_offset_alignment,
            bits,
            |info| i.create_device(p, info, None).unwrap(),
        );
    })
}

#[cfg(target_arch = "aarch64")]
#[test]
#[ignore = "requires a selected G31 render node and submits real compute and graphics jobs"]
fn hardware_shared_secondary_readback() {
    let physical = crate::physical::diagnostic().expect("select a G31 render node");
    let p = vk::PhysicalDevice::from_raw(ptr::from_ref(&physical).expose_provenance() as u64);
    let bits = physical.clock().map_or(0, |c| c.valid_bits);
    // SAFETY: the diagnostic physical device outlives its opened device.
    run("hardware", 1, 256, bits, |info| unsafe {
        let mut handle = vk::Device::null();
        assert_eq!(open(p, info, ptr::null(), &mut handle), vk::Result::SUCCESS);
        ash::Device::load_with(
            |name| proc_addr(handle, name.as_ptr()).map_or(ptr::null(), |f| f as *const c_void),
            handle,
        )
    });
}

struct Inputs<'a> {
    groups: Producer<'a>,
    draws: Producer<'a>,
    seeds: Storage<'a>,
    trigger: Storage<'a>,
    vertices: Storage<'a>,
    indices: Storage<'a>,
}

impl<'a> Inputs<'a> {
    fn new(d: &'a ash::Device, coherent: u32, alignment: u64) -> Self {
        use vk::BufferUsageFlags as Usage;
        let groups = Producer::new(d, coherent, alignment, SIZE, COMPUTE);
        let draws = Producer::new(d, coherent, alignment, SIZE, COMPUTE);
        let seeds = Storage::new(d, coherent, 16, SIZE, Usage::TRANSFER_SRC);
        let trigger = Storage::new(
            d,
            coherent,
            16,
            16,
            Usage::INDIRECT_BUFFER | Usage::TRANSFER_DST,
        );
        let vertices = Storage::new(d, coherent, 8, 96, Usage::VERTEX_BUFFER);
        let indices = Storage::new(d, coherent, 12, 16, Usage::INDEX_BUFFER);
        let mut data = [[0u32; 4]; 6];
        // Both draws fetch 2,3,4. Their base and instance colors differ.
        for (n, (x, y)) in [(-1f32, -1f32), (3., -1.), (-1., 3.)]
            .into_iter()
            .enumerate()
        {
            let at = (n + 2) * 3 + 1;
            data.as_flattened_mut()[at..at + 2].copy_from_slice(&[x.to_bits(), y.to_bits()]);
        }
        // If an implementation ignores a zero counter, the stale record
        // [3,3,3,3,3] still yields a visible, full-screen triangle. Its
        // array indices are 3,4,5 and its indexed vertices are 5,6,7.
        data.as_flattened_mut().copy_within(6..15, 15);
        vertices.initialize(&data);
        indices.initialize(&[[0xffff_ffff, 0x0002_0001, 0x0004_0003, 0xffff_ffff]]);
        Self {
            groups,
            draws,
            seeds,
            trigger,
            vertices,
            indices,
        }
    }

    // The command byte ranges start inside the buffers. Poison old records
    // only after recording and retirement. No copy of ACTIVE goes to a BO.
    fn upload(&self, swap: bool) {
        self.seeds.initialize(&[
            [u32::from(!swap), 1, 1, GUARD],
            [u32::from(swap), 1, 1, GUARD],
        ]);
        self.trigger.initialize(&[[GUARD; 4]]);
        self.groups.args.initialize(&[[GUARD; 4]; 2]);
        self.draws.args.initialize(&[[GUARD; 4]; 2]);
    }

    fn inspect(&self, swap: bool, counted: bool) {
        // The empty second dispatch preserves either the zero record or
        // the fully valid decoy. Only its separate counter suppresses it.
        self.trigger.verify(&[[u32::from(swap), 1, 1, GUARD]]);
        self.groups.args.inspect(|w| {
            assert_eq!(&w[..7], &[u32::from(swap); 7]);
            assert_eq!(w[7], GUARD);
        });
        self.draws.args.inspect(|w| {
            let stale = if counted { [3; 7] } else { [0; 7] };
            assert_eq!(&w[..7], if swap { &ACTIVE } else { &stale });
            assert_eq!(w[7], GUARD);
        });
    }

    unsafe fn record(
        &self,
        d: &ash::Device,
        c: vk::CommandBuffer,
        event: vk::Event,
        counted: bool,
    ) {
        // SAFETY: both primaries retain this secondary and all its inputs.
        unsafe {
            let inheritance = vk::CommandBufferInheritanceInfo::default();
            d.begin_command_buffer(
                c,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE)
                    .inheritance_info(&inheritance),
            )
            .unwrap();
            for (storage, value) in [
                (&self.groups.args, 0),
                (&self.draws.args, if counted { 3 } else { 0 }),
            ] {
                d.cmd_fill_buffer(c, storage.buffer, storage.offset, 28, value);
            }
            let reset = [vk::MemoryBarrier2::default()
                .src_stage_mask(Stage::ALL_TRANSFER)
                .src_access_mask(Access::TRANSFER_WRITE)
                .dst_stage_mask(Stage::COMPUTE_SHADER | Stage::DRAW_INDIRECT)
                .dst_access_mask(Access::SHADER_WRITE | Access::INDIRECT_COMMAND_READ)];
            d.cmd_pipeline_barrier2(c, &vk::DependencyInfo::default().memory_barriers(&reset));
            self.groups.bind(c, [0, 1]);
            d.cmd_dispatch_indirect(c, self.trigger.buffer, self.trigger.offset);
            let next = [vk::MemoryBarrier2::default()
                .src_stage_mask(Stage::COMPUTE_SHADER | Stage::ALL_TRANSFER)
                .src_access_mask(Access::SHADER_WRITE | Access::TRANSFER_WRITE)
                .dst_stage_mask(Stage::DRAW_INDIRECT)
                .dst_access_mask(Access::INDIRECT_COMMAND_READ)];
            let scope = vk::DependencyInfo::default().memory_barriers(&next);
            d.cmd_set_event2(c, event, &scope);
            d.cmd_wait_events2(c, &[event], &[scope]);
            self.draws.bind(c, [u32::MAX, 4]);
            d.cmd_dispatch_indirect(c, self.groups.args.buffer, self.groups.args.offset);
            d.cmd_pipeline_barrier2(c, &scope);
            d.cmd_reset_event2(c, event, Stage::ALL_COMMANDS);
            d.end_command_buffer(c).unwrap();
        }
    }
}
