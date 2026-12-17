//! A single compute invocation builds all argument records. Only its
//! phase word changes between A/B/A submissions. Keep CPU expectations
//! out of mapped memory, then verify every generated word after retirement.
use super::super::producer::Producer;
use super::*;

const TEST: &str =
    "device::tests::draw::direct::indexed::indirect::software_indirect_draw_reference";
const CODE: &[u8] =
    include_bytes!("../../../../../../../compiler/tests/shaders/draw/indirect.comp.spv");
const STRIDE: u32 = 28;
const WORDS: usize = 80;
const SEED: u32 = 0xc36a_9425;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    Arrays,
    U16,
    U32,
}
impl Shape {
    fn indexed(self) -> bool {
        self != Self::Arrays
    }
    fn wide(self) -> bool {
        self == Self::U32
    }
    fn records(self, b: bool, counted: bool) -> [u32; WORDS] {
        let mut out = [SEED; WORDS];
        out[0] = u32::from(b);
        out[2] = if b { 2 } else { 0 };
        // Resolve indexed positions independently from the CPU test vector
        // for these same triangles. The two split tiles belong to one draw.
        let source = calls(self.wide());
        let mut emit = |at: usize, tile: usize, n: u32, instances: u32, instance: u32| {
            out[at] = n;
            out[at + 1] = instances;
            if self.indexed() {
                let draw = source[[0, 1, 3, 4, 5, 6, 7][tile]];
                out[at + 2] = draw.first;
                out[at + 3] = draw.base as u32;
                out[at + 4] = instance;
            } else {
                out[at + 2] = [0, 11, 25, 37, 49, 61, 73][tile];
                out[at + 3] = instance;
            }
        };
        if b {
            emit(4, 1, 6, 1, 41);
            emit(11, 0, 6, 1, 153);
            emit(18, 2, 6, 3, 13);
        } else {
            emit(4, 0, 6, 1, 17);
            emit(11, 1, 0, 1, 153);
            emit(18, 2, 6, 0, 13);
        }
        emit(25, 4, 6, 1, if b { 198 } else { 0xffff_fed7 });
        emit(32, 6, 3072, 1, if b { 147 } else { 0x0100_0003 });
        emit(44, 5, if b { 0 } else { 6 }, 1, 77);
        let n = if counted || b { 6 } else { 0 };
        emit(52, 3, n, 1, 65);
        emit(59, 5, n, 1, 13);
        emit(68, 3, 6, 1, 201);
        out
    }

    fn pixel(self, tile: usize, b: bool, bgra: bool) -> [u8; 4] {
        // Record 3 and record 4 retain their original DrawIndex even
        // when 1 has no vertices and 2 has no instances. A single-record
        // draw and the next multi-draw each start over at zero.
        if !b && matches!(tile, 1..=3) {
            return [0, 255, 0, 255];
        }
        let red = if self.indexed() {
            [1, 27, 21, 11, 16, 0, 39, 39]
        } else {
            [16, 27, 41, 53, 65, 77, 89, 89]
        };
        let green = if b {
            [153, 41, 13, 65, 198, 13, 147, 147]
        } else {
            [17, 0, 0, 0, 0, 77, 255, 255]
        };
        let id = if b {
            [1, 0, 2, 0, 3, 1, 4, 4]
        } else {
            [0, 0, 0, 0, 3, 0, 4, 4]
        };
        let mut out = [red[tile], green[tile], id[tile], 255];
        if bgra {
            out.swap(0, 2)
        }
        out
    }

    unsafe fn draws(
        self,
        d: &ash::Device,
        c: vk::CommandBuffer,
        buffer: &Storage<'_>,
        counted: bool,
        queries: Option<vk::QueryPool>,
    ) {
        unsafe {
            let args = buffer.buffer;
            let at = |word: u64| buffer.offset + word * 4;
            let draw = |word, n, stride| {
                if self.indexed() {
                    d.cmd_draw_indexed_indirect(c, args, at(word), n, stride);
                } else {
                    d.cmd_draw_indirect(c, args, at(word), n, stride);
                }
            };
            draw(68, 0, 0);
            if let Some(q) = queries {
                d.cmd_write_timestamp2(c, Stage::ALL_GRAPHICS, q, 1);
            }
            draw(4, 5, STRIDE);
            draw(44, 1, 0);
            if counted {
                if self.indexed() {
                    d.cmd_draw_indexed_indirect_count(c, args, at(52), args, at(2), 2, STRIDE);
                } else {
                    d.cmd_draw_indirect_count(c, args, at(52), args, at(2), 2, STRIDE);
                }
            } else {
                draw(52, 2, STRIDE);
            }
            if let Some(q) = queries {
                d.cmd_write_timestamp2(c, Stage::ALL_GRAPHICS, q, 2);
            }
        }
    }
}

#[test]
fn signed_offsets_padding_and_draw_identity_are_observable() {
    for shape in [Shape::Arrays, Shape::U16, Shape::U32] {
        let a = shape.records(false, true);
        let b = shape.records(true, true);
        assert_eq!((a[2], b[2]), (0, 2));
        assert_eq!((a[11], a[19], b[11], b[19]), (0, 0, 6, 3));
        assert_eq!((a[32], b[32]), (3072, 3072));
        for at in [4, 11, 18, 25, 32, 44, 52, 59, 68] {
            assert_eq!(b[at + 5..at + 7], [SEED; 2]);
            if !shape.indexed() {
                assert_eq!(b[at + 4], SEED);
            }
        }
        if shape.indexed() {
            assert_eq!((a[7] as i32, b[7] as i32), (-15, 11));
            assert_eq!(a[47] as i32, if shape.wide() { -98304 } else { -32768 });
        }
        for phase in [false, true] {
            assert_eq!(shape.pixel(4, phase, false)[2], 3);
            assert_eq!(shape.pixel(5, phase, false)[2], u8::from(phase));
            assert_eq!(shape.pixel(6, phase, false)[2], 4);
            assert_eq!(shape.pixel(7, phase, true)[0], 4);
        }
    }
}

impl Producer<'_> {
    fn record(&self, c: vk::CommandBuffer, shape: Shape, counted: bool) {
        let d = self.device();
        unsafe {
            self.bind(c, [shape as u32, u32::from(counted)]);
            d.cmd_dispatch(c, 1, 1, 1);
            let dep = [vk::BufferMemoryBarrier2::default()
                .buffer(self.args.buffer)
                .offset(self.args.offset)
                .size(self.args.size)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .src_stage_mask(Stage::COMPUTE_SHADER)
                .src_access_mask(Access::SHADER_WRITE)
                .dst_stage_mask(Stage::DRAW_INDIRECT | Stage::HOST)
                .dst_access_mask(Access::INDIRECT_COMMAND_READ | Access::HOST_READ)];
            d.cmd_pipeline_barrier2(
                c,
                &vk::DependencyInfo::default().buffer_memory_barriers(&dep),
            );
        }
    }
}

fn arrays() -> Vec<[u32; 4]> {
    // As with the indexed case, the last quad straddles the two batches.
    let mut vertices = super::super::vertices(false);
    let at = (FIRST + SPLIT) as usize * 3;
    let v = vertices.as_flattened_mut();
    v.copy_within(at..at + 18, at - 9);
    for row in v[at + 9..at + 18].as_chunks_mut::<3>().0 {
        row[1..].fill((-2f32).to_bits());
    }
    vertices
}

fn run(replay: Replay<'_>, producer: &Producer<'_>, shape: Shape, counted: bool) {
    let d = replay.d;
    let bgra = replay.format == vk::Format::B8G8R8A8_UNORM;
    let src = if shape.indexed() {
        geometry().to_vec()
    } else {
        arrays()
    };
    let vbo = Storage::new(
        d,
        replay.coherent,
        8,
        (src.len() * 16) as u64,
        vk::BufferUsageFlags::VERTEX_BUFFER,
    );
    vbo.initialize(&src);
    let index = shape.indexed().then(|| {
        let data = indices(shape.wide(), false);
        let ibo = Storage::new(
            d,
            replay.coherent,
            12,
            (data.len() * 16) as u64,
            vk::BufferUsageFlags::INDEX_BUFFER,
        );
        ibo.initialize(&data);
        (ibo, data)
    });
    replay.run(
        &vbo,
        |c| {
            producer.record(c, shape, counted);
            if let Some((ibo, _)) = &index {
                unsafe { record_indices(d, c, ibo, None, shape.wide()) }
            }
        },
        |c, q| unsafe { shape.draws(d, c, &producer.args, counted, q) },
        |b| {
            producer
                .args
                .initialize(&[[u32::from(b), SEED, SEED, SEED]]);
        },
        |module, b, image| {
            vbo.verify(&src);
            if let Some((ibo, data)) = &index {
                ibo.verify(data);
            }
            producer
                .args
                .inspect(|words| assert_eq!(words, shape.records(b, counted)));
            let pixels = unsafe { image.read(d) };
            for (i, pixel) in pixels.iter().enumerate() {
                let tile = i / 64 * 4 + i % 16 / 4;
                assert_eq!(
                    *pixel,
                    shape.pixel(tile, b, bgra),
                    "indirect {shape:?} module={module} phase={b} x={} y={}",
                    i % 16,
                    i / 16
                );
            }
        },
    );
}

/// Establish the argument bytes on their own before a graphics consumer
/// can interpret them. Host code supplies the phase and untouched guards
/// only. The same command buffer must observe all three phase changes.
#[cfg(target_arch = "aarch64")]
pub(in crate::device::tests) fn producer_only(d: &ash::Device, coherent: u32, alignment: u64) {
    // SAFETY: every replay waits for its own successful fence before
    // accessing the allocation again or freeing the command buffer.
    unsafe {
        let producer = Producer::new(d, coherent, alignment, WORDS as u64 * 4, CODE);
        let pool = d
            .create_command_pool(&vk::CommandPoolCreateInfo::default(), None)
            .unwrap();
        let queue = d.get_device_queue(0, 0);
        for shape in [Shape::Arrays, Shape::U16, Shape::U32] {
            for counted in [false, true] {
                let command = d
                    .allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default()
                            .command_pool(pool)
                            .command_buffer_count(1),
                    )
                    .unwrap()[0];
                d.begin_command_buffer(command, &vk::CommandBufferBeginInfo::default())
                    .unwrap();
                producer.record(command, shape, counted);
                d.end_command_buffer(command).unwrap();
                let submits =
                    [vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&command))];
                for phase in [false, true, false] {
                    producer
                        .args
                        .initialize(&[[u32::from(phase), SEED, SEED, SEED]]);
                    let fence = d
                        .create_fence(&vk::FenceCreateInfo::default(), None)
                        .unwrap();
                    d.queue_submit(queue, &submits, fence).unwrap();
                    d.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
                    producer.args.inspect(|words| {
                        assert_eq!(
                            words,
                            shape.records(phase, counted),
                            "producer {shape:?}, counted={counted}, phase={phase}"
                        )
                    });
                    d.destroy_fence(fence, None);
                }
                d.free_command_buffers(pool, &[command]);
            }
        }
        d.destroy_command_pool(pool, None);
    }
}

#[test]
#[ignore = "isolated Lavapipe ICD and Khronos validation, no physical device"]
fn software_indirect_draw_reference() {
    reference::reference(TEST, &[], |_, i, p, name| {
        readback(i, p, &format!("software {name}"), false)
    });
}

pub(in crate::device::tests) fn readback(
    i: &ash::Instance,
    p: vk::PhysicalDevice,
    label: &str,
    require_count: bool,
) {
    // SAFETY: the reference and board callers retain this instance and
    // physical device until the last queue operation and destruction.
    unsafe {
        features(p, i.fp_v1_1().get_physical_device_features2);
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f = vk::PhysicalDeviceFeatures2::default().push_next(&mut v12);
        i.get_physical_device_features2(p, &mut f);
        assert_eq!(
            (
                f.features.multi_draw_indirect,
                f.features.draw_indirect_first_instance
            ),
            (1, 1)
        );
        assert_eq!(v12.timeline_semaphore, 1);
        let counted = v12.draw_indirect_count == 1;
        assert!(!require_count || counted);
        let limits = i.get_physical_device_properties(p).limits;
        assert!(limits.max_draw_indirect_count >= 5);
        let bits = i.get_physical_device_queue_family_properties(p)[0].timestamp_valid_bits;
        assert!(matches!(bits, 0 | 36..=64));
        let memory = i.get_physical_device_memory_properties(p);
        let need = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let coherent = memory.memory_types[..memory.memory_type_count as usize]
            .iter()
            .enumerate()
            .filter(|(_, m)| m.property_flags.contains(need))
            .fold(0, |v, (j, _)| v | 1 << j);
        let mut single =
            vk::PhysicalDeviceShaderDrawParametersFeatures::default().shader_draw_parameters(true);
        let mut enabled = vk::PhysicalDeviceVulkan12Features::default()
            .timeline_semaphore(true)
            .draw_indirect_count(counted);
        let mut v13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true);
        let base = vk::PhysicalDeviceFeatures::default()
            .multi_draw_indirect(true)
            .draw_indirect_first_instance(true);
        let d = i
            .create_device(
                p,
                &vk::DeviceCreateInfo::default()
                    .queue_create_infos(&[
                        vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.])
                    ])
                    .enabled_features(&base)
                    .push_next(&mut single)
                    .push_next(&mut enabled)
                    .push_next(&mut v13),
                None,
            )
            .unwrap();
        let writer = Producer::new(
            &d,
            coherent,
            limits.min_storage_buffer_offset_alignment,
            WORDS as u64 * 4,
            CODE,
        );
        for count_buffer in [false, true] {
            if count_buffer && !counted {
                eprintln!(
                    "software indirect count commands skipped, drawIndirectCount unavailable"
                );
                continue;
            }
            for dynamic in [false, true] {
                for format in [vk::Format::R8G8B8A8_UNORM, vk::Format::B8G8R8A8_UNORM] {
                    for shape in [Shape::Arrays, Shape::U16, Shape::U32] {
                        let replay = Replay {
                            d: &d,
                            coherent,
                            format,
                            dynamic,
                            bits,
                        };
                        run(replay, &writer, shape, count_buffer);
                        eprintln!(
                            "{label}, indirect draw {shape:?} count_buffer={count_buffer} dynamic={dynamic} format={} timestamp_bits={bits} modules=8 submissions=24 pixels=3072 producer, DrawIndex, timeline and guards verified",
                            format.as_raw()
                        );
                    }
                }
            }
        }
        drop(writer);
        d.destroy_device(None);
    }
}
