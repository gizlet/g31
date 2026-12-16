//! Legacy and Sync2 device events with an image transition between two
//! primaries. The producer is recorded once, before the host uploads A/B/A.
//! Compare both images and every row guard after the consumer's fence.
use super::*;
use crate::device::tests::storage::{GUARD, Storage};

const TEST: &str = "device::tests::draw::events::software_image_event_reference";
const ROW: usize = 20;
const HEIGHT: usize = 8;
const PIXELS: usize = ROW * HEIGHT;
type Page = [[u32; 4]; PIXELS / 4];

fn source(phase: u32) -> Page {
    let mut page = [[GUARD; 4]; PIXELS / 4];
    for y in 0..HEIGHT {
        for x in 0..16 {
            page.as_flattened_mut()[y * ROW + x] =
                u32::from_le_bytes([x as u8 * 13, y as u8 * 17, (phase * 91 + 7) as u8, 255]);
        }
    }
    page
}
fn expected(phase: u32) -> Vec<u32> {
    let src = source(phase);
    let mut out = vec![GUARD; 2 * PIXELS];
    out[..PIXELS].copy_from_slice(src.as_flattened());
    for y in 0..HEIGHT {
        for x in 0..16 {
            out[PIXELS + y * ROW + x] = if (1..13).contains(&x) && (1..7).contains(&y) {
                src.as_flattened()[y * ROW + x + 1]
            } else {
                u32::from_le_bytes([0, 0, 255, 255])
            };
        }
    }
    out
}

fn range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .level_count(1)
        .layer_count(1)
}
fn barrier(
    image: vk::Image,
    old: L,
    new: L,
    src: Stage,
    dst: Stage,
    read: Access,
    write: Access,
) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .image(image)
        .subresource_range(range())
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .old_layout(old)
        .new_layout(new)
        .src_stage_mask(src)
        .dst_stage_mask(dst)
        .src_access_mask(read)
        .dst_access_mask(write)
}

struct Pair {
    images: [(vk::Image, vk::DeviceMemory); 2],
    event: vk::Event,
}
impl Pair {
    unsafe fn new(d: &ash::Device, types: u32) -> Self {
        unsafe {
            let mut images = [(vk::Image::null(), vk::DeviceMemory::null()); 2];
            for (i, pair) in images.iter_mut().enumerate() {
                let image = d
                    .create_image(
                        &vk::ImageCreateInfo::default()
                            .image_type(vk::ImageType::TYPE_2D)
                            .extent(vk::Extent3D {
                                width: 16,
                                height: 8,
                                depth: 1,
                            })
                            .format(vk::Format::R8G8B8A8_UNORM)
                            .mip_levels(1)
                            .array_layers(1)
                            .samples(vk::SampleCountFlags::TYPE_1)
                            .tiling(vk::ImageTiling::LINEAR)
                            .usage(
                                vk::ImageUsageFlags::TRANSFER_SRC
                                    | vk::ImageUsageFlags::TRANSFER_DST,
                            ),
                        None,
                    )
                    .unwrap();
                let req = d.get_image_memory_requirements(image);
                let mask = req.memory_type_bits & types;
                assert_ne!(mask, 0);
                let base = req.alignment.max(64) * (i as u64 + 1);
                let mem = d
                    .allocate_memory(
                        &vk::MemoryAllocateInfo::default()
                            .memory_type_index(mask.trailing_zeros())
                            .allocation_size(base + req.size + 64),
                        None,
                    )
                    .unwrap();
                d.bind_image_memory(image, mem, base).unwrap();
                *pair = (image, mem);
            }
            let event = d
                .create_event(
                    &vk::EventCreateInfo::default().flags(vk::EventCreateFlags::DEVICE_ONLY),
                    None,
                )
                .unwrap();
            Self { images, event }
        }
    }

    unsafe fn record(
        &self,
        d: &ash::Device,
        primary: &[vk::CommandBuffer],
        input: &Storage<'_>,
        output: &Storage<'_>,
        modern: bool,
    ) {
        let src = self.images[0].0;
        let dst = self.images[1].0;
        let a = primary[0];
        let b = primary[1];
        let read = L::TRANSFER_SRC_OPTIMAL;
        let write = L::TRANSFER_DST_OPTIMAL;
        let layer = vk::ImageSubresourceLayers::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .layer_count(1);
        let row = |offset| {
            vk::BufferImageCopy2::default()
                .buffer_offset(offset)
                .buffer_row_length(ROW as u32)
                .image_extent(vk::Extent3D {
                    width: 16,
                    height: 8,
                    depth: 1,
                })
                .image_subresource(layer)
        };
        let begin = |image| {
            barrier(
                image,
                L::UNDEFINED,
                write,
                Stage::TOP_OF_PIPE,
                Stage::ALL_TRANSFER,
                Access::empty(),
                Access::TRANSFER_WRITE,
            )
        };
        let publish = |image| {
            barrier(
                image,
                write,
                read,
                Stage::COPY,
                Stage::COPY,
                Access::TRANSFER_WRITE,
                Access::TRANSFER_READ,
            )
        };
        let dep = [publish(src)];
        let signal = vk::DependencyInfo::default().image_memory_barriers(&dep);
        unsafe {
            d.begin_command_buffer(a, &Default::default()).unwrap();
            d.cmd_pipeline_barrier2(
                a,
                &vk::DependencyInfo::default().image_memory_barriers(&[begin(src)]),
            );
            d.cmd_copy_buffer_to_image2(
                a,
                &vk::CopyBufferToImageInfo2::default()
                    .src_buffer(input.buffer)
                    .dst_image(src)
                    .dst_image_layout(write)
                    .regions(&[row(input.offset)]),
            );
            if modern {
                d.cmd_set_event2(a, self.event, &signal);
            } else {
                d.cmd_set_event(a, self.event, vk::PipelineStageFlags::TRANSFER);
            }
            d.end_command_buffer(a).unwrap();
            d.begin_command_buffer(b, &Default::default()).unwrap();
            d.cmd_pipeline_barrier2(
                b,
                &vk::DependencyInfo::default().image_memory_barriers(&[begin(dst)]),
            );
            d.cmd_clear_color_image(
                b,
                dst,
                write,
                &vk::ClearColorValue {
                    float32: [0., 0., 1., 1.],
                },
                &[range()],
            );
            if modern {
                d.cmd_wait_events2(b, &[self.event], &[signal]);
            } else {
                let transfer = vk::PipelineStageFlags::TRANSFER;
                let transition = vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(src)
                    .old_layout(write)
                    .new_layout(read)
                    .subresource_range(range());
                d.cmd_wait_events(
                    b,
                    &[self.event],
                    transfer,
                    transfer,
                    &[],
                    &[],
                    &[transition],
                );
            }
            let clear = barrier(
                dst,
                write,
                write,
                Stage::CLEAR,
                Stage::COPY,
                Access::TRANSFER_WRITE,
                Access::TRANSFER_WRITE,
            );
            d.cmd_pipeline_barrier2(
                b,
                &vk::DependencyInfo::default().image_memory_barriers(&[clear]),
            );
            let region = [vk::ImageCopy2::default()
                .src_subresource(layer)
                .dst_subresource(layer)
                .src_offset(vk::Offset3D { x: 2, y: 1, z: 0 })
                .dst_offset(vk::Offset3D { x: 1, y: 1, z: 0 })
                .extent(vk::Extent3D {
                    width: 12,
                    height: 6,
                    depth: 1,
                })];
            d.cmd_copy_image2(
                b,
                &vk::CopyImageInfo2::default()
                    .src_image(src)
                    .src_image_layout(read)
                    .dst_image(dst)
                    .dst_image_layout(write)
                    .regions(&region),
            );
            // Include the untouched blue border written at the CLEAR stage.
            let ready = barrier(
                dst,
                write,
                read,
                Stage::ALL_TRANSFER,
                Stage::COPY,
                Access::TRANSFER_WRITE,
                Access::TRANSFER_READ,
            );
            d.cmd_pipeline_barrier2(
                b,
                &vk::DependencyInfo::default().image_memory_barriers(&[ready]),
            );
            for (i, image) in [src, dst].into_iter().enumerate() {
                let at = output.offset + (i * PIXELS * 4) as u64;
                d.cmd_copy_image_to_buffer2(
                    b,
                    &vk::CopyImageToBufferInfo2::default()
                        .src_image(image)
                        .src_image_layout(read)
                        .dst_buffer(output.buffer)
                        .regions(&[row(at)]),
                );
            }
            if modern {
                d.cmd_reset_event2(b, self.event, Stage::ALL_COMMANDS);
            } else {
                d.cmd_reset_event(b, self.event, vk::PipelineStageFlags::ALL_COMMANDS);
            }
            let host = [vk::MemoryBarrier2::default()
                .src_stage_mask(Stage::COPY)
                .src_access_mask(Access::TRANSFER_WRITE)
                .dst_stage_mask(Stage::HOST)
                .dst_access_mask(Access::HOST_READ)];
            d.cmd_pipeline_barrier2(b, &vk::DependencyInfo::default().memory_barriers(&host));
            d.end_command_buffer(b).unwrap();
        }
    }
}
unsafe fn exercise(d: &ash::Device, coherent: u32, label: &str) {
    for modern in [false, true] {
        unsafe {
            run(d, coherent, label, modern);
        }
    }
}

unsafe fn run(d: &ash::Device, coherent: u32, label: &str, modern: bool) {
    // SAFETY: all bindings belong to one device and remain live until
    // both recordings retire. Coherent host accesses bracket each pair.
    unsafe {
        let images = Pair::new(d, coherent);
        let input = Storage::new(
            d,
            coherent,
            32,
            PIXELS as u64 * 4,
            vk::BufferUsageFlags::TRANSFER_SRC,
        );
        let output = Storage::new(
            d,
            coherent,
            48,
            PIXELS as u64 * 8,
            vk::BufferUsageFlags::TRANSFER_DST,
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
        images.record(d, &primary, &input, &output, modern);
        let queue = d.get_device_queue(0, 0);
        let fence = d.create_fence(&Default::default(), None).unwrap();
        for phase in [0, 1, 0] {
            let original = source(phase);
            input.initialize(&original);
            output.initialize(&[]);
            let a = [vk::CommandBufferSubmitInfo::default().command_buffer(primary[0])];
            let b = [vk::CommandBufferSubmitInfo::default().command_buffer(primary[1])];
            let submits = [
                vk::SubmitInfo2::default().command_buffer_infos(&a),
                vk::SubmitInfo2::default().command_buffer_infos(&b),
            ];
            d.queue_submit2(queue, &submits, fence).unwrap();
            d.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
            d.reset_fences(&[fence]).unwrap();
            input.verify(&original);
            let wanted = expected(phase);
            output.inspect(|got| {
                assert_eq!(got.len(), wanted.len());
                for (k, (a, b)) in got.iter().zip(wanted).enumerate() {
                    assert_eq!(
                        *a,
                        b,
                        "phase {phase} image {} row {} column {}",
                        k / PIXELS,
                        (k % PIXELS) / ROW,
                        k % ROW
                    );
                }
            });
        }
        d.destroy_command_pool(pool, None);
        d.destroy_fence(fence, None);
        d.destroy_event(images.event, None);
        for (image, mem) in images.images {
            d.destroy_image(image, None);
            d.free_memory(mem, None);
        }
    }
    eprintln!(
        "{label} image events sync2={modern} primaries=2 phases=3 pixels=768 row_guards=192 copy and clear verified"
    );
}

#[test]
#[ignore = "requires an isolated Lavapipe ICD and Khronos validation"]
fn software_image_event_reference() {
    reference::reference(TEST, &[], |_, instance, p, name| unsafe {
        let mem = instance.get_physical_device_memory_properties(p);
        let need = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let coherent = mem.memory_types[..mem.memory_type_count as usize]
            .iter()
            .enumerate()
            .filter(|(_, t)| t.property_flags.contains(need))
            .fold(0, |m, (i, _)| m | 1 << i);
        let mut sync = vk::PhysicalDeviceVulkan13Features::default().synchronization2(true);
        let d = instance
            .create_device(
                p,
                &vk::DeviceCreateInfo::default()
                    .queue_create_infos(&[
                        vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.0])
                    ])
                    .push_next(&mut sync),
                None,
            )
            .unwrap();
        exercise(&d, coherent, &format!("software {name},"));
        d.destroy_device(None);
    });
}

#[cfg(target_arch = "aarch64")]
#[test]
#[ignore = "requires an explicitly selected render node and submits image transfers"]
fn hardware_image_event_readback() {
    let physical = crate::physical::diagnostic().expect("select a G31 render node");
    let p = vk::PhysicalDevice::from_raw(ptr::from_ref(&physical).expose_provenance() as u64);
    // SAFETY: only the explicitly selected driver's own dispatch is used.
    unsafe {
        let mut device = vk::Device::null();
        let mut sync = vk::PhysicalDeviceVulkan13Features::default().synchronization2(true);
        let queues = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.0])];
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .push_next(&mut sync);
        assert_eq!(
            open(p, &info, ptr::null(), &mut device),
            vk::Result::SUCCESS
        );
        let d = ash::Device::load_with(
            |n| proc_addr(device, n.as_ptr()).map_or(ptr::null(), |f| f as *const c_void),
            device,
        );
        exercise(&d, 1, "hardware");
        d.destroy_device(None);
    }
}
