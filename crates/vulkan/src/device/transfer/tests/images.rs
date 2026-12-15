//! Black-box PFN tests for linear images. Observe only the final ABI
//! transfer log and public submission results, never image internals.
pub(super) mod blit;
mod blocks;
use super::*;
use vk::{Format as F, ImageLayout as L, ImageUsageFlags as ImageUsage};

const COLOR: vk::ImageAspectFlags = vk::ImageAspectFlags::COLOR;
const READ: L = L::TRANSFER_SRC_OPTIMAL;
const WRITE: L = L::TRANSFER_DST_OPTIMAL;
const RGBA: F = F::R8G8B8A8_UNORM;

fn layers() -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers::default()
        .aspect_mask(COLOR)
        .layer_count(1)
}
fn range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(COLOR)
        .level_count(1)
        .layer_count(1)
}
fn offset(x: i32, y: i32) -> vk::Offset3D {
    vk::Offset3D { x, y, z: 0 }
}
fn extent(width: u32, height: u32) -> vk::Extent3D {
    vk::Extent3D {
        width,
        height,
        depth: 1,
    }
}
fn desc(format: F, width: u32, height: u32) -> vk::ImageCreateInfo<'static> {
    vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(extent(width, height))
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::LINEAR)
        .usage(ImageUsage::TRANSFER_SRC | ImageUsage::TRANSFER_DST)
}

impl Client {
    fn image(&mut self, info: vk::ImageCreateInfo<'_>, offset: u64) -> vk::Image {
        unsafe {
            let image = self.api.create_image(&info, None).unwrap();
            self.images.push(image);
            let req = self.api.get_image_memory_requirements(image);
            let memory = self.allocate(offset + req.size);
            self.api.bind_image_memory(image, memory, offset).unwrap();
            image
        }
    }
    fn transition(&self, image: vk::Image, old: L, new: L) {
        let barrier = vk::ImageMemoryBarrier::default()
            .image(image)
            .old_layout(old)
            .new_layout(new)
            .src_access_mask(if old == L::UNDEFINED {
                vk::AccessFlags::empty()
            } else {
                vk::AccessFlags::TRANSFER_WRITE
            })
            .dst_access_mask(if new == WRITE {
                vk::AccessFlags::TRANSFER_WRITE
            } else {
                vk::AccessFlags::TRANSFER_READ
            })
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .subresource_range(range());
        unsafe {
            self.api.cmd_pipeline_barrier(
                self.cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier],
            );
        }
    }
    fn transition2(&self, image: vk::Image, old: L, new: L) {
        let barriers = [vk::ImageMemoryBarrier2::default()
            .image(image)
            .old_layout(old)
            .new_layout(new)
            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(if old == L::UNDEFINED {
                vk::AccessFlags2::empty()
            } else {
                vk::AccessFlags2::TRANSFER_WRITE
            })
            .dst_access_mask(if new == WRITE {
                vk::AccessFlags2::TRANSFER_WRITE
            } else {
                vk::AccessFlags2::TRANSFER_READ
            })
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .subresource_range(range())];
        let dependency = vk::DependencyInfo::default().image_memory_barriers(&barriers);
        unsafe { self.api.cmd_pipeline_barrier2(self.cmd, &dependency) };
    }
    fn finish(&self) {
        unsafe { self.api.end_command_buffer(self.cmd) }.unwrap();
    }
}

#[test]
fn padded_rows_and_caller_provided_pitches_generate_exact_offsets_in_order() {
    let mut c = Client::new(true);
    let buf = c.bound(256, SRC | DST, 12);
    let a = c.image(desc(RGBA, 17, 4), 64);
    let b = c.image(desc(RGBA, 17, 4), 128);
    let mut color = vk::ClearColorValue {
        float32: [1., 0., 1., 0.],
    };
    let mut upload = [vk::BufferImageCopy::default()
        .buffer_offset(4)
        .buffer_row_length(6)
        .buffer_image_height(4)
        .image_subresource(layers())
        .image_offset(offset(2, 1))
        .image_extent(extent(3, 3))];
    let mut copy = [vk::ImageCopy::default()
        .src_subresource(layers())
        .src_offset(offset(2, 1))
        .dst_subresource(layers())
        .dst_offset(offset(1, 0))
        .extent(extent(3, 3))];
    let mut download = [upload[0]
        .buffer_offset(96)
        .buffer_row_length(8)
        .image_offset(offset(1, 0))];
    c.begin();
    unsafe {
        c.transition(a, L::UNDEFINED, WRITE);
        c.api
            .cmd_clear_color_image(c.cmd, a, WRITE, &color, &[range()]);
        c.transition(a, WRITE, WRITE);
        c.api
            .cmd_copy_buffer_to_image(c.cmd, buf, a, WRITE, &upload);
        c.transition(a, WRITE, READ);
        c.transition(b, L::UNDEFINED, WRITE);
        c.api.cmd_copy_image(c.cmd, a, READ, b, WRITE, &copy);
        c.transition(b, WRITE, READ);
        c.api
            .cmd_copy_image_to_buffer(c.cmd, b, READ, buf, &download);
        color.uint32 = [0; 4];
        upload.fill(vk::BufferImageCopy::default());
        download.fill(vk::BufferImageCopy::default());
        copy.fill(vk::ImageCopy::default());
        std::hint::black_box((&color, &upload, &download, &copy));
    }
    c.finish();
    assert!(c.trace().events.is_empty());
    c.run();
    let trace = c.trace();
    assert!(!trace.overlap);
    let events = &trace.events;
    assert_eq!(events.len(), 13);
    let (first, second, buffer) = (events[0].dst, events[7].dst, events[4].src);
    assert!(first != second && first != buffer && second != buffer && buffer != 0);
    // All widths are independent of pitch. No transfer writes row padding.
    for (i, e) in events[..4].iter().enumerate() {
        assert_eq!(
            (e.src, e.dst, e.offset, e.bytes, e.word),
            (0, first, 64 + 128 * i as u64, 68, 0x00ff00ff)
        );
    }
    for (group, (source, start, sstep, destination, at, dstep)) in [
        (buffer, 16, 24, first, 200, 128),
        (first, 200, 128, second, 132, 128),
        (second, 132, 128, buffer, 108, 32),
    ]
    .into_iter()
    .enumerate()
    {
        for row in 0..3 {
            let e = &events[4 + 3 * group + row];
            let y = row as u64;
            assert_eq!(
                (e.src, e.start, e.dst, e.offset, e.bytes, e.word),
                (
                    source,
                    start + sstep * y,
                    destination,
                    at + dstep * y,
                    12,
                    0
                )
            );
            assert!(e.inline.is_empty());
        }
    }
}

#[test]
fn copy_commands2_and_sync2_merge_only_jointly_contiguous_rows() {
    let mut c = Client::features(true, true);
    let buf = c.bound(512, SRC | DST, 4);
    let a = c.image(desc(RGBA, 16, 3), 64);
    let b = c.image(desc(RGBA, 16, 3), 128);
    let upload = [vk::BufferImageCopy2::default()
        .buffer_offset(8)
        .image_subresource(layers())
        .image_extent(extent(16, 3))];
    let download = [upload[0].buffer_offset(208)];
    let regions = [vk::ImageCopy2::default()
        .src_subresource(layers())
        .dst_subresource(layers())
        .extent(extent(16, 3))];
    c.begin();
    unsafe {
        c.transition2(a, L::UNDEFINED, WRITE);
        c.api.cmd_copy_buffer_to_image2(
            c.cmd,
            &vk::CopyBufferToImageInfo2::default()
                .src_buffer(buf)
                .dst_image(a)
                .dst_image_layout(WRITE)
                .regions(&upload),
        );
        c.transition2(a, WRITE, READ);
        c.transition2(b, L::UNDEFINED, WRITE);
        c.api.cmd_copy_image2(
            c.cmd,
            &vk::CopyImageInfo2::default()
                .src_image(a)
                .src_image_layout(READ)
                .dst_image(b)
                .dst_image_layout(WRITE)
                .regions(&regions),
        );
        c.transition2(b, WRITE, READ);
        c.api.cmd_copy_image_to_buffer2(
            c.cmd,
            &vk::CopyImageToBufferInfo2::default()
                .src_image(b)
                .src_image_layout(READ)
                .dst_buffer(buf)
                .regions(&download),
        );
    }
    c.finish();
    c.run();
    let trace = c.trace();
    let events = &trace.events;
    assert_eq!(events.len(), 3);
    let (x, y, z) = (events[0].src, events[0].dst, events[1].dst);
    assert!(x != y && y != z && x != z);
    let summary: Vec<_> = events
        .iter()
        .map(|e| (e.src, e.start, e.dst, e.offset, e.bytes))
        .collect();
    assert_eq!(
        summary,
        [
            (x, 12, y, 64, 192),
            (y, 64, z, 128, 192),
            (z, 128, x, 212, 192)
        ]
    );
}

#[test]
fn clear_formats_match_their_byte_order_and_numeric_type() {
    let mut c = Client::new(true);
    for (format, value, bytes) in [
        (
            RGBA,
            vk::ClearColorValue {
                float32: [0.25, 0.5, 0.75, 1.],
            },
            [64, 128, 191, 255],
        ),
        (
            F::B8G8R8A8_UNORM,
            vk::ClearColorValue {
                float32: [1., 0., 0., 1.],
            },
            [0, 0, 255, 255],
        ),
        (
            F::R8G8B8A8_UINT,
            vk::ClearColorValue {
                uint32: [0, 3, 127, 255],
            },
            [0, 3, 127, 255],
        ),
        (
            F::R8G8B8A8_SINT,
            vk::ClearColorValue {
                int32: [-1, -2, 127, -128],
            },
            [255, 254, 127, 128],
        ),
    ] {
        let a = c.image(desc(format, 16, 2), 64);
        c.begin();
        c.transition(a, L::UNDEFINED, WRITE);
        unsafe {
            c.api
                .cmd_clear_color_image(c.cmd, a, WRITE, &value, &[range()]);
        }
        c.finish();
        c.run();
        let trace = c.trace();
        let last = trace.events.last().unwrap();
        assert_eq!(
            (last.src, last.offset, last.bytes, last.word.to_le_bytes()),
            (0, 64, 128, bytes)
        );
    }
    assert_eq!(c.trace().events.len(), 4);
}

#[test]
fn rejected_submission_rolls_back_all_layout_changes_and_destroy_invalidates_replay() {
    let mut c = Client::new(true);
    let a = c.image(desc(RGBA, 16, 1), 0);
    let b = c.image(desc(RGBA, 16, 1), 0);
    c.begin();
    c.transition(a, L::UNDEFINED, WRITE);
    c.finish();
    c.run();
    let value = vk::ClearColorValue { float32: [1.; 4] };
    c.begin();
    unsafe {
        c.api
            .cmd_clear_color_image(c.cmd, a, WRITE, &value, &[range()]);
    }
    c.transition(a, WRITE, READ);
    // b is still UNDEFINED at the preceding submit's tail.
    c.transition(b, WRITE, READ);
    c.finish();
    assert!(c.submit().is_err());
    assert!(c.trace().events.is_empty());
    c.begin();
    unsafe {
        c.api
            .cmd_clear_color_image(c.cmd, a, WRITE, &value, &[range()]);
    }
    c.finish();
    c.run();
    assert_eq!(c.trace().events.len(), 1);
    unsafe { c.api.destroy_image(c.images.remove(0), None) };
    assert!(c.submit().is_err());
    assert_eq!(c.trace().events.len(), 1);
}

#[test]
fn invalid_regions_usage_subresources_and_expired_storage_never_dispatch() {
    let mut c = Client::new(true);
    let buf = c.bound(64, SRC | DST, 0);
    let a = c.image(desc(RGBA, 16, 3), 0);
    let read_only = c.image(desc(RGBA, 16, 3).usage(ImageUsage::TRANSFER_SRC), 0);
    let region = vk::BufferImageCopy::default()
        .image_subresource(layers())
        .image_extent(extent(3, 3));
    unsafe {
        for bad in [
            region.buffer_offset(2),
            region.buffer_offset(32),
            region.buffer_offset(u64::MAX - 3),
            region.buffer_row_length(2),
            region.buffer_image_height(2),
            region.image_offset(offset(-1, 0)),
            region.image_offset(offset(14, 0)),
            region.image_extent(extent(0, 3)),
            region.image_extent(extent(3, 4)),
            region.image_subresource(layers().base_array_layer(1)),
            region.image_subresource(layers().mip_level(1)),
            region.image_subresource(layers().aspect_mask(vk::ImageAspectFlags::DEPTH)),
        ] {
            c.reject(|api, cmd| api.cmd_copy_buffer_to_image(cmd, buf, a, WRITE, &[bad]));
        }
        let color = vk::ClearColorValue::default();
        c.reject(|api, cmd| api.cmd_clear_color_image(cmd, read_only, WRITE, &color, &[range()]));
        c.reject(|api, cmd| api.cmd_clear_color_image(cmd, a, READ, &color, &[range()]));
        c.reject(|api, cmd| {
            api.cmd_clear_color_image(cmd, a, WRITE, &color, &[range().level_count(2)])
        });
        c.reject(|api, cmd| api.cmd_copy_image_to_buffer(cmd, a, READ, buf, &[]));
        let alias = vk::ImageCopy::default()
            .src_subresource(layers())
            .dst_subresource(layers())
            .extent(extent(4, 2))
            .dst_offset(offset(3, 0));
        c.reject(|api, cmd| api.cmd_copy_image(cmd, a, L::GENERAL, a, L::GENERAL, &[alias]));
        c.begin();
        c.transition(read_only, L::UNDEFINED, READ);
        c.api
            .cmd_copy_image_to_buffer(c.cmd, read_only, READ, buf, &[region]);
        c.finish();
        c.api.free_memory(c.memory.pop().unwrap(), None);
        assert!(c.submit().is_err());
    }
    assert!(c.trace().events.is_empty());
}

#[test]
fn missing_handles_ranges_and_misaligned_structs_are_recording_errors() {
    let mut c = Client::new(true);
    let image = c.image(desc(RGBA, 4, 2), 64);
    let buffer = c.bound(64, SRC | DST, 0);
    let value = vk::ClearColorValue::default();
    let region = vk::BufferImageCopy::default()
        .image_subresource(layers())
        .image_extent(extent(4, 2));
    let missing = vk::Image::null();
    let storage = [0u64; 16];
    // Intentionally invalid parameters go through the raw PFNs. Misaligned
    // pointers still point within the local byte array and are never read.
    unsafe {
        let odd = storage.as_ptr().cast::<u8>().add(1);
        c.reject(|api, cmd| api.cmd_clear_color_image(cmd, image, WRITE, &value, &[]));
        c.reject(|api, cmd| api.cmd_clear_color_image(cmd, missing, WRITE, &value, &[range()]));
        c.reject(|api, cmd| {
            (api.fp_v1_0().cmd_clear_color_image)(cmd, image, WRITE, &value, 1, ptr::null())
        });
        c.reject(|api, cmd| {
            (api.fp_v1_0().cmd_clear_color_image)(cmd, image, WRITE, ptr::null(), 1, &range())
        });
        c.reject(|api, cmd| {
            (api.fp_v1_0().cmd_clear_color_image)(cmd, image, WRITE, odd.cast(), 1, &range())
        });
        c.reject(|api, cmd| {
            api.cmd_copy_buffer_to_image(cmd, vk::Buffer::null(), image, WRITE, &[region])
        });
        c.reject(|api, cmd| api.cmd_copy_image_to_buffer(cmd, missing, READ, buffer, &[region]));
        c.reject(|api, cmd| {
            (api.fp_v1_0().cmd_copy_image)(cmd, image, READ, missing, WRITE, 1, ptr::null())
        });
        c.reject(|api, cmd| {
            (api.fp_v1_0().cmd_copy_buffer_to_image)(cmd, buffer, image, WRITE, 1, odd.cast())
        });
        c.reject(|api, cmd| (api.fp_v1_3().cmd_copy_buffer_to_image2)(cmd, ptr::null()));
        c.reject(|api, cmd| (api.fp_v1_3().cmd_copy_image2)(cmd, odd.cast()));
        let missing_regions = vk::CopyImageToBufferInfo2 {
            src_image: image,
            src_image_layout: READ,
            dst_buffer: buffer,
            region_count: 1,
            p_regions: ptr::null(),
            ..Default::default()
        };
        c.reject(|api, cmd| api.cmd_copy_image_to_buffer2(cmd, &missing_regions));
        let bad_region = vk::BufferImageCopy2 {
            s_type: vk::StructureType::BUFFER_COPY_2,
            image_subresource: layers(),
            image_extent: extent(4, 2),
            ..Default::default()
        };
        c.reject(|api, cmd| {
            api.cmd_copy_image_to_buffer2(cmd, &missing_regions.regions(&[bad_region]))
        });
        let bad_offset = vk::BufferImageCopy2::default()
            .buffer_offset(3)
            .image_subresource(layers())
            .image_extent(extent(4, 2));
        c.reject(|api, cmd| {
            api.cmd_copy_image_to_buffer2(cmd, &missing_regions.regions(&[bad_offset]))
        });
    }
    assert!(c.trace().events.is_empty());
}

#[test]
fn undefined_old_layout_discards_prior_state_but_equal_sync2_preserves_it() {
    let mut c = Client::features(true, true);
    let a = c.image(desc(RGBA, 16, 1).initial_layout(L::PREINITIALIZED), 0);
    let buffer = c.bound(64, DST, 0);
    let paint = vk::ClearColorValue {
        float32: [1., 0., 0., 1.],
    };
    let all = range()
        .level_count(vk::REMAINING_MIP_LEVELS)
        .layer_count(vk::REMAINING_ARRAY_LAYERS);
    c.begin();
    c.transition(a, L::PREINITIALIZED, WRITE);
    unsafe {
        c.api.cmd_clear_color_image(c.cmd, a, WRITE, &paint, &[all]);
    }
    c.finish();
    c.log.lock().unwrap().stall = true;
    c.submit().unwrap();
    // A second stream sees the projected queue tail even before the first
    // fence signals. Equal sync2 layouts must not replace WRITE by UNDEFINED.
    let alloc = vk::CommandBufferAllocateInfo::default()
        .command_pool(c.pool)
        .command_buffer_count(1);
    c.cmd = unsafe { c.api.allocate_command_buffers(&alloc) }.unwrap()[0];
    c.begin();
    c.transition2(a, L::UNDEFINED, L::UNDEFINED);
    c.transition2(a, WRITE, READ);
    let row = vk::BufferImageCopy::default()
        .image_subresource(layers())
        .image_extent(extent(16, 1));
    unsafe {
        c.api
            .cmd_copy_image_to_buffer(c.cmd, a, READ, buffer, &[row]);
    }
    c.finish();
    c.submit().unwrap();
    c.log.lock().unwrap().stall = false;
    unsafe { c.api.queue_wait_idle(c.queue) }.unwrap();
    assert_eq!(c.trace().events.len(), 2);
    // PREINITIALIZED is a specific old state. Only UNDEFINED permits a
    // discard regardless of which prior layout is tracked.
    c.begin();
    c.transition(a, L::PREINITIALIZED, WRITE);
    c.finish();
    assert!(c.submit().is_err());
    c.begin();
    c.transition(a, L::UNDEFINED, WRITE);
    unsafe {
        c.api.cmd_clear_color_image(c.cmd, a, WRITE, &paint, &[all]);
    }
    c.finish();
    c.run();
    let trace = c.trace();
    assert_eq!(trace.events.len(), 3);
    assert!(!trace.overlap);
    assert_eq!(trace.events[0].dst, trace.events[1].src);
    assert_eq!(trace.events[0], trace.events[2]);
}

#[test]
fn same_image_regions_require_disjoint_source_and_destination_unions() {
    let mut c = Client::new(true);
    let a = c.image(desc(RGBA, 16, 2), 64);
    let left = vk::ImageCopy::default()
        .src_subresource(layers())
        .dst_subresource(layers())
        .extent(extent(4, 2))
        .dst_offset(offset(4, 0));
    let right = left.src_offset(offset(4, 0)).dst_offset(offset(8, 0));
    // Each region is disjoint in isolation. The second reads the first's
    // destination, including across the second row.
    c.reject(|api, cmd| unsafe {
        api.cmd_copy_image(cmd, a, L::GENERAL, a, L::GENERAL, &[left, right]);
    });
    c.begin();
    c.transition(a, L::UNDEFINED, L::GENERAL);
    unsafe {
        c.api
            .cmd_copy_image(c.cmd, a, L::GENERAL, a, L::GENERAL, &[left]);
    }
    c.finish();
    c.run();
    let trace = c.trace();
    assert_eq!(trace.events.len(), 2);
    for (y, event) in trace.events.iter().enumerate() {
        assert_eq!(event.src, event.dst);
        let start = 64 + 64 * y as u64;
        assert_eq!(
            (event.start, event.offset, event.bytes),
            (start, start + 16, 16)
        );
    }
}

#[test]
fn row_pitch_is_limited_even_when_one_row_never_advances_the_buffer_pointer() {
    let mut c = Client::new(true);
    let a = c.image(desc(RGBA, 1, 1), 0);
    let buffer = c.bound(4, SRC | DST, 0);
    let max_texels = i32::MAX as u32 / 4;
    let pixel = vk::BufferImageCopy::default()
        .image_subresource(layers())
        .image_extent(extent(1, 1))
        .buffer_row_length(max_texels);
    // VUID 09108 constrains byte pitch separately from the copied region.
    for length in [max_texels + 1, u32::MAX] {
        c.reject(|api, cmd| unsafe {
            api.cmd_copy_buffer_to_image(cmd, buffer, a, WRITE, &[pixel.buffer_row_length(length)]);
        });
        c.reject(|api, cmd| unsafe {
            let regions = [vk::BufferImageCopy2::default()
                .image_subresource(layers())
                .image_extent(extent(1, 1))
                .buffer_row_length(length)];
            api.cmd_copy_image_to_buffer2(
                cmd,
                &vk::CopyImageToBufferInfo2::default()
                    .src_image(a)
                    .src_image_layout(READ)
                    .dst_buffer(buffer)
                    .regions(&regions),
            );
        });
    }
    c.begin();
    c.transition(a, L::UNDEFINED, WRITE);
    unsafe {
        c.api
            .cmd_copy_buffer_to_image(c.cmd, buffer, a, WRITE, &[pixel]);
    }
    c.finish();
    c.run();
    let trace = c.trace();
    assert_eq!(trace.events.len(), 1);
    assert_eq!(trace.events[0].bytes, 4);
}
