//! Exercise the real PFNs, including address translation and per-mip queue
//! admission. The test core records GPU transfer parameters only.
use super::*;
use vk::{AccessFlags2 as Access, PipelineStageFlags2 as Stage};

fn sampled(format: F, w: u32, h: u32, mips: u32) -> vk::ImageCreateInfo<'static> {
    desc(format, w, h)
        .tiling(vk::ImageTiling::OPTIMAL)
        .mip_levels(mips)
        .usage(ImageUsage::TRANSFER_SRC | ImageUsage::TRANSFER_DST | ImageUsage::SAMPLED)
}
fn astc() -> vk::ImageCreateInfo<'static> {
    sampled(F::ASTC_5X4_SRGB_BLOCK, 47, 19, 6)
}
fn transition(c: &Client, i: vk::Image, old: L, new: L, first: u32, n: u32) {
    let scope = |l| match l {
        L::SHADER_READ_ONLY_OPTIMAL | L::READ_ONLY_OPTIMAL => {
            (Stage::FRAGMENT_SHADER, Access::SHADER_SAMPLED_READ)
        }
        L::UNDEFINED => (Stage::NONE, Access::NONE),
        READ => (Stage::BLIT, Access::TRANSFER_READ),
        _ => (Stage::ALL_TRANSFER, Access::TRANSFER_WRITE),
    };
    let (src, read) = scope(old);
    let (dst, write) = scope(new);
    let barriers = [vk::ImageMemoryBarrier2::default()
        .image(i)
        .old_layout(old)
        .new_layout(new)
        .src_stage_mask(src)
        .src_access_mask(read)
        .dst_stage_mask(dst)
        .dst_access_mask(write)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .subresource_range(range().base_mip_level(first).level_count(n))];
    unsafe {
        c.api.cmd_pipeline_barrier2(
            c.cmd,
            &vk::DependencyInfo::default().image_memory_barriers(&barriers),
        );
    }
}

#[test]
fn non_square_blocks_copy_mip_edge_and_tail_at_absolute_bo_offsets() {
    let mut c = Client::features(true, true);
    let buffer = c.bound(512, SRC | DST, 12);
    let a = c.image(astc(), 128);
    let b = c.image(astc().format(F::ASTC_5X4_UNORM_BLOCK), 256);
    let edge = vk::BufferImageCopy::default()
        .buffer_offset(16)
        .buffer_row_length(30)
        .buffer_image_height(12)
        .image_subresource(layers().mip_level(1))
        .image_offset(offset(5, 4))
        .image_extent(extent(18, 5));
    let tail = vk::BufferImageCopy::default()
        .buffer_offset(176)
        .image_subresource(layers().mip_level(5))
        .image_extent(extent(1, 1));
    let copy = [edge, tail].map(|r| {
        vk::ImageCopy2::default()
            .src_subresource(r.image_subresource)
            .src_offset(r.image_offset)
            .dst_subresource(r.image_subresource)
            .dst_offset(r.image_offset)
            .extent(r.image_extent)
    });
    let download = [edge, tail].map(|r| {
        vk::BufferImageCopy2::default()
            .buffer_offset(r.buffer_offset + 192)
            .image_subresource(r.image_subresource)
            .image_offset(r.image_offset)
            .image_extent(r.image_extent)
    });
    c.begin();
    unsafe {
        transition(&c, a, L::UNDEFINED, WRITE, 1, vk::REMAINING_MIP_LEVELS);
        c.api
            .cmd_copy_buffer_to_image(c.cmd, buffer, a, WRITE, &[edge, tail]);
        transition(&c, a, WRITE, READ, 1, vk::REMAINING_MIP_LEVELS);
        transition(&c, b, L::UNDEFINED, WRITE, 1, vk::REMAINING_MIP_LEVELS);
        c.api.cmd_copy_image2(
            c.cmd,
            &vk::CopyImageInfo2::default()
                .src_image(a)
                .src_image_layout(READ)
                .dst_image(b)
                .dst_image_layout(WRITE)
                .regions(&copy),
        );
        transition(&c, b, WRITE, READ, 1, vk::REMAINING_MIP_LEVELS);
        c.api.cmd_copy_image_to_buffer2(
            c.cmd,
            &vk::CopyImageToBufferInfo2::default()
                .src_image(b)
                .src_image_layout(READ)
                .dst_buffer(buffer)
                .regions(&download),
        );
        transition(&c, b, READ, L::SHADER_READ_ONLY_OPTIMAL, 1, 1);
        transition(&c, a, READ, L::READ_ONLY_OPTIMAL, 5, 1);
    }
    c.finish();
    c.run();
    let trace = c.trace();
    assert!(!trace.overlap);
    assert_eq!(trace.events.len(), 9);
    let (buf, first, second) = (
        trace.events[0].src,
        trace.events[0].dst,
        trace.events[3].dst,
    );
    // 47x19 consumes 5*192 bytes. Level 1 (23x9) has three 128-byte
    // block rows. Its partial 18x5 edge spans two 64-byte writes.
    let observed: Vec<_> = trace
        .events
        .iter()
        .map(|e| (e.src, e.start, e.dst, e.offset, e.bytes))
        .collect();
    assert_eq!(
        observed,
        [
            (buf, 28, first, 1232, 64),
            (buf, 124, first, 1360, 64),
            (buf, 188, first, 1664, 16),
            (first, 1232, second, 1360, 64),
            (first, 1360, second, 1488, 64),
            (first, 1664, second, 1792, 16),
            (second, 1360, buf, 220, 64),
            (second, 1488, buf, 284, 64),
            (second, 1792, buf, 380, 16),
        ]
    );
}

#[test]
fn source_and_destination_mips_can_have_distinct_layouts_and_share_one_binding() {
    let mut c = Client::features(true, true);
    let img = c.image(sampled(F::BC4_SNORM_BLOCK, 32, 16, 6), 64);
    let first = vk::ImageCopy::default()
        .src_subresource(layers())
        .dst_subresource(layers().mip_level(1))
        .extent(extent(8, 4));
    let second = first.dst_subresource(layers().mip_level(2));
    c.begin();
    transition(&c, img, L::UNDEFINED, READ, 0, 1);
    transition(&c, img, L::UNDEFINED, WRITE, 1, 2);
    unsafe {
        c.api
            .cmd_copy_image(c.cmd, img, READ, img, WRITE, &[first, second]);
    }
    c.finish();
    c.run();
    let events = c.trace().events;
    assert_eq!(events.len(), 2);
    for (e, at) in events.iter().zip([320, 448]) {
        assert_eq!(e.src, e.dst);
        assert_eq!((e.start, e.offset, e.bytes), (64, at, 16));
    }
    // Both transitions project valid values, then level 0 mismatches.
    // The failed batch cannot publish its changes to either later mip.
    c.begin();
    transition(&c, img, WRITE, L::READ_ONLY_OPTIMAL, 1, 2);
    transition(&c, img, WRITE, L::SHADER_READ_ONLY_OPTIMAL, 0, 1);
    c.finish();
    assert!(c.submit().is_err());
    c.begin();
    transition(&c, img, READ, L::SHADER_READ_ONLY_OPTIMAL, 0, 1);
    transition(&c, img, WRITE, L::SHADER_READ_ONLY_OPTIMAL, 1, 2);
    transition(&c, img, L::SHADER_READ_ONLY_OPTIMAL, READ, 2, 1);
    // Equal layouts with synchronization2 leave both original layouts intact.
    transition(
        &c,
        img,
        L::UNDEFINED,
        L::UNDEFINED,
        0,
        vk::REMAINING_MIP_LEVELS,
    );
    transition(&c, img, L::SHADER_READ_ONLY_OPTIMAL, READ, 0, 2);
    c.finish();
    c.run();
    assert_eq!(c.trace().events, events);
}

#[test]
fn compressed_copies_require_matching_block_dimensions_and_bytes() {
    let mut c = Client::features(true, true);
    let src = c.image(sampled(F::BC5_SNORM_BLOCK, 9, 8, 1), 64);
    let dst = c.image(sampled(F::ASTC_4X4_UNORM_BLOCK, 13, 12, 1), 128);
    let different = c.image(sampled(F::ASTC_8X6_UNORM_BLOCK, 32, 12, 1), 192);
    let entry = vk::ImageCopy::default()
        .src_subresource(layers())
        .dst_subresource(layers())
        .dst_offset(offset(4, 4))
        .extent(extent(9, 8));
    // VUID 09247 applies even when the formats occupy 16 bytes per block.
    let aligned = entry.dst_offset(offset(0, 0)).extent(extent(8, 8));
    c.reject(|api, cmd| unsafe {
        api.cmd_copy_image(cmd, src, READ, different, WRITE, &[aligned]);
    });
    c.reject(|api, cmd| unsafe {
        api.cmd_copy_image(
            cmd,
            src,
            READ,
            dst,
            WRITE,
            &[entry.dst_offset(offset(0, 4))],
        );
    });
    c.begin();
    c.transition(src, L::UNDEFINED, READ);
    c.transition(dst, L::UNDEFINED, WRITE);
    unsafe {
        c.api.cmd_copy_image(c.cmd, src, READ, dst, WRITE, &[entry]);
    }
    c.finish();
    c.run();
    let observed: Vec<_> = c
        .trace()
        .events
        .iter()
        .map(|e| (e.start, e.offset, e.bytes))
        .collect();
    // 3x2 blocks at destination block (1,1).
    assert_eq!(observed, [(64, 208, 48), (128, 272, 48)]);
}

#[test]
fn block_copies_validate_every_offset_footprint_and_non_edge_before_submission() {
    let mut c = Client::features(true, true);
    let img = c.image(astc(), 128);
    let mismatch = c.image(sampled(F::EAC_R11_SNORM_BLOCK, 47, 19, 6), 128);
    let no_sample = c.image(astc().usage(ImageUsage::TRANSFER_DST), 0);
    let good = vk::BufferImageCopy::default()
        .buffer_offset(16)
        .buffer_row_length(30)
        .buffer_image_height(12)
        .image_subresource(layers().mip_level(1))
        .image_offset(offset(5, 4))
        .image_extent(extent(18, 5));
    let buffer = c.bound(176, SRC | DST, 4);
    let short = c.bound(175, SRC | DST, 4);
    unsafe {
        for bad in [
            good.buffer_offset(8),
            good.buffer_offset(u64::MAX - 15),
            good.buffer_row_length(31),
            good.buffer_image_height(13),
            good.buffer_image_height(4),
            good.buffer_row_length(15),
            good.image_subresource(layers().mip_level(6)),
            good.image_subresource(layers().mip_level(u32::MAX)),
            good.image_offset(offset(4, 4)),
            good.image_offset(offset(5, 3)),
            good.image_extent(extent(17, 5)),
            good.image_extent(extent(18, 3)),
            good.image_extent(extent(19, 5)),
            good.image_extent(extent(18, 6)),
            good.image_extent(extent(u32::MAX, 5)),
            // One-row copies also enforce the block pitch limit (09108).
            good.image_extent(extent(5, 4))
                .buffer_row_length(5 * (1 << 27)),
        ] {
            c.reject(|a, k| a.cmd_copy_buffer_to_image(k, buffer, img, WRITE, &[good, bad]));
            c.reject(|a, k| a.cmd_copy_image_to_buffer(k, img, READ, buffer, &[bad]));
        }
        c.reject(|a, k| a.cmd_copy_buffer_to_image(k, short, img, WRITE, &[good]));
        c.reject(|a, k| a.cmd_copy_image_to_buffer(k, img, READ, short, &[good]));
        c.reject(|a, k| {
            a.cmd_clear_color_image(k, img, WRITE, &vk::ClearColorValue::default(), &[range()])
        });
        let one = vk::ImageCopy::default()
            .src_subresource(layers())
            .dst_subresource(layers())
            .extent(extent(20, 4));
        c.reject(|a, k| a.cmd_copy_image(k, img, READ, mismatch, WRITE, &[one]));
        c.reject(|_, _| {
            transition(
                &c,
                no_sample,
                L::UNDEFINED,
                L::SHADER_READ_ONLY_OPTIMAL,
                0,
                1,
            )
        });
        for (base, n) in [
            (0, 0),
            (5, 2),
            (6, vk::REMAINING_MIP_LEVELS),
            (u32::MAX, 1),
            (3, u32::MAX - 1),
        ] {
            c.reject(|_, _| transition(&c, img, L::UNDEFINED, WRITE, base, n));
        }
        assert!(c.trace().events.is_empty());
        c.begin();
        transition(&c, img, L::UNDEFINED, WRITE, 1, 1);
        c.api
            .cmd_copy_buffer_to_image(c.cmd, buffer, img, WRITE, &[good]);
        c.finish();
        c.run();
    }
    assert_eq!(c.trace().events.len(), 2);
}

#[test]
fn srgb_mip_clear_converts_rgb_only_and_leaves_untouched_levels_alone() {
    let mut c = Client::features(true, true);
    let img = c.image(sampled(F::B8G8R8A8_SRGB, 17, 5, 5), 64);
    let value = vk::ClearColorValue {
        float32: [0.25, 0.5, 0.75, 0.5],
    };
    c.begin();
    transition(&c, img, L::UNDEFINED, WRITE, 1, 1);
    transition(&c, img, L::UNDEFINED, WRITE, 3, 2);
    unsafe {
        c.api.cmd_clear_color_image(
            c.cmd,
            img,
            WRITE,
            &value,
            &[
                range().base_mip_level(1),
                range()
                    .base_mip_level(3)
                    .level_count(vk::REMAINING_MIP_LEVELS),
            ],
        );
    }
    c.finish();
    c.run();
    let events = c.trace().events;
    assert_eq!(events.len(), 4);
    for (e, expected) in events
        .iter()
        .zip([(704, 32), (768, 32), (896, 8), (960, 4)])
    {
        assert_eq!((e.offset, e.bytes), expected);
        assert_eq!(e.word.to_le_bytes(), [225, 188, 137, 128]);
    }
    // READ_ONLY_OPTIMAL is a synchronization2-only layout.
    let mut c = Client::new(true);
    let img = c.image(sampled(RGBA, 4, 2, 3), 0);
    c.reject(|_, _| c.transition(img, L::UNDEFINED, L::READ_ONLY_OPTIMAL));
    c.begin();
    c.transition(img, L::UNDEFINED, L::SHADER_READ_ONLY_OPTIMAL);
    c.finish();
    c.run();
}

#[test]
fn sampled_and_blit_sources_fit_the_worst_case_fallback_before_vk_create_image() {
    // Exercise actual PFNs with enough heap to distinguish the format cap
    // from allocation limits. No device memory or render node is needed.
    unsafe {
        let abi = g31_abi::resolve(
            g31_core::g31_get_api_v1,
            g31_abi::COMPUTE | g31_abi::COMPUTE_1D,
        )
        .unwrap();
        let mut logical = Logical::new(queue::host_fixture(), &*(abi.compute)(), false, false);
        logical.sampled = true;
        logical.etc2 = true;
        logical.astc = true;
        let heap = u64::from(u32::MAX);
        logical.max_buffer_size = heap;
        let d = vk::Device::new_handle(
            logical,
            Allocator::default(),
            vk::SystemAllocationScope::DEVICE,
        )
        .unwrap();
        let api = ash::Device::load_with(
            |name| proc_addr(d, name.as_ptr()).map_or(ptr::null(), |f| f as *const c_void),
            d,
        );
        for token in (131..=142).chain(147..=184) {
            let format = F::from_raw(token);
            for usage in [
                ImageUsage::SAMPLED,
                ImageUsage::TRANSFER_SRC,
                ImageUsage::TRANSFER_SRC | ImageUsage::TRANSFER_DST,
                ImageUsage::SAMPLED | ImageUsage::TRANSFER_DST,
            ] {
                let create = sampled(format, 2048, 2048, 12).usage(usage);
                let limits = image::properties(
                    format,
                    create.image_type,
                    create.tiling,
                    usage,
                    create.flags,
                    heap,
                )
                .unwrap();
                assert_eq!(
                    (
                        limits.max_extent.width,
                        limits.max_extent.height,
                        limits.max_mip_levels
                    ),
                    (2048, 2048, 12)
                );
                let valid = api.create_image(&create, None).unwrap();
                if format == F::ASTC_4X4_UNORM_BLOCK {
                    assert_eq!(api.get_image_memory_requirements(valid).size, 5_592_640);
                }
                api.destroy_image(valid, None);
                for bad in [
                    create.extent(extent(2049, 1)).mip_levels(1),
                    create.extent(extent(1, 2049)).mip_levels(1),
                    create.mip_levels(13),
                ] {
                    assert!(matches!(
                        api.create_image(&bad, None),
                        Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED)
                    ));
                }
            }
            // A transfer destination that cannot be read by any sampler
            // requires no decoded copy, even at the previous dimension limit.
            let dest = sampled(format, 16384, 1, 15).usage(ImageUsage::TRANSFER_DST);
            let image = api.create_image(&dest, None).unwrap();
            api.destroy_image(image, None);
        }
        for format in [RGBA, F::R8G8B8A8_SRGB, F::B8G8R8A8_UNORM, F::B8G8R8A8_SRGB] {
            let image = api
                .create_image(&sampled(format, 16384, 1, 15), None)
                .unwrap();
            api.destroy_image(image, None);
        }
        api.destroy_device(None);
    }
}

#[test]
fn astc_rgba16f_full_chain_budget_accounts_for_padding_and_64k_pages() {
    let page = 65536u64;
    let mut host = 0u64;
    let mut device = 320u64; // sample descriptors and 64-byte alignment
    for mip in 0..12 {
        let side = 2048u64 >> mip;
        host += side * side * 8;
        device += (side * 8).next_multiple_of(64) * side;
    }
    let scratch = 512u64 * 512 * 16;
    let total = (host + scratch).next_multiple_of(page) + device.next_multiple_of(page);
    assert_eq!(total, 93_716_480);
    assert!(total <= 96 << 20);
}
