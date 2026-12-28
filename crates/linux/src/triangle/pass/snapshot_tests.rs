use super::*;

#[test]
fn texture_color_accounts_for_the_row_pitch_and_pages_before_allocation() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    let d = crate::submit::faults::fixture();
    let budget = Arc::new(AtomicUsize::new(19));
    assert_eq!(color_layout([17, 33]).unwrap(), (4224, 128));
    for size in [[0, 1], [16385, 2], [u32::MAX, 1], [1, u32::MAX]] {
        assert_eq!(
            d.allocate_texture_color(size, &budget, usize::MAX)
                .err()
                .unwrap()
                .kind(),
            io::ErrorKind::InvalidInput
        );
    }
    let err = d
        .allocate_texture_color([17, 33], &budget, 8192 + 18)
        .err()
        .unwrap();
    assert_eq!(err.kind(), io::ErrorKind::OutOfMemory);
    assert_eq!(budget.load(Ordering::Acquire), 19);
    // The inert file cannot allocate an actual color BO. Even when the
    // full reservation fits, failure releases every page of the charge.
    let err = d
        .allocate_texture_color([17, 33], &budget, 8192 + 19)
        .err()
        .unwrap();
    assert_ne!(err.kind(), io::ErrorKind::OutOfMemory);
    assert_eq!(budget.load(Ordering::Acquire), 19);
}

#[test]
fn snapshot_rejects_aliases_bad_ranges_and_busy_sources_before_allocating() {
    let d = crate::submit::faults::fixture();
    let a = Buffer::retirement_fixture(&d);
    let b = Buffer::retirement_fixture_at(&d, 2);
    let src = ColorAttachment {
        buffer: &a,
        size: [16; 2],
        stride: 64,
        bgra: false,
    };
    let dst = ColorAttachment { buffer: &b, ..src };
    for (offset, target) in [
        (0, src),
        (4, dst),
        (3136, dst),
        (
            0,
            ColorAttachment {
                size: [15, 16],
                ..dst
            },
        ),
    ] {
        assert_eq!(
            d.snapshot_color(src, offset, *b"AB24", target)
                .err()
                .unwrap()
                .kind(),
            io::ErrorKind::InvalidInput
        );
    }
    let write = a.begin_image_write(None).unwrap();
    assert_eq!(
        d.snapshot_color(src, 64, *b"AB24", dst)
            .err()
            .unwrap()
            .kind(),
        io::ErrorKind::WouldBlock
    );
    drop(write);
    assert!(a.image_failed());
    assert_eq!(
        d.snapshot_color(src, 64, *b"AB24", dst)
            .err()
            .unwrap()
            .kind(),
        io::ErrorKind::Other
    );
    b.begin_image_write(None).unwrap().complete();
}

/// The inert device cannot build a descriptor, so offer the expected view in
/// the cache. A lookup moves the entry it finds to the back.
fn offer_view(d: &Device, key: crate::ViewKey) {
    *d.0.view_cache.lock().unwrap() = (0..8)
        .map(|i| {
            let offset = key.offset + 64 * i;
            let descriptor = Buffer::retirement_fixture_at(d, 3 + i);
            (crate::ViewKey { offset, ..key }, descriptor)
        })
        .collect();
}

fn last_view(d: &Device) -> crate::ViewKey {
    d.0.view_cache.lock().unwrap().last().unwrap().0
}

#[test]
fn linearized_planes_keep_their_stored_bytes() {
    use crate::TargetFormat;
    use g31_bifrost::texture::Format;
    let d = crate::submit::faults::fixture();
    let a = Buffer::retirement_fixture(&d);
    for (target, bgra, format) in [
        (TargetFormat::Rgba8, false, Format::Rgba8),
        (TargetFormat::Rgba8, true, Format::Bgra8),
        (TargetFormat::Srgb8Alpha8, false, Format::Rgba8),
    ] {
        a.set_target_format(target);
        let src = ColorAttachment {
            buffer: &a,
            size: [32, 8],
            stride: 128,
            bgra,
        };
        let mapping = a.mapping();
        let key = crate::ViewKey {
            gpu_va: mapping.gpu_va,
            bo_size: mapping.size,
            offset: 64,
            size: src.size,
            stride: src.stride,
            format,
            srgb: false,
            layout: crate::StorageLayout::Linear,
            sampler: Sampler::NEAREST,
            depth_pair: false,
        };
        offer_view(&d, key);
        assert!(d.linearize_plane(src, 64).is_err());
        assert_eq!(last_view(&d), key, "{target:?} plane");
        offer_view(&d, key);
        assert!(d.linearize_rect(src, 64, [1, 1, 4, 4]).is_err());
        assert_eq!(last_view(&d), key, "{target:?} rectangle");
    }
}

#[test]
fn snapshot_samples_the_source_in_the_requested_format() {
    use crate::TargetFormat;
    use g31_bifrost::texture::Format;
    let d = crate::submit::faults::fixture();
    let a = Buffer::retirement_fixture(&d);
    let b = Buffer::retirement_fixture_at(&d, 2);
    for (target, fourcc, format, srgb) in [
        (TargetFormat::Rgba8, *b"AB24", Format::Rgba8, false),
        (TargetFormat::R8, *b"R8  ", Format::R8Unorm, false),
        (TargetFormat::Rg8, *b"GR88", Format::Rg8Unorm, false),
        (TargetFormat::Rg8, *b"RA44", Format::Rgba4444, false),
        (TargetFormat::Rgb565, *b"RG16", Format::Rgb565, false),
        (TargetFormat::Rg16Float, *b"RF16", Format::Rg16Float, false),
        (
            TargetFormat::Rgba16Float,
            *b"AB4H",
            Format::Rgba16Float,
            false,
        ),
        (TargetFormat::Srgb8Alpha8, *b"SB24", Format::Rgba8, true),
        (TargetFormat::Srgb8Alpha8, *b"AB24", Format::Rgba8, false),
    ] {
        // Wide enough that a narrow format has less than four bytes of
        // pitch for each texel.
        let [src, dst] = [&a, &b].map(|buffer| {
            buffer.set_target_format(target);
            ColorAttachment {
                buffer,
                size: [32, 8],
                stride: (32 * target.bytes_per_pixel()).next_multiple_of(64),
                bgra: false,
            }
        });
        let mapping = a.mapping();
        let key = crate::ViewKey {
            gpu_va: mapping.gpu_va,
            bo_size: mapping.size,
            offset: 64,
            size: src.size,
            stride: src.stride,
            format,
            srgb,
            layout: crate::StorageLayout::Linear,
            sampler: Sampler::NEAREST,
            depth_pair: false,
        };
        offer_view(&d, key);
        assert!(d.snapshot_color(src, 64, fourcc, dst).is_err());
        assert_eq!(last_view(&d), key, "{format:?}");
    }
}
