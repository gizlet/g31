//! Compare the exact stored rows, descriptor fields, and per-file gates.
//! No submit or GEM allocation is necessary.
use super::*;
use crate::{Wrap, submit::faults, triangle::ptr};
use BlockFormat::*;

fn mapping(handle: u32, size: u32) -> Mapping {
    Mapping {
        file: 1,
        handle,
        generation: handle.into(),
        reservation: handle.into(),
        gpu_va: u64::from(handle + 1) << 24,
        size: size.into(),
        bda: false,
    }
}
fn trilinear() -> Sampler {
    Sampler {
        min: Filter::Linear,
        mag: Filter::Linear,
        mip: Some(Filter::Linear),
        wrap: [Wrap::Repeat, Wrap::Clamp],
    }
}

#[test]
fn hardware_bits_are_independent_of_encoding_usage_and_gpu_name() {
    let mut device = faults::fixture().info().clone();
    // Locked v7.xml format IDs, including BC1's two component orders.
    for (format, bit, has_srgb) in [
        (Etc2Rgb8, 1, true),
        (Etc2Rgb8A1, 19, true),
        (Etc2Rgba8, 3, true),
        (EacR11, 2, false),
        (EacRg11, 4, false),
        (EacR11Snorm, 17, false),
        (EacRg11Snorm, 18, false),
        (Bc1Rgb, 7, true),
        (Bc1Rgba, 7, true),
        (Bc2Rgba, 8, true),
        (Bc3Rgba, 9, true),
        (Bc4, 10, false),
        (Bc4Snorm, 11, false),
        (Bc5, 12, false),
        (Bc5Snorm, 13, false),
        (
            Astc {
                width: 12,
                height: 10,
            },
            22,
            true,
        ),
    ] {
        for srgb in [false, true] {
            device.texture_features = [u64::MAX; 4];
            device.texture_features[0] &= !(1 << bit);
            assert_eq!(device.block_support(format, srgb), BlockSupport::default());
            assert!(available(&device, Format::Block(format), srgb, trilinear()).is_err());
            device.texture_features = [1 << bit, 0, 0, 0];
            let support = device.block_support(format, srgb);
            for sampler in [Sampler::NEAREST, trilinear()] {
                assert_eq!(
                    available(&device, Format::Block(format), srgb, sampler).is_ok(),
                    !srgb || has_srgb
                );
            }
            assert_eq!(support.sampled, !srgb || has_srgb);
            assert_eq!(support.filterable, support.sampled);
            assert!(!support.renderable && !support.storage);
        }
    }
    device.texture_features = [u64::MAX; 4];
    assert!(
        !device
            .block_support(
                Astc {
                    width: 12,
                    height: 4
                },
                true
            )
            .sampled
    );
    device.gpu_id = 0x7002;
    assert!(!device.block_support(Etc2Rgb8, false).sampled);
    device.gpu_id = 0x7003;
    device.shader_present = 0;
    assert!(!device.block_support(Bc5, false).sampled);
}

fn rows(format: Format, srgb: bool, features: [u64; 4], block: [u32; 3], tag: u64) {
    let size = [37u32, 19u32];
    let [bw, bh, unit] = block;
    let mut spans = Vec::new();
    let mut levels = Vec::new();
    let mut expected = 320;
    for i in 0..6 {
        let row = (size[0] >> i).max(1).div_ceil(bw) * unit;
        let lines = (size[1] >> i).max(1).div_ceil(bh);
        let stride = row.next_multiple_of(64);
        let bytes = stride * lines;
        spans.push((expected, row, lines, stride, bytes));
        levels.push(
            (0..row * lines)
                .map(|j| ((j * 37 + 41 * i + 11) % 256) as u8)
                .collect::<Vec<_>>(),
        );
        expected += bytes;
    }
    // Lookups read four rows of texels at once, so also behind such blocks.
    if bh > 4 && bh % 4 != 0 {
        expected += spans[5].3;
    }
    assert_eq!(texture_bytes(size, levels.len(), format).unwrap(), expected);
    let tight_data = levels.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let src = tight(size, &tight_data, format).unwrap();
    let sampler = trilinear();
    let plan = Upload::new(size, &src[..6], format, sampler, false).unwrap();
    assert_eq!(plan.bytes, expected);
    let info = TextureInfo {
        size,
        levels: 6,
        srgb,
        sampler,
        source: TextureSource::Inline(format),
        ..TextureInfo::probe(mapping(6, expected))
    };
    let descriptor = info.descriptor_with_features(features).unwrap();
    let mut pixels = vec![0xa5; plan.bytes as usize + 128];
    plan.write(&mut pixels[64..64 + plan.bytes as usize], &descriptor);
    assert!(pixels[..64].iter().all(|&b| b == 0xa5));
    assert!(
        pixels[64 + plan.bytes as usize..]
            .iter()
            .all(|&b| b == 0xa5)
    );
    let stored = &pixels[64..64 + plan.bytes as usize];
    assert_eq!(&stored[..TEXTURE_BYTES], &descriptor);
    assert!(stored[TEXTURE_BYTES..320].iter().all(|&b| b == 0));
    for (i, (offset, row, lines, stride, bytes)) in spans.into_iter().enumerate() {
        let pointer = ptr(&descriptor, 64 + 16 * i);
        let lengths = ptr(&descriptor, 72 + 16 * i);
        let va = info.mapping.gpu_va + u64::from(offset);
        assert_eq!(pointer, va | tag);
        assert_eq!(lengths, u64::from(stride) | u64::from(bytes) << 32);
        assert_eq!(
            info.mip_span(i, pointer, lengths).unwrap(),
            (va, u64::from(bytes))
        );
        assert!(info.mip_span(i, pointer ^ 1, lengths).is_err());
        assert!(info.mip_span(i, pointer, lengths ^ 64).is_err());
        assert!(info.mip_span(i, pointer, lengths ^ (1 << 32)).is_err());
        for y in 0..lines {
            let at = (offset + y * stride) as usize;
            let from = (row * y) as usize;
            assert_eq!(
                &stored[at..at + row as usize],
                &levels[i][from..from + row as usize]
            );
            assert!(
                stored[at + row as usize..at + stride as usize]
                    .iter()
                    .all(|&x| x == 0)
            );
        }
    }
    let rebind = info.rebound(
        mapping(7, TEXTURE_BYTES as u32),
        Sampler::NEAREST,
        SamplerParams::default(),
    );
    assert_eq!(rebind.format().unwrap(), format);
    assert_eq!(rebind.srgb, srgb);
    let view = rebind.descriptor_with_features(features).unwrap();
    assert_eq!(&descriptor[64..], &view[64..]);
    if matches!(format, Format::Block(_)) {
        assert!(info.descriptor().is_err());
        assert!(rebind.descriptor().is_err());
    }
    for invalid in [
        Mapping {
            size: u64::from(expected - 1),
            ..info.mapping
        },
        Mapping {
            gpu_va: info.mapping.gpu_va + 32,
            ..info.mapping
        },
        Mapping {
            gpu_va: u64::MAX - 63,
            ..info.mapping
        },
    ] {
        let bad = TextureInfo {
            mapping: invalid,
            ..info
        };
        assert!(bad.descriptor_with_features(features).is_err());
        let bad = TextureInfo {
            source: TextureSource::Levels(invalid, format),
            ..rebind
        };
        assert!(bad.descriptor_with_features(features).is_err());
    }
    let mut short = tight_data.clone();
    short[5] = &short[5][1..];
    assert!(tight(size, &short, format).is_err());
    short[5] = &levels[0];
    assert!(tight(size, &short, format).is_err());
    assert!(Upload::new(size, &src[..5], format, sampler, false).is_err());
    assert!(Upload::new(size, &src[..5], format, sampler, true).is_ok());
}

#[test]
fn compressed_uploads_preserve_non_square_blocks_and_last_mip_padding() {
    for (format, unit, srgb) in [
        (Etc2Rgb8, 8, true),
        (Etc2Rgb8A1, 8, true),
        (Etc2Rgba8, 16, true),
        (EacR11, 8, false),
        (EacR11Snorm, 8, false),
        (EacRg11, 16, false),
        (EacRg11Snorm, 16, false),
        (Bc4, 8, false),
        (Bc4Snorm, 8, false),
        (Bc5, 16, false),
        (Bc5Snorm, 16, false),
        (Bc1Rgb, 8, false),
        (Bc1Rgba, 8, true),
        (Bc2Rgba, 16, false),
        (Bc3Rgba, 16, true),
    ] {
        rows(
            Format::Block(format),
            srgb,
            [1 << format.feature_bit(), 0, 0, 0],
            [4, 4, unit],
            0,
        );
    }
    for (width, height, tag) in [
        (4, 4, 0),
        (5, 4, 1),
        (6, 5, 10),
        (8, 6, 20),
        (10, 8, 38),
        (12, 10, 55),
        (12, 12, 63),
    ] {
        for srgb in [false, true] {
            rows(
                Format::Block(Astc { width, height }),
                srgb,
                [1 << 22, 0, 0, 0],
                [width.into(), height.into(), 16],
                tag,
            );
        }
    }
}

#[test]
fn fallback_payloads_keep_all_signed_normalized_and_half_float_bits() {
    for (format, unit) in [
        (Format::R16Unorm, 2),
        (Format::R16Snorm, 2),
        (Format::Rg16Unorm, 4),
        (Format::Rg16Snorm, 4),
        (Format::Rgba16Float, 8),
    ] {
        rows(format, false, [0; 4], [1, 1, unit], 0);
        assert!(available(faults::fixture().info(), format, true, Sampler::NEAREST).is_err());
    }
    rows(Format::Rgba8, true, [0; 4], [1, 1, 4], 0);
    assert!(texture_bytes([16384, 16384], 1, Format::Rgba16Float).is_err());
    assert!(
        texture_bytes(
            [1, 1],
            1,
            Format::Block(Astc {
                width: 0,
                height: 0
            })
        )
        .is_err()
    );
    assert!(texture_bytes([0, 1], 1, Format::R16Snorm).is_err());
    assert!(texture_bytes([4, 4], 4, Format::R16Snorm).is_err());
}

#[test]
fn disabled_formats_and_guarded_resamples_fail_before_allocation() {
    let d = faults::fixture();
    let e = d
        .upload_blocks(
            [1; 2],
            &[&[0; 8]],
            trilinear(),
            SamplerParams::default(),
            Bc4,
            false,
        )
        .unwrap_err();
    assert_eq!(e.kind(), io::ErrorKind::Unsupported);
    let bo = Buffer::retirement_fixture(&d);
    let mut view = SampledImage::new(ImageView {
        second: None,
        info: TextureInfo {
            size: [4, 4],
            source: TextureSource::Inline(Format::Block(Bc4)),
            ..TextureInfo::probe(bo.mapping())
        },
        buffer: bo,
        source: None,
        attachment_load: false,
    });
    assert!(view.validate(&d).is_err());
    assert!(
        d.resample(&view, view.info.sampler, view.info.params)
            .is_err()
    );
    view.info.source = TextureSource::Inline(Format::R16Snorm);
    let good = d
        .resample(&view, view.info.sampler, view.info.params)
        .unwrap();
    assert!(good.buffer.shares_image(&view.buffer));
    view.info.size = [256, 256];
    assert!(
        d.resample(&view, view.info.sampler, view.info.params)
            .is_err()
    );
    let mut shared = good.buffer.clone();
    assert!(
        shared
            .initialize_data(64, |_| panic!("aliased writable upload"))
            .is_err()
    );
}
