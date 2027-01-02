//! Decode each physical four-byte lane without using Layout::offset.
use super::*;
use crate::{Filter, Wrap, triangle::ptr};
fn map(handle: u32, size: u32) -> Mapping {
    Mapping {
        file: 1,
        handle,
        generation: handle.into(),
        reservation: handle.into(),
        gpu_va: u64::from(handle + 1) << 25,
        size: size.into(),
        bda: false,
    }
}
fn chain(size: [u32; 2]) -> TextureInfo {
    let levels = size[0].max(size[1]).ilog2() as u8 + 1;
    let bytes = utiled_texture_bytes(size, levels.into(), Packing::RGBA8).unwrap();
    TextureInfo {
        size,
        levels,
        source: TextureSource::UTiled(None, Packing::RGBA8),
        sampler: Sampler {
            min: Filter::Linear,
            mag: Filter::Linear,
            mip: Some(Filter::Linear),
            wrap: [Wrap::Repeat; 2],
        },
        ..TextureInfo::probe(map(2, bytes))
    }
}

#[test]
fn immutable_upload_reconstructs_every_level_and_zeroes_edge_padding() {
    for size in [
        [1024, 1024],
        [641, 477],
        [19, 35],
        [63, 17],
        [1, 33],
        [2, 1],
    ] {
        let image = chain(size);
        let header = image.descriptor().unwrap();
        let levels = image.levels as usize;
        let mut values = Vec::new();
        for i in 0..levels {
            let w = (size[0] >> i).max(1);
            let h = (size[1] >> i).max(1);
            values.push(
                (0..w * h)
                    .flat_map(|a| (a | ((i as u32) << 24)).to_le_bytes())
                    .collect::<Vec<_>>(),
            );
        }
        let mut input = values.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let n = image.mapping.size as usize;
        let mut guarded = vec![0x55; n + 128];
        pack(
            size,
            (&input, input.len()),
            Packing::RGBA8,
            &mut guarded[64..64 + n],
            &header,
        )
        .unwrap();
        assert!(
            guarded[..64]
                .iter()
                .chain(&guarded[64 + n..])
                .all(|&v| v == 0x55)
        );
        let body = &guarded[64..64 + n];
        assert_eq!(&body[..TEXTURE_BYTES], &header);
        assert_eq!(ptr(&header, 8) as u32, 0x1688 | ((levels as u32 - 1) << 16));
        assert!(
            body[TEXTURE_BYTES..sampled::UTILED_PIXELS]
                .iter()
                .all(|&v| v == 0)
        );
        let mut at = sampled::UTILED_PIXELS;
        for (mip, &src) in input.iter().enumerate() {
            let w = ((size[0] as usize) >> mip).max(1);
            let h = ((size[1] as usize) >> mip).max(1);
            let cols = w.div_ceil(16);
            let pitch = 1024 * cols;
            let bytes = pitch * h.div_ceil(16);
            let base = ptr(&header, 64 + 16 * mip);
            let lengths = ptr(&header, 72 + 16 * mip);
            assert_eq!(base, image.mapping.gpu_va + at as u64);
            assert_eq!(lengths, pitch as u64 | (bytes as u64) << 32);
            assert_eq!(
                image.mip_span(mip, base, lengths).unwrap(),
                (base, bytes as u64)
            );
            for wrong in [64, 1 << 32] {
                assert!(image.mip_span(mip, base, lengths ^ wrong).is_err());
            }
            let mut seen = vec![false; w * h];
            for (k, pixel) in body[at..at + bytes].as_chunks::<4>().0.iter().enumerate() {
                let mut x = k / 256 % cols * 16;
                let mut y = k / 256 / cols * 16;
                for bit in 0..4 {
                    let q = (k >> (2 * bit)) & 3;
                    x |= ((q ^ (q >> 1)) & 1) << bit;
                    y |= (q >> 1) << bit;
                }
                if x < w && y < h {
                    let ix = y * w + x;
                    assert!(!seen[ix]);
                    seen[ix] = true;
                    assert_eq!(pixel, &src[4 * ix..4 * ix + 4]);
                } else {
                    assert_eq!(*pixel, [0; 4]);
                }
            }
            assert!(seen.iter().all(|&x| x));
            at += bytes;
        }
        assert_eq!(at, n);
        assert!(
            pack(
                size,
                (&input, input.len()),
                Packing::RGBA8,
                &mut guarded[64..64 + n - 1],
                &header
            )
            .is_err()
        );
        input[levels - 1] = &[0; 3];
        assert!(
            pack(
                size,
                (&input, input.len()),
                Packing::RGBA8,
                &mut guarded[64..64 + n],
                &header
            )
            .is_err()
        );
    }
}

#[test]
fn rebinding_uses_the_original_tiled_bytes_and_rejects_short_or_foreign_storage() {
    let i = chain([17, 19]);
    let before = i.descriptor().unwrap();
    let first = i.rebound(map(3, 4096), Sampler::NEAREST, SamplerParams::default());
    let next = first.rebound(
        map(4, 4096),
        i.sampler,
        SamplerParams {
            bias: -0.5,
            ..Default::default()
        },
    );
    for view in [first, next] {
        assert_eq!(view.separate_storage(), Some(i.mapping));
        let d = view.descriptor().unwrap();
        assert_eq!(&d[..16], &before[..16]);
        assert_eq!(&d[64..], &before[64..]);
        assert_eq!(ptr(&d, 16), view.mapping.gpu_va + 64);
    }
    let mut short = i.mapping;
    short.size -= 1;
    for bad in [
        short,
        Mapping {
            file: 2,
            ..i.mapping
        },
        next.mapping,
    ] {
        assert!(
            TextureInfo {
                source: TextureSource::UTiled(Some(bad), Packing::RGBA8),
                ..next
            }
            .descriptor()
            .is_err()
        );
    }
    assert!(TextureInfo { srgb: true, ..i }.descriptor().is_ok());
    for bad in [
        TextureInfo { clamped: true, ..i },
        TextureInfo { levels: 4, ..i },
        TextureInfo {
            mapping: short,
            ..i
        },
    ] {
        assert!(bad.descriptor().is_err());
    }
    assert_eq!(
        utiled_texture_bytes([1024, 1024], 11, Packing::RGBA8).unwrap(),
        5_596_480
    );
    for invalid in [
        ([1, 1], 1),
        ([16, 0], 5),
        ([16385, 16384], 15),
        ([32, 32], 5),
        ([2, 2], 3),
    ] {
        assert!(utiled_texture_bytes(invalid.0, invalid.1, Packing::RGBA8).is_err());
        assert!(afbc_texture_bytes(invalid.0, invalid.1).is_err());
    }
    let afbc_n = afbc_texture_bytes([1024, 1024], 11).unwrap();
    assert!(afbc_n > 4_000_000 && afbc_n.is_multiple_of(4096));
    let afbc_map = Mapping {
        gpu_va: 0x0800_0000,
        ..map(5, afbc_n)
    };
    let afbc_info = TextureInfo {
        mapping: afbc_map,
        size: [1024, 1024],
        levels: 11,
        clamped: false,
        srgb: false,
        sampler: Sampler {
            mip: Some(crate::Filter::Linear),
            ..Sampler::NEAREST
        },
        params: SamplerParams::default(),
        source: TextureSource::Afbc(None),
    };
    let afbc_hdr = afbc_info.descriptor().unwrap();
    let mut off = sampled::AFBC_PIXELS as u64;
    for mip in 0..11 {
        let lay = g31_bifrost::afbc_tiled_layout([1024 >> mip, 1024 >> mip], 4).unwrap();
        let base = ptr(&afbc_hdr, 64 + 16 * mip);
        let lengths = ptr(&afbc_hdr, 72 + 16 * mip);
        assert_eq!(base, (afbc_map.gpu_va + off) | (1 | 8 | 16 | 32));
        assert_eq!(
            lengths,
            u64::from(lay.tex_row_stride) | (u64::from(lay.total_bytes) << 32)
        );
        assert_eq!(
            afbc_info.mip_span(mip, base, lengths).unwrap(),
            (afbc_map.gpu_va + off, u64::from(lay.total_bytes))
        );
        off += u64::from(lay.total_bytes);
    }
    assert_eq!(off, u64::from(afbc_n));
}

/// What the texture unit makes of the bytes of a texel.
fn sampled(packing: Packing, bytes: &[u8]) -> [u8; 4] {
    let bits = |at: u32, n: u32| {
        let word = u32::from(u16::from_le_bytes([bytes[0], bytes[1]]));
        let value = word >> at & ((1 << n) - 1);
        ((value * 255 * 2 + (1 << n) - 1) / (2 * ((1 << n) - 1))) as u8
    };
    let parts = match packing.format {
        Format::R8Unorm => [bytes[0], 0, 0, 255],
        Format::Rg8Unorm => [bytes[0], bytes[1], 0, 255],
        // Blue is in the lowest bits, and alpha in those of RGBA4444.
        Format::Rgb565 => [bits(11, 5), bits(5, 6), bits(0, 5), 255],
        Format::Rgba4444 => [bits(12, 4), bits(8, 4), bits(4, 4), bits(0, 4)],
        Format::Rgb5A1 => [bits(0, 5), bits(5, 5), bits(10, 5), bits(15, 1)],
        _ => [bytes[0], bytes[1], bytes[2], bytes[3]],
    };
    let view = packing.view(SamplerParams::default());
    view.swizzle.map(|c| match c {
        4 => 0,
        5 => 255,
        c => parts[usize::from(c)],
    })
}

type Color = fn([u32; 4]) -> [u8; 4];
/// Each form with colors that it has, from four random numbers.
fn kinds() -> [(Packing, Color); 10] {
    [
        (Packing::WHITE, |[a, ..]| [255, 255, 255, a as u8]),
        (Packing::GRAY, |[a, ..]| [a as u8, a as u8, a as u8, 255]),
        (Packing::BLACK, |[a, ..]| [0, 0, 0, a as u8]),
        (Packing::RED, |[a, ..]| [a as u8, 0, 0, 255]),
        (Packing::GRAY_ALPHA, |[a, b, ..]| {
            [a as u8, a as u8, a as u8, b as u8]
        }),
        (Packing::RGBA4, |c| c.map(|v| (v & 15) as u8 * 17)),
        (Packing::RGB565, |[a, b, c, _]| {
            let five = |v: u32| (v << 3 & 0xf8 | v >> 2 & 7) as u8;
            [five(a), (b << 2 & 0xfc | b >> 4 & 3) as u8, five(c), 255]
        }),
        (Packing::RGB5A1, |[a, b, c, d]| {
            let five = |v: u32| (v << 3 & 0xf8 | v >> 2 & 7) as u8;
            [five(a), five(b), five(c), (d & 1) as u8 * 255]
        }),
        (Packing::RED_GREEN, |[a, b, ..]| [a as u8, b as u8, 0, 255]),
        (Packing::RGBA8, |c| c.map(|v| v as u8)),
    ]
}

fn random_numbers(mut seed: u32) -> impl FnMut() -> u32 {
    move || {
        seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        seed >> 16
    }
}

#[test]
fn the_smallest_packing_keeps_every_color() {
    let mut random = random_numbers(7);
    for (packing, color) in kinds() {
        for size in [[64u32, 64], [37, 90], [5, 19]] {
            let count = size[0].max(size[1]).ilog2() as usize + 1;
            let extent = |i: usize| {
                [
                    (size[0] >> i).max(1) as usize,
                    (size[1] >> i).max(1) as usize,
                ]
            };
            let levels: Vec<Vec<u8>> = (0..count)
                .map(|i| {
                    let [w, h] = extent(i);
                    let texel = |_| color(std::array::from_fn(|_| random()));
                    (0..w * h).flat_map(texel).collect()
                })
                .collect();
            let levels: Vec<&[u8]> = levels.iter().map(Vec::as_slice).collect();
            assert_eq!(Packing::smallest(&levels), packing);
            let bytes = utiled_texture_bytes(size, count, packing).unwrap();
            let mut stored = vec![0x55; bytes as usize];
            pack(
                size,
                (&levels, levels.len()),
                packing,
                &mut stored,
                &[0; TEXTURE_BYTES],
            )
            .unwrap();
            let n = packing.format.block_bytes() as usize;
            let mut at = sampled::UTILED_PIXELS;
            for (i, src) in levels.iter().enumerate() {
                let [w, h] = extent(i);
                let pitch = (w * n).next_multiple_of(16 * n).next_multiple_of(64);
                for y in 0..h {
                    for x in 0..w {
                        let place = (0..4).fold(0, |place, bit| {
                            let (x, y) = (x >> bit & 1, y >> bit & 1);
                            place | (x ^ y | y << 1) << (2 * bit)
                        });
                        let tile = at + y / 16 * pitch * 16 + x / 16 * 256 * n;
                        let texel = &stored[tile + place * n..][..n];
                        let from = &src[4 * (y * w + x)..][..4];
                        // To repeat the upper bits is not quite what the
                        // number of five or six bits stands for.
                        let got = sampled(packing, texel);
                        assert!(
                            got.iter().zip(from).all(|(a, b)| a.abs_diff(*b) <= 1),
                            "{packing:?} {x} {y}: {got:?} {from:?}"
                        );
                    }
                }
                at += pitch * h.next_multiple_of(16);
            }
            assert_eq!(at, stored.len());
        }
    }
    // One texel of another kind, in the last level, is enough.
    let white = [255; 4 * 16 * 16];
    let other = [255, 255, 254, 255];
    assert_eq!(Packing::smallest(&[&white, &other]), Packing::RGBA8);
}

#[test]
fn only_a_border_needs_the_whole_color() {
    let border = Sampler {
        wrap: [Wrap::Clamp, Wrap::Border],
        ..Sampler::NEAREST
    };
    assert!(Packing::RGBA8.serves(border));
    assert!(!Packing::RGBA4.serves(border));
    assert!(Packing::RGBA4.serves(Sampler::NEAREST));
    // The swizzle of the application applies to the colors, not to what is
    // stored.
    let params = SamplerParams {
        swizzle: [3, 0, 4, 1],
        ..Default::default()
    };
    assert_eq!(Packing::GRAY_ALPHA.view(params).swizzle, [1, 0, 4, 0]);
    assert_eq!(Packing::WHITE.view(params).swizzle, [0, 5, 4, 5]);
    assert_eq!(Packing::RGBA8.view(params).swizzle, [3, 0, 4, 1]);
}

#[test]
fn changed_parts_are_the_same_as_in_a_new_upload() {
    let mut random = random_numbers(5);
    for (packing, color) in kinds() {
        for full in [[16, 16], [33, 47], [100, 64], [64, 100]] {
            let width = full[0] as usize;
            let mut texel = |_| color(std::array::from_fn(|_| random()));
            let mut texels: Vec<u8> = (0..full[0] * full[1]).flat_map(&mut texel).collect();
            let stored = level(full, 0, packing).unwrap();
            let all = all_tiles(&stored, packing);
            let pack = |texels: &[u8], tiles, out: &mut [u8]| {
                pack_tiles(&stored, texels, width, tiles, out, packing).unwrap();
            };
            let mut pixels = vec![0x55; stored.bytes as usize];
            pack(&texels, all.clone(), &mut pixels);
            for _ in 0..20 {
                let at = full.map(|n| random() % n);
                let size = [0, 1].map(|i| 1 + random() % (full[i] - at[i]));
                for y in at[1]..at[1] + size[1] {
                    for x in at[0]..at[0] + size[0] {
                        let i = 4 * (y * full[0] + x) as usize;
                        let new = color(std::array::from_fn(|_| random()));
                        texels[i..i + 4].copy_from_slice(&new);
                    }
                }
                let tiles = [0, 1].map(|i| {
                    let end = (at[i] + size[i]).div_ceil(16);
                    (at[i] / 16) as usize..end as usize
                });
                pack(&texels, tiles, &mut pixels);
                let mut new = vec![0xaa; stored.bytes as usize];
                pack(&texels, all.clone(), &mut new);
                assert!(pixels == new, "{packing:?} {full:?} {at:?} {size:?}");
            }
        }
    }
}
