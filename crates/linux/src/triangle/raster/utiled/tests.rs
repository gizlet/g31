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
    let bytes = utiled_texture_bytes(size, levels.into()).unwrap();
    TextureInfo {
        size,
        levels,
        source: TextureSource::UTiled(None),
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
        pack(size, &input, &mut guarded[64..64 + n], &header).unwrap();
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
        assert!(pack(size, &input, &mut guarded[64..64 + n - 1], &header).is_err());
        input[levels - 1] = &[0; 3];
        assert!(pack(size, &input, &mut guarded[64..64 + n], &header).is_err());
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
                source: TextureSource::UTiled(Some(bad)),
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
    assert_eq!(utiled_texture_bytes([1024, 1024], 11).unwrap(), 5_596_480);
    for invalid in [
        ([1, 1], 1),
        ([16, 0], 5),
        ([16385, 16384], 15),
        ([32, 32], 5),
        ([2, 2], 3),
    ] {
        assert!(utiled_texture_bytes(invalid.0, invalid.1).is_err());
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
