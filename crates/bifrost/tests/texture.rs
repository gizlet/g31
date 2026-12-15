use g31_bifrost::{Error, Layout, Surface, isa::GraphicsOp::*, texture::*};
const DESC: u64 = 0x02000000;
const LEVEL: Surface = Surface {
    gpu: 0x03000000,
    bytes: 4096,
    layout: Layout::Linear { pitch: 128 },
};
fn word(data: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap())
}

#[test]
fn single_linear_normalized_level() {
    let tex = Texture2D {
        size: [32, 32],
        format: Format::Rgba8,
        srgb: false,
        mips: &[LEVEL],
    };
    let b = tex.encode(DESC, Sampler::NEAREST).unwrap();
    for (at, expected) in [
        (0, 0x2ec00022),
        (4, 0x001f001f),
        (8, 0x2688),
        (12, 0),
        (16, 0x02000040),
        (32, 0x5e099901),
        (36, 0),
        (64, 0x03000000),
        (72, 128),
        (76, 4096),
    ] {
        assert_eq!(word(&b, at), expected, "byte {at}");
    }
    assert!(b[80..].iter().all(|&v| v == 0));
    let mut v = tex;
    v.format = Format::Bgra8;
    v.srgb = true;
    assert_eq!(
        word(&v.encode(DESC, Sampler::NEAREST).unwrap(), 0),
        0x6ec01022
    );
}

#[test]
fn tiled_non_square_mip_chain_and_wrapping() {
    let l0 = Surface {
        layout: Layout::UTiled { pitch: 128 },
        ..LEVEL
    };
    let l1 = Surface {
        gpu: 0x04000000,
        layout: Layout::UTiled { pitch: 64 },
        bytes: 1024,
    };
    let tex = Texture2D {
        size: [31, 17],
        format: Format::Bgrx8,
        srgb: false,
        mips: &[l0, l1],
    };
    let sampler = Sampler {
        min: Filter::Linear,
        mag: Filter::Linear,
        mip: Some(Filter::Linear),
        wrap: [Wrap::Mirrored, Wrap::Repeat],
    };
    let b = tex.encode(DESC, sampler).unwrap();
    assert_eq!(word(&b, 0), 0x2ec05022);
    assert_eq!(word(&b, 8), 0x11688);
    assert_eq!(word(&b, 12), 1 << 24);
    assert_eq!(word(&b, 32), 0xc62c8901);
    assert_eq!(word(&b, 36), 1 << 24);
    assert_eq!(
        [word(&b, 72), word(&b, 76), word(&b, 88), word(&b, 92)],
        [2048, 4096, 1024, 1024]
    );
}

#[test]
fn no_implicit_aliases_or_mixed_layouts() {
    let tex = Texture2D {
        size: [17, 17],
        format: Format::Rgba8,
        srgb: false,
        mips: &[LEVEL],
    };
    assert_eq!(tex.encode(LEVEL.gpu, Sampler::NEAREST), Err(Error::Overlap));
    for mips in [
        &[][..],
        &[Surface {
            bytes: 128,
            ..LEVEL
        }][..],
        &[
            LEVEL,
            Surface {
                layout: Layout::UTiled { pitch: 64 },
                ..LEVEL
            },
        ][..],
    ] {
        assert!(
            Texture2D { mips, ..tex }
                .encode(DESC, Sampler::NEAREST)
                .is_err()
        );
    }
    assert!(
        Texture2D {
            size: [1, 1],
            mips: &[LEVEL, LEVEL],
            ..tex
        }
        .encode(DESC, Sampler::NEAREST)
        .is_err()
    );
}

#[test]
fn texture_clause_consumes_interpolated_xy_and_announces_wait() {
    let load = Interpolate.encode(Some(Sample2D)).unwrap();
    assert_eq!(word(&load, 12) >> 27, 3);
    let sample = Sample2D.encode(Some(AlphaTest)).unwrap();
    let op = ((word(&sample, 0) & 7) << 17) | ((word(&sample, 8) >> 2) & 0x1ffff);
    assert_eq!(op, 0x58008);
    let high = word(&sample, 12);
    assert_eq!((high >> 22) & 31, 3);
    assert_eq!((high >> 5) & 63, 0);
    assert_eq!((high >> 11) & 255, 0x41);
    assert_eq!(high >> 27, 13);
}
