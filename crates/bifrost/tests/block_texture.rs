//! Reference words from Mesa 26.2.8 v7.xml (Pixel Format, Texture,
//! Surface With Stride), pan_format.c and pan_texture.c. No GPU required.
use g31_bifrost::{
    Error, Layout, Surface,
    texel::Format as Texels,
    texture::{
        BlockFormat::{self, *},
        Border, Format, Sampler, SamplerParams, TEXTURE_BYTES, Texture2D, Wrap,
    },
};

const DESCRIPTOR: u64 = 0x0200_0000;
const DATA: u64 = 0x0400_0000;
const ASTC: u64 = 1 << 22;

fn surface(offset: u64, pitch: u32, rows: u32) -> Surface {
    Surface {
        gpu: DATA + offset,
        bytes: u64::from(pitch) * u64::from(rows),
        layout: Layout::Linear { pitch },
    }
}
fn word(b: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(b[offset..offset + 4].try_into().unwrap())
}
fn encode(t: &Texture2D<'_>, features: [u64; 4]) -> Result<[u8; TEXTURE_BYTES], Error> {
    t.encode_with_features(
        DESCRIPTOR,
        Sampler::NEAREST,
        SamplerParams::default(),
        features,
    )
}

// (format, actual TEXTURE_FEATURES_0 mask, bytes per block, header word,
// sRGB variant). BC1 shares an index but needs two different orders.
const FIXED: [(BlockFormat, u64, u32, u32, bool); 15] = [
    (Etc2Rgb8, 0x0002, 8, 0x0040_4022, true),
    (EacR11, 0x0004, 8, 0x0080_4022, false),
    (Etc2Rgba8, 0x0008, 16, 0x00c0_0022, true),
    (EacRg11, 0x0010, 16, 0x0100_4022, false),
    (Bc1Rgb, 0x0080, 8, 0x01c0_4022, true),
    (Bc1Rgba, 0x0080, 8, 0x01c0_0022, true),
    (Bc2Rgba, 0x0100, 16, 0x0200_0022, true),
    (Bc3Rgba, 0x0200, 16, 0x0240_0022, true),
    (Bc4, 0x0400, 8, 0x0280_4022, false),
    (Bc4Snorm, 0x0800, 8, 0x02c0_4022, false),
    (Bc5, 0x1000, 16, 0x0300_4022, false),
    (Bc5Snorm, 0x2000, 16, 0x0340_4022, false),
    (EacR11Snorm, 0x2_0000, 8, 0x0440_4022, false),
    (EacRg11Snorm, 0x4_0000, 16, 0x0480_4022, false),
    (Etc2Rgb8A1, 0x8_0000, 8, 0x04c0_0022, true),
];

#[test]
fn exact_capability_bits_and_rgb_component_orders() {
    let mips = [surface(0, 128, 2)];
    for (format, mask, bytes, expected, has_srgb) in FIXED {
        let t = Texture2D {
            size: [17, 5],
            format: Format::Block(format),
            srgb: false,
            mips: &mips,
        };
        assert_eq!(format.dimensions(), [4, 4]);
        assert_eq!(format.block_bytes(), bytes);
        assert_eq!(format.level_bytes(t.size), Ok((bytes * 10) as usize));
        assert_eq!(format.feature_bit() as u32, mask.trailing_zeros());
        assert_eq!(format.surface_tag(), 0);
        assert!(!format.supported([0, mask, mask, mask]));
        assert_eq!(
            t.encode(DESCRIPTOR, Sampler::NEAREST),
            Err(Error::InvalidTarget)
        );
        assert_eq!(
            encode(&t, [!mask, u64::MAX, u64::MAX, u64::MAX]),
            Err(Error::InvalidTarget)
        );
        let caps = [mask, 0, 0, 0];
        assert!(format.supported(caps));
        let b = encode(&t, caps).unwrap();
        assert_eq!(word(&b, 0), expected, "{format:?}");
        assert_eq!(word(&b, 4), 0x0004_0010);
        assert_eq!(word(&b, 8), 0x2688);
        assert_eq!(word(&b, 64), DATA as u32);
        assert_eq!((word(&b, 72), word(&b, 76)), (128, 256));
        let srgb = Texture2D { srgb: true, ..t };
        assert_eq!(format.valid(true), has_srgb);
        if has_srgb {
            let s = encode(&srgb, caps).unwrap();
            assert_eq!(word(&s, 0), expected | 0x4000_0000);
            assert_eq!(s[4..], b[4..]);
        } else {
            assert_eq!(encode(&srgb, caps), Err(Error::InvalidTarget));
        }
    }
}

// V7 ASTC stretch factors are sparse. The scalar codes for 8, 10, 12
// are 4, 6, 7 and the height code occupies bits 5:3.
const FOOTPRINTS: [(u8, u8, u64); 14] = [
    (4, 4, 0),
    (5, 4, 1),
    (5, 5, 9),
    (6, 5, 10),
    (6, 6, 18),
    (8, 5, 12),
    (8, 6, 20),
    (8, 8, 36),
    (10, 5, 14),
    (10, 6, 22),
    (10, 8, 38),
    (10, 10, 54),
    (12, 10, 55),
    (12, 12, 63),
];

#[test]
fn astc_footprints_and_transfer_functions_are_independent() {
    for (width, height, tag) in FOOTPRINTS {
        let astc = Astc { width, height };
        let format = Format::Block(astc);
        let size = [u32::from(width) * 5 + 1, u32::from(height) * 2 + 1];
        assert_eq!(astc.feature_bit(), 22);
        assert_eq!(format.block_bytes(), 16);
        assert_eq!(astc.level_bytes(size), Ok(288));
        assert_eq!(astc.level_bytes([1, 1]), Ok(16));
        assert_eq!(format.surface_tag(), tag);
        assert_eq!(format.dimensions(), [u32::from(width), u32::from(height)]);
        let mips = [surface(0, 128, 3), surface(384, 64, 1)];
        for srgb in [false, true] {
            let t = Texture2D {
                size,
                format,
                srgb,
                mips: &mips,
            };
            let b = encode(&t, [ASTC, 0, 0, 0]).unwrap();
            assert_eq!(word(&b, 0), if srgb { 0x4580_0022 } else { 0x0580_0022 });
            assert_eq!(word(&b, 8), 0x0001_2688);
            for (offset, address, row, step) in [(64, DATA, 128, 384), (80, DATA + 384, 64, 64)] {
                assert_eq!(word(&b, offset), (address | tag) as u32);
                assert_eq!(word(&b, offset + 4), 0);
                assert_eq!((word(&b, offset + 8), word(&b, offset + 12)), (row, step));
            }
            // ASTC 3D, HDR and decode-mode bits never prove 2D LDR.
            assert_eq!(
                encode(&t, [!ASTC, ASTC, ASTC, ASTC]),
                Err(Error::InvalidTarget)
            );
        }
    }
}
#[test]
fn invalid_astc_pairs_never_reach_size_or_address_arithmetic() {
    for width in 0..=15 {
        for height in 0..=15 {
            let format = Astc { width, height };
            if FOOTPRINTS
                .iter()
                .any(|&(w, h, _)| (w, h) == (width, height))
            {
                continue;
            }
            let mips = [surface(0, 64, 1)];
            let t = Texture2D {
                size: [1, 1],
                format: Format::Block(format),
                srgb: false,
                mips: &mips,
            };
            assert!(!format.valid(false) && !format.valid(true));
            assert!(!format.supported([u64::MAX; 4]));
            assert_eq!(format.level_bytes(t.size), Err(Error::InvalidTarget));
            assert_eq!(encode(&t, [u64::MAX; 4]), Err(Error::InvalidTarget));
        }
    }
}
/// The word of a sampler without limits of its own, for six levels.
const ALL_LEVELS: u32 = 5 << 24;

#[test]
fn minify_in_pixels_before_rounding_and_tagging_each_mip() {
    let astc = Astc {
        width: 5,
        height: 4,
    };
    let chain = [
        surface(0, 128, 4),
        surface(512, 64, 2),
        surface(640, 64, 1),
        surface(704, 64, 1),
        surface(768, 64, 1),
        surface(832, 64, 1),
    ];
    let tex = Texture2D {
        size: [37, 13],
        format: Format::Block(astc),
        srgb: true,
        mips: &chain,
    };
    let caps = [ASTC, 0, 0, 0];
    let packet = encode(&tex, caps).unwrap();
    let expected = [
        0x4580_0022,
        0x000c_0024,
        0x0005_2688,
        0x0500_0000,
        0x0200_0040,
        0,
        0,
        0,
        0x5e09_9901,
        ALL_LEVELS,
        0,
        0,
        0,
        0,
        0,
        0,
        0x0400_0001,
        0,
        128,
        512,
        0x0400_0201,
        0,
        64,
        128,
        0x0400_0281,
        0,
        64,
        64,
        0x0400_02c1,
        0,
        64,
        64,
        0x0400_0301,
        0,
        64,
        64,
        0x0400_0341,
        0,
        64,
        64,
    ];
    for (i, w) in expected.into_iter().enumerate() {
        assert_eq!(word(&packet, 4 * i), w);
    }
    assert!(packet[160..].iter().all(|&n| n == 0));
    assert_eq!(astc.level_bytes([18, 6]).unwrap(), 128);
    assert_eq!(astc.level_bytes([9, 3]).unwrap(), 32);
    let validate = |bytes: &[u8], caps| {
        tex.validate_with_features(
            DESCRIPTOR,
            Sampler::NEAREST,
            SamplerParams::default(),
            caps,
            bytes,
        )
    };
    validate(&packet, caps).unwrap();
    assert_eq!(validate(&packet, [0; 4]), Err(Error::InvalidTarget));
    assert_eq!(validate(&packet[..160], caps), Err(Error::Truncated));
    for i in 0..TEXTURE_BYTES {
        let mut changed = packet;
        changed[i] ^= 1;
        assert_eq!(validate(&changed, caps), Err(Error::InvalidSampler));
    }
    let mut short = chain;
    short[5].bytes = 63;
    assert_eq!(
        encode(
            &Texture2D {
                mips: &short,
                ..tex
            },
            caps
        ),
        Err(Error::InvalidAddress)
    );
    let too_many = [chain[0]; 7];
    assert_eq!(
        encode(
            &Texture2D {
                mips: &too_many,
                ..tex
            },
            caps
        ),
        Err(Error::InvalidTarget)
    );
}
#[test]
fn raw_addresses_and_full_padded_strides_are_validated_before_tagging() {
    let caps = [ASTC, 0, 0, 0];
    let astc = Astc {
        width: 12,
        height: 12,
    };
    let ok = surface(0, 128, 2);
    let check = |level| {
        encode(
            &Texture2D {
                size: [49, 13],
                format: Format::Block(astc),
                srgb: false,
                mips: &[level],
            },
            caps,
        )
    };
    assert_eq!(
        check(Surface {
            gpu: DESCRIPTOR + 64,
            ..ok
        }),
        Err(Error::Overlap)
    );
    assert_eq!(
        check(Surface {
            gpu: DATA + 63,
            ..ok
        }),
        Err(Error::Misaligned)
    );
    assert_eq!(
        check(Surface {
            gpu: u64::MAX - 63,
            ..ok
        }),
        Err(Error::InvalidAddress)
    );
    assert_eq!(
        check(Surface {
            gpu: (1 << 32) - 192,
            ..ok
        }),
        Err(Error::InvalidAddress)
    );
    let end = check(Surface {
        gpu: (1 << 32) - 256,
        ..ok
    })
    .unwrap();
    assert_eq!(word(&end, 64), 0xffff_ff3f);
    assert_eq!(
        check(Surface { bytes: 255, ..ok }),
        Err(Error::InvalidAddress)
    );
    assert_eq!(
        check(Surface {
            layout: Layout::UTiled { pitch: 256 },
            ..ok
        }),
        Err(Error::InvalidTarget)
    );
    for pitch in [0, 64, 80, 96, 127, 0x4000_0000, 0x8000_0000] {
        assert_eq!(check(surface(0, pitch, 2)), Err(Error::InvalidStride));
    }
    for size in [[0, 1], [1, 0], [16385, 1], [1, u32::MAX]] {
        assert_eq!(astc.level_bytes(size), Err(Error::InvalidExtent));
    }
}

#[test]
fn borders_have_the_type_of_the_format() {
    let sampler = Sampler {
        wrap: [Wrap::Border, Wrap::MirroredOnce],
        ..Sampler::NEAREST
    };
    let words = |format, srgb, border, encoded| {
        let params = SamplerParams {
            border,
            encoded,
            ..Default::default()
        };
        let mips = [surface(0, 128, 4)];
        let tex = Texture2D {
            size: [4, 4],
            format,
            srgb,
            mips: &mips,
        };
        let b = tex.encode_with_params(DESCRIPTOR, sampler, params).unwrap();
        assert_eq!(word(&b, 32) >> 12 & 0xff, 0xbd);
        (word(&b, 0), [48, 52, 56, 60].map(|at| word(&b, at)))
    };
    let border = |format, border| words(format, false, border, false).1;
    let raw = [u32::MAX, 0x8000_0000, 7, 0x7fc0_0001];
    for format in [
        Format::Texel(Texels::R16Sint),
        Format::Texel(Texels::Rgba32Uint),
        Format::Rgb10A2Uint,
    ] {
        assert_eq!(border(format, Border::Integer(raw)), raw);
        let floats = Border::Float([-1., 0.5, 7., 4e9]);
        assert_eq!(border(format, floats), [u32::MAX, 0, 7, 4_000_000_000]);
    }
    let infinite = Border::Float([f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 2.]);
    let kept = [f32::INFINITY, f32::NEG_INFINITY, 0., 2.];
    assert_eq!(border(Format::R32Float, infinite), kept.map(f32::to_bits));
    let unsigned = [1., 0., 0., 1f32].map(f32::to_bits);
    assert_eq!(border(Format::Z24X8, infinite), unsigned);
    assert_eq!(
        border(Format::Rgba8, Border::Integer([1, 0, 0, 9])),
        unsigned
    );

    // The sampler says whether the numbers of a format become linear.
    let head = |srgb, encoded| words(Format::Rgba8, srgb, infinite, encoded).0;
    assert_eq!(head(true, true), head(false, false));
    assert_ne!(head(true, false), head(false, false));
}

#[test]
fn decoded_texel_formats_use_full_width_and_signed_border_values() {
    let sampler = Sampler {
        wrap: [Wrap::Border; 2],
        ..Sampler::NEAREST
    };
    let params = SamplerParams {
        border: Border::Float([-2., -0.5, 0.5, 2.]),
        ..Default::default()
    };
    for (format, bytes, header, border) in [
        (Format::R16Unorm, 2, 0x2900_4022, [0., 0., 0.5, 1.]),
        (Format::Rg16Unorm, 4, 0x2b00_4022, [0., 0., 0.5, 1.]),
        (Format::R16Snorm, 2, 0x1900_4022, [-1., -0.5, 0.5, 1.]),
        (Format::Rg16Snorm, 4, 0x1b00_4022, [-1., -0.5, 0.5, 1.]),
        (Format::Rgba16Float, 8, 0x37c0_0022, [-2., -0.5, 0.5, 2.]),
    ] {
        let mips = [surface(0, 128, 3)];
        let tex = Texture2D {
            size: [16, 3],
            format,
            srgb: false,
            mips: &mips,
        };
        assert_eq!(format.dimensions(), [1, 1]);
        assert_eq!(format.level_bytes(tex.size), Ok(48 * bytes));
        let b = tex.encode_with_params(DESCRIPTOR, sampler, params).unwrap();
        assert_eq!(word(&b, 0), header);
        assert_eq!((word(&b, 72), word(&b, 76)), (128, 384));
        for (i, n) in border.into_iter().enumerate() {
            assert_eq!(word(&b, 48 + 4 * i), f32::to_bits(n));
        }
        assert_eq!(
            encode(&Texture2D { srgb: true, ..tex }, [u64::MAX; 4]),
            Err(Error::InvalidTarget)
        );
        let too_narrow = Texture2D {
            size: [128 / bytes as u32 + 1, 3],
            ..tex
        };
        assert_eq!(encode(&too_narrow, [0; 4]), Err(Error::InvalidStride));
    }
    for f in [EacR11Snorm, EacRg11Snorm, Bc4Snorm, Bc5Snorm] {
        let mips = [surface(0, 64, 1)];
        let tex = Texture2D {
            size: [3, 2],
            format: Format::Block(f),
            srgb: false,
            mips: &mips,
        };
        let b = tex
            .encode_with_features(DESCRIPTOR, sampler, params, [u64::MAX; 4])
            .unwrap();
        assert_eq!((word(&b, 48), word(&b, 52)), (0xbf80_0000, 0xbf00_0000));
    }
}
