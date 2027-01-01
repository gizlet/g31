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

/// The word of a sampler without limits of its own, for textures with one level
/// and with four.
const ONE_LEVEL: u32 = 0x0001_0000;
const FOUR_LEVELS: u32 = 0x0300_0000;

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
        (36, ONE_LEVEL),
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
fn compressed_bgra_images_are_read_as_rgba_with_a_swizzle() {
    let encode = |format, layout, params: SamplerParams| {
        Texture2D {
            size: [32, 32],
            format,
            srgb: false,
            mips: &[Surface {
                gpu: 0x0300_0000,
                bytes: 1 << 20,
                layout,
            }],
        }
        .encode_with_params(DESC, Sampler::NEAREST, params)
        .unwrap()
    };
    let params = |swizzle, border| SamplerParams {
        swizzle,
        border,
        ..Default::default()
    };
    let compressed = Layout::AfbcTiled { ytr: false };
    let border = [0.1, 0.2, 0.3, 0.4];
    for (bgra, rgba) in [
        (Format::Bgra8, Format::Rgba8),
        (Format::Bgrx8, Format::Rgbx8),
    ] {
        // Red and blue change places wherever the application names them, in
        // the swizzle as well as in the color outside the image.
        for (logical, stored) in [
            ([0, 1, 2, 3], [2, 1, 0, 3]),
            ([2, 2, 0, 5], [0, 0, 2, 5]),
            ([4, 5, 1, 3], [4, 5, 1, 3]),
        ] {
            assert_eq!(
                encode(bgra, compressed, params(logical, border)),
                encode(rgba, compressed, params(stored, [0.3, 0.2, 0.1, 0.4])),
                "{logical:?}"
            );
        }
        // Other layouts have formats for both orders.
        let linear = Layout::Linear { pitch: 128 };
        let plain = params([0, 1, 2, 3], border);
        assert_ne!(encode(bgra, linear, plain), encode(rgba, linear, plain));
        assert_eq!(
            encode(bgra, linear, plain)[48..64],
            encode(rgba, linear, plain)[48..64]
        );
    }
}

fn mip_descriptor(
    format: Format,
    sampler: Sampler,
    params: SamplerParams,
) -> Result<[u8; TEXTURE_BYTES], Error> {
    let levels: [Surface; 4] = std::array::from_fn(|i| Surface {
        gpu: LEVEL.gpu + (i as u64) * 4096,
        ..LEVEL
    });
    Texture2D {
        size: [8; 2],
        format,
        srgb: false,
        mips: &levels,
    }
    .encode_with_params(DESC, sampler, params)
}

#[test]
fn v7_sampler_matches_hand_packed_lod_and_logical_border_words() {
    let sampler = Sampler {
        min: Filter::Linear,
        mag: Filter::Nearest,
        mip: Some(Filter::Linear),
        wrap: [Wrap::Border, Wrap::Mirrored],
    };
    let custom = SamplerParams {
        min_lod: 0.25,
        max_lod: 2.75,
        bias: -1.25,
        border: [0.125, 0.5, 2.0, -0.75],
        ..SamplerParams::default()
    };
    // The first 32 bytes are texture state. The eight sampler words are
    // fields from v7.xml, independent of the upload's storage byte order.
    for format in [Format::Rgba8, Format::Bgra8, Format::Rgbx8, Format::Bgrx8] {
        let original = mip_descriptor(format, sampler, SamplerParams::default()).unwrap();
        let bytes = mip_descriptor(format, sampler, custom).unwrap();
        assert_eq!(bytes[..32], original[..32]);
        assert_eq!(bytes[64..], original[64..]);
        assert_eq!(word(&bytes, 12), 0x0300_0000);
        assert_eq!(
            std::array::from_fn(|i| word(&bytes, 32 + i * 4)),
            [
                0xc62b_c901, // min_lod > 0 forces linear minification
                0x02c0_0040,
                0x0000_fec0,
                0,
                0x3e00_0000,
                0x3f00_0000,
                0x3f80_0000,
                0
            ]
        );
    }
    let t = Sampler {
        wrap: [Wrap::Clamp, Wrap::Border],
        ..sampler
    };
    let bytes = mip_descriptor(Format::Rgba8, t, custom).unwrap();
    assert_eq!(word(&bytes, 32), 0xc629_b901);
}

#[test]
fn one_level_filter_selection_survives_unsigned_lod_clamping() {
    let texture = Texture2D {
        size: [2, 1],
        format: Format::Rgba8,
        srgb: false,
        mips: &[LEVEL],
    };
    // Independent ES 3.2 and desktop GL llvmpipe reference: a black/white
    // 2x1 texture at (.375,.5) yielded R=64 for explicit textureLod
    // with LINEAR (63 for implicit texture) and R=0 for NEAREST.
    // Clamping lambda to +1/1024 still selects the min filter.
    for mip in [None, Some(Filter::Nearest), Some(Filter::Linear)] {
        for (min, mag, low, high) in [
            (Filter::Nearest, Filter::Linear, 64, 0),
            (Filter::Linear, Filter::Nearest, 0, 64),
        ] {
            let sampler = Sampler {
                min,
                mag,
                mip,
                ..Sampler::NEAREST
            };
            for (lo, hi, limits, red) in [
                (-1000., -1., 0, low),
                (-1., -1., 0, low),
                (0., 0., 0, low),
                (1. / 1024., 1. / 1024., 0, high),
                (1. / 1024., 1000., ONE_LEVEL, high),
                (0.5, 0.5, 0x0001_0001, high),
                (1., 1., 0x0001_0001, high),
            ] {
                let params = SamplerParams {
                    min_lod: lo,
                    max_lod: hi,
                    ..Default::default()
                };
                let b = texture.encode_with_params(DESC, sampler, params).unwrap();
                let flags = word(&b, 32);
                // Both image filters must agree even if the hardware only
                // sees the rounded limits and chooses the other field.
                assert_eq!(word(&b, 36), limits);
                assert_eq!((flags >> 27) & 7, if red == 0 { 3 } else { 0 });
                assert_eq!((flags >> 21) & 1, u32::from(red != 0));
                // There are no levels to choose or to blend.
                assert_eq!(flags >> 30, 1);
            }
        }
    }
}

#[test]
fn zero_cutoff_and_half_level_mip_bounds_are_independent() {
    for mip in [Filter::Nearest, Filter::Linear] {
        let sampler = Sampler {
            mag: Filter::Linear,
            mip: Some(mip),
            ..Sampler::NEAREST
        };
        for tick in [127, 128, 129, 383, 384, 385] {
            let lod = tick as f32 / 256.;
            let descriptor = |min_lod| {
                mip_descriptor(
                    Format::Rgba8,
                    sampler,
                    SamplerParams {
                        min_lod,
                        max_lod: lod,
                        ..Default::default()
                    },
                )
                .unwrap()
            };
            let crossing = descriptor(0.);
            // A range containing zero and positive LODs needs both
            // filters. Bit 29 stays zero even for NEAREST_MIPMAP_*.
            assert_eq!((word(&crossing, 32) >> 27) & 7, 1);
            assert_eq!(word(&crossing, 36), tick << 16);
            let fixed = descriptor(lod);
            assert_eq!((word(&fixed, 32) >> 27) & 7, 3);
            // Preserve exact half-level values. Selection between adjacent
            // mips at a tie needs hardware readback, separate from cutoff.
            assert_eq!(word(&fixed, 36), (tick << 16) | tick);
        }
    }
}

#[test]
fn lod_is_rounded_after_saturation_and_never_spills_into_compare_or_anisotropy() {
    let trilinear = Sampler {
        mip: Some(Filter::Linear),
        ..Sampler::NEAREST
    };
    for (min_lod, max_lod, bias, limits, signed) in [
        (-f32::MAX, f32::MAX, f32::MAX, FOUR_LEVELS, 0x1000),
        (-2.0, -1.0, -f32::MAX, 0x0000_0000, 0xf000),
        (14.0, 15.0, -0.0, 0x0300_0300, 0),
        (1.5, 1.5, 2.75, 0x0180_0180, 0x02c0),
        (0.5 / 256.0, 2.5 / 256.0, -0.5 / 256.0, 0x0003_0001, 0xffff),
        (0.49 / 256.0, 2.49 / 256.0, 0.5 / 256.0, 0x0002_0000, 1),
    ] {
        let params = SamplerParams {
            min_lod,
            max_lod,
            bias,
            border: [1.; 4],
            ..SamplerParams::default()
        };
        let bytes = mip_descriptor(Format::Rgba8, trilinear, params).unwrap();
        assert_eq!((word(&bytes, 36), word(&bytes, 40)), (limits, signed));
        assert!(bytes[44..64].iter().all(|&b| b == 0));
        let base = mip_descriptor(Format::Rgba8, Sampler::NEAREST, params).unwrap();
        assert_eq!((word(&base, 36), word(&base, 40)), (limits, signed));
    }
}

#[test]
fn invalid_lod_or_border_never_reaches_packing() {
    let reject = |params| {
        assert_eq!(
            mip_descriptor(Format::Rgba8, Sampler::NEAREST, params),
            Err(Error::InvalidSampler)
        )
    };
    reject(SamplerParams {
        min_lod: 2.,
        max_lod: 1.,
        ..Default::default()
    });
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        reject(SamplerParams {
            min_lod: bad,
            ..Default::default()
        });
        reject(SamplerParams {
            max_lod: bad,
            ..Default::default()
        });
        reject(SamplerParams {
            bias: bad,
            ..Default::default()
        });
        for i in 0..4 {
            let mut p = SamplerParams::default();
            p.border[i] = bad;
            reject(p);
        }
    }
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

#[test]
fn texs_pair_uses_matching_units_implicit_lod_and_waits_for_each_response() {
    for unit in 0..2 {
        let next = Sample2DAt(1 - unit);
        let sample = Sample2DAt(unit).encode(Some(next)).unwrap();
        if unit == 0 {
            assert_eq!(sample, Sample2D.encode(Some(next)).unwrap());
        }
        let add = ((word(&sample, 0) & 7) << 17) | ((word(&sample, 8) >> 2) & 0x1ffff);
        assert_eq!(add & 0xfc000, 0x58000);
        assert_eq!(add & 63, 8);
        assert_eq!((add >> 6) & 7, u32::from(unit));
        assert_eq!((add >> 10) & 7, u32::from(unit));
        assert_eq!(add & ((1 << 9) | (1 << 13)), 0);
        let header = word(&sample, 12);
        assert_eq!((header >> 5) & 63, 0);
        assert_eq!((header >> 11) & 255, 1);
        assert_eq!((header >> 19) & 7, 0);
        assert_eq!((header >> 22) & 31, 3);
        assert_eq!(header >> 27, 3);
    }
    for bad in [2, 7, 255] {
        assert!(Sample2DAt(bad).encode(Some(Blend)).is_err());
        assert!(Interpolate.encode(Some(Sample2DAt(bad))).is_err());
    }
    assert_ne!(
        SampleDepth.encode(Some(Blend)).unwrap(),
        Sample2DAt(1).encode(Some(Blend)).unwrap()
    );
}

#[test]
fn two_sampler_headers_are_contiguous_but_keep_independent_mip_tables() {
    use g31_bifrost::triangle::{Addresses, Triangle};
    let a = Addresses {
        geometry: 0x04000000,
        fragment: 0x05000000,
        code: 0x06000000,
        heap: 0x07000000,
        target: 0x08000000,
    };
    let t = Triangle {
        size: [64, 64],
        stride: 256,
        points: [[-1., -1.], [1., -1.], [0., 1.]],
        color: [0; 4],
        clear: [0; 4].into(),
    };
    let mut jobs = t.encode(a, 0x809).unwrap();
    jobs.bind_smooth_streams(a.geometry, 2).unwrap();
    let first = mip_descriptor(
        Format::Rgba8,
        Sampler {
            min: Filter::Linear,
            mag: Filter::Linear,
            mip: Some(Filter::Linear),
            wrap: [Wrap::Repeat; 2],
        },
        SamplerParams::default(),
    )
    .unwrap();
    let second = Texture2D {
        size: [32, 32],
        format: Format::Bgra8,
        srgb: true,
        mips: &[LEVEL],
    }
    .encode(DESC + 4096, Sampler::NEAREST)
    .unwrap();
    let tables = [first, second];
    let mut g = jobs.geometry;
    pair::bind(&mut g, a.geometry, &tables).unwrap();
    pair::validate(&g, a.geometry, &tables).unwrap();
    assert_eq!(&g[2112..2144], &first[..32]);
    assert_eq!(&g[2144..2176], &second[..32]);
    assert_eq!(&g[2176..2208], &first[32..64]);
    assert_eq!(&g[2208..2240], &second[32..64]);
    assert_eq!(word(&g, 520), 0x20002);
    assert_eq!(u64::from(word(&g, 352)), a.geometry + 2112);
    assert_eq!(u64::from(word(&g, 360)), a.geometry + 2176);
    assert_eq!(u64::from(word(&g, 2128)), DESC + 64);
    assert_eq!(u64::from(word(&g, 2160)), DESC + 4096 + 64);
    let before = g;
    assert!(pair::bind(&mut g, a.geometry, &tables).is_err());
    assert_eq!(before, g);
    for at in (2112..2240).chain([352, 360, 520, 522, 144]) {
        g[at] ^= 1;
        assert!(
            pair::validate(&g, a.geometry, &tables).is_err(),
            "field {at}"
        );
        g[at] ^= 1;
    }
    let mut bad = tables;
    bad[1][16..24].copy_from_slice(&(a.geometry + 2112).to_le_bytes());
    assert!(pair::bind(&mut jobs.geometry, a.geometry, &bad).is_err());
    jobs.bind_clip_streams(a.geometry, 2).unwrap();
    assert!(pair::bind(&mut jobs.geometry, a.geometry, &tables).is_err());
}

fn layered(layers: Layers, levels: u8) -> Layered {
    Layered {
        size: [32, 32],
        format: Format::Rgba8,
        srgb: false,
        layers,
        levels,
        tiled: false,
    }
}
fn heads(texture: &Layered, table: u64) -> Result<[u8; HEAD_BYTES], Error> {
    let params = SamplerParams {
        wrap_r: Wrap::Repeat,
        ..Default::default()
    };
    texture.encode(table, Sampler::NEAREST, params, [0; 4])
}

#[test]
fn v7_volume_has_one_surface_per_level_and_checks_every_slice() {
    let first = Surface {
        bytes: 65536,
        ..LEVEL
    };
    let second = Surface {
        gpu: LEVEL.gpu + 65536,
        bytes: 16384,
        ..LEVEL
    };
    let volume = layered(Layers::Volume(16), 2);
    assert_eq!(volume.surfaces(), 2);
    let b = heads(&volume, DESC + 4096).unwrap();
    assert_eq!(word(&b, 0), 0x2ec0_0032);
    assert_eq!(word(&b, 8) >> 16, 1);
    assert_eq!(u64::from(word(&b, 16)), DESC + 4096);
    assert_eq!(word(&b, 24), 0);
    assert_eq!(word(&b, 28), 15);
    assert_eq!(word(&b, 32) >> 8 & 15, 8);
    assert_eq!(word(&b, 32) >> 23 & 1, 0);
    let entry = volume.entry(0, &first).unwrap();
    assert_eq!(u64::from(word(&entry, 0)), first.gpu);
    assert_eq!(word(&entry, 12), 4096);
    assert_eq!(word(&volume.entry(1, &second).unwrap(), 12), 2048);
    let short = Surface {
        bytes: second.bytes - 1,
        ..second
    };
    assert_eq!(volume.entry(1, &short), Err(Error::InvalidAddress));
    assert!(volume.entry(2, &second).is_err());
    for wrong in [Layers::Volume(0), Layers::Volume(2049)] {
        assert_eq!(heads(&layered(wrong, 1), DESC), Err(Error::InvalidExtent));
    }
    assert!(heads(&layered(Layers::Volume(16), 7), DESC).is_err());
    // The levels end with the longest side.
    assert!(heads(&layered(Layers::Volume(64), 7), DESC).is_ok());
    for format in [Format::Z24X8, Format::Block(BlockFormat::Etc2Rgb8)] {
        let wrong = Layered { format, ..volume };
        assert!(
            wrong
                .encode(DESC, Sampler::NEAREST, Default::default(), [u64::MAX; 4])
                .is_err()
        );
    }

    let mut view = [0; TEXTURE_BYTES];
    view[..HEAD_BYTES].copy_from_slice(&b);
    let mut malformed = view;
    malformed[24] = 1;
    assert!(pair::encode_multi_table(&[view, malformed]).is_err());
    let table = pair::encode_multi_table(&[view, view]).unwrap();
    assert_eq!(table[32..64], view[..32]);
}

#[test]
fn arrays_and_cubes_have_all_levels_of_an_image_behind_each_other() {
    let array = layered(Layers::Array(256), 6);
    assert_eq!(array.surfaces(), 1536);
    let b = heads(&array, DESC).unwrap();
    assert_eq!(word(&b, 0) & 0x3f, 0x22);
    assert_eq!([word(&b, 24), word(&b, 28)], [255, 0]);
    assert_eq!(word(&b, 8) >> 12, 0x52);
    let cube = layered(Layers::Cube, 1);
    assert_eq!(cube.surfaces(), 6);
    let b = heads(&cube, DESC).unwrap();
    assert_eq!(word(&b, 0) & 0x3f, 0x02);
    assert_eq!([word(&b, 24), word(&b, 28)], [0, 0]);
    // Filters look at the next side beyond an edge.
    assert_eq!(word(&b, 32) >> 23 & 1, 1);
    let mut view = [0; TEXTURE_BYTES];
    view[..HEAD_BYTES].copy_from_slice(&b);
    assert!(pair::encode_multi_table(&[view]).is_ok());

    // Tiles of 16x16 texels, whose rows are sixteen times as long.
    let tiles = Layered {
        tiled: true,
        ..cube
    };
    let surface = Surface {
        gpu: LEVEL.gpu,
        bytes: 8192,
        layout: Layout::UTiled { pitch: 128 },
    };
    let entry = tiles.entry(0, &surface).unwrap();
    assert_eq!([word(&entry, 8), word(&entry, 12)], [2048, 4096]);
    assert_eq!(word(&heads(&tiles, DESC).unwrap(), 8) >> 12 & 15, 1);
    assert!(cube.entry(0, &surface).is_err());

    let oblong = Layered {
        size: [32, 16],
        ..cube
    };
    assert_eq!(heads(&oblong, DESC), Err(Error::InvalidExtent));
    for wrong in [0, 2049] {
        let array = layered(Layers::Array(wrong), 1);
        assert_eq!(heads(&array, DESC), Err(Error::InvalidExtent));
    }
    assert!(heads(&array, DESC + 8).is_err());
}

#[test]
fn shadow_compare_reverses_operands_and_preserves_lod_fields() {
    use g31_bifrost::raster::Compare::*;
    let sampler = Sampler {
        min: Filter::Linear,
        mag: Filter::Linear,
        ..Sampler::NEAREST
    };
    for (func, encoded) in [
        (Never, 0),
        (Less, 4),
        (Equal, 2),
        (LessEqual, 6),
        (Greater, 1),
        (NotEqual, 5),
        (GreaterEqual, 3),
        (Always, 7),
    ] {
        let p = SamplerParams {
            compare: Some(func),
            ..Default::default()
        };
        let b = mip_descriptor(Format::Z24X8, sampler, p).unwrap();
        assert_eq!(word(&b, 36), FOUR_LEVELS | encoded << 13);
        assert_eq!(word(&b, 32) >> 27 & 3, 0);
        let b = mip_descriptor(
            Format::Z24X8,
            Sampler {
                mip: Some(Filter::Linear),
                ..sampler
            },
            p,
        )
        .unwrap();
        assert_eq!(word(&b, 36), FOUR_LEVELS | encoded << 13);
        for format in [Format::Z32, Format::Z32X32] {
            let b = mip_descriptor(format, sampler, p).unwrap();
            assert_eq!(word(&b, 36), FOUR_LEVELS | encoded << 13);
        }
        for format in [Format::Rgba8, Format::R32Float, Format::Rg32Float] {
            assert_eq!(
                mip_descriptor(format, sampler, p),
                Err(Error::InvalidSampler)
            );
        }
    }
}

#[test]
fn native_z16_does_not_reinterpret_the_rows_as_z24x8() {
    let surface = Surface {
        bytes: 2048,
        layout: Layout::Linear { pitch: 64 },
        ..LEVEL
    };
    let tex = Texture2D {
        size: [32, 32],
        format: Format::Z16,
        srgb: false,
        mips: &[surface],
    };
    let params = SamplerParams {
        compare: Some(g31_bifrost::raster::Compare::LessEqual),
        ..Default::default()
    };
    let b = tex
        .encode_with_params(DESC, Sampler::NEAREST, params)
        .unwrap();
    // The other channels are 0, 0 and 1.
    assert_eq!(word(&b, 0), 0x22 | (16 << 10) | (75 << 22));
    assert_eq!(word(&b, 36), ONE_LEVEL | 6 << 13);
    assert_eq!((word(&b, 72), word(&b, 76)), (64, 2048));
    assert_eq!(
        Texture2D {
            format: Format::Z24X8,
            ..tex
        }
        .encode_with_params(DESC, Sampler::NEAREST, params),
        Err(Error::InvalidStride)
    );
}
