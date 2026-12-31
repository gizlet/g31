//! Independent offsets and words from v7.xml for a single RGBA8 target.
//! No allocation, render node, shader execution or simulated GPU result.
use g31_bifrost::{
    CLEAR_BYTES, ClearColor, ClearPass, Color, Depth, Error, JobHeader, JobType, Layout, Samples,
    Surface, Target, isa,
    raster::{Compare, DepthTest, RasterState, StencilOp, StencilTest},
    triangle::*,
};

const A: Addresses = Addresses {
    geometry: 0x0300_0000,
    fragment: 0x0400_0000,
    code: 0x0500_0000,
    heap: 0x0600_0000,
    target: 0x0700_0000,
};
const DRAW: Triangle = Triangle {
    size: [37, 19],
    stride: 192,
    points: [[-1., -1.], [1., -1.], [-1., 1.]],
    color: [255, 128, 16, 192],
    clear: ClearColor::unorm([1, 3, 5, 7]),
};
const POSITIONS_4X: [u32; 4] = [0x0020_0060, 0x0060_00e0, 0x00a0_0020, 0x00e0_00a0];
fn wd(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
fn addr(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}
fn surface(gpu: u64, bytes: u64) -> Surface {
    Surface {
        gpu,
        bytes,
        layout: Layout::Linear { pitch: 192 },
    }
}

#[test]
fn rotated_pattern_matches_the_lut_bound_to_both_writeback_modes() {
    for (i, expected) in [
        [0.375, 0.125],
        [0.875, 0.375],
        [0.125, 0.625],
        [0.625, 0.875],
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(Samples::Four.position(i as u32), Some(expected));
    }
    for invalid in [4, 32, u32::MAX] {
        assert_eq!(Samples::Four.position(invalid), None);
    }
    let mut packets = Vec::new();
    for (mode, rt, layers) in [
        (SampleMode::Layered4, 0x8688_b299, 4),
        (SampleMode::Resolve4, 0x8688_9299, 1),
    ] {
        assert_eq!(mode.color_planes(), layers);
        let jobs = DRAW.encode_with_samples(A, 0x809, mode).unwrap();
        mode.validate_geometry(&jobs.geometry).unwrap();
        let g = &jobs.geometry;
        assert_eq!(wd(g, 1096), 0x40ff); // rotated 4x, hierarchy 0..7
        assert_eq!(wd(g, 1100), 0x0012_0024);
        assert_eq!(addr(g, 264), 0x0300_0440);
        assert_eq!(addr(g, 1112), 0x0300_0500);
        assert_eq!(wd(g, 544), 0x3719_ffff);
        assert_eq!(wd(g, 548), 0);
        assert_eq!(wd(g, 560), 0x10080); // cumulative coverage in r60
        let f = &jobs.fragment;
        assert_eq!(JobHeader::decode(f).unwrap().kind, JobType::Fragment);
        assert_eq!(addr(f, 40), 0x0400_0041);
        assert_eq!(addr(f, 80), 0x0400_0100);
        assert_eq!(addr(f, 120), 0x0300_0440);
        assert_eq!(addr(f, 224), A.target);
        for (at, expected) in [
            (36, 0x0001_0002),
            (96, 0x0012_0024),
            (104, 0x0012_0024),
            // 16x16 pixels, four 4-byte samples, 4096 bytes even for resolve.
            (108, 0x0400_1092),
            (192, 0x0400_0000),
            (196, rt),
            (232, 192),
            (236, 3648),
            (240, 0x0705_0301),
        ] {
            assert_eq!(wd(f, at), expected, "fragment offset {at}");
        }
        for i in 0..64 {
            let expected = if i == 32 {
                0x0080_0080
            } else {
                POSITIONS_4X.get(i).copied().unwrap_or(0)
            };
            assert_eq!(wd(f, 256 + 4 * i), expected, "sample slot {i}");
        }
        packets.push(jobs);
    }
    assert_eq!(packets[0].geometry, packets[1].geometry);
    // The sole difference is LAYERED vs AVERAGE in RT word 1.
    packets[0].fragment[197] ^= 0x20;
    assert_eq!(packets[0].fragment, packets[1].fragment);
}

#[test]
fn packed_depth_stencil_keeps_four_planes_when_color_resolves() {
    for mode in [SampleMode::Layered4, SampleMode::Resolve4] {
        let color = Target {
            surface: surface(A.target, 3648 * u64::from(mode.color_planes())),
            clear: Color::Bgra8(DRAW.clear.to_unorm()),
            resolve: mode.resolve(),
        };
        let pass = ClearPass {
            extent: DRAW.size,
            samples: mode.samples(),
            colors: &[color],
            depth: Some((surface(0x0800_0000, 14592), Depth::D24S8(0.75, 0x35))),
        };
        let mut bytes = [0xa5; CLEAR_BYTES + 64];
        let n = pass
            .encode_for_tiler(A.fragment, A.geometry + CONTEXT as u64, &mut bytes)
            .unwrap();
        assert_eq!(n, 576);
        for (at, expected) in [
            (40, 0x0400_0043),
            (80, 0x0400_0140),
            (108, 0x0400_1092),
            (112, 0x0025_0035),
            (116, 0x3f40_0000),
            (120, 0x0300_0440),
            (204, 0x725),
            (208, 0x0800_0000),
            (216, 192),
            (220, 3648),
            (
                260,
                if mode.resolve() {
                    0x860a_9299
                } else {
                    0x860a_b299
                },
            ),
            (288, 0x0700_0000),
            (296, 192),
            (300, 3648),
            (304, 0x0705_0301),
        ] {
            assert_eq!(wd(&bytes, at), expected, "D24S8 offset {at}");
        }
        assert_eq!(
            std::array::from_fn(|i| wd(&bytes, 320 + 4 * i)),
            POSITIONS_4X
        );
    }
}

#[test]
fn linked_draw_masks_and_late_alpha_coverage_preserve_stencil_and_clip() {
    let code = isa::flat_shaders();
    let stages = Stages {
        code: &code,
        fragment_entry: isa::FRAGMENT_ENTRY,
        vertex_push: &[0; 6],
        fragment_push: &[0; 4],
        varying: false,
    };
    let mode = SampleMode::Layered4;
    let mut jobs = DRAW
        .encode_linked_with_samples(A, 0x809, stages, StoreOrder::Bgra, mode)
        .unwrap();
    assert_eq!(wd(&jobs.fragment, 196), 0x860a_b299);
    jobs.bind_clip_streams(A.geometry, 2).unwrap();
    let state = RasterState {
        sample_mask: 0x0005,
        alpha_to_coverage: true,
        depth: Some(DepthTest {
            compare: Compare::Less,
            write: true,
        }),
        stencil: Some(StencilTest {
            compare: Compare::Always,
            reference: 43,
            compare_mask: 0xff,
            write_mask: 0x5a,
            fail: StencilOp::Keep,
            depth_fail: StencilOp::Zero,
            pass: StencilOp::Replace,
        }),
        ..Default::default()
    };
    let g = &mut jobs.geometry;
    state.apply(g, DRAW.size, true).unwrap();
    state.validate_samples(g, mode).unwrap();
    assert_eq!(wd(g, 528), 0x01e1_2200);
    assert_eq!(wd(g, 544), 0x3919_0005);
    assert_eq!(wd(g, 548), 0x0003_5a5a);
    assert_eq!(wd(g, 552), wd(g, 556));
    assert_eq!(g[552], 43);
    for (at, mask) in [
        (528, 1 << 19),
        (528, 1 << 23),
        (544, 2),
        (544, 1 << 16),
        (544, 1 << 18),
        (548, 1 << 17),
        (548, 1 << 18),
    ] {
        let mut bad = *g;
        bad[at..at + 4].copy_from_slice(&(wd(g, at) ^ mask).to_le_bytes());
        assert_eq!(
            state.validate_samples(&bad, mode),
            Err(Error::InvalidSamples)
        );
    }
}

#[test]
fn a_single_sample_and_disabled_msaa_keep_the_ordinary_rsd() {
    let single = DRAW.encode(A, 0x809).unwrap();
    let explicit = DRAW
        .encode_with_samples(A, 0x809, SampleMode::Single)
        .unwrap();
    assert_eq!(single.geometry, explicit.geometry);
    assert_eq!(single.fragment, explicit.fragment);
    for (mode, enabled) in [(SampleMode::Single, true), (SampleMode::Layered4, false)] {
        let mut g = DRAW.encode_with_samples(A, 0x809, mode).unwrap().geometry;
        let state = RasterState {
            multisample: enabled,
            sample_mask: 0,
            alpha_to_coverage: true,
            ..Default::default()
        };
        state.apply(&mut g, DRAW.size, false).unwrap();
        state.validate_samples(&g, mode).unwrap();
        assert_eq!(&g[528..560], &single.geometry[528..560]);
    }
}

#[test]
fn per_sample_restore_masks_survive_chaining_and_depth_export() {
    let mode = SampleMode::Resolve4;
    let mut records: [_; 8] = std::array::from_fn(|i| {
        let a = Addresses {
            geometry: A.geometry + (i * GEOMETRY_BYTES) as u64,
            ..A
        };
        let mut g = DRAW.encode_with_samples(a, 0x809, mode).unwrap().geometry;
        RasterState {
            sample_mask: 1 << (i / 2),
            ..Default::default()
        }
        .apply(&mut g, DRAW.size, false)
        .unwrap();
        g
    });
    chain_draws(A.geometry, &mut records).unwrap();
    for (i, g) in records.iter().enumerate() {
        let mask = 1u16 << (i / 2);
        let state = RasterState {
            sample_mask: mask,
            ..Default::default()
        };
        state.validate_samples(g, mode).unwrap();
        assert_eq!(wd(g, 544), 0x3719_0000 | u32::from(mask));
        assert_eq!(addr(g, 264), 0x0300_0440);
        if i > 0 {
            assert!(g[1088..1344].iter().all(|&v| v == 0));
        }
        let t = JobHeader::decode(&g[TILER_JOB..]).unwrap();
        assert_eq!(t.dependencies, [2 * i as u16 + 1, 2 * i as u16]);
        assert_eq!(
            t.next,
            if i == 7 {
                0
            } else {
                A.geometry + ((i + 1) * GEOMETRY_BYTES) as u64
            }
        );
    }
    for mask in [0, 1, 2, 4, 8, 0xffff] {
        let mut g = DRAW
            .encode_with_samples(A, 0x809, SampleMode::Layered4)
            .unwrap()
            .geometry;
        let state = RasterState {
            sample_mask: mask,
            ..RasterState::depth_restore()
        };
        state.apply(&mut g, DRAW.size, true).unwrap();
        RasterState::apply_depth_restore(&mut g);
        state.validate_samples(&g, SampleMode::Layered4).unwrap();
        assert_eq!(wd(&g, 528), 0x11e0_2300);
        assert_eq!(wd(&g, 544), 0x3f19_0000 | u32::from(mask));
    }
}

#[test]
fn all_written_layers_must_fit_and_avoid_control_data() {
    let z = 0x0800_0000;
    let valid = surface(A.target, 14592);
    for (color, depth, tiler, why) in [
        (
            surface(A.target, 14591),
            surface(z, 14592),
            A.geometry,
            Error::InvalidAddress,
        ),
        (valid, surface(z, 14591), A.geometry, Error::InvalidAddress),
        (
            valid,
            surface(A.target + 3 * 3648, 14592),
            A.geometry,
            Error::Overlap,
        ),
        (
            valid,
            surface(z, 14592),
            A.target + 3 * 3648,
            Error::Overlap,
        ),
        (valid, surface(z, 14592), z + 3 * 3648, Error::Overlap),
        (valid, surface(z, 14592), A.fragment + 512, Error::Overlap),
        (valid, surface(z, 14592), A.geometry + 32, Error::Misaligned),
        (valid, surface(z, 14592), 0xffff_ff80, Error::InvalidAddress),
        (valid, surface(z, 14592), 0, Error::InvalidAddress),
    ] {
        let pass = ClearPass {
            extent: DRAW.size,
            samples: Samples::Four,
            colors: &[Target {
                surface: color,
                clear: Color::Rgba8(DRAW.clear.to_unorm()),
                resolve: false,
            }],
            depth: Some((depth, Depth::D24S8(0.5, 3))),
        };
        let mut bytes = [0xa5; 576];
        assert_eq!(
            pass.encode_for_tiler(A.fragment, tiler, &mut bytes),
            Err(why)
        );
        assert_eq!(bytes, [0xa5; 576]);
    }
    for (target, why) in [
        (A.geometry - 3 * 3648, Error::Overlap),
        (A.fragment - 3 * 3648, Error::Overlap),
        (A.heap - 3 * 3648, Error::Overlap),
        (A.code - 3 * 3648, Error::Overlap),
        ((1u64 << 32) - 3648, Error::InvalidAddress),
    ] {
        let address = Addresses { target, ..A };
        DRAW.encode_with_samples(address, 0x809, SampleMode::Resolve4)
            .unwrap();
        assert_eq!(
            DRAW.encode_with_samples(address, 0x809, SampleMode::Layered4)
                .unwrap_err(),
            why
        );
    }
}

#[test]
fn mixed_patterns_or_stale_private_contexts_reject_the_entire_chain() {
    let second = Addresses {
        geometry: A.geometry + GEOMETRY_BYTES as u64,
        ..A
    };
    let first = DRAW
        .encode_with_samples(A, 0x809, SampleMode::Layered4)
        .unwrap()
        .geometry;
    let mut wrong = DRAW
        .encode_with_samples(second, 0x809, SampleMode::Layered4)
        .unwrap()
        .geometry;
    let reject = |b, why| {
        let mut pair = [first, b];
        let before = pair;
        assert_eq!(chain_draws(A.geometry, &mut pair), Err(why));
        assert_eq!(pair, before);
    };
    reject(
        DRAW.encode(second, 0x809).unwrap().geometry,
        Error::InvalidSamples,
    );
    reject(first, Error::InvalidAddress);
    wrong[1100] ^= 1;
    reject(wrong, Error::InvalidExtent);
    wrong[1100] ^= 1;
    wrong[1112] ^= 64;
    reject(wrong, Error::InvalidAddress);
    wrong[1097] ^= 0x20;
    assert_eq!(
        SampleMode::Layered4.validate_geometry(&wrong),
        Err(Error::InvalidSamples)
    );
    assert_eq!(
        RasterState::default().apply(&mut wrong, DRAW.size, false),
        Err(Error::InvalidSamples)
    );
}

#[test]
fn fragment_coverage_is_independent_of_varyings_and_fixed_function_alpha() {
    for mode in [
        SampleMode::Single,
        SampleMode::Resolve4,
        SampleMode::Layered4,
    ] {
        for multisample in [true, false] {
            for alpha_to_coverage in [true, false] {
                let state = RasterState {
                    multisample,
                    alpha_to_coverage,
                    ..Default::default()
                };
                let alpha = alpha_to_coverage && multisample && mode != SampleMode::Single;
                for discard in [true, false] {
                    let mut jobs = DRAW.encode_with_samples(A, 0x809, mode).unwrap();
                    if discard {
                        jobs.apply_discard();
                    }
                    state.apply(&mut jobs.geometry, DRAW.size, false).unwrap();
                    let expected = match (discard, alpha) {
                        (true, _) => 0x01e1_2200,
                        (false, true) => 0x01e0_2200,
                        (false, false) => 0x2200,
                    };
                    assert_eq!(wd(&jobs.geometry, 528), expected);
                    assert_eq!(wd(&jobs.geometry, 548) >> 17 & 3, u32::from(alpha));
                    state
                        .validate_fragment_properties(&jobs.geometry, mode, discard, false)
                        .unwrap();
                    assert!(
                        state
                            .validate_fragment_properties(&jobs.geometry, mode, !discard, false)
                            .is_err()
                    );
                    assert!(
                        state
                            .validate_fragment_properties(&jobs.geometry, mode, false, true)
                            .is_err()
                    );
                }
                let mut jobs = DRAW.encode_with_samples(A, 0x809, mode).unwrap();
                state.apply(&mut jobs.geometry, DRAW.size, false).unwrap();
                jobs.apply_discard();
                state
                    .validate_fragment_properties(&jobs.geometry, mode, true, false)
                    .unwrap();
                RasterState::apply_depth_restore(&mut jobs.geometry);
                assert_eq!(wd(&jobs.geometry, 528), 0x11e0_2300);
                assert_eq!(
                    state
                        .validate_fragment_properties(&jobs.geometry, mode, false, true)
                        .is_ok(),
                    !alpha
                );
                assert!(
                    state
                        .validate_fragment_properties(&jobs.geometry, mode, true, true)
                        .is_err()
                );
            }
        }
    }
}
