//! Independent v7 field checks. No driver, shader compiler or GPU required.
use g31_bifrost::{
    Color, Depth, Error, Layout, MAX_CLEAR_BYTES, MrtPass, Samples, Surface, Target,
    isa::{self, GraphicsOp::*},
    raster::{BlendMode::*, ColorState, RasterState},
    triangle::*,
};

const A: Addresses = Addresses {
    geometry: 0x02100000,
    fragment: 0x02200000,
    code: 0x02300000,
    heap: 0x02400000,
    target: 0x02600000,
};
const DRAW: Triangle = Triangle {
    size: [16, 16],
    stride: 64,
    points: [[-1., -1.], [1., -1.], [-1., 1.]],
    color: [1, 2, 3, 4],
    clear: g31_bifrost::ClearColor::unorm([0; 4]),
};
fn wd(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
fn addr(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}
fn words(b: &[u8], at: usize) -> [u32; 4] {
    std::array::from_fn(|i| wd(b, at + i * 4))
}
fn plane(i: usize) -> Surface {
    Surface {
        gpu: A.target + 4096 * i as u64,
        bytes: 4096,
        layout: Layout::Linear { pitch: 64 },
    }
}
fn target(i: usize) -> Option<Target> {
    let color = [11, 22, 33, i as u8];
    Some(Target {
        surface: plane(i),
        clear: if i.is_multiple_of(2) {
            Color::Rgba8(color)
        } else {
            Color::Bgra8(color)
        },
        resolve: false,
    })
}
fn linked(i: usize, mode: SampleMode) -> [u8; GEOMETRY_BYTES] {
    let a = Addresses {
        geometry: A.geometry + (i * GEOMETRY_BYTES) as u64,
        ..A
    };
    let code = isa::flat_shaders();
    let stages = Stages {
        code: &code,
        fragment_entry: isa::FRAGMENT_ENTRY,
        vertex_push: &[0; 6],
        fragment_push: if i == 0 { &[0xabcd; 64] } else { &[] },
        varying: false,
    };
    let mut draw = DRAW
        .encode_linked_with_samples(a, 0x809, stages, StoreOrder::Rgba, mode)
        .unwrap();
    draw.bind_clip_streams(a.geometry, 2).unwrap();
    draw.geometry
}

#[test]
fn tile_program_links_preserve_fragment_pushes_and_enable_sample_ids_only_when_needed() {
    use g31_bifrost::blend::{BlendLink, LogicOp};
    for mode in [SampleMode::Single, SampleMode::Layered4] {
        for enable in [false, true] {
            let mut b = linked(0, mode);
            let original = b;
            let state = RasterState {
                blend: Logic(LogicOp::Xor),
                color_mask: 5,
                multisample: enable,
                ..Default::default()
            };
            let mut links = [None; 8];
            assert!(state.apply(&mut b, DRAW.size, false).is_err());
            assert_eq!(b, original);
            let call = BlendLink {
                pc: A.code + 0x300,
                return_pc: 0,
            };
            links[0] = Some(call);
            state
                .apply_linked(&mut b, DRAW.size, false, &links)
                .unwrap();
            assert_eq!(words(&b, 576), [0xa01, 0, 0, call.pc as u32]);
            let per_sample = enable && mode != SampleMode::Single;
            assert_eq!(wd(&b, 544) & (1 << 18) != 0, per_sample);
            assert_eq!(
                wd(&b, 560),
                wd(&original, 560) | (u32::from(per_sample) << 13)
            );
            state.validate_samples(&b, mode).unwrap();
            state.validate_linked(&b, &links).unwrap();
            for (index, mask) in [(546, 4), (561, 32)] {
                let mut invalid = b;
                invalid[index] ^= mask;
                assert!(state.validate_samples(&invalid, mode).is_err());
            }
            let mut colors = [None; 8];
            colors[0] = Some(ColorState {
                blend: state.blend,
                mask: 5,
            });
            colors[2] = Some(ColorState::default());
            colors[7] = Some(ColorState {
                blend: Logic(LogicOp::Invert),
                mask: 8,
            });
            let ret = addr(&b, 512) + 0x28;
            links[0].as_mut().unwrap().return_pc = ret;
            links[7] = Some(BlendLink {
                pc: A.code + 0x600,
                return_pc: 0,
            });
            let mut mrt = original;
            state
                .apply_mrt_linked(&mut mrt, DRAW.size, false, &colors, &links)
                .unwrap();
            state.validate_samples(&mrt, mode).unwrap();
            state.validate_mrt_linked(&mrt, &colors, &links).unwrap();
            assert_eq!(words(&mrt, 576), [0xa01, 0, ret as u32, call.pc as u32]);
            assert_eq!(
                words(&mrt, 576 + 7 * 16),
                [0xa01, 0, 0, (A.code + 0x600) as u32]
            );
            assert_eq!(wd(&mrt, 576 + 2 * 16 + 8) & 3, 1);
            assert_eq!(words(&mrt, 576 + 5 * 16), [0, 0, 3, 0]);
            for offset in [
                576,
                580,
                584,
                588,
                592 + 12,
                576 + 7 * 16 + 8,
                576 + 7 * 16 + 12,
            ] {
                let mut corrupted = mrt;
                corrupted[offset] ^= 32;
                assert!(
                    state
                        .validate_mrt_linked(&corrupted, &colors, &links)
                        .is_err()
                );
            }
        }
    }
}

#[test]
fn illegal_tile_program_relocations_leave_the_linked_record_untouched() {
    use g31_bifrost::blend::{BlendLink, LogicOp};
    let original = linked(0, SampleMode::Single);
    let fs = addr(&original, 512);
    let state = RasterState {
        blend: Logic(LogicOp::Or),
        ..Default::default()
    };
    let pc = A.code + 0x400;
    for (slot, pc, ret) in [
        (0, 0, 0),
        (0, fs, 0),
        (0, pc + 8, 0),
        (0, pc + (1 << 32), 0),
        (0, pc, fs),
        (0, pc, fs + 4),
        (0, pc, pc),
        (0, pc, fs + 16 + (1 << 32)),
        (1, pc, 0),
    ] {
        let mut links = [None; 8];
        links[slot] = Some(BlendLink { pc, return_pc: ret });
        let mut b = original;
        assert!(
            state
                .apply_linked(&mut b, DRAW.size, false, &links)
                .is_err()
        );
        assert_eq!(b, original);
    }
}

#[test]
fn blend_messages_keep_coverage_and_restage_rgba_for_each_slot() {
    let mut ops = vec![];
    for slot in 0..8 {
        for dst in 0..4 {
            ops.push(Push {
                dst,
                word: slot * 4 + dst,
            });
        }
        if slot == 0 {
            ops.push(AlphaTest);
        }
        ops.push(BlendTarget(slot));
    }
    let mut seen = Vec::new();
    let mut coverage = 0;
    for (i, &op) in ops.iter().enumerate() {
        let next = ops.get(i + 1).copied();
        let bits = u128::from_le_bytes(op.encode(next).unwrap());
        let regs = (bits >> 8) & 0x7_ffff_ffff;
        let add = ((bits & 7) << 17) | ((bits >> 66) & 0x1ffff);
        let header = bits >> 83;
        let wait = (header >> 24) & 255;
        let staging = (header >> 18) & 63;
        match (header >> 35) & 31 {
            13 => {
                assert_eq!((add, staging, wait, header >> 40), (0xc8f41, 60, 0xc1, 9));
                assert_eq!(regs & 255, 5);
                assert_eq!((regs >> 8) & 63, 60);
                coverage += 1;
            }
            9 => {
                assert_eq!(coverage, 1);
                assert_eq!((add, staging), (0xca960, 0));
                assert_eq!((regs >> 8) & 63, 48); // link
                assert_eq!((regs >> 20) & 63, 60); // coverage
                seen.push((regs & 255) - 8);
                if next.is_some() {
                    assert_eq!((wait, (header >> 17) & 1, (header >> 11) & 7), (1, 1, 3));
                    if seen.len() == 5 {
                        assert_eq!(bits, 0x0240_0818_c002_a583_80cb_186b_cc30_0c4e);
                    }
                } else {
                    assert_eq!(bits, 0x0240_0000_0002_a583_80cb_186b_cc30_0f4e);
                }
            }
            0 => match next {
                Some(AlphaTest) => assert_eq!((wait, header >> 40), (0x40, 13)),
                Some(BlendTarget(_)) => assert_eq!((wait, header >> 40), (0xc0, 9)),
                _ => assert_eq!(wait, 0),
            },
            _ => panic!("unexpected message"),
        }
    }
    assert_eq!(seen, [0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(BlendTarget(0).encode(None), Blend.encode(None));
    for next in [
        InterpolateClip(1),
        Interpolate,
        Sample2D,
        Move { dst: 0, src: 8 },
    ] {
        AlphaTest.encode(Some(next)).unwrap();
        BlendTarget(1).encode(Some(next)).unwrap();
        assert_eq!(Blend.encode(Some(next)), Err(Error::InvalidJob));
    }
    for slot in [8, 255] {
        assert_eq!(BlendTarget(slot).encode(None), Err(Error::InvalidTarget));
        assert_eq!(
            AlphaTest.encode(Some(BlendTarget(slot))),
            Err(Error::InvalidTarget)
        );
    }
    for next in [AlphaTest, BlendTarget(3), StoreVarying, EmitDepthStencil] {
        assert_eq!(BlendTarget(2).encode(Some(next)), Err(Error::InvalidJob));
    }
}

#[test]
fn full_eight_way_writeback_shares_one_depth_stencil_surface() {
    let colors: [_; 8] = std::array::from_fn(target);
    for (samples, fb, zs, formats) in [
        (Samples::One, 0x0438_0e80, 0x425, [0x8688_8299, 0x860a_8299]),
        (
            Samples::Four,
            0x0438_0a92,
            0x725,
            [0x8688_b299, 0x860a_b299],
        ),
    ] {
        let pass = MrtPass {
            extent: DRAW.size,
            samples,
            colors: &colors,
            depth: Some((plane(8), Depth::D24S8(0.25, 0x5a))),
        };
        let mut b = [0xa5; MAX_CLEAR_BYTES + 16];
        assert_eq!(
            pass.encode_for_tiler(A.fragment, A.geometry + CONTEXT as u64, &mut b),
            Ok(1024)
        );
        assert_eq!(&b[1024..], &[0xa5; 16]);
        assert_eq!(addr(&b, 40), 0x0220005f);
        assert_eq!(addr(&b, 80), 0x02200300);
        assert_eq!(wd(&b, 108), fb);
        assert_eq!(addr(&b, 120), 0x02100440);
        assert_eq!(wd(&b, 112), 0x0025_005a);
        assert_eq!(wd(&b, 116), 0x3e80_0000);
        assert_eq!(wd(&b, 204), zs);
        assert_eq!(addr(&b, 208), 0x02608000);
        for i in 0..8 {
            let rt = 256 + 64 * i;
            assert_eq!(wd(&b, rt), 0x0400_0000 + 512 * i as u32);
            assert_eq!(wd(&b, rt + 4), formats[i % 2]);
            assert_eq!(addr(&b, rt + 32), 0x02600000 + 4096 * i as u64);
            assert_eq!((wd(&b, rt + 40), wd(&b, rt + 44)), (64, 1024));
            assert_eq!(words(&b, rt + 48), [0x0021_160b | (i as u32) << 24; 4]);
        }
    }
}

#[test]
fn sparse_slots_preserve_indices_without_storage_or_fake_pointers() {
    for (samples, fb) in [(Samples::One, 0x0338_1080), (Samples::Four, 0x0338_0c92)] {
        let mut colors = [None; 8];
        for i in [1, 2, 7] {
            colors[i] = target(i);
        }
        if samples == Samples::Four {
            let rt = colors[7].as_mut().unwrap();
            rt.resolve = true;
            rt.surface.bytes = 1024;
        }
        let pass = MrtPass {
            extent: DRAW.size,
            samples,
            colors: &colors,
            depth: None,
        };
        let mut b = [0xa5; 960];
        assert_eq!(pass.encode(A.fragment, &mut b), Ok(960));
        assert_eq!(addr(&b, 40), 0x0220005d);
        assert_eq!(addr(&b, 80), 0x022002c0);
        assert_eq!(wd(&b, 108), fb);
        for i in [0, 3, 4, 5, 6] {
            let rt = 192 + 64 * i;
            assert_eq!(words(&b, rt), [0x0400_0c00, 0x100, 0, 0]);
            assert_eq!(&b[rt + 16..rt + 64], &[0; 48]);
        }
        for (n, i) in [1, 2, 7].into_iter().enumerate() {
            assert_eq!(wd(&b, 192 + 64 * i), 0x0400_0000 + 1024 * n as u32);
        }
        if samples == Samples::Four {
            assert_eq!(wd(&b, 644), 0x860a_9299);
        }
    }
}

#[test]
fn last_slot_cannot_alias_the_last_sample_or_a_control_allocation() {
    let mut slots = [None; 8];
    slots[0] = target(0);
    for (gpu, bytes, err) in [
        (0x02600c00, 4096, Error::Overlap),
        (0x02608c00, 4096, Error::Overlap),
        (0x022003c0, 4096, Error::Overlap),
        (0x02100440, 4096, Error::Overlap),
        (0x02607000, 4095, Error::InvalidAddress),
        (0xffff_f040, 4096, Error::InvalidAddress),
        (0x02607020, 4096, Error::Misaligned),
    ] {
        slots[7] = target(7);
        slots[7].as_mut().unwrap().surface = Surface {
            gpu,
            bytes,
            ..plane(7)
        };
        let mut b = [0x5a; 1024];
        let pass = MrtPass {
            extent: DRAW.size,
            samples: Samples::Four,
            colors: &slots,
            depth: Some((plane(8), Depth::D24S8(1., 0))),
        };
        assert_eq!(
            pass.encode_for_tiler(A.fragment, 0x02100440, &mut b),
            Err(err)
        );
        assert_eq!(b, [0x5a; 1024]);
    }
    for colors in [&[][..], &[None; 8], &[target(0); 9]] {
        let pass = MrtPass {
            extent: DRAW.size,
            samples: Samples::One,
            colors,
            depth: None,
        };
        assert_eq!(pass.encoded_len(), Err(Error::InvalidTarget));
    }
}

#[test]
fn eight_blends_do_not_overwrite_tls_varyings_or_push_banks() {
    let routes = [
        (Replace, 15),
        (SrcAlpha, 1),
        (SrcOver, 2),
        (Premultiplied, 4),
        (Additive, 8),
        (AdditiveAlpha, 12),
        (Replace, 5),
        (SrcAlpha, 15),
    ]
    .map(|(blend, mask)| Some(ColorState { blend, mask }));
    let equations = [
        0xf012_2122,
        0x1050_3503,
        0x20d3_2503,
        0x40d3_2d32,
        0x8093_2932,
        0xc052_3523,
        0x5012_2122,
        0xf050_3503,
    ];
    for mode in [SampleMode::Single, SampleMode::Layered4] {
        let state = RasterState {
            alpha_to_one: true,
            sample_mask: 0x5,
            scissor: Some([1, 2, 3, 4]),
            ..Default::default()
        };
        let mut draws: [_; 2] = std::array::from_fn(|i| linked(i, mode));
        for (i, b) in draws.iter_mut().enumerate() {
            let before = *b;
            state.apply_mrt(b, DRAW.size, true, &routes).unwrap();
            let tls = A.geometry + (i * GEOMETRY_BYTES) as u64 + 896;
            assert_eq!((addr(b, 176), addr(b, 432)), (tls, tls));
            assert_eq!(&b[896..928], &before[640..672]);
            assert_eq!(&b[768..896], &before[768..896]);
            assert_eq!(&b[FS_PUSH..], &before[FS_PUSH..]);
            assert_eq!((wd(b, 728), wd(b, 732)), (0x0002_0001, 0x0005_0003));
            for (n, eq) in equations.into_iter().enumerate() {
                let flags = if mode == SampleMode::Single {
                    0xa00
                } else {
                    0xb00
                };
                let load = u32::from(n != 0);
                assert_eq!(
                    words(b, 576 + 16 * n),
                    [
                        flags + load,
                        eq,
                        (n as u32) << 16 | (0x19 + load),
                        0x010e_d000
                    ]
                );
            }
        }
        chain_draws(A.geometry, &mut draws).unwrap();
        for b in &draws {
            state.validate_samples(b, mode).unwrap();
            state.validate_mrt(b, &routes).unwrap();
            for at in (576..704)
                .step_by(4)
                .chain([112, 120, 176, 368, 376, 432, 900])
            {
                let mut corrupt = *b;
                corrupt[at] ^= 1;
                assert!(
                    state.validate_mrt(&corrupt, &routes).is_err(),
                    "offset {at}"
                );
            }
        }
    }
}

#[test]
fn alpha_to_one_is_independent_of_coverage_and_disabled_targets() {
    assert!(!RasterState::default().alpha_to_one);
    for (mode, multisample, enabled) in [
        (SampleMode::Single, true, false),
        (SampleMode::Layered4, false, false),
        (SampleMode::Layered4, true, true),
        (SampleMode::Resolve4, true, true),
    ] {
        for alpha_to_coverage in [false, true] {
            let state = RasterState {
                multisample,
                alpha_to_coverage,
                alpha_to_one: true,
                ..Default::default()
            };
            let mut b = linked(0, mode);
            state.apply(&mut b, DRAW.size, false).unwrap();
            state.validate_samples(&b, mode).unwrap();
            assert_eq!(wd(&b, 576), if enabled { 0xb00 } else { 0xa00 });
            assert_eq!(
                wd(&b, 548),
                if enabled && alpha_to_coverage {
                    0x20000
                } else {
                    0
                }
            );
            b[577] ^= 1;
            assert_eq!(state.validate_samples(&b, mode), Err(Error::InvalidSamples));
            let mut b = linked(0, mode);
            let routes = [
                None,
                Some(ColorState::default()),
                Some(ColorState {
                    mask: 0,
                    blend: Additive,
                }),
            ];
            state.apply_mrt(&mut b, DRAW.size, false, &routes).unwrap();
            state.validate_samples(&b, mode).unwrap();
            state.validate_mrt(&b, &routes).unwrap();
            assert_eq!(wd(&b, 592), if enabled { 0xb00 } else { 0xa00 });
            for slot in [0, 2, 3, 4, 5, 6, 7] {
                assert_eq!(words(&b, 576 + slot * 16), [0, 0, 3, 0]);
            }
        }
    }
}

#[test]
fn preflight_matches_the_encoder_at_raster_boundaries() {
    let original = linked(0, SampleMode::Layered4);
    let routes = [Some(ColorState::default()); 8];
    let state = RasterState {
        viewport: Some([i32::MIN, i32::MAX, 0, 65536]),
        scissor: Some([i32::MIN, i32::MAX, i32::MAX, 0]),
        depth_range: [1., 0.],
        ..RasterState::depth_restore()
    };
    for (draw, size, zs, expected) in [
        (state, DRAW.size, true, Ok(())),
        (state, DRAW.size, false, Err(Error::InvalidTarget)),
        (state, [0, 16], true, Err(Error::InvalidExtent)),
        (state, [16, 65537], true, Err(Error::InvalidExtent)),
        (
            RasterState {
                scissor: Some([0, 0, -1, 2]),
                ..state
            },
            DRAW.size,
            true,
            Err(Error::InvalidExtent),
        ),
        (
            RasterState {
                depth_range: [f32::INFINITY, 0.],
                ..state
            },
            DRAW.size,
            true,
            Err(Error::InvalidExtent),
        ),
    ] {
        let mut b = original;
        assert_eq!(draw.validate_raster(size, zs), expected);
        assert_eq!(draw.apply_mrt(&mut b, size, zs, &routes), expected);
        if expected.is_err() {
            assert_eq!(b, original);
        } else {
            // A zero-area viewport suppresses both faces, without a wrapped rectangle.
            assert_eq!(b[320] & 0xc0, 0xc0);
        }
    }
}

#[test]
fn reject_unlinked_relocated_or_invalid_blends_before_patching() {
    let state = RasterState::default();
    let valid = Some(ColorState::default());
    let invalid = Some(ColorState {
        mask: 16,
        blend: Replace,
    });
    let original = linked(0, SampleMode::Single);
    for routes in [&[][..], &[valid; 9], &[valid, invalid]] {
        let mut b = original;
        assert_eq!(
            state.apply_mrt(&mut b, DRAW.size, false, routes),
            Err(Error::InvalidTarget)
        );
        assert_eq!(b, original);
    }
    assert_eq!(
        ColorState::default().descriptor(8, true),
        Err(Error::InvalidTarget)
    );
    let reject = |mut b| {
        let before = b;
        assert!(state.apply_mrt(&mut b, DRAW.size, false, &[valid]).is_err());
        assert_eq!(b, before);
    };
    reject(DRAW.encode(A, 0x809).unwrap().geometry);
    for at in [112, 120, 176, 368, 376, 432, 644] {
        let mut b = original;
        b[at] ^= 1;
        reject(b);
    }
    for gpu in [0, A.geometry + 896] {
        let mut b = original;
        b[368..376].copy_from_slice(&gpu.to_le_bytes());
        reject(b);
    }
    let mut b = original;
    state.apply_mrt(&mut b, DRAW.size, false, &[valid]).unwrap();
    reject(b);
}
