//! Independent field checks against v7.xml PRIMITIVE, PRIMITIVE_SIZE,
//! DRAW, RENDERER_STATE and the v7 point-size varying layout.
use g31_bifrost::{
    Error,
    isa::{self, GraphicsOp::*},
    raster::{DepthBias, MAX_LINE_WIDTH, MAX_POINT_SIZE, Primitive::*, RasterState},
    triangle::*,
};

const A: Addresses = Addresses {
    geometry: 0x0200_0000,
    fragment: 0x0300_0000,
    code: 0x0400_0000,
    heap: 0x0500_0000,
    target: 0x0600_0000,
};
const DRAW: Triangle = Triangle {
    size: [32, 24],
    stride: 128,
    points: [[-0.5, -0.25], [0.25, 0.75], [1., -1.]],
    color: [0; 4],
    clear: g31_bifrost::ClearColor::unorm([0; 4]),
};
fn linked(code: &[u8], index: usize, mode: SampleMode) -> Jobs<&[u8]> {
    let stages = Stages {
        code,
        fragment_entry: isa::FRAGMENT_ENTRY,
        vertex_push: &[0; 6],
        fragment_push: &[0; 4],
        varying: false,
    };
    let a = Addresses {
        geometry: A.geometry + (index * GEOMETRY_BYTES) as u64,
        ..A
    };
    DRAW.encode_linked_with_samples(a, 0x809, stages, StoreOrder::Rgba, mode)
        .unwrap()
}
fn w(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
fn ptr(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

#[test]
fn invocation_count_size_provoking_vertex_and_line_rasterization() {
    let code = isa::flat_shaders();
    for mode in [
        SampleMode::Single,
        SampleMode::Layered4,
        SampleMode::Resolve4,
    ] {
        for (primitive, n, flags, width) in [
            (Points, 1, 0x1803_0001, 3.5f32),
            (Lines, 2, 0x1803_8002, 5.125),
            (Triangles, 3, 0x1803_0008, 1.),
        ] {
            for first in [false, true] {
                let state = RasterState {
                    primitive,
                    primitive_size: width,
                    first_provoking: first,
                    front_ccw: true,
                    cull_front: true,
                    cull_back: true,
                    ..Default::default()
                };
                let mut b = linked(&code, 0, mode).geometry;
                state.apply(&mut b, DRAW.size, false).unwrap();
                state.validate_primitive(&b, DRAW.size, false).unwrap();
                state.validate_samples(&b, mode).unwrap();
                for offset in [32, 224, 244] {
                    assert_eq!(w(&b, offset), n - 1);
                }
                for offset in [36, 228] {
                    assert_eq!(w(&b, offset), 0x2800_0000);
                }
                assert_eq!(w(&b, 232), flags | (u32::from(first) << 15));
                assert_eq!(ptr(&b, 256), u64::from(width.to_bits()));
                let select = if primitive == Lines && first {
                    0x100
                } else {
                    0
                };
                assert_eq!(
                    w(&b, 320),
                    if primitive == Triangles {
                        0xe3
                    } else {
                        0x23 | select
                    }
                );
                assert_eq!(w(&b, 780), n * 16);
                assert_eq!(w(&b, 812), n * 16);
                let aligned = primitive == Lines && mode == SampleMode::Single;
                assert_eq!(w(&b, 548), u32::from(aligned) << 30);
            }
        }
    }
}

#[test]
fn point_size_is_a_vertex_only_tail_with_or_without_fragment_varyings() {
    let code = isa::flat_shaders();
    for streams in 0..=3 {
        for primitive in [Points, Lines, Triangles] {
            let mut job = linked(&code, 0, SampleMode::Layered4);
            match streams {
                0 => (),
                1 | 2 => job.bind_smooth_streams(A.geometry, streams).unwrap(),
                _ => job.bind_clip_streams(A.geometry, streams).unwrap(),
            }
            job.bind_point_size(A.geometry).unwrap();
            assert!(job.bind_point_size(A.geometry).is_err());
            let mut b = job.geometry;
            let state = RasterState {
                primitive,
                programmable_point_size: primitive == Points,
                position_z: Some([0.; 3]),
                uv: Some([[0.; 2]; 3]),
                colors: Some([[1.; 4]; 3]),
                ..Default::default()
            };
            state.apply(&mut b, DRAW.size, false).unwrap();
            state.validate_primitive(&b, DRAW.size, true).unwrap();
            assert!(state.validate_primitive(&b, DRAW.size, false).is_err());
            let count = primitive.vertices() as u32;
            let slot = streams + 1;
            assert_eq!(w(&b, 460), ((slot as u32 + 1) << 16) | 3);
            assert_eq!(w(&b, 524), (streams as u32) << 16);
            assert_eq!(w(&b, 780), count * 48);
            assert_eq!(ptr(&b, 144), 0x0200_0840);
            assert_eq!(ptr(&b, 400), if streams == 0 { 0 } else { 0x0200_0840 });
            assert_eq!(ptr(&b, 408), if streams == 0 { 0 } else { 0x0200_0350 });
            assert_eq!(ptr(&b, 840 + slot * 8), 0x31c0_0000 | slot as u64);
            let size = 2112 + 16 * slot;
            assert_eq!(ptr(&b, size), 0x0200_0741);
            assert_eq!((w(&b, size + 8), w(&b, size + 12)), (2, count * 2));
            assert_eq!(&b[size + 16..size + 32], &[0; 16]);
            if primitive == Points {
                assert_eq!(w(&b, 232), 0x1803_1001);
                assert_eq!(ptr(&b, 256), 0x0200_0740);
            } else {
                assert_eq!(w(&b, 232) & 0x1800, 0);
                assert_eq!(ptr(&b, 256), 0x3f80_0000);
            }
            for i in 0..streams {
                let at = 2112 + 16 * (i + 1);
                assert_eq!(ptr(&b, at), 0x0200_0781 + 64 * i as u64);
                assert_eq!(ptr(&b, at + 8), 16 | (u64::from(count) * 16) << 32);
            }
        }
    }
}

#[test]
fn point_coordinate_orientation_and_flat_reads_survive_blend_restarts() {
    let code = isa::flat_shaders();
    for flip in [false, true] {
        for lower in [false, true] {
            let s = RasterState {
                primitive: Points,
                flip_y: flip,
                point_coord_lower_left: lower,
                ..Default::default()
            };
            let mut jobs = linked(&code, 0, SampleMode::Single);
            s.apply(&mut jobs.geometry, DRAW.size, false).unwrap();
            s.validate_fragment_properties(&jobs.geometry, SampleMode::Single, false, false)
                .unwrap();
            jobs.apply_discard();
            let b = jobs.geometry;
            s.validate_fragment_properties(&b, SampleMode::Single, true, false)
                .unwrap();
            assert_eq!(w(&b, 528), 0x01e1_2200 | (u32::from(lower == flip) << 27));
            assert_eq!(
                w(&b, VS_PUSH + 8),
                if flip {
                    (-12f32).to_bits()
                } else {
                    12f32.to_bits()
                }
            );
        }
    }
    let next = Some(Move { dst: 0, src: 8 });
    assert_eq!(
        u128::from_le_bytes(PointCoord.encode(next).unwrap()),
        0x0040_0908_c004_a293_80cb_1844_0000_004a
    );
    for (op, expected) in [
        (PointCoord, 0x528a4),
        (InterpolateFlat(0), 0x53b03),
        (InterpolateFlat(1), 0x53b0b),
        (InterpolateFlat(2), 0x53b13),
    ] {
        let prev = u128::from_le_bytes(BlendTarget(1).encode(Some(op)).unwrap());
        assert_eq!(prev >> 123, 1);
        let bits = u128::from_le_bytes(op.encode(next).unwrap());
        assert_eq!(((bits & 7) << 17) | ((bits >> 66) & 0x1ffff), expected);
        assert_eq!((bits >> 101) & 63, 8);
        assert_eq!((bits >> 107) & 255, 1);
        assert_eq!(bits >> 118, 1);
    }
    assert!(InterpolateFlat(31).encode(next).is_ok());
    assert_eq!(InterpolateFlat(32).encode(next), Err(Error::InvalidTarget));
}

#[test]
fn empty_line_and_point_draws_are_rejected_by_depth_clipping_before_zs_update() {
    let code = isa::flat_shaders();
    for primitive in [Points, Lines] {
        for scissor in [
            [0, 0, 0, 2],
            [32, 0, 5, 24],
            [0, -100, 3, 1],
            [i32::MAX, 0, 4, 24],
        ] {
            let mut b = linked(&code, 0, SampleMode::Single).geometry;
            let state = RasterState {
                primitive,
                scissor: Some(scissor),
                depth_range: [1., 0.],
                ..Default::default()
            };
            state.apply(&mut b, DRAW.size, true).unwrap();
            state.validate_primitive(&b, DRAW.size, false).unwrap();
            assert_eq!(w(&b, 320) & 0xc0, 0);
            assert_eq!(ptr(&b, 728), 0);
            assert_eq!((w(&b, VS_PUSH + 16), w(&b, VS_PUSH + 20)), (0, 0x4000_0000));
            assert_eq!((w(&b, 720), w(&b, 724)), (0, 0x3f80_0000));
            assert_eq!(w(&b, 232) & 0x30000, 0x30000);
            assert_eq!(w(&b, 544) & 0x3000_0000, 0x3000_0000);
        }
    }
}

#[test]
fn d24_bias_and_size_addresses_remain_private_in_a_mixed_chain() {
    let code = isa::flat_shaders();
    let draws = [
        RasterState {
            primitive: Points,
            programmable_point_size: true,
            ..Default::default()
        },
        RasterState {
            primitive: Lines,
            primitive_size: MAX_LINE_WIDTH,
            ..Default::default()
        },
        RasterState {
            depth_bias: Some(DepthBias {
                factor: -1.5,
                units: 0.25,
                clamp: -0.125,
            }),
            alpha_to_coverage: true,
            ..Default::default()
        },
        RasterState {
            primitive: Points,
            programmable_point_size: true,
            primitive_size: MAX_POINT_SIZE,
            ..Default::default()
        },
    ];
    let mut records = std::array::from_fn::<_, 4, _>(|i| {
        let mut job = linked(&code, i, SampleMode::Layered4);
        let base = A.geometry + (i * GEOMETRY_BYTES) as u64;
        job.bind_point_size(base).unwrap();
        draws[i]
            .apply_mrt(&mut job.geometry, DRAW.size, true, &[None; 8])
            .unwrap();
        job.geometry
    });
    chain_draws(A.geometry, &mut records).unwrap();
    for (i, b) in records.iter().enumerate() {
        let base = A.geometry + (i * GEOMETRY_BYTES) as u64;
        draws[i].validate_primitive(b, DRAW.size, true).unwrap();
        draws[i].validate_samples(b, SampleMode::Layered4).unwrap();
        draws[i].validate_mrt(b, &[None; 8]).unwrap();
        assert_eq!(ptr(b, 264), A.geometry + 1088);
        assert_eq!(ptr(b, 2128), (base + 1856) | 1);
        if draws[i].primitive == Points {
            assert_eq!(ptr(b, 256), base + 1856);
        }
        if i == 2 {
            assert_eq!(
                (w(b, 532), w(b, 536), w(b, 540)),
                (0x3f00_0000, 0xbfc0_0000, 0xbe00_0000)
            );
            assert_eq!(w(b, 548), 0x3002_0000);
        } else {
            assert_eq!(w(b, 548), 0);
            assert_eq!(ptr(b, 532), 0);
        }
    }
    let b = records[3];
    for at in [
        32,
        36,
        40,
        64,
        68,
        112,
        120,
        144,
        152,
        224,
        228,
        232,
        233,
        236,
        240,
        244,
        248,
        256,
        260,
        320,
        321,
        336,
        462,
        526,
        531,
        532,
        536,
        540,
        551,
        720,
        728,
        732,
        776,
        780,
        840,
        848,
        VS_PUSH + 16,
        2112,
        2120,
        2124,
        2128,
        2136,
        2140,
        2144,
    ] {
        let mut stale = b;
        stale[at] ^= if at == 531 { 8 } else { 1 };
        assert!(
            draws[3]
                .validate_primitive(&stale, DRAW.size, true)
                .is_err(),
            "byte {at}"
        );
    }
}

#[test]
fn only_an_explicit_gs_push_relocation_preserves_primitive_and_mrt_checks() {
    let code = isa::flat_shaders();
    let push = 0x7000_0040u64;
    let mut vertex_push = [0; 10];
    vertex_push[6..].copy_from_slice(&[1., MAX_POINT_SIZE, -32768., 32768.].map(f32::to_bits));
    for primitive in [Points, Lines, Triangles] {
        let state = RasterState {
            primitive,
            programmable_point_size: primitive == Points,
            depth_range: [0.875, 0.125],
            flip_y: true,
            ..Default::default()
        };
        let stages = Stages {
            code: &code,
            fragment_entry: isa::FRAGMENT_ENTRY,
            vertex_push: &vertex_push,
            fragment_push: &[0; 4],
            varying: true,
        };
        let mut job = DRAW
            .encode_linked_with_samples(A, 0x809, stages, StoreOrder::Rgba, SampleMode::Layered4)
            .unwrap();
        job.bind_point_size(A.geometry).unwrap();
        let mut b = job.geometry;
        state
            .apply_mrt(&mut b, DRAW.size, false, &[None; 8])
            .unwrap();
        state.validate_primitive(&b, DRAW.size, true).unwrap();
        state.validate_mrt(&b, &[None; 8]).unwrap();
        let check = |g: &[u8; GEOMETRY_BYTES], va| {
            state.validate_primitive_with_push(g, DRAW.size, true, va)?;
            state.validate_mrt_linked_with_push(g, &[None; 8], &[None; 8], va)
        };
        assert!(check(&b, push).is_err());
        for (bad, error) in [
            (A.geometry, Error::Overlap),
            (A.geometry + VS_PUSH as u64, Error::Overlap),
            (A.geometry + GEOMETRY_BYTES as u64 - 64, Error::Overlap),
            (0, Error::InvalidAddress),
            (push + 32, Error::Misaligned),
            (1 << 32, Error::InvalidAddress),
        ] {
            b[112..120].copy_from_slice(&bad.to_le_bytes());
            assert_eq!(check(&b, bad), Err(error));
        }
        b[112..120].copy_from_slice(&push.to_le_bytes());
        let before = b;
        check(&b, push).unwrap();
        assert_eq!(b, before);
        assert!(state.validate_primitive(&b, DRAW.size, true).is_err());
        assert!(state.validate_mrt(&b, &[None; 8]).is_err());
        assert_eq!(check(&b, push + 64), Err(Error::InvalidAddress));
        for at in [
            32,
            112,
            120,
            368,
            496,
            497,
            576,
            720,
            VS_PUSH + 8,
            VS_PUSH + 20,
            VS_PUSH + 24,
            VS_PUSH + 28,
            VS_PUSH + 32,
            VS_PUSH + 36,
        ] {
            let mut stale = b;
            stale[at] ^= 1;
            assert!(check(&stale, push).is_err(), "accepted stale byte {at}");
        }
    }
}

#[test]
fn invalid_primitive_contracts_never_encode_a_draw() {
    let code = isa::flat_shaders();
    let point = RasterState {
        primitive: Points,
        ..Default::default()
    };
    for width in [f32::NAN, f32::INFINITY, 0., -1., 0.5, 4095.] {
        assert!(
            RasterState {
                primitive_size: width,
                ..point
            }
            .validate_raster(DRAW.size, false)
            .is_err()
        );
    }
    for bias in [
        DepthBias {
            factor: f32::NAN,
            units: 0.,
            clamp: 0.,
        },
        DepthBias {
            factor: 0.,
            units: f32::INFINITY,
            clamp: 0.,
        },
        DepthBias {
            factor: 1.,
            units: f32::MAX,
            clamp: 0.,
        },
        DepthBias {
            factor: 1.,
            units: 1.,
            clamp: f32::NAN,
        },
    ] {
        assert!(
            RasterState {
                depth_bias: Some(bias),
                ..Default::default()
            }
            .validate_raster(DRAW.size, true)
            .is_err()
        );
    }
    let mut job = linked(&code, 0, SampleMode::Single);
    assert!(job.bind_point_size(A.geometry + 64).is_err());
    for state in [
        RasterState {
            primitive: Lines,
            primitive_size: 4096.,
            ..point
        },
        RasterState {
            depth_bias: Some(DepthBias::default()),
            ..point
        },
        RasterState {
            primitive: Lines,
            programmable_point_size: true,
            ..point
        },
        RasterState {
            programmable_point_size: true,
            ..point
        },
    ] {
        assert!(state.apply(&mut job.geometry, DRAW.size, false).is_err());
    }
    let mut fixed = DRAW.encode(A, 0x809).unwrap();
    assert!(fixed.bind_point_size(A.geometry).is_err());
    assert!(point.apply(&mut fixed.geometry, DRAW.size, false).is_err());
}
