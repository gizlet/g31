//! Real compute bytecode checked independently of the builder's SSA.
#[path = "polygon/counter.rs"]
mod counter;
#[path = "polygon/decode.rs"]
mod decode;
#[path = "polygon/gather.rs"]
mod gather;
#[path = "polygon/grouped.rs"]
mod grouped;
use g31_bifrost::{
    Error,
    polygon::{Builder, Launch},
};

#[test]
fn non_power_of_two_local_ids_select_distinct_rows_and_keep_vector_lanes() {
    for n in [1, 3, 9, 17, 64] {
        let b = Builder::new(32, 32, n).unwrap();
        let p = b.load4(16);
        let id = b.local_x();
        let src = b.load(4);
        let zero = b.literal(0.);
        let gain = b.uniform(0);
        b.store4(0, [b.group_x(), id, b.global_x(), src]);
        b.store4(
            16,
            [
                b.gt(id, zero, p[0], p[1]),
                b.ge(p[1], src, p[2], p[3]),
                b.eq(id, gain, b.rcp(gain), b.max(src, p[2])),
                b.fma(p[3], b.min(gain, p[2]), b.sub(p[0], p[1])),
            ],
        );
        let k = b.finish().unwrap();
        let input: Vec<_> = (0..32).map(|n| n as f32).collect();
        let out = decode::run(&k, &input, &[2.]);
        for (global, row) in out.as_chunks::<8>().0.iter().enumerate() {
            let group = global as u32 / n;
            let lane = global as u32 % n;
            let start = (8 * group) as f32;
            assert_eq!(
                *row,
                [
                    group as f32,
                    lane as f32,
                    global as f32,
                    start + 1.,
                    start + if lane == 0 { 5. } else { 4. },
                    start + 6.,
                    if lane == 2 { 0.5 } else { start + 6. },
                    (start + 7.) * 2. - 1.
                ]
            );
        }
    }
}

#[test]
fn simultaneous_live_values_spill_and_reload_private_to_each_lane() {
    let b = Builder::new(4, 4, 17).unwrap();
    let x = b.add(b.load(0), b.global_x());
    let mut regs = Vec::new();
    for i in 1..=180 {
        regs.push(b.mul(x, b.literal(i as f32)));
    }
    let sum = regs.into_iter().reduce(|a, v| b.add(a, v)).unwrap();
    b.store(0, sum);
    let k = b.finish().unwrap();
    assert!(k.tls_per_thread() >= 4 * 120);
    let launch = Launch {
        job: 0x0200_0000,
        code: 0x0300_0000,
        input: 0x0400_0000,
        output: 0x0500_0000,
        tls: 0x0600_0000,
        groups: 3,
        uniforms: &[],
        shader_present: 0b101,
        threads_per_core: 256,
    };
    let image = k.encode(launch).unwrap();
    let size = k.tls_per_thread().next_power_of_two();
    assert_eq!(k.scratch(0b101, 256).unwrap().sizes(), [3 * 256 * size, 0]);
    assert_eq!(word(&image, 256), size.ilog2() - 4);
    assert_eq!(word(&image, 260), 31);
    assert_eq!(word(&image, 264), 0x0600_0000);
    for tls in [
        0,
        launch.code,
        launch.job,
        launch.input,
        launch.output,
        launch.tls + 4,
        0xffff_f000,
    ] {
        assert!(k.encode(Launch { tls, ..launch }).is_err());
    }
    let out = decode::run(&k, &[1., 2., 3.], &[]);
    for (i, v) in out.iter().enumerate() {
        assert_eq!(*v, (i + 1 + i / 17) as f32 * 16290.);
    }
}

fn word(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

#[test]
fn csel_can_consume_an_inline_value_in_each_position_or_four_distinct_registers() {
    let b = Builder::new(16, 32, 1).unwrap();
    let [x, y, z, w] = b.load4(0);
    let c = b.literal(2.25);
    let zero = b.literal(0.);
    b.store4(
        0,
        [
            b.gt(c, y, z, w),
            b.ge(x, c, z, w),
            b.eq(x, y, c, w),
            b.gt(x, y, z, c),
        ],
    );
    b.store4(
        16,
        [
            b.gt(x, y, z, w),
            b.eq(zero, x, z, w),
            b.ge(x, y, z, zero),
            b.ge(x, y, zero, w),
        ],
    );
    let k = b.finish().unwrap();
    let out = decode::run(&k, &[0., 0., 8., 9., 3., 1., -2., 4., 1., 3., 7., 6.], &[]);
    assert_eq!(
        out,
        [
            8., 9., 2.25, 2.25, 9., 8., 8., 0., -2., -2., 4., -2., -2., 4., -2., 0., 6., 6., 6.,
            2.25, 6., 6., 0., 6.,
        ]
    );
}

#[test]
fn stride_uniform_and_store_mistakes_do_not_publish_a_kernel() {
    assert!(Builder::new(3, 4, 1).is_err());
    assert!(Builder::new(4, 4, 0).is_err());
    for i in 0..7 {
        let b = Builder::new(16, 16, 1).unwrap();
        let other = Builder::new(4, 4, 1).unwrap();
        match i {
            0 => b.store(0, b.literal(f32::NAN)),
            1 => b.store(0, b.load(16)),
            2 => b.store(0, b.load(u32::MAX - 3)),
            3 => b.store(0, b.uniform(60)),
            4 => b.store(0, other.literal(0.)),
            5 => b.store(4, b.load(0)),
            _ => b.store4(4, b.load4(0)),
        }
        b.store4(0, b.load4(0));
        assert!(b.finish().is_err());
    }
    let b = Builder::new(4, 8, 9).unwrap();
    b.store(4, b.local_x());
    assert_eq!(b.finish().unwrap_err(), Error::InvalidTarget);
}

#[test]
fn launch_requires_exact_grid_parameters_and_nonoverlapping_addresses() {
    let b = Builder::new(16, 16, 9).unwrap();
    let p = b.load4(0);
    b.store4(0, [p[0], p[1], p[2], b.uniform(59)]);
    let k = b.finish().unwrap();
    let launch = Launch {
        job: 0x0200_0000,
        code: 0x0300_0000,
        input: 0x0400_0000,
        output: 0x0500_0000,
        tls: 0,
        groups: 8,
        uniforms: &[1.; 60],
        shader_present: 1,
        threads_per_core: 256,
    };
    let image = k.encode(launch).unwrap();
    k.validate(launch, &image).unwrap();
    for (offset, expected) in [
        (16, 0x10109),
        (32, 0x78),
        (36, 0x41c7_1084),
        (40, 0x1800_0000),
        (112, 0x0200_0140),
        (120, 0x0200_00c0),
        (176, 0x0200_0100),
        (192, 0x0300_0000),
        (208, 0),
        (240, 0x0010_1280),
        (256, 0),
        (260, 31),
        (264, 0),
        (320, 0x0500_0000),
        (328, 0x0400_0000),
        (336, 0x3f80_0000),
        (572, 0x3f80_0000),
    ] {
        assert_eq!(word(&image, offset), expected, "word {offset}");
    }
    for i in 0..image.len() {
        let mut corrupt = image;
        corrupt[i] ^= 1;
        assert!(k.validate(launch, &corrupt).is_err());
    }
    for bad in [
        Launch {
            groups: 0,
            ..launch
        },
        Launch {
            groups: 65536,
            ..launch
        },
        Launch {
            input: launch.output - 112,
            ..launch
        },
        Launch {
            input: launch.job + 512,
            ..launch
        },
        Launch {
            output: launch.code,
            ..launch
        },
        Launch {
            output: 0xffff_fff0,
            ..launch
        },
        Launch {
            input: launch.input + 4,
            ..launch
        },
        Launch {
            output: launch.output + 4,
            ..launch
        },
        Launch {
            code: launch.code - 16,
            ..launch
        },
        Launch {
            uniforms: &[1.; 59],
            ..launch
        },
        Launch {
            uniforms: &[f32::INFINITY; 60],
            ..launch
        },
        Launch {
            tls: 0x0600_0000,
            ..launch
        },
    ] {
        assert!(k.encode(bad).is_err(), "{bad:?}");
    }
}
