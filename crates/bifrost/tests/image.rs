use g31_bifrost::{
    COMPUTE_BYTES, Error,
    image::{
        Addresses, Expr::*, Grid, Kernel, MAX_INPUT_WORDS, OUTPUT_OFFSET, SCRATCH_OFFSET, Target,
    },
};
#[path = "image/decode.rs"]
mod decode;
#[path = "image/indirect.rs"]
mod indirect;
#[path = "image/load.rs"]
mod load;
#[path = "image/patch.rs"]
mod patch;
use decode::{dimensions, invoke, ptr, word};
use std::collections::BTreeSet;
const JOB: u64 = 0x0200_0000;
const CODE: u64 = 0x0300_0000;
const PIXELS: u64 = 0x0800_0040;
const SINK: u64 = 0x0a00_0000;
fn target(size: [u32; 2]) -> Target {
    let stride = (size[0] * 4).next_multiple_of(64);
    Target {
        gpu: PIXELS,
        bytes: u64::from(stride * size[1]),
        size,
        stride,
    }
}
fn addresses(grid: Grid, size: [u32; 2]) -> Addresses {
    Addresses {
        job: JOB,
        code: CODE,
        scratch: (grid.scratch_bytes(size).unwrap() != 0).then_some(SINK),
    }
}
fn gradient() -> Kernel {
    Kernel::new(
        &[
            X,
            Y,
            Literal(0.0625f32.to_bits()),
            Literal(0.125f32.to_bits()),
            Literal(0.25f32.to_bits()),
            Literal(1f32.to_bits()),
            Mul(0, 2),
            Mul(1, 3),
        ],
        [6, 7, 4, 5],
    )
    .unwrap()
}
fn expected(x: u32, y: u32) -> [u8; 4] {
    // The dyadic reference gradient has no rounding ties at even floors.
    [
        ((255 * x.min(16) + 8) / 16) as u8,
        ((255 * y.min(8) + 4) / 8) as u8,
        64,
        255,
    ]
}
fn render(groups: [u32; 2], local: [u32; 2], size: [u32; 2]) {
    let grid = Grid::new(groups, local).unwrap();
    let output = target(size);
    let k = gradient();
    let p = k.prepare(grid, output, addresses(grid, size), &[]).unwrap();
    let job = p.job();
    let (g, l) = dimensions(job);
    assert_eq!((g, l), (groups, local));
    assert_eq!(ptr(job, 112), JOB + 320);
    assert_eq!(ptr(job, 120), JOB + 192);
    assert_eq!(ptr(job, 176), JOB + 256);
    assert_eq!(ptr(job, 192), CODE);
    assert_eq!(ptr(job, OUTPUT_OFFSET), PIXELS);
    assert_eq!(p.refs().output.va, PIXELS);
    let [w, h] = [g[0] * l[0], g[1] * l[1]];
    let [cw, ch] = [w.min(size[0]), h.min(size[1])];
    let extra = u64::from(w * h - cw * ch) * 4;
    assert_eq!(grid.scratch_bytes(size).unwrap(), extra);
    assert_eq!(p.refs().scratch.map_or(0, |s| s.bytes), extra);
    assert_eq!(ptr(job, SCRATCH_OFFSET), if extra == 0 { 0 } else { SINK });
    assert_eq!(
        p.refs().output.bytes,
        u64::from((ch - 1) * output.stride + cw * 4)
    );
    p.validate(job, k.code()).unwrap();
    let mut touched = BTreeSet::new();
    let mut frame = vec![0xa5; output.bytes as usize + 128];
    let mut want = frame.clone();
    // Decode all physical lanes of each group. X and Y are not obtained
    // by dividing a padded one-dimensional linear invocation ID.
    for gy in 0..g[1] {
        for gx in 0..g[0] {
            for ly in 0..l[1] {
                for lx in 0..l[0] {
                    let (x, y) = (gx * l[0] + lx, gy * l[1] + ly);
                    let (va, rgba) = invoke(job, p.code(), x, y);
                    assert_eq!(rgba, expected(x, y));
                    assert!(touched.insert(va), "duplicate word {va:#x} at {x},{y}");
                    if x < size[0] && y < size[1] {
                        let offset = u64::from(y * output.stride + x * 4);
                        assert_eq!(va, PIXELS + offset);
                        let at = (va - PIXELS) as usize + 64;
                        frame[at..at + 4].copy_from_slice(&rgba);
                    } else {
                        assert!((SINK..SINK + extra).contains(&va) && va.is_multiple_of(4));
                    }
                }
            }
        }
    }
    assert_eq!(touched.len(), (w * h) as usize);
    for n in 0..extra / 4 {
        assert!(touched.contains(&(SINK + n * 4)));
    }
    for y in 0..ch {
        for x in 0..cw {
            let at = 64 + (y * output.stride + 4 * x) as usize;
            want[at..at + 4].copy_from_slice(&expected(x, y));
        }
    }
    assert_eq!(frame, want, "border/pitch bytes must remain untouched");
}

#[test]
fn exact_gradient_and_private_edge_words_for_every_global_xy() {
    for [x, y] in [
        [13u32, 7],
        [6, 3],
        [3, 1],
        [4, 2],
        [1, 1],
        [48, 48],
        [12, 3],
        [5, 4],
    ] {
        render([x.div_ceil(4), y.div_ceil(2)], [4, 2], [x, y]);
    }
    render([3, 4], [3, 5], [7, 17]);
    render([5, 3], [1, 1], [8, 5]);
    render([7, 1], [8, 8], [23, 11]);
    render([2, 4], [4, 2], [3, 2]);
    render([1, 3], [1, 64], [1, 31]);
    render([5, 1], [64, 1], [1, 3]);
    let grid = Grid::new([4, 4], [4, 2]).unwrap();
    let p = gradient()
        .prepare(grid, target([13, 7]), addresses(grid, [13, 7]), &[])
        .unwrap();
    assert_eq!(word(p.job(), 32), 127);
    assert_eq!(word(p.job(), 36), 0x31c50c62);
    assert_eq!(word(p.job(), 40), 6 << 26);
    assert_eq!(
        invoke(p.job(), p.code(), 8, 4),
        (PIXELS + 4 * 64 + 32, [128, 128, 64, 255])
    );
}

#[test]
fn uniform_changes_do_not_recompile_and_no_clamping_is_done_on_the_host() {
    let k = Kernel::new(
        &[
            X,
            Y,
            Uniform(0),
            Uniform(1),
            Uniform(2),
            Uniform(3),
            Fma(0, 2, 3),
            Sub(4, 1),
            Add(3, 5),
        ],
        [6, 7, 8, 5],
    )
    .unwrap();
    assert_eq!(k.input_words(), 4);
    let grid = Grid::new([2, 3], [3, 2]).unwrap();
    let a = addresses(grid, [6, 6]);
    for values in [
        [0.125f32, 0.25, 1.75, 0.5],
        [-1., 2., -3., 1.5],
        [0., 0., 0., 0.],
    ] {
        let p = k
            .prepare(grid, target([6, 6]), a, &values.map(f32::to_bits))
            .unwrap();
        assert_eq!(p.code(), k.code());
        for y in 0..6 {
            for x in 0..6 {
                let want = [
                    (x as f32).mul_add(values[0], values[1]),
                    values[2] - y as f32,
                    values[1] + values[3],
                    values[3],
                ]
                .map(|v| (v.clamp(0., 1.) * 255.).round_ties_even() as u8);
                assert_eq!(
                    invoke(p.job(), p.code(), x, y),
                    (PIXELS + 64 * y as u64 + 4 * x as u64, want)
                );
            }
        }
    }
    assert!(k.prepare(grid, target([6, 6]), a, &[]).is_err());
    assert!(k.prepare(grid, target([6, 6]), a, &[0; 5]).is_err());
}

#[test]
fn counts_address_ranges_and_discarded_overflow_candidates() {
    for (groups, local) in [
        ([0, 1], [1, 1]),
        ([1, 0], [1, 1]),
        ([65536, 1], [1, 1]),
        ([1, 65536], [1, 1]),
        ([1, 1], [0, 1]),
        ([1, 1], [1, 65]),
        ([1, 1], [9, 8]),
        ([65535, 65535], [1, 2]),
    ] {
        assert_eq!(Grid::new(groups, local), Err(Error::InvalidExtent));
    }
    let huge = Grid::new([65535; 2], [1; 2]).unwrap();
    assert!(huge.scratch_bytes([4096; 2]).is_err());
    let g = Grid::new([1, 65535], [1, 64]).unwrap();
    let out = Target {
        stride: 16384,
        bytes: 16384 * 4,
        ..target([1, 4])
    };
    let p = gradient()
        .prepare(g, out, addresses(g, out.size), &[])
        .unwrap();
    let y = 65535 * 64 - 1;
    let (va, rgba) = invoke(p.job(), p.code(), 0, y);
    assert_eq!(va, SINK + 4 * u64::from(y - 4));
    assert_eq!(rgba, [0, 255, 64, 255]);
    let grid = Grid::new([4; 2], [4, 2]).unwrap();
    let dst = target([13, 7]);
    let a = addresses(grid, dst.size);
    let k = gradient();
    for bad in [
        Target {
            gpu: PIXELS + 1,
            ..dst
        },
        Target { gpu: JOB, ..dst },
        Target { gpu: CODE, ..dst },
        Target { gpu: SINK, ..dst },
        Target { bytes: 435, ..dst },
        Target { stride: 50, ..dst },
        Target {
            size: [0, 1],
            ..dst
        },
        Target {
            size: [4097, 1],
            ..dst
        },
        Target {
            gpu: 0xffff_fffc,
            ..dst
        },
    ] {
        assert!(k.prepare(grid, bad, a, &[]).is_err());
    }
    for bad in [
        Addresses { scratch: None, ..a },
        Addresses {
            scratch: Some(JOB),
            ..a
        },
        Addresses {
            scratch: Some(CODE),
            ..a
        },
        Addresses {
            scratch: Some(PIXELS),
            ..a
        },
        Addresses {
            scratch: Some(SINK + 1),
            ..a
        },
        Addresses {
            scratch: Some(0xffff_fffc),
            ..a
        },
        Addresses {
            code: 0x03ff_fff0,
            ..a
        },
    ] {
        assert!(k.prepare(grid, dst, bad, &[]).is_err());
    }
    assert!(k.prepare(grid, target([16, 8]), a, &[]).is_err());
}

#[test]
fn every_mutable_descriptor_and_program_byte_must_match_the_prepared_image() {
    let grid = Grid::new([4, 4], [4, 2]).unwrap();
    let k = gradient();
    let p = k
        .prepare(grid, target([13, 7]), addresses(grid, [13, 7]), &[])
        .unwrap();
    for i in 0..COMPUTE_BYTES {
        let mut bad = *p.job();
        bad[i] ^= 1;
        assert_eq!(p.validate(&bad, k.code()), Err(Error::InvalidJob));
    }
    let mut changed = k.code().to_vec();
    for i in 0..changed.len() {
        changed[i] ^= 1;
        assert_eq!(p.validate(p.job(), &changed), Err(Error::InvalidJob));
        changed[i] ^= 1;
    }
    assert!(p.validate(&p.job()[..575], k.code()).is_err());
    assert!(
        p.validate(p.job(), &k.code()[..k.code().len() - 1])
            .is_err()
    );
}

#[test]
fn illegal_ssa_references_and_uniform_limits_are_rejected() {
    assert!(Kernel::new(&[], [0; 4]).is_err());
    assert!(Kernel::new(&[X, Add(1, 0)], [0; 4]).is_err());
    assert!(Kernel::new(&[Uniform(MAX_INPUT_WORDS as u8)], [0; 4]).is_err());
    assert!(Kernel::new(&[X], [0, 0, 0, 1]).is_err());
    assert!(
        Kernel::new(
            &[Uniform(47), Literal(0.25f32.to_bits()), Mul(0, 1)],
            [2; 4]
        )
        .is_err()
    );
    let k = Kernel::new(&[Uniform(47)], [0; 4]).unwrap();
    let mut values = [0; 48];
    values[47] = 0.5f32.to_bits();
    let grid = Grid::new([1; 2], [1; 2]).unwrap();
    let p = k
        .prepare(grid, target([1; 2]), addresses(grid, [1; 2]), &values)
        .unwrap();
    assert_eq!(word(p.job(), 240) >> 15, 32);
    assert_eq!(invoke(p.job(), p.code(), 0, 0), (PIXELS, [128; 4]));
}
