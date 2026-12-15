//! Compare decoded v7 clauses and job constants against exact i128 sums.
//! Only the final add in each AccSat operation clamps.
use g31_bifrost::{
    Dispatch1D, Error,
    dot::{STRIDE, Shape},
};

#[path = "dot/decode.rs"]
mod decode;
use decode::{decode, pair, run, word};
const JOB: u64 = 0x0400_0000;
const CODE: u64 = 0x0500_0000;
const BASE: u64 = 0x0800_0004;
const SENTINEL: u32 = 0xbabe_d00d;

// The final AccSat value is poison when any earlier multiply or add
// overflows. Bound both sign subtotals to be independent of add order.
fn check(got: [u32; 8], params: &[u32], width: u32, n: u32, x: u32) {
    let m = params.len() / 2;
    let component = |rhs: bool, i: u32, signed: bool| {
        let at = (i * width / 32) as usize + if rhs { m } else { 0 };
        let raw = params[at] ^ if at == 0 { x } else { 0 };
        let mask = (1i128 << width) - 1;
        let bits = i128::from(raw >> ((i * width) % 32)) & mask;
        if signed && bits >> (width - 1) != 0 {
            bits - mask - 1
        } else {
            bits
        }
    };
    for k in 0..3 {
        let (min, max, acc) = if k == 1 {
            (0, i128::from(u32::MAX), i128::from(params[2 * m]))
        } else {
            (
                i128::from(i32::MIN),
                i128::from(i32::MAX),
                i128::from(params[2 * m] as i32),
            )
        };
        let mut positive = 0;
        let mut negative = 0;
        for i in 0..n {
            let term = component(false, i, k != 1) * component(true, i, k == 0);
            if term >= 0 {
                positive += term;
            } else {
                negative += term;
            }
        }
        let dot = positive + negative;
        assert_eq!(got[k], dot as u32);
        if negative >= min && positive <= max {
            assert_eq!(got[k + 3], (dot + acc).clamp(min, max) as u32);
        } else {
            assert_ne!(width, 8);
        }
    }
    assert_eq!(got[6..], [SENTINEL; 2]);
}

#[test]
fn all_vector_shapes_preserve_signs_packing_and_row_boundaries() {
    let mut rng = 0x97bd_7777_u32;
    let mut random = || {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        rng
    };
    for width in [8u32, 16, 32] {
        for n in 2u32..=4 {
            let shape = Shape::new(width, n).unwrap();
            let grid = Dispatch1D::new(11, 7).unwrap();
            let bin = shape.code();
            let words = (n * width).div_ceil(32) as usize;
            let mut input = vec![0; words * 2 + 1];
            let job = shape.job(JOB, CODE, grid, BASE, &input).unwrap();
            let program = decode(&bin, &job);
            // Large values exercise modular overflow. Small values keep
            // wide products in range for the signed saturation checks.
            for i in 0..1024 {
                for v in &mut input[..words * 2] {
                    *v = match i % 3 {
                        0 => random(),
                        1 => random() & 255,
                        _ => random() | 0xffff_ff00,
                    };
                }
                input[words * 2] = [random(), i32::MIN as u32, i32::MAX as u32, u32::MAX][i % 4];
                let job = shape.job(JOB, CODE, grid, BASE, &input).unwrap();
                for x in [0, 6, 7, 76] {
                    check(run(&program, &job, x), &input, width, n, x);
                }
            }
        }
    }
}

#[test]
fn packed_byte_extremes_and_final_saturation_are_independent() {
    let shape = Shape::new(8, 4).unwrap();
    let grid = Dispatch1D::new(1, 1).unwrap();
    let record = |values: &[u32]| shape.job(JOB, CODE, grid, BASE, values).unwrap();
    let program = decode(&shape.code(), &record(&[0; 3]));
    let hi = i32::MAX as u32;
    let lo = i32::MIN as u32;
    for (a, b, c, expected) in [
        (
            0x80808080,
            0x80808080,
            hi,
            [65536, 65536, (-65536i32) as u32, hi, hi + 65536, hi - 65536],
        ),
        (
            0xffff_ffff,
            0xffff_ffff,
            u32::MAX,
            [4, 260100, (-1020i32) as u32, 3, u32::MAX, (-1021i32) as u32],
        ),
        (
            0x80808080,
            0x7f7f7f7f,
            lo,
            [
                (-65024i32) as u32,
                65024,
                (-65024i32) as u32,
                lo,
                lo + 65024,
                lo,
            ],
        ),
        // Adding the accumulator before reducing components would clip
        // the positive first term and change the signed result.
        (0xff01, 0x0101, hi, [0, 256, 0, hi, hi + 256, hi]),
    ] {
        let out = run(&program, &record(&[a, b, c]), 0);
        assert_eq!(out[..6], expected);
        assert_eq!(out[6..], [SENTINEL; 2]);
    }
    // Every possible byte pair, distributed over four component positions.
    for a in 0u32..=255 {
        for b in 0u32..=255 {
            let shift = 8 * ((a + b) % 4);
            let input = [
                a << shift,
                b << shift,
                [0, hi, lo, u32::MAX][((a ^ b) >> 6) as usize],
            ];
            check(run(&program, &record(&input), 0), &input, 8, 4, 0);
        }
    }
}

#[test]
fn instruction_vectors_match_v7_disassembly() {
    let bytes = Shape::new(8, 4).unwrap().code();
    // S8_TO_S32, U8_TO_U32, IMUL.i32, three saturating additions.
    for (at, expected) in [
        (8, 0x00000008c0076593805a004811c70049u128),
        (9, 0x00000008c0076593805a404812080049),
        (12, 0x00000008c00765939e06449271040049),
        (51, 0x30000008c0071c0780cb1e8832cb004d),
        (54, 0x30000008c0071e0780cb1e8a32cb004d),
        (57, 0x30000008c0071c0780cb1e8c32cb004d),
    ] {
        assert_eq!(bytes[at * 16..at * 16 + 16], expected.to_le_bytes());
    }
}

#[test]
fn every_fau_word_guard_and_prefetch_byte_must_fit() {
    assert_eq!(STRIDE, 32);
    for (width, n, words, len) in [
        (8, 2, 3, 736),
        (8, 3, 3, 896),
        (8, 4, 3, 1056),
        (16, 2, 3, 736),
        (16, 3, 5, 928),
        (16, 4, 5, 1088),
        (32, 2, 5, 640),
        (32, 3, 7, 768),
        (32, 4, 9, 896),
    ] {
        let shape = Shape::new(width, n).unwrap();
        assert_eq!(
            (shape.width(), shape.components(), shape.push_words()),
            (width, n, words)
        );
        let bin = shape.code();
        assert_eq!(bin.len() as u64, len);
        let input: Vec<_> = (1..=words as u32).collect();
        let grid = Dispatch1D::new(65535, 64).unwrap();
        let end = 1u64 << 32;
        let base = end - 65535 * 64 * 32;
        let record = shape.job(JOB, CODE - len, grid, base, &input).unwrap();
        assert_eq!(pair(&record, 320), base);
        assert_eq!(word(&record, 208), 0x2000);
        assert_eq!(word(&record, 240), 0x1000 | ((words as u32 / 2 + 2) << 15));
        for (i, &v) in input.iter().enumerate() {
            assert_eq!(word(&record, 328 + i * 4), v);
        }
        assert!(record[328 + 4 * words..].iter().all(|&v| v == 0));
        let x = 65535 * 64 - 1;
        check(run(&decode(&bin, &record), &record, x), &input, width, n, x);
        for count in [0, words - 1, words + 1, 63] {
            assert_eq!(
                shape.job(JOB, CODE, grid, base, &vec![0; count]),
                Err(Error::InvalidUniform)
            );
        }
        assert_eq!(
            shape.job(JOB, CODE - len + 16, grid, base, &input),
            Err(Error::InvalidAddress)
        );
        assert_eq!(
            shape.job(JOB, CODE, grid, base + 4, &input),
            Err(Error::InvalidAddress)
        );
        let one = Dispatch1D::new(1, 1).unwrap();
        for at in [JOB - 28, JOB + 572, CODE - 28, CODE + len - 4] {
            assert_eq!(shape.job(JOB, CODE, one, at, &input), Err(Error::Overlap));
        }
        assert_eq!(
            shape.job(JOB, CODE, one, BASE + 2, &input),
            Err(Error::Misaligned)
        );
    }
    for (w, n) in [
        (0, 2),
        (1, 4),
        (4, 2),
        (24, 3),
        (64, 2),
        (8, 1),
        (16, 5),
        (32, u32::MAX),
    ] {
        assert_eq!(Shape::new(w, n), Err(Error::InvalidExtent));
    }
}
