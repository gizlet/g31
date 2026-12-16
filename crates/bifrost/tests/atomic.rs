use g31_bifrost::{
    Dispatch1D, Error,
    atomic::{
        Operation::{self, *},
        Program,
    },
};
#[path = "atomic/decode.rs"]
mod decode;
#[path = "atomic/signed.rs"]
mod signed;
#[path = "atomic/word.rs"]
mod word;

const JOB: u64 = 0x0200_0000;
const CODE: u64 = 0x0300_0000;
const BASE: u64 = 0x0500_0004;
const OPS: [Operation; 10] = [
    Add, Min, Max, SignedMin, SignedMax, And, Or, Xor, Exchange, CompSwap,
];

fn operation(op: Operation, return_values: bool) -> Program {
    Program {
        op,
        step: 0x8000_0007,
        compare: if op == CompSwap { 0x7fff_fffa } else { 0 },
        return_values,
    }
}
fn expected(p: Program, n: u32) -> u32 {
    let v = p.step;
    match p.op {
        Add => n.wrapping_add(v),
        Min => n.min(v),
        Max => n.max(v),
        SignedMin => (n as i32).min(v as i32) as u32,
        SignedMax => (n as i32).max(v as i32) as u32,
        And => n & v,
        Or => n | v,
        Xor => n ^ v,
        Exchange => v,
        CompSwap if n == p.compare => v,
        CompSwap => n,
    }
}

#[test]
fn every_operation_targets_one_shared_word_across_permuted_workgroups() {
    for op in OPS {
        for keep in [false, true] {
            let p = operation(op, keep);
            let code = p.code();
            for (groups, local) in [(1, 1), (5, 3), (37, 19), (13, 64)] {
                let grid = Dispatch1D::new(groups, local).unwrap();
                let j = p.job(JOB, CODE, grid, BASE).unwrap();
                let count = groups * local;
                assert_eq!(
                    p.output_bytes(grid),
                    if keep { 4 + u64::from(count) * 4 } else { 4 }
                );
                assert_eq!(decode::dimensions(&j), (groups, local));
                for start in [0x7fff_fffa, u32::MAX, 1, 0x8000_0111] {
                    let mut value = start;
                    for i in 0..count {
                        // Reverse interleave groups instead of assuming a
                        // particular warp issue order for the returned words.
                        let x = (groups - 1 - i % groups) * local + i / groups;
                        let old = value;
                        let write = decode::invoke(&j, &code, x, &mut value);
                        assert_eq!(value, expected(p, old));
                        assert_eq!(write, keep.then_some((BASE + 4 + 4 * u64::from(x), old)));
                    }
                }
            }
        }
    }
}

#[test]
fn direct_span_rejects_overlap_bad_alignment_and_noncanonical_operands() {
    for op in OPS {
        let p = operation(op, true);
        let grid = Dispatch1D::new(65535, 64).unwrap();
        let last = grid.output_bytes();
        let base = (1 << 32) - last - 4;
        let j = p.job(JOB, CODE, grid, base).unwrap();
        assert_eq!(
            decode::invoke(&j, &p.code(), 65535 * 64 - 1, &mut 19),
            Some((0xffff_fffc, 19))
        );
        assert_eq!(p.job(JOB, CODE, grid, base + 4), Err(Error::InvalidAddress));
        assert_eq!(p.job(JOB, CODE, grid, base - 2), Err(Error::Misaligned));
        assert_eq!(p.job(JOB, CODE, grid, CODE), Err(Error::Overlap));
        assert_eq!(p.job(JOB, CODE, grid, JOB), Err(Error::Overlap));
        let discard = operation(op, false);
        assert!(discard.job(JOB, CODE, grid, 0xffff_fffc).is_ok());
        if op != CompSwap {
            assert_eq!(
                Program { compare: 1, ..p }.job(JOB, CODE, grid, base),
                Err(Error::InvalidUniform)
            );
        }
    }
}

#[test]
fn operands_are_raw_push_words_and_code_is_invariant_under_updates() {
    let grid = Dispatch1D::new(3, 9).unwrap();
    for op in OPS {
        for returns in [false, true] {
            let original = operation(op, returns);
            let code = original.code();
            for step in [0, 1, 0x7f80_0001, 0x8000_0000, u32::MAX] {
                let compare = if op == CompSwap { !step } else { 0 };
                let p = Program {
                    step,
                    compare,
                    ..original
                };
                assert_eq!(p.code(), code);
                let j = p.job(JOB, CODE, grid, BASE).unwrap();
                assert_eq!(&j[328..332], &step.to_le_bytes());
                assert_eq!(&j[332..336], &compare.to_le_bytes());
                for start in [compare, compare ^ 0x8000_0000] {
                    let mut live = start;
                    let result = decode::invoke(&j, &code, 26, &mut live);
                    assert_eq!(live, expected(p, start));
                    assert_eq!(result, returns.then_some((BASE + 108, start)));
                }
            }
        }
    }
}

#[test]
fn old_values_encode_a_permutation_even_when_the_shared_counter_wraps() {
    let p = Program {
        step: 1,
        ..operation(Add, true)
    };
    let grid = Dispatch1D::new(127, 31).unwrap();
    let start = u32::MAX - 1023;
    let mut shared = start;
    let mut lanes = vec![None; 127 * 31];
    let j = p.job(JOB, CODE, grid, BASE).unwrap();
    let code = p.code();
    // 137 is coprime to the invocation count. Every issue gets a
    // distinct index without relying on ascending hardware lane order.
    for i in 0..lanes.len() {
        let lane = i * 137 % lanes.len();
        let (at, old) = decode::invoke(&j, &code, lane as u32, &mut shared).unwrap();
        let index = (at - BASE - 4) / 4;
        assert_eq!(index, lane as u64);
        assert!(
            lanes[index as usize]
                .replace(old.wrapping_sub(start))
                .is_none()
        );
    }
    let mut values = lanes.into_iter().map(Option::unwrap).collect::<Vec<_>>();
    values.sort_unstable();
    assert!(values.into_iter().eq(0..127 * 31));
    assert_eq!(shared, start.wrapping_add(127 * 31));
}

#[test]
fn robust_counter_survives_all_groups_and_each_overflow_store_is_private() {
    use g31_bifrost::atomic::Guarded;
    let groups = 29;
    let local = 7;
    let grid = Dispatch1D::new(groups, local).unwrap();
    for range in [0, 1, 4, 7, 4 + grid.output_bytes(), u64::MAX] {
        assert!(Guarded::new(grid, range).is_err());
    }
    for op in OPS {
        let p = operation(op, true);
        for range in [8, 11, 27, 28, 32, 35, 4 * 64 + 5, grid.output_bytes() + 3] {
            let g = Guarded::new(grid, range).unwrap();
            let (bound, overflow) = (g.output_bytes(), g.sink_bytes());
            assert_eq!(bound, range & !3);
            assert_eq!(bound + overflow, p.output_bytes(grid));
            // Either candidate address may wrap when it should be discarded.
            for (base, sink) in [
                (BASE, 0x1_0000_0000 - overflow),
                (0x1_0000_0000 - bound, 0x0600_0000),
            ] {
                let code = g.code(p).unwrap();
                let job = g.job(p, JOB, CODE, base, sink).unwrap();
                assert_eq!(decode::dimensions(&job), (groups, local));
                let mut v = 0x7fff_fffa;
                for i in 0..groups * local {
                    let x = (groups - 1 - i % groups) * local + i / groups;
                    let at = 4 * u64::from(x + 1);
                    let addr = if at < bound {
                        base + at
                    } else {
                        sink + at - bound
                    };
                    let old = v;
                    assert_eq!(decode::invoke(&job, &code, x, &mut v), Some((addr, old)));
                    assert_eq!(v, expected(p, old));
                }
            }
            for va in [
                0,
                JOB,
                CODE,
                BASE,
                BASE + 4,
                0x0600_0001,
                0x1_0000_0004 - overflow,
            ] {
                assert!(g.job(p, JOB, CODE, BASE, va).is_err());
            }
            assert!(g.code(operation(op, false)).is_err());
        }
    }
}
