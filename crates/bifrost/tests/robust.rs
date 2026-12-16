//! Check the guarded address path against byte ranges independently of
//! hardware register allocation and the production threshold calculation.
use g31_bifrost::{
    COMPUTE_BYTES, Dispatch1D, Error,
    ballot::Operation::{self, Ballot, Packed},
    dot::Shape,
    robust::Plan,
    subgroup,
    visibility::Step::{self, *},
};
use std::collections::{BTreeMap, BTreeSet};
#[path = "robust/decode.rs"]
mod decode;
use decode::{run, word};
const JOB: u64 = 0x0400_0000;
const CODE: u64 = 0x0500_0000;
const SINK: u64 = 0x0800_0000;
const END: u64 = 1 << 32;
const PARAMS: [u32; 3] = [7, 19, 0x8000_000d];

#[derive(Debug, Clone, Copy)]
enum Kind {
    Basic,
    Vote(Operation),
    Dot(Shape),
    Visibility(Step),
}
use Kind::*;
impl Kind {
    fn stride(self) -> u64 {
        match self {
            Basic | Dot(_) => 32,
            Vote(Ballot { .. }) => 128,
            Vote(Packed { .. }) => 64,
            Visibility(_) => 16,
        }
    }
    fn messages(self) -> Vec<(u32, u64)> {
        match self {
            Visibility(Payload) => vec![(6, 0)],
            Visibility(Release) => vec![(7, 4)],
            Visibility(Acquire) => vec![(7, 4), (6, 12)],
            Visibility(Observe) => vec![(5, 0), (6, 8)],
            _ => (0..match self {
                Basic => 5,
                Dot(_) => 6,
                Vote(Ballot { .. }) => 19,
                Vote(Packed { .. }) => 8,
                _ => unreachable!(),
            })
                .map(|n| (6, n * 4))
                .collect(),
        }
    }
    fn build(self, p: Plan, base: u64) -> (Vec<u8>, [u8; COMPUTE_BYTES], Vec<u8>) {
        let (guarded, job, plain) = match self {
            Basic => (
                subgroup::robust_code(p),
                subgroup::robust_job(JOB, CODE, base, p),
                subgroup::code(p.grid()),
            ),
            Dot(shape) => (
                shape.robust_code(p),
                shape.robust_job(JOB, CODE, base, p, &[5; 9][..shape.push_words()]),
                shape.code(),
            ),
            Vote(op) => (
                op.robust_code(p),
                op.robust_job(JOB, CODE, base, p, [3, 0]),
                op.code(),
            ),
            Visibility(s) => (
                s.robust_code(p),
                s.robust_job(JOB, CODE, base, p, PARAMS),
                s.code(),
            ),
        };
        (guarded.unwrap(), job.unwrap(), plain)
    }
}

fn kinds() -> impl Iterator<Item = Kind> {
    [
        Basic,
        Vote(Ballot { xor: 0xabcdef12 }),
        Vote(Packed { xor: [0xff; 5] }),
        Visibility(Payload),
        Visibility(Release),
        Visibility(Acquire),
        Visibility(Observe),
    ]
    .into_iter()
    .chain(
        [8, 16, 32]
            .into_iter()
            .flat_map(|w| (2..=4).map(move |n| Dot(Shape::new(w, n).unwrap()))),
    )
}

// Remove only the inserted address instructions, restoring the preceding
// message announcement. Original ballots, election, arithmetic, waits,
// atomics, STORE order and all other bytes must be unchanged.
fn remove_guards(bin: &[u8]) -> (Vec<u8>, Vec<usize>) {
    let mut out = Vec::new();
    let mut offsets = Vec::new();
    let mut at = 0;
    let mut header = 0;
    while at < bin.len() - 112 {
        let fma = word(bin, at + 4) >> 11 | (word(bin, at + 8) & 3) << 21;
        if fma == 0x319160 {
            offsets.push(at);
            out[header + 15] |= bin[at + 79] & 0xf8;
            at += 96;
        } else {
            header = out.len();
            let n = if bin[at] & 64 == 0 { 32 } else { 16 };
            out.extend_from_slice(&bin[at..at + n]);
            at += n;
        }
    }
    out.extend_from_slice(&bin[at..]);
    (out, offsets)
}

#[test]
fn every_word_boundary_preserves_the_accessible_prefix_at_four_gib() {
    for kind in kinds() {
        let s = kind.stride();
        let fields = kind.messages();
        for local in [1u32, 3, 7, 64] {
            let grid = Dispatch1D::new(65535, local).unwrap();
            let rows = u64::from(local) * 65535;
            let mut ranges = BTreeSet::from([1, 2, 3, 4, 5, s - 1, s, s + 1, rows * s - 1]);
            for &(_, k) in &fields {
                for start in [65, rows - 2] {
                    let end = start * s + k + 4;
                    ranges.extend([end - 1, end, end + 1]);
                }
            }
            for range in ranges {
                let base = END - range.next_multiple_of(4);
                let plan = Plan::new(grid, s, range, SINK).unwrap();
                let (bin, job, plain) = kind.build(plan, base);
                let (stripped, sites) = remove_guards(&bin);
                assert_eq!(stripped, plain);
                let refs = plan.scratch_refs(&bin).unwrap();
                assert_eq!(sites.len(), refs.len());
                assert!((1..=2).contains(&refs.len()));
                for (k, va) in refs {
                    assert_eq!(va, SINK + k);
                    assert!(fields.iter().any(|f| f.1 == k));
                }
                let groups = range.div_ceil(s * u64::from(local)) as u32;
                assert_eq!(plan.original_grid(), grid);
                assert_eq!(plan.grid().dimensions(), (groups, local));
                let shift = word(&job, 36) >> 10 & 63;
                assert_eq!(word(&job, 32), ((groups - 1) << shift) | (local - 1));
                assert_eq!(word(&job, 320), base as u32);
                assert_eq!(word(&job, 324), 0);
                let mut private = BTreeSet::new();
                let active = groups * local;
                for x in (active.saturating_sub(local + 1)..active)
                    .chain((active > local + 1).then_some(0))
                {
                    let trace = run(&bin, &job, x, None);
                    assert_eq!(trace.len(), fields.len());
                    for (&(message, addr), &(expected, k)) in trace.iter().zip(&fields) {
                        assert_eq!(message, expected);
                        let offset = u64::from(x) * s + k;
                        if offset + 4 <= range {
                            assert_eq!(addr, base + offset);
                            assert!(addr + 4 <= END);
                        } else {
                            assert!(private.insert(addr));
                            assert_eq!(addr, SINK + u64::from(x % 64) * s + k);
                            assert!(addr + 4 <= SINK + plan.scratch_bytes());
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn visibility_retains_in_range_atomics_and_independent_destinations() {
    // Four independent scratch regions, as if these JS1 jobs retired in order.
    let grid = Dispatch1D::new(7, 7).unwrap();
    for range in 1u64..=16 * 10 {
        let base = END - range.next_multiple_of(4);
        let mut mem = BTreeMap::new();
        let initial = 0xffff_ffcdu32;
        for x in 0..10u64 {
            if 16 * x + 8 <= range {
                mem.insert(base + 16 * x + 4, initial);
            }
        }
        for (i, step) in [Payload, Release, Acquire, Observe].into_iter().enumerate() {
            let plan = Plan::new(grid, 16, range, SINK + 4096 * i as u64).unwrap();
            let (code, job, _) = Visibility(step).build(plan, base);
            for x in (0..plan.grid().dimensions().0 * 7).rev() {
                run(&code, &job, x, Some(&mut mem));
            }
        }
        let ticket = initial.wrapping_add(PARAMS[2]);
        for x in 0..10u64 {
            let data = (x as u32) * 7 + 19;
            for (k, v) in [(0, data), (4, ticket), (8, data), (12, ticket)] {
                let offset = x * 16 + k;
                assert_eq!(
                    mem.get(&(base + offset)).copied(),
                    (offset + 4 <= range).then_some(v)
                );
            }
        }
    }
}

#[test]
fn control_regions_and_every_literal_are_bound_to_a_specific_job() {
    let grid = Dispatch1D::new(3, 7).unwrap();
    for bad in [0, 32 * 21, 32 * 21 + 1, u64::MAX] {
        assert!(Plan::new(grid, 32, bad, SINK).is_err());
    }
    for bad in [0, 12, 24, 256, u64::MAX] {
        assert_eq!(Plan::new(grid, bad, 1, SINK), Err(Error::InvalidStride));
    }
    for bad in [0, SINK + 2, END - 64 * 32 + 4, u64::MAX - 3] {
        assert!(Plan::new(grid, 32, 1, bad).is_err());
    }
    for k in kinds() {
        let p = Plan::new(grid, k.stride(), k.stride() + 8, SINK).unwrap();
        let (mut code, _, _) = k.build(p, END - 4096);
        let (_, sites) = remove_guards(&code);
        for at in sites {
            // EC0 address, threshold and guard opcode damage.
            for offset in [32 + 1, 48 + 1, 64 + 1, 80 + 1, 64 + 5] {
                code[at + offset] ^= 1;
                assert!(p.scratch_refs(&code).is_err(), "{k:?}, byte {offset}");
                code[at + offset] ^= 1;
            }
        }
        code.pop();
        assert!(p.scratch_refs(&code).is_err());
    }
    let shape = Shape::new(8, 4).unwrap();
    let p = Plan::new(grid, 32, 8, SINK).unwrap();
    let n = shape.robust_code(p).unwrap().len() as u64;
    for bad in [JOB - 4, CODE + n - 4, END - 4] {
        let sink = if bad == END - 4 { SINK } else { bad };
        let plan = Plan::new(grid, 32, 8, sink).unwrap();
        let base = if bad == END - 4 { bad } else { END - 4096 };
        assert!(shape.robust_job(JOB, CODE, base, plan, &[0; 3]).is_err());
    }
    assert!(shape.robust_job(JOB, CODE - n, END - 8, p, &[0; 3]).is_ok());
    assert!(
        shape
            .robust_job(JOB, CODE - n + 16, END - 8, p, &[0; 3])
            .is_err()
    );
    assert!(shape.robust_job(JOB, CODE, SINK - 4, p, &[0; 3]).is_err());
    assert!(shape.robust_job(JOB, CODE, END - 8, p, &[0; 2]).is_err());
    assert!(Release.robust_code(p).is_err());
}
