//! Execute the emitted Bifrost instructions with an independent decoder.
//! No command parameter is an input to Plan or either job encoder.
#[path = "indirect/atomic.rs"]
mod atomic;
#[path = "atomic/decode.rs"]
mod consumer;
#[path = "polygon/decode.rs"]
mod decode;
#[path = "indirect/records.rs"]
mod records;
#[path = "indirect/special.rs"]
mod special;
#[path = "indirect/word.rs"]
mod word_image;
use g31_bifrost::{
    Dispatch1D, Error, JobHeader,
    indirect::{Addresses, Completion, Job, Plan, Prepared, Record, kernel},
    isa::{self, Alu, PREFETCH_PADDING},
};

const A: Addresses = Addresses {
    helper: 0x0200_0000,
    helper_code: 0x0300_0000,
    arguments: 0x0400_0004,
    consumer: 0x0500_0000,
    consumer_code: 0x0600_0000,
    output: 0x0800_0000,
    sink: 0,
};
const SINK: u64 = 0x4000_0000;

fn word(j: &Job, i: usize) -> u32 {
    u32::from_le_bytes(j[i..i + 4].try_into().unwrap())
}
fn addr(j: &Job, i: usize) -> u64 {
    u64::from_le_bytes(j[i..i + 8].try_into().unwrap())
}

#[test]
fn strict_two_job_grammar_matches_every_address_and_protects_the_dispatch_chain() {
    let p = prepare(Plan::new(17, 4, 4096, false).unwrap());
    let (h, c) = (p.helper(), p.consumer());
    let k = kernel().unwrap();
    assert_eq!(
        (
            k.local(),
            k.input_stride(),
            k.output_stride(),
            k.tls_per_thread()
        ),
        (1, 12, 24, 0)
    );
    assert_eq!(
        (word(h, 16), word(h, 20), addr(h, 24)),
        (0x10909, 0, A.consumer)
    );
    assert_eq!(
        (word(c, 16), word(c, 20), addr(c, 24), addr(c, 32)),
        (0x20101, 1, 0, 0)
    );
    assert!(JobHeader::decode(h).is_err());
    assert!(JobHeader::decode(c).is_err());
    for (j, va, code) in [
        (h, A.helper, A.helper_code),
        (c, A.consumer, A.consumer_code),
    ] {
        assert_eq!(
            (addr(j, 112), addr(j, 120), addr(j, 176), addr(j, 192)),
            (va + 320, va + 192, va + 256, code)
        );
    }
    assert_eq!(
        (addr(h, 320), addr(h, 328), addr(c, 320)),
        (A.consumer + 16, A.arguments, A.output)
    );
    let mut binary = k.code().to_vec();
    for i in 0..binary.len() {
        binary[i] ^= 1;
        assert!(p.validate(h, c, &binary).is_err(), "helper ISA {i}");
        binary[i] ^= 1;
    }
    for i in 0..h.len() {
        let mut bad = *h;
        bad[i] ^= 1;
        assert!(p.validate(&bad, c, &binary).is_err());
        let mut bad = *c;
        bad[i] ^= 1;
        assert!(p.validate(h, &bad, &binary).is_err());
    }
    let (ready, run) = execute(&p, [33, 1, 1]);
    let (_, zero) = execute(&p, [0, 1, 1]);
    assert_eq!(p.completed(&ready, &zero), Ok(Completion::Zero));
    assert_eq!(
        p.completed(&ready, &run),
        Ok(Completion::Executed(Dispatch1D::new(33, 17).unwrap()))
    );
    assert!(JobHeader::decode(&zero).is_err());
    assert!(p.completed(h, &run).is_err());
    assert!(p.completed(&ready, c).is_err());
    assert!(p.completed(&ready, &run[..575]).is_err());
    for i in 0..h.len() {
        let mut bad = ready;
        bad[i] ^= 1;
        assert!(p.completed(&bad, &run).is_err(), "helper writeback {i}");
        let mut bad = zero;
        bad[i] ^= 1;
        assert!(p.completed(&ready, &bad).is_err(), "null writeback {i}");
    }
    for bad in [0, u32::MAX, 1 << 23] {
        let mut changed = run;
        changed[32..36].copy_from_slice(&bad.to_le_bytes());
        assert!(p.completed(&ready, &changed).is_err());
    }
    let mut wrong_shift = run;
    wrong_shift[36] ^= 4;
    assert!(p.completed(&ready, &wrong_shift).is_err());
    let mut over = run;
    let big = Dispatch1D::new(61, 17)
        .unwrap()
        .encode(A.consumer, A.consumer_code, 256, A.output, &[])
        .unwrap();
    over[32..40].copy_from_slice(&big[32..40]);
    assert_eq!(p.completed(&ready, &over), Err(Error::InvalidExtent));
}

#[test]
fn disjoint_suballocations_are_valid_but_no_private_span_may_overlap() {
    for local in [0, 65, u32::MAX] {
        assert!(Plan::new(local, 4, 32, false).is_err());
    }
    for stride in [0, 1, 3, 12, 256, u64::MAX] {
        assert!(Plan::new(4, stride, 32, true).is_err());
    }
    for range in [0, 1 << 32, u64::MAX] {
        assert!(Plan::new(4, 4, range, true).is_err());
    }
    let plan = Plan::new(7, 4, 32, true).unwrap();
    let (direct, code, a) = example(plan);
    assert_eq!(plan.sink_bytes(), 256);
    for arguments in [a.output - 12, a.output + 32, (1 << 32) - 12] {
        let moved = Addresses { arguments, ..a };
        let p = plan.prepare(moved, &direct, &code).unwrap();
        assert_eq!(addr(p.helper(), 328), arguments);
        assert_eq!(
            p.validate(p.helper(), p.consumer(), kernel().unwrap().code())
                .unwrap()
                .addresses,
            moved
        );
    }
    for arguments in [
        a.output - 8,
        a.output + 28,
        a.consumer + 16,
        a.helper + 320,
        a.sink + 252,
        a.consumer_code,
        a.helper_code + 4,
        (1 << 32) - 8,
        a.arguments + 2,
        u64::MAX,
    ] {
        assert!(
            plan.prepare(Addresses { arguments, ..a }, &direct, &code)
                .is_err()
        );
    }
    for wrong in [
        Addresses {
            helper: a.helper + 4,
            ..a
        },
        Addresses {
            helper_code: a.helper_code + 8,
            ..a
        },
        Addresses {
            helper_code: (3 << 24) - 16,
            ..a
        },
        Addresses {
            sink: a.output + 28,
            ..a
        },
        Addresses { sink: 0, ..a },
        Addresses {
            helper: a.consumer,
            ..a
        },
        Addresses {
            output: a.helper_code,
            ..a
        },
        Addresses {
            consumer_code: a.helper_code,
            ..a
        },
        Addresses {
            consumer: a.output,
            ..a
        },
    ] {
        assert!(plan.prepare(wrong, &direct, &code).is_err());
    }
    assert!(Plan::new(7, 4, 32, false).unwrap().guard(SINK).is_err());
    assert!(
        plan.prepare(
            Addresses {
                sink: SINK + 256,
                ..a
            },
            &direct,
            &code
        )
        .is_err()
    );
}

#[test]
fn indexed_template_allows_only_canonical_alu_and_one_verified_store() {
    use Alu::*;
    let ops = [
        (0, GlobalInvocationX),
        (1, Uniform(0)),
        (2, Uniform(61)),
        (3, Add(0, 0)),
        (4, Sub(3, 2)),
        (5, Mul(0, 4)),
        (6, FAdd(1, 2)),
        (7, FSub(2, 1)),
        (8, FMul(6, 7)),
        (9, Reciprocal(8)),
        (8, RoundEven(9)),
        (8, SinTable(8)),
        (8, CosTable(8)),
        (10, Floor(9)),
        (11, ReciprocalSqrt(10)),
        (9, FMin(11, 10)),
        (7, FMax(8, 9)),
        (12, Fma(7, 8, 0)),
    ];
    for robust in [false, true] {
        let plan = Plan::new(3, 4, 4096, robust).unwrap();
        let (job, mut code, a) = indexed(plan, A, &ops, &[17; 62]);
        plan.prepare(a, &job, &code).unwrap();
        let end = ops.len() * 16;
        for i in end..code.len() {
            code[i] ^= 1;
            assert!(
                plan.prepare(a, &job, &code).is_err(),
                "address/store/prefetch byte {i}"
            );
            code[i] ^= 1;
        }
        for wrong in [
            isa::store_and_end(0).unwrap(),
            isa::alu(0, Add(2, 3), false).unwrap(),
            isa::alu(1, GlobalInvocationX, true).unwrap(),
        ] {
            let mut altered = code.clone();
            altered[..16].copy_from_slice(&wrong);
            assert!(plan.prepare(a, &job, &altered).is_err());
        }
        for i in [
            0, 16, 20, 24, 32, 36, 40, 64, 112, 120, 176, 192, 208, 240, 260, 272, 320,
        ] {
            let mut changed = job;
            changed[i] ^= 1;
            assert!(
                plan.prepare(a, &changed, &code).is_err(),
                "direct job byte {i}"
            );
        }
        assert!(plan.prepare(a, &job, &code[..32]).is_err());
    }
}

fn indexed(
    plan: Plan,
    mut a: Addresses,
    ops: &[(u8, Alu)],
    inputs: &[u32],
) -> (Job, Vec<u8>, Addresses) {
    let mut code = vec![];
    for &(r, op) in ops {
        code.extend(isa::alu(r, op, false).unwrap());
    }
    let result = ops.last().unwrap().0;
    if plan.sink_bytes() != 0 {
        a.sink = SINK;
    }
    let guard = plan.guard(a.sink).unwrap();
    match guard {
        Some(g) => code.extend(g.scalar_suffix(result).unwrap()),
        None => code.extend(isa::indexed_store_and_end(result).unwrap().as_flattened()),
    }
    code.extend([0; PREFETCH_PADDING]);
    let job = match guard {
        Some(g) => g.scalar_job(a.consumer, a.consumer_code, a.output, code.len(), inputs),
        None => plan.grid().encode(
            a.consumer,
            a.consumer_code,
            code.len() as u64,
            a.output,
            inputs,
        ),
    }
    .unwrap();
    (job, code, a)
}
fn example(plan: Plan) -> (Job, Vec<u8>, Addresses) {
    indexed(
        plan,
        A,
        &[
            (1, Alu::GlobalInvocationX),
            (3, Alu::Uniform(0)),
            (0, Alu::Add(1, 3)),
        ],
        &[0x12345678],
    )
}
fn prepare(plan: Plan) -> Prepared {
    let (direct, code, a) = example(plan);
    let record = plan.prepare(a, &direct, &code).unwrap();
    let refs = record
        .validate(record.helper(), record.consumer(), kernel().unwrap().code())
        .unwrap();
    assert_eq!(refs.addresses, a);
    assert_eq!(refs.sink_bytes, plan.sink_bytes());
    assert_eq!(refs.sink_refs.is_empty(), plan.sink_bytes() == 0);
    if refs.sink_bytes != 0 {
        assert_eq!(refs.sink_refs, [(0, SINK)]);
    }
    record
}

fn execute(record: &Prepared, cmd: [u32; 3]) -> (Job, Job) {
    let hardware = kernel().unwrap();
    let mut helper = *record.helper();
    let mut consumer = *record.consumer();
    let params: [f32; 22] = std::array::from_fn(|i| f32::from_bits(word(&helper, 336 + 4 * i)));
    let patched = decode::run(hardware, &cmd.map(f32::from_bits), &params);
    assert_eq!(patched.len(), 6);
    for (i, v) in patched.into_iter().enumerate() {
        consumer[16 + 4 * i..20 + 4 * i].copy_from_slice(&v.to_bits().to_le_bytes());
    }
    assert_eq!(&consumer[20..32], &record.consumer()[20..32]);
    // Synthetic positive retirement. The real path must also verify
    // its fences and CPU access before consulting the job headers.
    consumer[0] = 1;
    helper[0] = 1;
    (helper, consumer)
}

fn compare(prepared: &Prepared, local: u32, groups: u32, bytes: u64) {
    let (helper, mut job) = execute(prepared, [groups, 1, 1]);
    let got = prepared.completed(&helper, &job);
    if groups == 0 {
        assert_eq!(got, Ok(Completion::Zero));
        return;
    }
    let expected = Dispatch1D::new(groups, local).unwrap();
    assert_eq!(got, Ok(Completion::Executed(expected)));
    let direct = expected
        .encode(A.consumer, A.consumer_code, bytes, A.output, &[0x12345678])
        .unwrap();
    // Normalize the GPU-written status, job index and dependency only.
    assert_eq!(word(&job, 16), 0x20109);
    assert_eq!(word(&job, 20), 1);
    job[0] = 0;
    job[18] = 1;
    job[20] = 0;
    assert_eq!(job, direct);
}

fn sweep(full: bool) {
    for local in 1..=64 {
        let plan = Plan::new(local, 4, 65535 * 64 * 4, false).unwrap();
        let prepared = prepare(plan);
        let bytes = example(plan).1.len() as u64;
        if full {
            for groups in 0..=65535 {
                compare(&prepared, local, groups, bytes);
            }
        } else {
            for groups in [0, 1, 2, 3, 37, 65535]
                .into_iter()
                .chain((1..16).flat_map(|shift| {
                    let n = 1 << shift;
                    [n - 1, n, n + 1]
                }))
            {
                compare(&prepared, local, groups, bytes);
            }
        }
    }
}

#[test]
fn every_local_shape_and_invocation_shift_boundary_matches_a_direct_job() {
    sweep(false);
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "run cargo test --release -p g31-bifrost --test indirect for the full 4,194,304 grids"
)]
fn all_dispatches_match_the_complete_direct_image() {
    sweep(true);
}

#[test]
fn ordinary_short_binding_keeps_its_empty_template_within_the_real_span() {
    for output in [(1 << 32) - 4, A.consumer - 4, A.consumer_code - 4] {
        for range in [1, 3, 4] {
            for local in [7, 32, 64] {
                let plan = Plan::new(local, 4, range, false).unwrap();
                let (job, code, a) = indexed(
                    plan,
                    Addresses { output, ..A },
                    &[(0, Alu::GlobalInvocationX)],
                    &[],
                );
                let pair = plan.prepare(a, &job, &code).unwrap();
                let refs = pair
                    .validate(pair.helper(), pair.consumer(), kernel().unwrap().code())
                    .unwrap();
                assert_eq!(refs.output_bytes, range);
                assert_eq!(refs.sink_refs, [(0, SINK)]);
                for cmd in [[0, 1, 1], [1, 0, 1], [65535, 1, 0]] {
                    let (h, c) = execute(&pair, cmd);
                    assert_eq!(pair.completed(&h, &c), Ok(Completion::Zero));
                }
                for cmd in [[1, 1, 1], [65535, 1, 1], [65536, 0, 1]] {
                    let (h, c) = execute(&pair, cmd);
                    assert_eq!(pair.completed(&h, &c), Err(Error::InvalidExtent));
                }
            }
        }
    }
}

#[test]
fn robust_only_trims_whole_groups_and_never_hides_an_invalid_command() {
    for local in [1, 3, 7, 32, 33, 63, 64] {
        let group = u64::from(local) * 4;
        for range in [
            1,
            2,
            3,
            4,
            group - 1,
            group,
            group + 1,
            group * 3 + 3,
            group * 65535 - 1,
            group * 65535,
        ] {
            for robust in [false, true] {
                let plan = Plan::new(local, 4, range, robust).unwrap();
                let prepared = prepare(plan);
                for cmd in [
                    [1, 1, 1],
                    [3, 1, 1],
                    [4, 1, 1],
                    [65535, 1, 1],
                    [0, 1, 1],
                    [2, 0, 1],
                    [2, 1, 0],
                    [0, 0, 0],
                    [4, 2, 0],
                    [4, 1, 2],
                    [65536, 1, 1],
                    [65536, 65536, 0],
                    [0, 1, u32::MAX],
                    [u32::MAX, 0, 0],
                    [u32::MAX, 1, 1],
                ] {
                    let (h, c) = execute(&prepared, cmd);
                    let [x, y, z] = cmd;
                    let expected = if x > 65535 || y > 1 || z > 1 {
                        Err(Error::InvalidExtent)
                    } else if cmd.contains(&0) {
                        Ok(Completion::Zero)
                    } else if !robust && group * u64::from(x) > range {
                        Err(Error::InvalidExtent)
                    } else {
                        let active = range.div_ceil(group).min(u64::from(x));
                        Ok(Completion::Executed(
                            Dispatch1D::new(active as u32, local).unwrap(),
                        ))
                    };
                    assert_eq!(
                        prepared.completed(&h, &c),
                        expected,
                        "{cmd:?} local={local},robust={robust},range={range}"
                    );
                    if !matches!(expected, Ok(Completion::Executed(_))) {
                        assert_eq!(word(&c, 16), 0x20103);
                    }
                }
            }
        }
    }
}
