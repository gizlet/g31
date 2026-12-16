//! Exercise the actual 1D patcher followed by the consumer decoder.
use super::*;
use g31_bifrost::atomic::{
    Operation::{self, *},
    Program,
};

const OPS: [Operation; 10] = [
    Add, Min, Max, SignedMin, SignedMax, And, Or, Xor, Exchange, CompSwap,
];

fn program(op: Operation, return_values: bool) -> Program {
    Program {
        op,
        return_values,
        step: 0x8000_00a5,
        compare: if op == CompSwap { 0x1020_3040 } else { 0 },
    }
}
fn check(p: &Prepared, command: [u32; 3], result: Result<Completion, Error>) {
    let (h, c) = execute(p, command);
    assert_eq!(p.completed(&h, &c), result);
    if !matches!(result, Ok(Completion::Executed(_))) {
        assert_eq!(word(&c, 16), 0x20103);
        assert_eq!(word(&c, 36), 0);
        assert_eq!(word(&c, 32), if result.is_err() { 1 << 23 } else { 0 });
    }
}
fn span(p: &Prepared) -> u64 {
    let refs = p
        .validate(p.helper(), p.consumer(), kernel().unwrap().code())
        .unwrap();
    assert_eq!(refs.sink_bytes, 0);
    assert!(refs.sink_refs.is_empty());
    assert!(refs.wls.is_none());
    refs.output_bytes
}

#[test]
fn all_operations_replay_with_exact_side_effect_count_and_original_bits() {
    for op in OPS {
        for save in [false, true] {
            let program = program(op, save);
            let code = program.code();
            let range = if save { 4 + 11 * 7 * 4 + 3 } else { 4 };
            let plan = Plan::atomic(7, range, save).unwrap();
            let p = plan.prepare_atomic(A, program, &code).unwrap();
            assert_eq!(p.atomic_program(), Some(program));
            assert!(!p.plan().is_atomic_unbound());
            assert_eq!(span(&p), if save { 4 + 11 * 7 * 4 } else { 4 });
            let mut word = 0x1020_3040;
            for groups in [3, 0, 11, 12, 0, 1, 4] {
                let (h, c) = execute(&p, [groups, 1, 1]);
                match p.completed(&h, &c) {
                    Ok(Completion::Zero) => assert_eq!(groups, 0),
                    Err(Error::InvalidExtent) => assert!(save && groups == 12),
                    Ok(Completion::Executed(grid)) => {
                        assert!(!save || groups <= 11);
                        assert_eq!(grid.dimensions(), (groups, 7));
                        assert_eq!(consumer::dimensions(&c), (groups, 7));
                        // Only retirement, JM index and dependency differ.
                        let mut normalized = c;
                        normalized[0] = 0;
                        normalized[18] = 1;
                        normalized[20] = 0;
                        assert_eq!(
                            normalized,
                            program
                                .job(A.consumer, A.consumer_code, grid, A.output)
                                .unwrap()
                        );
                        for x in (0..7 * groups).rev() {
                            let old = word;
                            let write = consumer::invoke(&c, &code, x, &mut word);
                            assert_eq!(
                                write,
                                save.then_some((A.output + 4 + u64::from(4 * x), old))
                            );
                            let n = program.step;
                            let expected = match op {
                                Add => old.wrapping_add(n),
                                Min => n.min(old),
                                Max => n.max(old),
                                SignedMin => (n as i32).min(old as i32) as u32,
                                SignedMax => (n as i32).max(old as i32) as u32,
                                And => old & n,
                                Or => old | n,
                                Xor => old ^ n,
                                Exchange => n,
                                CompSwap if old == program.compare => n,
                                CompSwap => old,
                            };
                            assert_eq!(word, expected);
                        }
                    }
                    other => panic!("unexpected status {other:?}"),
                }
            }
        }
    }
}

#[test]
fn limits_guard_whole_groups_without_clipping_the_shared_atomic() {
    for local in 1..=64 {
        let keep = program(Add, true);
        for range in [4, 4 + 4 * u64::from(local) - 1] {
            let plan = Plan::atomic(local, range, true).unwrap();
            let a = Addresses {
                output: (1 << 32) - range.next_multiple_of(4),
                ..A
            };
            let p = plan.prepare_atomic(a, keep, &keep.code()).unwrap();
            assert_eq!(span(&p), 4);
            for empty in [
                [0, 1, 1],
                [1, 0, 1],
                [65535, 1, 0],
                [0, 2, 1],
                [4, 65535, 0],
            ] {
                check(&p, empty, Ok(Completion::Zero));
            }
            for bad in [
                [1, 1, 1],
                [1, 2, 1],
                [0, 65536, 1],
                [65535, 1, 1],
                [65536, 0, 0],
                [u32::MAX, 1, 1],
            ] {
                check(&p, bad, Err(Error::InvalidExtent));
            }
        }
        for save in [true, false] {
            let program = program(Add, save);
            let grid = Dispatch1D::new(65535, local).unwrap();
            let range = program.output_bytes(grid);
            let a = Addresses {
                output: (1 << 32) - range,
                ..A
            };
            let plan = Plan::atomic(local, range, save).unwrap();
            let p = plan.prepare_atomic(a, program, &program.code()).unwrap();
            assert_eq!(span(&p), range);
            check(&p, [65535, 1, 1], Ok(Completion::Executed(grid)));
            check(&p, [0, 2, 1], Ok(Completion::Zero));
            check(&p, [4, 65535, 0], Ok(Completion::Zero));
            check(&p, [1, 2, 1], Err(Error::InvalidExtent));
            check(&p, [4, 65536, 0], Err(Error::InvalidExtent));
            check(&p, [65536, 1, 1], Err(Error::InvalidExtent));
            check(&p, [1, 1, 2], Err(Error::InvalidExtent));
            let (_, c) = execute(&p, [65535, 1, 1]);
            let mut value = u32::MAX;
            assert_eq!(
                consumer::invoke(&c, &program.code(), 65535 * local - 1, &mut value),
                save.then_some((0xffff_fffc, u32::MAX))
            );
            assert_eq!(value, program.step - 1);
        }
    }
}

#[test]
fn invalid_identity_code_template_and_late_writes_are_rejected() {
    for range in [0, 1, 2, 3, 1 << 32, u64::MAX] {
        assert!(Plan::atomic(1, range, false).is_err());
    }
    for local in [0, 65, u32::MAX] {
        assert!(Plan::atomic(local, 4, true).is_err());
    }
    let plan = Plan::atomic(7, 512, true).unwrap();
    let keep = program(Add, true);
    let discard = program(Add, false);
    let mut code = keep.code();
    let p = plan.prepare_atomic(A, keep, &code).unwrap();
    let d = keep
        .job(A.consumer, A.consumer_code, plan.grid(), A.output)
        .unwrap();
    assert!(plan.prepare(A, &d, &code).is_err());
    assert!(plan.prepare_record(A, &d, &code, Record::Subgroup).is_err());
    assert!(
        Plan::new(7, 4, 512, false)
            .unwrap()
            .prepare_atomic(A, keep, &code)
            .is_err()
    );
    assert!(plan.prepare_atomic(A, discard, &discard.code()).is_err());
    assert!(
        plan.prepare_atomic(A, Program { compare: 1, ..keep }, &code)
            .is_err()
    );
    assert!(
        plan.prepare_atomic(A, keep, &program(Or, true).code())
            .is_err()
    );
    for i in 0..code.len() {
        code[i] ^= 1;
        assert!(plan.prepare_atomic(A, keep, &code).is_err());
        code[i] ^= 1;
    }
    for a in [
        Addresses { sink: SINK, ..A },
        Addresses {
            arguments: A.output,
            ..A
        },
        Addresses {
            arguments: A.output + 508,
            ..A
        },
        Addresses {
            output: A.consumer,
            ..A
        },
        Addresses {
            output: A.helper_code,
            ..A
        },
        Addresses {
            output: 0xffff_fffc,
            ..A
        },
        Addresses {
            output: A.output + 1,
            ..A
        },
        Addresses {
            consumer_code: A.helper,
            ..A
        },
    ] {
        assert!(plan.prepare_atomic(a, keep, &code).is_err(), "{a:?}");
    }
    let (h, c) = execute(&p, [3, 1, 1]);
    for i in [0, 1, 4, 8, 12, 20, 24, 40, 240, 320, 328, 332, 336, 340] {
        let mut changed = c;
        changed[i] ^= 1;
        assert!(p.completed(&h, &changed).is_err());
    }
}

#[test]
fn unbound_uses_only_a_private_counter_and_rejects_every_positive_grid() {
    for local in [1, 17, 64] {
        for save in [false, true] {
            let plan = Plan::atomic_unbound(local, save).unwrap();
            assert_ne!(plan, Plan::atomic(local, 4, save).unwrap());
            assert_eq!(plan.grid().dimensions(), (1, local));
            assert!(plan.is_atomic_unbound());
            assert_eq!(plan.with_gles_limits(), plan);
            let a = Addresses {
                output: 0xffff_fffc,
                ..A
            };
            for op in OPS {
                let prog = program(op, save);
                let p = plan.prepare_atomic(a, prog, &prog.code()).unwrap();
                assert_eq!(span(&p), 4);
                assert_eq!(addr(p.consumer(), 320), a.output);
                assert_eq!(p.atomic_program(), Some(prog));
                for command in [[0, 2, 1], [4, 65535, 0], [0, 0, 0], [65535, 0, 1]] {
                    check(&p, command, Ok(Completion::Zero));
                }
                for command in [
                    [1, 1, 1],
                    [65535, 1, 1],
                    [1, 2, 1],
                    [0, 65536, 0],
                    [0, 2, 2],
                ] {
                    check(&p, command, Err(Error::InvalidExtent));
                }
                let (h, mut forged) = execute(&p, [0, 2, 1]);
                forged[16..20].copy_from_slice(&0x20109u32.to_le_bytes());
                assert!(p.completed(&h, &forged).is_err());
            }
        }
    }
}

#[test]
fn identical_pushes_do_not_erase_atomic_operation_identity() {
    let plan = Plan::atomic(1, 12, true).unwrap();
    let arm = |op| {
        let prog = program(op, true);
        plan.prepare_atomic(A, prog, &prog.code()).unwrap()
    };
    let add = arm(Add);
    let min = arm(Min);
    assert_eq!(add.consumer(), min.consumer());
    assert_eq!(add.helper(), min.helper());
    assert_ne!(add.atomic_program(), min.atomic_program());
}

#[test]
fn vulkan_keeps_its_one_axis_limit_and_never_clips_a_live_counter() {
    for local in [1, 7, 64] {
        for range in [1, 3, 4, 7, 8, 11, 19, 65535 * 4 * u64::from(local) + 4] {
            for robust in [false, true] {
                let save = !robust || range >= 8;
                let op = program(Add, save);
                let plan = Plan::atomic_vk(local, range, save, robust).unwrap();
                assert_eq!(plan.is_atomic_unbound(), range < 4);
                assert_eq!(plan.atomic_robust(), Some(robust));
                let code = plan
                    .atomic_guard()
                    .map_or_else(|| op.code(), |g| g.code(op).unwrap());
                let mut a = A;
                if plan.sink_bytes() != 0 {
                    a.sink = SINK;
                }
                let p = plan.prepare_atomic(a, op, &code).unwrap();
                check(&p, [0, 1, 1], Ok(Completion::Zero));
                check(&p, [65535, 0, 1], Ok(Completion::Zero));
                for bad in [[0, 2, 1], [1, 2, 0], [1, 1, 2], [65536, 0, 0]] {
                    check(&p, bad, Err(Error::InvalidExtent));
                }
                for groups in [1, 3, 65535] {
                    let grid = Dispatch1D::new(groups, local).unwrap();
                    if !robust && op.output_bytes(grid) > range {
                        check(&p, [groups, 1, 1], Err(Error::InvalidExtent));
                        continue;
                    }
                    let (h, c) = execute(&p, [groups, 1, 1]);
                    assert_eq!(p.completed(&h, &c), Ok(Completion::Executed(grid)));
                    let mut counter = 0x8000_0001u32;
                    let count = groups * local;
                    for x in [0, 1, 2, 3, 64, 65, count - 1]
                        .into_iter()
                        .filter(|x| *x < count)
                    {
                        let old = counter;
                        let store = consumer::invoke(&c, &code, x, &mut counter);
                        assert_eq!(counter, old.wrapping_add(op.step));
                        let byte = u64::from(x + 1) * 4;
                        let expected = if byte + 4 <= range {
                            A.output + byte
                        } else {
                            SINK + byte - (range & !3)
                        };
                        assert_eq!(store, save.then_some((expected, old)));
                    }
                    let mut corrupt = c;
                    corrupt[344] ^= 4;
                    assert!(p.completed(&h, &corrupt).is_err());
                }
            }
        }
    }
}
