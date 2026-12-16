use super::*;
use crate::{AtomicOperation::*, AtomicProgram};

#[test]
fn all_atomic_kernels_keep_the_argument_helper_and_their_exact_output_window() {
    for op in [
        Add, Min, Max, SignedMin, SignedMax, And, Or, Xor, Exchange, CompSwap,
    ] {
        for return_values in [false, true] {
            let program = AtomicProgram {
                op,
                step: 0x8000_0001,
                compare: if op == CompSwap { u32::MAX } else { 0 },
                return_values,
            };
            let k = Consumer::Atomic(program);
            let b = public(4 + 3 * 5 * 4 + 3);
            let plan = Plan::atomic(5, b.range, return_values).unwrap();
            let maps = private(plan);
            assert!(maps.sink.is_none() && maps.wls.is_none());
            let a = maps.addresses(b, plan).unwrap();
            let mut code = program.code();
            let p = k.arm(plan, a, &code, None).unwrap();
            let (mut space, chain) = maps.graph(b, plan, k, &p).unwrap();
            let checked_chain = space.check(&chain).unwrap();
            assert_eq!(checked_chain.jc(), maps.helper.gpu_va);
            assert_eq!(checked_chain.handles(), [1, 2, 3, 4, 5, 6]);
            assert_eq!(load(p.consumer(), 320), b.dest.gpu_va + b.offset);
            let refs = p
                .validate(p.helper(), p.consumer(), v7::kernel().unwrap().code())
                .unwrap();
            assert_eq!(refs.output_bytes, if return_values { 64 } else { 4 });
            assert_eq!(refs.sink_bytes, 0);
            let max = if return_values { 3 } else { 65535 };
            let jobs = run(&p, [max, 1, 1]);
            checked(&p, &jobs).unwrap();
            assert_eq!(
                p.completed(&jobs[0], &jobs[1]),
                Ok(Completion::Executed(Dispatch1D::new(max, 5).unwrap()))
            );
            assert!(checked(&p, &run(&p, [max + 1, 1, 1])).is_err());
            space.remove(b.args.bo()).unwrap();
            assert!(space.check(&chain).is_err());
            // Same-size opcode substitution is invisible in the operand
            // words. The typed identity must still cover it.
            if let Some(other) = match op {
                Add => Some(Min),
                Min => Some(SignedMin),
                Max => Some(SignedMax),
                SignedMin => Some(Min),
                SignedMax => Some(Max),
                _ => None,
            } {
                let alternate = Consumer::Atomic(AtomicProgram {
                    op: other,
                    ..program
                });
                assert!(maps.graph(b, plan, alternate, &p).is_err());
            }
            let changed = Consumer::Atomic(AtomicProgram {
                step: 11,
                ..program
            });
            assert!(maps.graph(b, plan, changed, &p).is_err());
            code[0] ^= 1;
            assert!(k.arm(plan, a, &code, None).is_err());
        }
    }
}

#[test]
fn a_short_return_span_accepts_only_empty_commands_and_never_drops_a_side_effect() {
    for local in [1, 3, 32, 64] {
        for return_values in [false, true] {
            for n in [4, 3 + u64::from(local) * 4, 4 + u64::from(local) * 4] {
                let program = AtomicProgram {
                    op: Add,
                    step: u32::MAX,
                    compare: 0,
                    return_values,
                };
                let b = public(n);
                let plan = Plan::atomic(local, n, return_values).unwrap();
                let maps = private(plan);
                let k = Consumer::Atomic(program);
                let p = k
                    .arm(
                        plan,
                        maps.addresses(b, plan).unwrap(),
                        &program.code(),
                        None,
                    )
                    .unwrap();
                let (space, chain) = maps.graph(b, plan, k, &p).unwrap();
                space.check(&chain).unwrap();
                for command in [
                    [0, 1, 1],
                    [65535, 0, 1],
                    [1, 1, 0],
                    [0, 2, 1],
                    [4, 65535, 0],
                ] {
                    let jobs = run(&p, command);
                    assert_eq!(p.completed(&jobs[0], &jobs[1]), Ok(Completion::Zero));
                }
                for command in [[65536, 0, 1], [1, 2, 1], [1, 1, 2], [0, 65536, 0]] {
                    assert!(checked(&p, &run(&p, command)).is_err());
                }
                let fits = n >= 4 + 4 * u64::from(local);
                for count in [1, 2, 65535] {
                    let jobs = run(&p, [count, 1, 1]);
                    let observed = p.completed(&jobs[0], &jobs[1]);
                    if !return_values || (fits && count == 1) {
                        assert_eq!(
                            observed,
                            Ok(Completion::Executed(Dispatch1D::new(count, local).unwrap()))
                        );
                    } else {
                        assert!(observed.is_err());
                    }
                }
            }
        }
    }
}
#[test]
fn an_unbound_counter_only_uses_private_storage_and_still_retires_empty_commands() {
    for return_values in [false, true] {
        let program = AtomicProgram {
            op: Xor,
            step: 0xfeed,
            compare: 0,
            return_values,
        };
        let b = Bindings {
            offset: 0,
            ..public(4)
        };
        let plan = Plan::atomic_unbound(7, return_values).unwrap();
        let k = Consumer::Atomic(program);
        let maps = private(plan);
        let p = k
            .arm(
                plan,
                maps.addresses(b, plan).unwrap(),
                &program.code(),
                None,
            )
            .unwrap();
        let (space, chain) = maps.graph(b, plan, k, &p).unwrap();
        space.check(&chain).unwrap();
        for command in [[0, 2, 1], [4, 65535, 0], [65535, 0, 1]] {
            let pair = run(&p, command);
            assert_eq!(p.completed(&pair[0], &pair[1]), Ok(Completion::Zero));
        }
        for command in [[1, 1, 1], [65535, 1, 1], [0, 65536, 0], [0, 0, 2]] {
            assert!(checked(&p, &run(&p, command)).is_err());
        }
        assert!(
            maps.graph(b, Plan::atomic(7, 4, return_values).unwrap(), k, &p)
                .is_err()
        );
    }
}

#[test]
fn gles_empty_axes_do_not_widen_other_indirect_clients_or_allow_nonempty_y() {
    let s = g31_compiler::compile(&[Literal(U32, 0xdeadbeef)], 0).unwrap();
    let (k, _) = RobustProgram::Scalar(&s, &[])
        .kernels(Dispatch1D::new(1, 1).unwrap())
        .unwrap();
    let standard = Plan::scalar(4, false).unwrap();
    let b = public(4);
    for plan in [standard, standard.with_gles_limits()] {
        let maps = private(plan);
        let p = build(b, maps, plan, k).unwrap();
        let (space, chain) = maps.graph(b, plan, Consumer::Standard(k), &p).unwrap();
        space.check(&chain).unwrap();
        for command in [[0, 2, 1], [65535, 65535, 0]] {
            assert_eq!(checked(&p, &run(&p, command)).is_ok(), plan != standard);
        }
        for command in [[0, 65536, 1], [1, 2, 1], [0, 0, 2]] {
            assert!(checked(&p, &run(&p, command)).is_err());
        }
    }
}

#[test]
fn vulkan_atomic_snapshot_and_guard_have_complete_disjoint_physical_closures() {
    let program = AtomicProgram {
        op: Add,
        step: 17,
        compare: 0,
        return_values: true,
    };
    let kernel = Consumer::Atomic(program);
    let plan = Plan::atomic_vk(7, 35, true, true).unwrap();
    let guard = plan.atomic_guard().unwrap();
    let code = guard.code(program).unwrap();
    let mut maps = private(plan);
    let sink = Mapping {
        size: guard.sink_bytes(),
        ..mapping(7)
    };
    maps.sink = Some(sink);
    for arg_offset in [0, 20, 24] {
        let b = Bindings {
            args: public(35).dest,
            arg_offset,
            ..public(35)
        };
        assert!(b.needs_snapshot(plan.grid(), kernel).unwrap());
        let b = b.with_snapshot(mapping(9)).unwrap();
        assert!(!b.needs_snapshot(plan.grid(), kernel).unwrap());
        let p = kernel
            .arm(plan, maps.addresses(b, plan).unwrap(), &code, None)
            .unwrap();
        let (mut space, chain) = maps.graph(b, plan, kernel, &p).unwrap();
        assert_eq!(
            space.check(&chain).unwrap().handles(),
            [2, 3, 4, 5, 6, 7, 9]
        );
        let jobs = run(&p, [65535, 1, 1]);
        assert_eq!(
            p.completed(&jobs[0], &jobs[1]),
            Ok(Completion::Executed(Dispatch1D::new(65535, 7).unwrap()))
        );
        space.remove(sink.bo()).unwrap();
        assert!(space.check(&chain).is_err());
        for at in [320, 328, 344, 348, 352] {
            let mut changed = jobs;
            changed[1][at] ^= 4;
            assert!(checked(&p, &changed).is_err());
        }
        for stale in [
            None,
            Some(Mapping {
                size: sink.size - 1,
                ..sink
            }),
            Some(Mapping {
                generation: 0,
                ..sink
            }),
            Some(Mapping {
                reservation: b.dest.reservation,
                ..sink
            }),
        ] {
            assert!(
                Private {
                    sink: stale,
                    ..maps
                }
                .graph(b, plan, kernel, &p)
                .is_err()
            );
        }
    }
}
