//! Rebuild the complete command graph from synthetic mappings, then run
//! only the patch helper through the independent Bifrost test decoder.
use super::{graph::load, *};
use crate::triangle::decode;
use g31_bifrost::indirect::Completion;
use g31_compiler::{Expr::*, Type::U32, compile_indexed};

mod atomics;
mod signed;

fn mapping(n: u32) -> Mapping {
    Mapping {
        file: 3,
        handle: n,
        generation: u64::from(n) + 100,
        gpu_va: u64::from(n + 1) << 24,
        size: 65536,
        reservation: u64::from(n),
        bda: false,
    }
}
fn public(range: u64) -> Bindings {
    Bindings {
        args: Mapping {
            size: 28,
            ..mapping(1)
        },
        arg_offset: 16,
        dest: Mapping {
            size: 20 + range,
            ..mapping(2)
        },
        offset: 20,
        range,
    }
}
fn private(plan: Plan) -> Private {
    Private {
        helper: mapping(3),
        patch: mapping(4),
        consumer: mapping(5),
        shader: mapping(6),
        sink: (plan.sink_bytes() != 0).then(|| mapping(7)),
        wls: None,
    }
}
fn build(b: Bindings, p: Private, plan: Plan, k: Kernel<'_>) -> io::Result<v7::Prepared> {
    let a = p.addresses(b, plan)?;
    let code = k.binary(plan, a.sink)?;
    k.arm(plan, a, &code)
}

pub(super) fn run(job: &v7::Prepared, xyz: [u32; 3]) -> [Job; 2] {
    let mut result = [*job.helper(), *job.consumer()];
    let params: [f32; 22] = std::array::from_fn(|i| {
        let at = 336 + 4 * i;
        f32::from_le_bytes(result[0][at..at + 4].try_into().unwrap())
    });
    let patch = decode::run(v7::kernel().unwrap(), &xyz.map(f32::from_bits), &params);
    assert_eq!(patch.len(), 6);
    for (i, word) in patch.iter().enumerate() {
        let at = 16 + 4 * i;
        result[1][at..at + 4].copy_from_slice(&word.to_le_bytes());
    }
    // Device status is synthetic. Mutations below prove neither this
    // value alone nor a successful external fence can imply success.
    result[0][0] = 1;
    result[1][0] = 1;
    result
}
fn checked(prepared: &v7::Prepared, jobs: &[Job; 2]) -> io::Result<()> {
    check_jobs(prepared, |index, out| {
        *out = jobs[index];
        Ok(())
    })
}

#[test]
fn shared_secondary_producers_reach_the_real_seven_lane_binary() {
    let src = include_bytes!("../../../../compiler/tests/shaders/indexed-vk.spv");
    let module = g31_compiler::spirv::compile_spirv(src, "main", &[]).unwrap();
    assert_eq!(module.local_size, [7, 1, 1]);
    assert_eq!(module.kernel.stats().input_words, 2);
    for (arg_offset, words) in [(272, [0, 1]), (512, [u32::MAX, 4])] {
        let program = RobustProgram::Indexed(&module.kernel, &words);
        let (kernel, other) = program.kernels(Dispatch1D::new(1, 7).unwrap()).unwrap();
        assert!(other.is_none());
        assert_eq!(kernel.stride().unwrap(), 4);
        let plan = Plan::new(7, 4, 32, false).unwrap();
        let b = Bindings {
            args: mapping(1),
            arg_offset,
            dest: mapping(2),
            offset: 512,
            range: 32,
        };
        let private = private(plan);
        let prepared = build(b, private, plan, kernel).unwrap();
        let (space, chain) = private
            .graph(b, plan, Consumer::Standard(kernel), &prepared)
            .unwrap();
        assert_eq!(space.check(&chain).unwrap().handles(), [1, 2, 3, 4, 5, 6]);
        assert_eq!(
            &prepared.consumer()[328..336],
            words.map(u32::to_le_bytes).as_flattened()
        );
        for dims in [[0, 0, 0], [0, 1, 1], [1, 1, 1]] {
            let jobs = run(&prepared, dims);
            checked(&prepared, &jobs).unwrap();
            let state = prepared.completed(&jobs[0], &jobs[1]).unwrap();
            assert_eq!(
                state,
                if dims[0] == 0 {
                    Completion::Zero
                } else {
                    Completion::Executed(Dispatch1D::new(1, 7).unwrap())
                }
            );
        }
    }
}

#[test]
fn all_closed_profiles_validate_their_exact_graph_and_replay_changed_inputs() {
    let indexed = compile_indexed(
        &[
            GlobalInvocationX,
            Input(U32, 0),
            IAdd(0, 1),
            Literal(U32, 17),
            IMul(2, 3),
        ],
        4,
    )
    .unwrap();
    let push = [0x81234567; 9];
    let mut programs = vec![
        RobustProgram::Indexed(&indexed, &push[..1]),
        RobustProgram::Subgroup,
        RobustProgram::Visibility(true, [10, 11, 12]),
        RobustProgram::Visibility(false, [0; 3]),
        RobustProgram::Ballot(BallotOperation::Ballot { xor: 2 }, [3, u32::MAX]),
        RobustProgram::Ballot(
            BallotOperation::Packed {
                xor: [1, 2, 3, 4, 5],
            },
            [1, 0],
        ),
    ];
    for width in [8, 16, 32] {
        for n in 2..=4 {
            let shape = DotShape::new(width, n).unwrap();
            programs.push(RobustProgram::Dot(shape, &push[..shape.push_words()]));
        }
    }
    for program in programs {
        let (first, last) = program.kernels(Dispatch1D::new(1, 7).unwrap()).unwrap();
        for k in std::iter::once(first).chain(last) {
            let stride = k.stride().unwrap();
            for robust in [false, true] {
                for range in [1, 3, 7 * stride, 14 * stride + 5] {
                    let plan = Plan::new(7, stride, range, robust).unwrap();
                    let b = public(range);
                    let p = private(plan);
                    let prepared = build(b, p, plan, k).unwrap();
                    let (space, chain) =
                        p.graph(b, plan, Consumer::Standard(k), &prepared).unwrap();
                    let checked_chain = space.check(&chain).unwrap();
                    assert_eq!(checked_chain.jc(), p.helper.gpu_va);
                    assert_eq!(
                        checked_chain.handles(),
                        if robust || range < 7 * stride {
                            &[1, 2, 3, 4, 5, 6, 7][..]
                        } else {
                            &[1, 2, 3, 4, 5, 6]
                        }
                    );
                    let before = [*prepared.helper(), *prepared.consumer()];
                    for xyz in [
                        [3, 1, 1],
                        [0, 1, 1],
                        [2, 1, 1],
                        [65535, 1, 1],
                        [1, 0, 1],
                        [1, 1, 0],
                        [65536, 1, 0],
                        [0, 2, 1],
                        [u32::MAX, 1, 1],
                        [1, 1, 1],
                    ] {
                        let jobs = run(&prepared, xyz);
                        let [x, y, z] = xyz;
                        let fits = robust || u64::from(x) * stride * 7 <= range;
                        let valid = x <= 65535 && y <= 1 && z <= 1 && (fits || xyz.contains(&0));
                        assert_eq!(
                            checked(&prepared, &jobs).is_ok(),
                            valid,
                            "{program:?} range={range} robust={robust} xyz={xyz:?}"
                        );
                        if valid {
                            let expect = if xyz.contains(&0) {
                                Completion::Zero
                            } else {
                                let cap = range.div_ceil(stride * 7) as u32;
                                Completion::Executed(Dispatch1D::new(x.min(cap), 7).unwrap())
                            };
                            assert_eq!(prepared.completed(&jobs[0], &jobs[1]).unwrap(), expect);
                        }
                    }
                    assert_eq!(before, [*prepared.helper(), *prepared.consumer()]);
                }
            }
        }
    }
}

#[test]
fn the_armed_argument_range_is_exact_and_disjoint_from_output_storage() {
    let plan = Plan::new(4, 32, 160, true).unwrap();
    let k = Kernel::Record(Program::Subgroup);
    let p = private(plan);
    let b = public(160);
    let alias = Bindings {
        args: b.dest,
        arg_offset: 8,
        ..b
    };
    let job = build(alias, p, plan, k).unwrap();
    let (space, chain) = p.graph(alias, plan, Consumer::Standard(k), &job).unwrap();
    assert_eq!(space.check(&chain).unwrap().handles(), [2, 3, 4, 5, 6, 7]);
    for bad in [
        Bindings {
            arg_offset: 12,
            ..alias
        },
        Bindings {
            arg_offset: 4 + 16,
            ..b
        },
        Bindings {
            arg_offset: 15,
            ..b
        },
        Bindings {
            arg_offset: u64::MAX - 3,
            ..b
        },
        Bindings {
            offset: u64::MAX - 3,
            ..b
        },
        Bindings { offset: 21, ..b },
        Bindings {
            args: Mapping { size: 27, ..b.args },
            ..b
        },
        Bindings {
            args: Mapping { file: 2, ..b.args },
            ..b
        },
        Bindings {
            args: Mapping {
                generation: 0,
                ..b.args
            },
            ..b
        },
        Bindings {
            args: Mapping {
                reservation: b.dest.reservation,
                ..b.args
            },
            ..b
        },
        Bindings {
            args: Mapping {
                handle: b.dest.handle,
                ..b.args
            },
            ..b
        },
    ] {
        assert!(build(bad, p, plan, k).is_err());
    }
}

#[test]
fn same_bo_snapshot_accepts_replayed_zero_and_short_dispatches() {
    let bo = Mapping {
        size: 4096,
        ..mapping(2)
    };
    let at_end = Bindings {
        args: bo,
        arg_offset: 4084,
        dest: bo,
        offset: 0,
        range: 4096,
    };
    let snapshot = Mapping {
        size: 12,
        ..mapping(8)
    };
    for source in [
        include_str!("../../../../compiler/tests/shaders/indexed-es.comp"),
        include_str!("../../../../compiler/tests/shaders/indexed-local-es.comp"),
        include_str!("../../../../compiler/tests/shaders/indexed-fma-es.comp"),
    ] {
        let m = g31_compiler::glsl::compile_compute(source).unwrap();
        let x = m.local_size[0];
        let params = vec![0x80123456; usize::from(m.kernel.stats().input_words)];
        let k = Kernel::Word(&m.kernel, &params);
        for robust in [false, true] {
            for range in [4084, 4085, 4096] {
                let b = Bindings { range, ..at_end };
                let plan = Plan::new(x, 4, range, robust).unwrap();
                let p = private(plan);
                let direct = b.direct_addresses(plan.grid()).unwrap();
                assert_eq!(direct.is_some(), range == 4084);
                if direct.is_some() {
                    build(b, p, plan, k).unwrap();
                    continue;
                }
                // The live command must never be attached to a consumer
                // whose declared output range can overwrite it.
                assert!(build(b, p, plan, k).is_err());
                let isolated = b.with_snapshot(snapshot).unwrap();
                let prepared = build(isolated, p, plan, k).unwrap();
                assert_eq!(load(prepared.helper(), 328), snapshot.gpu_va);
                assert_eq!(load(prepared.consumer(), 320), bo.gpu_va);
                let (mut space, chain) = p
                    .graph(isolated, plan, Consumer::Standard(k), &prepared)
                    .unwrap();
                let checked = space.check(&chain).unwrap();
                assert!(checked.handles().contains(&8));
                assert_eq!(checked.handles().iter().filter(|&&h| h == 2).count(), 1);
                for groups in [1, 0, 3, 0, 65536] {
                    let jobs = run(&prepared, [groups, 1, 1]);
                    let got = prepared.completed(&jobs[0], &jobs[1]);
                    match groups {
                        0 => assert_eq!(got, Ok(Completion::Zero)),
                        65536 => assert!(got.is_err()),
                        _ => assert_eq!(
                            got,
                            Ok(Completion::Executed(Dispatch1D::new(groups, x).unwrap()))
                        ),
                    }
                }
                space.remove(snapshot.bo()).unwrap();
                assert!(space.check(&chain).is_err());
            }
        }
    }
    let grid = Dispatch1D::new(3, 7).unwrap();
    for (offset, range, copy) in [(0, 4084, false), (4084, 12, true), (4092, 4, true)] {
        let b = Bindings {
            offset,
            range,
            ..at_end
        };
        assert_eq!(b.direct_addresses(grid).unwrap().is_none(), copy);
    }
    for bad in [
        Bindings {
            arg_offset: 4088,
            ..at_end
        },
        Bindings {
            args: Mapping {
                generation: 99,
                ..bo
            },
            ..at_end
        },
        Bindings {
            args: Mapping {
                gpu_va: bo.gpu_va,
                ..mapping(9)
            },
            ..at_end
        },
    ] {
        assert!(bad.direct_addresses(grid).is_err());
    }
    for bad in [
        bo,
        Mapping {
            size: 11,
            ..snapshot
        },
        Mapping {
            file: 19,
            ..snapshot
        },
        Mapping {
            generation: 0,
            ..snapshot
        },
        Mapping {
            reservation: bo.reservation,
            ..snapshot
        },
    ] {
        assert!(at_end.with_snapshot(bad).is_err());
    }
}

#[test]
fn every_resident_object_and_generation_is_required_including_partial_tail_sinks() {
    let plan = Plan::new(17, 32, 8191, true).unwrap();
    let b = public(8191);
    let p = private(plan);
    let k = Kernel::Record(Program::Subgroup);
    let job = build(b, p, plan, k).unwrap();
    let (mut space, chain) = p.graph(b, plan, Consumer::Standard(k), &job).unwrap();
    for mapping in [
        b.args,
        b.dest,
        p.helper,
        p.consumer,
        p.patch,
        p.shader,
        p.sink.unwrap(),
    ] {
        let verified = space.check(&chain).unwrap();
        let filtered: Vec<_> = verified
            .handles()
            .iter()
            .copied()
            .filter(|&h| h != mapping.handle)
            .collect();
        assert!(verified.verify_handles(3, &filtered).is_err());
        space.remove(mapping.bo()).unwrap();
        assert!(space.check(&chain).is_err());
        let stale = Mapping {
            generation: mapping.generation + 1,
            ..mapping
        };
        space.insert(stale).unwrap();
        assert!(space.check(&chain).is_err());
        space.remove(stale.bo()).unwrap();
        space.insert(mapping).unwrap();
    }
    for bad in [
        Private {
            consumer: Mapping {
                size: 575,
                ..p.consumer
            },
            ..p
        },
        Private {
            patch: Mapping {
                size: 16,
                ..p.patch
            },
            ..p
        },
        Private {
            shader: Mapping {
                generation: 0,
                ..p.shader
            },
            ..p
        },
        Private { sink: None, ..p },
        Private {
            sink: Some(Mapping {
                size: 2047,
                ..p.sink.unwrap()
            }),
            ..p
        },
        Private {
            sink: Some(Mapping {
                bda: true,
                ..p.sink.unwrap()
            }),
            ..p
        },
        Private {
            helper: Mapping {
                reservation: b.args.reservation,
                ..p.helper
            },
            ..p
        },
        Private {
            helper: Mapping {
                file: 8,
                ..p.helper
            },
            ..p
        },
        Private {
            shader: Mapping {
                gpu_va: p.patch.gpu_va,
                ..p.shader
            },
            ..p
        },
        Private {
            consumer: mapping(18),
            ..p
        },
    ] {
        assert!(bad.graph(b, plan, Consumer::Standard(k), &job).is_err());
    }
}

#[test]
fn true_fence_cannot_replace_private_completion_or_immutable_payload_checks() {
    let plan = Plan::new(8, 32, 1024, false).unwrap();
    let b = public(1024);
    let p = private(plan);
    let k = Kernel::Record(Program::Subgroup);
    let job = build(b, p, plan, k).unwrap();
    for xyz in [[4, 1, 1], [0, 0, 0]] {
        let mut jobs = run(&job, xyz);
        checked(&job, &jobs).unwrap();
        for fail in 0..2 {
            assert!(
                check_jobs(&job, |i, out| {
                    if i == fail {
                        return Err(io::ErrorKind::WouldBlock.into());
                    }
                    *out = jobs[i];
                    Ok(())
                })
                .is_err()
            );
            for pos in 0..COMPUTE_BYTES {
                if fail == 1 && (32..40).contains(&pos) {
                    continue;
                }
                jobs[fail][pos] ^= 1;
                assert!(checked(&job, &jobs).is_err(), "job={fail}, byte={pos}");
                jobs[fail][pos] ^= 1;
            }
        }
    }
    let replay = Private {
        helper: mapping(8),
        consumer: mapping(9),
        ..p
    };
    let fresh = build(b, replay, plan, k).unwrap();
    assert!(checked(&fresh, &run(&job, [4, 1, 1])).is_err());
}

#[test]
fn scalar_accepts_only_empty_or_single_invocation_and_robust_word_tails() {
    let scalar = g31_compiler::compile(&[Input(U32, 0), Literal(U32, 41), IMul(0, 1)], 2).unwrap();
    let literal = g31_compiler::compile(&[Literal(U32, 0xdeadbeef)], 0).unwrap();
    for program in [
        RobustProgram::Scalar(&scalar, &[3]),
        RobustProgram::Scalar(&literal, &[]),
    ] {
        assert!(program.kernels(Dispatch1D::new(1, 2).unwrap()).is_err());
        let (k, second) = program.kernels(Dispatch1D::new(1, 1).unwrap()).unwrap();
        assert!(second.is_none());
        for range in [1, 3, 4, 5, 1024] {
            for robust in [false, true] {
                let b = public(range);
                let plan = Plan::scalar(range, robust).unwrap();
                let p = private(plan);
                let prepared = build(b, p, plan, k).unwrap();
                let (space, chain) = p.graph(b, plan, Consumer::Standard(k), &prepared).unwrap();
                let handles = space.check(&chain).unwrap();
                assert_eq!(handles.handles().len(), 6 + usize::from(range < 4));
                for xyz in [
                    [0, 1, 1],
                    [1, 1, 1],
                    [2, 1, 1],
                    [1, 1, 0],
                    [0, 0, 2],
                    [65535, 1, 1],
                    [1, 1, 1],
                ] {
                    let valid =
                        xyz[2] <= 1 && (xyz.contains(&0) || xyz[0] == 1 && (range >= 4 || robust));
                    assert_eq!(
                        checked(&prepared, &run(&prepared, xyz)).is_ok(),
                        valid,
                        "range={range} robust={robust} xyz={xyz:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn wls_uses_the_grid_upper_bound_and_keeps_the_complete_last_group() {
    let mut info = crate::submit::faults::fixture().info().clone();
    info.shader_present = 0b1001;
    info.max_threads = 512;
    let limits =
        workgroup::Limits::query(&info, |n| Ok(if n == 13 { 4 << 24 | 16384 } else { 256 }))
            .unwrap();
    let kind = Consumer::Workgroup {
        limits,
        bias: 0xfff0_f012,
    };
    for local in [1, 7, 31, 32, 33, 64] {
        let step = 8 * u64::from(local);
        for range in [1, 4, step, step * 3 + 5, step * 512] {
            for robust in [false, true] {
                let plan = Plan::new(local, 8, range, robust).unwrap();
                let b = public(range);
                let mut p = private(plan);
                let config = kind
                    .local(plan, p.sink.map_or(0, |m| m.gpu_va))
                    .unwrap()
                    .unwrap();
                let bytes = u64::from(config.storage.sizes()[1]);
                let wls = Mapping {
                    size: bytes,
                    ..mapping(8)
                };
                p.wls = Some((wls, config));
                let a = p.addresses(b, plan).unwrap();
                let prepared = kind.arm(plan, a, &config.code().unwrap(), p.wls).unwrap();
                assert_eq!(load(prepared.consumer(), 272), wls.gpu_va);
                assert_eq!(load(prepared.consumer(), 328) as u32, 0xfff0_f012);
                let (mut space, chain) = p.graph(b, plan, kind, &prepared).unwrap();
                let handles = space.check(&chain).unwrap();
                assert_eq!(
                    handles.handles().len(),
                    7 + usize::from(robust || range < step)
                );
                assert!(handles.handles().contains(&8));
                let actual = plan.grid().dimensions().0;
                let resident = 128u32.div_ceil(local) * 4;
                let stride = (4 * local).max(128).next_power_of_two();
                assert_eq!(
                    bytes,
                    u64::from(actual.min(resident).next_power_of_two() * stride * 4)
                );
                for x in [0, 1, 2, 3, 4, 512, 65535, 65536] {
                    let jobs = run(&prepared, [x, 1, 1]);
                    let completion = prepared.completed(&jobs[0], &jobs[1]);
                    if x == 0 {
                        assert_eq!(completion, Ok(Completion::Zero));
                    } else if x > 65535 || !robust && u64::from(x) * step > range {
                        assert!(completion.is_err());
                    } else {
                        assert_eq!(
                            completion.unwrap(),
                            Completion::Executed(Dispatch1D::new(x.min(actual), local).unwrap())
                        );
                    }
                }
                space.remove(wls.bo()).unwrap();
                assert!(space.check(&chain).is_err());
                for bad in [
                    Mapping {
                        size: bytes - 1,
                        ..wls
                    },
                    Mapping {
                        reservation: b.args.reservation,
                        ..wls
                    },
                    Mapping {
                        gpu_va: wls.gpu_va + 4,
                        ..wls
                    },
                    Mapping { bda: true, ..wls },
                ] {
                    assert!(
                        Private {
                            wls: Some((bad, config)),
                            ..p
                        }
                        .graph(b, plan, kind, &prepared)
                        .is_err()
                    );
                }
            }
        }
    }
}
