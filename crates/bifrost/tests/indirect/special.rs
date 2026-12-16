use super::*;
use g31_bifrost::{address::Operation, encode_scalar_compute, workgroup::Program};

fn outcome(p: &Prepared, x: u32) -> Result<Completion, Error> {
    let (h, c) = execute(p, [x, 1, 1]);
    p.completed(&h, &c)
}

#[test]
fn gles_y_limit_applies_only_to_empty_grids_with_explicit_opt_in() {
    let indexed = Plan::new(3, 4, 12, false).unwrap();
    let scalar = Plan::scalar(4, false).unwrap();
    let scalar_pair = |plan: Plan| {
        let mut code = isa::alu(0, Alu::Uniform(0), true).unwrap().to_vec();
        code.extend(isa::store_and_end(0).unwrap());
        code.extend([0; PREFETCH_PADDING]);
        let direct = encode_scalar_compute(
            A.consumer,
            A.consumer_code,
            code.len() as u64,
            A.output,
            &[3],
        )
        .unwrap();
        plan.prepare(A, &direct, &code).unwrap()
    };
    for (default, gles) in [
        (prepare(indexed), prepare(indexed.with_gles_limits())),
        (scalar_pair(scalar), scalar_pair(scalar.with_gles_limits())),
    ] {
        assert_eq!(&default.helper()[..420], &gles.helper()[..420]);
        assert_eq!(word(default.helper(), 420), 1f32.to_bits());
        assert_eq!(word(gles.helper(), 420), 65535f32.to_bits());
        assert_eq!(default.consumer(), gles.consumer());
        assert_eq!(default.atomic_program(), None);
        assert!(!gles.plan().is_atomic_unbound());
        for (p, is_gles) in [(&default, false), (&gles, true)] {
            let check = |args| {
                let (h, c) = execute(p, args);
                p.completed(&h, &c)
            };
            for zero in [[0, 2, 1], [4, 65535, 0], [0, 65535, 1]] {
                assert_eq!(
                    check(zero),
                    if is_gles {
                        Ok(Completion::Zero)
                    } else {
                        Err(Error::InvalidExtent)
                    }
                );
            }
            for bad in [
                [1, 2, 1],
                [1, 65535, 1],
                [0, 65536, 1],
                [65536, 1, 0],
                [1, 65536, 0],
                [0, 0, 2],
            ] {
                assert_eq!(check(bad), Err(Error::InvalidExtent));
            }
            assert_eq!(check([1, 1, 1]), Ok(Completion::Executed(p.plan().grid())));
            assert_eq!(check([1, 0, 1]), Ok(Completion::Zero));
        }
    }
    let address = Plan::address(1, 1).unwrap();
    assert_eq!(address.with_gles_limits(), address);
}

#[test]
fn scalar_uses_at_most_one_group_even_with_a_large_robust_binding() {
    for range in [1, 3, 4, 5, 65536] {
        for robust in [false, true] {
            let plan = Plan::scalar(range, robust).unwrap();
            let a = Addresses {
                output: if range < 4 { (1 << 32) - 4 } else { A.output },
                sink: if plan.sink_bytes() != 0 { SINK } else { 0 },
                ..A
            };
            let mut code = isa::alu(0, Alu::Uniform(0), true).unwrap().to_vec();
            let guard = plan.guard(a.sink).unwrap();
            let params = [0xfedc1234];
            if let Some(g) = guard {
                assert_eq!(g.original_grid().dimensions(), (1, 1));
                code[15] &= 7;
                code.extend(g.scalar_suffix(0).unwrap());
            } else {
                code.extend(isa::store_and_end(0).unwrap());
            }
            code.extend([0; PREFETCH_PADDING]);
            let direct = if let Some(g) = guard {
                g.scalar_job(a.consumer, a.consumer_code, a.output, code.len(), &params)
            } else {
                encode_scalar_compute(
                    a.consumer,
                    a.consumer_code,
                    code.len() as u64,
                    a.output,
                    &params,
                )
            }
            .unwrap();
            let pair = plan.prepare(a, &direct, &code).unwrap();
            assert_eq!(outcome(&pair, 0), Ok(Completion::Zero));
            assert_eq!(
                outcome(&pair, 1),
                if robust || range >= 4 {
                    Ok(Completion::Executed(Dispatch1D::new(1, 1).unwrap()))
                } else {
                    Err(Error::InvalidExtent)
                }
            );
            for x in [2, 65535, 65536, u32::MAX] {
                assert_eq!(outcome(&pair, x), Err(Error::InvalidExtent));
            }
            let indexed = Plan::new(1, 4, range, robust).unwrap();
            assert!(indexed.prepare(a, &direct, &code).is_err());
        }
    }
}

#[test]
fn wls_uses_maximum_private_storage_even_when_the_selected_grid_is_smaller() {
    for local in [1, 7, 32, 33, 64] {
        let p = Program::new(local).unwrap();
        for guarded in [false, true] {
            let range = u64::from(local) * 8 * 37 + 5;
            let plan = Plan::new(local, 8, range, guarded).unwrap();
            let a = Addresses {
                sink: if guarded { SINK } else { 0 },
                ..A
            };
            let grid = plan.grid();
            let storage = p.scratch(grid, 0b1001, 8).unwrap();
            let wls = 0x5000_0000;
            let bias = u32::MAX;
            let (direct, code) = match plan.guard(a.sink).unwrap() {
                None => (
                    p.job(
                        a.consumer,
                        a.consumer_code,
                        a.output,
                        grid,
                        bias,
                        wls,
                        storage,
                    ),
                    p.code(),
                ),
                Some(g) => (
                    p.robust_job(a.consumer, a.consumer_code, a.output, g, bias, wls, storage),
                    p.robust_code(g).unwrap(),
                ),
            };
            let direct = direct.unwrap();
            let kind = Record::Workgroup { bias, wls, storage };
            let prepared = plan.prepare_record(a, &direct, &code, kind).unwrap();
            let refs = prepared
                .validate(
                    prepared.helper(),
                    prepared.consumer(),
                    kernel().unwrap().code(),
                )
                .unwrap();
            assert_eq!(refs.wls, Some((wls, u64::from(storage.sizes()[1]))));
            assert_eq!(addr(prepared.consumer(), 272), wls);
            assert_eq!(word(prepared.consumer(), 208), 0x2800);
            assert_eq!(outcome(&prepared, 0), Ok(Completion::Zero));
            for groups in [1, 2, 7, 37] {
                assert_eq!(
                    outcome(&prepared, groups),
                    Ok(Completion::Executed(
                        Dispatch1D::new(groups, local).unwrap()
                    ))
                );
            }
            for groups in [38, 39, 65535] {
                let expected = if guarded {
                    Ok(Completion::Executed(Dispatch1D::new(38, local).unwrap()))
                } else {
                    Err(Error::InvalidExtent)
                };
                assert_eq!(outcome(&prepared, groups), expected);
            }
            assert!(
                plan.prepare_record(
                    Addresses {
                        arguments: wls + 4,
                        ..a
                    },
                    &direct,
                    &code,
                    kind
                )
                .is_err()
            );
            let small = p
                .scratch(Dispatch1D::new(1, local).unwrap(), 0b1001, 8)
                .unwrap();
            assert!(
                plan.prepare_record(
                    a,
                    &direct,
                    &code,
                    Record::Workgroup {
                        bias,
                        wls,
                        storage: small
                    }
                )
                .is_err()
            );
        }
    }
}

#[test]
fn address_jobs_obey_the_bound_and_never_expose_the_private_helper_to_the_consumer() {
    for op in [Operation::Direct, Operation::Publish, Operation::Indirect] {
        let local = if op == Operation::Publish { 1 } else { 17 };
        let mut words = [A.output, A.output + 0x1000_0000, A.output + 0x2000_0000];
        let code = op.code();
        for limit in [0, 1, 37, 65535] {
            let p = Plan::address(local, limit).unwrap();
            let raw = words.map(u64::to_le_bytes);
            let push = &raw.as_flattened()[..op.push_bytes()];
            if op == Operation::Publish && limit > 1 {
                assert!(p.address_template(A, op, push).is_err());
                continue;
            }
            let j = p.address_template(A, op, push).unwrap();
            let pair = p.prepare_address(A, op, push, &j, &code).unwrap();
            assert_eq!(outcome(&pair, 0), Ok(Completion::Zero));
            if limit > 0 {
                assert_eq!(outcome(&pair, limit), Ok(Completion::Executed(p.grid())));
            }
            assert_eq!(outcome(&pair, limit + 1), Err(Error::InvalidExtent));
            assert!(p.prepare(A, &j, &code).is_err());
            assert!(
                p.prepare_address(
                    Addresses {
                        output: A.output + 4,
                        ..A
                    },
                    op,
                    push,
                    &j,
                    &code
                )
                .is_err()
            );
            assert!(p.prepare_address(A, op, &push[1..], &j, &code).is_err());
            assert!(p.prepare_address(A, op, push, &j, &code[16..]).is_err());
            let alias = Addresses {
                arguments: A.output,
                ..A
            };
            p.prepare_address(alias, op, push, &j, &code).unwrap();
            for field in 0..match op {
                Operation::Direct => 2,
                Operation::Publish => 3,
                Operation::Indirect => 1,
            } {
                for bad in [A.helper, A.helper_code + 8] {
                    let prev = words[field];
                    words[field] = bad;
                    let a = Addresses {
                        output: words[0],
                        ..A
                    };
                    let data = words.map(u64::to_le_bytes);
                    let raw = &data.as_flattened()[..op.push_bytes()];
                    assert!(
                        p.address_template(a, op, raw)
                            .and_then(|j| p.prepare_address(a, op, raw, &j, &code))
                            .is_err()
                    );
                    words[field] = prev;
                }
            }
        }
    }
    assert!(Plan::address(65, 1).is_err());
    assert!(Plan::address(1, 65536).is_err());
}
