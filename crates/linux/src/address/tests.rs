use super::*;
use crate::{Status, submit::faults};
use std::io::ErrorKind;

fn mapping(handle: u32) -> Mapping {
    Mapping {
        file: 6,
        handle,
        generation: u64::from(handle) + 81,
        gpu_va: (32 << 20) + 4096 * u64::from(handle),
        size: 4096,
        reservation: u64::from(handle),
        bda: handle < 100,
    }
}

fn push(words: &[u64]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn input(op: Op, grid: Dispatch1D) -> Vec<u8> {
    let table = mapping(4).gpu_va + 4080;
    let first = mapping(8).gpu_va;
    let dst = mapping(2).gpu_va;
    let offset = 4096 - grid.output_bytes();
    match op {
        Op::Publish => push(&[table, first + 4092, dst + 4092]),
        Op::Direct => push(&[first + offset, dst + offset, 0xfeed_face_0000_0007]),
        Op::Indirect => push(&[table, 0xabcd_dcba_1234_5678]),
    }
}

#[test]
fn indirect_dispatch_joins_the_helper_and_every_address_generation() {
    let job = mapping(100);
    let code = mapping(101);
    let helper = mapping(102);
    let patch = mapping(103);
    let input_bo = mapping(104);
    let data = [mapping(4), mapping(2), mapping(8), mapping(9)];
    for op in [Op::Publish, Op::Direct, Op::Indirect] {
        let (local, groups) = if op == Op::Publish { (1, 1) } else { (7, 13) };
        let shape = g31_bifrost::indirect::Plan::address(local, groups).unwrap();
        let push = input(op, shape.grid());
        let binary = op.code();
        for args in [input_bo, data[1]] {
            let a = g31_bifrost::indirect::Addresses {
                helper: helper.gpu_va,
                helper_code: patch.gpu_va,
                consumer: job.gpu_va,
                consumer_code: code.gpu_va,
                arguments: args.gpu_va + 12,
                output: wide(&push, 0),
                sink: 0,
            };
            let direct = shape.address_template(a, op, &push).unwrap();
            let prepared = shape
                .prepare_address(a, op, &push, &direct, &binary)
                .unwrap();
            let graph = |offset, program| {
                let info = indirect::Patch {
                    expected: shape,
                    helper,
                    patch,
                    args,
                    offset,
                    prepared: &prepared,
                };
                Plan::new(6, op, shape.grid(), &push, &data)?.graph_with(
                    job,
                    code,
                    &binary,
                    &program,
                    Some(info),
                )
            };
            let (mut space, chain) = graph(12, direct).unwrap();
            assert!(chain.uses_bda);
            let checked = space.check(&chain).unwrap();
            assert_eq!(checked.jc(), helper.gpu_va);
            assert_eq!(checked.handles().len(), 8 + usize::from(args.handle == 104));
            assert!(graph(16, direct).is_err());
            let foreign = indirect::Patch {
                expected: g31_bifrost::indirect::Plan::address(local, 0).unwrap(),
                helper,
                patch,
                args,
                offset: 12,
                prepared: &prepared,
            };
            assert!(
                Plan::new(6, op, shape.grid(), &push, &data)
                    .unwrap()
                    .graph_with(job, code, &binary, &direct, Some(foreign))
                    .is_err()
            );
            for i in [
                0, 16, 24, 32, 36, 40, 112, 120, 176, 192, 320, 328, 352, 575,
            ] {
                let mut bad = direct;
                bad[i] ^= 1;
                assert!(graph(12, bad).is_err());
            }
            for m in [helper, patch, job, code, args, data[3]] {
                space.remove(m.bo()).unwrap();
                assert!(space.check(&chain).is_err());
                space.insert(m).unwrap();
                space.check(&chain).unwrap();
            }
        }
    }
}

#[test]
fn each_real_address_job_covers_control_and_all_candidate_generations() {
    let (job, code) = (mapping(100), mapping(101));
    // Candidate #25 is never present in the immediate fields. It shares
    // a dma-resv with #8 but remains a distinct GEM object.
    let extra = Mapping {
        reservation: 8,
        ..mapping(25)
    };
    let data = [extra, mapping(8), mapping(2), mapping(4)];
    for op in [Op::Publish, Op::Direct, Op::Indirect] {
        let grid = if op == Op::Publish {
            Dispatch1D::new(1, 1)
        } else {
            Dispatch1D::new(13, 7)
        }
        .unwrap();
        let payload = input(op, grid);
        let binary = op.code();
        let image = op.job(job.gpu_va, code.gpu_va, grid, &payload).unwrap();
        let plan = Plan::new(6, op, grid, &payload, &data).unwrap();
        let (mut space, chain) = plan.graph(job, code, &binary, &image).unwrap();
        assert!(chain.uses_bda);
        let checked = space.check(&chain).unwrap();
        assert_eq!(checked.jc(), job.gpu_va);
        assert_eq!(checked.handles(), [2, 4, 8, 25, 100, 101]);
        assert_eq!(checked.reservations().filter(|&r| r == 8).count(), 2);
        for i in 0..checked.handles().len() {
            let mut missing = checked.handles().to_vec();
            missing.swap_remove(i);
            assert!(checked.verify_handles(6, &missing).is_err());
        }
        assert!(checked.verify_handles(7, checked.handles()).is_err());
        space.remove(extra.bo()).unwrap();
        assert!(space.check(&chain).is_err());
        space
            .insert(Mapping {
                generation: extra.generation + 1,
                ..extra
            })
            .unwrap();
        assert!(space.check(&chain).is_err());
    }
}

#[test]
fn reject_changes_to_final_address_fields_grid_code_or_prefetch() {
    let (job, code) = (mapping(100), mapping(101));
    let data = [mapping(2), mapping(4), mapping(8)];
    for op in [Op::Publish, Op::Direct, Op::Indirect] {
        let grid = if op == Op::Publish {
            Dispatch1D::new(1, 1)
        } else {
            Dispatch1D::new(8, 3)
        }
        .unwrap();
        let payload = input(op, grid);
        let binary = op.code();
        let image = op.job(job.gpu_va, code.gpu_va, grid, &payload).unwrap();
        let valid = |job, code, shader: &[u8], bytes: &[u8; COMPUTE_BYTES]| {
            Plan::new(6, op, grid, &payload, &data)
                .and_then(|p| p.graph(job, code, shader, bytes))
                .is_ok_and(|(s, c)| s.check(&c).is_ok())
        };
        assert!(valid(job, code, &binary, &image));
        for offset in [
            0, 4, 8, 16, 17, 18, 20, 24, 32, 36, 40, 64, 112, 120, 176, 192, 208, 240, 260, 264,
            320, 324, 328, 332, 336, 340, 575,
        ] {
            let mut bad = image;
            bad[offset] ^= 1;
            assert!(!valid(job, code, &binary, &bad), "{op:?} byte {offset}");
        }
        for offset in [0, binary.len() - PREFETCH_PADDING - 1, binary.len() - 1] {
            let mut bad = binary.clone();
            bad[offset] ^= 1;
            assert!(!valid(job, code, &bad, &image));
        }
        assert!(!valid(job, code, &binary[..binary.len() - 16], &image));
        for control in [
            Mapping { file: 7, ..job },
            Mapping { handle: 8, ..job },
            Mapping {
                generation: 0,
                ..job
            },
            Mapping { size: 575, ..job },
            Mapping { bda: true, ..job },
        ] {
            assert!(!valid(control, code, &binary, &image));
        }
        for shader in [
            Mapping {
                handle: job.handle,
                ..code
            },
            Mapping { handle: 4, ..code },
            Mapping { bda: true, ..code },
            Mapping { size: 128, ..code },
            Mapping {
                gpu_va: code.gpu_va + 16,
                ..code
            },
        ] {
            assert!(!valid(job, shader, &binary, &image));
        }
    }
}

#[test]
fn push_references_must_fit_one_live_mapping_in_the_logical_device() {
    let data = [mapping(8), mapping(2), mapping(4)];
    let grid = Dispatch1D::new(1, 1).unwrap();
    let valid = |op, grid, p: &[u8], m: &[Mapping]| Plan::new(6, op, grid, p, m).is_ok();
    for op in [Op::Publish, Op::Direct, Op::Indirect] {
        let p = input(op, grid);
        assert!(valid(op, grid, &p, &data));
        assert!(!valid(op, grid, &p, &[]));
        assert!(!valid(op, grid, &p[1..], &data));
        for missing in [
            Mapping {
                file: 7,
                ..mapping(8)
            },
            Mapping {
                bda: false,
                ..mapping(8)
            },
            Mapping {
                generation: 0,
                ..mapping(8)
            },
            mapping(2),
            mapping(4),
            Mapping {
                gpu_va: mapping(4).gpu_va,
                ..mapping(8)
            },
        ] {
            assert!(!valid(op, grid, &p, &[missing, mapping(2), mapping(4)]));
        }
        let n = match op {
            Op::Publish => 3,
            Op::Direct => 2,
            Op::Indirect => 1,
        };
        for i in 0..n {
            for addr in [
                0,
                u64::MAX - 7,
                mapping(100).gpu_va,
                wide(&p, 8 * i) + 1,
                wide(&p, 8 * i) + 4,
            ] {
                let mut bad = p.clone();
                bad[i * 8..i * 8 + 8].copy_from_slice(&addr.to_le_bytes());
                assert!(!valid(op, grid, &bad, &data));
            }
        }
        let mut excess = vec![mapping(4); MAX_ADDRESS_BUFFERS + 1];
        excess[..3].copy_from_slice(&data);
        assert!(!valid(op, grid, &p, &excess));
    }
    assert!(!valid(
        Op::Publish,
        Dispatch1D::new(1, 2).unwrap(),
        &input(Op::Publish, grid),
        &data
    ));
    assert!(!valid(
        Op::Direct,
        Dispatch1D::new(2, 1).unwrap(),
        &input(Op::Direct, grid),
        &data
    ));
    let max = Dispatch1D::new(65535, 64).unwrap();
    assert!(!valid(Op::Indirect, max, &input(Op::Indirect, grid), &data));
    let a = Mapping {
        gpu_va: 1 << 28,
        size: max.output_bytes(),
        ..mapping(3)
    };
    let b = Mapping {
        gpu_va: (1 << 32) - max.output_bytes(),
        ..a
    };
    let b = Mapping {
        handle: 7,
        generation: 98,
        ..b
    };
    assert!(valid(
        Op::Direct,
        max,
        &push(&[a.gpu_va, b.gpu_va, 0]),
        &[a, b]
    ));
    assert!(!valid(
        Op::Direct,
        max,
        &push(&[a.gpu_va, b.gpu_va + 4, 0]),
        &[a, b]
    ));
}

fn registered(d: &Device, id: u32) -> Buffer {
    let b = Buffer::retirement_fixture_at(d, id);
    d.0.buffers.lock().unwrap().insert(id, Arc::downgrade(&b.0));
    b
}

#[test]
fn rejected_candidates_and_dependency_errors_precede_private_allocation() {
    let d = faults::fixture();
    let foreign = faults::fixture();
    // The fault fixture reserves handle 1 for its simulated producer.
    let first = registered(&d, 10);
    let second = registered(&d, 11);
    let other = registered(&foreign, 11);
    let unregistered = Buffer::retirement_fixture_at(&d, 3);
    assert_eq!(d.buffer_address(&first).unwrap(), first.gpu_va());
    assert!(d.buffer_address(&other).is_err());
    assert!(d.buffer_address(&unregistered).is_err());
    let grid = Dispatch1D::new(4, 2).unwrap();
    let payload = push(&[second.gpu_va(), first.gpu_va(), 0xFFFF_FFFF_0000_0003]);
    let submit = |buffers: &[&Buffer], deps: &[&Fence]| {
        d.dispatch_address(Op::Direct, grid, &payload, buffers, deps)
            .unwrap_err()
    };
    let args = [&first, &second];
    for list in [
        &[][..],
        &[&first],
        &[&second, &first, &first],
        &[&first, &other],
        &[&first, &unregistered],
    ] {
        assert_eq!(submit(list, &[]).kind(), ErrorKind::InvalidInput);
    }
    assert_eq!(
        submit(&args, &[&faults::test_fence(&foreign, Status::Success)]).kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        submit(
            &args,
            &[&faults::test_fence(&d, Status::Failed(libc::ECANCELED))]
        )
        .raw_os_error(),
        Some(libc::ECANCELED)
    );
    d.0.buffers
        .lock()
        .unwrap()
        .insert(first.handle(), Arc::downgrade(&second.0));
    assert_eq!(submit(&args, &[]).kind(), ErrorKind::InvalidInput);
    d.0.buffers
        .lock()
        .unwrap()
        .insert(first.handle(), Arc::downgrade(&first.0));
    drop(second.begin_image_write(None).unwrap());
    assert!(d.buffer_address(&second).is_err());
    assert_eq!(submit(&args, &[]).kind(), ErrorKind::InvalidInput);
    first.begin_image_write(None).unwrap().complete();
}

#[test]
fn self_referential_publication_keeps_every_address_edge_and_only_writes_the_table() {
    let d = faults::fixture();
    let table = Buffer::retirement_fixture_at(&d, 9);
    let alias = table.retirement_alias(&d, 3);
    let extra = Buffer::retirement_fixture_at(&d, 7);
    let buffers = [&table, &alias, &extra];
    let data = buffers.map(|b| Mapping {
        bda: true,
        ..b.mapping()
    });
    let job = Mapping {
        file: d.id(),
        ..mapping(100)
    };
    let code = Mapping {
        file: d.id(),
        ..mapping(101)
    };
    let grid = Dispatch1D::new(1, 1).unwrap();
    let base = table.gpu_va() + 8;
    for dst in [base, base + 12, alias.gpu_va() + 8] {
        let args = push(&[base, base, dst]);
        let plan = Plan::new(d.id(), Op::Publish, grid, &args, &data).unwrap();
        let mut writers = Vec::new();
        let ImageUse::Transfer(writer, None) = plan.access.usage(&buffers, &mut writers).unwrap()
        else {
            panic!()
        };
        assert_eq!(writer.handle(), table.handle());
        let image = Op::Publish
            .job(job.gpu_va, code.gpu_va, grid, &args)
            .unwrap();
        let (mut space, chain) = plan.graph(job, code, &Op::Publish.code(), &image).unwrap();
        assert_eq!(space.check(&chain).unwrap().handles(), [3, 7, 9, 100, 101]);
        space.remove(data[1].bo()).unwrap();
        assert!(space.check(&chain).is_err());
    }
    let absent = push(&[base, base, alias.gpu_va() + 8]);
    assert!(Plan::new(d.id(), Op::Publish, grid, &absent, &data[..1]).is_err());
}

#[test]
fn single_allocation_direct_supports_exact_or_disjoint_not_partial_overlap() {
    let d = faults::fixture();
    let b = registered(&d, 1);
    let mapping = Mapping {
        bda: true,
        ..b.mapping()
    };
    let grid = Dispatch1D::new(1, 7).unwrap();
    for (dest, ok) in [
        (0, true),
        (4, false),
        (24, false),
        (28, true),
        (4096 - 28, true),
    ] {
        let p = push(&[b.gpu_va(), b.gpu_va() + dest, 3]);
        let data = [mapping];
        let plan = Plan::new(d.id(), Op::Direct, grid, &p, &data).unwrap();
        let mut writers = Vec::new();
        let usage = plan.access.usage(&[&b], &mut writers);
        assert_eq!(matches!(usage, Ok(ImageUse::Transfer(_, None))), ok);
    }
}

#[test]
fn all_candidate_mappings_survive_shared_image_lease_deduplication() {
    let d = faults::fixture();
    let table = Buffer::retirement_fixture_at(&d, 9);
    let image = Buffer::retirement_fixture_at(&d, 7);
    let alias = image.retirement_alias(&d, 3);
    let buffers = [&table, &image, &alias];
    let mappings = buffers.map(|b| Mapping {
        bda: true,
        ..b.mapping()
    });
    let grid = Dispatch1D::new(2, 7).unwrap();
    let p = push(&[table.gpu_va() + 8, 31]);
    let op = Op::Indirect;
    let plan = Plan::new(d.id(), op, grid, &p, &mappings).unwrap();
    let mut writers = Vec::new();
    let ImageUse::Address(leases) = plan.access.usage(&buffers, &mut writers).unwrap() else {
        panic!()
    };
    assert_eq!(leases.len(), 2);
    assert!(leases[0].shares_image(&image) && leases[0].shares_image(&alias));
    let job = Mapping {
        file: d.id(),
        ..mapping(100)
    };
    let shader = Mapping {
        file: d.id(),
        ..mapping(101)
    };
    let image = op.job(job.gpu_va, shader.gpu_va, grid, &p).unwrap();
    let (space, chain) = plan.graph(job, shader, &op.code(), &image).unwrap();
    assert_eq!(space.check(&chain).unwrap().handles(), [3, 7, 9, 100, 101]);
}

#[test]
#[ignore = "release-mode CPU timing of descriptor encoding and final reference checks"]
fn address_graph_profile() {
    use std::{hint::black_box, time::Instant};
    let (job, code) = (mapping(9000), mapping(9001));
    for (op, n, batch) in [
        (Op::Direct, 2, 256),
        (Op::Publish, 3, 256),
        (Op::Indirect, 4, 256),
        (Op::Indirect, 64, 32),
        (Op::Indirect, 256, 8),
        (Op::Indirect, 1024, 2),
        (Op::Indirect, 4096, 1),
    ] {
        let mut handles = vec![8, 2, 4];
        handles.truncate(n);
        if n > 3 {
            handles.extend(10..10 + (n - 3) as u32);
        }
        let mut data: Vec<_> = handles
            .iter()
            .map(|&h| Mapping {
                bda: true,
                ..mapping(h)
            })
            .collect();
        let grid = if op == Op::Publish {
            Dispatch1D::new(1, 1)
        } else {
            Dispatch1D::new(3, 7)
        }
        .unwrap();
        let p = input(op, grid);
        let mut expected = handles;
        expected.extend([job.handle, code.handle]);
        expected.sort_unstable();
        let build = |mappings: &[Mapping]| {
            let plan = Plan::new(6, op, grid, &p, mappings).unwrap();
            let binary = op.code();
            let image = op.job(job.gpu_va, code.gpu_va, grid, &p).unwrap();
            let (space, chain) = plan.graph(job, code, &binary, &image).unwrap();
            let checked = space.check(&chain).unwrap();
            assert_eq!(checked.handles(), expected);
            black_box(checked.jc());
        };
        for _ in 0..4 {
            build(&data)
        }
        let mut raw = Vec::with_capacity(31);
        for _ in 0..31 {
            data.rotate_left(1);
            let start = Instant::now();
            for _ in 0..batch {
                build(black_box(&data));
            }
            raw.push(start.elapsed().as_nanos() / batch);
        }
        eprintln!(
            "graph op={op:?} candidates={n} handles={} ns={raw:?}",
            expected.len()
        );
    }
}

#[test]
fn maximum_candidate_count_includes_every_mapping_even_if_not_pushed() {
    let candidates: Vec<_> = (1..=MAX_ADDRESS_BUFFERS as u32)
        .rev()
        .map(|n| Mapping {
            bda: true,
            ..mapping(n)
        })
        .collect();
    let (job, code) = (mapping(9000), mapping(9001));
    let grid = Dispatch1D::new(16, 64).unwrap();
    let op = Op::Indirect;
    let p = push(&[candidates[0].gpu_va + 8, 0xdead_beef_1234_5678]);
    let image = op.job(job.gpu_va, code.gpu_va, grid, &p).unwrap();
    let plan = Plan::new(6, op, grid, &p, &candidates).unwrap();
    let (space, chain) = plan.graph(job, code, &op.code(), &image).unwrap();
    let checked = space.check(&chain).unwrap();
    let expected: Vec<_> = (1..=MAX_ADDRESS_BUFFERS as u32)
        .chain([9000, 9001])
        .collect();
    assert_eq!(checked.handles(), expected);
}
