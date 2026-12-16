use super::*;
use crate::Status;
use crate::submit::faults::{fixture, test_fence};

fn bo(handle: u32) -> Mapping {
    Mapping {
        file: 7,
        handle,
        generation: handle.into(),
        reservation: handle.into(),
        gpu_va: u64::from(handle + 1) << 24,
        size: 4096,
        bda: false,
    }
}

const ADD: AtomicProgram = AtomicProgram {
    op: AtomicOperation::Add,
    step: 0xffff_fffd,
    compare: 0,
    return_values: false,
};

#[test]
fn unsigned_replacement_of_either_comparison_field_is_rejected() {
    use AtomicOperation::{Max, Min, SignedMax, SignedMin};
    let job = bo(1);
    let shader = bo(2);
    let grid = Dispatch1D::new(3, 5).unwrap();
    let output = Output {
        grid,
        target: bo(3),
        offset: 20,
        range: 64,
    };
    for (op, other) in [(SignedMin, Min), (SignedMax, Max)] {
        for return_values in [false, true] {
            let signed = AtomicProgram {
                op,
                return_values,
                ..ADD
            };
            let unsigned = AtomicProgram {
                op: other,
                ..signed
            };
            let (base, bytes) = span(signed, output).unwrap();
            assert_eq!(bytes, if return_values { 64 } else { 4 });
            let image = signed.job(job.gpu_va, shader.gpu_va, grid, base).unwrap();
            assert_eq!(
                image,
                unsigned.job(job.gpu_va, shader.gpu_va, grid, base).unwrap()
            );
            let code = signed.code();
            let (space, chain) = graph(signed, output, job, shader, &image, &code).unwrap();
            space.check(&chain).unwrap();
            assert!(graph(unsigned, output, job, shader, &image, &code).is_err());
            let mut changed = 0;
            for (i, (&a, b)) in code.iter().zip(unsigned.code()).enumerate() {
                if a != b {
                    changed += 1;
                    let mut wrong = code.clone();
                    wrong[i] = b;
                    assert!(graph(signed, output, job, shader, &image, &wrong).is_err());
                }
            }
            assert_eq!(changed, 1 + usize::from(return_values));
        }
    }
}

#[test]
fn the_last_counter_word_allows_the_full_grid_without_return_storage() {
    let job = bo(1);
    let shader = bo(2);
    let target = Mapping {
        gpu_va: (1 << 32) - 4096,
        ..bo(3)
    };
    for local in 1..=64 {
        let grid = Dispatch1D::new(65535, local).unwrap();
        let output = Output {
            grid,
            target,
            offset: 4092,
            range: 4,
        };
        let (base, bytes) = span(ADD, output).unwrap();
        assert_eq!((base, bytes), (0xffff_fffc, 4));
        let image = ADD.job(job.gpu_va, shader.gpu_va, grid, base).unwrap();
        let (space, chain) = graph(ADD, output, job, shader, &image, &ADD.code()).unwrap();
        let checked = space.check(&chain).unwrap();
        assert_eq!(checked.handles(), [1, 2, 3]);
        assert_eq!(checked.jc(), job.gpu_va);
        assert!(
            span(
                AtomicProgram {
                    return_values: true,
                    ..ADD
                },
                output
            )
            .is_err()
        );
    }
}

#[test]
fn binding_template_code_and_private_writeback_are_checked_as_one_dispatch() {
    let job = bo(1);
    let shader = bo(2);
    let grid = Dispatch1D::new(3, 5).unwrap();
    let output = Output {
        grid,
        target: bo(3),
        offset: 20,
        range: 64,
    };
    let program = AtomicProgram {
        op: AtomicOperation::CompSwap,
        compare: 0x8000_0000,
        return_values: true,
        ..ADD
    };
    let (base, bytes) = span(program, output).unwrap();
    assert_eq!((base, bytes), (bo(3).gpu_va + 20, 64));
    let mut image = program.job(job.gpu_va, shader.gpu_va, grid, base).unwrap();
    let mut code = program.code();
    let check = |out, job, image: &Job, code: &[u8]| graph(program, out, job, shader, image, code);
    check(output, job, &image, &code).unwrap();
    for changed in [
        Output {
            offset: 24,
            ..output
        },
        Output {
            range: 63,
            ..output
        },
        Output {
            grid: Dispatch1D::new(5, 3).unwrap(),
            ..output
        },
        Output {
            target: Mapping { size: 83, ..bo(3) },
            ..output
        },
    ] {
        assert!(check(changed, job, &image, &code).is_err());
    }
    for changed in [
        Mapping {
            generation: 0,
            ..job
        },
        Mapping { size: 575, ..job },
        Mapping { handle: 3, ..job },
        Mapping {
            reservation: shader.reservation,
            ..job
        },
        Mapping { bda: true, ..job },
        Mapping { file: 11, ..job },
    ] {
        assert!(check(output, changed, &image, &code).is_err());
    }
    for i in 0..code.len() {
        code[i] ^= 1;
        assert!(check(output, job, &image, &code).is_err());
        code[i] ^= 1;
    }
    let mut done = image;
    done[0] = 1;
    check_direct(&image, &done).unwrap();
    for i in 0..COMPUTE_BYTES {
        done[i] ^= 1;
        assert!(check_direct(&image, &done).is_err(), "completion {i}");
        done[i] ^= 1;
        image[i] ^= 1;
        assert!(check(output, job, &image, &code).is_err(), "template {i}");
        image[i] ^= 1;
    }
}

#[test]
fn invalid_ranges_foreign_buffers_and_failed_sources_stop_before_allocation() {
    let d = fixture();
    let grid = Dispatch1D::new(2, 4).unwrap();
    let dst = Buffer::retirement_fixture_at(&d, 1);
    let args = Buffer::retirement_fixture_at(&d, 2);
    let foreign = Buffer::retirement_fixture_at(&fixture(), 3);
    let alias = dst.retirement_alias(&d, 4);
    let failed = Buffer::retirement_fixture_at(&d, 5);
    drop(failed.begin_image_write(None).unwrap());
    let reject = |result: io::Result<Fence>| {
        assert!(matches!(result,Err(e) if e.kind()==io::ErrorKind::InvalidInput))
    };
    for (dest, offset, range) in [
        (&foreign, 0, 4),
        (&failed, 0, 4),
        (&dst, 1, 8),
        (&dst, 4092, 5),
        (&dst, u64::MAX - 3, 8),
        (&dst, 0, 3),
    ] {
        reject(d.dispatch_atomic(ADD, grid, dest, offset, range, &[]));
        reject(d.dispatch_atomic_indirect(ADD, 4, dest, offset, range, &args, 0, &[]));
    }
    for (source, off) in [
        (&foreign, 0),
        (&failed, 0),
        (&dst, 0),
        (&alias, 0),
        (&args, 1),
        (&args, 4088),
        (&args, u64::MAX - 3),
    ] {
        reject(d.dispatch_atomic_indirect(ADD, 4, &dst, 0, 4, source, off, &[]));
    }
    for local in [0, 65] {
        reject(d.dispatch_atomic_indirect(ADD, local, &dst, 0, 4, &args, 0, &[]));
    }
    let bad = AtomicProgram { compare: 1, ..ADD };
    reject(d.dispatch_atomic(bad, grid, &dst, 0, 4, &[]));
    reject(d.dispatch_atomic_indirect(bad, 4, &dst, 0, 4, &args, 0, &[]));
    reject(d.dispatch_atomic(
        AtomicProgram {
            return_values: true,
            ..ADD
        },
        grid,
        &dst,
        0,
        35,
        &[],
    ));
    let dep = test_fence(&fixture(), Status::Active);
    reject(d.dispatch_atomic(ADD, grid, &dst, 0, 4, &[&dep]));
    reject(d.dispatch_atomic_indirect(ADD, 4, &dst, 0, 4, &args, 0, &[&dep]));
    for b in [&dst, &args] {
        b.begin_image_write(None).unwrap().complete();
    }
}

#[test]
fn guarded_atomic_job_references_the_counter_and_exact_private_suffix() {
    let program = AtomicProgram {
        return_values: true,
        ..ADD
    };
    let grid = Dispatch1D::new(17, 7).unwrap();
    let (job, shader, target, sink) = (bo(1), bo(2), bo(3), bo(4));
    let guard = Guarded::new(grid, 35).unwrap();
    let out = Output {
        grid,
        target,
        offset: 20,
        range: 35,
    };
    let code = guard.code(program).unwrap();
    let image = guard
        .job(
            program,
            job.gpu_va,
            shader.gpu_va,
            target.gpu_va + 20,
            sink.gpu_va,
        )
        .unwrap();
    let check = |image: &Job, sink| graph_sink(program, out, job, shader, image, &code, sink);
    let (mut space, chain) = check(&image, Some(sink)).unwrap();
    assert_eq!(space.check(&chain).unwrap().handles(), [1, 2, 3, 4]);
    assert_eq!(graph::load(&image, 344), sink.gpu_va);
    assert_eq!(graph::load(&image, 352), 7);
    space.remove(sink.bo()).unwrap();
    assert!(space.check(&chain).is_err());
    for at in [320, 328, 340, 344, 348, 352, 356] {
        let mut changed = image;
        changed[at] ^= 4;
        assert!(check(&changed, Some(sink)).is_err());
        changed[0] = 1;
        assert!(check_direct(&image, &changed).is_err());
    }
    assert!(check(&image, None).is_err());
    for wrong in [
        Mapping {
            size: guard.sink_bytes() - 1,
            ..sink
        },
        Mapping {
            generation: 0,
            ..sink
        },
        Mapping { file: 8, ..sink },
        Mapping { bda: true, ..sink },
        Mapping {
            gpu_va: sink.gpu_va + 4,
            ..sink
        },
        Mapping {
            reservation: target.reservation,
            ..sink
        },
        Mapping {
            handle: job.handle,
            ..sink
        },
    ] {
        assert!(check(&image, Some(wrong)).is_err());
    }
}

#[test]
fn vk_short_binding_and_foreign_arguments_are_checked_before_substitution() {
    let d = fixture();
    let grid = Dispatch1D::new(3, 7).unwrap();
    let dst = Buffer::retirement_fixture_at(&d, 1);
    let args = Buffer::retirement_fixture_at(&d, 2);
    let foreign = Buffer::retirement_fixture_at(&fixture(), 3);
    let reject =
        |r: io::Result<Fence>| assert!(matches!(r,Err(e) if e.kind()==io::ErrorKind::InvalidInput));
    for (bo, offset, range) in [
        (&dst, 0, 0),
        (&dst, 4096, 1),
        (&dst, 1, 3),
        (&foreign, 0, 2),
    ] {
        reject(d.dispatch_atomic_vk(ADD, grid, bo, offset, range, true, &[]));
        reject(d.dispatch_atomic_indirect_vk(ADD, 7, bo, offset, range, true, &args, 0, &[]));
    }
    for n in 1..=3 {
        reject(d.dispatch_atomic_vk(ADD, grid, &dst, 0, n, false, &[]));
        for robust in [false, true] {
            for (scope, at) in [(&args, 1), (&args, 4088), (&foreign, 0)] {
                reject(d.dispatch_atomic_indirect_vk(ADD, 7, &dst, 0, n, robust, scope, at, &[]));
            }
        }
    }
    for b in [&dst, &args] {
        b.begin_image_write(None).unwrap().complete();
    }
}
