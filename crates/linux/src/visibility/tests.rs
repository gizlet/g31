use super::*;
use crate::submit::faults;
use g31_bifrost::{COMPUTE_BYTES, isa::PREFETCH_PADDING};
use g31_execution::Mapping;

fn mapping(n: u32) -> Mapping {
    Mapping {
        file: 5,
        handle: n,
        generation: 100 + u64::from(n),
        gpu_va: (64 << 20) + 4096 * u64::from(n),
        size: 4096,
        reservation: u64::from(n),
        bda: false,
    }
}

#[test]
fn each_typed_step_has_a_separate_root_shader_and_exact_ssbo_tail() {
    assert_eq!(steps(true), [Step::Payload, Step::Release]);
    assert_eq!(steps(false), [Step::Acquire, Step::Observe]);
    for (groups, local) in [(1, 1), (13, 7), (65535, 64)] {
        let grid = Dispatch1D::new(groups, local).unwrap();
        let params = [0xdead_beef, 0x7654_3210, u32::MAX];
        let size = 12 + u64::from(groups) * u64::from(local) * 16;
        let dst = Mapping {
            gpu_va: (1 << 32) - size,
            size,
            bda: true,
            ..mapping(1)
        };
        let base = dst.gpu_va + 12;
        for step in steps(true).into_iter().chain(steps(false)) {
            let launch = Launch {
                grid,
                offset: 12,
                program: Program::Visibility(step, params),
            };
            let h = 10 + 2 * step as u32;
            let job = mapping(h);
            let code = mapping(h + 1);
            let image = step
                .job(job.gpu_va, code.gpu_va, grid, base, params)
                .unwrap();
            let shader = step.code();
            let (mut space, chain) = launch.graph(job, code, dst, &shader, &image).unwrap();
            assert!(!chain.uses_bda);
            // An address-enabled allocation does not make the operation a
            // physical-pointer dispatch, or import unrelated allocations.
            space
                .insert(Mapping {
                    bda: true,
                    ..mapping(44)
                })
                .unwrap();
            let checked = space.check(&chain).unwrap();
            assert_eq!(checked.jc(), job.gpu_va);
            assert_eq!(checked.handles(), [1, h, h + 1]);
            assert!(checked.verify_handles(5, &[h, h + 1]).is_err());
            assert!(checked.verify_handles(5, &[1, h]).is_err());
            assert_eq!(&image[320..328], &base.to_le_bytes());
            assert_eq!(
                &image[328..340],
                params.map(u32::to_le_bytes).as_flattened()
            );
            space.remove(dst.bo()).unwrap();
            space
                .insert(Mapping {
                    generation: dst.generation + 1,
                    ..dst
                })
                .unwrap();
            assert!(space.check(&chain).is_err());
            assert!(
                launch
                    .graph(
                        job,
                        code,
                        Mapping {
                            size: size - 1,
                            ..dst
                        },
                        &shader,
                        &image
                    )
                    .is_err()
            );
        }
    }
}

#[test]
fn swapped_steps_code_damage_and_malformed_commands_fail_closed() {
    let (job, code, dst) = (mapping(2), mapping(3), mapping(4));
    let grid = Dispatch1D::new(29, 5).unwrap();
    let params = [1, 2, 0];
    for step in steps(false).into_iter().chain(steps(true)) {
        let launch = Launch {
            grid,
            offset: 8,
            program: Program::Visibility(step, params),
        };
        let shader = step.code();
        let image = step
            .job(job.gpu_va, code.gpu_va, grid, dst.gpu_va + 8, params)
            .unwrap();
        let valid = |a, b, c, program: &[u8], descriptor: &[u8; COMPUTE_BYTES]| {
            launch
                .graph(a, b, c, program, descriptor)
                .is_ok_and(|(space, chain)| space.check(&chain).is_ok())
        };
        assert!(valid(job, code, dst, &shader, &image));
        for other in steps(false).into_iter().chain(steps(true)) {
            assert_eq!(valid(job, code, dst, &other.code(), &image), other == step);
        }
        for at in [0, 16, shader.len() - PREFETCH_PADDING - 1, shader.len() - 1] {
            let mut bad = shader.clone();
            bad[at] ^= 1;
            assert!(!valid(job, code, dst, &bad, &image));
        }
        for at in [
            0, 4, 8, 16, 17, 18, 20, 24, 32, 36, 40, 64, 112, 120, 176, 192, 208, 240, 260, 264,
            320, 324, 328, 332, 336, 340, 575,
        ] {
            let mut bad = image;
            bad[at] ^= 1;
            assert!(
                !valid(job, code, dst, &shader, &bad),
                "{step:?} offset {at}"
            );
        }
        for bad in [
            Mapping { file: 4, ..dst },
            Mapping {
                generation: 0,
                ..dst
            },
            Mapping { handle: 2, ..dst },
            Mapping { handle: 3, ..dst },
        ] {
            assert!(!valid(job, code, bad, &shader, &image));
        }
        for bad in [
            Mapping { size: 575, ..job },
            Mapping {
                handle: code.handle,
                ..job
            },
            Mapping { bda: true, ..job },
        ] {
            assert!(!valid(bad, code, dst, &shader, &image));
        }
        for bad in [
            Mapping { size: 128, ..code },
            Mapping {
                gpu_va: code.gpu_va + 16,
                ..code
            },
            Mapping { bda: true, ..code },
        ] {
            assert!(!valid(job, bad, dst, &shader, &image));
        }
    }
}

#[test]
fn producer_and_consumer_reject_foreign_unaligned_or_short_writes_before_allocation() {
    let d = faults::fixture();
    let other = faults::fixture();
    let dst = Buffer::retirement_fixture_at(&d, 5);
    let grid = Dispatch1D::new(3, 7).unwrap();
    let exact = dst.size() - 21 * 16;
    let foreign = faults::test_fence(&other, crate::Status::Success);
    for producer in [false, true] {
        let reject = |d: &Device, offset, deps: &[&Fence]| {
            assert_eq!(
                d.dispatch_visibility(producer, grid, &dst, offset, [0; 3], deps)
                    .unwrap_err()
                    .kind(),
                io::ErrorKind::InvalidInput
            );
        };
        reject(&other, 0, &[]);
        reject(&d, exact, &[&foreign]);
        for at in [2, exact + 4, u64::MAX - 3] {
            reject(&d, at, &[]);
        }
    }
    dst.begin_image_write(None).unwrap().complete();
}
