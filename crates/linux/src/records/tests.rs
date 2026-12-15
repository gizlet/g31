//! No command submission needed: inspect actual subgroup code, the complete
//! v7 job image, and the immutable mapping graph supplied to the ioctl.
use super::*;
use crate::{Status, submit::faults};
mod ballot;
mod dots;
mod templates;

fn mapping(handle: u32) -> Mapping {
    Mapping {
        file: 41,
        handle,
        generation: u64::from(handle) + 90,
        gpu_va: (64 << 20) + u64::from(handle) * 4096,
        size: 4096,
        reservation: u64::from(handle),
        bda: false,
    }
}

#[test]
fn subgroup_preloads_and_graph_cover_full_rows_for_all_local_sizes() {
    let (job, code) = (mapping(7), mapping(11));
    for local in 1..=64 {
        for groups in [1, 3, 251, 65535] {
            let grid = Dispatch1D::new(groups, local).unwrap();
            let launch = Launch {
                grid,
                offset: 12,
                program: Program::Subgroup,
            };
            let n = u64::from(groups) * u64::from(local) * 32;
            let size = n + 12;
            let target = Mapping {
                size,
                gpu_va: (1 << 32) - size,
                bda: true,
                ..mapping(2)
            };
            let base = target.gpu_va + 12;
            assert_eq!(launch.span(target).unwrap(), (base, n));
            let image = subgroup::job(job.gpu_va, code.gpu_va, grid, base).unwrap();
            let binary = subgroup::code(grid);
            let word = |i: usize| u32::from_le_bytes(image[i..i + 4].try_into().unwrap());
            assert_eq!(word(208), 0x2000);
            assert_eq!(word(240), 0x9080);
            assert_eq!(word(36) >> 28, local.next_power_of_two().ilog2());
            assert_eq!(&image[320..328], &base.to_le_bytes());
            assert!(image[328..].iter().all(|&b| b == 0));
            assert!(
                binary[binary.len() - PREFETCH_PADDING..]
                    .iter()
                    .all(|&b| b == 0)
            );
            let (mut space, chain) = launch.graph(job, code, target, &binary, &image).unwrap();
            assert!(!chain.uses_bda);
            space
                .insert(Mapping {
                    bda: true,
                    ..mapping(60)
                })
                .unwrap();
            let checked = space.check(&chain).unwrap();
            assert_eq!(checked.jc(), job.gpu_va);
            assert_eq!(checked.handles(), [2, 7, 11]);
            assert_eq!(checked.generations(), [92, 97, 101]);
            for missing in [[2, 7], [2, 11], [7, 11]] {
                assert!(checked.verify_handles(41, &missing).is_err());
            }
            space.remove(target.bo()).unwrap();
            space
                .insert(Mapping {
                    generation: target.generation + 1,
                    ..target
                })
                .unwrap();
            assert!(space.check(&chain).is_err());
            for tail in [1, 12] {
                assert!(
                    launch
                        .graph(
                            job,
                            code,
                            Mapping {
                                size: size - tail,
                                ..target
                            },
                            &binary,
                            &image
                        )
                        .is_err()
                );
            }
            assert!(
                Launch {
                    offset: 16,
                    ..launch
                }
                .span(Mapping {
                    size: size + 4,
                    ..target
                })
                .is_err()
            );
        }
    }
}

#[test]
fn subgroup_rejects_relocated_swapped_and_damaged_images_before_freeze() {
    let (job, code, dst) = (mapping(10), mapping(11), mapping(2));
    let grid = Dispatch1D::new(3, 7).unwrap();
    let launch = Launch {
        grid,
        offset: 4,
        program: Program::Subgroup,
    };
    let shader = subgroup::code(grid);
    let image = subgroup::job(job.gpu_va, code.gpu_va, grid, dst.gpu_va + 4).unwrap();
    let valid = |job, code, dst, bin: &[u8], image: &[u8; COMPUTE_BYTES]| {
        launch
            .graph(job, code, dst, bin, image)
            .is_ok_and(|(s, c)| s.check(&c).is_ok())
    };
    assert!(valid(job, code, dst, &shader, &image));
    let swapped = Dispatch1D::new(7, 3).unwrap();
    assert!(!valid(job, code, dst, &subgroup::code(swapped), &image));
    assert!(!valid(
        job,
        code,
        dst,
        &shader,
        &subgroup::job(job.gpu_va, code.gpu_va, swapped, dst.gpu_va + 4).unwrap()
    ));
    for index in [
        0, 4, 8, 16, 17, 18, 20, 24, 32, 36, 40, 64, 112, 120, 176, 192, 208, 240, 241, 260, 264,
        320, 324, 328, 336, 340, 575,
    ] {
        let mut bad = image;
        bad[index] ^= 1;
        assert!(!valid(job, code, dst, &shader, &bad), "byte {index}");
    }
    for index in [0, shader.len() - PREFETCH_PADDING - 1, shader.len() - 1] {
        let mut bad = shader.clone();
        bad[index] ^= 1;
        assert!(!valid(job, code, dst, &bad, &image));
    }
    for bad in [
        Mapping { file: 42, ..dst },
        Mapping {
            handle: job.handle,
            ..dst
        },
        Mapping {
            gpu_va: code.gpu_va,
            ..dst
        },
        Mapping {
            generation: 0,
            ..dst
        },
    ] {
        assert!(!valid(job, code, bad, &shader, &image));
    }
    for bad in [
        Mapping {
            gpu_va: code.gpu_va + 16,
            ..code
        },
        Mapping { size: 128, ..code },
        Mapping { bda: true, ..code },
    ] {
        assert!(!valid(job, bad, dst, &shader, &image));
    }
}

#[test]
fn public_subgroup_preflight_blocks_foreign_failed_and_overflowing_inputs() {
    let d = faults::fixture();
    let other = faults::fixture();
    let dst = Buffer::retirement_fixture_at(&d, 7);
    let grid = Dispatch1D::new(3, 7).unwrap();
    let exact = dst.size() - 3 * 7 * 32;
    let reject =
        |d: &Device, at, deps: &[&Fence]| d.dispatch_subgroup(grid, &dst, at, deps).unwrap_err();
    for at in [1, exact + 4, exact + 12, u64::MAX - 3] {
        assert_eq!(reject(&d, at, &[]).kind(), io::ErrorKind::InvalidInput);
    }
    assert_eq!(reject(&other, 0, &[]).kind(), io::ErrorKind::InvalidInput);
    assert_eq!(
        reject(&d, exact, &[&faults::test_fence(&other, Status::Success)]).kind(),
        io::ErrorKind::InvalidInput
    );
    assert_eq!(
        reject(
            &d,
            exact,
            &[&faults::test_fence(&d, Status::Failed(libc::ECANCELED))]
        )
        .raw_os_error(),
        Some(libc::ECANCELED)
    );
    drop(dst.begin_image_write(None).unwrap());
    assert_eq!(reject(&d, exact, &[]).kind(), io::ErrorKind::InvalidInput);
}
