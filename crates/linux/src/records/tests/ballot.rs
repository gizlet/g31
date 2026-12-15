use super::*;

const BALLOT: BallotOperation = BallotOperation::Ballot { xor: 0xabcd_0000 };
const PACKED: BallotOperation = BallotOperation::Packed {
    xor: [
        0xff00_807f,
        0x9876_ffff,
        0x8000_7e01,
        0x8000_0000,
        0x6000_0007,
    ],
};

#[test]
fn both_row_shapes_check_guards_and_dynamic_launch_at_the_last_gpu_byte() {
    let (job, code) = (mapping(7), mapping(11));
    for (op, stride, guard, predicate) in [(BALLOT, 128, 52, 0xfa12_738f), (PACKED, 64, 32, 0)] {
        assert_eq!(op.stride(), stride);
        let shader = op.code();
        assert_eq!(shader.len() % 16, 0);
        assert!(
            shader[shader.len() - PREFETCH_PADDING..]
                .iter()
                .all(|&b| b == 0)
        );
        for local in 1..=64 {
            for groups in [1, 3, 65535] {
                let grid = Dispatch1D::new(groups, local).unwrap();
                // Lane 3 is always a valid ID, even for a partial last group.
                let params = [3, predicate];
                let launch = Launch {
                    program: Program::Ballot(op, params),
                    grid,
                    offset: 12,
                };
                let size = 12 + u64::from(local) * u64::from(groups) * stride;
                let dst = Mapping {
                    size,
                    gpu_va: (1 << 32) - size,
                    bda: true,
                    ..mapping(2)
                };
                let base = dst.gpu_va + 12;
                let image = op.job(job.gpu_va, code.gpu_va, grid, base, params).unwrap();
                assert_eq!(&image[240..244], &0x11000u32.to_le_bytes());
                assert_eq!(&image[320..328], &base.to_le_bytes());
                assert_eq!(
                    &image[328..336],
                    params.map(u32::to_le_bytes).as_flattened()
                );
                assert!(image[336..].iter().all(|&b| b == 0));
                let (mut space, chain) = launch.graph(job, code, dst, &shader, &image).unwrap();
                assert!(!chain.uses_bda);
                space
                    .insert(Mapping {
                        bda: true,
                        ..mapping(55)
                    })
                    .unwrap();
                let checked = space.check(&chain).unwrap();
                assert_eq!(checked.handles(), [2, 7, 11]);
                assert_eq!(checked.generations(), [92, 97, 101]);
                assert!(checked.verify_handles(41, &[7, 11]).is_err());
                assert!(checked.verify_handles(41, &[2, 7]).is_err());
                space.remove(dst.bo()).unwrap();
                space
                    .insert(Mapping {
                        generation: dst.generation + 1,
                        ..dst
                    })
                    .unwrap();
                assert!(space.check(&chain).is_err());
                for short in [1, guard] {
                    assert!(
                        launch
                            .graph(
                                job,
                                code,
                                Mapping {
                                    size: size - short,
                                    ..dst
                                },
                                &shader,
                                &image
                            )
                            .is_err()
                    );
                }
                let past = Launch {
                    offset: 16,
                    ..launch
                };
                assert!(
                    past.span(Mapping {
                        size: size + 4,
                        ..dst
                    })
                    .is_err()
                );
            }
        }
    }
}

#[test]
fn the_recording_cannot_change_preloads_shader_literals_or_source_words() {
    let (job, code, target) = (mapping(9), mapping(10), mapping(1));
    let grid = Dispatch1D::new(3, 7).unwrap();
    for op in [BALLOT, PACKED] {
        let changed = match op {
            BallotOperation::Ballot { xor } => BallotOperation::Ballot { xor: xor ^ 1 },
            BallotOperation::Packed { mut xor } => {
                xor[4] ^= 1;
                BallotOperation::Packed { xor }
            }
        };
        let launch = Launch {
            program: Program::Ballot(op, [2, 0]),
            grid,
            offset: 4,
        };
        let shader = op.code();
        let image = op
            .job(job.gpu_va, code.gpu_va, grid, target.gpu_va + 4, [2, 0])
            .unwrap();
        let valid = |j, c, b, bin: &[u8], record: &[u8; COMPUTE_BYTES]| {
            launch
                .graph(j, c, b, bin, record)
                .is_ok_and(|(s, q)| s.check(&q).is_ok())
        };
        assert!(valid(job, code, target, &shader, &image));
        assert!(!valid(job, code, target, &changed.code(), &image));
        assert!(!valid(
            job,
            code,
            target,
            &shader[..shader.len() - 16],
            &image
        ));
        for at in [
            0, 4, 8, 16, 17, 18, 20, 24, 32, 36, 40, 64, 112, 120, 176, 192, 208, 240, 241, 260,
            264, 320, 324, 328, 332, 336, 575,
        ] {
            let mut bad = image;
            bad[at] ^= 1;
            assert!(!valid(job, code, target, &shader, &bad), "word at {at}");
        }
        for bad in [
            Mapping {
                handle: job.handle,
                ..target
            },
            Mapping {
                generation: 0,
                ..target
            },
            Mapping { file: 42, ..target },
            Mapping {
                gpu_va: code.gpu_va,
                ..target
            },
        ] {
            assert!(!valid(job, code, bad, &shader, &image));
        }
    }
}

#[test]
fn ballot_refuses_malformed_inputs_before_bo_allocation() {
    let d = faults::fixture();
    let foreign = faults::fixture();
    let dst = Buffer::retirement_fixture_at(&d, 9);
    let grid = Dispatch1D::new(3, 7).unwrap();
    let bad_dep = faults::test_fence(&foreign, Status::Success);
    let failed = faults::test_fence(&d, Status::Failed(libc::ECANCELED));
    for op in [BALLOT, PACKED] {
        let exact = dst.size() - 21 * op.stride();
        let reject = |d: &Device, at, args, deps: &[&Fence]| {
            d.dispatch_ballot(op, grid, &dst, at, args, deps)
                .unwrap_err()
        };
        for at in [2, exact + 4, u64::MAX - 3] {
            assert_eq!(
                reject(&d, at, [1, 0], &[]).kind(),
                io::ErrorKind::InvalidInput
            );
        }
        for lane in [4, 7, 64, u32::MAX] {
            assert_eq!(
                reject(&d, exact, [lane, 0], &[]).kind(),
                io::ErrorKind::InvalidInput
            );
        }
        if matches!(op, BallotOperation::Packed { .. }) {
            assert_eq!(
                reject(&d, exact, [3, 1], &[]).kind(),
                io::ErrorKind::InvalidInput
            );
        }
        assert_eq!(
            reject(&foreign, exact, [3, 0], &[]).kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(
            reject(&d, exact, [3, 0], &[&bad_dep]).kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(
            reject(&d, exact, [3, 0], &[&failed]).raw_os_error(),
            Some(libc::ECANCELED)
        );
    }
    dst.begin_image_write(None).unwrap().complete();
}
