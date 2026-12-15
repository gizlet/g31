use super::*;

fn shapes() -> impl Iterator<Item = DotShape> {
    [8, 16, 32]
        .into_iter()
        .flat_map(|width| (2..=4).map(move |n| DotShape::new(width, n).unwrap()))
}

#[test]
fn nine_templates_are_independent_of_grid_and_operands_and_never_uploaded_by_reference() {
    let tables = Templates::new();
    assert_eq!(tables.dots.len(), 9);
    let start = std::sync::Barrier::new(6);
    std::thread::scope(|scope| {
        for thread in 0..6 {
            let (tables, start) = (&tables, &start);
            scope.spawn(move || {
                let params = [0x7fff_ffff ^ thread; 9];
                let grid = Dispatch1D::new(thread + 1, 64 - thread).unwrap();
                start.wait();
                for shape in shapes() {
                    let launch = Launch {
                        grid,
                        offset: 4 * u64::from(thread),
                        program: Program::Dot(shape, &params[..shape.push_words()]),
                    };
                    let template = tables.get(launch);
                    assert!(matches!(template, Cow::Borrowed(_)));
                    assert_eq!(template.as_ptr(), tables.get(launch).as_ptr());
                    assert_eq!(template.as_ref(), shape.code());
                    let mut scratch = [0; DOT_STAGING_BYTES];
                    let private = launch.stage(&mut scratch);
                    assert!(matches!(private, Cow::Borrowed(_)));
                    assert_ne!(private.as_ptr(), TEMPLATES.get(launch).as_ptr());
                    assert_eq!(private, template);
                    scratch[0] ^= 1;
                    assert_ne!(scratch[0], template[0]);
                    assert_eq!(launch.stage(&mut scratch), template);
                }
            });
        }
    });
    assert!(tables.dots.iter().all(|s| s.get().is_some()));
    assert!(tables.visibility.iter().all(|s| s.get().is_none()));
    assert!(tables.subgroups.iter().all(|s| s.get().is_none()));
}

#[test]
fn all_shapes_check_exact_operands_guard_span_and_mapping_lifetime() {
    let (job, code) = (mapping(7), mapping(11));
    for shape in shapes() {
        let program = shape.code();
        let words = shape.push_words();
        for local in 1..=64 {
            for groups in [1, 65535] {
                let grid = Dispatch1D::new(groups, local).unwrap();
                let params: Vec<_> = (0..words as u32)
                    .map(|i| (groups << 16) | (local << 8) | i)
                    .collect();
                let launch = Launch {
                    grid,
                    offset: 12,
                    program: Program::Dot(shape, &params),
                };
                let bytes = u64::from(groups) * u64::from(local) * 32;
                let end = 1u64 << 32;
                let dst = Mapping {
                    gpu_va: end - bytes - 12,
                    size: bytes + 12,
                    bda: true,
                    ..mapping(2)
                };
                assert_eq!(launch.span(dst).unwrap(), (end - bytes, bytes));
                let image = launch.image(job.gpu_va, code.gpu_va, end - bytes).unwrap();
                let read = |at| u32::from_le_bytes(image[at..at + 4].try_into().unwrap());
                assert_eq!(read(240), 0x1000 | (2 + words as u32 / 2) << 15);
                for (i, &p) in params.iter().enumerate() {
                    assert_eq!(read(328 + 4 * i), p);
                }
                assert!(image[328 + 4 * words..].iter().all(|&b| b == 0));
                let (mut space, chain) = launch.graph(job, code, dst, &program, &image).unwrap();
                let checked = space.check(&chain).unwrap();
                assert_eq!(checked.handles(), [2, 7, 11]);
                assert_eq!(checked.generations(), [92, 97, 101]);
                for missing in [[2, 7], [2, 11], [7, 11]] {
                    assert!(checked.verify_handles(41, &missing).is_err());
                }
                space.remove(dst.bo()).unwrap();
                space
                    .insert(Mapping {
                        generation: dst.generation + 1,
                        ..dst
                    })
                    .unwrap();
                assert!(space.check(&chain).is_err());
                for short in [1, 8] {
                    assert!(
                        launch
                            .span(Mapping {
                                size: dst.size - short,
                                ..dst
                            })
                            .is_err()
                    );
                }
                assert!(
                    launch
                        .span(Mapping {
                            gpu_va: dst.gpu_va + 4,
                            ..dst
                        })
                        .is_err()
                );
            }
        }
    }
}

#[test]
fn every_byte_of_the_image_program_and_prefetch_tail_is_authenticated() {
    let (job, code, dst) = (mapping(7), mapping(11), mapping(2));
    for shape in shapes() {
        let params = [0x1234_5678; 9];
        let grid = Dispatch1D::new(3, 7).unwrap();
        let launch = Launch {
            grid,
            offset: 12,
            program: Program::Dot(shape, &params[..shape.push_words()]),
        };
        let mut image = launch
            .image(job.gpu_va, code.gpu_va, dst.gpu_va + 12)
            .unwrap();
        let mut shader = shape.code();
        let valid = |j, c, dst, bytes: &[u8], data: &[u8; COMPUTE_BYTES]| {
            launch
                .graph(j, c, dst, bytes, data)
                .is_ok_and(|(space, chain)| space.check(&chain).is_ok())
        };
        assert!(valid(job, code, dst, &shader, &image));
        for at in 0..shader.len() {
            shader[at] ^= 1;
            assert!(
                !valid(job, code, dst, &shader, &image),
                "instruction byte {at}"
            );
            shader[at] ^= 1;
        }
        for at in 0..image.len() {
            image[at] ^= 1;
            assert!(!valid(job, code, dst, &shader, &image), "job byte {at}");
            image[at] ^= 1;
        }
        assert!(!valid(job, code, dst, &shader[..shader.len() - 16], &image));
        assert!(!valid(
            job,
            Mapping { size: 512, ..code },
            dst,
            &shader,
            &image
        ));
        for bad in [
            Mapping {
                generation: 0,
                ..dst
            },
            Mapping {
                handle: code.handle,
                ..dst
            },
            Mapping { file: 42, ..dst },
            Mapping {
                gpu_va: job.gpu_va,
                ..dst
            },
        ] {
            assert!(!valid(job, code, bad, &shader, &image));
        }
    }
}

#[test]
fn invalid_dot_dispatch_is_rejected_before_private_bo_or_lease_allocation() {
    let d = faults::fixture();
    let foreign = faults::fixture();
    let dst = Buffer::retirement_fixture_at(&d, 9);
    let grid = Dispatch1D::new(3, 7).unwrap();
    let at = dst.size() - 3 * 7 * 32;
    let wrong = faults::test_fence(&foreign, Status::Success);
    let failed = faults::test_fence(&d, Status::Failed(libc::ECANCELED));
    for shape in shapes() {
        let reject = |device: &Device, offset, count, deps: &[&Fence]| {
            device
                .dispatch_dot(shape, grid, &dst, offset, &[5; 10][..count], deps)
                .unwrap_err()
        };
        let n = shape.push_words();
        for words in [0, n - 1, n + 1] {
            assert_eq!(
                reject(&d, at, words, &[]).kind(),
                io::ErrorKind::InvalidInput
            );
        }
        for offset in [2, at + 4, u64::MAX - 3] {
            assert_eq!(
                reject(&d, offset, n, &[]).kind(),
                io::ErrorKind::InvalidInput
            );
        }
        assert_eq!(
            reject(&foreign, at, n, &[]).kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(
            reject(&d, at, n, &[&wrong]).kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(
            reject(&d, at, n, &[&failed]).raw_os_error(),
            Some(libc::ECANCELED)
        );
        dst.begin_image_write(None).unwrap().complete();
    }
}
