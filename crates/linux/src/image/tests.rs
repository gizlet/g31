use super::*;
use g31_bifrost::image::{Expr::*, OUTPUT_OFFSET, SCRATCH_OFFSET};
mod source;

fn kernel() -> ImageStoreKernel {
    ImageStoreKernel::new(
        &[
            X,
            Y,
            Uniform(0),
            Mul(0, 2),
            Mul(1, 2),
            Literal(1f32.to_bits()),
        ],
        [3, 4, 2, 5],
    )
    .unwrap()
}

const WORDS: [u32; 1] = [0.125f32.to_bits()];
fn launch(k: &ImageStoreKernel) -> Launch<'_> {
    Launch {
        kernel: k,
        grid: ImageStoreGrid::new([4; 2], [4, 2]).unwrap(),
        words: &WORDS,
        source: None,
        offset: 64,
        size: [13, 7],
        stride: 64,
    }
}
fn mapping(handle: u32) -> Mapping {
    Mapping {
        file: 1,
        handle,
        generation: handle.into(),
        reservation: handle.into(),
        gpu_va: u64::from(handle + 1) << 24,
        size: 4096,
        bda: false,
    }
}
fn maps() -> Maps {
    Maps {
        job: mapping(1),
        code: mapping(2),
        dst: mapping(3),
        scratch: Some(mapping(4)),
    }
}
fn check(l: Launch<'_>, m: Maps, job: &[u8], code: &[u8]) -> io::Result<Vec<u32>> {
    let (space, chain) = l.graph(m, job, code)?;
    let checked = space.check(&chain).map_err(io::Error::other)?;
    assert_eq!(checked.file(), m.job.file);
    assert_eq!(
        checked.handles(),
        if m.scratch.is_some() {
            &[1u32, 2, 3, 4][..]
        } else {
            &[1u32, 2, 3][..]
        }
    );
    for (i, &id) in checked.handles().iter().enumerate() {
        assert_eq!(checked.generations()[i], u64::from(id));
        assert_eq!(checked.gpu_vas()[i], mapping(id).gpu_va);
    }
    Ok(checked.handles().to_vec())
}

#[test]
fn full_partial_and_padded_grids_include_only_the_actual_images() {
    let k = kernel();
    for (size, written, sink) in [
        ([13, 7], 436, 148),
        ([16, 8], 512, 0),
        ([16, 12], 512, 0),
        ([16, 6], 384, 128),
        ([15, 8], 508, 32),
    ] {
        let l = Launch { size, ..launch(&k) };
        let mut m = maps();
        if sink == 0 {
            m.scratch = None;
        }
        let p = l.prepare(m).unwrap();
        assert_eq!(p.refs().output.bytes, written);
        assert_eq!(p.refs().output.va, m.dst.gpu_va + 64);
        assert_eq!(p.refs().scratch.map_or(0, |s| s.bytes), sink);
        check(l, m, p.job(), p.code()).unwrap();
    }
}

#[test]
fn every_relocation_shader_instruction_and_preload_is_checked_after_encoding() {
    let k = kernel();
    let l = launch(&k);
    let m = maps();
    let p = l.prepare(m).unwrap();
    let mut job = *p.job();
    let mut code = p.code().to_vec();
    check(l, m, &job, &code).unwrap();
    for i in 0..COMPUTE_BYTES {
        job[i] ^= 1;
        assert!(l.graph(m, &job, &code).is_err(), "job byte {i}");
        job[i] ^= 1;
    }
    for i in 0..code.len() {
        code[i] ^= 1;
        assert!(l.graph(m, &job, &code).is_err(), "code byte {i}");
        code[i] ^= 1;
    }
    let different = ImageStoreKernel::new(&[X, Y, Uniform(0)], [1, 0, 1, 2]).unwrap();
    for other in [
        Launch {
            kernel: &different,
            ..l
        },
        Launch { words: &[0], ..l },
        Launch { offset: 68, ..l },
        Launch { stride: 68, ..l },
        Launch { size: [12, 7], ..l },
        Launch {
            grid: ImageStoreGrid::new([2, 4], [8, 2]).unwrap(),
            ..l
        },
    ] {
        assert!(other.graph(m, &job, &code).is_err());
    }
    let mut forged = job;
    forged[OUTPUT_OFFSET..OUTPUT_OFFSET + 8]
        .copy_from_slice(&job[SCRATCH_OFFSET..SCRATCH_OFFSET + 8]);
    assert!(l.graph(m, &forged, &code).is_err());
    assert!(l.graph(m, &job[..575], &code).is_err());
    assert!(l.graph(m, &job, &code[..code.len() - 1]).is_err());
}

#[test]
fn no_hidden_sinks_foreign_owners_or_range_truncation() {
    let k = kernel();
    let l = launch(&k);
    let m = maps();
    let p = l.prepare(m).unwrap();
    let sink = m.scratch.unwrap();
    for bad in [
        Maps { scratch: None, ..m },
        Maps {
            job: Mapping { size: 575, ..m.job },
            ..m
        },
        Maps {
            code: Mapping {
                size: 256,
                ..m.code
            },
            ..m
        },
        Maps {
            code: Mapping {
                size: 4095,
                ..m.code
            },
            ..m
        },
        Maps {
            dst: Mapping { size: 499, ..m.dst },
            ..m
        },
        Maps {
            dst: Mapping { file: 2, ..m.dst },
            ..m
        },
        Maps {
            dst: Mapping {
                generation: 0,
                ..m.dst
            },
            ..m
        },
        Maps {
            scratch: Some(Mapping { size: 147, ..sink }),
            ..m
        },
        Maps {
            scratch: Some(Mapping {
                gpu_va: sink.gpu_va + 64,
                ..sink
            }),
            ..m
        },
        Maps {
            scratch: Some(Mapping { file: 2, ..sink }),
            ..m
        },
        Maps {
            job: Mapping { gpu_va: 0, ..m.job },
            ..m
        },
        Maps {
            code: Mapping {
                gpu_va: 0x03ff_ffff,
                ..m.code
            },
            ..m
        },
    ] {
        assert!(l.graph(bad, p.job(), p.code()).is_err());
    }
    // A 13x7 image needs 436 bytes after the 64-byte view offset.
    // Do not require the final row's unwritten trailing padding.
    let tight = Maps {
        dst: Mapping { size: 500, ..m.dst },
        scratch: Some(Mapping { size: 148, ..sink }),
        ..m
    };
    check(l, tight, p.job(), p.code()).unwrap();
    for bad_offset in [1, u64::MAX, m.dst.size, m.dst.size + 4] {
        assert!(
            Launch {
                offset: bad_offset,
                ..l
            }
            .validate(m.dst)
            .is_err()
        );
    }
    let plain = Launch { size: [16, 8], ..l };
    assert!(plain.prepare(m).is_err());
    let exact = Maps { scratch: None, ..m };
    let p = plain.prepare(exact).unwrap();
    let mut dangling = *p.job();
    dangling[SCRATCH_OFFSET..SCRATCH_OFFSET + 8].copy_from_slice(&sink.gpu_va.to_le_bytes());
    assert!(plain.graph(exact, &dangling, p.code()).is_err());
}

#[test]
fn every_pair_of_job_roles_rejects_shared_handles_reservations_and_overlapping_vas() {
    let k = kernel();
    let l = launch(&k);
    let m = maps();
    let p = l.prepare(m).unwrap();
    let roles = [m.job, m.code, m.dst, m.scratch.unwrap()];
    for (i, &original) in roles.iter().enumerate() {
        for (j, &other) in roles.iter().enumerate() {
            if i == j {
                continue;
            }
            for forged in [
                Mapping {
                    handle: other.handle,
                    ..original
                },
                Mapping {
                    reservation: other.reservation,
                    ..original
                },
                Mapping {
                    gpu_va: other.gpu_va,
                    ..original
                },
            ] {
                let mut changed = roles;
                changed[i] = forged;
                let [job, code, dst, scratch] = changed;
                assert!(
                    l.graph(
                        Maps {
                            job,
                            code,
                            dst,
                            scratch: Some(scratch)
                        },
                        p.job(),
                        p.code()
                    )
                    .is_err()
                );
            }
        }
    }
}
