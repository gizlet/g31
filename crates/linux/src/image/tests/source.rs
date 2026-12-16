use super::*;

fn reader() -> ImageStoreKernel {
    ImageStoreKernel::new(
        &[Load(0), Load(1), Load(2), Uniform(0), Mul(2, 3)],
        [4, 1, 0, 3],
    )
    .unwrap()
}

fn view() -> Plane {
    Plane {
        bo: mapping(5),
        offset: 128,
        size: [6, 3],
        stride: 32,
    }
}
#[test]
fn the_read_view_tracks_its_own_pitch_offset_and_dispatch_intersection() {
    let k = reader();
    for sink in [true, false] {
        let m = Maps {
            scratch: sink.then(|| mapping(4)),
            ..maps()
        };
        let base = Launch {
            size: if sink { [13, 7] } else { [16, 8] },
            ..launch(&k)
        };
        let unbound = base.prepare(m).unwrap();
        assert_eq!(unbound.refs().source, None);
        check(base, m, unbound.job(), unbound.code()).unwrap();
        for (src, bytes) in [
            (view(), 88),
            (
                Plane {
                    size: [25, 12],
                    stride: 128,
                    ..view()
                },
                7 * 128 + 64,
            ),
        ] {
            let l = Launch {
                source: Some(src),
                ..base
            };
            let p = l.prepare(m).unwrap();
            let read = p.refs().source.unwrap();
            assert_eq!(read.va, src.bo.gpu_va + 128);
            assert_eq!(read.bytes, bytes);
            let (space, chain) = l.graph(m, p.job(), p.code()).unwrap();
            let checked = space.check(&chain).unwrap();
            let handles: &[u32] = if sink {
                &[1, 2, 3, 4, 5]
            } else {
                &[1, 2, 3, 5]
            };
            assert_eq!(checked.handles(), handles);
            assert_eq!(checked.gpu_vas().last(), Some(&src.bo.gpu_va));
            assert_eq!(checked.generations().last(), Some(&src.bo.generation));
            assert_eq!(checked.reservations().last(), Some(src.bo.reservation));
            assert!(base.graph(m, p.job(), p.code()).is_err());
            assert!(l.graph(m, unbound.job(), unbound.code()).is_err());
            assert!(l.graph(m, p.job(), unbound.code()).is_err());
            for i in SOURCE_OFFSET..SOURCE_OFFSET + 32 {
                let mut image = *p.job();
                image[i] ^= 1;
                assert!(l.graph(m, &image, p.code()).is_err());
            }
        }
    }
}

#[test]
fn forged_source_or_truncated_final_row_fails_before_submission() {
    let k = reader();
    let src = view();
    let m = maps();
    let l = Launch {
        source: Some(src),
        ..launch(&k)
    };
    let p = l.prepare(m).unwrap();
    let verify = |s: Plane| {
        Launch {
            source: Some(s),
            ..l
        }
        .graph(m, p.job(), p.code())
    };
    for other in [m.job, m.code, m.dst, m.scratch.unwrap()] {
        for bo in [
            Mapping {
                handle: other.handle,
                ..src.bo
            },
            Mapping {
                reservation: other.reservation,
                ..src.bo
            },
            Mapping {
                gpu_va: other.gpu_va,
                ..src.bo
            },
        ] {
            assert!(verify(Plane { bo, ..src }).is_err());
        }
    }
    for bo in [
        Mapping { file: 2, ..src.bo },
        Mapping {
            generation: 0,
            ..src.bo
        },
        Mapping {
            size: 215,
            ..src.bo
        },
        Mapping {
            gpu_va: u64::MAX - 64,
            ..src.bo
        },
    ] {
        assert!(verify(Plane { bo, ..src }).is_err());
    }
    let tight = Plane {
        bo: Mapping {
            size: 216,
            ..src.bo
        },
        ..src
    };
    let (space, chain) = verify(tight).unwrap();
    space.check(&chain).unwrap();
    for bad in [
        Plane { offset: 130, ..src },
        Plane { offset: 132, ..src },
        Plane {
            offset: 4096,
            ..src
        },
        Plane {
            size: [5, 3],
            ..src
        },
        Plane {
            size: [6, 0],
            ..src
        },
        Plane {
            size: [u32::MAX, 1],
            ..src
        },
        Plane { stride: 20, ..src },
        Plane { stride: 30, ..src },
        Plane { stride: 36, ..src },
    ] {
        assert!(verify(bad).is_err());
    }
    let write_only = kernel();
    assert!(
        Launch {
            kernel: &write_only,
            ..l
        }
        .prepare(m)
        .is_err()
    );
}
