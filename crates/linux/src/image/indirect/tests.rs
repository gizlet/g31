use super::*;
use g31_bifrost::image::Expr::*;

fn bo(handle: u32) -> Mapping {
    Mapping {
        file: 1,
        handle,
        generation: handle as u64,
        reservation: handle as u64,
        gpu_va: u64::from(handle + 1) << 24,
        size: 4096,
        bda: false,
    }
}

fn pair() -> Pair {
    Pair {
        helper: bo(1),
        patch: bo(2),
        args: bo(3),
        args_offset: 4084,
    }
}

fn maps() -> Maps {
    Maps {
        job: bo(4),
        code: bo(5),
        dst: bo(6),
        scratch: Some(bo(7)),
    }
}

fn kernel() -> ImageStoreKernel {
    ImageStoreKernel::new(&[Load(0), Uniform(0), Mul(0, 1)], [2, 1, 0, 1]).unwrap()
}
fn launch(kernel: &ImageStoreKernel) -> Launch<'_> {
    Launch {
        kernel,
        grid: ImageStoreGrid::new([4, 4], [4, 2]).unwrap(),
        words: &[0x3e80_0000],
        source: Some(Plane {
            bo: bo(8),
            offset: 64,
            size: [6, 3],
            stride: 32,
        }),
        offset: 128,
        size: [13, 7],
        stride: 64,
    }
}

fn build(pair: Pair, l: Launch<'_>, m: Maps) -> (Prepared, v7::Prepared) {
    let direct = l.prepare(m).unwrap();
    let prepared = Plan::new([4, 2], l.size)
        .unwrap()
        .prepare(pair.addresses(m).unwrap(), &direct)
        .unwrap();
    (direct, prepared)
}
fn encoded<'a>(direct: &'a Prepared, p: &'a v7::Prepared) -> Images<'a> {
    Images {
        helper: p.helper(),
        consumer: p.consumer(),
        shader: direct.code(),
        patch: v7::kernel().unwrap(),
    }
}

#[test]
fn both_stages_close_over_the_actual_planes_commands_and_executable_bos() {
    let k = kernel();
    let store = ImageStoreKernel::new(&[Uniform(0)], [0; 4]).unwrap();
    for sink in [false, true] {
        let mut m = maps();
        if !sink {
            m.scratch = None;
        }
        for source in [None, Some(8), Some(3)] {
            let mut l = launch(&k);
            l.size = if sink { [13, 7] } else { [16, 8] };
            l.source = source.map(|handle| Plane {
                bo: bo(handle),
                ..l.source.unwrap()
            });
            for shader in [&k, &store] {
                if source.is_some() && !shader.reads_image() {
                    continue;
                }
                l.kernel = shader;
                let mut pair = pair();
                if source == Some(3) {
                    pair.args_offset = 64;
                } // Overlapping immutable inputs.
                let (d, p) = build(pair, l, m);
                let (space, chain) = pair.graph(l, m, encoded(&d, &p)).unwrap();
                let checked = space.check(&chain).unwrap();
                assert_eq!(checked.jc(), pair.helper.gpu_va);
                let mut handles = vec![1, 2, 3, 4, 5, 6];
                if sink {
                    handles.push(7);
                }
                if source == Some(8) {
                    handles.push(8);
                }
                assert_eq!(checked.handles(), handles);
                for (i, &h) in handles.iter().enumerate() {
                    assert_eq!(checked.generations()[i], bo(h).generation);
                    assert_eq!(checked.gpu_vas()[i], bo(h).gpu_va);
                    assert_eq!(checked.sizes()[i], bo(h).size);
                }
                let ptr = |at| u64::from_le_bytes(p.helper()[at..at + 8].try_into().unwrap());
                assert_eq!(ptr(24), m.job.gpu_va);
                assert_eq!(ptr(320), m.job.gpu_va + 16);
                assert_eq!(ptr(328), pair.args.gpu_va + pair.args_offset);
                assert_eq!(d.refs().source.map(|s| s.bytes), source.map(|_| 88));
                assert_eq!(d.refs().scratch.map(|s| s.bytes), sink.then_some(148));
                assert_eq!(d.refs().output.bytes, if sink { 436 } else { 512 });
            }
        }
    }
}

#[test]
fn aliases_that_keep_addresses_valid_are_still_rejected() {
    let k = kernel();
    let l = launch(&k);
    let m = maps();
    let a = pair();
    let (d, p) = build(a, l, m);
    let invalid = |q: Pair, m: Maps| q.graph(l, m, encoded(&d, &p)).is_err();
    let src = l.source.unwrap().bo;
    for data in [m.job, m.code, m.dst, m.scratch.unwrap(), src] {
        for change in [false, true] {
            let alter = |mut b: Mapping| {
                if change {
                    b.handle = data.handle;
                } else {
                    b.reservation = data.reservation;
                }
                b
            };
            assert!(invalid(
                Pair {
                    helper: alter(a.helper),
                    ..a
                },
                m
            ));
            assert!(invalid(
                Pair {
                    patch: alter(a.patch),
                    ..a
                },
                m
            ));
            if data != src {
                assert!(invalid(
                    Pair {
                        args: alter(a.args),
                        ..a
                    },
                    m
                ));
            }
        }
    }
    for bad in [
        Mapping { file: 2, ..a.args },
        Mapping {
            size: 4095,
            ..a.args
        },
        Mapping {
            generation: 0,
            ..a.args
        },
        Mapping {
            gpu_va: u64::MAX - 3,
            ..a.args
        },
    ] {
        assert!(invalid(Pair { args: bad, ..a }, m));
    }
    for i in [1, 4085, 4088, u64::MAX - 3] {
        assert!(invalid(
            Pair {
                args_offset: i,
                ..a
            },
            m
        ));
    }
    for bad in [
        Mapping {
            size: 575,
            ..a.helper
        },
        Mapping {
            bda: true,
            ..a.helper
        },
    ] {
        assert!(invalid(Pair { helper: bad, ..a }, m));
    }
    assert!(invalid(
        Pair {
            patch: Mapping {
                size: 16,
                ..a.patch
            },
            ..a
        },
        m
    ));
    assert!(invalid(
        a,
        Maps {
            scratch: Some(Mapping { size: 147, ..bo(7) }),
            ..m
        }
    ));
    assert!(invalid(
        a,
        Maps {
            code: Mapping {
                bda: true,
                ..m.code
            },
            ..m
        }
    ));
}

#[test]
fn an_armed_pair_cannot_reuse_old_descriptors_uniforms_or_either_program() {
    let k = kernel();
    let l = launch(&k);
    let m = maps();
    let a = pair();
    let (d, p) = build(a, l, m);
    for change in [
        Launch { words: &[1], ..l },
        Launch { offset: 64, ..l },
        Launch { size: [14, 7], ..l },
        Launch {
            grid: ImageStoreGrid::new([5, 4], [4, 2]).unwrap(),
            ..l
        },
        Launch { source: None, ..l },
    ] {
        assert!(a.graph(change, m, encoded(&d, &p)).is_err());
    }
    for i in [
        0, 16, 20, 24, 32, 40, 112, 120, 176, 192, 240, 320, 328, 384, 416, 575,
    ] {
        let mut helper = *p.helper();
        helper[i] ^= 1;
        let mut consumer = *p.consumer();
        consumer[i] ^= 1;
        for malformed in [
            Images {
                helper: &helper,
                ..encoded(&d, &p)
            },
            Images {
                consumer: &consumer,
                ..encoded(&d, &p)
            },
        ] {
            assert!(a.graph(l, m, malformed).is_err(), "byte {i}");
        }
    }
    let mut patch = v7::kernel().unwrap().to_vec();
    let mut shader = d.code().to_vec();
    patch[0] ^= 1;
    shader[0] ^= 1;
    assert!(
        a.graph(
            l,
            m,
            Images {
                patch: &patch,
                ..encoded(&d, &p)
            }
        )
        .is_err()
    );
    assert!(
        a.graph(
            l,
            m,
            Images {
                shader: &shader,
                ..encoded(&d, &p)
            }
        )
        .is_err()
    );
    assert!(
        a.graph(
            l,
            m,
            Images {
                consumer: d.job(),
                ..encoded(&d, &p)
            }
        )
        .is_err()
    );
}

#[test]
fn audit_reads_only_the_two_private_records_and_distinguishes_zero_from_failure() {
    let k = kernel();
    let l = launch(&k);
    let m = maps();
    let (_, p) = build(pair(), l, m);
    let mut helper = *p.helper();
    helper[0] = 1;
    let mut consumer = *p.consumer();
    consumer[0] = 1;
    let mut zero = consumer;
    zero[16] = 3;
    let mut fault = zero;
    fault[35] = 0x80;
    let mut executed = consumer;
    executed[16] = 9;
    let partial = Launch {
        grid: ImageStoreGrid::new([2, 3], [4, 2]).unwrap(),
        ..l
    }
    .prepare(Maps { scratch: None, ..m })
    .unwrap();
    executed[32..40].copy_from_slice(&partial.job()[32..40]);
    let mut corrupt = executed;
    corrupt[384] ^= 4;
    for (image, value) in [
        (consumer, None),
        (zero, Some(false)),
        (fault, None),
        (executed, Some(true)),
        (corrupt, None),
    ] {
        let result = OnceLock::new();
        let mut reads = vec![];
        let checked = audit(&p, &result, |i, out| {
            reads.push(i);
            *out = [helper, image][i];
            Ok(())
        });
        assert_eq!(reads, [0, 1]);
        assert_eq!(checked.is_ok(), value.is_some());
        assert_eq!(result.get().copied(), value);
    }
    for fail in [0, 1] {
        let result = OnceLock::new();
        assert!(
            audit(&p, &result, |i, out| {
                if i == fail {
                    return Err(io::ErrorKind::TimedOut.into());
                }
                *out = helper;
                Ok(())
            })
            .is_err()
        );
        assert!(result.get().is_none());
    }
}
