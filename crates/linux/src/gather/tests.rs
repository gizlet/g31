//! Real v7 descriptors and graph checks with synthetic mappings. No DRM fd.
use super::*;

fn map(handle: u32) -> Mapping {
    Mapping {
        file: 30,
        handle,
        generation: 10 + u64::from(handle),
        reservation: u64::from(handle),
        gpu_va: u64::from(4 + handle) << 24,
        size: 65536,
        bda: false,
    }
}
fn public() -> Buffers {
    Buffers {
        indices: map(1),
        vertices: map(2),
        scratch: map(3),
    }
}
fn request() -> VertexGather {
    VertexGather {
        index_offset: 6,
        vertex_offset: 16,
        vertex_bytes: 48,
        width: 2,
        count: 3,
        base: -1,
        attribute: 4,
        stride: 8,
        robust: true,
    }
}

#[test]
fn exact_armed_windows_cover_u16_u32_aliases_and_empty_attributes() {
    let (job, code) = (map(4), map(5));
    for width in [2, 4] {
        for count in [3, 6, 3048, 3066] {
            for shared in [false, true] {
                let mut m = public();
                if shared {
                    m.vertices = m.indices;
                }
                for size in [1, 7, 8, 11, 12, 32, 48] {
                    let r = VertexGather {
                        width,
                        count,
                        index_offset: m.indices.size - u64::from(width * count),
                        vertex_bytes: size,
                        ..request()
                    };
                    let p = m.prepare(r, job, code).unwrap();
                    assert_eq!(
                        p.indices().va + p.indices().bytes,
                        m.indices.gpu_va + m.indices.size
                    );
                    assert_eq!(
                        p.stream(),
                        Span {
                            va: m.scratch.gpu_va + 64,
                            bytes: u64::from(count) * 8
                        }
                    );
                    assert_eq!(p.status().bytes, u64::from(count) * 4);
                    let expected = (size >= 12).then(|| Span {
                        va: m.vertices.gpu_va + 20,
                        bytes: (size - 4) / 8 * 8,
                    });
                    assert_eq!(p.vertices(), expected);
                    let (mut space, chain) = m.graph(r, job, code, &p).unwrap();
                    let checked = space.check(&chain).unwrap();
                    assert_eq!(checked.jc(), job.gpu_va);
                    assert!(!checked.cycle_count());
                    let read = expected.is_some() && !shared;
                    assert_eq!(
                        checked.handles(),
                        if read {
                            &[1, 2, 3, 4, 5][..]
                        } else {
                            &[1, 3, 4, 5]
                        }
                    );
                    for b in [m.indices, m.scratch, job, code]
                        .into_iter()
                        .chain(read.then_some(m.vertices))
                    {
                        space.remove(b.bo()).unwrap();
                        assert!(space.check(&chain).is_err());
                        let recycled = Mapping {
                            generation: b.generation + 1,
                            ..b
                        };
                        space.insert(recycled).unwrap();
                        assert!(space.check(&chain).is_err());
                        space.remove(recycled.bo()).unwrap();
                        space.insert(b).unwrap();
                    }
                }
            }
        }
    }
}

#[test]
fn final_descriptor_rejects_unrelated_or_out_of_bounds_bindings() {
    let (job, code) = (map(4), map(5));
    let r = request();
    let m = public();
    let p = m.prepare(r, job, code).unwrap();
    for changed in [
        VertexGather {
            index_offset: r.index_offset + 2,
            ..r
        },
        VertexGather {
            vertex_offset: r.vertex_offset + 4,
            ..r
        },
        VertexGather { robust: false, ..r },
        VertexGather {
            width: 4,
            index_offset: 12,
            ..r
        },
        VertexGather { count: 6, ..r },
    ] {
        assert!(m.graph(changed, job, code, &p).is_err());
    }
    for bad in [
        VertexGather {
            index_offset: u64::MAX - 1,
            ..r
        },
        VertexGather {
            index_offset: m.indices.size - 4,
            ..r
        },
        VertexGather {
            vertex_offset: u64::MAX - 3,
            ..r
        },
        VertexGather {
            vertex_bytes: 0,
            ..r
        },
        VertexGather {
            vertex_bytes: m.vertices.size,
            ..r
        },
        VertexGather {
            vertex_offset: 3,
            ..r
        },
        VertexGather {
            count: u32::MAX,
            ..r
        },
    ] {
        assert!(m.prepare(bad, job, code).is_err());
    }
    for wrong in [
        Buffers {
            vertices: Mapping {
                generation: m.indices.generation + 1,
                ..m.indices
            },
            ..m
        },
        Buffers {
            vertices: Mapping {
                file: 99,
                ..m.vertices
            },
            ..m
        },
        Buffers {
            scratch: Mapping {
                size: SCRATCH_BYTES - 1,
                ..m.scratch
            },
            ..m
        },
        Buffers {
            scratch: Mapping {
                reservation: m.indices.reservation,
                ..m.scratch
            },
            ..m
        },
        Buffers {
            scratch: Mapping {
                gpu_va: m.vertices.gpu_va,
                ..m.scratch
            },
            ..m
        },
        Buffers {
            scratch: Mapping {
                bda: true,
                ..m.scratch
            },
            ..m
        },
        Buffers {
            indices: Mapping {
                generation: 0,
                ..m.indices
            },
            ..m
        },
    ] {
        assert!(wrong.prepare(r, job, code).is_err());
    }
    assert!(m.prepare(r, m.scratch, code).is_err());
    assert!(m.prepare(r, job, Mapping { size: 256, ..code }).is_err());
}

#[test]
fn malformed_postflight_size_never_reads_job_or_scratch() {
    let p = public().prepare(request(), map(4), map(5)).unwrap();
    for size in [
        0,
        63,
        64,
        87,
        SCRATCH_BYTES as usize - 1,
        SCRATCH_BYTES as usize + 1,
    ] {
        let mut bytes = vec![0; size];
        assert!(verify(&p, &mut bytes, |_| unreachable!(), |_, _| unreachable!()).is_err());
    }
}

#[test]
fn publication_checks_only_the_header_guards_and_status_words() {
    let m = public();
    for robust in [false, true] {
        for count in [3, 3048, 3066] {
            let r = VertexGather {
                count,
                robust,
                ..request()
            };
            let p = m.prepare(r, map(4), map(5)).unwrap();
            let mut data = vec![0u8; SCRATCH_BYTES as usize];
            p.initialize(&mut data).unwrap();
            let at = (p.status().va - m.scratch.gpu_va) as usize;
            let end = at + p.status().bytes as usize;
            let after = (STREAM_OFFSET + p.stream().bytes) as usize;
            let mut job = *p.job();
            job[0] = 1;
            let check = |bytes: &[u8], job: &[u8], fail: usize| {
                let mut arena = vec![0xcc; bytes.len()];
                let mut reads = vec![];
                let result = verify(
                    &p,
                    &mut arena,
                    |out| {
                        if fail == 1 {
                            return Err(io::ErrorKind::WouldBlock.into());
                        }
                        out.copy_from_slice(job);
                        Ok(())
                    },
                    |off, out| {
                        let start = off as usize;
                        let end = start + out.len();
                        assert!(end <= 64 || start >= after);
                        reads.push(start..end);
                        if fail == reads.len() + 1 {
                            return Err(io::ErrorKind::WouldBlock.into());
                        }
                        out.copy_from_slice(&bytes[start..end]);
                        Ok(())
                    },
                );
                assert!(arena[64..after].iter().all(|&b| b == 0xcc));
                if fail == 0 {
                    assert_eq!(reads, [0..64, after..bytes.len()]);
                }
                result
            };
            assert!(check(&data, &job, 0).is_err());
            data[at..end].fill(0);
            data[64..after].fill(0xff);
            check(&data, &job, 0).unwrap();
            assert!(check(&data, p.job(), 0).is_err());
            for k in 1..=3 {
                assert!(check(&data, &job, k).is_err());
            }
            for i in [0, 8, 63, after, at - 1, end, data.len() - 1] {
                data[i] ^= 1;
                assert!(check(&data, &job, 0).is_err());
                data[i] ^= 1;
            }
            data[end - 4] = 1;
            assert_eq!(check(&data, &job, 0).is_ok(), robust);
            data[end - 4] = 2;
            assert!(check(&data, &job, 0).is_err());
        }
    }
}
