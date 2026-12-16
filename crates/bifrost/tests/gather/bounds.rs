use super::*;

fn plan(robust: bool) -> Plan {
    Plan::new(2, 3, 0, 4, 12, robust).unwrap()
}

#[test]
fn reject_invalid_input_shapes_and_exhausted_addresses_before_encoding() {
    for (width, count, attribute, stride) in [
        (1, 3, 0, 8),
        (8, 3, 0, 8),
        (4, 0, 0, 8),
        (4, 2, 0, 8),
        (4, 4, 0, 8),
        (2, MAX_VERTICES + 3, 0, 8),
        (2, u32::MAX, 0, 8),
        (2, 3, 2048, 8),
        (4, 3, 0, 2),
        (2, 3, 0, 2052),
    ] {
        assert!(Plan::new(width, count, 0, attribute, stride, true).is_err());
    }
    for robust in [false, true] {
        let plan = plan(robust);
        for a in [
            Addresses {
                job: DEFAULT.job + 1,
                ..DEFAULT
            },
            Addresses {
                code: DEFAULT.code + 4,
                ..DEFAULT
            },
            Addresses {
                scratch: DEFAULT.scratch + 4,
                ..DEFAULT
            },
            Addresses {
                code: 0x0aff_fff0,
                ..DEFAULT
            },
            Addresses {
                job: LIMIT - 512,
                ..DEFAULT
            },
            Addresses {
                scratch: LIMIT - SCRATCH_BYTES + 64,
                ..DEFAULT
            },
            Addresses {
                indices: Span {
                    va: DEFAULT.indices.va,
                    bytes: 5,
                },
                ..DEFAULT
            },
            Addresses {
                indices: Span {
                    va: LIMIT - 6,
                    bytes: 7,
                },
                ..DEFAULT
            },
            Addresses {
                indices: Span {
                    va: DEFAULT.indices.va + 1,
                    bytes: 64,
                },
                ..DEFAULT
            },
            Addresses {
                indices: Span {
                    va: u64::MAX - 1,
                    bytes: 6,
                },
                ..DEFAULT
            },
            Addresses {
                vertices: Span {
                    va: DEFAULT.vertices.va,
                    bytes: 0,
                },
                ..DEFAULT
            },
            Addresses {
                vertices: Span {
                    va: DEFAULT.vertices.va + 2,
                    bytes: 32,
                },
                ..DEFAULT
            },
            Addresses {
                vertices: Span {
                    va: LIMIT - 4,
                    bytes: 5,
                },
                ..DEFAULT
            },
            Addresses {
                vertices: Span { va: 1, bytes: 64 },
                ..DEFAULT
            },
        ] {
            assert!(plan.prepare(a).is_err(), "{a:?}");
        }
        let q = Plan::new(4, 3, 0, 3, 8, robust).unwrap();
        let vertices = Span {
            va: DEFAULT.vertices.va + 1,
            bytes: 19,
        };
        assert_eq!(
            q.prepare(Addresses {
                vertices,
                ..DEFAULT
            })
            .unwrap()
            .vertices(),
            Some(Span {
                va: vertices.va + 3,
                bytes: 16
            })
        );
        assert!(
            q.prepare(Addresses {
                vertices,
                indices: Span {
                    va: LIMIT - 14,
                    bytes: 12
                },
                ..DEFAULT
            })
            .is_err()
        );
    }
}

#[test]
fn shared_inputs_are_read_only_and_adjacent_regions_do_not_alias() {
    let p = plan(true);
    let a = Addresses {
        indices: DEFAULT.vertices,
        ..DEFAULT
    };
    assert!(p.prepare(a).is_ok());
    let a = Addresses {
        indices: Span {
            va: DEFAULT.vertices.va + 2,
            bytes: 6,
        },
        ..DEFAULT
    };
    assert!(p.prepare(a).is_ok());
    for private in [DEFAULT.job, DEFAULT.code, DEFAULT.scratch] {
        for start in [private, private + 4] {
            let shared = Span {
                va: start,
                bytes: 8,
            };
            for a in [
                Addresses {
                    indices: shared,
                    ..DEFAULT
                },
                Addresses {
                    vertices: shared,
                    ..DEFAULT
                },
            ] {
                assert_eq!(p.prepare(a).unwrap_err(), Error::Overlap);
            }
        }
    }
    for a in [
        Addresses {
            code: DEFAULT.job + 560,
            ..DEFAULT
        },
        Addresses {
            job: DEFAULT.scratch + SCRATCH_BYTES - 64,
            ..DEFAULT
        },
        Addresses {
            code: DEFAULT.scratch + SCRATCH_BYTES - 16,
            ..DEFAULT
        },
    ] {
        assert_eq!(p.prepare(a).unwrap_err(), Error::Overlap);
    }
    let a = Addresses {
        code: DEFAULT.job + COMPUTE_BYTES as u64,
        indices: Span {
            va: DEFAULT.scratch - 6,
            bytes: 6,
        },
        vertices: Span {
            va: DEFAULT.scratch + SCRATCH_BYTES,
            bytes: 64,
        },
        ..DEFAULT
    };
    assert!(p.prepare(a).is_ok());
}

#[test]
fn status_and_all_guard_regions_must_survive_a_complete_job() {
    let p = plan(true).prepare(DEFAULT).unwrap();
    let job = retired(&p);
    let mut mem = vec![0x66; SCRATCH_BYTES as usize];
    assert!(p.initialize(&mut mem[..19]).is_err());
    assert!(mem.iter().all(|&b| b == 0x66));
    p.initialize(&mut mem).unwrap();
    let offset = (p.status().va - DEFAULT.scratch) as usize;
    let after = offset + p.status().bytes as usize;
    let stream_end = (STREAM_OFFSET + p.stream().bytes) as usize;
    // Missing, malformed or partly written status words cannot succeed.
    assert!(p.completed(&job, &mem).is_err());
    mem[offset..after - 1].fill(0);
    assert!(p.completed(&job, &mem).is_err());
    mem[after - 1] = 0;
    mem[offset..offset + 4].copy_from_slice(&2u32.to_le_bytes());
    assert!(p.completed(&job, &mem).is_err());
    mem[offset] = 1;
    p.completed(&job, &mem).unwrap();
    // The address-safe helper is shared. Its postflight policy must
    // remain bound to the preparation, even for identical wire images.
    let ordinary = plan(false).prepare(DEFAULT).unwrap();
    assert_eq!(ordinary.job(), p.job());
    assert_eq!(ordinary.code(), p.code());
    assert_ne!(ordinary, p);
    assert_eq!(ordinary.completed(&job, &mem), Err(Error::InvalidAddress));
    mem[offset] = 0;
    mem[64..stream_end].fill(0x81); // deliberately opaque to the CPU
    p.completed_parts(&job, &mem[..64], &mem[stream_end..])
        .unwrap();
    assert!(p.completed(&job[..575], &mem).is_err());
    assert!(p.completed(&job, &mem[1..]).is_err());
    assert!(
        p.completed_parts(&job, &mem[..63], &mem[stream_end..])
            .is_err()
    );
    assert!(
        p.completed_parts(&job, &mem[..64], &mem[stream_end + 1..])
            .is_err()
    );
    for index in [0, 7, 8, 63, stream_end, offset - 1, after, mem.len() - 1] {
        mem[index] ^= 1;
        assert_eq!(p.completed(&job, &mem), Err(Error::InvalidScratch));
        mem[index] ^= 1;
    }
    for i in 0..COMPUTE_BYTES {
        let mut corrupt = job;
        corrupt[i] ^= 1;
        assert_eq!(p.completed(&corrupt, &mem), Err(Error::InvalidJob));
    }
}

#[test]
fn guard_blocks_and_their_unaligned_tails_reject_corruption() {
    for count in [3, 6, 96, 3048, 3066] {
        let p = Plan::new(2, count, -15, 4, 12, true)
            .unwrap()
            .prepare(Addresses {
                indices: Span {
                    va: DEFAULT.indices.va,
                    bytes: u64::from(count) * 2,
                },
                vertices: Span {
                    va: DEFAULT.vertices.va,
                    bytes: 0x20000,
                },
                ..DEFAULT
            })
            .unwrap();
        let job = retired(&p);
        let mut mem = vec![0; SCRATCH_BYTES as usize];
        p.initialize(&mut mem).unwrap();
        let start = (p.status().va - DEFAULT.scratch) as usize;
        let after = start + p.status().bytes as usize;
        let stream_end = (STREAM_OFFSET + p.stream().bytes) as usize;
        mem[start..after].fill(0);
        mem[STREAM_OFFSET as usize..stream_end].fill(0x7d);
        p.completed(&job, &mem).unwrap();
        for range in [stream_end..start, start..after, after..mem.len()] {
            for block in range.clone().step_by(64) {
                for i in [block, (block + 63).min(range.end - 1)] {
                    mem[i] ^= 128;
                    assert_eq!(
                        p.completed(&job, &mem),
                        Err(Error::InvalidScratch),
                        "count={count}, byte={i}"
                    );
                    mem[i] ^= 128;
                }
            }
        }
        // A nonzero status still takes the per-lane path, even if it
        // appears in the last incomplete block.
        mem[after - 4] = 1;
        p.completed(&job, &mem).unwrap();
    }
}

#[test]
fn status_must_be_possible_for_the_declared_binding() {
    let mut mem = vec![0; SCRATCH_BYTES as usize];
    for stride in [0, 4] {
        for bytes in [7, 262148] {
            let p = Plan::new(2, 3, 0, 0, stride, true)
                .unwrap()
                .prepare(Addresses {
                    vertices: Span {
                        va: DEFAULT.vertices.va,
                        bytes,
                    },
                    ..DEFAULT
                })
                .unwrap();
            let at = (p.status().va - DEFAULT.scratch) as usize;
            for fault in [0u32, 1] {
                p.initialize(&mut mem).unwrap();
                for i in 0..3 {
                    mem[at + i * 4..at + i * 4 + 4].copy_from_slice(&fault.to_le_bytes());
                }
                assert_eq!(
                    p.completed(&retired(&p), &mem).is_ok(),
                    fault == u32::from(bytes == 7)
                );
            }
        }
    }
}
