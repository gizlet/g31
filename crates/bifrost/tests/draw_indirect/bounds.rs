use super::*;

#[test]
fn the_only_writable_spans_are_private_and_no_relocation_can_wrap() {
    let (p, a) = setup(2, 7);
    for bad in [
        Addresses {
            job: a.scratch,
            ..a
        },
        Addresses {
            code: a.geometry,
            ..a
        },
        Addresses {
            code: 0x03ff_fff0,
            ..a
        },
        Addresses {
            geometry: a.command - 4,
            ..a
        },
        Addresses {
            command: a.scratch + SCRATCH_BYTES - 4,
            ..a
        },
        Addresses {
            command: a.command + 2,
            ..a
        },
        Addresses {
            command: (1 << 32) - 16,
            ..a
        },
        Addresses {
            geometry: (1 << 32) - GEOMETRY_BYTES as u64,
            ..a
        },
        Addresses {
            geometry: a.geometry + 4,
            ..a
        },
        Addresses { indices: None, ..a },
        Addresses {
            indices: Some(Span {
                va: a.geometry + 64,
                bytes: 4,
            }),
            ..a
        },
        Addresses {
            indices: Some(Span {
                va: 0x5000001,
                bytes: 8,
            }),
            ..a
        },
        Addresses {
            vertices: Span {
                va: a.job,
                bytes: 1,
            },
            ..a
        },
        Addresses {
            vertices: Span {
                va: a.scratch + 32,
                bytes: 4,
            },
            ..a
        },
        Addresses {
            vertices: Span {
                va: u64::MAX - 3,
                bytes: 8,
            },
            ..a
        },
        Addresses {
            vertices: Span {
                va: a.vertices.va + 1,
                bytes: 4,
            },
            ..a
        },
    ] {
        assert!(p.prepare(bad).is_err(), "{bad:?}");
    }
    // Read-only command, indices and positions may occupy one mapping.
    let alias = Addresses {
        vertices: a.vertices,
        command: a.vertices.va,
        indices: Some(Span {
            va: a.vertices.va + 2,
            bytes: 13,
        }),
        ..a
    };
    let prepared = p.prepare(alias).unwrap();
    assert_eq!(prepared.indices().unwrap().bytes, 12);
    assert_eq!(prepared.vertices(), Some(a.vertices));
    let (ordinary, _) = setup(0, 0);
    assert!(ordinary.prepare(a).is_err());
}

#[test]
fn refuse_incoherent_shapes_and_live_slot_holes_before_building_a_helper() {
    let (p, a) = setup(4, 7);
    for bad in [
        Plan {
            width: 1,
            counted: true,
            ..p
        },
        Plan { width: 3, ..p },
        Plan {
            width: u32::MAX,
            ..p
        },
        Plan { restore: 3, ..p },
        Plan {
            restore: u32::MAX,
            ..p
        },
        Plan { triangles: 0, ..p },
        Plan {
            triangles: 1023,
            max_vertices: 3072,
            ..p
        },
        Plan {
            triangles: u32::MAX,
            ..p
        },
        Plan { first_lane: 1, ..p },
        Plan {
            first_lane: u32::MAX,
            ..p
        },
        Plan {
            max_instances: 0,
            ..p
        },
        Plan {
            max_instances: 5,
            ..p
        },
        Plan { instance: 4, ..p },
        Plan {
            max_vertices: 14,
            ..p
        },
        Plan {
            max_vertices: 12,
            ..p
        },
        Plan {
            max_vertices: 3075,
            ..p
        },
        Plan {
            attribute: 2048,
            ..p
        },
        Plan { stride: 2, ..p },
        Plan { stride: 2052, ..p },
        Plan {
            draw_slots: [None, Some(7), None],
            ..p
        },
        Plan {
            draw_slots: [Some(6), Some(6), None],
            ..p
        },
        Plan {
            draw_slots: [Some(0), None, None],
            ..p
        },
        Plan {
            draw_slots: [Some(6), None, Some(8)],
            ..p
        },
        Plan {
            draw_slots: [Some(6), Some(7), Some(255)],
            ..p
        },
    ] {
        assert!(bad.code_bytes().is_err());
        assert!(bad.prepare(a).is_err());
    }
}

#[test]
fn guards_prefix_status_order_and_all_instruction_bytes_are_verified() {
    for width in [0, 1, 2, 4] {
        for mask in 0..8 {
            let (p, a) = setup(width, mask);
            let v = p.prepare(a).unwrap();
            assert_eq!(v.code().len(), p.code_bytes().unwrap());
            v.validate(v.job(), v.code()).unwrap();
            let mut code = v.code().to_vec();
            for i in 0..code.len() {
                code[i] ^= 1;
                assert!(v.validate(v.job(), &code).is_err());
                code[i] ^= 1;
            }
            let mut job = *v.job();
            for i in 0..job.len() {
                job[i] ^= 1;
                assert!(v.validate(&job, v.code()).is_err());
                job[i] ^= 1;
            }
            let mut scratch = vec![0; SCRATCH_BYTES as usize];
            assert!(v.initialize(&mut scratch[1..]).is_err());
            v.initialize(&mut scratch).unwrap();
            let first = STATUS_OFFSET as usize;
            let end = first + v.status().bytes as usize;
            let output_end = (STREAM_OFFSET + v.stream().bytes) as usize;
            assert!(v.completed(&job, &scratch).is_err());
            job[0] = 1;
            assert!(v.completed(&job, &scratch).is_err());
            scratch[first..end].fill(0);
            v.completed(&job, &scratch).unwrap();
            assert!(v.completed(&job, &scratch[..scratch.len() - 1]).is_err());
            assert!(
                v.completed_parts(&job, &scratch[..63], &scratch[output_end..])
                    .is_err()
            );
            for pos in [
                0,
                8,
                63,
                output_end,
                first - 1,
                end,
                end + 64,
                scratch.len() - 1,
            ] {
                scratch[pos] ^= 1;
                assert!(v.completed(&job, &scratch).is_err());
                scratch[pos] ^= 1;
            }
            // The application vertex stream cannot affect the status check.
            scratch[64..output_end].fill(0xff);
            v.completed(&job, &scratch).unwrap();
            write(&mut scratch, first + 4, 1);
            assert!(
                v.completed(&job, &scratch).is_err(),
                "active after inactive"
            );
            for at in (first + 8..end).step_by(4) {
                write(&mut scratch, at, 1);
            }
            v.completed(&job, &scratch).unwrap();
            for value in [2, 3, 4, 5, 7, u32::MAX] {
                write(&mut scratch, end - 4, value);
                assert!(v.completed(&job, &scratch).is_err());
            }
        }
    }
}
