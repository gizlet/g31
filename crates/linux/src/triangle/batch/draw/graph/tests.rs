//! Inspect real encoded helper descriptors, exact BO identity and the
//! only two scratch ranges reachable from the completion service.
use super::*;
use g31_bifrost::draw_indirect::STATUS_OFFSET;

mod counted;

fn map(h: u32) -> Mapping {
    Mapping {
        file: 1,
        handle: h,
        generation: h.into(),
        reservation: h.into(),
        bda: false,
        gpu_va: u64::from(h + 1) << 24,
        size: SCRATCH_BYTES,
    }
}
fn private() -> Private {
    Private {
        job: map(4),
        code: map(5),
        geometry: Mapping {
            size: 4 << 20,
            ..map(6)
        },
        scratch: map(7),
    }
}
fn bindings(width: u32) -> (Inputs, Plan) {
    let m = Inputs {
        count: None,
        command: View {
            bo: map(1),
            offset: 12,
            bytes: if width == 0 { 16 } else { 20 },
        },
        vertices: View {
            bo: map(2),
            offset: 7,
            bytes: 46,
        },
        indices: (width != 0).then_some(View {
            bo: map(3),
            offset: 8,
            bytes: 12301,
        }),
    };
    let plan = Plan {
        counted: false,
        width,
        triangles: 3,
        first_lane: 0,
        restore: 0,
        instance: 0,
        max_instances: 4,
        max_vertices: 3072,
        stride: 12,
        attribute: 5,
        robust: true,
        first_instance: true,
        draw_index: 57,
        draw_slots: [Some(6), Some(7), Some(8)],
    };
    (m, plan)
}

#[test]
fn indirect_window_graph_covers_draw_slices_guards_and_every_owning_generation() {
    for width in [0, 1, 2, 4] {
        let (inputs, request) = bindings(width);
        for (restore, skip, vertices) in [
            (0, 0, 3072),
            (2, 0, 3066),
            (2, 3066, 6),
            (8, 0, 3048),
            (8, 3048, 24),
        ] {
            let p = private();
            let req = Plan {
                restore,
                instance: 3,
                first_lane: skip,
                triangles: vertices / 3,
                ..request
            };
            let prepared = inputs.prepare(req, p).unwrap();
            assert_eq!(prepared.stream().bytes, u64::from(vertices * 8));
            assert_eq!(
                prepared.vertices(),
                Some(Span {
                    va: map(2).gpu_va + 12,
                    bytes: 32
                })
            );
            assert_eq!(
                prepared.geometry().va,
                p.geometry.gpu_va + u64::from(restore) * GEOMETRY_BYTES as u64 + 16
            );
            if width != 0 {
                assert_eq!(
                    prepared.indices().unwrap().bytes,
                    if width == 1 { 12301 } else { 12300 }
                );
            }
            let (mut space, chain) = inputs.graph(req, p, &prepared).unwrap();
            let checked = space.check(&chain).unwrap();
            assert_eq!(checked.jc(), p.job.gpu_va);
            let expected = if width == 0 {
                &[1, 2, 4, 5, 6, 7][..]
            } else {
                &[1, 2, 3, 4, 5, 6, 7]
            };
            assert_eq!(checked.handles(), expected);
            for &handle in expected {
                let m = if handle == 6 { p.geometry } else { map(handle) };
                space.remove(m.bo()).unwrap();
                assert!(space.check(&chain).is_err());
                let stale = Mapping {
                    generation: 55,
                    ..m
                };
                space.insert(stale).unwrap();
                assert!(space.check(&chain).is_err());
                space.remove(stale.bo()).unwrap();
                space.insert(m).unwrap();
            }
            let wrong = Plan {
                draw_index: 13,
                ..req
            };
            assert!(inputs.graph(wrong, p, &prepared).is_err());
            assert!(
                inputs
                    .graph(Plan { instance: 2, ..req }, p, &prepared)
                    .is_err()
            );
        }
    }
}

#[test]
fn indirect_aliases_must_avoid_writeback_but_can_share_a_read_or_zero_window() {
    let (mut inputs, mut plan) = bindings(2);
    let p = private();
    let same = map(1);
    inputs.indices.as_mut().unwrap().bo = same;
    inputs.vertices.bo = same;
    inputs.validate(same, 16384..32768, 5).unwrap();
    assert!(inputs.validate(same, 0..4, 5).is_ok());
    assert!(inputs.validate(same, 4..12, 5).is_err());
    assert!(inputs.validate(same, 12288..16384, 5).is_err());
    let prepared = inputs.prepare(plan, p).unwrap();
    let (space, chain) = inputs.graph(plan, p, &prepared).unwrap();
    assert_eq!(space.check(&chain).unwrap().handles(), [1, 4, 5, 6, 7]);
    for robust in [true, false] {
        plan.robust = robust;
        let empty = |bo: Mapping| View {
            bo,
            offset: bo.size,
            bytes: 0,
        };
        inputs.vertices = empty(map(2));
        inputs.indices = Some(empty(map(3)));
        inputs.validate(map(2), 0..32768, 5).unwrap();
        let prepared = inputs.prepare(plan, p).unwrap();
        assert!(prepared.indices().is_none() && prepared.vertices().is_none());
        let (space, chain) = inputs.graph(plan, p, &prepared).unwrap();
        assert_eq!(space.check(&chain).unwrap().handles(), [1, 4, 5, 6, 7]);
        for at in [336, 344, 352] {
            assert_eq!(crate::triangle::ptr(prepared.job(), at), p.scratch.gpu_va);
        }
        inputs.vertices.offset += 1;
        assert!(inputs.prepare(plan, p).is_err());
    }
}

#[test]
fn indirect_stale_bindings_private_overlaps_and_truncated_records_are_rejected() {
    let (inputs, plan) = bindings(4);
    let p = private();
    for b in [p.geometry, p.job, p.scratch, p.code] {
        let mut wrong = inputs;
        wrong.command.bo = b;
        assert!(wrong.prepare(plan, p).is_err());
        wrong.command.bo = Mapping {
            reservation: b.reservation,
            ..inputs.command.bo
        };
        assert!(wrong.prepare(plan, p).is_err());
    }
    for offset in [3, 65520, u64::MAX] {
        let mut wrong = inputs;
        wrong.command.offset = offset;
        assert!(wrong.prepare(plan, p).is_err());
    }
    let mut bad = inputs;
    bad.vertices.bo.file += 1;
    assert!(bad.prepare(plan, p).is_err());
    let mut bad = inputs;
    bad.indices.as_mut().unwrap().offset = 2;
    assert!(bad.prepare(plan, p).is_err());
    for wrong in [
        Private {
            geometry: Mapping {
                size: 3 * GEOMETRY_BYTES as u64 - 1,
                ..p.geometry
            },
            ..p
        },
        Private {
            code: Mapping {
                generation: 0,
                ..p.code
            },
            ..p
        },
        Private {
            job: Mapping { size: 575, ..p.job },
            ..p
        },
        Private {
            scratch: Mapping {
                size: SCRATCH_BYTES - 1,
                ..p.scratch
            },
            ..p
        },
        Private {
            geometry: Mapping {
                bda: true,
                ..p.geometry
            },
            ..p
        },
        Private {
            geometry: Mapping {
                gpu_va: p.scratch.gpu_va,
                ..p.geometry
            },
            ..p
        },
    ] {
        assert!(inputs.prepare(plan, wrong).is_err());
    }
}

#[test]
fn indirect_audit_skips_positions_and_rejects_incomplete_corrupt_or_torn_state() {
    let (inputs, plan) = bindings(4);
    let prepared = inputs.prepare(plan, private()).unwrap();
    let after = STREAM_OFFSET as usize + prepared.stream().bytes as usize;
    let mut job = *prepared.job();
    job[..4].copy_from_slice(&1u32.to_le_bytes());
    let mut scratch = vec![0; SCRATCH_BYTES as usize];
    prepared.initialize(&mut scratch).unwrap();
    scratch[STREAM_OFFSET as usize..after].fill(0xde);
    let status = STATUS_OFFSET as usize;
    scratch[status..status + 12].fill(0);
    scratch[status + 8] = 1;
    let audit = |record: &[u8], bytes: &[u8], fault: Option<u64>| {
        let mut arena = vec![0; SCRATCH_BYTES as usize];
        let result = super::super::verify(
            &prepared,
            &mut arena,
            |out| {
                out.copy_from_slice(record);
                Ok(())
            },
            |at, out| {
                if fault == Some(at) {
                    return Err(io::Error::other("read failed"));
                }
                let i = at as usize;
                assert!(i + out.len() <= STREAM_OFFSET as usize || i >= after);
                out.copy_from_slice(&bytes[i..i + out.len()]);
                Ok(())
            },
        );
        assert!(arena[STREAM_OFFSET as usize..after].iter().all(|&v| v == 0));
        result
    };
    audit(&job, &scratch, None).unwrap();
    for at in [0, after as u64] {
        assert!(audit(&job, &scratch, Some(at)).is_err());
    }
    for at in [0, 4, 15, 16, 112, 208, 320, 328, 360, 368, 575] {
        let mut bad = job;
        bad[at] ^= 1;
        assert!(audit(&bad, &scratch, None).is_err());
    }
    for at in [
        0,
        8,
        63,
        after,
        status - 1,
        status,
        status + 5,
        status + 12,
        scratch.len() - 1,
    ] {
        let mut bad = scratch.clone();
        bad[at] ^= 1;
        assert!(audit(&job, &bad, None).is_err());
    }
    for error in [2, 3, 5, 7, 0xa5] {
        let mut bad = scratch.clone();
        bad[status + 8] = error;
        assert!(audit(&job, &bad, None).is_err());
    }
    assert!(
        super::super::verify(
            &prepared,
            &mut scratch,
            |_| Err(io::Error::other("job read failed")),
            |_, _| panic!("unreachable")
        )
        .is_err()
    );
}

#[test]
fn reservation_contract_is_checked_before_pinning_indirect_draws() {
    let d = crate::submit::faults::fixture();
    let b = Buffer::retirement_fixture(&d);
    for stale in [false, true] {
        let mut m = b.mapping();
        if stale {
            m.reservation += 1;
        }
        let mut space = AddressSpace::new(d.id());
        let chain = Chain::new(Address::new(space.insert(m).unwrap(), 0, 64));
        let checked = Arc::new(space).check_shared(&chain).unwrap();
        assert_eq!(references(&checked, &[&b]).is_err(), stale);
    }
}
