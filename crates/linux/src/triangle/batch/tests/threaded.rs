//! Use the linked GL program and the exact two graphs consumed by execute.
//! The upload is represented by a callback, with no render file or GPU.
use super::*;
use g31_execution::{BatchEncoder, CheckedChain, RenderGraph};

fn same(expected: &CheckedChain<'_>, actual: &CheckedChain<'_>) {
    assert_eq!(actual.file(), expected.file());
    assert_eq!(actual.jc(), expected.jc());
    assert_eq!(actual.handles(), expected.handles());
    assert_eq!(actual.generations(), expected.generations());
    assert_eq!(actual.gpu_vas(), expected.gpu_vas());
    assert_eq!(actual.sizes(), expected.sizes());
    assert_eq!(actual.cycle_count(), expected.cycle_count());
    assert!(actual.reservations().eq(expected.reservations()));
}

/// Time only graph handoff, checking and a host geometry copy. Force
/// dispatch below the production threshold so the cutoff can be reviewed.
/// Each arm consumes a fresh graph and drops it before the clock stops.
#[test]
#[ignore = "release-mode CPU comparison of direct and queued GL batch checks"]
fn batch_check_profile() {
    use std::{hint::black_box, time::Instant};
    let encoder = BatchEncoder::shared().unwrap();
    let shader = gradient().unwrap();
    for n in [1, 8, 32, 64, 128, 256, 512, input::MAX_BATCH_DRAWS] {
        let draws = vec![
            BatchDraw {
                triangle: INPUT,
                program: &shader,
                uniforms: &[1.; 6]
            };
            n
        ];
        let plan = Plan::new(&draws).unwrap();
        let mut maps = map();
        maps[0].size = (n * GEOMETRY_BYTES) as u64;
        let packet = plan.encode(BASE, 0x809).unwrap();
        let source = packet.draws.as_flattened();
        let mut upload = vec![0; source.len()];
        let (space, first, second) = plan.graph(&packet, maps).unwrap();
        let expected = [space.check(&first).unwrap(), space.check(&second).unwrap()];
        let mut samples = [[0u128; 30]; 2];
        for round in 0..34 {
            for arm in [round & 1, 1 - (round & 1)] {
                let graph = plan.graph(&packet, maps).unwrap();
                let start = Instant::now();
                {
                    let owned = graph;
                    let proof = if arm == 0 {
                        verify::Proof::Direct(&owned)
                    } else {
                        let BatchDispatch::Queued(ticket) = encoder.dispatch(owned) else {
                            panic!("competing worker traffic invalidates the timing run");
                        };
                        verify::Proof::Queued(ticket)
                    };
                    let actual = proof
                        .upload(|| {
                            upload.copy_from_slice(black_box(source));
                            black_box(&upload);
                            Ok(())
                        })
                        .unwrap();
                    for (a, b) in expected.iter().zip(actual.iter()) {
                        same(a, b);
                    }
                }
                if round >= 4 {
                    samples[arm][round - 4] = start.elapsed().as_nanos();
                }
            }
        }
        assert_eq!(source, upload);
        for (mode, raw) in ["direct", "queued"].into_iter().zip(samples) {
            eprintln!(r#"{{"slots":{n},"mode":"{mode}","raw_ns":{raw:?}}}"#);
        }
    }
}

#[test]
fn only_ordinary_large_batches_can_move_both_slot_graphs_to_the_cpu_worker() {
    neither_malformed_slot_nor_upload_failure_can_reach_submission();
    let encoder = BatchEncoder::shared().unwrap();
    let shader = gradient().unwrap();
    for n in [
        1,
        verify::MIN_DRAWS - 1,
        verify::MIN_DRAWS,
        input::MAX_BATCH_DRAWS,
    ] {
        let draws = vec![
            BatchDraw {
                triangle: INPUT,
                program: &shader,
                uniforms: &[1.; 6]
            };
            n
        ];
        let plan = Plan::new(&draws).unwrap();
        let mut maps = map();
        maps[0].size = (n * GEOMETRY_BYTES) as u64;
        let packet = plan.encode(BASE, 0x809).unwrap();
        let build = || plan.graph(&packet, maps).unwrap();
        let (space, vt, fs) = build();
        let expected = [space.check(&vt).unwrap(), space.check(&fs).unwrap()];
        for (worker, restricted) in [
            (None, false),
            (Some(&encoder), true),
            (Some(&encoder), false),
        ] {
            let dispatch = verify::dispatch(worker, &plan, restricted, build());
            let queued = worker.is_some() && !restricted && n >= verify::MIN_DRAWS;
            assert_eq!(matches!(dispatch, BatchDispatch::Queued(_)), queued);
            let proof = match dispatch {
                BatchDispatch::Direct(ref g) => verify::Proof::Direct(g),
                BatchDispatch::Queued(task) => verify::Proof::Queued(task),
            };
            let mut uploads = 0;
            let actual = proof
                .upload(|| {
                    uploads += 1;
                    Ok(())
                })
                .unwrap();
            assert_eq!(uploads, 1);
            for (a, b) in expected.iter().zip(actual.iter()) {
                same(a, b);
            }
        }
    }
}

fn neither_malformed_slot_nor_upload_failure_can_reach_submission() {
    let shader = gradient().unwrap();
    let draws = vec![
        BatchDraw {
            triangle: INPUT,
            program: &shader,
            uniforms: &[1.; 6]
        };
        verify::MIN_DRAWS
    ];
    let plan = Plan::new(&draws).unwrap();
    let mut maps = map();
    maps[0].size = (draws.len() * GEOMETRY_BYTES) as u64;
    let packet = plan.encode(BASE, 0x809).unwrap();
    let build = || plan.graph(&packet, maps).unwrap();
    for fault in 0..3 {
        let mut graph: RenderGraph = build();
        match fault {
            0 => graph.1.writes_timestamp = true,
            1 => graph.2.writes_timestamp = true,
            _ => {
                graph.0.remove(maps[2].bo()).unwrap();
                graph
                    .0
                    .insert(Mapping {
                        generation: 19,
                        ..maps[2]
                    })
                    .unwrap();
            }
        }
        assert!(
            verify::Proof::Direct(&graph)
                .upload(|| panic!("invalid direct graph"))
                .is_err()
        );
        let encoder = BatchEncoder::shared().unwrap();
        let BatchDispatch::Queued(ticket) = encoder.dispatch(graph) else {
            panic!("unexpected fallback")
        };
        let mut uploaded = false;
        let result = verify::Proof::Queued(ticket).upload(|| {
            uploaded = true;
            Ok(())
        });
        assert!(uploaded && result.is_err());
    }
    let encoder = BatchEncoder::shared().unwrap();
    let BatchDispatch::Queued(ticket) = encoder.dispatch(build()) else {
        panic!("unexpected fallback")
    };
    let err = verify::Proof::Queued(ticket)
        .upload(|| Err(io::ErrorKind::OutOfMemory.into()))
        .unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::OutOfMemory);
}
