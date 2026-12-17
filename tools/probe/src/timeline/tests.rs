use super::*;
use g31_linux::trace::{Attempt, Event};

fn allocation(n: u64) -> Allocation {
    Allocation {
        generation: n,
        reservation: n + 100,
        bytes: 4096,
    }
}

fn two_frames(split: bool) -> (Value, Vec<Attempt>) {
    let mut rows = Vec::new();
    let mut attempts = Vec::new();
    let ids = if split { vec![4, 5] } else { vec![4] };
    let retained: Vec<_> = ids
        .iter()
        .map(|&generation| {
            json!({
                "generation":generation, "reservation":generation+100,"allocation_bytes":4096
            })
        })
        .collect();
    for i in 0..2 {
        let frame = i + 1;
        let label = Label {
            frame_id: frame,
            batch_id: frame,
            image_id: frame + 10,
        };
        let vertex = frame * 10;
        let start = frame * 100;
        rows.push(json!({
            "frame_id":frame, "batch_id":frame, "image_id":label.image_id,
            "draw_enter_ns":start,"draw_return_ns":start+6,
            "submit_id":vertex+1, "fence_seen_ns":start+20
        }));
        let mut pins = vec![
            allocation(ids[i as usize % ids.len()]),
            allocation(30 + frame),
            allocation(40 + frame),
        ];
        for fragment in [false, true] {
            if fragment {
                pins.extend([allocation(50 + frame), allocation(label.image_id)]);
            }
            let begin = start + if fragment { 3 } else { 1 };
            attempts.push(Attempt {
                label,
                file_id: 1,
                submit_id: vertex + u64::from(fragment),
                stage: if fragment {
                    Stage::Fragment
                } else {
                    Stage::VertexTiler
                },
                requirements: fragment.into(),
                errno: 0,
                predecessors: if fragment { vec![vertex] } else { vec![] },
                buffers: pins.clone(),
                submit_enter_ns: begin,
                submit_return_ns: begin + 1,
                submit_thread_cpu_ns: 1,
            });
        }
    }
    (
        json!({
            "code_mode":if split {"split"} else {"shared"}, "retained_code":retained,"frames":rows
        }),
        attempts,
    )
}

fn rows(attempts: &[Attempt]) -> Vec<Submission<'_>> {
    attempts
        .iter()
        .map(|a| Submission {
            attempt: a,
            observed: Some(Event {
                ns: a.submit_return_ns + 2,
                status: Status::Success,
            }),
            published: Some(Event {
                ns: a.submit_return_ns + 3,
                status: Status::Success,
            }),
        })
        .collect()
}

#[test]
fn capture_links_every_submit_and_measures_the_intersection() {
    for split in [false, true] {
        let (mut data, attempts) = two_frames(split);
        attach(&mut data, &rows(&attempts), None).unwrap();
        assert_eq!(data["physical_submits"], 4);
        assert_eq!(data["frames"][1]["submit_ids"], json!([20, 21]));
        assert_eq!(
            data["frames"][0]["prior_js0_to_js1_shared_reservations"],
            Value::Null
        );
        assert_eq!(
            data["frames"][1]["prior_js0_to_js1_shared_reservations"],
            if split { json!([]) } else { json!([104]) }
        );
    }
}

#[test]
fn missing_or_stale_bos_and_false_clock_or_dependency_claims_are_rejected() {
    for corrupt in 0..12 {
        let (mut data, mut a) = two_frames(true);
        match corrupt {
            0 => a[2].label.batch_id = 1,
            1 => a[2].file_id += 1,
            2 => a[3].predecessors.clear(),
            3 => a[2].submit_id = 10,
            4 => {
                a[3].buffers.pop();
            }
            5 => a[3].buffers[0].reservation += 1,
            6 => a[1].requirements = 3,
            7 => a[2].submit_enter_ns = 0,
            8 => a[2].errno = libc::EBUSY,
            9 => {
                a.pop();
            }
            10 => {
                // Same reservation through another generation, even though
                // the intended code objects are indeed disjoint.
                a[2].buffers[1].reservation = a[0].buffers[1].reservation;
                a[3].buffers[1] = a[2].buffers[1];
            }
            _ => data["retained_code"][1]["reservation"] = json!(104),
        }
        assert!(
            attach(&mut data, &rows(&a), None).is_err(),
            "mutation {corrupt}"
        );
    }
    for change in 0..4 {
        let (mut data, a) = two_frames(false);
        let mut submits = rows(&a);
        match change {
            0 => submits[0].observed = None,
            1 => submits[0].published.as_mut().unwrap().status = Status::Unknown,
            2 => submits[1].published.as_mut().unwrap().ns = 121,
            _ => submits[0].observed.as_mut().unwrap().ns = 0,
        }
        assert!(attach(&mut data, &submits, None).is_err());
    }
}

#[test]
fn budgets_and_scheduling_modes_are_explicit() {
    assert!(
        Config::parse("--markers", "1638", "1", &[])
            .unwrap()
            .markers
    );
    assert!(Config::parse("--markers", "1639", "1", &[]).is_none());
    assert!(Config::parse("--markers", "3", "2", &[]).is_none());
    for mode in ["--timeline", "--untraced"] {
        for (n, d) in [
            ("0", "2"),
            ("4097", "2"),
            ("2", "0"),
            ("3", "3"),
            ("-1", "1"),
        ] {
            assert!(Config::parse(mode, n, d, &[]).is_none());
        }
        assert!(Config::parse(mode, "4096", "1", &["split".into()]).is_some());
        assert!(Config::parse(mode, "1", "2", &["shared".into()]).is_some());
        assert!(Config::parse(mode, "1", "2", &["typo".into()]).is_none());
        assert!(Config::parse(mode, "1", "2", &["shared".into(), "split".into()]).is_none());
    }
}

#[test]
fn a_middle_marker_must_be_real_ordered_and_own_private_storage() {
    let (mut data, mut attempts) = two_frames(false);
    data["depth"] = json!(1);
    data["frames"].as_array_mut().unwrap().truncate(1);
    data["frames"][0]["submit_id"] = json!(52);
    data["frames"][0]["draw_return_ns"] = json!(111);
    let label = attempts[0].label;
    let marker = |i: u64, deps: Vec<u64>| Attempt {
        label,
        file_id: 1,
        submit_id: 50 + i,
        stage: Stage::VertexTiler,
        requirements: 2,
        predecessors: deps,
        buffers: vec![allocation(100 + 2 * i), allocation(101 + 2 * i)],
        submit_enter_ns: 100 + 4 * i,
        submit_return_ns: 101 + 4 * i,
        submit_thread_cpu_ns: 1,
        errno: 0,
    };
    let mut v = attempts.remove(0);
    let mut f = attempts.remove(0);
    v.predecessors.push(50);
    f.predecessors.push(51);
    f.submit_enter_ns = 106;
    f.submit_return_ns = 107;
    let mut jobs = [
        marker(0, vec![]),
        v,
        marker(1, vec![10]),
        f,
        marker(2, vec![11]),
    ];
    let timing = g31_linux::TriangleTiming {
        submit_ids: [50, 10, 51, 11, 52],
        frequency_hz: 24_000_000,
        ticks: [1, 25, 73],
        delta_ticks: [24, 48],
        elapsed_ns: [1000, 2000],
    };
    let audit = |jobs: &[Attempt]| {
        let mut value = data.clone();
        attach(&mut value, &rows(jobs), Some(&[timing]))?;
        Ok::<_, io::Error>(value)
    };
    let value = audit(&jobs).unwrap();
    assert_eq!(value["physical_submits"], 5);
    assert_eq!(value["frames"][0]["render_submit_id"], 11);
    assert_eq!(
        value["frames"][0]["submit_ids"],
        json!([50, 10, 51, 11, 52])
    );
    assert!(attach(&mut data.clone(), &rows(&jobs), None).is_err());
    for i in [0, 2, 4] {
        jobs[i].requirements = 0;
        assert!(audit(&jobs).is_err());
        jobs[i].requirements = 2;
    }
    jobs[3].predecessors.pop();
    assert!(audit(&jobs).is_err());
    jobs[3].predecessors.push(51);
    jobs[2].buffers[0].reservation = jobs[4].buffers[1].reservation;
    assert!(audit(&jobs).is_err());
}
