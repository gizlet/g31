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
        attach(&mut data, &rows(&attempts)).unwrap();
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
        assert!(attach(&mut data, &rows(&a)).is_err(), "mutation {corrupt}");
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
        assert!(attach(&mut data, &submits).is_err());
    }
}

#[test]
fn budgets_and_scheduling_modes_are_explicit() {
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
