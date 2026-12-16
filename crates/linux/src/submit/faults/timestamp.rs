//! No render fd. Preserve the ordinary JS1 retirement and failure rules.
use super::*;

#[test]
fn requirements_are_per_submit_with_or_without_a_clock_reference() {
    for (stage, clock, value) in [
        (Stage::VertexTiler, false, 0),
        (Stage::Fragment, false, 1),
        (Stage::VertexTiler, true, 2),
        (Stage::Fragment, true, 3),
        (Stage::VertexTiler, false, 0),
    ] {
        assert_eq!(requirements(stage, clock), value);
    }
}

#[test]
fn dropping_a_marker_cannot_release_an_active_or_unobservable_clock_job() {
    for unknown in [false, true] {
        let dev = fixture();
        let mut marker = pending(&dev, vec![]);
        marker.buffers.push(Buffer::retirement_fixture_at(&dev, 2));
        let job = Arc::downgrade(&marker.buffers[0].0);
        let slot = Arc::downgrade(&marker.buffers[1].0);
        // No client references to either BO survive. This is the single
        // remaining fence owner, so an imported orphan would be removed.
        assert!(!marker.advance_with(export, |_| Ok(Status::Active), ready));
        if unknown {
            assert!(!marker.advance_with(export, |_| Ok(Status::Unknown), |_| false));
            assert_eq!(marker.fence.status(), Status::Unknown);
        }
        assert!(job.upgrade().is_some() && slot.upgrade().is_some());
        assert!(marker.advance_with(export, |_| Ok(Status::Success), ready));
        assert!(job.upgrade().is_none() && slot.upgrade().is_none());
        assert_eq!(
            marker.fence.status(),
            if unknown {
                Status::Unknown
            } else {
                Status::Success
            }
        );
    }
}

#[test]
fn a_successful_marker_cannot_hide_a_late_failure_in_the_previous_slot() {
    let dev = fixture();
    let mut fragment = pending(&dev, vec![]);
    let mut marker = pending(&dev, vec![fragment.fence.clone()]);
    marker.buffers.push(Buffer::retirement_fixture_at(&dev, 2));
    let slot = Arc::downgrade(&marker.buffers[1].0);
    assert!(!marker.advance_with(export, |_| Ok(Status::Success), ready));
    assert_eq!(marker.fence.status(), Status::Active);
    assert!(slot.upgrade().is_some());
    assert!(fragment.advance_with(export, |_| Ok(Status::Failed(libc::ECANCELED)), ready));
    assert!(marker.advance_with(export, |_| unreachable!(), ready));
    assert_eq!(marker.fence.status(), Status::Failed(libc::ECANCELED));
    assert!(slot.upgrade().is_none());
}

#[test]
fn both_system_markers_request_the_counter_and_order_all_framebuffer_effects() {
    use g31_bifrost::{WriteValue, encode_clear_rgba8, encode_write_value};
    for failure in [None, Some(0), Some(3)] {
        let d = fixture();
        let mut work: Vec<Pending> = Vec::new();
        // Previous framebuffer work -> W0 -> ordinary JS1 -> JS0 -> W1.
        for (i, flags) in [1, 2, 0, 1, 2].into_iter().enumerate() {
            let job = Buffer::retirement_fixture_at(&d, 2 * i as u32 + 1);
            let out = Buffer::retirement_fixture_at(&d, 2 * i as u32 + 2);
            let (stage, bytes) = match flags {
                1 => (
                    Stage::Fragment,
                    encode_clear_rgba8(job.gpu_va(), out.gpu_va(), 16, 8, 64, [1, 2, 3, 4])
                        .unwrap()
                        .to_vec(),
                ),
                _ => {
                    let value = if flags == 2 {
                        WriteValue::SystemTimestamp
                    } else {
                        WriteValue::U64(7)
                    };
                    (
                        Stage::VertexTiler,
                        encode_write_value(out.gpu_va(), value).unwrap().to_vec(),
                    )
                }
            };
            let (space, mut chain) =
                crate::probe::address_graph(job.mapping(), out.mapping(), &bytes, stage).unwrap();
            let checked = space.check(&chain).unwrap();
            let prev = work.last().map(|p| &p.fence);
            let (handles, deps) = dependencies(d.id(), prev.as_slice()).unwrap();
            let mut queued = pending(&d, deps);
            queued.buffers = vec![job, out];
            let req = request(&checked, stage, &handles, queued.fence.0.handle).unwrap();
            assert_eq!(req.requirements, flags);
            assert_eq!(req.jc, queued.buffers[0].gpu_va());
            assert_eq!(req.out_sync, queued.fence.0.handle);
            assert_eq!(req.bo_handle_count, 2);
            assert_eq!(req.in_sync_count, u32::from(i != 0));
            if let Some(prior) = prev {
                assert_eq!(handles, [prior.0.handle]);
                assert_eq!(req.in_syncs, handles.as_ptr() as u64);
                assert_eq!(queued.deps[0].id(), prior.id());
            } else {
                assert_eq!(req.in_syncs, 0);
            }
            if flags == 2 {
                assert_eq!(bytes[40], 2);
                assert_eq!(
                    request(&checked, Stage::Fragment, &handles, 1)
                        .unwrap()
                        .requirements,
                    3
                );
                chain.cycle_count = false;
                assert_eq!(
                    space.check(&chain).unwrap_err(),
                    g31_execution::Error::MissingCycleCounter
                );
            }
            work.push(queued);
        }
        // Even if the kernel signals W1 first, no software completion
        // may cross an unresolved or failed dependency.
        let observed = |i| {
            if failure == Some(i) {
                Status::Failed(libc::ECANCELED)
            } else {
                Status::Success
            }
        };
        for i in (1..work.len()).rev() {
            assert!(!work[i].advance_with(export, |_| Ok(observed(i)), ready));
            assert_eq!(work[i].fence.status(), Status::Active);
        }
        assert!(work[0].advance_with(export, |_| Ok(observed(0)), ready));
        for i in 1..work.len() {
            assert_eq!(work.last().unwrap().fence.status(), Status::Active);
            assert!(work[i].advance_with(export, |_| unreachable!(), ready));
        }
        assert_eq!(
            work.last().unwrap().fence.status(),
            failure.map_or(Status::Success, observed)
        );
    }
}
