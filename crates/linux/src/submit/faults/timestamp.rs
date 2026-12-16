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
