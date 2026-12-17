//! Exercise the real signal, retention and completion paths without a
//! render node. The only simulated boundaries are the ioctl and sync_file.
use super::*;
use crate::trace::{Capture, Label};

const LABEL: Label = Label {
    frame_id: 7,
    batch_id: 12,
    image_id: 19,
};

fn issue(view: &Device, deps: Vec<Fence>) -> Pending {
    let mut job = pending(view, deps);
    let prepared = view.1.trace.as_ref().unwrap().prepare(
        &job.fence,
        Stage::Fragment,
        1,
        &job.deps,
        &job.buffers,
    );
    if let Some(p) = prepared {
        let (rc, ticket) = p.issue(|| Ok(()));
        rc.unwrap();
        job.trace = ticket;
    }
    job
}

#[test]
fn view_and_dependencies_survive_handoff_without_holding_any_bo() {
    let d = fixture();
    let capture = Capture::new(&d, 2).unwrap();
    let view = capture
        .view(LABEL)
        .with_batch_pool(&crate::BatchPool::new())
        .with_forward_pixel_kill();
    assert!(d.1.trace.is_none());
    let mut first = issue(&view, vec![]);
    let weak = Arc::downgrade(&first.buffers[0].0);
    let generation = first.buffers[0].generation();
    let first_id = first.fence.id();
    let (_, deps) = dependencies(d.id(), &[&first.fence, &first.fence]).unwrap();
    let mut second = issue(&view, deps);
    let terminal = second.fence.clone();
    // Observation is not publication. The predecessor has not retired.
    assert!(!second.advance_with(export, |_| Ok(Status::Success), ready));
    assert_eq!(
        capture.snapshot().unwrap_err().kind(),
        io::ErrorKind::WouldBlock
    );
    assert!(first.advance_with(export, |_| Ok(Status::Success), ready));
    assert!(weak.upgrade().is_none());
    // Hand the pending job to a different thread. No TLS trace context
    // or application reference to its submitter is required.
    std::thread::spawn(move || {
        assert!(second.advance_with(export, |_| panic!("duplicate observation"), ready));
    })
    .join()
    .unwrap();
    assert_eq!(terminal.status(), Status::Success);
    let rows = capture.snapshot().unwrap();
    let [a, b] = rows.as_slice() else { panic!() };
    assert_eq!(a.attempt.label, LABEL);
    assert_eq!(a.attempt.file_id, d.id());
    assert_eq!(a.attempt.buffers[0].generation, generation);
    assert_eq!(a.attempt.submit_id, first_id);
    assert_eq!(b.attempt.submit_id, terminal.id());
    assert_eq!(b.attempt.predecessors, [first_id]);
    assert!(b.observed.unwrap().ns <= a.published.unwrap().ns);
    assert!(a.published.unwrap().ns <= b.published.unwrap().ns);
}

#[test]
fn successful_sync_file_cannot_hide_failed_validation_or_dependency() {
    for audit in [true, false] {
        let d = fixture();
        let c = Capture::new(&d, 1).unwrap();
        let mut job = issue(
            &c.view(LABEL),
            if audit {
                vec![]
            } else {
                vec![test_fence(&d, Status::Failed(libc::EIO))]
            },
        );
        if audit {
            job.leases.check = Some(Box::new(|| Err(invalid("postflight rejected"))));
        }
        assert!(job.advance_with(export, |_| Ok(Status::Success), ready));
        let rows = c.snapshot().unwrap();
        assert_eq!(rows[0].observed.unwrap().status, Status::Success);
        assert_eq!(rows[0].published.unwrap().status, Status::Failed(libc::EIO));
        assert_eq!(job.fence.status(), rows[0].published.unwrap().status);
    }
}

#[test]
fn quarantine_reports_unproven_completion_and_never_invents_a_sync_file() {
    let d = fixture();
    let c = Capture::new(&d, 1).unwrap();
    let mut job = issue(&c.view(LABEL), vec![]);
    assert!(!job.advance_with(export, |_| Ok(Status::Unknown), |_| false));
    let rows = c.snapshot().unwrap();
    assert_eq!(rows[0].published.unwrap().status, Status::Unknown);
    assert!(rows[0].observed.is_none());
    let first = rows[0].published;
    assert!(job.advance_with(export, |_| unreachable!(), ready));
    assert_eq!(c.snapshot().unwrap()[0].published, first);
    assert_eq!(job.fence.status(), Status::Unknown);
}

#[test]
fn rejected_ioctl_appears_once_and_capture_overflow_never_changes_submission() {
    let d = fixture();
    assert!(Capture::new(&d, 0).is_err());
    assert!(Capture::new(&d, 8193).is_err());
    let c = Capture::new(&d, 1).unwrap();
    let view = c.view(LABEL);
    let job = pending(&d, vec![]);
    let make = || {
        view.1
            .trace
            .as_ref()
            .unwrap()
            .prepare(&job.fence, Stage::VertexTiler, 2, &[], &job.buffers)
            .unwrap()
    };
    let mut calls = 0;
    let (rejected, ticket) = make().issue(|| {
        calls += 1;
        Err::<(), _>(io::Error::from_raw_os_error(libc::EBUSY))
    });
    assert_eq!(rejected.unwrap_err().raw_os_error(), Some(libc::EBUSY));
    assert!(ticket.is_none());
    let rows = c.snapshot().unwrap();
    assert_eq!(rows[0].attempt.errno, libc::EBUSY);
    assert_eq!(rows[0].attempt.requirements, 2);
    assert!(rows[0].observed.is_none() && rows[0].published.is_none());
    let (accepted, ticket) = make().issue(|| {
        calls += 1;
        Ok(17)
    });
    assert_eq!(accepted.unwrap(), 17);
    assert!(ticket.is_none());
    assert_eq!(calls, 2);
    assert!(c.snapshot().is_err());
}

#[test]
fn incomplete_keys_and_large_graphs_fail_only_the_trace() {
    for (label, n) in [
        (
            Label {
                frame_id: 0,
                ..LABEL
            },
            0,
        ),
        (LABEL, 256),
    ] {
        let d = fixture();
        let c = Capture::new(&d, 1).unwrap();
        let view = c.view(label);
        let inputs = (0..n).map(|_| test_fence(&d, Status::Success)).collect();
        let mut job = issue(&view, inputs);
        assert!(job.trace.is_none());
        assert!(job.advance_with(export, |_| Ok(Status::Success), ready));
        assert_eq!(job.fence.status(), Status::Success);
        assert!(c.snapshot().is_err());
    }
}
