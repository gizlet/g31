//! All fences here are inert. Exercise the actual service and manual
//! retirement boundaries without opening a device or manufacturing work.
use super::*;

#[test]
fn another_ready_stream_runs_while_a_fence_is_unresolved() {
    let d = fixture();
    let first = test_fence(&d, Status::Active);
    let id = first.id();
    let pending = first.clone();
    let (tx, rx) = mpsc::channel();
    let (done, results) = mpsc::channel();
    let timeout = Duration::from_secs(5);
    d.reserve_stream()
        .unwrap()
        .start(
            timeout,
            move |prior| {
                tx.send(prior.map(Fence::id)).unwrap();
                Ok(prior.is_none().then(|| pending.clone()))
            },
            move |ok| done.send(ok).unwrap(),
        )
        .unwrap();
    assert_eq!(rx.recv_timeout(timeout).unwrap(), None);
    let (b, c) = mpsc::channel();
    d.reserve_stream()
        .unwrap()
        .start(
            timeout,
            |prior| {
                assert!(prior.is_none());
                Ok(None)
            },
            move |ok| b.send(ok).unwrap(),
        )
        .unwrap();
    assert!(c.recv_timeout(timeout).unwrap());
    assert!(results.try_recv().is_err());
    assert!(rx.try_recv().is_err());
    first.finish(Status::Success);
    // No explicit polling or new device entry point drives this handoff.
    assert_eq!(rx.recv_timeout(timeout).unwrap(), Some(id));
    assert!(results.recv_timeout(timeout).unwrap());
}

#[test]
fn headroom_cancellation_and_predecessor_errors_do_not_publish_a_successful_prefix() {
    let d = fixture();
    let (service, events) = manual_service(&d);
    let mut reserved = Vec::new();
    while let Ok(ticket) = d.reserve_stream() {
        reserved.push(ticket);
    }
    let count = service.logical.load(Ordering::Acquire);
    assert_eq!(reserved.len(), count);
    assert_eq!(count, MAX_PENDING);
    assert_eq!(service.count.load(Ordering::Acquire), 0);
    assert!(matches!(d.reserve_stream(),Err(e) if e.kind()==io::ErrorKind::WouldBlock));
    let occupied: Vec<_> = (0..MAX_PENDING)
        .map(|_| Permit::take(&service.count).unwrap())
        .collect();
    let ticket = reserved.pop().unwrap();
    let (tx, rx) = mpsc::channel();
    ticket
        .start(
            Duration::from_secs(5),
            |_| Err(io::ErrorKind::Interrupted.into()),
            move |ok| tx.send(ok).unwrap(),
        )
        .unwrap();
    let mut stream = events.recv().unwrap();
    assert!(!stream.advance());
    drop(occupied);
    assert!(stream.advance());
    assert!(!rx.recv().unwrap());
    drop((stream, reserved));
    assert_eq!(service.count.load(Ordering::Acquire), 0);
    assert_eq!(service.logical.load(Ordering::Acquire), 0);
    for (owner, status, already) in [
        (&d, Status::Failed(libc::EIO), false),
        (&d, Status::Unknown, false),
        (&fixture(), Status::Success, true),
    ] {
        let f = test_fence(owner, status);
        let (tx, rx) = mpsc::channel();
        d.reserve_stream()
            .unwrap()
            .start(
                Duration::from_secs(5),
                move |previous| {
                    assert!(
                        previous.is_none(),
                        "failed fence was handed to the next slice"
                    );
                    Ok(Some(f.clone()))
                },
                move |ok| tx.send(ok).unwrap(),
            )
            .unwrap();
        let mut stream = events.recv().unwrap();
        assert_eq!(stream.advance(), already);
        if !already {
            assert!(stream.advance());
        }
        assert!(!rx.recv().unwrap());
    }
    assert_eq!(service.count.load(Ordering::Acquire), 0);
    assert_eq!(service.logical.load(Ordering::Acquire), 0);
}

#[test]
fn timeout_shutdown_and_device_loss_release_step_owners_before_signalling_once() {
    for mode in 0..5 {
        let d = fixture();
        let (service, events) = manual_service(&d);
        let ticket = d.reserve_stream().unwrap();
        let (done, rx) = mpsc::channel();
        let resource = Arc::new(());
        let weak = Arc::downgrade(&resource);
        let timeout = if mode == 0 {
            Duration::ZERO
        } else {
            Duration::from_secs(5)
        };
        let mut events = Some(events);
        if mode == 1 {
            drop(events.take());
        }
        let status = ticket.start(
            timeout,
            move |_| {
                let _pin = &resource;
                panic!("cancelled task was executed")
            },
            move |ok| done.send((ok, weak.upgrade().is_none())).unwrap(),
        );
        assert_eq!(status.is_err(), mode == 1);
        if mode == 2 {
            d.0.lost.store(true, Ordering::Release);
        }
        let owner = Arc::downgrade(&d.0);
        let mut device = Some(d);
        if mode == 3 {
            drop(device.take());
        }
        if let Some(events) = events {
            let mut stream = events.recv().unwrap();
            if mode != 4 {
                assert!(stream.advance());
            }
        }
        assert_eq!(rx.recv().unwrap(), (false, true));
        assert!(rx.try_recv().is_err());
        assert_eq!(service.count.load(Ordering::Acquire), 0);
        assert_eq!(service.logical.load(Ordering::Acquire), 0);
        drop(device);
        assert!(owner.upgrade().is_none());
    }
}

#[test]
fn a_ready_slice_reserves_its_complete_bound_without_lending_unused_jobs() {
    use crate::submit::streams::MAX_SLICE;
    assert_eq!(MAX_SLICE, 27);
    for budget in [4, 6, MAX_SLICE] {
        let d = fixture();
        let (service, events) = manual_service(&d);
        let other = fixture();
        let (foreign, _events) = manual_service(&other);
        let mut held = (0..MAX_PENDING - budget + 1)
            .map(|_| service.take().unwrap())
            .collect::<Vec<_>>();
        let permit = d.reserve_stream().unwrap();
        let permit = match budget {
            4 => permit.indirect_group(),
            6 => permit.single_target(),
            _ => permit,
        };
        let current = service.clone();
        let (tx, rx) = mpsc::channel();
        let (end, done) = mpsc::channel();
        permit
            .start(
                Duration::from_secs(5),
                move |_| {
                    assert_eq!(current.count.load(Ordering::Acquire), MAX_PENDING);
                    assert!(current.slice(1).is_err());
                    let independent = foreign.take().unwrap();
                    assert_eq!(foreign.count.load(Ordering::Acquire), 1);
                    drop(independent);
                    let stolen = std::thread::scope(|s| s.spawn(|| current.take()).join().unwrap());
                    assert_eq!(stolen.unwrap_err().kind(), io::ErrorKind::WouldBlock);
                    // Keep three real permits past this step, the other jobs will
                    // not be emitted. The unused part returns immediately.
                    let live = current.take_many::<3>().unwrap();
                    for _ in 3..budget {
                        drop(current.take().unwrap());
                    }
                    assert!(current.take().is_err());
                    tx.send(live).unwrap();
                    Ok(None)
                },
                move |ok| end.send(ok).unwrap(),
            )
            .unwrap();
        let mut stream = events.recv().unwrap();
        assert!(!stream.advance());
        assert!(rx.try_recv().is_err());
        drop(held.pop());
        assert!(stream.advance());
        assert!(done.recv().unwrap());
        assert_eq!(service.count.load(Ordering::Acquire), held.len() + 3);
        let live = rx.recv().unwrap();
        drop((live, stream, held));
        assert_eq!(service.count.load(Ordering::Acquire), 0);
        assert_eq!(service.logical.load(Ordering::Acquire), 0);
        assert!(service.take().is_ok());
    }
}

#[test]
fn partial_and_unwinding_steps_release_only_unused_capacity() {
    let d = fixture();
    let (p, _) = manual_service(&d);
    for unwind in [false, true] {
        let mut issued = None;
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _scope = p.slice(27).unwrap().unwrap();
            issued = Some(p.take().unwrap());
            assert_eq!(p.count.load(Ordering::Acquire), 27);
            if unwind {
                panic!("simulated observer failure");
            }
        }));
        assert_eq!(outcome.is_err(), unwind);
        assert_eq!(p.count.load(Ordering::Acquire), 1);
        drop(issued);
        assert_eq!(p.count.load(Ordering::Acquire), 0);
    }
}
