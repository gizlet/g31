//! CPU-only: observe the same retirement transitions used for submitted
//! rendering without ever acquiring a render node or submitting work.
use super::*;
const LIMIT: Duration = Duration::from_secs(5);

#[test]
fn late_or_early_registration_never_needs_a_physical_credit() {
    for order in 0..3 {
        let d = fixture();
        let (service, events) = manual_service(&d);
        let hardware: Vec<_> = (0..MAX_PENDING).map(|_| service.take().unwrap()).collect();
        let logical: Vec<_> = (1..MAX_PENDING)
            .map(|_| d.reserve_stream().unwrap())
            .collect();
        let registration = d.reserve_stream().unwrap();
        assert!(matches!(d.reserve_stream(),Err(e) if e.kind()==io::ErrorKind::WouldBlock));
        let fence = test_fence(&d, Status::Active);
        let (tx, rx) = mpsc::channel();
        let live = service.clone();
        if order == 0 {
            fence.finish(Status::Success);
        }
        registration
            .observe(fence.clone(), LIMIT, move |ok| {
                assert_eq!(live.count.load(Ordering::Acquire), MAX_PENDING);
                assert_eq!(live.logical.load(Ordering::Acquire), MAX_PENDING - 1);
                // The retiring observer returns its own token before waking a client.
                let _reusable = Permit::take(&live.logical).unwrap();
                tx.send(ok).unwrap();
            })
            .unwrap();
        if order == 1 {
            fence.finish(Status::Success);
        }
        let mut event = events.recv().unwrap();
        if order == 2 {
            for _ in 0..4 {
                assert!(!event.advance());
            }
            assert!(rx.try_recv().is_err());
            fence.finish(Status::Success);
        }
        drop(fence);
        assert!(event.advance());
        assert!(event.advance());
        drop(event);
        assert!(rx.recv_timeout(LIMIT).unwrap());
        assert!(rx.try_recv().is_err());
        drop((hardware, logical));
        assert_eq!(service.count.load(Ordering::Acquire), 0);
        assert_eq!(service.logical.load(Ordering::Acquire), 0);
    }
}

#[test]
fn success_follows_dependency_audit_and_pin_retirement() {
    for fail in 0..3 {
        let d = fixture();
        let (service, events) = manual_service(&d);
        let mut geometry = pending(&d, vec![]);
        let mut fragment = pending(&d, vec![geometry.fence.clone()]);
        fragment.buffers.push(geometry.buffers[0].clone());
        let bo = Arc::downgrade(&geometry.buffers[0].0);
        let (tx, rx) = mpsc::channel();
        let audited = Arc::new(AtomicBool::new(false));
        let check = audited.clone();
        fragment.leases.check = Some(Box::new(move || {
            check.store(true, Ordering::Release);
            if fail == 2 {
                Err(invalid("injected failed writeback"))
            } else {
                Ok(())
            }
        }));
        d.reserve_stream()
            .unwrap()
            .observe(fragment.fence.clone(), LIMIT, move |ok| {
                tx.send((ok, bo.upgrade().is_none(), audited.load(Ordering::Acquire)))
                    .unwrap();
            })
            .unwrap();
        let mut observed = events.recv().unwrap();
        assert!(!fragment.advance_with(export, |_| Ok(Status::Success), ready));
        assert!(!observed.advance());
        assert!(rx.try_recv().is_err());
        assert!(geometry.advance_with(
            export,
            |_| Ok(if fail == 1 {
                Status::Failed(libc::EINVAL)
            } else {
                Status::Success
            }),
            ready
        ));
        assert!(!observed.advance());
        assert!(fragment.advance_with(export, |_| unreachable!(), ready));
        assert!(observed.advance());
        assert_eq!(
            rx.recv_timeout(LIMIT).unwrap(),
            (fail == 0, true, fail != 1)
        );
        assert!(rx.try_recv().is_err());
        assert_eq!(service.logical.load(Ordering::Acquire), 0);
    }
}

#[test]
fn failures_cannot_strand_a_waiter_or_recycle_unknown_gpu_storage() {
    for mode in 0..8 {
        let d = fixture();
        let (service, events) = manual_service(&d);
        let ticket = d.reserve_stream().unwrap();
        let owner = if mode == 0 { fixture() } else { d.clone() };
        let mut job = pending(&owner, vec![]);
        let bo = Arc::downgrade(&job.buffers[0].0);
        let mut events = Some(events);
        match mode {
            1 => job.fence.0.deferred.store(true, Ordering::Release),
            2 => drop(events.take()),
            3 => d.0.lost.store(true, Ordering::Release),
            _ => {}
        }
        let (tx, rx) = mpsc::channel();
        let timeout = if mode == 4 { Duration::ZERO } else { LIMIT };
        let r = ticket
            .single_target()
            .observe(job.fence.clone(), timeout, move |ok| tx.send(ok).unwrap());
        assert_eq!(r.is_err(), mode < 4);
        if mode >= 4 {
            let mut observer = events.unwrap().recv_timeout(LIMIT).unwrap();
            if mode == 5 {
                d.0.lost.store(true, Ordering::Release);
            }
            if mode == 6 {
                assert!(!job.advance_with(export, |_| Err(invalid("unobservable")), |_| false));
            }
            // Dropping an accepted notification during service shutdown
            // must cancel it even if its previous fence is still active.
            if mode != 7 {
                assert!(observer.advance());
            }
            drop(observer);
        }
        assert!(!rx.recv_timeout(LIMIT).unwrap());
        assert!(rx.try_recv().is_err());
        assert_eq!(service.logical.load(Ordering::Acquire), 0);
        assert!(bo.upgrade().is_some());
        assert!(job.advance_with(export, |_| Ok(Status::Success), ready));
        assert!(bo.upgrade().is_none());
        assert!(rx.try_recv().is_err());
    }
}

#[test]
fn existing_service_notifies_without_polling_or_new_work() {
    let d = fixture();
    let owner = Arc::downgrade(&d.0);
    let active = test_fence(&d, Status::Active);
    let (tx, rx) = mpsc::channel();
    let marker = tx.clone();
    d.reserve_stream()
        .unwrap()
        .observe(active.clone(), LIMIT, move |ok| {
            marker.send((1, ok)).unwrap()
        })
        .unwrap();
    let marker = tx.clone();
    d.reserve_stream()
        .unwrap()
        .observe(test_fence(&d, Status::Success), LIMIT, move |ok| {
            marker.send((2, ok)).unwrap()
        })
        .unwrap();
    assert_eq!(rx.recv_timeout(LIMIT).unwrap(), (2, true));
    active.finish(Status::Success);
    assert_eq!(rx.recv_timeout(LIMIT).unwrap(), (1, true));
    drop(active);
    // The caller can release its device and fence immediately after
    // registering. No later client call should be needed to time out.
    d.reserve_stream()
        .unwrap()
        .observe(
            test_fence(&d, Status::Active),
            Duration::from_millis(10),
            move |ok| tx.send((3, ok)).unwrap(),
        )
        .unwrap();
    drop(d);
    assert_eq!(rx.recv_timeout(LIMIT).unwrap(), (3, false));
    assert!(owner.upgrade().is_none());
}
