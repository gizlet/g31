use g31_execution::{Device, Error, Submit, Timeline};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::Duration,
};

const LIMIT: Duration = Duration::from_secs(3);

fn waiting(queue: u32, sem: &Timeline, value: u64) -> Submit {
    Submit {
        queue,
        waits: vec![sem.at(value)],
        ..Submit::default()
    }
}

#[test]
fn wait_12_no_worker_slot_held_by_future_host_or_queue_wait() {
    for signaler in 0..3 {
        let dev = Device::new(1, 1).unwrap();
        let sem = dev.timeline(0);
        let (tx, rx) = mpsc::channel();
        let ticket = dev
            .submit(waiting(0, &sem, 10), move || {
                tx.send(()).unwrap();
                Ok(Box::new(|| Ok(true)))
            })
            .unwrap();
        assert_eq!(dev.stats().active, 0);
        assert!(matches!(
            dev.sync(waiting(1, &sem, 11)),
            Err(Error::BudgetExceeded)
        ));
        assert_eq!(ticket.wait(Duration::ZERO), Err(Error::Timeout));
        match signaler {
            0 => dev.host_signal(sem.at(12)).unwrap(),
            1 => std::thread::scope(|s| {
                s.spawn(|| dev.host_signal(sem.at(12)).unwrap());
            }),
            _ => {
                let signal = dev
                    .sync(Submit {
                        queue: 1,
                        signals: vec![sem.at(12)],
                        ..Submit::default()
                    })
                    .unwrap();
                signal.wait(LIMIT).unwrap();
                assert_eq!(dev.stats().peak_pending, 2);
            }
        }
        // No intervening operation flushes the device.
        rx.recv_timeout(LIMIT).unwrap();
        ticket.wait(LIMIT).unwrap();
        assert_eq!(dev.stats().peak_active, 1);
        assert_eq!(dev.stats().full, 1);
        assert_eq!(sem.value(), 12);
    }
}

#[test]
fn vk_async_empty_submit_waits_for_entire_fan_in() {
    let dev = Device::new(8, 2).unwrap();
    let sem = dev.timeline(4);
    let (tx, rx) = mpsc::channel();
    let ready = Arc::new(AtomicBool::new(false));
    let poll = ready.clone();
    let first = dev
        .submit(Submit::default(), move || {
            tx.send(()).unwrap();
            Ok(Box::new(move || Ok(poll.load(Ordering::Acquire))))
        })
        .unwrap();
    rx.recv_timeout(LIMIT).unwrap();
    let second = dev
        .sync(Submit {
            queue: 1,
            ..Submit::default()
        })
        .unwrap();
    let fan_in = dev
        .sync(Submit {
            queue: 2,
            after: vec![first.clone(), second.clone()],
            signals: vec![sem.at(10)],
            ..Submit::default()
        })
        .unwrap();
    let ordered = dev.sync(Submit::default()).unwrap();
    second.wait(LIMIT).unwrap();
    assert_eq!(ordered.status(), None);
    assert_eq!(fan_in.status(), None);
    assert_eq!(sem.value(), 4);
    ready.store(true, Ordering::Release);
    fan_in.wait(LIMIT).unwrap();
    ordered.wait(LIMIT).unwrap();
    assert_eq!(first.status(), Some(Ok(())));
    assert_eq!(sem.value(), 10);
    assert_eq!(dev.stats().peak_active, 2);
}

#[test]
fn sync_05_reserved_signal_is_not_an_observed_counter() {
    let dev = Device::new(8, 2).unwrap();
    let sem = dev.timeline(4);
    let first = dev
        .sync(Submit {
            signals: vec![sem.at(8)],
            ..waiting(0, &sem, 7)
        })
        .unwrap();
    let last = dev
        .sync(Submit {
            queue: 1,
            signals: vec![sem.at(12)],
            ..Submit::default()
        })
        .unwrap();
    assert!(matches!(
        dev.host_signal(sem.at(8)),
        Err(Error::InvalidSync)
    ));
    assert!(matches!(
        dev.sync(Submit {
            signals: vec![sem.at(8)],
            ..Submit::default()
        }),
        Err(Error::InvalidSync)
    ));
    assert_eq!(last.wait(Duration::ZERO), Err(Error::Timeout));
    assert_eq!(sem.value(), 4);
    dev.host_signal(sem.at(7)).unwrap();
    last.wait(LIMIT).unwrap();
    assert_eq!(first.status(), Some(Ok(())));
    assert_eq!(sem.value(), 12);
    assert_eq!(dev.host_signal(sem.at(12)), Err(Error::InvalidSync));
}

#[test]
fn fence_14_failed_predecessor_and_unknown_fence_never_signal_success() {
    for failure in [Error::FenceFailed(-5), Error::FenceUnknown] {
        let dev = Device::new(4, 2).unwrap();
        let begin = dev.timeline(0);
        let done = dev.timeline(0);
        let first = dev
            .submit(waiting(0, &begin, 1), move || {
                Ok(Box::new(move || Err(failure)))
            })
            .unwrap();
        let dependent = dev
            .sync(Submit {
                queue: 1,
                after: vec![first.clone()],
                signals: vec![done.at(1)],
                ..Submit::default()
            })
            .unwrap();
        dev.host_signal(begin.at(1)).unwrap();
        assert_eq!(first.wait(LIMIT), Err(failure));
        assert_eq!(dependent.wait(LIMIT), Err(failure));
        assert_eq!(done.value(), 0);
        assert_eq!(dev.stats().active, 0);
    }
}

#[test]
fn loss_and_teardown_release_all_waiters_and_reject_foreign_work() {
    for lose in [false, true] {
        let dev = Device::new(8, 1).unwrap();
        let other = Device::new(1, 1).unwrap();
        let sem = dev.timeline(0);
        let blocked = dev.sync(waiting(0, &sem, 1)).unwrap();
        assert!(matches!(
            other.sync(waiting(0, &sem, 1)),
            Err(Error::InvalidSync)
        ));
        assert!(matches!(
            other.sync(Submit {
                after: vec![blocked.clone()],
                ..Submit::default()
            }),
            Err(Error::InvalidSync)
        ));
        let (tx, rx) = mpsc::channel();
        let active = dev
            .submit(
                Submit {
                    queue: 1,
                    ..Submit::default()
                },
                move || {
                    tx.send(()).unwrap();
                    Ok(Box::new(|| Ok(false)))
                },
            )
            .unwrap();
        rx.recv_timeout(LIMIT).unwrap();
        std::thread::scope(|s| {
            for ticket in [blocked.clone(), blocked, active.clone(), active] {
                s.spawn(move || {
                    assert_eq!(
                        ticket.wait(LIMIT),
                        Err(if lose {
                            Error::DeviceLost
                        } else {
                            Error::Cancelled
                        })
                    )
                });
            }
            if lose {
                dev.lose();
                assert!(matches!(
                    dev.sync(Submit::default()),
                    Err(Error::DeviceLost)
                ));
            }
            drop(dev);
        });
    }
}

#[test]
fn repeated_registration_and_signal_has_no_lost_wakeup() {
    let dev = Device::new(1, 1).unwrap();
    let sem = dev.timeline(0);
    for i in 1..=512 {
        let ticket = dev.sync(waiting(0, &sem, i)).unwrap();
        dev.host_signal(sem.at(i)).unwrap();
        ticket.wait(LIMIT).unwrap();
    }
    assert_eq!(dev.stats().pending, 0);
}
