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
fn a_cancelled_start_must_not_enter_its_first_poll() {
    let dev = Device::new(4, 1).unwrap();
    let (started, entered) = mpsc::channel();
    let (resume, release) = mpsc::channel();
    let (events, observed) = mpsc::channel();
    let cancel = dev.cancellation();
    let active = dev
        .submit(Submit::default(), move || {
            started.send(()).unwrap();
            // Hold the callback while another thread must be able to cancel.
            release.recv_timeout(LIMIT).unwrap();
            Ok(Box::new(move || {
                events.send(()).unwrap();
                Ok(true)
            }))
        })
        .unwrap();
    entered.recv_timeout(LIMIT).unwrap();
    assert_eq!(cancel.check(), Ok(()));
    dev.lose();
    assert_eq!(active.wait(Duration::ZERO), Err(Error::DeviceLost));
    resume.send(()).unwrap();
    drop(dev);
    assert_eq!(observed.try_recv(), Err(mpsc::TryRecvError::Disconnected));
    assert_eq!(cancel.check(), Err(Error::DeviceLost));
}

#[test]
fn loss_during_one_poll_stops_its_stream_and_the_next_running_queue() {
    let dev = Device::new(4, 2).unwrap();
    let queued = Arc::new(AtomicBool::new(false));
    let second = queued.clone();
    let (entered, wait) = mpsc::channel();
    let (resume, release) = mpsc::channel();
    let (observed, status) = mpsc::channel();
    let (ran, extra) = mpsc::channel();
    let more = ran.clone();
    let cancel = dev.cancellation();
    let a = dev
        .submit(Submit::default(), move || {
            Ok(Box::new(move || {
                if !queued.load(Ordering::Acquire) {
                    return Ok(false);
                }
                entered.send(()).unwrap();
                release.recv_timeout(LIMIT).unwrap();
                // Simulate the point between a completed fence and the
                // next operation in the same logical command stream.
                let ready = cancel.check();
                observed.send(ready).unwrap();
                if ready.is_ok() {
                    ran.send(()).unwrap();
                }
                Ok(true)
            }))
        })
        .unwrap();
    let b = dev
        .submit(
            Submit {
                queue: 1,
                ..Submit::default()
            },
            move || {
                second.store(true, Ordering::Release);
                Ok(Box::new(move || {
                    more.send(()).unwrap();
                    Ok(true)
                }))
            },
        )
        .unwrap();
    wait.recv_timeout(LIMIT).unwrap();
    assert_eq!(dev.stats().active, 2);
    dev.lose();
    resume.send(()).unwrap();
    assert_eq!(status.recv_timeout(LIMIT).unwrap(), Err(Error::DeviceLost));
    drop(dev);
    assert_eq!(extra.try_recv(), Err(mpsc::TryRecvError::Disconnected));
    for ticket in [a, b] {
        assert_eq!(ticket.status(), Some(Err(Error::DeviceLost)));
    }
}

#[test]
fn cancellation_preserves_the_original_cause_after_teardown() {
    let dev = Device::new(4, 1).unwrap();
    let cancel = dev.cancellation();
    drop(dev);
    assert_eq!(cancel.check(), Err(Error::Cancelled));
    for error in [Error::FenceUnknown, Error::FenceFailed(-5)] {
        let dev = Device::new(4, 1).unwrap();
        let cancel = dev.cancellation();
        let ticket = dev
            .submit(Submit::default(), move || Ok(Box::new(move || Err(error))))
            .unwrap();
        assert_eq!(ticket.wait(LIMIT), Err(error));
        assert_eq!(cancel.check(), Err(error));
        dev.lose();
        assert_eq!(dev.cancellation().check(), Err(error));
        drop(dev);
        assert_eq!(cancel.check(), Err(error));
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

#[test]
fn binary_submission_reservation_rolls_back_and_can_only_be_consumed_once() {
    let dev = Device::new(1, 1).unwrap();
    let blocked = dev.timeline(0);
    let binary = dev.binary();
    let wait = || Submit {
        queue: 1,
        binary_waits: vec![binary.clone()],
        ..Submit::default()
    };
    let signal = || Submit {
        binary_signals: vec![binary.clone()],
        ..Submit::default()
    };
    assert!(matches!(dev.sync(wait()), Err(Error::InvalidSync)));
    let producer = dev
        .sync(Submit {
            waits: vec![blocked.at(1)],
            ..signal()
        })
        .unwrap();
    assert!(matches!(dev.sync(signal()), Err(Error::InvalidSync)));
    assert!(matches!(dev.sync(wait()), Err(Error::BudgetExceeded)));
    dev.host_signal(blocked.at(1)).unwrap();
    producer.wait(LIMIT).unwrap();
    assert!(matches!(
        dev.sync(Submit {
            binary_waits: vec![binary.clone(), binary.clone()],
            ..Submit::default()
        }),
        Err(Error::InvalidSync)
    ));
    dev.sync(wait()).unwrap().wait(LIMIT).unwrap();
    assert!(matches!(dev.sync(wait()), Err(Error::InvalidSync)));
    dev.sync(signal()).unwrap().wait(LIMIT).unwrap();
    dev.sync(wait()).unwrap().wait(LIMIT).unwrap();
}

#[test]
fn presentation_consumption_precedes_binary_signal_reuse() {
    let dev = Device::new(6, 2).unwrap();
    let release_image = dev.timeline(0);
    let binary = dev.binary();
    let signal = || Submit {
        binary_signals: vec![binary.clone()],
        ..Submit::default()
    };
    dev.sync(signal()).unwrap();
    let present = dev
        .sync(Submit {
            binary_waits: vec![binary.clone()],
            ..waiting(1, &release_image, 1)
        })
        .unwrap();
    let reuse = dev.sync(signal()).unwrap();
    assert_eq!(reuse.wait(Duration::ZERO), Err(Error::Timeout));
    dev.host_signal(release_image.at(1)).unwrap();
    reuse.wait(LIMIT).unwrap();
    assert_eq!(present.status(), Some(Ok(())));
}

#[test]
fn host_timeline_wait_any_all_loss_and_64_bit_thresholds() {
    use g31_execution::WaitMode::{All, Any};
    let dev = Device::new(1, 1).unwrap();
    let a = dev.timeline(u64::from(u32::MAX));
    let b = dev.timeline(0);
    let points = [a.at(1 << 32), b.at(u64::MAX)];
    assert_eq!(dev.wait(&points, Any, Duration::ZERO), Err(Error::Timeout));
    dev.host_signal(a.at(1 << 32)).unwrap();
    dev.wait(&points, Any, Duration::ZERO).unwrap();
    assert_eq!(dev.wait(&points, All, Duration::ZERO), Err(Error::Timeout));
    dev.sync(Submit {
        signals: vec![b.at(u64::MAX)],
        ..Submit::default()
    })
    .unwrap();
    dev.wait(&points, All, LIMIT).unwrap();
    assert_eq!(dev.wait(&[], Any, LIMIT), Err(Error::InvalidSync));
    std::thread::scope(|s| {
        let waiter = s.spawn(|| dev.wait(&[a.at(u64::MAX)], All, LIMIT));
        dev.lose();
        assert_eq!(waiter.join().unwrap(), Err(Error::DeviceLost));
    });
}
