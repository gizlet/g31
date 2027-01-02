//! Submissions that the CPU prepares while the GPU still works on others.
use g31_execution::{Device, Error, Submit, Ticket};
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc::{Receiver, RecvTimeoutError, Sender, channel},
    },
    thread::{self, ThreadId},
    time::Duration,
};

const LIMIT: Duration = Duration::from_secs(3);
/// Long enough for something wrong to happen.
const QUIET: Duration = Duration::from_millis(30);

/// A GPU that ends its work when the test says so. It reports every part of a
/// submission with its name and the thread that ran it.
struct Gpu {
    dev: Device,
    log: Sender<(&'static str, ThreadId)>,
    seen: Receiver<(&'static str, ThreadId)>,
}

struct Work {
    ticket: Ticket,
    ended: Arc<AtomicBool>,
    polls: Arc<AtomicUsize>,
}

impl Gpu {
    fn new(dev: Device) -> Self {
        let (log, seen) = channel();
        Self { dev, log, seen }
    }

    fn submit(&self, name: &'static str, submit: Submit, inline: bool) -> Work {
        let ended = Arc::new(AtomicBool::new(false));
        let polls = Arc::new(AtomicUsize::new(0));
        let (log, end, count) = (self.log.clone(), ended.clone(), polls.clone());
        let ticket = self
            .dev
            .submit_staged(
                submit,
                inline,
                move || {
                    log.send((name, thread::current().id())).unwrap();
                    Ok(Box::new(|| Ok(true)))
                },
                move || {
                    Ok(Box::new(move || {
                        count.fetch_add(1, Ordering::AcqRel);
                        Ok(end.load(Ordering::Acquire))
                    }))
                },
                || (),
            )
            .unwrap();
        Work {
            ticket,
            ended,
            polls,
        }
    }

    fn end(&self, work: &Work) {
        work.ended.store(true, Ordering::Release);
        self.dev.waker().wake();
    }

    #[track_caller]
    fn expect(&self, name: &str) -> ThreadId {
        let (seen, thread) = self.seen.recv_timeout(LIMIT).unwrap();
        assert_eq!(seen, name);
        thread
    }

    #[track_caller]
    fn quiet(&self) {
        assert_eq!(
            self.seen.recv_timeout(QUIET),
            Err(RecvTimeoutError::Timeout)
        );
    }
}

/// One thread of its own for encoding, or a single one for everything.
fn devices() -> [Gpu; 2] {
    [Device::staged(4), Device::new(4, 2)].map(|dev| Gpu::new(dev.unwrap()))
}

#[test]
fn work_is_prepared_while_earlier_work_runs_and_ends_in_order() {
    for gpu in devices() {
        let sem = gpu.dev.timeline(0);
        let signal = |value| Submit {
            signals: vec![sem.at(value)],
            ..Submit::default()
        };
        let a = gpu.submit("a", signal(1), false);
        let b = gpu.submit("b", signal(2), false);
        gpu.expect("a");
        gpu.expect("b");
        // The end of the later one alone means nothing yet.
        gpu.end(&b);
        assert_eq!(b.ticket.wait(QUIET), Err(Error::Timeout));
        assert_eq!((a.ticket.status(), sem.value()), (None, 0));
        gpu.end(&a);
        b.ticket.wait(LIMIT).unwrap();
        assert_eq!((a.ticket.status(), sem.value()), (Some(Ok(())), 2));
        assert_eq!((gpu.dev.stats().pending, gpu.dev.stats().active), (0, 0));
    }
}

#[test]
fn waits_hold_back_all_later_work() {
    for gpu in devices() {
        let sem = gpu.dev.timeline(0);
        let wait = Submit {
            waits: vec![sem.at(1)],
            ..Submit::default()
        };
        let a = gpu.submit("a", wait, true);
        let b = gpu.submit("b", Submit::default(), true);
        gpu.quiet();
        gpu.dev.host_signal(sem.at(1)).unwrap();
        gpu.expect("a");
        gpu.expect("b");
        gpu.end(&a);
        gpu.end(&b);
        b.ticket.wait(LIMIT).unwrap();
    }
}

#[test]
fn a_present_follows_the_picture_and_does_not_hold_back_the_next() {
    for gpu in devices() {
        let ready = gpu.dev.binary();
        let a = gpu.submit(
            "a",
            Submit {
                binary_signals: vec![ready.clone()],
                ..Submit::default()
            },
            false,
        );
        let (log, shown) = (gpu.log.clone(), Arc::new(AtomicBool::new(false)));
        let screen = shown.clone();
        let present = gpu
            .dev
            .submit(
                Submit {
                    binary_waits: vec![ready.clone()],
                    ..Submit::default()
                },
                move || {
                    log.send(("present", thread::current().id())).unwrap();
                    Ok(Box::new(move || Ok(screen.load(Ordering::Acquire))))
                },
            )
            .unwrap();
        let b = gpu.submit("b", Submit::default(), false);
        gpu.expect("a");
        gpu.expect("b");
        gpu.quiet();
        gpu.end(&a);
        gpu.end(&b);
        gpu.expect("present");
        assert_eq!(b.ticket.wait(QUIET), Err(Error::Timeout));
        shown.store(true, Ordering::Release);
        b.ticket.wait(LIMIT).unwrap();
        assert_eq!(present.status(), Some(Ok(())));
    }
}

#[test]
fn a_semaphore_stands_for_the_end_of_the_work() {
    for gpu in devices() {
        let (binary, timeline) = (gpu.dev.binary(), gpu.dev.timeline(0));
        let a = gpu.submit(
            "a",
            Submit {
                binary_signals: vec![binary.clone()],
                signals: vec![timeline.at(5)],
                ..Submit::default()
            },
            false,
        );
        // The same semaphore can carry the next signal at once.
        let b = gpu.submit(
            "b",
            Submit {
                binary_waits: vec![binary.clone()],
                binary_signals: vec![binary.clone()],
                ..Submit::default()
            },
            false,
        );
        let c = gpu.submit(
            "c",
            Submit {
                binary_waits: vec![binary.clone()],
                waits: vec![timeline.at(5)],
                ..Submit::default()
            },
            false,
        );
        gpu.expect("a");
        gpu.quiet();
        gpu.end(&a);
        gpu.expect("b");
        gpu.quiet();
        gpu.end(&b);
        gpu.expect("c");
        gpu.end(&c);
        c.ticket.wait(LIMIT).unwrap();
    }
}

#[test]
fn the_calling_thread_encodes_only_if_nothing_is_ahead() {
    let gpu = Gpu::new(Device::staged(4).unwrap());
    let here = thread::current().id();
    let a = gpu.submit("a", Submit::default(), true);
    assert_eq!(gpu.expect("a"), here);
    // Work on the GPU is not in the way.
    let b = gpu.submit("b", Submit::default(), true);
    assert_eq!(gpu.expect("b"), here);
    let c = gpu.submit("c", Submit::default(), false);
    assert_ne!(gpu.expect("c"), here);
    let sem = gpu.dev.timeline(0);
    let wait = Submit {
        waits: vec![sem.at(1)],
        ..Submit::default()
    };
    let d = gpu.submit("d", wait, false);
    let e = gpu.submit("e", Submit::default(), true);
    gpu.quiet();
    gpu.dev.host_signal(sem.at(1)).unwrap();
    assert_ne!(gpu.expect("d"), here);
    assert_ne!(gpu.expect("e"), here);
    for work in [&a, &b, &c, &d, &e] {
        gpu.end(work);
    }
    e.ticket.wait(LIMIT).unwrap();
}

#[test]
fn others_come_second_while_the_calling_thread_still_encodes() {
    for gpu in devices() {
        let (go, until) = channel();
        let (dev, log) = (&gpu.dev, gpu.log.clone());
        thread::scope(|scope| {
            let first = scope.spawn(move || {
                let encode = move || {
                    log.send(("first", thread::current().id())).unwrap();
                    until.recv_timeout(LIMIT).unwrap();
                    Ok(Box::new(|| Ok(true)) as _)
                };
                dev.submit_staged(
                    Submit::default(),
                    true,
                    encode,
                    || Ok(Box::new(|| Ok(true))),
                    || (),
                )
            });
            gpu.expect("first");
            let second = gpu.submit("second", Submit::default(), true);
            gpu.quiet();
            go.send(()).unwrap();
            let first = first.join().unwrap().unwrap();
            first.wait(LIMIT).unwrap();
            gpu.expect("second");
            assert_eq!(second.ticket.status(), None);
            gpu.end(&second);
            second.ticket.wait(LIMIT).unwrap();
        });
    }
}

#[test]
fn running_work_is_left_alone_until_the_waker_calls() {
    for gpu in devices() {
        let a = gpu.submit("a", Submit::default(), false);
        gpu.expect("a");
        while a.polls.load(Ordering::Acquire) == 0 {
            thread::yield_now();
        }
        // Without the call it would be asked every millisecond.
        thread::sleep(QUIET);
        let polls = a.polls.load(Ordering::Acquire);
        assert!(polls <= 3, "{polls} polls");
        gpu.end(&a);
        a.ticket.wait(LIMIT / 20).unwrap();
        // No call is lost, whenever it comes.
        for _ in 0..512 {
            let work = gpu.submit("b", Submit::default(), true);
            gpu.end(&work);
            work.ticket.wait(LIMIT / 20).unwrap();
        }
    }
}

#[test]
fn a_failure_in_either_part_reaches_every_ticket() {
    for inline in [false, true] {
        for encode in [false, true] {
            for dev in [Device::staged(4), Device::new(4, 2)] {
                let gpu = Gpu::new(dev.unwrap());
                let a = gpu.submit("a", Submit::default(), true);
                let failed = gpu
                    .dev
                    .submit_staged(
                        Submit::default(),
                        inline,
                        move || {
                            if encode {
                                return Err(Error::FenceFailed(-5));
                            }
                            Ok(Box::new(|| Ok(true)))
                        },
                        || Ok(Box::new(|| Err(Error::FenceFailed(-5)))),
                        || (),
                    )
                    .unwrap();
                if !encode {
                    gpu.end(&a);
                    assert_eq!(a.ticket.wait(LIMIT), Ok(()));
                }
                assert_eq!(failed.wait(LIMIT), Err(Error::FenceFailed(-5)));
                assert!(a.ticket.status().is_some());
                assert!(gpu.dev.sync(Submit::default()).is_err());
            }
        }
    }
}

#[test]
fn a_panic_on_the_calling_thread_loses_the_device() {
    let dev = Device::staged(4).unwrap();
    let run = AssertUnwindSafe(|| {
        dev.submit_staged(
            Submit::default(),
            true,
            || panic!("expected by the test"),
            || Ok(Box::new(|| Ok(true))),
            || (),
        )
    });
    assert!(catch_unwind(run).is_err());
    assert_eq!(dev.cancellation().check(), Err(Error::DeviceLost));
}

#[test]
fn work_that_ends_at_once_is_finished_by_the_thread_that_made_it() {
    for gpu in devices() {
        let log = gpu.log.clone();
        let ticket = gpu.dev.submit_staged(
            Submit::default(),
            true,
            || Ok(Box::new(|| Ok(true))),
            move || {
                log.send(("end", thread::current().id())).unwrap();
                Ok(Box::new(|| Ok(true)))
            },
            || (),
        );
        assert_eq!(ticket.unwrap().status(), Some(Ok(())));
        assert_eq!(gpu.expect("end"), thread::current().id());
        assert_eq!((gpu.dev.stats().pending, gpu.dev.stats().active), (0, 0));
    }
}

#[test]
fn nobody_asks_for_work_that_goes_on_before_a_wake() {
    for gpu in devices() {
        let a = gpu.submit("a", Submit::default(), true);
        assert_eq!((a.ticket.status(), gpu.dev.stats().active), (None, 0));
        // The next one is behind it.
        let b = gpu.submit("b", Submit::default(), true);
        gpu.end(&b);
        assert_eq!(b.ticket.wait(QUIET), Err(Error::Timeout));
        let polls = a.polls.load(Ordering::Acquire);
        assert_eq!(a.ticket.wait(QUIET), Err(Error::Timeout));
        assert_eq!(a.polls.load(Ordering::Acquire), polls);
        gpu.end(&a);
        b.ticket.wait(LIMIT).unwrap();
        assert_eq!(a.ticket.status(), Some(Ok(())));
    }
}

#[test]
fn a_wake_during_the_first_poll_is_not_lost() {
    for gpu in devices() {
        let waker = gpu.dev.waker();
        let mut ended = false;
        let ticket = gpu.dev.submit_staged(
            Submit::default(),
            true,
            || Ok(Box::new(|| Ok(true))),
            move || {
                Ok(Box::new(move || {
                    waker.wake();
                    Ok(std::mem::replace(&mut ended, true))
                }))
            },
            || (),
        );
        ticket.unwrap().wait(LIMIT).unwrap();
    }
}

#[test]
fn a_thread_that_always_waits_at_once_does_so_where_it_submits() {
    for gpu in devices() {
        // A busy machine can stop the thread between the two calls.
        let waited = (0..1000).any(|_| {
            let ended = Arc::new(AtomicBool::new(false));
            let (end, here) = (ended.clone(), AtomicBool::new(false));
            let ticket = gpu.dev.submit_staged(
                Submit::default(),
                true,
                || Ok(Box::new(|| Ok(true))),
                move || Ok(Box::new(move || Ok(end.load(Ordering::Acquire)))),
                || {
                    here.store(true, Ordering::Relaxed);
                    ended.store(true, Ordering::Release);
                },
            );
            let ticket = ticket.unwrap();
            assert_eq!(ticket.status().is_some(), here.load(Ordering::Relaxed));
            let _ = ticket.wait(Duration::from_nanos(1));
            ended.store(true, Ordering::Release);
            gpu.dev.waker().wake();
            ticket.wait(LIMIT).unwrap();
            here.into_inner()
        });
        assert!(waited);
    }
}
