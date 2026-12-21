//! One progress thread per device, shared by all logical queues. Only ready
//! work may allocate descriptors or consume a hardware submission slot.
//! Backend submission and fence queries always run outside the state lock.

use crate::Error;
use std::{
    collections::VecDeque,
    sync::{
        Arc, Condvar, Mutex, MutexGuard, OnceLock, TryLockError, Weak,
        atomic::{AtomicU64, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

/// A nonblocking snapshot of the first terminal device error. Holding
/// this handle never keeps the scheduler, tickets or progress thread alive.
/// A backend processing multiple operations within one callback must
/// check before each new operation. In-flight work retains its usual
/// retirement obligations even when cancellation races the last check.
#[derive(Clone)]
pub struct Cancellation(Arc<Stop>);

#[derive(Default)]
struct Stop {
    error: OnceLock<Error>,
    publication: Mutex<()>,
}

impl Cancellation {
    pub fn check(&self) -> Result<(), Error> {
        self.0.error.get().copied().map_or(Ok(()), Err)
    }

    /// Publish a prepared group of metadata stores atomically with respect
    /// to device cancellation. The caller already owns every destination
    /// lock and must release them all before retrying a false result. Only
    /// plain copies run under this gate, without callbacks or queue access.
    pub fn publish<T: Copy>(&self, updates: &mut [(MutexGuard<'_, T>, T)]) -> Result<bool, Error> {
        let _gate = match self.0.publication.try_lock() {
            Ok(lock) => lock,
            Err(TryLockError::WouldBlock) => return Ok(false),
            Err(TryLockError::Poisoned(_)) => return Err(Error::DeviceLost),
        };
        self.check()?;
        for (destination, value) in updates {
            **destination = *value;
        }
        Ok(true)
    }

    fn stop(&self, error: Error) -> bool {
        // The scheduler lock may precede this lock. A publisher never
        // acquires the scheduler lock or any other lock while inside it.
        let _gate = self.0.publication.lock().unwrap_or_else(|e| e.into_inner());
        self.0.error.set(error).is_ok()
    }
}

/// A logical timeline counter. Kernel sync objects remain binary.
#[derive(Clone)]
pub struct Timeline {
    owner: Weak<Shared>,
    value: Arc<AtomicU64>,
}

impl Timeline {
    pub fn value(&self) -> u64 {
        self.value.load(Ordering::Acquire)
    }
    pub fn at(&self, value: u64) -> Point {
        Point {
            timeline: self.clone(),
            value,
        }
    }

    fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.value, &other.value)
    }
}

#[derive(Clone)]
pub struct Point {
    timeline: Timeline,
    value: u64,
}

/// A ticket exists only after an accepted submission. It can also serve as
/// the payload of a binary semaphore. Timeouts leave the payload untouched.
#[derive(Clone)]
pub struct Ticket {
    owner: Weak<Shared>,
    result: Arc<Outcome>,
}

#[derive(Default)]
struct Outcome {
    status: Mutex<Option<Result<(), Error>>>,
    done: Condvar,
}

impl Ticket {
    pub fn status(&self) -> Option<Result<(), Error>> {
        *self.result.status.lock().unwrap()
    }

    pub fn wait(&self, timeout: Duration) -> Result<(), Error> {
        let status = self.result.status.lock().unwrap();
        if let Some(result) = *status {
            return result;
        }
        let (guard, _) = self
            .result
            .done
            .wait_timeout_while(status, timeout, |v| v.is_none())
            .unwrap();
        guard.unwrap_or(Err(Error::Timeout))
    }

    fn finish(&self, result: Result<(), Error>) {
        *self.result.status.lock().unwrap() = Some(result);
        self.result.done.notify_all();
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum WaitMode {
    Any,
    All,
}

/// A binary semaphore has at most one unconsumed submitted producer.
/// Reserving a wait is atomic with the enclosing submit. A subsequent signal
/// must not execute until the consumer has finished using the old payload.
#[derive(Clone)]
pub struct Binary {
    owner: Weak<Shared>,
    slot: Arc<Mutex<Payload>>,
}

enum Payload {
    Idle,
    Signal(Ticket),
    Wait(Ticket),
}

impl Binary {
    fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.slot, &other.slot)
    }
}

#[derive(Default)]
pub struct Submit {
    pub binary_waits: Vec<Binary>,
    pub binary_signals: Vec<Binary>,
    pub queue: u32,
    pub waits: Vec<Point>,
    pub signals: Vec<Point>,
    /// Completion of all antecedents is required. Unlike timeline waits these
    /// cannot refer to a signal operation that has yet to be submitted.
    pub after: Vec<Ticket>,
}

impl Submit {
    // Both methods run with the owning device state locked. No slot is
    // mutated until every validation and budget check has succeeded.
    fn binary_dependencies(&mut self, owner: &Weak<Shared>) -> Result<(), Error> {
        for (index, sem) in self.binary_waits.iter().enumerate() {
            if !sem.owner.ptr_eq(owner) || self.binary_waits[..index].iter().any(|s| s.same(sem)) {
                return Err(Error::InvalidSync);
            }
            let slot = sem.slot.lock().unwrap();
            let Payload::Signal(producer) = &*slot else {
                return Err(Error::InvalidSync);
            };
            self.after.push(producer.clone());
        }
        for (index, sem) in self.binary_signals.iter().enumerate() {
            if !sem.owner.ptr_eq(owner) || self.binary_signals[..index].iter().any(|s| s.same(sem))
            {
                return Err(Error::InvalidSync);
            }
            match &*sem.slot.lock().unwrap() {
                Payload::Wait(consumer) => self.after.push(consumer.clone()),
                Payload::Signal(_) if !self.binary_waits.iter().any(|w| w.same(sem)) => {
                    return Err(Error::InvalidSync);
                }
                _ => (),
            }
        }
        Ok(())
    }

    fn reserve_binary(&self, ticket: &Ticket) {
        for sem in &self.binary_waits {
            *sem.slot.lock().unwrap() = Payload::Wait(ticket.clone());
        }
        for sem in &self.binary_signals {
            *sem.slot.lock().unwrap() = Payload::Signal(ticket.clone());
        }
    }

    fn ready(&self) -> bool {
        self.waits.iter().all(|p| p.timeline.value() >= p.value)
            && self.after.iter().all(|t| t.status() == Some(Ok(())))
    }
}

/// Return Ok(false) for an active fence, Ok(true) only after verified success.
/// A wakeup or a successful submit alone does not establish completion.
/// The closure owns the execution leases. On early drop the backend must
/// quarantine any live resources until the kernel has stopped using them.
pub type Poll = Box<dyn FnMut() -> Result<bool, Error> + Send + 'static>;
type Work = Box<dyn FnOnce() -> Result<Poll, Error> + Send + 'static>;

struct Job {
    submit: Submit,
    ticket: Ticket,
    start: Option<Work>,
    accepted: Instant,
}

struct Running {
    ticket: Ticket,
    poll: Poll,
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct QueueStats {
    pub pending: usize,
    pub active: usize,
    pub peak_pending: usize,
    pub peak_active: usize,
    pub longest_wait: Duration,
    pub full: u64,
}

struct State {
    jobs: VecDeque<Job>,
    stats: QueueStats,
}

impl State {
    fn next(&self, max_active: usize) -> Option<usize> {
        if self.stats.active >= max_active {
            return None;
        }
        self.jobs.iter().enumerate().position(|(i, job)| {
            job.start.is_some()
                && job.submit.ready()
                && !self
                    .jobs
                    .iter()
                    .take(i)
                    .any(|j| j.submit.queue == job.submit.queue)
        })
    }

    fn pending_signals<'a>(
        &'a self,
        sem: &'a Timeline,
    ) -> impl DoubleEndedIterator<Item = u64> + 'a {
        self.jobs
            .iter()
            .flat_map(|j| &j.submit.signals)
            .filter(move |s| s.timeline.same(sem))
            .map(|s| s.value)
    }
}

struct Shared {
    state: Mutex<State>,
    cancel: Cancellation,
    changed: Condvar,
    max_pending: usize,
    max_active: usize,
}

impl Shared {
    fn stop(&self, error: Error) {
        let mut state = self.state.lock().unwrap();
        // Serialize publication with admission and waiter registration.
        // Callbacks can observe it without holding the scheduler mutex.
        if !self.cancel.stop(error) {
            return;
        }
        let jobs = std::mem::take(&mut state.jobs);
        state.stats.active = 0;
        state.stats.pending = 0;
        drop(state);
        self.changed.notify_all();
        // A cancelled start callback may own a guard whose destructor
        // waits on a later job. Wake every waiter before dropping even
        // the first callback. None of this runs under the queue lock.
        for job in &jobs {
            job.ticket.finish(Err(error));
        }
        drop(jobs);
    }

    fn complete(&self, ticket: &Ticket) {
        let mut state = self.state.lock().unwrap();
        if self.cancel.check().is_err() {
            return;
        }
        let index = state
            .jobs
            .iter()
            .position(|job| Arc::ptr_eq(&job.ticket.result, &ticket.result))
            .unwrap();
        let job = state.jobs.remove(index).unwrap();
        state.stats.active -= 1;
        for signal in job.submit.signals {
            signal.timeline.value.store(signal.value, Ordering::Release);
        }
        ticket.finish(Ok(()));
        self.changed.notify_all();
    }

    fn progress(&self) {
        let mut running = Vec::<Running>::new();
        loop {
            let work = {
                let mut state = self.state.lock().unwrap();
                if self.cancel.check().is_err() {
                    return;
                }
                if let Some(index) = state.next(self.max_active) {
                    let job = &mut state.jobs[index];
                    let task = (job.ticket.clone(), job.start.take().unwrap());
                    let wait = job.accepted.elapsed();
                    state.stats.longest_wait = state.stats.longest_wait.max(wait);
                    state.stats.pending -= 1;
                    state.stats.active += 1;
                    state.stats.peak_active = state.stats.peak_active.max(state.stats.active);
                    Some(task)
                } else if running.is_empty() {
                    // The same mutex protects readiness checks and registration.
                    drop(self.changed.wait(state).unwrap());
                    continue;
                } else {
                    None
                }
            };
            if let Some((ticket, start)) = work {
                if self.cancel.check().is_err() {
                    return;
                }
                match start() {
                    Ok(poll) => running.push(Running { ticket, poll }),
                    Err(e) => {
                        self.stop(e);
                        return;
                    }
                }
            }
            let mut i = 0;
            while i < running.len() {
                // A start or an earlier poll may have lost the device.
                if self.cancel.check().is_err() {
                    return;
                }
                match (running[i].poll)() {
                    Ok(false) => i += 1,
                    Ok(true) => {
                        let done = running.swap_remove(i);
                        drop(done.poll);
                        self.complete(&done.ticket);
                    }
                    Err(error) => {
                        self.stop(error);
                        return;
                    }
                }
            }
            if !running.is_empty() {
                let state = self.state.lock().unwrap();
                if self.cancel.check().is_ok() && state.next(self.max_active).is_none() {
                    // A bounded timeout covers backends with no eventfd.
                    drop(
                        self.changed
                            .wait_timeout(state, Duration::from_millis(1))
                            .unwrap(),
                    );
                }
            }
        }
    }
}

/// FIFO within one queue, independent progress across queues. A pending job
/// consumes no active slot. One extra ready slot lets another queue produce a
/// missing signal even when every normal pending slot is occupied.
pub struct Device {
    shared: Arc<Shared>,
    worker: Option<JoinHandle<()>>,
}

impl Device {
    pub fn new(max_pending: usize, max_active: usize) -> Result<Self, Error> {
        if max_pending == 0 || max_active == 0 {
            return Err(Error::InvalidRange);
        }
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                jobs: VecDeque::new(),
                stats: QueueStats::default(),
            }),
            cancel: Cancellation(Arc::default()),
            changed: Condvar::new(),
            max_pending,
            max_active,
        });
        let progress = shared.clone();
        let worker = thread::Builder::new()
            .name("g31-progress".into())
            .spawn(move || progress.progress())
            .map_err(|_| Error::OutOfMemory)?;
        Ok(Self {
            shared,
            worker: Some(worker),
        })
    }

    pub fn cancellation(&self) -> Cancellation {
        self.shared.cancel.clone()
    }

    pub fn timeline(&self, initial: u64) -> Timeline {
        Timeline {
            owner: Arc::downgrade(&self.shared),
            value: Arc::new(AtomicU64::new(initial)),
        }
    }

    pub fn binary(&self) -> Binary {
        Binary {
            owner: Arc::downgrade(&self.shared),
            slot: Arc::new(Mutex::new(Payload::Idle)),
        }
    }

    /// Publish a completed presentation-engine acquire outside the GPU
    /// queue. A stalled timeline wait on that queue must not delay this
    /// signal. The previous binary wait has to have completed first.
    pub fn acquired(&self, semaphore: &Binary) -> Result<(), Error> {
        let _state = self.shared.state.lock().unwrap();
        self.shared.cancel.check()?;
        let owner = Arc::downgrade(&self.shared);
        if !semaphore.owner.ptr_eq(&owner) {
            return Err(Error::InvalidSync);
        }
        let mut slot = semaphore.slot.lock().unwrap();
        match &*slot {
            Payload::Idle => (),
            Payload::Wait(previous) if previous.status() == Some(Ok(())) => (),
            _ => return Err(Error::InvalidSync),
        }
        let ticket = Ticket {
            owner,
            result: Arc::new(Outcome::default()),
        };
        ticket.finish(Ok(()));
        *slot = Payload::Signal(ticket);
        self.shared.changed.notify_all();
        Ok(())
    }

    /// Host-side wait for completed values. A successful query has acquire
    /// semantics. Timing out neither consumes nor discards a pending signal.
    pub fn wait(&self, points: &[Point], mode: WaitMode, timeout: Duration) -> Result<(), Error> {
        let owner = Arc::downgrade(&self.shared);
        if points.is_empty() || points.iter().any(|p| !p.timeline.owner.ptr_eq(&owner)) {
            return Err(Error::InvalidSync);
        }
        let satisfied = || {
            let mut ready = points.iter().map(|p| p.timeline.value() >= p.value);
            match mode {
                WaitMode::Any => ready.any(|v| v),
                WaitMode::All => ready.all(|v| v),
            }
        };
        let state = self.shared.state.lock().unwrap();
        let (_state, _) = self
            .shared
            .changed
            .wait_timeout_while(state, timeout, |_| {
                self.shared.cancel.check().is_ok() && !satisfied()
            })
            .unwrap();
        self.shared.cancel.check()?;
        if satisfied() {
            Ok(())
        } else {
            Err(Error::Timeout)
        }
    }

    pub fn host_signal(&self, signal: Point) -> Result<(), Error> {
        let state = self.shared.state.lock().unwrap();
        self.shared.cancel.check()?;
        let sem = &signal.timeline;
        if !sem.owner.ptr_eq(&Arc::downgrade(&self.shared))
            || signal.value <= sem.value()
            || state
                .pending_signals(sem)
                .next()
                .is_some_and(|v| v <= signal.value)
        {
            return Err(Error::InvalidSync);
        }
        sem.value.store(signal.value, Ordering::Release);
        self.shared.changed.notify_all();
        Ok(())
    }

    /// Enqueue a pure synchronization operation, with no kernel job chain.
    pub fn sync(&self, submit: Submit) -> Result<Ticket, Error> {
        self.submit(submit, || Ok(Box::new(|| Ok(true))))
    }

    /// The caller supplies owned logical work. Both callbacks must be
    /// nonblocking, including in direct mode with no encoding workers.
    pub fn submit(
        &self,
        mut submit: Submit,
        start: impl FnOnce() -> Result<Poll, Error> + Send + 'static,
    ) -> Result<Ticket, Error> {
        let mut state = self.shared.state.lock().unwrap();
        self.shared.cancel.check()?;
        let owner = Arc::downgrade(&self.shared);
        if submit
            .waits
            .iter()
            .chain(&submit.signals)
            .any(|p| !p.timeline.owner.ptr_eq(&owner))
            || submit.after.iter().any(|t| !t.owner.ptr_eq(&owner))
        {
            return Err(Error::InvalidSync);
        }
        submit.binary_dependencies(&owner)?;
        for (i, signal) in submit.signals.iter().enumerate() {
            let sem = &signal.timeline;
            if signal.value <= sem.value()
                || submit.signals[..i].iter().any(|s| s.timeline.same(sem))
                || submit
                    .waits
                    .iter()
                    .any(|p| p.timeline.same(sem) && p.value >= signal.value)
            {
                return Err(Error::InvalidSync);
            }
            if let Some(previous) = state.pending_signals(sem).next_back() {
                if previous >= signal.value {
                    return Err(Error::InvalidSync);
                }
                // Never make a larger GPU signal visible before a smaller
                // outstanding signal on the same timeline.
                submit.waits.push(sem.at(previous));
            }
        }
        if state.stats.pending >= self.shared.max_pending
            && (state.stats.pending > self.shared.max_pending
                || !submit.ready()
                || state.jobs.iter().any(|j| j.submit.queue == submit.queue))
        {
            state.stats.full += 1;
            return Err(Error::BudgetExceeded);
        }
        let ticket = Ticket {
            owner,
            result: Arc::new(Outcome::default()),
        };
        submit.reserve_binary(&ticket);
        state.jobs.push_back(Job {
            submit,
            ticket: ticket.clone(),
            start: Some(Box::new(start)),
            accepted: Instant::now(),
        });
        state.stats.pending += 1;
        state.stats.peak_pending = state.stats.peak_pending.max(state.stats.pending);
        self.shared.changed.notify_all();
        Ok(ticket)
    }

    /// Execute self-contained work directly on the calling thread when the
    /// scheduler is completely idle and the submission has no wait/signal
    /// dependencies. Reserves an active FIFO slot while `run` executes so any
    /// concurrent submission serializes strictly behind it, and guarantees all
    /// resources owned by `run` are dropped before the ticket completes.
    ///
    /// Returns `Ok(Some(ticket))` when executed inline (including if `run`
    /// fails and stops the device), or `Ok(None)` if the queue is busy or the
    /// submission carries sync dependencies so the caller can fall back to
    /// `submit`.
    pub fn try_run_inline(
        &self,
        submit: &Submit,
        run: impl FnOnce() -> Result<(), Error>,
    ) -> Result<Option<Ticket>, Error> {
        if !submit.binary_waits.is_empty()
            || !submit.binary_signals.is_empty()
            || !submit.waits.is_empty()
            || !submit.signals.is_empty()
            || !submit.after.is_empty()
        {
            return Ok(None);
        }
        let ticket = {
            let mut state = self.shared.state.lock().unwrap();
            self.shared.cancel.check()?;
            if !state.jobs.is_empty() || state.stats.active >= self.shared.max_active {
                return Ok(None);
            }
            let ticket = Ticket {
                owner: Arc::downgrade(&self.shared),
                result: Arc::new(Outcome::default()),
            };
            state.jobs.push_back(Job {
                submit: Submit {
                    queue: submit.queue,
                    ..Submit::default()
                },
                ticket: ticket.clone(),
                start: None,
                accepted: Instant::now(),
            });
            state.stats.active += 1;
            state.stats.peak_active = state.stats.peak_active.max(state.stats.active);
            ticket
        };
        struct ActiveGuard<'a> {
            shared: &'a Shared,
            finished: bool,
        }
        impl Drop for ActiveGuard<'_> {
            fn drop(&mut self) {
                if !self.finished {
                    self.shared.stop(Error::DeviceLost);
                }
            }
        }
        let mut guard = ActiveGuard {
            shared: &self.shared,
            finished: false,
        };
        let res = run();
        guard.finished = true;
        match res {
            Ok(()) => self.shared.complete(&ticket),
            Err(error) => self.shared.stop(error),
        }
        Ok(Some(ticket))
    }

    pub fn stats(&self) -> QueueStats {
        self.shared.state.lock().unwrap().stats
    }
    pub fn lose(&self) {
        self.shared.stop(Error::DeviceLost);
    }
}

#[test]
fn publication_is_all_or_none_when_cancellation_races_held_metadata() {
    let cancel = Cancellation(Arc::default());
    let values = [Mutex::new(0), Mutex::new(0)];
    let mut slots = values.each_ref().map(|v| (v.lock().unwrap(), 1u32));
    let guard = cancel.0.publication.lock().unwrap();
    assert_eq!(cancel.publish(&mut slots), Ok(false));
    assert!(slots.iter().all(|(cell, _)| **cell == 0));
    drop(guard);
    assert_eq!(cancel.publish(&mut slots), Ok(true));
    assert!(slots.iter().all(|(cell, _)| **cell == 1));
    assert!(cancel.stop(Error::DeviceLost));
    for (_, value) in &mut slots {
        *value = 2;
    }
    assert_eq!(cancel.publish(&mut slots), Err(Error::DeviceLost));
    assert!(slots.iter().all(|(cell, _)| **cell == 1));
}

#[test]
fn acquisition_does_not_wait_behind_an_unsatisfied_queue_or_overwrite_a_live_binary() {
    let device = Device::new(8, 2).unwrap();
    let gate = device.timeline(0);
    let ready = device.binary();
    let head = device
        .sync(Submit {
            waits: vec![gate.at(3)],
            ..Default::default()
        })
        .unwrap();
    assert_eq!(device.acquired(&ready), Ok(()));
    assert_eq!(device.acquired(&ready), Err(Error::InvalidSync));
    let pending = device
        .sync(Submit {
            binary_waits: vec![ready.clone()],
            ..Default::default()
        })
        .unwrap();
    assert_eq!(device.acquired(&ready), Err(Error::InvalidSync));
    assert_eq!(head.status(), None);
    device.host_signal(gate.at(3)).unwrap();
    pending.wait(Duration::from_secs(2)).unwrap();
    device.acquired(&ready).unwrap();
    let consumer = device
        .sync(Submit {
            binary_waits: vec![ready.clone()],
            ..Default::default()
        })
        .unwrap();
    consumer.wait(Duration::from_secs(2)).unwrap();
    let other = Device::new(1, 1).unwrap();
    assert_eq!(other.acquired(&ready), Err(Error::InvalidSync));
    device.lose();
    assert_eq!(device.acquired(&ready), Err(Error::DeviceLost));
}

impl Drop for Device {
    fn drop(&mut self) {
        self.shared.stop(Error::Cancelled);
        if let Some(thread) = self.worker.take()
            && thread.thread().id() != thread::current().id()
        {
            let _ = thread.join();
        }
    }
}

#[test]
fn loss_publishes_all_ticket_errors_before_dropping_any_queued_resources() {
    struct Check(Arc<Mutex<Option<Ticket>>>);
    impl Drop for Check {
        fn drop(&mut self) {
            let later = self.0.lock().unwrap().take().unwrap();
            assert_eq!(later.wait(Duration::ZERO), Err(Error::DeviceLost));
        }
    }
    let device = Device::new(4, 1).unwrap();
    let held = Arc::new(Mutex::new(None));
    let guard = Check(held.clone());
    let gate = device.timeline(0);
    let submit = || Submit {
        waits: vec![gate.at(1)],
        ..Default::default()
    };
    let first = device
        .submit(submit(), move || {
            drop(guard);
            Ok(Box::new(|| Ok(true)))
        })
        .unwrap();
    *held.lock().unwrap() = Some(device.sync(submit()).unwrap());
    device.lose();
    assert_eq!(first.status(), Some(Err(Error::DeviceLost)));
    assert!(held.lock().unwrap().is_none());
}

#[test]
fn try_run_inline_preserves_fifo_drop_order_and_fallbacks() {
    use std::sync::atomic::{AtomicBool, AtomicUsize};

    let device = Device::new(4, 1).unwrap();
    let gate = device.timeline(0);

    // 1. Sync dependencies fall back without invoking the closure.
    let called = Arc::new(AtomicBool::new(false));
    let c = called.clone();
    let res = device
        .try_run_inline(
            &Submit {
                waits: vec![gate.at(1)],
                ..Default::default()
            },
            move || {
                c.store(true, Ordering::Release);
                Ok(())
            },
        )
        .unwrap();
    assert!(res.is_none());
    assert!(!called.load(Ordering::Acquire));

    // 2. Idle inline execution drops owned resources before completing the ticket.
    let live = Arc::new(AtomicUsize::new(1));
    struct LiveGuard(Arc<AtomicUsize>);
    impl Drop for LiveGuard {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::AcqRel);
        }
    }
    let g = LiveGuard(live.clone());
    let t = device
        .try_run_inline(&Submit::default(), move || {
            let _owned = g;
            Ok(())
        })
        .unwrap()
        .expect("idle queue should run inline");
    assert_eq!(t.status(), Some(Ok(())));
    assert_eq!(t.wait(Duration::ZERO), Ok(()));
    assert_eq!(live.load(Ordering::Acquire), 0);
    assert_eq!(device.stats().active, 0);

    // 3. Concurrent submit while inline job runs serializes strictly in FIFO order.
    let device = Arc::new(device);
    let entered = Arc::new((Mutex::new(false), Condvar::new()));
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    let order = Arc::new(Mutex::new(Vec::<u32>::new()));

    let d1 = device.clone();
    let e1 = entered.clone();
    let r1 = release.clone();
    let o1 = order.clone();
    let handle = thread::spawn(move || {
        d1.try_run_inline(&Submit::default(), move || {
            *e1.0.lock().unwrap() = true;
            e1.1.notify_all();
            let mut g = r1.0.lock().unwrap();
            while !*g {
                g = r1.1.wait(g).unwrap();
            }
            o1.lock().unwrap().push(1);
            Ok(())
        })
        .unwrap()
        .expect("idle queue should run inline")
    });

    {
        let mut g = entered.0.lock().unwrap();
        while !*g {
            g = entered.1.wait(g).unwrap();
        }
    }
    // Busy queue falls back to None for another inline attempt.
    assert!(
        device
            .try_run_inline(&Submit::default(), || unreachable!())
            .unwrap()
            .is_none()
    );
    // Background submit must wait until inline job completes.
    let o2 = order.clone();
    let second = device
        .submit(Submit::default(), move || {
            o2.lock().unwrap().push(2);
            Ok(Box::new(|| Ok(true)))
        })
        .unwrap();
    assert_eq!(second.status(), None);
    {
        *release.0.lock().unwrap() = true;
        release.1.notify_all();
    }
    let first = handle.join().unwrap();
    first.wait(Duration::from_secs(2)).unwrap();
    second.wait(Duration::from_secs(2)).unwrap();
    assert_eq!(*order.lock().unwrap(), vec![1, 2]);
}
