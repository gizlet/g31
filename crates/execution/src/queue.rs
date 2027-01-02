//! Progress threads of a device, shared by all logical queues. Only ready
//! work may allocate descriptors or consume a hardware submission slot.
//! Backend submission and fence queries always run outside the state lock.
//!
//! A staged submission has two parts, each in the order of its queue: one
//! hands the work to the GPU, the other follows it to its end. So the next
//! submission can be prepared while the GPU still works on this one.

use crate::{Bell, Error, Habit};
use std::{
    cell::RefCell,
    collections::VecDeque,
    sync::{
        Arc, Mutex, MutexGuard, OnceLock, Weak,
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
}

impl Cancellation {
    pub fn check(&self) -> Result<(), Error> {
        self.0.error.get().copied().map_or(Ok(()), Err)
    }

    fn stop(&self, error: Error) -> bool {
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
    done: Bell,
}

impl Ticket {
    pub fn status(&self) -> Option<Result<(), Error>> {
        *self.result.status.lock().unwrap()
    }

    pub fn wait(&self, timeout: Duration) -> Result<(), Error> {
        if !timeout.is_zero() {
            HABIT.with_borrow_mut(|habit| habit.wait(&self.id()));
        }
        let status = self.result.status.lock().unwrap();
        if let Some(result) = *status {
            return result;
        }
        let done = &self.result.done;
        let guard = done.wait_timeout_while(status, timeout, |v| v.is_none());
        guard.unwrap_or(Err(Error::Timeout))
    }

    /// Different from that of all others that are still there.
    fn id(&self) -> usize {
        Arc::as_ptr(&self.result).addr()
    }

    fn finish(&self, result: Result<(), Error>) {
        *self.result.status.lock().unwrap() = Some(result);
        self.result.done.ring();
    }
}

std::thread_local! {
    static HABIT: RefCell<Habit<usize>> = RefCell::default();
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
    // These methods run with the owning device state locked. No slot is
    // mutated until every validation and budget check has succeeded.
    fn producers(&mut self, owner: &Weak<Shared>) -> Result<(), Error> {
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
        Ok(())
    }

    fn consumers(&mut self, owner: &Weak<Shared>) -> Result<(), Error> {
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

/// The part of a submission that a job carries out.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Whole,
    /// Hand the work to the GPU.
    Encode,
    /// Follow it to its end. The poll says when to ask again.
    Finish,
}

/// The jobs that a thread runs.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Duty {
    All,
    Encode,
    Rest,
}

impl Duty {
    fn covers(self, stage: Stage) -> bool {
        self == Self::All || (self == Self::Encode) == (stage == Stage::Encode)
    }
}

struct Job {
    submit: Submit,
    stage: Stage,
    ticket: Ticket,
    start: Option<Work>,
    /// Its poll has found the work unfinished. There is no point in asking before a wake.
    asleep: bool,
    accepted: Instant,
}

struct Running {
    ticket: Ticket,
    stage: Stage,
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
    /// A finishing job may have come to its end since the last poll.
    woken: bool,
    /// How often that was so.
    wakes: u64,
}

impl State {
    fn job(&mut self, ticket: &Ticket) -> Option<&mut Job> {
        let mut jobs = self.jobs.iter_mut();
        jobs.find(|job| job.ticket.id() == ticket.id())
    }

    fn next(&self, max_active: usize, duty: Duty) -> Option<usize> {
        if self.stats.active >= max_active {
            return None;
        }
        // Encoding jobs keep their order among themselves, as do all others.
        self.jobs.iter().enumerate().position(|(i, job)| {
            duty.covers(job.stage)
                && job.start.is_some()
                && !job.asleep
                && job.submit.ready()
                && !self.jobs.iter().take(i).any(|j| {
                    j.submit.queue == job.submit.queue
                        && (j.stage == Stage::Encode) == (job.stage == Stage::Encode)
                })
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
    /// The thread that does all but encoding waits here.
    changed: Bell,
    /// Threads of the application wait here for values of timelines.
    reached: Bell,
    /// The thread that only encodes waits here, if there is one.
    encode: Option<Bell>,
    max_pending: usize,
    max_active: usize,
}

/// Has the scheduler ask a staged submission again whether its work ended.
#[derive(Clone, Default)]
pub struct Waker(Weak<Shared>);

impl Waker {
    /// From any thread, also under locks of the backend: no callback runs.
    pub fn wake(&self) {
        if let Some(shared) = self.0.upgrade() {
            let mut state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.woken = true;
            state.wakes += 1;
            drop(state);
            shared.changed.ring();
        }
    }
}

impl Shared {
    /// Wake everyone that what just changed may concern.
    fn notify(&self, state: &State) {
        self.reached.ring();
        if !state.jobs.is_empty() {
            self.changed.ring();
        }
        if let Some(encode) = &self.encode
            && state
                .jobs
                .iter()
                .any(|j| j.stage == Stage::Encode && j.start.is_some())
        {
            encode.ring_once();
        }
    }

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
        self.changed.ring();
        self.reached.ring();
        if let Some(encode) = &self.encode {
            encode.ring();
        }
        // A cancelled start callback may own a guard whose destructor
        // waits on a later job. Wake every waiter before dropping even
        // the first callback. None of this runs under the queue lock.
        for job in &jobs {
            job.ticket.finish(Err(error));
        }
        drop(jobs);
    }

    fn complete(&self, ticket: &Ticket) {
        self.complete_for(ticket, None);
    }

    /// Complete a job for a thread that would like to do `next` as well. Returns its work if
    /// it may, and how often a poll has been woken so far.
    fn complete_for(&self, ticket: &Ticket, next: Option<&Ticket>) -> Option<(Work, u64)> {
        let mut state = self.state.lock().unwrap();
        if self.cancel.check().is_err() {
            return None;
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
        let index = next.and_then(|next| {
            let index = state.next(self.max_active, Duty::Rest)?;
            (state.jobs[index].ticket.id() == next.id()).then_some(index)
        });
        let work = index.and_then(|index| state.jobs[index].start.take());
        // Nobody else waits for what has changed if this is the only job.
        if work.is_none() || state.jobs.len() > 1 {
            self.notify(&state);
        }
        state.stats.active += usize::from(work.is_some());
        work.map(|work| (work, state.wakes))
    }

    fn progress(&self, duty: Duty) {
        let changed = match (duty, &self.encode) {
            (Duty::Encode, Some(encode)) => encode,
            _ => &self.changed,
        };
        let mut running = Vec::<Running>::new();
        loop {
            let work = {
                let mut state = self.state.lock().unwrap();
                if self.cancel.check().is_err() {
                    return;
                }
                // The polls below see everything that came before.
                if duty != Duty::Encode && std::mem::take(&mut state.woken) {
                    state.jobs.iter_mut().for_each(|job| job.asleep = false);
                }
                if let Some(index) = state.next(self.max_active, duty) {
                    let job = &mut state.jobs[index];
                    let stage = job.stage;
                    let task = (job.ticket.clone(), stage, job.start.take().unwrap());
                    let wait = job.accepted.elapsed();
                    // A staged submission counts as pending until it is encoded.
                    if stage != Stage::Finish {
                        state.stats.longest_wait = state.stats.longest_wait.max(wait);
                        state.stats.pending -= 1;
                    }
                    state.stats.active += 1;
                    state.stats.peak_active = state.stats.peak_active.max(state.stats.active);
                    Some(task)
                } else if running.is_empty() {
                    // The same mutex protects readiness checks and registration.
                    drop(changed.wait(state).unwrap());
                    continue;
                } else {
                    None
                }
            };
            if let Some((ticket, stage, start)) = work {
                if self.cancel.check().is_err() {
                    return;
                }
                match start() {
                    Ok(poll) => running.push(Running {
                        ticket,
                        stage,
                        poll,
                    }),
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
                if self.cancel.check().is_ok()
                    && (duty == Duty::Encode || !state.woken)
                    && state.next(self.max_active, duty).is_none()
                {
                    // A bounded timeout covers backends with no eventfd.
                    let announced = running.iter().all(|r| r.stage == Stage::Finish);
                    let pause = if announced { ANNOUNCED } else { UNANNOUNCED };
                    drop(changed.wait_timeout(state, pause).unwrap());
                }
            }
        }
    }
}

/// How long polls that cannot say when to ask again are left alone.
const UNANNOUNCED: Duration = Duration::from_millis(1);
/// The same for polls that can. Only a precaution.
const ANNOUNCED: Duration = Duration::from_millis(250);

/// FIFO within one queue, independent progress across queues. A pending job
/// consumes no active slot. One extra ready slot lets another queue produce a
/// missing signal even when every normal pending slot is occupied.
pub struct Device {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

/// Stops the device if a callback panics on a thread of the application.
struct Guard<'a>(Option<&'a Shared>);

impl Drop for Guard<'_> {
    fn drop(&mut self) {
        if let Some(shared) = self.0 {
            shared.stop(Error::DeviceLost);
        }
    }
}

impl Device {
    /// One thread does everything.
    pub fn new(max_pending: usize, max_active: usize) -> Result<Self, Error> {
        Self::start(max_pending, max_active, &[Duty::All])
    }

    /// A thread of its own encodes staged submissions, for a single queue.
    pub fn staged(max_pending: usize) -> Result<Self, Error> {
        Self::start(max_pending, 2, &[Duty::Encode, Duty::Rest])
    }

    fn start(max_pending: usize, max_active: usize, duties: &[Duty]) -> Result<Self, Error> {
        if max_pending == 0 || max_active == 0 {
            return Err(Error::InvalidRange);
        }
        let encode = duties.contains(&Duty::Encode).then(Bell::new);
        let mut device = Self {
            shared: Arc::new(Shared {
                state: Mutex::new(State {
                    jobs: VecDeque::new(),
                    stats: QueueStats::default(),
                    woken: false,
                    wakes: 0,
                }),
                cancel: Cancellation(Arc::default()),
                changed: Bell::new(),
                reached: Bell::new(),
                encode,
                max_pending,
                max_active,
            }),
            workers: Vec::new(),
        };
        for &duty in duties {
            let progress = device.shared.clone();
            let name = match duty {
                Duty::Encode => "g31-encode",
                _ => "g31-progress",
            };
            let worker = thread::Builder::new()
                .name(name.into())
                .spawn(move || progress.progress(duty))
                .map_err(|_| Error::OutOfMemory)?;
            device.workers.push(worker);
        }
        Ok(device)
    }

    pub fn cancellation(&self) -> Cancellation {
        self.shared.cancel.clone()
    }

    pub fn waker(&self) -> Waker {
        Waker(Arc::downgrade(&self.shared))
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
        let state = self.shared.state.lock().unwrap();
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
        self.shared.notify(&state);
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
        let reached = &self.shared.reached;
        let _state = reached.wait_timeout_while(state, timeout, |_| {
            self.shared.cancel.check().is_ok() && !satisfied()
        });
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
        self.shared.notify(&state);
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
        self.admit(&mut state, &mut submit)?;
        let ticket = self.ticket();
        submit.reserve_binary(&ticket);
        state.jobs.push_back(Job {
            submit,
            stage: Stage::Whole,
            ticket: ticket.clone(),
            start: Some(Box::new(start)),
            asleep: false,
            accepted: Instant::now(),
        });
        state.stats.pending += 1;
        state.stats.peak_pending = state.stats.peak_pending.max(state.stats.pending);
        self.shared.changed.ring();
        Ok(ticket)
    }

    /// Enqueue work that needs the CPU only until it has been handed over.
    ///
    /// `encode` hands it over. It starts once the waits are met and every
    /// earlier staged submission of the queue has been handed over, on the
    /// calling thread if `inline` is set and nothing is in the way. `finish`
    /// follows the work to its end, once everything earlier in the queue has
    /// ended. When its poll finds the work unfinished, it has arranged for a
    /// call of [`Waker::wake`]. Then come the signals and the ticket.
    ///
    /// The calling thread also does the second part if the work that it has handed over
    /// ends at once. A thread that always waits for its work right after this call does so
    /// here instead, with `wait`.
    pub fn submit_staged(
        &self,
        submit: Submit,
        inline: bool,
        encode: impl FnOnce() -> Result<Poll, Error> + Send + 'static,
        finish: impl FnOnce() -> Result<Poll, Error> + Send + 'static,
        wait: impl FnOnce(),
    ) -> Result<Ticket, Error> {
        let waits = HABIT.with_borrow(|habit| habit.waits());
        let ticket = self.staged_work(submit, inline, encode, finish, waits.then_some(wait))?;
        HABIT.with_borrow_mut(|habit| habit.handed_over(ticket.id()));
        Ok(ticket)
    }

    fn staged_work(
        &self,
        mut submit: Submit,
        inline: bool,
        encode: impl FnOnce() -> Result<Poll, Error> + Send + 'static,
        finish: impl FnOnce() -> Result<Poll, Error> + Send + 'static,
        wait: Option<impl FnOnce()>,
    ) -> Result<Ticket, Error> {
        let mut state = self.shared.state.lock().unwrap();
        let (waits, after) = self.admit(&mut state, &mut submit)?;
        let free = state.stats.active < self.shared.max_active;
        // Others can have a semaphore again once the work that waits for it has been handed
        // over. So that has a ticket of its own.
        let whole = submit.binary_waits.is_empty() && submit.ready();
        if inline && free && whole && state.jobs.is_empty() {
            return Ok(self.run_alone(state, submit, encode, finish, wait));
        }
        let (handed, ended) = (self.ticket(), self.ticket());
        // Whatever only keeps signals in order need not hold back the work.
        let mut end = Submit {
            queue: submit.queue,
            binary_signals: std::mem::take(&mut submit.binary_signals),
            signals: std::mem::take(&mut submit.signals),
            waits: submit.waits.split_off(waits),
            after: submit.after.split_off(after),
            ..Submit::default()
        };
        end.after.push(handed.clone());
        submit.reserve_binary(&handed);
        end.reserve_binary(&ended);
        let inline = inline
            && free
            && submit.ready()
            && !state
                .jobs
                .iter()
                .any(|j| j.stage == Stage::Encode && j.submit.queue == submit.queue);
        let accepted = Instant::now();
        let (start, here): (Option<Work>, _) = if inline {
            (None, Some(encode))
        } else {
            (Some(Box::new(encode)), None)
        };
        state.jobs.push_back(Job {
            submit,
            stage: Stage::Encode,
            ticket: handed.clone(),
            start,
            asleep: false,
            accepted,
        });
        state.jobs.push_back(Job {
            submit: end,
            stage: Stage::Finish,
            ticket: ended.clone(),
            start: Some(Box::new(finish)),
            asleep: false,
            accepted,
        });
        if let Some(encode) = here {
            state.stats.active += 1;
            state.stats.peak_active = state.stats.peak_active.max(state.stats.active);
            drop(state);
            if let Some((finish, wakes)) = self.run_here(&handed, encode, &ended) {
                self.finish_here(&ended, finish, wakes, wait);
            }
        } else {
            state.stats.pending += 1;
            state.stats.peak_pending = state.stats.peak_pending.max(state.stats.pending);
            match &self.shared.encode {
                Some(encode) => encode.ring_once(),
                None => self.shared.changed.ring(),
            }
        }
        Ok(ended)
    }

    /// Do both parts of a submission here, which has nothing to wait for. Others that come
    /// meanwhile find a single job in front of them, in the part that it has got to.
    fn run_alone(
        &self,
        mut state: MutexGuard<'_, State>,
        submit: Submit,
        encode: impl FnOnce() -> Result<Poll, Error>,
        finish: impl FnOnce() -> Result<Poll, Error>,
        wait: Option<impl FnOnce()>,
    ) -> Ticket {
        let ticket = self.ticket();
        submit.reserve_binary(&ticket);
        state.jobs.push_back(Job {
            submit,
            stage: Stage::Encode,
            ticket: ticket.clone(),
            start: None,
            asleep: false,
            accepted: Instant::now(),
        });
        state.stats.active += 1;
        state.stats.peak_active = state.stats.peak_active.max(state.stats.active);
        drop(state);
        if let Err(error) = self.follow(encode) {
            self.shared.stop(error);
            return ticket;
        }
        let mut state = self.shared.state.lock().unwrap();
        let Some(job) = state.job(&ticket) else {
            // The device is gone, and the job with it.
            return ticket;
        };
        job.stage = Stage::Finish;
        let wakes = state.wakes;
        if state.jobs.len() > 1 {
            self.shared.notify(&state);
        }
        drop(state);
        self.finish_here(&ticket, finish, wakes, wait);
        ticket
    }

    /// Run a part of a submission to its end.
    fn follow(&self, start: impl FnOnce() -> Result<Poll, Error>) -> Result<(), Error> {
        let mut guard = Guard(Some(&self.shared));
        let result = start().and_then(|mut poll| {
            while !poll()? {
                thread::sleep(UNANNOUNCED);
            }
            Ok(())
        });
        guard.0 = None;
        result
    }

    /// Run a job that holds its place among the active ones. It drops what it
    /// owns before its ticket completes, and stops the device if it fails.
    /// Returns the work of `next` if this thread may go on with it.
    fn run_here(
        &self,
        ticket: &Ticket,
        start: impl FnOnce() -> Result<Poll, Error>,
        next: &Ticket,
    ) -> Option<(Work, u64)> {
        match self.follow(start) {
            Ok(()) => self.shared.complete_for(ticket, Some(next)),
            Err(error) => {
                self.shared.stop(error);
                None
            }
        }
    }

    /// Follow work to its end, which may have come already. Otherwise the other thread goes
    /// on once the poll is woken.
    fn finish_here(
        &self,
        ticket: &Ticket,
        start: impl FnOnce() -> Result<Poll, Error>,
        wakes: u64,
        wait: Option<impl FnOnce()>,
    ) {
        let mut guard = Guard(Some(&self.shared));
        let result = start().and_then(|mut poll| {
            // The poll would have somebody wake the other thread.
            if let Some(wait) = wait {
                wait();
            }
            Ok((!poll()?).then_some(poll))
        });
        guard.0 = None;
        let poll = match result {
            Ok(None) => return self.shared.complete(ticket),
            Ok(Some(poll)) => poll,
            Err(error) => return self.shared.stop(error),
        };
        let mut state = self.shared.state.lock().unwrap();
        if self.shared.cancel.check().is_err() {
            return;
        }
        state.stats.active -= 1;
        let asleep = state.wakes == wakes;
        let job = state.job(ticket).unwrap();
        job.start = Some(Box::new(move || Ok(poll)));
        job.asleep = asleep;
        if !asleep || state.jobs.len() > 1 {
            self.shared.notify(&state);
        }
    }

    fn ticket(&self) -> Ticket {
        Ticket {
            owner: Arc::downgrade(&self.shared),
            result: Arc::new(Outcome::default()),
        }
    }

    /// Check a submission and put it behind what it depends on. Returns how
    /// many of its waits and of its antecedents the work itself has to await.
    /// The others keep its signals in order.
    fn admit(&self, state: &mut State, submit: &mut Submit) -> Result<(usize, usize), Error> {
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
        submit.producers(&owner)?;
        let work = (submit.waits.len(), submit.after.len());
        submit.consumers(&owner)?;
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
        Ok(work)
    }

    pub fn stats(&self) -> QueueStats {
        self.shared.state.lock().unwrap().stats
    }
    pub fn lose(&self) {
        self.shared.stop(Error::DeviceLost);
    }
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
        for worker in self.workers.drain(..) {
            if worker.thread().id() != thread::current().id() {
                let _ = worker.join();
            }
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
