//! Jobs that the thread which submits them retires itself.
//!
//! A thread of its own retires all others and wakes those who wait for them. For a thread
//! that has nothing to do until its job has ended, this means two more changes of threads,
//! which can take longer than the job.
//!
//! Such a thread looks for the end of a short job itself, in a word that the last job of a
//! chain writes. To sleep until the kernel wakes it takes about 100 µs longer, and most small
//! passes do not take so much.
use super::*;
use crate::memory::{Later, memory_barrier};
use std::cell::{Cell, RefCell};

/// A job that the thread has kept.
struct Own {
    job: Pending,
    /// The word that says that it has ended, if it has one. The job keeps the memory.
    end: Option<Later>,
}

std::thread_local! {
    /// How many guards the thread has.
    static GUARDS: Cell<u32> = const { Cell::new(0) };
    static JOBS: RefCell<Vec<Own>> = const { RefCell::new(Vec::new()) };
    static RETIRED: Cell<u32> = const { Cell::new(0) };
    /// How long the last wait has taken.
    static WAITED: Cell<Duration> = const { Cell::new(Duration::ZERO) };
}

/// The thread looks for the end for no longer than that, and not at all if the last wait has
/// taken longer.
const PATIENCE: Duration = Duration::from_micros(400);

/// The thread that retires the others takes over from here.
const MOST: usize = 16;

/// While it lives, the calling thread keeps the jobs that it submits, and retires them when
/// it waits for them. Nobody else can wait for them so long, so it is only for a few jobs and
/// the wait right behind them.
#[must_use]
pub struct OwnJobs(std::marker::PhantomData<*const ()>);

impl OwnJobs {
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        GUARDS.set(GUARDS.get() + 1);
        Self(std::marker::PhantomData)
    }

    /// The same for callers that cannot hold a value: each call with true needs one with
    /// false behind it.
    pub fn set(begin: bool) {
        let guard = match begin {
            true => Self::new(),
            false => Self(std::marker::PhantomData),
        };
        if begin {
            std::mem::forget(guard);
        }
    }

    /// Before a wait for anything but a fence: one of the jobs that the thread has kept may
    /// be in the way.
    pub fn leave() {
        while let Some(own) = take_first() {
            hand_over(own.job);
        }
    }

    /// Whether the thread keeps the jobs that it submits.
    pub(crate) fn kept_here() -> bool {
        GUARDS.get() != 0 && !cfg!(any(test, debug_assertions))
    }

    /// The last job has this fence, and writes the word at its end. All buffers of the job are
    /// kept with it.
    pub(crate) fn ends_with(fence: &Fence, end: Later) {
        JOBS.with_borrow_mut(|jobs| {
            let last = jobs.last_mut();
            if let Some(own) = last.filter(|own| own.job.fence.0.id == fence.0.id) {
                own.end = Some(end);
            }
        });
    }

    /// Wait for all jobs that the thread has kept, and retire them.
    pub fn finish(left: &mut Countdown) {
        while retire_first(left) {}
    }
}

impl Drop for OwnJobs {
    fn drop(&mut self) {
        GUARDS.set(GUARDS.get() - 1);
        if GUARDS.get() == 0 {
            Self::leave();
        }
    }
}

/// Keep a job that was just submitted, if the thread retires its own.
pub(super) fn keep(job: Pending) -> Option<Pending> {
    if !OwnJobs::kept_here() || job.buffers.is_empty() {
        return Some(job);
    }
    let count = JOBS.with_borrow_mut(|jobs| {
        jobs.push(Own { job, end: None });
        jobs.len()
    });
    if count >= MOST {
        OwnJobs::leave();
    }
    None
}

/// The oldest job. The list keeps its memory for those that come later.
fn take_first() -> Option<Own> {
    JOBS.with_borrow_mut(|jobs| (!jobs.is_empty()).then(|| jobs.remove(0)))
}

/// Give a job to the thread that retires the others.
fn hand_over(job: Pending) {
    let progress = job.fence.0.render.progress.lock();
    let progress = progress.unwrap_or_else(|e| e.into_inner()).clone();
    // Without this thread the job is dropped, which tells those who wait for it.
    let quarantine = match &progress {
        Some(progress) => progress.quarantine.clone(),
        None => Arc::new(Quarantine(Mutex::default())),
    };
    let accepted = Accepted {
        job: Some(job),
        stream: None,
        quarantine,
    };
    if let Some(progress) = progress {
        let _ = progress.send(accepted);
    }
}

/// Wait for a job that this thread has kept, and retire it and those before it.
pub(super) fn wait(fence: &Fence, left: &mut Countdown) {
    let _ = fence.0.render.submit_for(fence);
    let same = |own: &Own| own.job.fence.0.id == fence.0.id;
    let place = |jobs: &Vec<Own>| jobs.iter().position(same);
    match JOBS.with_borrow(place) {
        Some(last) => {
            for _ in 0..=last {
                retire_first(left);
            }
        }
        // It may be behind one of these.
        None => OwnJobs::leave(),
    }
}

/// Wait for the oldest job that this thread has kept, and retire it. Returns whether that
/// made sense.
fn retire_first(left: &mut Countdown) -> bool {
    let Some(Own { mut job, end }) = take_first() else {
        return false;
    };
    let begin = Instant::now();
    let strict = job.leases.check.is_some() || job.leases.draw.is_some() || job.trace.is_some();
    let end = end.filter(|_| !strict && WAITED.get() < PATIENCE);
    // SAFETY: the job is here, and has the memory.
    let seen = end.is_some_and(|end| left.step(|time| unsafe { look(end, time) }) == Some(true));
    let ended = seen
        || loop {
            match left.step(|time| job.fence.sleep(time)) {
                Some(Ok(())) => break true,
                Some(Err(e)) if matches!(e.raw_os_error(), Some(libc::ETIME | libc::EINTR)) => {}
                _ => break false,
            }
        };
    let waited = begin.elapsed();
    WAITED.set(waited);
    // A job that fails does not get to its end. Other faults are rare, and in the log of the
    // kernel in any case.
    let quick = waited < Duration::from_millis(20);
    RETIRED.set(RETIRED.get().wrapping_add(1));
    let trusted = quick && !strict && job.fast_retire && !RETIRED.get().is_multiple_of(32);
    if seen || ended && trusted {
        job.observed = Status::Success;
    }
    if !job.advance() {
        hand_over(job);
        OwnJobs::leave();
        return false;
    }
    let render = job.fence.0.render.clone();
    drop(job);
    render.row.submit_idle();
    true
}

/// Look at the word until the GPU has written it. False if that takes too long.
///
/// # Safety
/// The memory is still there.
unsafe fn look(end: Later, most: Duration) -> bool {
    let most = most.min(PATIENCE);
    let begin = Instant::now();
    loop {
        for _ in 0..16 {
            // SAFETY: as the caller promises.
            if unsafe { end.read() } != 0 {
                // Everything else was there before.
                memory_barrier();
                return true;
            }
            for _ in 0..8 {
                std::hint::spin_loop();
            }
        }
        if begin.elapsed() > most {
            return false;
        }
    }
}

impl Fence {
    /// Let the kernel wait until the job has ended.
    fn sleep(&self, time: Duration) -> io::Result<()> {
        #[cfg(target_os = "linux")]
        let end = monotonic_ns().saturating_add(time.as_nanos() as u64) as i64;
        #[cfg(not(target_os = "linux"))]
        let end = time.as_nanos() as i64;
        let mut req = drm::SyncWait {
            handles: std::ptr::from_ref(&self.0.handle) as u64,
            timeout_ns: end,
            count: 1,
            ..Default::default()
        };
        drm::SYNC_WAIT.call(&self.0.render.fd, &mut req)
    }
}
