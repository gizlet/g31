//! Jobs that the thread which submits them retires itself.
//!
//! A thread of its own retires all others and wakes those who wait for them. For a thread
//! that has nothing to do until its job has ended, this means two more changes of threads,
//! which can take longer than the job.
use super::*;
use std::cell::{Cell, RefCell};

std::thread_local! {
    /// How many guards the thread has.
    static GUARDS: Cell<u32> = const { Cell::new(0) };
    static JOBS: RefCell<Vec<Pending>> = const { RefCell::new(Vec::new()) };
    static RETIRED: Cell<u32> = const { Cell::new(0) };
}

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
        for job in JOBS.take() {
            hand_over(job);
        }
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
    let keeps = GUARDS.get() != 0 && !cfg!(any(test, debug_assertions));
    if !keeps || job.buffers.is_empty() {
        return Some(job);
    }
    let count = JOBS.with_borrow_mut(|jobs| {
        jobs.push(job);
        jobs.len()
    });
    if count >= MOST {
        OwnJobs::leave();
    }
    None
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
    let place = |jobs: &Vec<Pending>| jobs.iter().position(|job| job.fence.0.id == fence.0.id);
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
    let first = |jobs: &mut Vec<Pending>| (!jobs.is_empty()).then(|| jobs.remove(0));
    let Some(mut job) = JOBS.with_borrow_mut(first) else {
        return false;
    };
    let begin = Instant::now();
    let ended = loop {
        match left.step(|time| job.fence.sleep(time)) {
            Some(Ok(())) => break true,
            Some(Err(e)) if matches!(e.raw_os_error(), Some(libc::ETIME | libc::EINTR)) => {}
            _ => break false,
        }
    };
    // Faults are rare. They are in the log of the kernel in any case.
    let strict = job.leases.check.is_some() || job.leases.draw.is_some() || job.trace.is_some();
    let quick = begin.elapsed() < Duration::from_millis(20);
    RETIRED.set(RETIRED.get().wrapping_add(1));
    if ended && quick && !strict && job.fast_retire && !RETIRED.get().is_multiple_of(32) {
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
