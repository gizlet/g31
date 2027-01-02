//! Hold enough hardware submissions for one bounded step before it can
//! publish the first job. A concurrent client can only use unclaimed
//! capacity. Queued logical streams consume no hardware admissions.
use super::*;

const IDLE: usize = usize::MAX;
/// Time between two looks at a full queue.
const RETRY: Duration = Duration::from_micros(200);
#[derive(Debug)]
pub(super) struct Credits {
    worker: std::thread::ThreadId,
    left: AtomicUsize,
}

impl Credits {
    pub(super) fn new(worker: std::thread::ThreadId) -> Self {
        Self {
            worker,
            left: AtomicUsize::new(IDLE),
        }
    }
}

pub(super) struct Scope<'a>(&'a Progress);
impl Drop for Scope<'_> {
    fn drop(&mut self) {
        let remaining = self.0.credits.left.swap(IDLE, Ordering::AcqRel);
        self.0.count.fetch_sub(remaining, Ordering::Release);
    }
}

impl Progress {
    /// Whether the GPU has at most one job besides those that wait for company.
    pub(super) fn has_room(&self) -> bool {
        self.count.load(Ordering::SeqCst) <= 2
    }

    /// Whether any job is on its way, as far as the CPU knows.
    pub(super) fn is_busy(&self) -> bool {
        self.count.load(Ordering::Acquire) != 0
    }

    pub(super) fn slice(&self, n: usize) -> io::Result<Option<Scope<'_>>> {
        if self.credits.worker != std::thread::current().id()
            || self.credits.left.load(Ordering::Acquire) != IDLE
            || !(1..=MAX_PENDING).contains(&n)
        {
            return Err(invalid("invalid graphics stream reservation"));
        }
        if self
            .count
            .try_update(Ordering::AcqRel, Ordering::Relaxed, |used| {
                used.checked_add(n).filter(|v| *v <= MAX_PENDING)
            })
            .is_err()
        {
            return Ok(None);
        }
        self.credits.left.store(n, Ordering::Release);
        Ok(Some(Scope(self)))
    }

    // Only this service's own thread can draw from the active step.
    // All other threads and other devices keep the ordinary admission
    // path. Issued Permit values retire identically on either path.
    pub(super) fn take_many<const N: usize>(&self) -> io::Result<[Permit; N]> {
        let remaining = self.credits.left.load(Ordering::Acquire);
        if remaining == IDLE || self.credits.worker != std::thread::current().id() {
            return Permit::take_many(&self.count);
        }
        let next = remaining
            .checked_sub(N)
            .ok_or_else(|| invalid("graphics stream exceeded its job bound"))?;
        self.credits.left.store(next, Ordering::Release);
        Ok(std::array::from_fn(|_| Permit(self.count.clone())))
    }
    pub(super) fn take(&self) -> io::Result<Permit> {
        let [one] = self.take_many()?;
        Ok(one)
    }
    /// Take a permit, and wait for a job to finish if there is none. This
    /// service's own thread retires the jobs, so it cannot wait for them.
    pub(super) fn take_waiting(&self) -> io::Result<Permit> {
        let mut left = Countdown::new(TIMEOUT);
        loop {
            let permit = self.take();
            if permit.is_err() {
                OwnJobs::leave();
            }
            match permit {
                Err(e)
                    if e.kind() == io::ErrorKind::WouldBlock
                        && self.credits.worker != std::thread::current().id()
                        && left
                            .step(|time| std::thread::sleep(time.min(RETRY)))
                            .is_some() => {}
                result => return result,
            }
        }
    }
}
