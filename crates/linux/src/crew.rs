//! Threads that help others with work that these wait for.
//!
//! A program often waits until its draws are on their way to the GPU, or the GPU has nothing
//! to do before the first of them come. Then several cores can take a part of them each.
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::thread::Thread;
use std::time::{Duration, Instant};

/// Threads that work on the same thing, with the one that has asked for it.
const MOST: usize = 3;
/// How long a helper looks for more work before it sleeps. To wake it takes as long.
const AWAKE: Duration = Duration::from_micros(100);

/// What to do with the part of a number.
type Work<'a> = &'a (dyn Fn(usize) + Sync);

struct Task {
    /// It is there as long as not all parts are done.
    work: Work<'static>,
    parts: usize,
    /// The first part that nobody has taken.
    next: AtomicUsize,
    /// Parts that are not done.
    left: AtomicUsize,
    failed: AtomicBool,
    caller: Thread,
}

impl Task {
    /// Do one part after the other until all are taken.
    fn help(&self) {
        struct Done<'a>(&'a Task);
        impl Drop for Done<'_> {
            fn drop(&mut self) {
                if std::thread::panicking() {
                    self.0.failed.store(true, Ordering::Relaxed);
                }
                self.0.finish(1);
            }
        }
        loop {
            let part = self.next.fetch_add(1, Ordering::Relaxed);
            if part >= self.parts {
                return;
            }
            let _done = Done(self);
            (self.work)(part);
        }
    }

    fn finish(&self, parts: usize) {
        if self.left.fetch_sub(parts, Ordering::Release) == parts {
            self.caller.unpark();
        }
    }

    /// Wait until nobody works on it. Parts that nobody has taken stay undone, which only a
    /// panic can leave.
    fn end(&self) {
        let taken = self.next.swap(self.parts, Ordering::Relaxed);
        if taken < self.parts {
            self.finish(self.parts - taken);
        }
        let begin = Instant::now();
        while self.left.load(Ordering::Acquire) != 0 {
            if begin.elapsed() < AWAKE {
                std::hint::spin_loop();
            } else {
                std::thread::park_timeout(Duration::from_millis(1));
            }
        }
    }
}

#[derive(Default)]
struct Crew {
    /// What there is to do. Who has nothing else waits here.
    task: Mutex<(Option<Arc<Task>>, usize)>,
    wake: Condvar,
    /// Counts the tasks.
    number: AtomicU32,
    /// One thing at a time.
    busy: Mutex<()>,
}

impl Crew {
    fn lock(&self) -> MutexGuard<'_, (Option<Arc<Task>>, usize)> {
        self.task.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn work(&self) {
        let _own = crate::threads::DriverThread::new();
        let mut seen = 0;
        loop {
            let begin = Instant::now();
            while self.number.load(Ordering::Acquire) == seen {
                if begin.elapsed() < AWAKE {
                    std::hint::spin_loop();
                    continue;
                }
                let mut state = self.lock();
                state.1 += 1;
                let same = |_: &mut _| self.number.load(Ordering::Relaxed) == seen;
                let waited = self.wake.wait_while(state, same);
                waited.unwrap_or_else(PoisonError::into_inner).1 -= 1;
            }
            seen = self.number.load(Ordering::Acquire);
            let task = self.lock().0.clone();
            if let Some(task) = task {
                task.help();
            }
        }
    }

    fn offer(&self, task: &Arc<Task>) {
        let mut state = self.lock();
        state.0 = Some(task.clone());
        self.number.fetch_add(1, Ordering::Release);
        let asleep = state.1;
        drop(state);
        for _ in 0..asleep.min(task.parts - 1) {
            self.wake.notify_one();
        }
    }
}

/// The helpers of this process, if it has the cores for some.
fn crew() -> Option<&'static Crew> {
    static CREW: OnceLock<Option<&'static Crew>> = OnceLock::new();
    *CREW.get_or_init(|| {
        let cores = std::thread::available_parallelism().map_or(1, usize::from);
        let helpers = (cores - 1).min(MOST - 1);
        let crew: &'static Crew = Box::leak(Box::default());
        let start = |i: usize| {
            let thread = std::thread::Builder::new().name(format!("g31-help-{i}"));
            thread.spawn(|| crew.work()).is_ok()
        };
        // Count what has started, as an application can have its limits.
        ((1..=helpers).filter(|&i| start(i)).count() != 0).then_some(crew)
    })
}

/// Into how many parts to divide something if a part should have `least` of it at least.
pub fn parts(all: usize, least: usize) -> usize {
    (all / least).clamp(1, MOST)
}

/// Do `work` for the numbers below `parts`, on several threads if they have nothing else to do.
/// All of it is done when this returns.
pub fn share(parts: usize, work: &(dyn Fn(usize) + Sync)) {
    let alone = || (0..parts).for_each(work);
    if parts < 2 {
        return alone();
    }
    let Some(crew) = crew() else {
        return alone();
    };
    let Ok(_busy) = crew.busy.try_lock() else {
        return alone();
    };
    struct End<'a>(&'a Task);
    impl Drop for End<'_> {
        fn drop(&mut self) {
            self.0.end();
        }
    }
    let task = Arc::new(Task {
        // SAFETY: only who has taken a part uses it, and `End` waits for all of them.
        work: unsafe { std::mem::transmute::<Work<'_>, Work<'static>>(work) },
        parts,
        next: AtomicUsize::new(0),
        left: AtomicUsize::new(parts),
        failed: AtomicBool::new(false),
        caller: std::thread::current(),
    });
    let end = End(&task);
    crew.offer(&task);
    task.help();
    drop(end);
    assert!(!task.failed.load(Ordering::Relaxed), "a helper has failed");
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn every_part_is_done_once_whoever_asks() {
        std::thread::scope(|scope| {
            for seed in 0..3 {
                scope.spawn(move || {
                    for round in 0..2000 {
                        let parts = (round + seed) % 6;
                        let done: Vec<_> = (0..parts).map(|_| AtomicU64::new(0)).collect();
                        share(parts, &|i| {
                            if round % 7 == 0 {
                                std::thread::yield_now();
                            }
                            done[i].fetch_add(1 + i as u64, Ordering::Relaxed);
                        });
                        for (i, n) in done.into_iter().enumerate() {
                            assert_eq!(n.into_inner(), 1 + i as u64);
                        }
                    }
                });
            }
        });
    }

    #[test]
    fn helpers_wake_up_again() {
        for _ in 0..20 {
            let done = AtomicUsize::new(0);
            share(3, &|_| {
                std::thread::sleep(Duration::from_micros(200));
                done.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(done.into_inner(), 3);
            std::thread::sleep(3 * AWAKE);
        }
    }

    #[test]
    fn short_work_is_not_divided() {
        assert_eq!([0, 99, 200, 1000].map(|n| parts(n, 100)), [1, 1, 2, MOST]);
    }
}
