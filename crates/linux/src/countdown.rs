//! Waits with a limit in a process that can be stopped.
use std::time::{Duration, Instant};

/// The longest time that a wait sleeps at once.
const STEP: Duration = Duration::from_millis(250);

/// The time that is left for a wait.
///
/// A signal or a frozen control group can stop the process in the middle of
/// a wait. Only a single step of that time counts, because the threads that
/// have to finish the work were stopped as well.
#[derive(Debug)]
pub struct Countdown(Duration);

impl Countdown {
    pub fn new(limit: Duration) -> Self {
        Self(limit)
    }

    /// Call `wait` with the longest time that it may take. Returns `None`,
    /// without a call, when no time is left.
    pub fn step<T>(&mut self, wait: impl FnOnce(Duration) -> T) -> Option<T> {
        if self.0.is_zero() {
            return None;
        }
        let step = self.0.min(STEP);
        let start = Instant::now();
        let result = wait(step);
        self.0 -= start.elapsed().min(step);
        Some(result)
    }
}

#[test]
fn a_stopped_process_uses_up_no_more_than_one_step() {
    let mut left = Countdown::new(4 * STEP);
    // The wait returns late, as after SIGCONT.
    assert!(left.step(|_| std::thread::sleep(3 * STEP)).is_some());
    assert_eq!(left.0, 3 * STEP);
}

#[test]
fn a_wait_ends_after_its_limit() {
    let limit = Duration::from_millis(20);
    let start = Instant::now();
    let mut left = Countdown::new(limit);
    while left.step(std::thread::sleep).is_some() {}
    assert!(start.elapsed() >= limit);
    assert!(Countdown::new(Duration::ZERO).step(|_| ()).is_none());
}
