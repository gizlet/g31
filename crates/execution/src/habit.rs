//! Whether a thread waits for what it hands to the GPU as soon as it has done so.

use std::time::{Duration, Instant};

/// Some threads have nothing to do until the GPU has finished, each time. Then the driver can
/// wait for them where they hand over the work, without a detour over its other threads.
#[derive(Clone, Copy, Debug)]
pub struct Habit<K> {
    /// What the thread handed over last, and when that was done.
    newest: Option<(K, Instant)>,
    /// For how many in a row it has waited at once, before the newest one and with it.
    before: u32,
    waited: u32,
}

impl<K> Default for Habit<K> {
    fn default() -> Self {
        Self {
            newest: None,
            before: 0,
            waited: 0,
        }
    }
}

impl<K: PartialEq> Habit<K> {
    /// A few calls of the program can stand between the two.
    const AT_ONCE: Duration = Duration::from_micros(150);

    /// Whether it will most likely wait for the next one too.
    pub fn waits(&self) -> bool {
        self.waited >= 4
    }

    pub fn handed_over(&mut self, work: K) {
        self.handed_over_at(work, Instant::now());
    }

    pub fn wait(&mut self, work: &K) {
        self.wait_at(work, Instant::now());
    }

    fn handed_over_at(&mut self, work: K, now: Instant) {
        *self = Self {
            newest: Some((work, now)),
            before: self.waited,
            waited: 0,
        };
    }

    fn wait_at(&mut self, work: &K, now: Instant) {
        if let Some((newest, at)) = self.newest.take()
            && newest == *work
            && now.duration_since(at) < Self::AT_ONCE
        {
            self.waited = self.before + 1;
        }
    }
}

#[test]
fn only_a_thread_that_always_waits_at_once_has_the_habit() {
    let now = Instant::now();
    let soon = now + Habit::<i32>::AT_ONCE / 2;
    let mut habit = Habit::default();
    for work in 1..=4 {
        assert!(!habit.waits());
        habit.handed_over_at(work, now);
        habit.wait_at(&work, soon);
    }
    assert!(habit.waits());
    // A second wait for the same work changes nothing.
    habit.wait_at(&4, soon);
    assert!(habit.waits());
    // Older work is no sign.
    habit.handed_over_at(5, now);
    habit.wait_at(&4, soon);
    assert!(!habit.waits());
    // Neither is a wait that comes later.
    habit.waited = 4;
    habit.handed_over_at(6, now);
    habit.wait_at(&6, now + Habit::<i32>::AT_ONCE);
    assert!(!habit.waits());
}
