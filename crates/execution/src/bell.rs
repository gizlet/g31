//! Wake those who wait for a change.

use std::{
    sync::{
        Condvar, LockResult, MutexGuard, PoisonError, WaitTimeoutResult,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

/// A condition variable that knows whether anybody waits. Mostly nobody does, and it takes a
/// call of the kernel to tell nobody.
///
/// Whoever rings has made the change with the same lock as those who wait have for it.
#[derive(Debug, Default)]
pub struct Bell {
    /// Changes only with that lock.
    waiting: AtomicUsize,
    changed: Condvar,
}

impl Bell {
    pub const fn new() -> Self {
        Self {
            waiting: AtomicUsize::new(0),
            changed: Condvar::new(),
        }
    }

    /// As with a condition variable, this can also end without a change.
    pub fn wait<'a, T>(&self, guard: MutexGuard<'a, T>) -> LockResult<MutexGuard<'a, T>> {
        self.waiting.fetch_add(1, Ordering::Relaxed);
        let result = self.changed.wait(guard);
        self.waiting.fetch_sub(1, Ordering::Relaxed);
        result
    }

    pub fn wait_timeout<'a, T>(
        &self,
        guard: MutexGuard<'a, T>,
        time: Duration,
    ) -> LockResult<(MutexGuard<'a, T>, WaitTimeoutResult)> {
        self.waiting.fetch_add(1, Ordering::Relaxed);
        let result = self.changed.wait_timeout(guard, time);
        self.waiting.fetch_sub(1, Ordering::Relaxed);
        result
    }

    /// Wait as long as `waits` says so, but no longer than this.
    pub fn wait_timeout_while<'a, T>(
        &self,
        guard: MutexGuard<'a, T>,
        time: Duration,
        waits: impl FnMut(&mut T) -> bool,
    ) -> MutexGuard<'a, T> {
        self.waiting.fetch_add(1, Ordering::Relaxed);
        let result = self.changed.wait_timeout_while(guard, time, waits);
        self.waiting.fetch_sub(1, Ordering::Relaxed);
        result.unwrap_or_else(PoisonError::into_inner).0
    }

    pub fn ring(&self) {
        if self.waiting.load(Ordering::Relaxed) != 0 {
            self.changed.notify_all();
        }
    }

    /// Only for one of them.
    pub fn ring_once(&self) {
        if self.waiting.load(Ordering::Relaxed) != 0 {
            self.changed.notify_one();
        }
    }
}

#[test]
fn everyone_who_waits_hears_of_a_change() {
    use std::sync::{Arc, Mutex};
    for round in 0..200 {
        let shared = Arc::new((Mutex::new(0), Bell::new()));
        let wait = |n: u32| {
            let shared = shared.clone();
            std::thread::spawn(move || {
                let (value, bell) = &*shared;
                let mut value = value.lock().unwrap();
                while *value < n {
                    value = bell.wait(value).unwrap();
                }
                *value
            })
        };
        let waiting = [wait(1), wait(2), wait(2)];
        for _ in 0..2 {
            if round % 2 == 0 {
                std::thread::yield_now();
            }
            *shared.0.lock().unwrap() += 1;
            shared.1.ring();
        }
        for thread in waiting {
            assert!((1..=2).contains(&thread.join().unwrap()));
        }
        assert_eq!(shared.1.waiting.load(Ordering::Relaxed), 0);
    }
}

#[test]
fn a_wait_ends_with_its_time() {
    let (value, bell) = (std::sync::Mutex::new(false), Bell::new());
    bell.ring();
    let time = Duration::from_millis(5);
    let guard = bell.wait_timeout_while(value.lock().unwrap(), time, |v| !*v);
    assert!(!*guard);
    let (guard, result) = bell.wait_timeout(guard, time).unwrap();
    assert!(!*guard && result.timed_out());
}
