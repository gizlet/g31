//! A pass that runs, and those who want to know how it ends.
use std::{
    io,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU8, Ordering},
    },
    time::Duration,
};

static ANY_RUNNING_FAILED: AtomicBool = AtomicBool::new(false);

#[derive(Debug)]
struct RunningInner {
    state: AtomicU8,
    waiters: AtomicU8,
    done: std::sync::Mutex<Option<bool>>,
    wake: std::sync::Condvar,
}

#[derive(Debug)]
pub(super) struct Completion(Arc<RunningInner>);

impl Completion {
    pub(super) fn complete(self, ok: bool) {
        if !ok {
            ANY_RUNNING_FAILED.store(true, Ordering::Release);
        }
        self.0.state.store(if ok { 1 } else { 2 }, Ordering::SeqCst);
        if self.0.waiters.load(Ordering::SeqCst) != 0 {
            let mut guard = self.0.done.lock().unwrap_or_else(|e| e.into_inner());
            *guard = Some(ok);
            drop(guard);
            self.0.wake.notify_all();
        }
    }
}

pub(super) struct Running(Arc<RunningInner>);
impl Running {
    #[inline]
    pub(super) fn any_failed() -> bool {
        ANY_RUNNING_FAILED.load(Ordering::Acquire)
    }

    pub(super) fn pair_completion() -> (Self, Completion) {
        let shared = Arc::new(RunningInner {
            state: AtomicU8::new(0),
            waiters: AtomicU8::new(0),
            done: std::sync::Mutex::new(None),
            wake: std::sync::Condvar::new(),
        });
        (Self(shared.clone()), Completion(shared))
    }

    pub(super) fn pair() -> (Self, impl FnOnce(bool) + Send + 'static) {
        let (running, done) = Self::pair_completion();
        (running, move |ok| done.complete(ok))
    }
    #[cfg(test)]
    pub(super) fn mock() -> (Self, impl FnOnce(bool) + Send + 'static) {
        Self::pair()
    }

    pub(super) fn poll(&self) -> io::Result<bool> {
        match self.0.state.load(Ordering::Acquire) {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(io::Error::other("graphics pass failed")),
        }
    }

    pub(super) fn wait(&self, timeout: Duration) -> io::Result<()> {
        match self.0.state.load(Ordering::Acquire) {
            1 => return Ok(()),
            2 => return Err(io::Error::other("graphics pass failed")),
            _ => {}
        }
        self.0.waiters.fetch_add(1, Ordering::SeqCst);
        let state = self.0.state.load(Ordering::SeqCst);
        if state != 0 {
            self.0.waiters.fetch_sub(1, Ordering::Release);
            return if state == 1 {
                Ok(())
            } else {
                Err(io::Error::other("graphics pass failed"))
            };
        }
        let mut left = g31_linux::Countdown::new(timeout);
        g31_linux::OwnJobs::finish(&mut left);
        let mut done = self.0.done.lock().unwrap_or_else(|e| e.into_inner());
        // `complete` sets the state before it wakes anyone.
        while self.0.state.load(Ordering::Acquire) == 0 {
            match left.step(|time| self.0.wake.wait_timeout(done, time)) {
                Some(next) => done = next.unwrap_or_else(|e| e.into_inner()).0,
                None => break,
            }
        }
        self.0.waiters.fetch_sub(1, Ordering::Release);
        if self.poll()? {
            Ok(())
        } else {
            Err(io::ErrorKind::TimedOut.into())
        }
    }
}

#[cfg(test)]
#[test]
fn poll_never_waits_and_terminal_errors_survive_repeated_observation() {
    for ok in [false, true] {
        let (job, done) = Running::mock();
        assert!(!job.poll().unwrap());
        assert_eq!(
            job.wait(Duration::ZERO).unwrap_err().kind(),
            io::ErrorKind::TimedOut
        );
        std::thread::scope(|scope| {
            let waiter = scope.spawn(|| job.wait(Duration::from_secs(5)));
            done(ok);
            assert_eq!(waiter.join().unwrap().is_ok(), ok);
        });
        for _ in 0..2 {
            assert_eq!(job.poll().ok(), ok.then_some(true));
            assert_eq!(job.wait(Duration::ZERO).is_ok(), ok);
        }
    }
}
