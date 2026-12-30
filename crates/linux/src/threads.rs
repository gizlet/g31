//! How much the threads of the application compute besides the one that calls
//! the driver.
//!
//! The kernel counts the time of the whole process. The driver's own threads
//! say when they start and end, so that their part can be taken away.

use std::sync::{Mutex, MutexGuard, PoisonError};

struct Own {
    clocks: Vec<libc::clockid_t>,
    /// Time of the threads that have ended.
    ended: u64,
}

static OWN: Mutex<Own> = Mutex::new(Own {
    clocks: Vec::new(),
    ended: 0,
});

fn own() -> MutexGuard<'static, Own> {
    OWN.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Marks the thread that made it as one of the driver's until it is dropped.
pub struct DriverThread(Option<libc::clockid_t>);

impl DriverThread {
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        let clock = own_clock();
        own().clocks.extend(clock);
        Self(clock)
    }
}

impl Drop for DriverThread {
    fn drop(&mut self) {
        if let Some(clock) = self.0 {
            let mut own = own();
            own.clocks.retain(|&c| c != clock);
            own.ended += nanoseconds(clock);
        }
    }
}

/// Processor time in nanoseconds that the process has used so far, without
/// the calling thread and without the threads of the driver.
pub fn application_time() -> u64 {
    let own = own();
    let driver: u64 = own.clocks.iter().map(|&clock| nanoseconds(clock)).sum();
    nanoseconds(libc::CLOCK_PROCESS_CPUTIME_ID)
        .saturating_sub(nanoseconds(libc::CLOCK_THREAD_CPUTIME_ID))
        .saturating_sub(driver + own.ended)
}

/// The clock of the calling thread, for other threads to read.
#[cfg(target_os = "linux")]
fn own_clock() -> Option<libc::clockid_t> {
    let mut clock = 0;
    // SAFETY: the calling thread is alive, and `clock` can be written.
    let status = unsafe { libc::pthread_getcpuclockid(libc::pthread_self(), &mut clock) };
    (status == 0).then_some(clock)
}

#[cfg(not(target_os = "linux"))]
fn own_clock() -> Option<libc::clockid_t> {
    None
}

/// What a clock shows, 0 if it cannot be read.
pub fn nanoseconds(clock: libc::clockid_t) -> u64 {
    let mut time = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `time` can be written.
    if unsafe { libc::clock_gettime(clock, &mut time) } != 0 {
        return 0;
    }
    time.tv_sec as u64 * 1_000_000_000 + time.tv_nsec as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spin(clock: libc::clockid_t, time: u64) {
        let start = nanoseconds(clock);
        while nanoseconds(clock) < start + time {
            std::hint::spin_loop();
        }
    }

    #[test]
    fn only_the_threads_of_the_application_count() {
        const WORK: u64 = 30_000_000;
        let work = || spin(libc::CLOCK_THREAD_CPUTIME_ID, WORK);
        let before = application_time();
        std::thread::spawn(work).join().unwrap();
        assert!(application_time() >= before + WORK);
        // Other tests run at the same time, so that only a lower limit can be
        // checked here. The kernel's view of one thread is exact.
        #[cfg(target_os = "linux")]
        std::thread::spawn(move || {
            let mark = DriverThread::new();
            let clock = mark.0.unwrap();
            assert!(own().clocks.contains(&clock));
            work();
            assert!(nanoseconds(clock) >= WORK);
            let ended = own().ended;
            drop(mark);
            assert!(!own().clocks.contains(&clock));
            assert!(own().ended >= ended + WORK);
        })
        .join()
        .unwrap();
    }
}
