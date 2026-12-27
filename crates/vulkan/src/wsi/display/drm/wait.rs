//! Retry only observations of a private CRTC fence. An interrupted
//! atomic commit is ambiguous and must never enter this loop.
use super::{Flip, SyncInfo, invalid, ioctl};
use std::{
    io,
    os::fd::AsRawFd,
    time::{Duration, Instant},
};

fn ready(status: io::Result<i32>) -> io::Result<bool> {
    // EINTR from the ioctl means we did not observe a status. A negative
    // status returned by a successful ioctl is a terminal fence error,
    // including the value -EINTR.
    match status {
        Err(e) if e.kind() == io::ErrorKind::Interrupted => Ok(false),
        Err(e) => Err(e),
        Ok(0) => Ok(false),
        Ok(1) => Ok(true),
        Ok(n @ -4095..=-1) => Err(io::Error::from_raw_os_error(-n)),
        Ok(_) => Err(invalid()),
    }
}

fn wait(
    now: impl Fn() -> Instant,
    mut poll: impl FnMut(i32) -> io::Result<i16>,
    mut status: impl FnMut() -> io::Result<i32>,
) -> io::Result<()> {
    let deadline = now() + Duration::from_secs(1);
    loop {
        let remaining = deadline.saturating_duration_since(now());
        if remaining.is_zero() {
            return Err(io::ErrorKind::TimedOut.into());
        }
        let ms = remaining.as_nanos().div_ceil(1_000_000) as i32;
        match poll(ms) {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
            Ok(0) => return Err(io::ErrorKind::TimedOut.into()),
            Ok(libc::POLLIN) => {
                if ready(status())? {
                    return Ok(());
                }
            }
            Ok(_) => return Err(invalid()),
        }
    }
}

/// One look at the fence, without blocking.
///
/// The kernel builds the fence's name for every status request. Linux 7.1.2
/// runs into a BUG (`fence_to_crtc` in drm_crtc.c) when a CRTC fence signals
/// at that moment, and kills the thread that asked. poll() does not use the
/// name, so the status is read only after it has reported the signal.
fn peek(
    poll: impl FnOnce(i32) -> io::Result<i16>,
    status: impl FnOnce() -> io::Result<i32>,
) -> io::Result<bool> {
    match poll(0) {
        Err(e) if e.kind() == io::ErrorKind::Interrupted => Ok(false),
        Err(e) => Err(e),
        Ok(0) => Ok(false),
        Ok(libc::POLLIN) => ready(status()),
        Ok(_) => Err(invalid()),
    }
}

impl Flip {
    fn status(&self) -> io::Result<i32> {
        let mut info = SyncInfo::default();
        // SAFETY: SYNC_IOC_FILE_INFO on the private, single-CRTC fence.
        unsafe { ioctl(&self.0, 0xc038_3e04, &mut info) }?;
        Ok(info.status)
    }

    fn poll(&self, ms: i32) -> io::Result<i16> {
        let mut p = libc::pollfd {
            fd: self.0.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: one live sync_file and one writable pollfd.
        match unsafe { libc::poll(&mut p, 1, ms) } {
            -1 => Err(io::Error::last_os_error()),
            0 => Ok(0),
            _ => Ok(p.revents),
        }
    }

    pub fn ready(&self) -> io::Result<bool> {
        peek(|ms| self.poll(ms), || self.status())
    }

    /// Only explicit release may block. Never poll the DRM file.
    pub fn wait(&self) -> io::Result<()> {
        wait(Instant::now, |ms| self.poll(ms), || self.status())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn poll_and_status_interruptions_share_one_monotonic_deadline() {
        let start = Instant::now();
        let elapsed = Cell::new(0);
        let mut waits = Vec::new();
        let mut replies = [Err(io::ErrorKind::Interrupted.into()), Ok(0), Ok(1)].into_iter();
        wait(
            || start + Duration::from_micros(elapsed.get()),
            |ms| {
                waits.push(ms);
                match waits.len() {
                    1 => {
                        elapsed.set(251_250);
                        return Err(io::Error::from_raw_os_error(libc::EINTR));
                    }
                    2 => elapsed.set(501_750),
                    3 => elapsed.set(999_999),
                    4 => (),
                    _ => unreachable!(),
                }
                Ok(libc::POLLIN)
            },
            || replies.next().unwrap(),
        )
        .unwrap();
        assert_eq!(waits, [1000, 749, 499, 1]);
        assert!(replies.next().is_none());
    }

    #[test]
    fn repeated_interrupts_never_reset_the_timeout() {
        let start = Instant::now();
        let elapsed = Cell::new(0);
        let mut waits = Vec::new();
        let err = wait(
            || start + Duration::from_millis(elapsed.get()),
            |ms| {
                assert!(waits.len() < 4);
                waits.push(ms);
                elapsed.set(elapsed.get() + 250);
                Err(io::ErrorKind::Interrupted.into())
            },
            || unreachable!(),
        )
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::TimedOut);
        assert_eq!(waits, [1000, 750, 500, 250]);
    }

    #[test]
    fn a_pending_flip_is_not_asked_for_its_status() {
        for event in [Ok(0), Err(io::Error::from_raw_os_error(libc::EINTR))] {
            let look = |ms: i32| {
                assert_eq!(ms, 0);
                event
            };
            assert!(!peek(look, || unreachable!()).unwrap());
        }
        assert!(peek(|_| Ok(libc::POLLIN), || Ok(1)).unwrap());
        let error = peek(|_| Ok(libc::POLLIN), || Ok(-libc::EIO)).unwrap_err();
        assert_eq!(error.raw_os_error(), Some(libc::EIO));
        for event in [libc::POLLERR, libc::POLLIN | libc::POLLERR] {
            assert!(peek(|_| Ok(event), || unreachable!()).is_err());
        }
    }

    #[test]
    fn only_a_positive_fence_result_retires_a_flip() {
        assert!(!ready(Err(io::ErrorKind::Interrupted.into())).unwrap());
        for status in [-libc::EINTR, -libc::EIO, -libc::ENODEV, 2, -4096, i32::MIN] {
            let mut calls = 0;
            let error = wait(
                Instant::now,
                |_| Ok(libc::POLLIN),
                || {
                    calls += 1;
                    assert_eq!(calls, 1);
                    Ok(status)
                },
            )
            .unwrap_err();
            if (-4095..=-1).contains(&status) {
                assert_eq!(error.raw_os_error(), Some(-status));
            } else {
                assert_eq!(error.kind(), io::ErrorKind::InvalidData);
            }
        }
        for event in [
            0,
            libc::POLLERR,
            libc::POLLHUP,
            libc::POLLNVAL,
            libc::POLLIN | libc::POLLERR,
        ] {
            assert!(wait(Instant::now, |_| Ok(event), || unreachable!()).is_err());
        }
        let error = wait(
            Instant::now,
            |_| Err(io::Error::from_raw_os_error(libc::EBADF)),
            || unreachable!(),
        )
        .unwrap_err();
        assert_eq!(error.raw_os_error(), Some(libc::EBADF));
    }
}
