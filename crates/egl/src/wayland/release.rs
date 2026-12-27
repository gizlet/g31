//! wl_buffer.release is sufficient for implicit synchronization. A frame
//! callback provides pacing only. For explicit sync, require the exact
//! commit's immediate release or a successful sync_file status.
use super::Error;
use std::os::fd::{AsRawFd, OwnedFd};

#[derive(Debug)]
pub(super) enum Gate {
    Importing,
    Implicit,
    Explicit,
    Fenced(OwnedFd),
    Reusable,
    Failed(Error),
}

impl Gate {
    pub fn release(&mut self) {
        if matches!(self, Self::Implicit) {
            *self = Self::Reusable
        }
    }
    pub fn explicit(&mut self, fence: Option<OwnedFd>) {
        if matches!(self, Self::Explicit) {
            *self = fence.map_or(Self::Reusable, Self::Fenced)
        }
    }
    pub fn observe(
        &mut self,
        read: impl FnOnce(&OwnedFd) -> Result<bool, Error>,
    ) -> Result<(), Error> {
        if let Self::Fenced(fd) = self
            && read(fd)?
        {
            *self = Self::Reusable
        }
        Ok(())
    }
}

/// Whether the fence has signaled, without blocking.
///
/// The kernel builds the fence's name for every status request. Linux 7.1.2
/// runs into a BUG (`fence_to_crtc` in drm_crtc.c) when a CRTC fence signals
/// at that moment, and kills the thread that asked. A compositor can release
/// a scanned-out buffer with such a fence. poll() does not use the name.
fn signaled(fd: &OwnedFd) -> Result<bool, Error> {
    let mut p = libc::pollfd {
        fd: fd.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    // SAFETY: one live descriptor and one writable pollfd.
    match unsafe { libc::poll(&mut p, 1, 0) } {
        0 => Ok(false),
        1 if p.revents == libc::POLLIN => Ok(true),
        -1 if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted => {
            Ok(false)
        }
        _ => Err(Error::UnsupportedSync),
    }
}

pub(super) fn status(fd: &OwnedFd) -> Result<bool, Error> {
    #[repr(C)]
    #[derive(Default)]
    struct Info {
        name: [u8; 32],
        status: i32,
        flags: u32,
        count: u32,
        pad: u32,
        members: u64,
    }
    const _: () = assert!(size_of::<Info>() == 56);
    if !signaled(fd)? {
        return Ok(false);
    }
    if !cfg!(target_os = "linux") {
        return Err(Error::UnsupportedSync);
    }
    let mut arg = Info::default();
    loop {
        // SAFETY: Linux LP64 SYNC_IOC_FILE_INFO with num_fences=0 reads
        // the top-level status into the exact writable record above.
        if unsafe { libc::ioctl(fd.as_raw_fd(), 0xc0383e04u32 as _, &mut arg) } == 0 {
            return match arg.status {
                0 => Ok(false),
                1 => Ok(true),
                _ => Err(Error::UnsupportedSync),
            };
        }
        if std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
            return Err(Error::UnsupportedSync);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pending_release_is_not_asked_for_its_status() {
        // A socket accepts poll() like a sync_file, but no status request.
        let (fence, mut peer) = std::os::unix::net::UnixStream::pair().unwrap();
        let fence = OwnedFd::from(fence);
        assert!(matches!(status(&fence), Ok(false)));
        std::io::Write::write_all(&mut peer, &[1]).unwrap();
        assert!(status(&fence).is_err());
    }

    #[test]
    fn release_is_specific_to_the_protocol_and_fence() {
        let mut gate = Gate::Explicit;
        gate.release();
        assert!(matches!(gate, Gate::Explicit));
        gate.explicit(Some(
            std::os::unix::net::UnixStream::pair().unwrap().0.into(),
        ));
        gate.release();
        gate.observe(|_| Ok(false)).unwrap();
        assert!(matches!(gate, Gate::Fenced(_)));
        assert!(gate.observe(|_| Err(Error::UnsupportedSync)).is_err());
        assert!(matches!(gate, Gate::Fenced(_)));
        gate.observe(|_| Ok(true)).unwrap();
        assert!(matches!(gate, Gate::Reusable));
        let mut implicit = Gate::Implicit;
        implicit.explicit(None);
        assert!(matches!(implicit, Gate::Implicit));
        implicit.release();
        assert!(matches!(implicit, Gate::Reusable));
    }
}
