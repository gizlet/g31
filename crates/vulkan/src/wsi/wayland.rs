//! VK_KHR_wayland_surface on a borrowed display and surface. The application
//! owns the surface role, scale, configure/ack sequence and display lifetime.
//! This client needs no display controller or DRM master.
use super::{Caps, Frame, Platform, Render, Result, render_fd};
use ash::vk::{self, CompositeAlphaFlagsKHR as Alpha, Format, Result as R};
use std::{
    os::fd::{AsRawFd, OwnedFd},
    sync::{
        Arc, Condvar, Mutex, TryLockError,
        atomic::{AtomicBool, Ordering},
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};
use wayland_client::{Connection, backend::WaylandError};

#[path = "../../../abi/wayland/feedback.rs"]
mod feedback;
mod protocol;
#[cfg(test)]
mod tests;
use protocol::Session;

const LOST: R = R::ERROR_SURFACE_LOST_KHR;
const CHANGED: R = R::ERROR_OUT_OF_DATE_KHR;
const OOM: R = R::ERROR_OUT_OF_HOST_MEMORY;
const UNSUPPORTED: R = R::ERROR_FORMAT_NOT_SUPPORTED;
const TIMEOUT: Duration = Duration::from_secs(3);

// Shared with the EGL front end's protocol-only feedback decoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Error {
    InvalidFeedback,
    OutOfMemory,
}
impl From<Error> for R {
    fn from(e: Error) -> Self {
        match e {
            Error::InvalidFeedback => LOST,
            Error::OutOfMemory => OOM,
        }
    }
}

pub(super) fn available() -> bool {
    cfg!(target_os = "linux") && wayland_sys::client::is_lib_available()
}

fn exportable(render: &Render) -> bool {
    // The compositor's main device can be the display controller, distinct
    // from the G31 render node. Require an export-capable render file. The
    // compositor must then accept every individual PRIME import.
    if !render.api.header.supports(
        g31_abi::MAJOR,
        g31_abi::MINOR,
        g31_abi::API_BYTES,
        g31_abi::LINEAR | g31_abi::PRIME | g31_abi::INTEROP,
    ) {
        return false;
    }
    let Ok(fd) = render_fd(render) else {
        return false;
    };
    let mut cap = [5u64, 0]; // struct drm_get_cap { DRM_CAP_PRIME, value }
    // SAFETY: 16 writable bytes for DRM_IOCTL_GET_CAP on the duplicated
    // render descriptor. No modeset, node discovery or ownership changes.
    let rc = unsafe { libc::ioctl(fd.as_raw_fd(), 0xc010_640cu32 as _, &mut cap) };
    rc == 0 && cap[1] & 2 != 0
}

/// # Safety
/// The caller borrows a connected wl_display throughout the query.
pub(super) unsafe fn support(render: &Render, display: *mut vk::wl_display) -> bool {
    available()
        && !display.is_null()
        && exportable(render)
        && unsafe { Session::open(display, std::ptr::null_mut()) }.is_ok()
}

/// # Safety
/// Both native objects remain live for the lifetime of the Vulkan surface.
pub(super) unsafe fn create(
    info: &vk::WaylandSurfaceCreateInfoKHR<'_>,
) -> Result<Arc<dyn Platform>> {
    if !available() {
        return Err(R::ERROR_EXTENSION_NOT_PRESENT);
    }
    if info.s_type != vk::StructureType::WAYLAND_SURFACE_CREATE_INFO_KHR
        || !info.p_next.is_null()
        || !info.flags.is_empty()
        || info.display.is_null()
        || info.surface.is_null()
    {
        return Err(R::ERROR_INITIALIZATION_FAILED);
    }
    let session = unsafe { Session::open(info.display, info.surface)? };
    Ok(Arc::new(Wayland::new(session)?))
}

fn fourcc(format: Format, alpha: Alpha) -> Result<u32> {
    let code = match (format, alpha) {
        (Format::B8G8R8A8_UNORM, Alpha::OPAQUE) => *b"XR24",
        (Format::B8G8R8A8_UNORM, Alpha::PRE_MULTIPLIED) => *b"AR24",
        (Format::R8G8B8A8_UNORM, Alpha::OPAQUE) => *b"XB24",
        (Format::R8G8B8A8_UNORM, Alpha::PRE_MULTIPLIED) => *b"AB24",
        _ => return Err(UNSUPPORTED),
    };
    Ok(u32::from_le_bytes(code))
}

fn choose(formats: &[(u32, u64)]) -> Result<Caps> {
    for format in [Format::B8G8R8A8_UNORM, Format::R8G8B8A8_UNORM] {
        let mut alpha = Alpha::empty();
        for mode in [Alpha::OPAQUE, Alpha::PRE_MULTIPLIED] {
            if formats.contains(&(fourcc(format, mode)?, 0)) {
                alpha |= mode;
            }
        }
        if !alpha.is_empty() {
            return Ok(Caps {
                format,
                alpha,
                extent: None,
            });
        }
    }
    Err(UNSUPPORTED)
}

/// Only setup and the independent reader execute a coordinated read. The
/// GPU progress thread never waits for another libwayland reader, socket
/// readiness, import completion, frame pacing or buffer release.
fn read(connection: &Connection, blocked: bool, timeout: Duration) -> Result {
    let Some(guard) = connection.prepare_read() else {
        return Ok(());
    };
    use std::os::fd::AsFd;
    let mut fd = libc::pollfd {
        fd: connection.as_fd().as_raw_fd(),
        events: libc::POLLIN | if blocked { libc::POLLOUT } else { 0 },
        revents: 0,
    };
    // SAFETY: the connection pins the borrowed socket through the poll.
    let n = unsafe { libc::poll(&mut fd, 1, timeout.as_millis().min(i32::MAX as u128) as i32) };
    if n < 0 {
        return if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
            Ok(())
        } else {
            Err(LOST)
        };
    }
    if fd.revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL) != 0 {
        return Err(LOST);
    }
    if fd.revents & libc::POLLIN != 0 {
        match guard.read() {
            Ok(_) => (),
            Err(WaylandError::Io(e)) if e.kind() == std::io::ErrorKind::WouldBlock => (),
            Err(_) => return Err(LOST),
        }
    }
    Ok(())
}

struct Shared {
    session: Mutex<Session>,
    changed: Condvar,
    stop: AtomicBool,
}

impl Shared {
    fn pump(&self) -> Result {
        let mut session = self.session.lock().map_err(|_| LOST)?;
        let connection = session.connection.clone();
        while !self.stop.load(Ordering::Acquire) {
            let blocked = session.dispatch()?;
            self.changed.notify_all();
            let timeout = if blocked || session.busy() {
                Duration::from_millis(12)
            } else {
                // Sleep with no prepared read while idle. Wake immediately
                // for new imports, presents, retirement or shutdown.
                (session, _) = self
                    .changed
                    .wait_timeout(session, Duration::from_millis(100))
                    .map_err(|_| LOST)?;
                Duration::ZERO
            };
            drop(session);
            if self.stop.load(Ordering::Acquire) {
                break;
            }
            read(&connection, blocked, timeout)?;
            session = self.session.lock().map_err(|_| LOST)?;
        }
        Ok(())
    }
}

struct Wayland {
    shared: Arc<Shared>,
    reader: Option<JoinHandle<()>>,
}
impl Wayland {
    fn new(session: Session) -> Result<Self> {
        let shared = Arc::new(Shared {
            session: Mutex::new(session),
            changed: Condvar::new(),
            stop: AtomicBool::new(false),
        });
        let run = shared.clone();
        let reader = std::thread::Builder::new()
            .name("g31-wl-present".into())
            .spawn(move || {
                if let Err(err) = run.pump() {
                    if let Ok(mut session) = run.session.lock() {
                        session.fail(err);
                    }
                    run.changed.notify_all();
                }
            })
            .map_err(|_| OOM)?;
        Ok(Self {
            shared,
            reader: Some(reader),
        })
    }
}
impl Drop for Wayland {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        self.shared.changed.notify_all();
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
    }
}

impl Platform for Wayland {
    fn synchronous_present(&self) -> bool {
        // VK_KHR_wayland_surface requires attach, damage and commit to be
        // issued before vkQueuePresentKHR returns to the application.
        true
    }
    fn mailbox(&self) -> bool {
        true
    }
    fn caps(&self, render: &Render) -> Result<Caps> {
        if !exportable(render) {
            return Err(UNSUPPORTED);
        }
        self.shared.session.lock().map_err(|_| LOST)?.caps()
    }
    fn status(&self, frame: Frame) -> Result {
        // This is a cached health check. A reader updating its cache is
        // never a permanent presentation error. The commit rechecks the
        // slot while holding the session lock before issuing any request.
        match self.shared.session.try_lock() {
            Ok(session) => session.status(frame),
            Err(TryLockError::WouldBlock) => Ok(()),
            Err(TryLockError::Poisoned(_)) => Err(LOST),
        }
    }
    fn register(&self, frame: Frame, fd: OwnedFd, stride: u32) -> Result {
        let mut session = self.shared.session.lock().map_err(|_| LOST)?;
        session.import(frame, fd, stride)?;
        self.shared.changed.notify_all();
        let start = Instant::now();
        loop {
            match session.imported(frame.key) {
                Ok(true) => return Ok(()),
                Err(err) => {
                    session.retire(frame.key);
                    return Err(err);
                }
                Ok(false) => (),
            }
            let left = TIMEOUT.saturating_sub(start.elapsed());
            if left.is_zero() {
                session.retire(frame.key);
                return Err(LOST);
            }
            (session, _) = self
                .shared
                .changed
                .wait_timeout(session, left)
                .map_err(|_| LOST)?;
        }
    }
    fn present(&self, key: u64) -> Result {
        let mut session = self.shared.session.try_lock().map_err(|e| match e {
            TryLockError::WouldBlock => R::NOT_READY,
            TryLockError::Poisoned(_) => LOST,
        })?;
        session.present(key)?;
        self.shared.changed.notify_all();
        Ok(())
    }
    fn released(&self, key: u64) -> Result<bool> {
        match self.shared.session.try_lock() {
            Ok(session) => session.released(key),
            Err(TryLockError::WouldBlock) => Ok(false),
            Err(TryLockError::Poisoned(_)) => Err(LOST),
        }
    }
    fn retire(&self, key: u64) {
        if let Ok(mut session) = self.shared.session.lock() {
            session.retire(key);
            self.shared.changed.notify_all();
        }
    }
}
