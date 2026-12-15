//! Establish a separate, authenticated transport on precisely the local X
//! endpoint supplied by the application. Never connect using a fallback
//! DISPLAY, duplicate the application's protocol stream, or modify its fd.
use super::*;
use std::os::fd::AsRawFd;

pub(super) struct Interrupt(OwnedFd);
impl Interrupt {
    pub fn stop(&self) {
        // SAFETY: the only constructor duplicates the newly connected
        // private socket. Shutdown also wakes a worker blocked in xcb_flush.
        unsafe {
            libc::shutdown(self.0.as_raw_fd(), libc::SHUT_RDWR);
        }
    }
}

#[cfg(not(target_os = "linux"))]
pub(super) fn open(_: &XCBConnection) -> Result<(Arc<XCBConnection>, Arc<Interrupt>)> {
    Err(LOST)
}

#[cfg(target_os = "linux")]
fn display(address: &[u8]) -> Option<u16> {
    let name = if let Some(abstract_path) = address.strip_prefix(&[0]) {
        abstract_path
    } else {
        address.strip_suffix(&[0]).unwrap_or(address)
    };
    let digits = name.strip_prefix(b"/tmp/.X11-unix/X")?;
    if digits.is_empty() || !digits.iter().all(u8::is_ascii_digit) {
        return None;
    }
    std::str::from_utf8(digits).ok()?.parse().ok()
}

#[cfg(target_os = "linux")]
fn peer(fd: i32) -> Result<(i32, u32, u32)> {
    let mut who = std::mem::MaybeUninit::<libc::ucred>::uninit();
    let mut len = size_of::<libc::ucred>() as libc::socklen_t;
    // SAFETY: getsockopt writes into a sufficiently large ucred.
    if unsafe {
        libc::getsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            who.as_mut_ptr().cast(),
            &mut len,
        )
    } != 0
        || len as usize != size_of::<libc::ucred>()
    {
        return Err(LOST);
    }
    let who = unsafe { who.assume_init() };
    if who.pid <= 0 {
        return Err(LOST);
    }
    Ok((who.pid, who.uid, who.gid))
}

#[cfg(target_os = "linux")]
fn socket(c: &XCBConnection) -> Result<(OwnedFd, u16)> {
    use std::os::fd::FromRawFd;
    let mut addr = std::mem::MaybeUninit::<libc::sockaddr_un>::zeroed();
    let mut len = size_of::<libc::sockaddr_un>() as libc::socklen_t;
    let path = std::mem::offset_of!(libc::sockaddr_un, sun_path);
    let source = c.as_raw_fd();
    // SAFETY: use the kernel-supplied sockaddr length, including a possible
    // leading abstract-socket NUL. Reject TCP, anonymous and custom routes.
    if unsafe { libc::getpeername(source, addr.as_mut_ptr().cast(), &mut len) } != 0
        || len as usize > size_of::<libc::sockaddr_un>()
        || len as usize <= path
    {
        return Err(LOST);
    }
    let addr = unsafe { addr.assume_init() };
    if i32::from(addr.sun_family) != libc::AF_UNIX {
        return Err(LOST);
    }
    let bytes = unsafe {
        std::slice::from_raw_parts(addr.sun_path.as_ptr().cast::<u8>(), len as usize - path)
    };
    let number = display(bytes).ok_or(LOST)?;
    let server = peer(source)?;
    let raw = unsafe {
        libc::socket(
            libc::AF_UNIX,
            libc::SOCK_STREAM | libc::SOCK_CLOEXEC | libc::SOCK_NONBLOCK,
            0,
        )
    };
    if raw < 0 {
        return Err(LOST);
    }
    let fd = unsafe { OwnedFd::from_raw_fd(raw) };
    // A replaced socket must never receive the client's Xauthority data.
    if unsafe { libc::connect(fd.as_raw_fd(), std::ptr::from_ref(&addr).cast(), len) } != 0
        || peer(fd.as_raw_fd())? != server
    {
        return Err(LOST);
    }
    Ok((fd, number))
}

#[cfg(target_os = "linux")]
pub(super) fn open(c: &XCBConnection) -> Result<(Arc<XCBConnection>, Arc<Interrupt>)> {
    use std::{sync::mpsc, thread};
    use x11rb::reexports::x11rb_protocol::xauth::{self, Family};
    let (fd, display) = socket(c)?;
    let interrupt = Arc::new(Interrupt(fd.try_clone().map_err(|_| LOST)?));
    let mut host = [0u8; 256];
    if unsafe { libc::gethostname(host.as_mut_ptr().cast(), host.len()) } != 0 {
        return Err(LOST);
    }
    let len = host.iter().position(|&v| v == 0).ok_or(LOST)?;
    let (name, data) = xauth::get_auth(Family::LOCAL, &host[..len], display)
        .map_err(|_| LOST)?
        .ok_or(LOST)?;
    // Only this temporary thread touches the new socket during setup.
    // It owns no borrowed native handle and can be interrupted on timeout.
    let (tx, rx) = mpsc::sync_channel(1);
    let join = thread::Builder::new()
        .name("g31-x11-open".into())
        .spawn(move || {
            let _ = tx.send(native::connect(fd, name, data));
        })
        .map_err(|_| OOM)?;
    let result = rx.recv_timeout(TIMEOUT);
    if result.is_err() {
        interrupt.stop();
    }
    join.join().map_err(|_| LOST)?;
    let owned = result.map_err(|_| LOST)??;
    if owned.setup().resource_id_base == c.setup().resource_id_base {
        return Err(LOST);
    }
    Ok((owned, interrupt))
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn local_endpoints_only() {
    assert_eq!(display(b"/tmp/.X11-unix/X13\0"), Some(13));
    assert_eq!(display(b"\0/tmp/.X11-unix/X15"), Some(15));
    for invalid in [
        b"".as_slice(),
        b"\0",
        b":19",
        b"/tmp/.X11-unix/X2.0",
        b"\0/tmp/.X11-unix/X4\0",
        b"/tmp/.X11-unix/X70000",
    ] {
        assert_eq!(display(invalid), None);
    }
}
