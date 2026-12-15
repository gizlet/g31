//! Optional X11 client libraries. All pointers below are resolved before
//! advertising the relevant surface extension. Xlib retains event ownership.
use super::*;
use std::{
    ffi::{CStr, c_void},
    os::fd::{AsRawFd, FromRawFd},
    sync::OnceLock,
    time::{Duration, Instant},
};
#[cfg(target_os = "linux")]
use x11rb::connection::RequestConnection;
use x11rb::xcb_ffi::load_libxcb;

pub(super) type P = *mut c_void;

struct Library(usize);
impl Library {
    fn load(name: &CStr) -> Option<Self> {
        // SAFETY: only constant NUL-terminated SONAMEs are used here.
        let p = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        (!p.is_null()).then(|| Self(p as usize))
    }
    fn symbol(&self, name: &CStr) -> Option<P> {
        let address = unsafe { libc::dlsym(self.0 as P, name.as_ptr()) };
        (!address.is_null()).then_some(address)
    }
}
impl Drop for Library {
    fn drop(&mut self) {
        unsafe {
            libc::dlclose(self.0 as P);
        }
    }
}

macro_rules! symbol {
    ($lib:expr,$name:literal,$ty:ty) => {{
        // SAFETY: signatures match the public C symbols. The OnceLock
        // table holds a reference to each library until process exit.
        unsafe { std::mem::transmute::<P, $ty>($lib.symbol($name)?) }
    }};
}

type Register = unsafe extern "C" fn(P, P, u32, *mut u32) -> P;
type Event = unsafe extern "C" fn(P, P) -> P;
type Unregister = unsafe extern "C" fn(P, P);
#[cfg(target_os = "linux")]
type Prefetch = unsafe extern "C" fn(P, P);
type PollReply = unsafe extern "C" fn(P, u64, *mut P, *mut P) -> i32;
type Discard = unsafe extern "C" fn(P, u64);
type Query = unsafe extern "C" fn(P) -> i32;
type Action = unsafe extern "C" fn(P);
type Allocate = unsafe extern "C" fn() -> i32;
type Map = unsafe extern "C" fn(i32) -> P;

pub(super) struct Api {
    pub register: Register,
    pub poll: Event,
    pub unregister: Unregister,
    pub present_id: usize,
    #[cfg(target_os = "linux")]
    prefetch: Prefetch,
    #[cfg(target_os = "linux")]
    connect: unsafe extern "C" fn(i32, *mut Auth) -> P,
    #[cfg(target_os = "linux")]
    disconnect: Action,
    reply: PollReply,
    discard: Discard,
    error: Query,
    allocate: Allocate,
    map: Map,
    reset: Action,
    query: Query,
    unmap: Action,
    _libraries: [Library; 3],
}
impl Api {
    fn load() -> Option<Self> {
        load_libxcb().ok()?;
        let x = Library::load(c"libxcb.so.1")?;
        let present = Library::load(c"libxcb-present.so.0")?;
        let shm = Library::load(c"libxshmfence.so.1")?;
        Some(Self {
            register: symbol!(x, c"xcb_register_for_special_xge", Register),
            poll: symbol!(x, c"xcb_poll_for_special_event", Event),
            unregister: symbol!(x, c"xcb_unregister_for_special_event", Unregister),
            present_id: present.symbol(c"xcb_present_id")? as usize,
            #[cfg(target_os = "linux")]
            connect: symbol!(
                x,
                c"xcb_connect_to_fd",
                unsafe extern "C" fn(i32, *mut Auth) -> P
            ),
            #[cfg(target_os = "linux")]
            disconnect: symbol!(x, c"xcb_disconnect", Action),
            #[cfg(target_os = "linux")]
            prefetch: symbol!(x, c"xcb_prefetch_extension_data", Prefetch),
            reply: symbol!(x, c"xcb_poll_for_reply64", PollReply),
            discard: symbol!(x, c"xcb_discard_reply64", Discard),
            error: symbol!(x, c"xcb_connection_has_error", Query),
            allocate: symbol!(shm, c"xshmfence_alloc_shm", Allocate),
            map: symbol!(shm, c"xshmfence_map_shm", Map),
            reset: symbol!(shm, c"xshmfence_reset", Action),
            query: symbol!(shm, c"xshmfence_query", Query),
            unmap: symbol!(shm, c"xshmfence_unmap_shm", Action),
            _libraries: [x, present, shm],
        })
    }
}

pub(super) fn api() -> Result<&'static Api> {
    static TABLE: OnceLock<Option<Api>> = OnceLock::new();
    TABLE
        .get_or_init(Api::load)
        .as_ref()
        .ok_or(vk::Result::ERROR_EXTENSION_NOT_PRESENT)
}

type ConnectionOf = unsafe extern "C" fn(P) -> P;
pub(super) struct Xlib {
    connection: ConnectionOf,
    lock: Action,
    unlock: Action,
    flush: Query,
    _libraries: [Library; 2],
}
pub(super) fn xlib() -> Result<&'static Xlib> {
    static XLIB: OnceLock<Option<Xlib>> = OnceLock::new();
    XLIB.get_or_init(|| {
        api().ok()?;
        let x = Library::load(c"libX11.so.6")?;
        let bridge = Library::load(c"libX11-xcb.so.1")?;
        Some(Xlib {
            connection: symbol!(bridge, c"XGetXCBConnection", ConnectionOf),
            lock: symbol!(x, c"XLockDisplay", Action),
            unlock: symbol!(x, c"XUnlockDisplay", Action),
            flush: symbol!(x, c"XFlush", Query),
            _libraries: [x, bridge],
        })
    })
    .as_ref()
    .ok_or(vk::Result::ERROR_EXTENSION_NOT_PRESENT)
}

// SAFETY: Vulkan requires the application to retain the native display
// and connection through surface destruction. No thread is left behind.
pub(super) unsafe fn borrow(raw: P) -> Result<Arc<XCBConnection>> {
    if raw.is_null() || unsafe { (api()?.error)(raw) } != 0 {
        return Err(LOST);
    }
    let c = unsafe { XCBConnection::from_raw_xcb_connection(raw, false) }.map_err(|_| LOST)?;
    Ok(Arc::new(c))
}

#[cfg(target_os = "linux")]
#[repr(C)]
struct Auth {
    namelen: i32,
    name: *mut libc::c_char,
    datalen: i32,
    data: *mut libc::c_char,
}

#[cfg(target_os = "linux")]
pub(super) fn connect(
    fd: OwnedFd,
    mut name: Vec<u8>,
    mut data: Vec<u8>,
) -> Result<Arc<XCBConnection>> {
    use std::os::fd::IntoRawFd;
    let table = api()?;
    let mut auth = Auth {
        namelen: name.len().try_into().map_err(|_| LOST)?,
        name: name.as_mut_ptr().cast(),
        datalen: data.len().try_into().map_err(|_| LOST)?,
        data: data.as_mut_ptr().cast(),
    };
    // SAFETY: official libxcb takes ownership of the new socket and
    // consumes the credentials synchronously during setup.
    let raw = unsafe { (table.connect)(fd.into_raw_fd(), &mut auth) };
    data.fill(0);
    if raw.is_null() {
        return Err(LOST);
    }
    if unsafe { (table.error)(raw) } != 0 {
        unsafe { (table.disconnect)(raw) };
        return Err(LOST);
    }
    let c = unsafe { XCBConnection::from_raw_xcb_connection(raw, true) }.map_err(|_| LOST)?;
    let c = Arc::new(c);
    // Prime both caches on the application thread. The first poll or
    // teardown request must not trigger synchronous extension discovery.
    unsafe {
        (table.prefetch)(raw, table.present_id as P);
    }
    let names = [
        present::X11_EXTENSION_NAME,
        dri3::X11_EXTENSION_NAME,
        sync::X11_EXTENSION_NAME,
    ];
    for name in names {
        c.prefetch_extension_information(name).map_err(|_| LOST)?;
    }
    roundtrip(&c, TIMEOUT)?;
    for name in names {
        c.extension_information(name).map_err(|_| LOST)?;
    }
    Ok(c)
}
pub(super) unsafe fn from_display(display: P) -> Result<Arc<XCBConnection>> {
    if display.is_null() {
        return Err(LOST);
    }
    let x = xlib()?;
    let raw = unsafe {
        (x.lock)(display);
        (x.flush)(display);
        let raw = (x.connection)(display);
        (x.unlock)(display);
        raw
    };
    unsafe { borrow(raw) }
}

// A private reply cookie. xcb_poll_for_reply64 only dequeues this request.
// Dropping the token discards its reply or error, even on an early exit.
pub(super) struct Reply {
    connection: Arc<XCBConnection>,
    api: &'static Api,
    sequence: Option<u64>,
    start: Instant,
}
impl Reply {
    pub fn new(connection: &Arc<XCBConnection>, sequence: u64) -> Result<Self> {
        Ok(Self {
            connection: connection.clone(),
            api: api()?,
            sequence: Some(sequence),
            start: Instant::now(),
        })
    }
    pub fn poll(&mut self) -> Result<Option<[u8; 32]>> {
        let raw = self.connection.get_raw_xcb_connection();
        let mut reply = std::ptr::null_mut();
        let mut error = std::ptr::null_mut();
        let seq = self.sequence.ok_or(LOST)?;
        let found = unsafe { (self.api.reply)(raw, seq, &mut reply, &mut error) };
        if found == 0 {
            if self.connection.has_error().is_some()
                || self.start.elapsed() >= Duration::from_secs(2)
            {
                return Err(LOST);
            }
            return Ok(None);
        }
        self.sequence = None;
        // SAFETY: libxcb returns either a malloc'd response (minimum 32
        // bytes), a malloc'd error, or two nulls for a checked void request.
        unsafe {
            if !error.is_null() || found != 1 {
                libc::free(error);
                libc::free(reply);
                return Err(LOST);
            }
            let mut header = [0; 32];
            if !reply.is_null() {
                header = reply.cast::<[u8; 32]>().read();
                libc::free(reply);
            }
            Ok(Some(header))
        }
    }
}
impl Drop for Reply {
    fn drop(&mut self) {
        if let Some(sequence) = self.sequence.take() {
            unsafe {
                (self.api.discard)(self.connection.get_raw_xcb_connection(), sequence);
            }
        }
    }
}

// A reply after a checked request proves libxcb already received its
// result. Only creation, capability queries and teardown may wait here.
pub(super) fn roundtrip(c: &Arc<XCBConnection>, timeout: Duration) -> Result {
    let cookie = xproto::get_input_focus(c.as_ref()).map_err(|_| LOST)?;
    let mut reply = Reply::new(c, cookie.sequence_number())?;
    std::mem::forget(cookie);
    c.flush().map_err(|_| LOST)?;
    let start = Instant::now();
    while reply.poll()?.is_none() {
        if start.elapsed() >= timeout {
            return Err(LOST);
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    Ok(())
}

pub(super) struct Signal {
    api: &'static Api,
    mapped: usize,
}
impl Signal {
    pub fn create() -> Result<(Self, OwnedFd)> {
        let api = api()?;
        let raw = unsafe { (api.allocate)() };
        if raw < 0 {
            return Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY);
        }
        // SAFETY: own the newly allocated file until the DRI3 request takes it.
        let fd = unsafe { OwnedFd::from_raw_fd(raw) };
        let address = unsafe { (api.map)(fd.as_raw_fd()) };
        if address.is_null() || address == libc::MAP_FAILED {
            return Err(LOST);
        }
        let signal = Self {
            api,
            mapped: address as usize,
        };
        signal.reset();
        Ok((signal, fd))
    }
    pub fn reset(&self) {
        unsafe { (self.api.reset)(self.mapped as P) }
    }
    #[cfg(test)]
    pub fn trigger(&self) {
        let trigger = unsafe {
            std::mem::transmute::<P, Query>(
                self.api._libraries[2].symbol(c"xshmfence_trigger").unwrap(),
            )
        };
        assert_eq!(unsafe { trigger(self.mapped as P) }, 0);
    }
    pub fn triggered(&self) -> bool {
        unsafe { (self.api.query)(self.mapped as P) > 0 }
    }
}
impl Drop for Signal {
    fn drop(&mut self) {
        unsafe {
            (self.api.unmap)(self.mapped as P);
        }
    }
}

#[cfg(test)]
pub(super) fn with_display(f: impl FnOnce(P)) {
    let api = xlib().unwrap();
    let library = &api._libraries[0];
    type Open = unsafe extern "C" fn(*const libc::c_char) -> P;
    let open = unsafe { std::mem::transmute::<P, Open>(library.symbol(c"XOpenDisplay").unwrap()) };
    let close =
        unsafe { std::mem::transmute::<P, Query>(library.symbol(c"XCloseDisplay").unwrap()) };
    let init =
        unsafe { std::mem::transmute::<P, Allocate>(library.symbol(c"XInitThreads").unwrap()) };
    assert_ne!(unsafe { init() }, 0);
    let display = unsafe { open(std::ptr::null()) };
    assert!(!display.is_null());
    f(display);
    unsafe {
        close(display);
    }
}
