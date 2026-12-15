//! Borrow the application's XCB connection without changing its event queue
//! owner. Xlib and DRI3 are loaded only when an actual X display is supplied.
use super::{P, config::Config};
use g31_abi as abi;
use std::{
    collections::HashMap,
    ffi::{CStr, CString, c_char, c_ulong},
    os::fd::AsRawFd,
    ptr::{null, null_mut},
    sync::{Arc, Mutex, MutexGuard, OnceLock, Weak},
};
use x11rb::{
    connection::Connection,
    protocol::{dri3, glx, present, sync},
    xcb_ffi::{XCBConnection, load_libxcb},
};

#[repr(C)]
#[derive(Default)]
pub struct Visual {
    pub visual: P,
    pub visualid: c_ulong,
    pub screen: i32,
    pub depth: i32,
    pub class: i32,
    pub red: c_ulong,
    pub green: c_ulong,
    pub blue: c_ulong,
    pub colormap_size: i32,
    pub bits_per_rgb: i32,
}

#[repr(C)]
struct Codes {
    extension: i32,
    opcode: i32,
    event: i32,
    error: i32,
}
type OnClose = unsafe extern "C" fn(P, *mut Codes) -> i32;
type SetClose = unsafe extern "C" fn(P, i32, Option<OnClose>) -> Option<OnClose>;

pub struct Library(usize);
impl Library {
    pub fn load(name: &CStr) -> Option<Self> {
        // SAFETY: only fixed platform SONAMEs, NUL terminated.
        let p = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        (!p.is_null()).then_some(Self(p as usize))
    }
    pub fn lookup(&self, name: &CStr) -> Option<P> {
        // SAFETY: the library handle owns a live reference for all lookups.
        let p = unsafe { libc::dlsym(self.0 as P, name.as_ptr()) };
        (!p.is_null()).then_some(p)
    }
}
impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: the handle is released on a partial load failure.
        if self.0 != 0 {
            unsafe {
                libc::dlclose(self.0 as P);
            }
        }
    }
}

struct Xlib {
    connection: unsafe extern "C" fn(P) -> P,
    visuals: unsafe extern "C" fn(P, libc::c_long, *mut Visual, *mut i32) -> *mut Visual,
    add: unsafe extern "C" fn(P) -> *mut Codes,
    set_close: SetClose,
    lock: unsafe extern "C" fn(P),
    unlock: unsafe extern "C" fn(P),
    _xlib: Library,
    _xcb: Library,
}

impl Xlib {
    fn load() -> Option<Self> {
        load_libxcb().ok()?;
        let x = Library::load(c"libX11.so.6")?;
        let bridge = Library::load(c"libX11-xcb.so.1")?;
        // SAFETY: symbols use the Xlib, Xlib-xcb and Xlibint C signatures.
        // Library references are retained for the lifetime of all callbacks.
        unsafe {
            Some(Self {
                connection: std::mem::transmute::<P, unsafe extern "C" fn(P) -> P>(
                    bridge.lookup(c"XGetXCBConnection")?,
                ),
                visuals: std::mem::transmute::<
                    P,
                    unsafe extern "C" fn(P, libc::c_long, *mut Visual, *mut i32) -> *mut Visual,
                >(x.lookup(c"XGetVisualInfo")?),
                add: std::mem::transmute::<P, unsafe extern "C" fn(P) -> *mut Codes>(
                    x.lookup(c"XAddExtension")?,
                ),
                set_close: std::mem::transmute::<P, SetClose>(x.lookup(c"XESetCloseDisplay")?),
                lock: std::mem::transmute::<P, unsafe extern "C" fn(P)>(x.lookup(c"XLockDisplay")?),
                unlock: std::mem::transmute::<P, unsafe extern "C" fn(P)>(
                    x.lookup(c"XUnlockDisplay")?,
                ),
                _xlib: x,
                _xcb: bridge,
            })
        }
    }
}

static XLIB: OnceLock<Option<Xlib>> = OnceLock::new();

pub fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

pub struct Render {
    pub api: &'static abi::Api,
    pub handle: abi::Handle,
}
// SAFETY: the pinned core handle contains a thread-safe G31 Device, freed
// only after all contexts and drawables retain no further screen references.
unsafe impl Send for Render {}
unsafe impl Sync for Render {}
impl Drop for Render {
    fn drop(&mut self) {
        // SAFETY: one owned handle created by the same table.
        unsafe {
            (self.api.close)(self.handle);
        }
    }
}

pub struct Screen {
    pub index: i32,
    pub root: u32,
    pub configs: Vec<Config>,
    pub render: Option<Render>,
    strings: [CString; 4],
}

const VENDOR_NAMES: u32 = 0x20f6;
fn query(c: &XCBConnection, index: u32, name: u32) -> Option<CString> {
    let mut s = glx::query_server_string(c, index, name)
        .ok()?
        .reply()
        .ok()?
        .string;
    while s.last() == Some(&0) {
        s.pop();
    }
    CString::new(s).ok()
}

fn token(list: &CStr, wanted: &[u8]) -> bool {
    list.to_bytes()
        .split(|b| b.is_ascii_whitespace())
        .any(|t| t == wanted)
}

fn open_render(c: &XCBConnection, root: u32) -> Option<Render> {
    let api = abi::core(super::REQUIRED)?;
    let dri = dri3::query_version(c, 1, 2).ok()?.reply().ok()?;
    let present = present::query_version(c, 1, 2).ok()?.reply().ok()?;
    let sync = sync::initialize(c, 3, 1).ok()?.reply().ok()?;
    if (dri.major_version, dri.minor_version) < (1, 2)
        || present.major_version < 1
        || (sync.major_version, sync.minor_version) < (3, 1)
    {
        return None;
    }
    let reply = dri3::open(c, root, 0).ok()?.reply().ok()?;
    if reply.nfd != 1 {
        return None;
    }
    // SAFETY: open validates the server's borrowed render file as a G31
    // Panfrost node. Its own reference survives the DRI3 reply.
    let handle = unsafe { (api.open)(reply.device_fd.as_raw_fd()) };
    if handle.is_null() {
        return None;
    }
    Some(Render { api, handle })
}

impl Screen {
    pub fn supports(&self, extension: &[u8]) -> bool {
        self.render.is_some() && super::context::diagnostic() && token(&self.strings[2], extension)
    }
    fn query(c: &XCBConnection, index: i32) -> Option<Self> {
        let root = c.setup().roots.get(usize::try_from(index).ok()?)?.root;
        let s = index as u32;
        let version = glx::query_version(c, 1, 4).ok()?.reply().ok()?;
        if version.major_version != 1 || version.minor_version < 3 {
            return None;
        }
        let vendor = query(c, s, 1)?;
        let protocol = query(c, s, 2)?;
        let extensions = query(c, s, 3)?;
        let names = if token(&extensions, b"GLX_EXT_libglvnd") {
            query(c, s, VENDOR_NAMES).unwrap_or_default()
        } else {
            CString::default()
        };
        let reply = glx::get_fb_configs(c, s).ok()?.reply().ok()?;
        let configs = Config::decode(
            index,
            reply.num_fb_configs,
            reply.num_properties,
            &reply.property_list,
        )?;
        let render = if token(&names, b"g31") {
            open_render(c, root)
        } else {
            None
        };
        Some(Self {
            index,
            root,
            configs,
            render,
            strings: [vendor, protocol, extensions, names],
        })
    }
    pub fn string(&self, which: i32) -> *const c_char {
        let index = match which {
            1..=3 => (which - 1) as usize,
            0x20f6 => 3,
            _ => return null(),
        };
        self.strings[index].as_ptr()
    }
}

type NativeWindows = HashMap<(u32, u32), Weak<Mutex<super::drawable::Drawable>>>;
pub struct Client {
    pub contexts: Mutex<HashMap<usize, Arc<super::context::Context>>>,
    pub drawables: Mutex<HashMap<u32, Arc<Mutex<super::drawable::Drawable>>>>,
    pub natives: Mutex<NativeWindows>,
    pub subscriptions: super::events::Subscriptions,
    pub conn: XCBConnection,
    _extension: i32,
    screens: Mutex<HashMap<i32, Arc<Screen>>>,
}
impl Client {
    #[cfg(test)]
    pub fn fixture(conn: XCBConnection) -> Arc<Self> {
        Arc::new(Self {
            conn,
            _extension: 0,
            screens: Default::default(),
            drawables: Default::default(),
            natives: Default::default(),
            subscriptions: Default::default(),
            contexts: Default::default(),
        })
    }
    pub fn screen(&self, index: i32) -> Option<Arc<Screen>> {
        if let Some(screen) = lock(&self.screens).get(&index) {
            return Some(screen.clone());
        }
        let screen = Arc::new(Screen::query(&self.conn, index)?);
        let mut map = lock(&self.screens);
        map.try_reserve(1).ok()?;
        Some(map.entry(index).or_insert(screen).clone())
    }

    pub fn config(&self, p: P) -> Option<(Arc<Screen>, usize)> {
        if p.is_null() {
            return None;
        }
        let screens = lock(&self.screens);
        screens.values().find_map(|s| {
            s.configs
                .iter()
                .position(|c| c.key() == p)
                .map(|i| (s.clone(), i))
        })
    }
}

static CLIENTS: Mutex<Vec<(usize, Arc<Client>)>> = Mutex::new(Vec::new());

unsafe extern "C" fn closed(dpy: P, _: *mut Codes) -> i32 {
    let client = {
        let mut clients = lock(&CLIENTS);
        clients
            .iter()
            .position(|(key, _)| *key == dpy as usize)
            .map(|i| clients.swap_remove(i).1)
    };
    if let Some(c) = client.as_ref() {
        // TLS may still own a drawable. Unregister its XGE queue while
        // Xlib's borrowed connection is valid, even if no GLVND mapping exists.
        c.subscriptions.shutdown(&c.conn);
    }
    if let (Some(c), Some(remove)) = (client, super::REMOVE_CONFIG.get()) {
        for screen in lock(&c.screens).values() {
            for config in &screen.configs {
                // SAFETY: config addresses must remain stable until the
                // GLVND map no longer keeps their vendor association.
                unsafe { remove(dpy, config.key()) }
            }
        }
    }
    0
}

// Xlib must never retain pointers into an unloaded vendor DSO.
#[cfg(all(target_os = "linux", not(test)))]
#[used]
#[unsafe(link_section = ".fini_array")]
static FINISH: extern "C" fn() = finish;
#[cfg(all(target_os = "linux", not(test)))]
extern "C" fn finish() {
    if let Some(Some(x)) = XLIB.get() {
        let clients = std::mem::take(&mut *lock(&CLIENTS));
        for (key, client) in clients {
            client.subscriptions.shutdown(&client.conn);
            // SAFETY: closed() removes dead X displays, and GLVND keeps
            // this module alive during its last active calls.
            unsafe {
                (x.set_close)(key as P, client._extension, None);
            }
        }
    }
    super::handles::shutdown();
}

pub fn client(dpy: P) -> Option<Arc<Client>> {
    if dpy.is_null() {
        return None;
    }
    if let Some((_, c)) = lock(&CLIENTS).iter().find(|(id, _)| *id == dpy as usize) {
        return Some(c.clone());
    }
    let x = XLIB.get_or_init(Xlib::load).as_ref()?;
    // SAFETY: GLVND borrows a live Xlib Display for the entire call. XCB
    // borrows its transport, leaving disconnect and normal events to Xlib.
    unsafe {
        (x.lock)(dpy);
        let result = (|| {
            let mut clients = lock(&CLIENTS);
            if let Some((_, c)) = clients.iter().find(|(id, _)| *id == dpy as usize) {
                return Some(c.clone());
            }
            clients.try_reserve(1).ok()?;
            let raw = (x.connection)(dpy);
            if raw.is_null() {
                return None;
            }
            let conn = XCBConnection::from_raw_xcb_connection(raw, false).ok()?;
            let extension = (x.add)(dpy).as_ref()?.extension;
            (x.set_close)(dpy, extension, Some(closed));
            let client = Arc::new(Client {
                contexts: Mutex::default(),
                drawables: Mutex::default(),
                natives: Mutex::default(),
                subscriptions: Default::default(),
                conn,
                _extension: extension,
                screens: Mutex::default(),
            });
            clients.push((dpy as usize, client.clone()));
            Some(client)
        })();
        (x.unlock)(dpy);
        result
    }
}

/// Return Xlib-owned storage, so callers can release it with XFree.
pub fn visual(dpy: P, screen: i32, id: u32) -> *mut Visual {
    if id == 0 || dpy.is_null() {
        return null_mut();
    }
    let Some(x) = XLIB.get_or_init(Xlib::load) else {
        return null_mut();
    };
    let mut template = Visual {
        screen,
        visualid: id.into(),
        ..Default::default()
    };
    let mut n = 0;
    // SAFETY: the VisualIDMask | VisualScreenMask mask reads only those two fields.
    unsafe { (x.visuals)(dpy, 3, &mut template, &mut n) }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn vendor_token_is_not_a_substring() {
        assert!(token(c"mesa  g31\tother", b"g31"));
        assert!(!token(c"g31other mesa", b"g31"));
        assert_eq!(size_of::<Visual>(), 64);
    }
}
