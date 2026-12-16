//! GLVND vendor handshake and per-thread client state. Driver entry points
//! are returned to GLVND, never exported under application-facing GL names.
mod device;
mod dispatch;
mod entry;
mod gl;
mod image;
mod state;
mod surface;
mod sync;
#[doc(hidden)]
pub mod wayland;
const NOT_INITIALIZED: i32 = 0x3001;
const BAD_ACCESS: i32 = 0x3002;
const BAD_ALLOC: i32 = 0x3003;
const BAD_ATTRIBUTE: i32 = 0x3004;
const BAD_CONFIG: i32 = 0x3005;
const BAD_CONTEXT: i32 = 0x3006;
const BAD_MATCH: i32 = 0x3009;
const BAD_NATIVE_WINDOW: i32 = 0x300b;
const BAD_SURFACE: i32 = 0x300d;
const CONTEXT_LOST: i32 = 0x300e;
#[cfg(test)]
use g31_core as _;
use std::{
    cell::Cell,
    ffi::{CStr, c_char, c_void},
    ptr::{null, null_mut},
};
type P = *mut c_void;
type Proc = *const c_void;
type GetProc = unsafe extern "C" fn(*const c_char) -> Proc;
const SUCCESS: i32 = 0x3000;
const BAD_PARAMETER: i32 = 0x300c;
const BAD_DISPLAY: i32 = 0x3008;
const NONE: u32 = 0x3038;
const EXTENSIONS: i32 = 0x3055;
const SURFACELESS: u32 = 0x31dd;
thread_local! {static ERROR:Cell<i32>=const{Cell::new(SUCCESS)};}
fn fail<T>(err: i32, ret: T) -> T {
    ERROR.set(err);
    ret
}
extern "C" fn get_error() -> i32 {
    ERROR.replace(SUCCESS)
}
extern "C" fn release_thread() -> u32 {
    if state::copy::locked() {
        return fail(BAD_ACCESS, 0);
    }
    let pending = state::flush_current();
    state::unbind();
    if let Err(e) = pending {
        return fail(e, 0);
    }
    ERROR.set(SUCCESS);
    1
}
extern "C" fn query_string(dpy: P, name: i32) -> *const c_char {
    if !dpy.is_null() {
        return entry::query(dpy, name);
    }
    if name == EXTENSIONS {
        c"EGL_EXT_client_extensions EGL_EXT_platform_base EGL_KHR_platform_gbm EGL_MESA_platform_surfaceless EGL_EXT_device_query EGL_EXT_device_enumeration EGL_EXT_platform_device EGL_KHR_platform_wayland EGL_EXT_platform_wayland".as_ptr()
    } else {
        fail(BAD_DISPLAY, null())
    }
}
extern "C" fn get_vendor_string(name: i32) -> *const c_char {
    if name == 0 {
        c"EGL_MESA_platform_surfaceless EGL_KHR_platform_gbm EGL_EXT_platform_device EGL_KHR_platform_wayland EGL_EXT_platform_wayland".as_ptr()
    } else {
        null()
    }
}
extern "C" fn find_platform(native: P) -> u32 {
    if let Ok(api) = state::api()
        && (surface::registry(api).device_generation)(native) != 0
    {
        state::GBM
    } else {
        NONE
    }
}
extern "C" fn supports_api(api: u32) -> u32 {
    // GLVND must be able to route the client API family before selecting
    // configs. Version bits remain subject to per-config qualification.
    u32::from(matches!(api, 0x30a0 | 0x30a2))
}
extern "C" fn platform_display(platform: u32, native: P, attrs: *const isize) -> P {
    entry::platform(platform, native, attrs)
}
unsafe extern "C" fn get_proc(name: *const c_char) -> Proc {
    if name.is_null() {
        return null();
    }
    // SAFETY: GLVND supplies NUL-terminated names valid for this query.
    let name = unsafe { CStr::from_ptr(name) };
    match name.to_bytes() {
        b"eglGetError" => get_error as Proc,
        b"eglQueryString" => query_string as Proc,
        b"eglReleaseThread" => release_thread as Proc,
        bytes => {
            let p = sync::proc(bytes);
            if !p.is_null() {
                return p;
            }
            let p = device::proc(bytes);
            if !p.is_null() {
                return p;
            }
            let p = image::proc(bytes);
            if p.is_null() { entry::proc(name) } else { p }
        }
    }
}
#[repr(C)]
pub struct Imports {
    display: extern "C" fn(u32, P, *const isize) -> P,
    supports: extern "C" fn(u32) -> u32,
    vendor_string: extern "C" fn(i32) -> *const c_char,
    get_proc: GetProc,
    get_dispatch: GetProc,
    set_dispatch_index: unsafe extern "C" fn(*const c_char, i32),
    patch: [Proc; 4],
    find_platform: extern "C" fn(P) -> u32,
}
fn imports() -> Imports {
    Imports {
        display: platform_display,
        supports: supports_api,
        vendor_string: get_vendor_string,
        get_proc,
        get_dispatch: dispatch::address,
        set_dispatch_index: dispatch::index,
        patch: [null(); 4],
        find_platform,
    }
}

/// # Safety
/// GLVND owns the version 0.2 exports and vendor. The imports argument is
/// writable storage for the 11 pointer fields in libeglabi.h.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __egl_Main(
    version: u32,
    exports: Proc,
    vendor: P,
    out: *mut Imports,
) -> u32 {
    if version != 2
        || exports.is_null()
        || vendor.is_null()
        || out.is_null()
        || state::api().is_err()
        // SAFETY: version and non-null checks above establish GLVND exports layout.
        || !unsafe {dispatch::install(exports)}
    {
        return 0;
    }
    // SAFETY: validated version exactly matches the supplied output layout.
    unsafe { out.write(imports()) };
    1
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn negotiating_a_different_abi_cannot_mutate_the_table() {
        assert_eq!(size_of::<Imports>(), 88);
        let mut table = imports();
        let opaque = std::ptr::dangling_mut::<u8>().cast();
        // SAFETY: failing version check must not dereference any input.
        assert_eq!(unsafe { __egl_Main(1, opaque, opaque, &mut table) }, 0);
        assert_eq!((table.find_platform)(opaque), NONE);
        for name in [null(), c"eglMakeCurrent_invalid".as_ptr()] {
            // SAFETY: query accepts null and a static string.
            assert!(unsafe { (table.get_proc)(name) }.is_null());
        }
    }
    #[test]
    fn thread_errors_are_isolated_and_consumed_once() {
        let opaque = std::ptr::dangling_mut::<u8>().cast();
        assert!(platform_display(SURFACELESS, opaque, null()).is_null());
        std::thread::spawn(|| {
            assert_eq!(get_error(), SUCCESS);
            assert!(query_string(null_mut(), 0).is_null());
            assert_eq!(get_error(), BAD_DISPLAY);
        })
        .join()
        .unwrap();
        assert_eq!(get_error(), BAD_PARAMETER);
        assert_eq!(get_error(), SUCCESS);
    }
}
