//! GLVND vendor handshake and per-thread client state. Driver entry points
//! are returned to GLVND, never exported under application-facing GL names.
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
    ERROR.set(SUCCESS);
    1
}
extern "C" fn query_string(dpy: P, name: i32) -> *const c_char {
    if !dpy.is_null() {
        return fail(BAD_DISPLAY, null());
    }
    if name == EXTENSIONS {
        c"EGL_EXT_client_extensions".as_ptr()
    } else {
        fail(BAD_DISPLAY, null())
    }
}
extern "C" fn get_vendor_string(name: i32) -> *const c_char {
    if name == 0 { c"".as_ptr() } else { null() }
}
extern "C" fn find_platform(_: P) -> u32 {
    NONE
}
extern "C" fn supports_api(_: u32) -> u32 {
    // Do not enable GLVND dispatch to incomplete client APIs.
    0
}
extern "C" fn platform_display(platform: u32, native: P, _attrs: *const isize) -> P {
    if platform == SURFACELESS && !native.is_null() {
        return fail(BAD_PARAMETER, null_mut());
    }
    // A vendor refusing an unrecognized native handle must never dereference it.
    null_mut()
}
unsafe extern "C" fn get_proc(name: *const c_char) -> Proc {
    if name.is_null() {
        return null();
    }
    // SAFETY: GLVND supplies NUL-terminated names valid for this query.
    match unsafe { CStr::from_ptr(name) }.to_bytes() {
        b"eglGetError" => get_error as Proc,
        b"eglQueryString" => query_string as Proc,
        b"eglReleaseThread" => release_thread as Proc,
        _ => null(),
    }
}
// No vendor-specific EGL extension dispatchers until their implementations exist.
extern "C" fn dispatch(_: *const c_char) -> Proc {
    null()
}
extern "C" fn set_dispatch_index(_: *const c_char, _: i32) {}
#[repr(C)]
pub struct Imports {
    display: extern "C" fn(u32, P, *const isize) -> P,
    supports: extern "C" fn(u32) -> u32,
    vendor_string: extern "C" fn(i32) -> *const c_char,
    get_proc: GetProc,
    get_dispatch: GetProc,
    set_dispatch_index: extern "C" fn(*const c_char, i32),
    patch: [Proc; 4],
    find_platform: extern "C" fn(P) -> u32,
}
fn imports() -> Imports {
    Imports {
        display: platform_display,
        supports: supports_api,
        vendor_string: get_vendor_string,
        get_proc,
        get_dispatch: dispatch,
        set_dispatch_index,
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
        || g31_abi::core(g31_abi::LINEAR | g31_abi::CLEAR_RGBA8).is_none()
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
