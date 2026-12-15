//! GLX vendor ABI 1.0. A real X screen must pass DRI3 and Present discovery
//! before this vendor can claim it. No process-global default X display.
mod config;
mod context;
mod drawable;
mod present;
mod x11;
#[cfg(test)]
use g31_core as _;
use std::{
    ffi::{CStr, c_char, c_void},
    ptr::null,
};
type P = *mut c_void;
type Proc = *const c_void;
type GetProc = unsafe extern "C" fn(*const u8) -> Proc;
#[repr(C)]
pub struct Imports {
    screen_supported: extern "C" fn(P, i32) -> i32,
    get_proc: GetProc,
    get_dispatch: GetProc,
    set_dispatch_index: extern "C" fn(*const u8, i32),
    notify_error: Proc,
    patch: [Proc; 4],
}

extern "C" fn screen_supported(d: P, screen: i32) -> i32 {
    i32::from(
        screen >= 0
            && x11::client(d)
                .and_then(|c| c.screen(screen))
                .is_some_and(|s| s.root != 0 && s.render.is_some()),
    )
}
extern "C" fn client_string(_: P, name: i32) -> *const c_char {
    match name {
        1 => c"G31".as_ptr(),
        2 => c"1.4 G31 development".as_ptr(),
        3 => c"".as_ptr(),
        _ => null(),
    }
}
unsafe extern "C" fn get_proc(name: *const u8) -> Proc {
    if name.is_null() {
        return null();
    }
    // SAFETY: GLVND provides a borrowed NUL-terminated GLubyte string.
    match unsafe { CStr::from_ptr(name.cast()) }.to_bytes() {
        b"glXGetClientString" => client_string as Proc,
        name => {
            let p = config::proc(name);
            if !p.is_null() {
                return p;
            }
            let p = drawable::proc(name);
            if p.is_null() { context::proc(name) } else { p }
        }
    }
}
extern "C" fn dispatch(_: *const u8) -> Proc {
    null()
}
extern "C" fn set_dispatch_index(_: *const u8, _: i32) {}

/// # Safety
/// GLVND supplies borrowed exports and vendor and exclusively writable imports.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __glx_Main(
    version: u32,
    exports: Proc,
    vendor: P,
    out: *mut Imports,
) -> i32 {
    if version != 1 << 16
        || exports.is_null()
        || vendor.is_null()
        || out.is_null()
        || g31_abi::core(g31_abi::PRIME).is_none()
    {
        return 0;
    }
    // SAFETY: only write the full 1.0 structure after all handshakes succeed.
    unsafe {
        out.write(Imports {
            screen_supported,
            get_proc,
            get_dispatch: dispatch,
            set_dispatch_index,
            notify_error: null(),
            patch: [null(); 4],
        })
    };
    1
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn screen_and_client_queries_are_separate() {
        assert_eq!(size_of::<Imports>(), 72);
        let d = std::ptr::null_mut();
        assert_eq!(screen_supported(d, -1), 0);
        assert!(client_string(d, 0).is_null());
        // SAFETY: static vendor string and static lookup names.
        unsafe {
            assert_eq!(CStr::from_ptr(client_string(d, 1)), c"G31");
            assert!(!get_proc(c"glXGetClientString".as_ptr().cast()).is_null());
            assert!(get_proc(c"glXBindTexImageEXT".as_ptr().cast()).is_null());
            assert_eq!(__glx_Main(2, d, d, d.cast()), 0);
        }
    }
}
