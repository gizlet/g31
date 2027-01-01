//! GLX vendor ABI 1.0. A real X screen must pass DRI3 and Present discovery
//! before this vendor can claim it. No process-global default X display.
mod config;
mod context;
mod drawable;
mod events;
mod handles;
mod present;
mod x11;
#[cfg(test)]
use g31_core as _;
use std::{
    ffi::{CStr, c_char, c_void},
    ptr::null,
    sync::OnceLock,
};
type P = *mut c_void;
type Proc = *const c_void;
type GetProc = unsafe extern "C" fn(*const u8) -> Proc;
const REQUIRED: u64 = g31_abi::LINEAR
    | g31_abi::PRIME
    | g31_abi::CLEAR_RGBA8
    | g31_abi::SHADER_OBJECTS
    | g31_abi::CONDITIONAL_BIND
    | g31_abi::LINEAR_DRAWS
    | g31_abi::RASTER
    | g31_abi::FRAMEBUFFER
    | g31_abi::SURFACE_DEPTH
    | g31_abi::LEGACY_STATE
    | g31_abi::GL_COMPUTE
    | g31_abi::GL_PIXEL_TRANSFER
    | g31_abi::GL_FRAME_BLIT;
type RemoveConfig = unsafe extern "C" fn(P, P);
static REMOVE_CONFIG: OnceLock<RemoveConfig> = OnceLock::new();
#[repr(C)]
struct ExportsPrefix {
    before: [Proc; 8],
    remove_config: Option<RemoveConfig>,
}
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
    let name = g31_abi::commands::plain(unsafe { CStr::from_ptr(name.cast()) });
    let bytes = name.to_bytes();
    if bytes == b"glXGetClientString" {
        return client_string as Proc;
    }
    if let Some(copy) = context::texture_copy::lookup(bytes, || g31_abi::core(REQUIRED)) {
        return copy;
    }
    for lookup in [config::proc, drawable::proc, context::proc] {
        let p = lookup(bytes);
        if !p.is_null() {
            return p;
        }
    }
    if bytes.starts_with(b"gl")
        && !bytes.starts_with(b"glX")
        && let Some(api) = g31_abi::core(REQUIRED)
    {
        // SAFETY: versioned core returns a resident GL table. The name
        // remains NUL terminated for the duration of the lookup.
        if let Some(gl) = unsafe { (api.gl)().as_ref() } {
            let p = context::wrap_query(bytes, unsafe { (gl.get_proc)(name.as_ptr()) });
            // SAFETY: the negotiated resident API supplied this GL symbol.
            return unsafe {
                g31_abi::occlusion::wrap(bytes, p, || Some(api), context::query_result)
            };
        }
    }
    null()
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
        || g31_abi::core(REQUIRED).is_none()
    {
        return 0;
    }
    // SAFETY: GLVND 1.0 supplies a complete exports table. Its FBConfig
    // mapping is process-wide, independent of the display-side GLX map.
    if let Some(remove) = unsafe { (*exports.cast::<ExportsPrefix>()).remove_config } {
        let _ = REMOVE_CONFIG.set(remove);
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
    #[cfg(target_os = "linux")]
    #[test]
    fn vendor_resolves_draw_workloads_before_any_display_is_opened() {
        let mut calls = std::collections::BTreeSet::new();
        for prefix in [
            include_str!("../../egl/tests/feedback.c"),
            include_str!("../../egl/tests/primitives.c"),
            include_str!("../../egl/tests/polygon.c"),
            include_str!("../../egl/tests/geometry.c"),
            include_str!("../../egl/tests/tessellation.c"),
            include_str!("../../egl/tests/blocks.c"),
        ]
        .into_iter()
        .flat_map(|src| src.split('('))
        {
            let name = prefix
                .trim_end()
                .rsplit(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .next()
                .unwrap();
            if name.starts_with("gl") && name.as_bytes().get(2).is_some_and(u8::is_ascii_uppercase)
            {
                calls.insert(name);
            }
        }
        for name in [
            "glBeginTransformFeedback",
            "glGetQueryObjectuiv",
            "glProvokingVertex",
            "glPointSize",
            "glLineWidth",
            "glFinish",
        ] {
            assert!(calls.contains(name));
        }
        for name in calls {
            let symbol = std::ffi::CString::new(name).unwrap();
            // SAFETY: lookup borrows the NUL-terminated name only here.
            assert!(
                !unsafe { get_proc(symbol.as_ptr().cast()) }.is_null(),
                "missing vendor entry {name}"
            );
        }
    }
    #[test]
    fn absent_timers_do_not_gain_vendor_wrappers() {
        for name in [c"glBeginQuery", c"glEndQuery", c"glQueryCounter"] {
            assert!(context::wrap_query(name.to_bytes(), null()).is_null());
        }
    }
    #[cfg(target_os = "linux")]
    #[test]
    fn vendor_wraps_marker_issuance_and_query_results() {
        let core = g31_abi::core(REQUIRED).unwrap();
        // SAFETY: the required ABI advertises its resident GL table.
        let gl = unsafe { (core.gl)().as_ref() }.unwrap();
        for (name, wrap) in [
            (c"glBeginQuery", true),
            (c"glEndQuery", true),
            (c"glQueryCounter", true),
            (c"glGetInteger64v", false),
            (c"glGetQueryObjectuiv", true),
            (c"glGetQueryObjectiv", true),
            (c"glGetQueryObjectui64v", true),
            (c"glGetQueryObjecti64v", true),
        ] {
            // SAFETY: each NUL-terminated name is static.
            let raw = unsafe { (gl.get_proc)(name.as_ptr()) };
            let vendor = unsafe { get_proc(name.as_ptr().cast()) };
            assert!(!raw.is_null() && !vendor.is_null());
            assert_eq!(raw != vendor, wrap);
        }
    }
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
