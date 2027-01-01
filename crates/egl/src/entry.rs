//! Common EGL dispatch. EGLint and EGLAttrib lists must be read at their
//! original widths. Never reinterpret an EXT list as an EGL 1.5 list.
use super::state::{self as st, display, lock};
use super::*;
use g31_abi::{CONTEXT_DEBUG, CONTEXT_NO_ERROR, CONTEXT_RESETS, CONTEXT_ROBUST};
use std::{
    ffi::CStr,
    sync::{Arc, Mutex},
};
type Bool = u32;
const WIDTH: i32 = 0x3057;
const NO_RESETS: i32 = 0x31be;
const HEIGHT: i32 = 0x3056;
const CONFIG_ID: i32 = 0x3028;
const RENDERABLE: i32 = 0x3040;
const SURFACE_TYPE: i32 = 0x3033;
const WINDOW: i32 = 4;
const PBUFFER: i32 = 1;
const NATIVE_VISUAL: i32 = 0x302e;

pub(super) fn accept<T: Default>(result: st::Result<T>) -> T {
    result.unwrap_or_else(|e| fail(e, T::default()))
}
fn check(result: st::Result<()>) -> Bool {
    accept(result.map(|_| 1))
}
fn integer(result: st::Result<i32>, out: *mut i32) -> Bool {
    check(result.and_then(|value| {
        if out.is_null() {
            return Err(BAD_PARAMETER);
        }
        // SAFETY: non-null EGL output parameter is writable for one EGLint.
        unsafe { out.write(value) }
        Ok(())
    }))
}

/// # Safety
/// Caller supplies a terminated EGL attribute list or null.
pub(super) unsafe fn attrs<T: Copy + TryInto<i32>>(
    p: *const T,
    mut visit: impl FnMut(i32, i32) -> st::Result<()>,
) -> st::Result<()> {
    if p.is_null() {
        return Ok(());
    }
    for i in 0..128 {
        // SAFETY: EGL callers provide key/value pairs up to EGL_NONE.
        let k = unsafe { p.add(2 * i).read() }
            .try_into()
            .map_err(|_| BAD_ATTRIBUTE)?;
        if k == NONE as i32 {
            return Ok(());
        }
        let v = unsafe { p.add(2 * i + 1).read() }
            .try_into()
            .map_err(|_| BAD_ATTRIBUTE)?;
        visit(k, v)?
    }
    Err(BAD_ATTRIBUTE)
}
pub(super) fn platform<T: Copy + TryInto<i32>>(kind: u32, native: P, p: *const T) -> P {
    // SAFETY: the core and EXT entry points select the caller's exact integer type.
    accept(
        unsafe { attrs(p, |_, _| Err(BAD_ATTRIBUTE)) }.and_then(|_| st::get_display(kind, native)),
    )
}
unsafe extern "C" fn platform_ext(kind: u32, native: P, p: *const i32) -> P {
    platform(kind, native, p)
}
extern "C" fn terminate(d: P) -> Bool {
    check(display(d, |s| {
        s.terminate();
        Ok(())
    }))
}
unsafe extern "C" fn initialize(d: P, major: *mut i32, minor: *mut i32) -> Bool {
    check(display(d, |s| {
        s.initialize()?;
        // No EGL version upgrade until the complete protocol is qualified.
        // SAFETY: version outputs are independently optional EGLint pointers.
        unsafe {
            if !major.is_null() {
                major.write(1)
            }
            if !minor.is_null() {
                minor.write(0)
            }
        }
        Ok(())
    }))
}
pub(super) fn query(d: P, name: i32) -> *const c_char {
    accept(display(d, |s| {
        s.ready()?;
        Ok(match name {
            0x3053 => c"G31".as_ptr(),
            0x3054 => c"1.0 G31 development".as_ptr(),
            EXTENSIONS if s.diagnostic=>c"EGL_KHR_create_context EGL_KHR_no_config_context EGL_KHR_surfaceless_context EGL_KHR_image_base EGL_EXT_image_dma_buf_import EGL_EXT_image_dma_buf_import_modifiers EGL_MESA_image_dma_buf_export EGL_KHR_fence_sync EGL_ANDROID_native_fence_sync EGL_KHR_wait_sync EGL_EXT_create_context_robustness EGL_KHR_create_context_no_error EGL_KHR_get_all_proc_addresses".as_ptr(),
            0x308d if s.diagnostic=>c"OpenGL OpenGL_ES".as_ptr(),
            EXTENSIONS | 0x308d => c"".as_ptr(),
            _ => return Err(BAD_PARAMETER),
        })
    }))
}

fn attr(config: st::Config, on_window: bool, diagnostic: bool, k: i32) -> st::Result<i32> {
    let fmt = config.format;
    let alpha = fmt == st::AR24;
    Ok(match k {
        CONFIG_ID => config.id,
        RENDERABLE if diagnostic => 4 | 8 | 64,
        0x3027 if diagnostic => 0x3051,
        0x3025 if config.depth_stencil => 24,
        0x3026 if config.depth_stencil => 8,
        NATIVE_VISUAL => fmt as i32,
        SURFACE_TYPE => PBUFFER | if on_window { WINDOW } else { 0 },
        0x3020 => {
            if alpha {
                32
            } else {
                24
            }
        }
        0x3021 => {
            if alpha {
                8
            } else {
                0
            }
        }
        0x3022..=0x3024 => 8,
        0x3025 | 0x3026 | 0x302d | 0x3031 | 0x3032 | RENDERABLE | 0x3042 | 0x3029 | 0x3039
        | 0x303a => 0,
        0x3027 | 0x302f | 0x3034 => NONE as i32,
        0x302a | 0x302c => 16384,
        0x302b => 16384 * 16384,
        0x303b => 0,
        0x303c => 1,
        0x303f => 0x308e,
        _ => return Err(BAD_ATTRIBUTE),
    })
}
extern "C" fn config_attrib(d: P, config: P, k: i32, out: *mut i32) -> Bool {
    integer(
        display(d, |s| {
            let cfg = s.config(config)?;
            attr(cfg, s.renders_window(cfg.format), s.diagnostic, k)
        }),
        out,
    )
}
fn matches(key: i32, requested: i32, value: i32) -> bool {
    if requested == -1 {
        return true;
    }
    match key {
        SURFACE_TYPE | RENDERABLE | 0x3042 => value & requested == requested,
        0x3020..=0x3026 | 0x3031 | 0x3032 => value >= requested,
        _ => value == requested,
    }
}
unsafe extern "C" fn choose(d: P, p: *const i32, out: *mut P, n: i32, count: *mut i32) -> Bool {
    check(display(d, |s| {
        s.ready()?;
        if n < 0 || count.is_null() {
            return Err(BAD_PARAMETER);
        }
        let mut used = 0;
        for config in s.configs {
            if !s.diagnostic && config.depth_stencil {
                continue;
            }
            let mut keep = true;
            // SAFETY: an EGLint key/value list provided by the caller.
            unsafe {
                attrs(p, |k, v| {
                    keep &= matches(
                        k,
                        v,
                        attr(config, s.renders_window(config.format), s.diagnostic, k)?,
                    );
                    Ok(())
                })?;
            }
            if keep && (out.is_null() || used < n) {
                // SAFETY: used is strictly below the caller's array length.
                if !out.is_null() {
                    unsafe { out.add(used as usize).write(config.key as P) }
                }
                used += 1;
            }
        }
        // SAFETY: count is a required output checked above.
        unsafe { count.write(used) };
        Ok(())
    }))
}
unsafe extern "C" fn configs(d: P, out: *mut P, n: i32, count: *mut i32) -> Bool {
    // SAFETY: same output contract, with no filter.
    unsafe { choose(d, null(), out, n, count) }
}
unsafe extern "C" fn pbuffer(d: P, config: P, p: *const i32) -> P {
    accept(display(d, |s| {
        let cfg = s.config(config)?;
        let mut size = [0; 2];
        // SAFETY: EGL passes a 32-bit terminated attribute list.
        unsafe {
            attrs(p, |k, v| {
                let i = match k {
                    WIDTH => 0,
                    HEIGHT => 1,
                    _ => return Err(BAD_ATTRIBUTE),
                };
                size[i] = u32::try_from(v).map_err(|_| BAD_PARAMETER)?;
                Ok(())
            })?
        }
        let mut surf = surface::Surface::pbuffer(s.ready()?, size, cfg.format == st::XR24)?;
        surf.config_id = cfg.id;
        surf.depth_stencil = cfg.depth_stencil;
        s.add_surface(surf)
    }))
}
fn window<T: Copy + TryInto<i32>>(d: P, config: P, native: P, p: *const T) -> P {
    accept(display(d, |s| {
        let cfg = s.config(config)?;
        if !s.renders_window(cfg.format) || native.is_null() {
            return Err(BAD_NATIVE_WINDOW);
        }
        // SAFETY: caller selects i32 or pointer-sized elements per entry point.
        unsafe {
            attrs(p, |k, v| match (k, v) {
                (0x3086, 0x3084) => Ok(()),
                _ => Err(BAD_ATTRIBUTE),
            })?
        }
        let mut surf = if let Some(session) = &s.wayland {
            // SAFETY: only the explicit Wayland platform reaches this branch.
            unsafe {
                surface::Surface::wayland_window(session.clone(), s.ready()?, native, cfg.format)
            }?
        } else {
            surface::Surface::window(st::api()?, s.native as P, s.generation, native, cfg.format)?
        };
        surf.config_id = cfg.id;
        surf.depth_stencil = cfg.depth_stencil;
        s.add_surface(surf)
    }))
}
unsafe extern "C" fn window_ext(d: P, c: P, n: P, p: *const i32) -> P {
    window(d, c, n, p)
}
unsafe extern "C" fn window_core(d: P, c: P, n: P, p: *const isize) -> P {
    window(d, c, n, p)
}
extern "C" fn query_surface(d: P, surface: P, k: i32, out: *mut i32) -> Bool {
    integer(
        display(d, |s| {
            s.ready()?;
            let mut image = lock(s.surfaces.get(&(surface as usize)).ok_or(BAD_SURFACE)?);
            image.dimensions()?;
            match k {
                WIDTH => Ok(image.size[0] as i32),
                HEIGHT => Ok(image.size[1] as i32),
                CONFIG_ID => Ok(image.config_id),
                _ => Err(BAD_ATTRIBUTE),
            }
        }),
        out,
    )
}
extern "C" fn destroy_surface(d: P, surface: P) -> Bool {
    check(display(d, |s| {
        s.ready()?;
        s.surfaces
            .remove(&(surface as usize))
            .map(|_| ())
            .ok_or(BAD_SURFACE)
    }))
}
extern "C" fn swap(d: P, s: P) -> Bool {
    check(st::swap(d, s))
}
extern "C" fn make_current(d: P, draw: P, read: P, ctx: P) -> Bool {
    check(st::make_current(d, draw, read, ctx))
}
extern "C" fn destroy_context(d: P, ctx: P) -> Bool {
    check(display(d, |s| {
        s.ready()?;
        s.contexts
            .remove(&(ctx as usize))
            .map(|_| ())
            .ok_or(BAD_CONTEXT)
    }))
}
unsafe extern "C" fn create_context(d: P, c: P, share: P, p: *const i32) -> P {
    accept(display(d, |s| {
        s.ready()?;
        if !s.diagnostic {
            return Err(BAD_MATCH);
        }
        let config_id = if c.is_null() { 0 } else { s.config(c)?.id };
        if !share.is_null() && !s.contexts.contains_key(&(share as usize)) {
            return Err(BAD_CONTEXT);
        }
        let client = super::dispatch::client();
        let mut major = 1;
        let mut minor = 0;
        let mut profile = 0;
        let mut flags = 0;
        // Of OpenGL ES, and the ones that came with EGL 1.5.
        let mut wishes = 0;
        let mut wish = |what: u32, v: i32| {
            wishes = wishes & !what | if v != 0 { what } else { 0 };
            if matches!(v, 0 | 1) {
                Ok(())
            } else {
                Err(BAD_ATTRIBUTE)
            }
        };
        // SAFETY: caller supplies a terminated EGLint attribute array.
        unsafe {
            attrs(p, |k, v| match k {
                0x3098 => {
                    major = v;
                    Ok(())
                }
                0x30fb => {
                    minor = v;
                    Ok(())
                }
                0x30fd if client == 0x30a2 => {
                    profile = v;
                    Ok(())
                }
                0x30fc => {
                    flags = v;
                    Ok(())
                }
                0x31bd if client == 0x30a2 => wish(CONTEXT_RESETS, v.wrapping_sub(NO_RESETS)),
                0x3138 if client == 0x30a0 => wish(CONTEXT_RESETS, v.wrapping_sub(NO_RESETS)),
                0x30bf => wish(CONTEXT_ROBUST, v),
                0x31b0 => wish(CONTEXT_DEBUG, v),
                0x31b1 if client == 0x30a2 => Ok(()),
                0x31b2 => wish(CONTEXT_ROBUST, v),
                0x31b3 => wish(CONTEXT_NO_ERROR, v),
                _ => Err(BAD_ATTRIBUTE),
            })?
        }
        requested(client, major, minor, profile)?;
        let wishes = wishes | context_flags(client, major, flags)?;
        if wishes & CONTEXT_NO_ERROR != 0 && wishes & (CONTEXT_DEBUG | CONTEXT_ROBUST) != 0 {
            return Err(BAD_MATCH);
        }
        let key = st::id()?;
        s.contexts.try_reserve(1).map_err(|_| BAD_ALLOC)?;
        let context = st::Context::new(
            client,
            major,
            minor,
            config_id,
            wishes,
            s.contexts.get(&(share as usize)),
        )?;
        s.contexts.insert(key, Arc::new(Mutex::new(context)));
        Ok(key as P)
    }))
}
fn requested(client: u32, major: i32, minor: i32, profile: i32) -> st::Result<()> {
    if major <= 0 || minor < 0 {
        return Err(BAD_ATTRIBUTE);
    }
    match client {
        0x30a0 if matches!((major, minor), (2, 0) | (3, 0..=1)) && profile == 0 => Ok(()),
        0x30a2 if matches!((major, minor), (1, 0..=5) | (2, 0..=1) | (3, 0..=3)) => {
            if (major, minor) >= (3, 2) {
                if profile == 2 {
                    return Err(BAD_MATCH);
                }
                if !matches!(profile, 0 | 1) {
                    return Err(BAD_ATTRIBUTE);
                }
            }
            Ok(())
        }
        _ => Err(BAD_MATCH),
    }
}
/// The bits of EGL_CONTEXT_FLAGS_KHR. One that is not forward compatible may leave out
/// nothing.
fn context_flags(client: u32, major: i32, flags: i32) -> st::Result<u32> {
    const DEBUG: i32 = 1;
    const FORWARD_COMPATIBLE: i32 = 2;
    const ROBUST_ACCESS: i32 = 4;
    if flags & !(DEBUG | FORWARD_COMPATIBLE | ROBUST_ACCESS) != 0 {
        return Err(BAD_ATTRIBUTE);
    }
    // Forward compatibility came with OpenGL 3.0, and does not exist in ES.
    if flags & FORWARD_COMPATIBLE != 0 && (client != 0x30a2 || major < 3) {
        return Err(BAD_MATCH);
    }
    let wish = |bit, what| if flags & bit != 0 { what } else { 0 };
    Ok(wish(DEBUG, CONTEXT_DEBUG) | wish(ROBUST_ACCESS, CONTEXT_ROBUST))
}
extern "C" fn query_context(d: P, ctx: P, key: i32, out: *mut i32) -> Bool {
    integer(
        display(d, |s| {
            s.ready()?;
            let c = lock(s.contexts.get(&(ctx as usize)).ok_or(BAD_CONTEXT)?);
            match key {
                CONFIG_ID => Ok(c.config_id),
                0x3097 => Ok(c.client as i32),
                0x3098 => Ok(c.requested_major),
                0x3086 => Ok(0x3084),
                _ => Err(BAD_ATTRIBUTE),
            }
        }),
        out,
    )
}
extern "C" fn wait() -> Bool {
    check(st::finish_current())
}
extern "C" fn wait_native(engine: i32) -> Bool {
    if engine == 0x305b {
        1
    } else {
        fail(BAD_PARAMETER, 0)
    }
}
extern "C" fn interval(d: P, _i: i32) -> Bool {
    check(display(d, |s| s.ready().map(|_| ())))
}
fn unavailable<T: Default>(d: P, reason: i32) -> T {
    accept(display(d, |s| {
        s.ready()?;
        Err(reason)
    }))
}
// No pixmap, texture or client-buffer configs are advertised.
extern "C" fn pixmap(d: P, _: P, _: P, _: *const i32) -> P {
    unavailable(d, BAD_MATCH)
}
extern "C" fn pixmap_core(d: P, _: P, _: P, _: *const isize) -> P {
    unavailable(d, BAD_MATCH)
}
extern "C" fn copy(d: P, _: P, _: P) -> Bool {
    unavailable(d, BAD_MATCH)
}
extern "C" fn texture(d: P, _: P, _: i32) -> Bool {
    unavailable(d, BAD_MATCH)
}
extern "C" fn surface_attrib(d: P, _: P, _: i32, _: i32) -> Bool {
    unavailable(d, BAD_ATTRIBUTE)
}
extern "C" fn client_buffer(d: P, _: u32, _: P, _: P, _: *const i32) -> P {
    unavailable(d, BAD_PARAMETER)
}

pub(super) fn proc(name: &CStr) -> Proc {
    match name.to_bytes() {
        b"eglInitialize" => initialize as Proc,
        b"eglTerminate" => terminate as Proc,
        b"eglGetPlatformDisplayEXT" => platform_ext as Proc,
        b"eglChooseConfig" => choose as Proc,
        b"eglGetConfigs" => configs as Proc,
        b"eglGetConfigAttrib" => config_attrib as Proc,
        b"eglCreateContext" => create_context as Proc,
        b"eglDestroyContext" => destroy_context as Proc,
        b"eglMakeCurrent" => make_current as Proc,
        b"eglQueryContext" => query_context as Proc,
        b"eglCreatePbufferSurface" => pbuffer as Proc,
        b"eglCreatePlatformWindowSurface" => window_core as Proc,
        b"eglCreateWindowSurface" | b"eglCreatePlatformWindowSurfaceEXT" => window_ext as Proc,
        b"eglCreatePlatformPixmapSurface" => pixmap_core as Proc,
        b"eglCreatePixmapSurface" | b"eglCreatePlatformPixmapSurfaceEXT" => pixmap as Proc,
        b"eglSwapBuffers" => swap as Proc,
        b"eglSwapInterval" => interval as Proc,
        b"eglDestroySurface" => destroy_surface as Proc,
        b"eglQuerySurface" => query_surface as Proc,
        b"eglWaitGL" | b"eglWaitClient" => wait as Proc,
        b"eglWaitNative" => wait_native as Proc,
        b"eglCopyBuffers" => copy as Proc,
        b"eglSurfaceAttrib" => surface_attrib as Proc,
        b"eglBindTexImage" | b"eglReleaseTexImage" => texture as Proc,
        b"eglCreatePbufferFromClientBuffer" => client_buffer as Proc,
        _ => gl::proc(name),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn typed_attributes_never_truncate_or_read_past_none() {
        for n in [0, 8, i32::MAX] {
            let mut pairs = vec![];
            // SAFETY: terminated arrays of the two specified widths.
            unsafe {
                attrs([WIDTH, n, 0x3038].as_ptr(), |k, v| {
                    pairs.push((k, v));
                    Ok(())
                })
                .unwrap();
                attrs([WIDTH as isize, n as isize, 0x3038].as_ptr(), |k, v| {
                    pairs.push((k, v));
                    Ok(())
                })
                .unwrap();
            }
            assert_eq!(pairs, [(WIDTH, n), (WIDTH, n)]);
        }
        // SAFETY: terminated list with a value outside the EGLint range.
        assert_eq!(
            unsafe {
                attrs([WIDTH as isize, 1isize << 32, 0x3038].as_ptr(), |_, _| {
                    Ok(())
                })
            },
            Err(BAD_ATTRIBUTE)
        );
    }
    #[test]
    fn count_and_retrieval_filter_the_same_way() {
        assert!(!matches(RENDERABLE, 64, 4));
        assert!(matches(RENDERABLE, 4, 68));
        assert!(matches(0x3024, 5, 8));
        assert!(!matches(0x3025, 24, 0));
        assert!(!matches(SURFACE_TYPE, WINDOW, PBUFFER));
    }
}

#[cfg(test)]
mod qualification {
    use super::*;
    #[test]
    fn nonconformant_diagnostic_configs_and_profiles() {
        let c = st::Config {
            key: 1,
            id: 4,
            format: st::AR24,
            depth_stencil: true,
        };
        for diagnostic in [true, false] {
            assert_eq!(attr(c, true, diagnostic, 0x3042), Ok(0));
        }
        assert_eq!(attr(c, true, false, RENDERABLE), Ok(0));
        assert_eq!(attr(c, true, true, RENDERABLE), Ok(4 | 8 | 64));
        assert_eq!(attr(c, true, true, 0x3025), Ok(24));
        assert_eq!(attr(c, true, true, 0x3026), Ok(8));
        assert_eq!(attr(c, true, true, 0x3027), Ok(0x3051));
        assert_eq!(requested(0x30a2, 3, 1, 1), Ok(()));
        assert_eq!(requested(0x30a2, 3, 3, 2), Err(BAD_MATCH));
        assert_eq!(requested(0x30a2, 3, 3, 3), Err(BAD_ATTRIBUTE));
        assert_eq!(requested(0x30a0, 3, 1, 0), Ok(()));
        // Such a context would have to have tessellation and geometry shaders.
        assert_eq!(requested(0x30a0, 3, 2, 0), Err(BAD_MATCH));
        assert_eq!(requested(0x30a0, 3, 3, 0), Err(BAD_MATCH));
        assert_eq!(requested(0x30a0, 1, 0, 0), Err(BAD_MATCH));
    }

    #[test]
    fn context_flags_are_wishes_or_impossible_requests() {
        const GL: u32 = 0x30a2;
        const ES: u32 = 0x30a0;
        for (client, major, flags, expected) in [
            (GL, 3, 0, Ok(0)),
            (GL, 3, 1 | 2, Ok(CONTEXT_DEBUG)),
            (ES, 3, 1, Ok(CONTEXT_DEBUG)),
            (GL, 2, 2, Err(BAD_MATCH)),
            (ES, 3, 2, Err(BAD_MATCH)),
            (GL, 3, 4, Ok(CONTEXT_ROBUST)),
            (ES, 3, 4 | 1, Ok(CONTEXT_ROBUST | CONTEXT_DEBUG)),
            (GL, 3, 8, Err(BAD_ATTRIBUTE)),
        ] {
            assert_eq!(context_flags(client, major, flags), expected);
        }
    }
}
