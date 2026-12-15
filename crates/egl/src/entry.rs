//! Common EGL dispatch. EGLint and EGLAttrib lists must be read at their
//! original widths. Never reinterpret an EXT list as an EGL 1.5 list.
use super::state::{self as st, display, lock};
use super::*;
use std::{
    ffi::CStr,
    sync::{Arc, Mutex},
};
type Bool = u32;
const WIDTH: i32 = 0x3057;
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
        // Only expose the legacy display protocol in this development loader.
        // No GL client API or conformance bits are advertised.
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
            EXTENSIONS | 0x308d => c"".as_ptr(),
            _ => return Err(BAD_PARAMETER),
        })
    }))
}

fn attr(fmt: u32, on_window: bool, k: i32) -> st::Result<i32> {
    let alpha = fmt == st::AR24;
    Ok(match k {
        CONFIG_ID => {
            if alpha {
                2
            } else {
                1
            }
        }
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
        0x303b | 0x303c => 1,
        0x303f => 0x308e,
        _ => return Err(BAD_ATTRIBUTE),
    })
}
extern "C" fn config_attrib(d: P, config: P, k: i32, out: *mut i32) -> Bool {
    integer(
        display(d, |s| attr(s.format(config)?, s.platform == st::GBM, k)),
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
        for (id, fmt) in s.configs {
            let mut keep = true;
            // SAFETY: an EGLint key/value list provided by the caller.
            unsafe {
                attrs(p, |k, v| {
                    keep &= matches(k, v, attr(fmt, s.platform == st::GBM, k)?);
                    Ok(())
                })?;
            }
            if keep && (out.is_null() || used < n) {
                // SAFETY: used is strictly below the caller's array length.
                if !out.is_null() {
                    unsafe { out.add(used as usize).write(id as P) }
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
        let fmt = s.format(config)?;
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
        let surf = surface::Surface::pbuffer(s.ready()?, size, fmt == st::XR24)?;
        s.add_surface(surf)
    }))
}
fn window<T: Copy + TryInto<i32>>(d: P, config: P, native: P, p: *const T) -> P {
    accept(display(d, |s| {
        let fmt = s.format(config)?;
        if s.platform != st::GBM || native.is_null() {
            return Err(BAD_NATIVE_WINDOW);
        }
        // SAFETY: caller selects i32 or pointer-sized elements per entry point.
        unsafe {
            attrs(p, |k, v| match (k, v) {
                (0x3086, 0x3084) => Ok(()),
                _ => Err(BAD_ATTRIBUTE),
            })?
        }
        let surf = surface::Surface::window(st::api()?, s.native as P, s.generation, native, fmt)?;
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
            let image = lock(s.surfaces.get(&(surface as usize)).ok_or(BAD_SURFACE)?);
            match k {
                WIDTH => Ok(image.size[0] as i32),
                HEIGHT => Ok(image.size[1] as i32),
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
        let fmt = s.format(c)?;
        if !share.is_null() && !s.contexts.contains_key(&(share as usize)) {
            return Err(BAD_CONTEXT);
        }
        if super::dispatch::client() != 0x30a0 {
            return Err(BAD_MATCH);
        }
        let mut major = 1;
        // SAFETY: caller supplies a terminated EGLint attribute array.
        unsafe {
            attrs(p, |k, v| match k {
                0x3098 => {
                    major = v;
                    Ok(())
                }
                _ => Err(BAD_ATTRIBUTE),
            })?
        }
        let flag = match major {
            1 => 1,
            2 => 4,
            3 => 64,
            _ => return Err(BAD_ATTRIBUTE),
        };
        if attr(fmt, s.platform == st::GBM, RENDERABLE)? & flag == 0 {
            return Err(BAD_MATCH);
        }
        let key = st::id()?;
        s.contexts.try_reserve(1).map_err(|_| BAD_ALLOC)?;
        let context = st::Context::new(s.contexts.get(&(share as usize)))?;
        s.contexts.insert(key, Arc::new(Mutex::new(context)));
        Ok(key as P)
    }))
}
extern "C" fn query_context(d: P, ctx: P, _: i32, _: *mut i32) -> Bool {
    check(display(d, |s| {
        s.ready()?;
        if s.contexts.contains_key(&(ctx as usize)) {
            Err(BAD_ATTRIBUTE)
        } else {
            Err(BAD_CONTEXT)
        }
    }))
}
extern "C" fn wait() -> Bool {
    check(st::flush_current())
}
extern "C" fn wait_native(engine: i32) -> Bool {
    if engine == 0x305b {
        1
    } else {
        fail(BAD_PARAMETER, 0)
    }
}
extern "C" fn interval(d: P, i: i32) -> Bool {
    check(display(d, |s| {
        s.ready()?;
        if i != 1 { Err(BAD_PARAMETER) } else { Ok(()) }
    }))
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
