//! API-facing shader and program operations shared by EGL and GLX.
use super::objects::*;
use g31_abi::{GlApi, Handle, allocate, release};
use g31_compiler::graphics::Stage;
use std::{
    cell::RefCell,
    ffi::{CStr, c_char, c_void},
    ptr::{null, null_mut},
    sync::{Arc, Mutex},
    thread::ThreadId,
};

const INVALID_ENUM: u32 = 0x500;
struct Session {
    owner: Mutex<Option<ThreadId>>,
    state: Mutex<State>,
}
struct State {
    binding: Binding,
    error: u32,
}
struct Bound(Arc<Session>);
impl Drop for Bound {
    fn drop(&mut self) {
        *lock(&self.0.owner) = None;
    }
}
thread_local! {static CURRENT:RefCell<Option<Bound>>=const{RefCell::new(None)};}
static TABLE: GlApi = GlApi {
    create,
    destroy,
    bind,
    get_proc,
    record_error,
    unbind,
    begin: super::vertex::begin,
    pending: super::vertex::pending,
    flush: super::vertex::flush,
    is_current,
    configure: super::vertex::configure,
    clear_mask: super::vertex::clear_mask,
    framebuffer: super::framebuffer::table,
};
pub extern "C" fn table() -> *const GlApi {
    &TABLE
}

pub(super) unsafe extern "C" fn associate(ctx: Handle, device: Handle) -> bool {
    // SAFETY: the vendor owns both core tokens until return. Retain the
    // render file with the context even if its native display goes away.
    let (Some(session), Some(device)) = (unsafe { ctx.cast::<Arc<Session>>().as_ref() }, unsafe {
        device.cast::<g31_linux::Device>().as_ref()
    }) else {
        return false;
    };
    let mut data = lock(&session.state);
    let slot = &mut data.binding.frames.device;
    if let Some(previous) = slot {
        return previous.id() == device.id();
    }
    *slot = Some(device.clone());
    true
}

unsafe extern "C" fn create(client: u32, share: Handle) -> Handle {
    let compatibility = client == g31_abi::DESKTOP_COMPAT;
    let client = match client {
        0x30a0 => Client::Es,
        0x30a2 | g31_abi::DESKTOP_COMPAT => Client::Desktop,
        _ => return null_mut(),
    };
    // SAFETY: share is null or the caller retains a live core context.
    let group = if let Some(other) = unsafe { share.cast::<Arc<Session>>().as_ref() } {
        let state = lock(&other.state);
        if state.binding.client != client {
            return null_mut();
        }
        state.binding.objects.clone()
    } else {
        Group::default()
    };
    let mut binding = Binding::new(client, group);
    binding.compatibility = compatibility;
    allocate(Arc::new(Session {
        owner: Mutex::new(None),
        state: Mutex::new(State { binding, error: 0 }),
    }))
    .cast()
}
unsafe extern "C" fn destroy(ctx: Handle) {
    // SAFETY: transfer the external context handle. TLS retains bound state.
    unsafe { release(ctx.cast::<Arc<Session>>()) }
}
unsafe extern "C" fn is_current(expected: Handle) -> bool {
    // SAFETY: the window system holds an external owner during the query.
    let Some(expected) = (unsafe { expected.cast::<Arc<Session>>().as_ref() }) else {
        return false;
    };
    CURRENT.with_borrow(|slot| slot.as_ref().is_some_and(|b| Arc::ptr_eq(&b.0, expected)))
}
unsafe extern "C" fn unbind(expected: Handle) -> bool {
    // SAFETY: the window system retains the expected context until return.
    let Some(expected) = (unsafe { expected.cast::<Arc<Session>>().as_ref() }) else {
        return false;
    };
    CURRENT.with_borrow_mut(|slot| {
        if !slot.as_ref().is_some_and(|b| Arc::ptr_eq(&b.0, expected)) {
            return false;
        }
        *slot = None;
        true
    })
}
unsafe extern "C" fn bind(ctx: Handle) -> bool {
    CURRENT.with_borrow_mut(|old| {
        // SAFETY: context ownership is retained through this handshake.
        let Some(session) = (unsafe { ctx.cast::<Arc<Session>>().as_ref() }) else {
            *old = None;
            return true;
        };
        if old.as_ref().is_some_and(|c| Arc::ptr_eq(&c.0, session)) {
            return true;
        }
        let mut owner = lock(&session.owner);
        if owner.is_some() {
            return false;
        }
        *owner = Some(std::thread::current().id());
        drop(owner);
        *old = Some(Bound(session.clone()));
        true
    })
}
pub(super) fn current<T: Default>(call: impl FnOnce(&mut Binding) -> Result<T>) -> T {
    CURRENT.with_borrow(|bound| {
        let Some(ctx) = bound else {
            return T::default();
        };
        let mut state = lock(&ctx.0.state);
        match call(&mut state.binding) {
            Ok(v) => v,
            Err(error) => {
                if state.error == 0 {
                    state.error = error
                };
                T::default()
            }
        }
    })
}
pub(super) extern "C" fn record_error(error: u32) {
    current::<()>(|_| Err(error))
}
extern "C" fn get_error() -> u32 {
    CURRENT.with_borrow(|bound| {
        bound
            .as_ref()
            .map_or(0, |b| std::mem::take(&mut lock(&b.0.state).error))
    })
}
extern "C" fn create_shader(stage: u32) -> u32 {
    current(|c| {
        lock(&c.objects).new_shader(match stage {
            0x8b31 => Stage::Vertex,
            0x8b30 => Stage::Fragment,
            _ => return Err(INVALID_ENUM),
        })
    })
}
extern "C" fn create_program() -> u32 {
    current(|c| lock(&c.objects).new_program())
}
extern "C" fn delete_shader(s: u32) {
    current(|c| lock(&c.objects).delete_shader(s))
}
extern "C" fn delete_program(p: u32) {
    current(|c| lock(&c.objects).delete_program(p))
}
extern "C" fn is_shader(s: u32) -> u8 {
    current(|c| Ok(u8::from(lock(&c.objects).shader(s).is_ok())))
}
extern "C" fn is_program(p: u32) -> u8 {
    current(|c| Ok(u8::from(lock(&c.objects).program(p).is_ok())))
}
extern "C" fn attach(p: u32, s: u32) {
    current(|c| lock(&c.objects).attach(p, s, c.client))
}
extern "C" fn detach(p: u32, s: u32) {
    current(|c| lock(&c.objects).detach(p, s))
}
extern "C" fn compile(s: u32) {
    current(|c| {
        lock(&c.objects).shader_mut(s)?.compile(c.client);
        Ok(())
    })
}
extern "C" fn link(p: u32) {
    current(|c| c.link(p))
}
extern "C" fn use_program(p: u32) {
    current(|c| c.use_program(p))
}
extern "C" fn uniform1f(i: i32, x: f32) {
    current(|c| c.uniform(i, &[x]))
}
extern "C" fn uniform2f(i: i32, x: f32, y: f32) {
    current(|c| c.uniform(i, &[x, y]))
}
extern "C" fn uniform3f(i: i32, x: f32, y: f32, z: f32) {
    current(|c| c.uniform(i, &[x, y, z]))
}
extern "C" fn uniform4f(i: i32, x: f32, y: f32, z: f32, w: f32) {
    current(|c| c.uniform(i, &[x, y, z, w]))
}

unsafe extern "C" fn source(
    s: u32,
    count: i32,
    strings: *const *const c_char,
    lengths: *const i32,
) {
    current(|c| {
        if count < 0 || (count > 0 && strings.is_null()) {
            return Err(INVALID_VALUE);
        }
        let mut src = Vec::new();
        for i in 0..count as usize {
            // SAFETY: caller supplies count pointers plus optional lengths.
            let ptr = unsafe { *strings.add(i) };
            if ptr.is_null() {
                return Err(INVALID_VALUE);
            }
            let length = if lengths.is_null() {
                -1
            } else {
                unsafe { *lengths.add(i) }
            };
            // SAFETY: lengths below zero denote an explicitly terminated string.
            let part = unsafe {
                if length < 0 {
                    CStr::from_ptr(ptr).to_bytes()
                } else {
                    std::slice::from_raw_parts(ptr.cast(), length as usize)
                }
            };
            if src.len().saturating_add(part.len()) > 128 * 1024 {
                return Err(OUT_OF_MEMORY);
            }
            src.try_reserve(part.len()).map_err(|_| OUT_OF_MEMORY)?;
            src.extend_from_slice(part);
        }
        let text = String::from_utf8(src).map_err(|_| INVALID_VALUE)?;
        lock(&c.objects).shader_mut(s)?.source = Arc::from(text);
        Ok(())
    })
}
fn query(name: u32, pname: u32, out: *mut i32, is_shader: bool) -> Result<()> {
    if out.is_null() {
        return Err(INVALID_VALUE);
    }
    current(|c| {
        let t = lock(&c.objects);
        let len = |s: &str| if s.is_empty() { 0 } else { s.len() as i32 + 1 };
        let value = if is_shader {
            let shader = t.shader(name)?;
            match pname {
                0x8b4f => {
                    if shader.stage == Stage::Vertex {
                        0x8b31
                    } else {
                        0x8b30
                    }
                }
                0x8b80 => shader.deleted.into(),
                0x8b81 => shader.compiled().into(),
                0x8b84 => len(&shader.log),
                0x8b88 => len(&shader.source),
                _ => return Err(INVALID_ENUM),
            }
        } else {
            let program = t.program(name)?;
            match pname {
                0x8b80 => program.deleted.into(),
                0x8b82 => program.linked().into(),
                0x8b84 => len(&program.log),
                0x8b85 => program.shaders().len() as i32,
                0x8b86 => program.binary().map_or(0, |p| {
                    p.uniforms().len() as i32 + i32::from(p.sampler().is_some())
                }),
                0x8b89 => program.binary().map_or(0, |p| {
                    i32::from(p.active_attribute().is_some())
                        + i32::from(p.uv_attribute().is_some())
                }),
                _ => return Err(INVALID_ENUM),
            }
        };
        // SAFETY: these pnames always specify a single GLint result.
        unsafe { out.write(value) };
        Ok(())
    });
    Ok(())
}
unsafe extern "C" fn shader_iv(s: u32, k: u32, out: *mut i32) {
    if let Err(e) = query(s, k, out, true) {
        record_error(e)
    }
}
unsafe extern "C" fn program_iv(s: u32, k: u32, out: *mut i32) {
    if let Err(e) = query(s, k, out, false) {
        record_error(e)
    }
}
fn string_output(text: &str, size: i32, len: *mut i32, out: *mut c_char) -> Result<()> {
    if size < 0 || (size > 0 && out.is_null()) {
        return Err(INVALID_VALUE);
    }
    let n = text.len().min((size as usize).saturating_sub(1));
    // SAFETY: non-null outputs have size bytes and len is an optional GLsizei.
    unsafe {
        if size > 0 {
            std::ptr::copy_nonoverlapping(text.as_ptr(), out.cast(), n);
            out.add(n).write(0);
        }
        if !len.is_null() {
            len.write(n as i32);
        }
    }
    Ok(())
}
unsafe extern "C" fn program_log(p: u32, size: i32, len: *mut i32, out: *mut c_char) {
    current(|c| string_output(&lock(&c.objects).program(p)?.log, size, len, out))
}
unsafe extern "C" fn shader_log(s: u32, size: i32, len: *mut i32, out: *mut c_char) {
    current(|c| string_output(&lock(&c.objects).shader(s)?.log, size, len, out))
}
unsafe extern "C" fn shader_source(s: u32, size: i32, len: *mut i32, out: *mut c_char) {
    current(|c| string_output(&lock(&c.objects).shader(s)?.source, size, len, out))
}
fn location(p: u32, name: *const c_char, uniform: bool) -> i32 {
    current::<Option<i32>>(|c| {
        if name.is_null() {
            return Err(INVALID_VALUE);
        }
        // SAFETY: GL name is a borrowed NUL-terminated string.
        let name = unsafe { CStr::from_ptr(name) }.to_bytes();
        let t = lock(&c.objects);
        let program = t.program(p)?.binary()?;
        Ok(if uniform {
            program
                .uniforms()
                .iter()
                .position(|u| u.name.as_bytes() == name)
                .map(|i| i as i32)
                .or_else(|| {
                    program
                        .sampler()
                        .is_some_and(|s| s.as_bytes() == name)
                        .then_some(program.uniforms().len() as i32)
                })
        } else {
            program
                .active_attribute()
                .is_some_and(|s| s.as_bytes() == name)
                .then_some(0)
                .or_else(|| {
                    program
                        .uv_attribute()
                        .is_some_and(|s| s.as_bytes() == name)
                        .then_some(1)
                })
        })
    })
    .unwrap_or(-1)
}
unsafe extern "C" fn uniform_location(p: u32, name: *const c_char) -> i32 {
    location(p, name, true)
}
unsafe extern "C" fn attrib_location(p: u32, name: *const c_char) -> i32 {
    location(p, name, false)
}
extern "C" fn uniform1i(location: i32, unit: i32) {
    current(|c| c.sampler(location, unit))
}
unsafe extern "C" fn uniform1iv(location: i32, count: i32, unit: *const i32) {
    if count < 0 {
        return record_error(INVALID_VALUE);
    }
    if count == 0 || location == -1 {
        return;
    }
    if count != 1 {
        return record_error(INVALID_OPERATION);
    }
    if unit.is_null() {
        return record_error(INVALID_VALUE);
    }
    // SAFETY: positive count and non-null caller-owned pointer to one GLint.
    uniform1i(location, unsafe { unit.read_unaligned() })
}
unsafe extern "C" fn matrix4(location: i32, count: i32, transpose: u8, data: *const f32) {
    current(|ctx| {
        if count < 0 || (transpose != 0 && ctx.client == Client::Es) {
            return Err(INVALID_VALUE);
        }
        if count == 0 || location == -1 {
            return Ok(());
        }
        if count != 1 {
            return Err(INVALID_OPERATION);
        }
        if data.is_null() {
            return Err(INVALID_VALUE);
        }
        // SAFETY: the caller supplies one 4 by 4 float matrix for the call.
        let mut value = unsafe { data.cast::<[f32; 16]>().read_unaligned() };
        if transpose != 0 {
            for i in 0..4 {
                for j in 0..i {
                    value.swap(i * 4 + j, j * 4 + i);
                }
            }
        }
        ctx.uniform(location, &value)
    })
}
extern "C" fn get_string(name: u32) -> *const u8 {
    current(|_| match name {
        0x1f00 => Ok(c"Gizlet".as_ptr().cast()),
        0x1f01 => Ok(c"Mali-G31 (Gizlet G31)".as_ptr().cast()),
        // No version claim can be inferred from the loader interface.
        0x1f03 => Ok(c"GL_OES_EGL_image".as_ptr().cast()),
        0x1f02 | 0x8b8c => Err(INVALID_OPERATION),
        _ => Err(INVALID_ENUM),
    })
}
extern "C" fn indexed_string(name: u32, index: u32) -> *const u8 {
    current(|_| {
        if name != 0x1f03 {
            return Err(INVALID_ENUM);
        }
        if index != 0 {
            return Err(INVALID_VALUE);
        }
        Ok(c"GL_OES_EGL_image".as_ptr().cast())
    })
}
unsafe extern "C" fn get_integer(name: u32, out: *mut i32) {
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        if out.is_null() {
            return Err(INVALID_VALUE);
        }
        let value = match name {
            0x821d => 1,
            0x8b8d => c.current() as i32,
            0x8ca6 | 0x8caa | 0x8ca7 => c.frames.query(name)?,
            _ => super::vertex::integer(c, name).or_else(|e| {
                if e == INVALID_ENUM && c.compatibility {
                    c.legacy.integer(name)
                } else {
                    Err(e)
                }
            })?,
        };
        // SAFETY: currently supported parameters all write exactly one GLint.
        unsafe { out.write(value) };
        Ok(())
    })
}
unsafe extern "C" fn get_proc(name: *const c_char) -> *const c_void {
    if name.is_null() {
        return null();
    }
    // SAFETY: caller provides a valid GL command name.
    let name = unsafe { CStr::from_ptr(name) }.to_bytes();
    let legacy = super::legacy::lookup(name);
    if !legacy.is_null() {
        return legacy;
    }
    let frame = super::framebuffer::lookup(name);
    if !frame.is_null() {
        return frame;
    }
    let texture = super::texture::lookup(name);
    if !texture.is_null() {
        return texture;
    }
    let raster = super::raster::lookup(name);
    if !raster.is_null() {
        return raster;
    }
    macro_rules! commands{
        ($($gl:literal=>$f:ident),+ $(,)?)=>{match name{$($gl=>$f as *const c_void,)+_=>super::vertex::lookup(name)}}
    }
    commands! {
        b"glGetString"=>get_string,
        b"glGetStringi"=>indexed_string,b"glGetIntegerv"=>get_integer,
        b"glUniform1i"=>uniform1i,b"glUniform1iv"=>uniform1iv,
        b"glUniformMatrix4fv"=>matrix4,
        b"glGetError"=>get_error,b"glCreateShader"=>create_shader,b"glCreateProgram"=>create_program,
        b"glIsShader"=>is_shader,b"glIsProgram"=>is_program,b"glDeleteShader"=>delete_shader,b"glDeleteProgram"=>delete_program,
        b"glAttachShader"=>attach,b"glDetachShader"=>detach,b"glShaderSource"=>source,b"glCompileShader"=>compile,
        b"glLinkProgram"=>link,b"glUseProgram"=>use_program,b"glGetShaderiv"=>shader_iv,b"glGetProgramiv"=>program_iv,
        b"glGetShaderInfoLog"=>shader_log,b"glGetProgramInfoLog"=>program_log,b"glGetShaderSource"=>shader_source,
        b"glGetUniformLocation"=>uniform_location,b"glGetAttribLocation"=>attrib_location,
        b"glUniform1f"=>uniform1f,b"glUniform2f"=>uniform2f,b"glUniform3f"=>uniform3f,b"glUniform4f"=>uniform4f
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stale_window_system_unbind_preserves_newer_context() {
        // SAFETY: the two window systems keep their handles until teardown.
        unsafe {
            let egl = create(0x30a0, null_mut());
            let glx = create(0x30a2, null_mut());
            assert!(bind(egl) && bind(glx));
            assert!(is_current(glx) && !is_current(egl));
            let s = create_shader(0x8b31);
            assert_ne!(s, 0);
            assert!(!unbind(egl));
            assert_eq!(is_shader(s), 1);
            assert!(unbind(glx));
            assert!(!unbind(glx));
            assert_eq!(is_shader(s), 0);
            destroy(glx);
            destroy(egl);
        }
    }
    #[test]
    fn threaded_bind_snapshot_and_diagnostics() {
        // SAFETY: each owner remains live during queries. The second thread
        // only tries to claim a context already bound on this thread.
        unsafe {
            let ctx = create(0x30a0, null_mut());
            assert!(!ctx.is_null() && bind(ctx));
            let shared = create(0x30a0, ctx);
            assert!(create(0x30a2, ctx).is_null());
            let key = ctx as usize;
            assert!(
                !std::thread::spawn(move || bind(key as Handle))
                    .join()
                    .unwrap()
            );
            let s = create_shader(0x8b31);
            let broken = c"bad".as_ptr();
            source(s, 1, &broken, null());
            compile(s);
            let mut text = [9i8; 4];
            let mut written = -1;
            shader_log(s, 3, &mut written, text.as_mut_ptr().cast());
            assert_eq!((written, text[2], text[3]), (2, 0, 9));
            assert!(bind(shared));
            assert_eq!(is_shader(s), 1);
            delete_shader(s);
            assert!(bind(ctx));
            assert_eq!(is_shader(s), 0);
            assert_eq!(create_shader(0), 0);
            assert_eq!(get_error(), INVALID_ENUM);
            assert_eq!(get_error(), 0);
            destroy(ctx);
            assert!(bind(null_mut()));
            destroy(shared);
        }
    }
}
