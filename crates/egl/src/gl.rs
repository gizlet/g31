//! Ordered default-framebuffer operations. The core performs the actual GPU
//! clear. Readback only transfers pixels after that work has completed.
use super::state::{api, current, lock};
use super::*;
use std::ffi::CStr;
#[cfg(test)]
const INVALID_ENUM: u32 = 0x500;
const INVALID_VALUE: u32 = 0x501;
const INVALID_OPERATION: u32 = 0x502;
const INVALID_FRAMEBUFFER: u32 = 0x506;
const COLOR: u32 = 0x4000;
const DEPTH: u32 = 0x100;
const STENCIL: u32 = 0x400;
fn record(c: &mut state::Context, e: u32) {
    if let Some(gl) = c.gl() {
        return (gl.record_error)(e);
    }
    if c.error == 0 {
        c.error = e
    }
}
fn color(bytes: [f32; 4]) -> [u8; 4] {
    bytes.map(|v| (v.clamp(0.0, 1.0) * 255.).round_ties_even() as u8)
}
extern "C" fn clear_color(r: f32, g: f32, b: f32, a: f32) {
    current(false, (), |c, _| {
        c.color = color([r, g, b, a]);
        if let Some(gl) = c.gl() {
            gl.clear_color([r, g, b, a]);
        }
    })
}
extern "C" fn clear(mask: u32) {
    if current(false, false, |c, _| c.indirect_pending) && !submitted(state::flush_current()) {
        return;
    }
    if let Err(e) = state::before_gpu() {
        return current(false, (), |c, _| record(c, state::gl_error(e)));
    }
    current(false, (), |c, draw| {
        if mask & !(COLOR | DEPTH | STENCIL) != 0 {
            return record(c, INVALID_VALUE);
        }
        let Some(table) = c.gl() else {
            return record(c, INVALID_OPERATION);
        };
        if draw.is_none() && !(state::frames(table).bound)(false) {
            return record(c, INVALID_FRAMEBUFFER);
        }
        let error = (table.clear_mask)(mask, u32::from_le_bytes(c.color));
        if error != 0 {
            record(c, error);
        }
    })
}
unsafe extern "C" fn read_pixels(x: i32, y: i32, w: i32, h: i32, format: u32, ty: u32, out: P) {
    let request = g31_abi::pixel::Request {
        rect: [x, y, w, h],
        format,
        ty,
        data: out,
    };
    unsafe { read(request, None) }
}
unsafe extern "C" fn read_bounded(
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    format: u32,
    ty: u32,
    capacity: i32,
    out: P,
) {
    let request = g31_abi::pixel::Request {
        rect: [x, y, w, h],
        format,
        ty,
        data: out,
    };
    unsafe { read(request, Some(capacity)) }
}
unsafe fn read(request: g31_abi::pixel::Request, capacity: Option<i32>) {
    let Some((es, gl)) = current(true, None, |c, _| Some((c.client == 0x30a0, c.gl()?))) else {
        return;
    };
    let [x, y, w, h] = request.rect;
    if w < 0 || h < 0 || capacity.is_some_and(|n| n < 0) {
        return current(false, (), |c, _| record(c, INVALID_VALUE));
    }
    if let Some(limit) = capacity
        && let Err(e) = unsafe { g31_abi::pixel::check_limit(gl, request, es, limit) }
    {
        return current(false, (), |c, _| record(c, e));
    }
    if !submitted(state::flush_current()) {
        return;
    }
    if (state::frames(gl).bound)(true) {
        // SAFETY: the same current GL context and pack state are used by
        // the FBO path. The bounded variant was validated before dispatch.
        return unsafe {
            (state::frames(gl).read)(x, y, w, h, request.format, request.ty, request.data)
        };
    }
    current(true, (), |c, read| {
        let Some(surface) = read else {
            return record(c, INVALID_FRAMEBUFFER);
        };
        let Ok(api) = api() else {
            return record(c, INVALID_OPERATION);
        };
        if let Err(error) = unsafe { lock(surface).read(api, gl, request, es) } {
            record(c, error)
        }
    })
}
extern "C" fn error() -> u32 {
    current(false, 0, |c, _| std::mem::take(&mut c.error))
}
fn submitted(result: state::Result<()>) -> bool {
    if let Err(e) = result {
        current(false, (), |c, _| record(c, state::gl_error(e)));
        return false;
    }
    true
}
extern "C" fn flush() {
    submitted(state::async_flush_current());
}
extern "C" fn finish() {
    submitted(state::finish_current());
}

// Draws can submit transform feedback immediately, even when rasterization
// is discarded. Do not wait with the EGL context mutex held, and do not
// split ordinary tiler batches merely to check for an EGL server wait.
fn before_draw() -> bool {
    if !cfg!(any(test, debug_assertions)) && state::fast_draw_ready() {
        return true;
    }
    let Some((wait, retry)) = current(false, None, |c, _| {
        c.gl().map(|_| {
            let wait = c.lost || !c.dependencies.is_empty();
            let retry = c.indirect_pending;
            if !cfg!(any(test, debug_assertions)) && !wait && !retry {
                c.arm_fast_draw();
            }
            (wait, retry)
        })
    }) else {
        return false;
    };
    if retry {
        // A recoverable pre-submit failure still owns the pass. A clear
        // must not discard it and an ordinary draw must not join it.
        return submitted(state::flush_current());
    }
    !wait || submitted(state::before_gpu())
}

// Isolate each GPU-read command from deferred raster work. Validate the
// EGL owner before flushing, since a stale binding makes flush a no-op.
pub(super) fn indirect_draw(
    name: &CStr,
    prepare: impl FnOnce() -> bool,
    invoke: impl FnOnce(Proc),
) {
    let Some(owner) = state::draw_owner() else {
        return;
    };
    let still_current = || state::draw_owner().is_some_and(|now| owner.ptr_eq(&now));
    let Some(api) = current(false, None, |c, surface| {
        let gl = c.gl()?;
        let error = if c.lost {
            0x507
        } else if c.client != 0x30a0 {
            INVALID_OPERATION
        } else if surface.is_none() && !(state::frames(gl).bound)(false) {
            INVALID_FRAMEBUFFER
        } else {
            return Some(gl);
        };
        record(c, error);
        None
    }) else {
        return;
    };
    // SAFETY: the current context retains the negotiated dispatch table
    // throughout this call. The offset is never a host address to read.
    let target = unsafe { (api.get_proc)(name.as_ptr()) };
    if target.is_null() {
        (api.record_error)(INVALID_OPERATION);
        return;
    }
    // Recheck both EGL identity and core TLS after target callbacks.
    if !still_current() || !prepare() || !still_current() {
        return;
    }
    invoke(target);
    if still_current() {
        submitted(state::flush_indirect_current());
    }
}

fn prepare_indirect() -> bool {
    before_draw() && submitted(state::flush_current())
}
extern "C" fn arrays_indirect(mode: u32, offset: Proc) {
    indirect_draw(c"glDrawArraysIndirect", prepare_indirect, |target| {
        // SAFETY: resolved the exact GLES command from the current table.
        let call = unsafe { std::mem::transmute::<Proc, extern "C" fn(u32, Proc)>(target) };
        call(mode, offset)
    })
}
extern "C" fn elements_indirect(mode: u32, ty: u32, offset: Proc) {
    indirect_draw(c"glDrawElementsIndirect", prepare_indirect, |target| {
        // SAFETY: use the indexed signature, including the index type.
        let call = unsafe { std::mem::transmute::<Proc, extern "C" fn(u32, u32, Proc)>(target) };
        call(mode, ty, offset)
    })
}

fn before_query(timer: bool) -> bool {
    // A stale or absent EGL binding makes finish_current a successful
    // no-op. Do not forward that call to another vendor's core context.
    current(false, false, |c, _| c.gl().is_some()) && (!timer || submitted(state::finish_current()))
}

// Cache only the resident core procedure, never the TLS context. Resolve
// the real symbol at vendor lookup time so a missing draw stays missing.
macro_rules! draw_wrappers {
    (@ready) => {before_draw()};
    (@ready $ready:expr) => {$ready};
    ($($entry:ident($($arg:ident: $ty:ty),+) => $name:literal $(| $alias:literal)* $(, $ready:expr)?;)+) => {
        $(mod $entry {
            use super::*;
            type Draw = unsafe extern "C" fn($($ty),+);
            static CALL: std::sync::OnceLock<Draw> = std::sync::OnceLock::new();

            pub(super) fn install(target: Proc) -> Proc {
                // SAFETY: wrap_draw matches a non-null, resident symbol
                // with exactly this GL ABI (and any identical ARB alias).
                CALL.get_or_init(|| unsafe { std::mem::transmute::<Proc, Draw>(target) });
                invoke as Proc
            }
            unsafe extern "C" fn invoke($($arg: $ty),+) {
                if draw_wrappers!(@ready $($ready)?) && let Some(call) = CALL.get() {
                    // SAFETY: forward the original client data and indices
                    // while the GL caller's borrowed memory is still live.
                    unsafe { call($($arg),+) }
                }
            }
        })+
        fn wrap_draw(name: &[u8], target: Proc) -> Proc {
            match name {
                $($name $(| $alias)* => $entry::install(target),)+
                _ => target,
            }
        }
    };
}
draw_wrappers! {
    // Only timer queries must drain deferred color, FBO and feedback
    // work. Primitive queries keep their original asynchronous cutoff.
    begin_query(mode: u32, id: u32) => b"glBeginQuery",
        before_query(mode == 0x88bf);
    end_query(mode: u32) => b"glEndQuery",
        before_query(mode == 0x88bf);
    counter(id: u32, mode: u32) => b"glQueryCounter",
        before_query(mode == 0x8e28);
    arrays(mode: u32, first: i32, count: i32) => b"glDrawArrays";
    elements(mode: u32, count: i32, ty: u32, indices: Proc) => b"glDrawElements";
    base(mode: u32, count: i32, ty: u32, indices: Proc, vertex: i32)
        => b"glDrawElementsBaseVertex" | b"glDrawElementsBaseVertexEXT" | b"glDrawElementsBaseVertexOES";
    ranged(mode: u32, start: u32, end: u32, count: i32, ty: u32, indices: Proc)
        => b"glDrawRangeElements";
    ranged_base(mode: u32, start: u32, end: u32, count: i32, ty: u32, indices: Proc, vertex: i32)
        => b"glDrawRangeElementsBaseVertex" | b"glDrawRangeElementsBaseVertexEXT" | b"glDrawRangeElementsBaseVertexOES";
    multi_arrays(mode: u32, first: *const i32, count: *const i32, draws: i32)
        => b"glMultiDrawArrays";
    multi_elements(mode: u32, count: i32, ty: u32, indices: *const Proc, draws: i32)
        => b"glMultiDrawElements";
    multi_base(mode: u32, count: *const i32, ty: u32, indices: *const Proc, draws: i32, bases: *const i32)
        => b"glMultiDrawElementsBaseVertex";
    arrays_instanced(mode: u32, first: i32, count: i32, instances: i32)
        => b"glDrawArraysInstanced" | b"glDrawArraysInstancedARB" | b"glDrawArraysInstancedEXT";
    elements_instanced(mode: u32, count: i32, ty: u32, indices: Proc, instances: i32)
        => b"glDrawElementsInstanced" | b"glDrawElementsInstancedARB" | b"glDrawElementsInstancedEXT";
    elements_instanced_base(mode: u32, count: i32, ty: u32, indices: Proc, instances: i32, vertex: i32)
        => b"glDrawElementsInstancedBaseVertex" | b"glDrawElementsInstancedBaseVertexEXT" | b"glDrawElementsInstancedBaseVertexOES";
}

// Queue a recorded graphics pass and resolve imported wait dependencies
// before submitting compute. Detached passes keep running on the GPU:
// image dispatches join them in the core, buffers carry their own fences.
fn compute(name: &CStr) -> Option<Proc> {
    let api = current(false, None, |c, _| c.gl())?;
    if !submitted(state::compute_current()) {
        return None;
    }
    // SAFETY: both names below are static C strings.
    let f = unsafe { (api.get_proc)(name.as_ptr()) };
    if f.is_null() {
        (api.record_error)(INVALID_OPERATION);
        return None;
    }
    Some(f)
}
extern "C" fn dispatch_compute(x: u32, y: u32, z: u32) {
    if let Some(f) = compute(c"glDispatchCompute") {
        // SAFETY: the negotiated core supplies the GLES direct signature.
        let call = unsafe { std::mem::transmute::<Proc, extern "C" fn(u32, u32, u32)>(f) };
        call(x, y, z);
    }
}
extern "C" fn dispatch_indirect(offset: isize) {
    if let Some(f) = compute(c"glDispatchComputeIndirect") {
        // SAFETY: GLintptr is pointer-sized in the negotiated GL ABI.
        let call = unsafe { std::mem::transmute::<Proc, extern "C" fn(isize)>(f) };
        call(offset);
    }
}
extern "C" fn blit_framebuffer(
    sx0: i32,
    sy0: i32,
    sx1: i32,
    sy1: i32,
    dx0: i32,
    dy0: i32,
    dx1: i32,
    dy1: i32,
    mask: u32,
    filter: u32,
) {
    let request = g31_abi::blit::Request {
        src: [sx0, sy0, sx1, sy1],
        dst: [dx0, dy0, dx1, dy1],
        mask,
        filter,
    };
    state::blit(request);
}
extern "C" fn bind_framebuffer(target: u32, name: u32) {
    if let Some(result) = current(false, None, |c, _| c.switch_fbo(target, name)) {
        submitted(result);
        return;
    }
    if !cfg!(any(test, debug_assertions))
        && submitted(state::async_flush_current())
        && let Some(result) = current(false, None, |c, _| c.switch_fbo(target, name))
    {
        submitted(result);
        return;
    }
    if let Some(api) = current(false, None, |c, _| c.gl())
        && submitted(state::flush_current())
    {
        (state::frames(api).bind)(target, name);
    }
}
pub(super) fn wrapped(api: &g31_abi::GlApi, name: &CStr) -> Proc {
    // SAFETY: name is NUL terminated and retained by the caller.
    let f = unsafe { (api.get_proc)(name.as_ptr()) };
    if f.is_null() {
        f
    } else {
        match name.to_bytes() {
            b"glDrawArraysIndirect" => arrays_indirect as Proc,
            b"glDrawElementsIndirect" => elements_indirect as Proc,
            bytes => wrap_draw(bytes, f),
        }
    }
}

fn query_result(pending: bool, wait: bool) -> bool {
    if !current(false, false, |c, _| c.gl().is_some()) {
        return false;
    }
    if !pending {
        return true;
    }
    if wait {
        submitted(state::flush_current())
    } else {
        submitted(state::poll_query())
    }
}

pub(super) fn proc(name: &CStr) -> Proc {
    if let Some(copy) = state::copy::lookup(name.to_bytes()) {
        return copy;
    }
    match name.to_bytes() {
        b"glBlitFramebuffer" | b"glBlitFramebufferEXT" => return blit_framebuffer as Proc,
        b"glBindFramebuffer" | b"glBindFramebufferEXT" => return bind_framebuffer as Proc,
        b"glDispatchCompute" => return dispatch_compute as Proc,
        b"glDispatchComputeIndirect" => return dispatch_indirect as Proc,
        b"glClearColor" => return clear_color as Proc,
        _ => {}
    }
    if let Ok(api) = state::dispatch() {
        let f = wrapped(api, name);
        if !f.is_null() {
            // SAFETY: the negotiated resident API supplied this symbol.
            return unsafe {
                g31_abi::occlusion::wrap(name.to_bytes(), f, || state::api().ok(), query_result)
            };
        }
    }
    match name.to_bytes() {
        b"glClear" => clear as Proc,
        b"glFlush" => flush as Proc,
        b"glFinish" => finish as Proc,
        b"glReadPixels" => read_pixels as Proc,
        b"glReadnPixels" => read_bounded as Proc,
        b"glGetError" => error as Proc,
        _ => null(),
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_os = "linux")]
    #[test]
    fn vendor_resolves_color_output_and_feedback_apps_without_a_current_context() {
        // GLVND can return a trampoline even when the vendor is missing
        // the target. Check the vendor lookup for every GL call as well.
        let mut calls = std::collections::BTreeSet::new();
        for prefix in [
            include_str!("../tests/mrt.c"),
            include_str!("../tests/blend.c"),
            include_str!("../tests/advanced.c"),
            include_str!("../tests/feedback.c"),
            include_str!("../tests/indirect.c"),
            include_str!("../tests/copy.c"),
            include_str!("../tests/gl-probe.h"),
            include_str!("../tests/uniforms.c"),
            include_str!("../tests/texels.c"),
            include_str!("../tests/flat.c"),
            include_str!("../tests/integers.c"),
            include_str!("../tests/images.c"),
            include_str!("../tests/primitives.c"),
            include_str!("../tests/polygon.c"),
            include_str!("../tests/geometry.c"),
            include_str!("../tests/tessellation.c"),
            include_str!("../tests/blocks.c"),
        ]
        .into_iter()
        .flat_map(|source| source.split('('))
        {
            let name = prefix
                .trim_end()
                .rsplit(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_')
                .next()
                .unwrap();
            if name.starts_with("gl") && name.as_bytes().get(2).is_some_and(u8::is_ascii_uppercase)
            {
                calls.insert(name);
            }
        }
        assert!(calls.len() >= 60 && calls.contains("glGetBooleani_v"));
        assert!(calls.contains("glLogicOp") && calls.contains("glBindFragDataLocationIndexed"));
        assert!(calls.contains("glBlendBarrier"));
        assert!(calls.contains("glBindImageTexture") && calls.contains("glDispatchCompute"));
        assert!(calls.contains("glVertexAttribIPointer") && calls.contains("glProvokingVertex"));
        assert!(calls.contains("glGetActiveUniformsiv") && calls.contains("glUniformBlockBinding"));
        assert!(calls.contains("glCopyTexImage2D") && calls.contains("glCopyTexSubImage2D"));
        assert!(calls.contains("glDrawArraysIndirect") && calls.contains("glDrawElementsIndirect"));
        assert!(
            calls.contains("glDrawRangeElements")
                && calls.contains("glDrawRangeElementsBaseVertex")
        );
        assert!(
            calls.contains("glMultiDrawArrays")
                && calls.contains("glMultiDrawElements")
                && calls.contains("glMultiDrawElementsBaseVertex")
        );
        assert!(
            calls.contains("glBeginTransformFeedback") && calls.contains("glGetQueryObjectuiv")
        );
        for name in calls {
            let symbol = std::ffi::CString::new(name).unwrap();
            assert!(!proc(&symbol).is_null(), "missing {name}");
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn all_draw_calls_and_arb_aliases_go_through_the_server_wait_check() {
        let api = state::dispatch().unwrap();
        for name in [
            c"glDrawArrays",
            c"glDrawArraysIndirect",
            c"glDrawElementsIndirect",
            c"glBeginQuery",
            c"glEndQuery",
            c"glQueryCounter",
            c"glGetQueryObjectuiv",
            c"glGetQueryObjectiv",
            c"glGetQueryObjectui64v",
            c"glGetQueryObjecti64v",
            c"glDrawElements",
            c"glDrawElementsBaseVertex",
            c"glDrawRangeElements",
            c"glDrawRangeElementsBaseVertex",
            c"glMultiDrawArrays",
            c"glMultiDrawElements",
            c"glMultiDrawElementsBaseVertex",
            c"glDrawArraysInstanced",
            c"glDrawElementsInstanced",
            c"glDrawElementsInstancedBaseVertex",
        ] {
            // SAFETY: the borrowed name is a static NUL-terminated string.
            let direct = unsafe { (api.get_proc)(name.as_ptr()) };
            assert!(!direct.is_null() && !proc(name).is_null());
            assert_ne!(proc(name), direct);
        }
        for (name, alias) in [
            (c"glDrawArraysInstanced", c"glDrawArraysInstancedARB"),
            (c"glDrawElementsInstanced", c"glDrawElementsInstancedARB"),
        ] {
            assert_eq!(proc(name), proc(alias));
        }
    }

    #[test]
    fn clamping_and_rounding() {
        assert_eq!(color([-4., 0.5, 1., f32::INFINITY]), [0, 128, 255, 255]);
        assert_eq!(
            color([1. / 255., 17. / 255., 31. / 255., 0.]),
            [1, 17, 31, 0]
        );
    }
    #[test]
    fn errors_do_not_overwrite_pending_errors() {
        let mut c = state::Context::default();
        record(&mut c, INVALID_ENUM);
        record(&mut c, INVALID_VALUE);
        assert_eq!(c.error, INVALID_ENUM);
    }
}
