//! API-facing shader and program operations shared by EGL and GLX.
mod arb;
mod program;
#[cfg(test)]
mod teardown;
use super::{compute, interface, objects::*};
use g31_abi::{GlApi, Handle, allocate, release};
use g31_compiler::graphics::{COUNTER_BUFFERS, MAX_COUNTERS, Stage};
use std::{
    cell::{Cell, RefCell},
    ffi::{CStr, c_char, c_void},
    ptr::{null, null_mut},
    sync::{Arc, Mutex},
    thread::ThreadId,
};

const INVALID_ENUM: u32 = 0x500;
struct Session {
    client: Client,
    objects: Group,
    owner: Mutex<Option<ThreadId>>,
    state: std::cell::UnsafeCell<State>,
}
// SAFETY: `state` is accessed exclusively while holding `owner` (either when
// `owner` is `None` during `associate`, by the single thread recorded in
// `owner` via `CURRENT_STATE`, or in `Drop` when the last `Arc` is gone).
unsafe impl Send for Session {}
unsafe impl Sync for Session {}
impl Drop for Session {
    fn drop(&mut self) {
        // Only the last Arc reaches here, after both the vendor handle
        // and any TLS binding are gone. A normal switch must not wait.
        // Drop can run from TLS teardown or after an earlier unwind.
        let state = self.state.get_mut();
        let _ = super::vertex::handoff::dispatch_batches(&mut state.binding);
        super::vertex::retire_images(&mut state.binding);
    }
}
struct State {
    binding: Binding,
    error: u32,
}
// A synchronous vendor callback is allowed to call the immediate copy
// and normal GL state functions, but cannot start a new list walk. A
// release of this thread's binding irrevocably invalidates the callback,
// even if that very same context is made current again before it returns.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CopyPhase {
    Idle,
    Active,
    Interrupted,
}
thread_local! {
    static COPY_PHASE: Cell<CopyPhase> = const {Cell::new(CopyPhase::Idle)};
}

pub(super) fn valid_copy_owner() -> bool {
    COPY_PHASE.get() != CopyPhase::Interrupted
}

struct Bound(Arc<Session>);
impl Drop for Bound {
    fn drop(&mut self) {
        // Finish handing off frozen offscreen packets while this thread still
        // owns the context. Do not wait for their hardware completion here.
        if CURRENT_STATE
            .try_with(|ptr| ptr.get() == self.0.state.get())
            .unwrap_or(false)
        {
            current(super::vertex::handoff::dispatch_batches);
        }
        CURRENT_STATE.set(null_mut());
        if COPY_PHASE.get() == CopyPhase::Active {
            COPY_PHASE.set(CopyPhase::Interrupted);
        }
        *lock(&self.0.owner) = None;
    }
}
thread_local! {
    static CURRENT: RefCell<Option<Bound>> = const { RefCell::new(None) };
    static CURRENT_STATE: Cell<*mut State> = const { Cell::new(null_mut()) };
}
static TABLE: g31_abi::GlOcclusion = g31_abi::GlOcclusion {
    base: GlApi {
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
        finish_compute: super::vertex::finish,
        read_pixels: super::pack::read_pixels,
    },
    pending: super::vertex::query::occlusion_pending,
    poll: super::vertex::poll_occlusion,
};
pub extern "C" fn table() -> *const GlApi {
    &TABLE.base
}

pub(super) unsafe extern "C" fn associate(ctx: Handle, device: Handle) -> bool {
    // SAFETY: the vendor owns both core tokens until return. Retain the
    // render file with the context even if its native display goes away.
    let (Some(session), Some(device)) = (unsafe { ctx.cast::<Arc<Session>>().as_ref() }, unsafe {
        device.cast::<g31_linux::Device>().as_ref()
    }) else {
        return false;
    };
    let owner = lock(&session.owner);
    if owner.is_none() {
        // SAFETY: `owner` is `None` and locked, so no thread holds a reference to `state`.
        let data = unsafe { &mut *session.state.get() };
        if let Some(previous) = &data.binding.frames.device {
            return previous.id() == device.id();
        }
        data.binding.frames.device = Some(device.with_leased_samples());
        return true;
    }
    if *owner == Some(std::thread::current().id()) {
        drop(owner);
        let ptr = CURRENT_STATE.replace(null_mut());
        if ptr.is_null() {
            return false;
        }
        // SAFETY: this thread owns `session` and swapped `CURRENT_STATE` to null.
        let data = unsafe { &mut *ptr };
        let ok = if let Some(previous) = &data.binding.frames.device {
            previous.id() == device.id()
        } else {
            data.binding.frames.device = Some(device.with_leased_samples());
            true
        };
        CURRENT_STATE.set(ptr);
        return ok;
    }
    false
}

unsafe extern "C" fn create(client: u32, share: Handle) -> Handle {
    let threaded = std::env::var_os("G31_GL_BATCH_CHECKS").as_deref()
        == Some(std::ffi::OsStr::new("threaded"));
    // SAFETY: pass through the window system's retained share handle.
    unsafe { create_with_checks(client, share, threaded) }
}

unsafe fn create_with_checks(client: u32, share: Handle, threaded: bool) -> Handle {
    let compatibility = client == g31_abi::DESKTOP_COMPAT;
    let client = match client {
        0x30a0 => Client::Es,
        0x30a2 | g31_abi::DESKTOP_COMPAT => Client::Desktop,
        _ => return null_mut(),
    };
    // SAFETY: share is null or the caller retains a live core context.
    let group = if let Some(other) = unsafe { share.cast::<Arc<Session>>().as_ref() } {
        if other.client != client {
            return null_mut();
        }
        other.objects.clone()
    } else {
        Group::default()
    };
    let mut binding = Binding::new(client, group.clone());
    binding.compatibility = compatibility;
    binding.prune_atomic_copies =
        std::env::var_os("G31_GL_ATOMIC_COPY").as_deref() == Some(std::ffi::OsStr::new("prune"));
    binding.general_ubo_gather =
        std::env::var_os("G31_GL_UBO_GATHER").as_deref() == Some(std::ffi::OsStr::new("general"));
    binding.staged_discard =
        std::env::var_os("G31_GL_DISCARD").as_deref() == Some(std::ffi::OsStr::new("staged"));
    let release_default = !cfg!(any(test, debug_assertions));
    let diagnostic = release_default
        || std::env::var_os("G31_DIAGNOSTIC").as_deref() == Some(std::ffi::OsStr::new("1"));
    let enabled = |name: &str| match std::env::var_os(name).as_deref().and_then(|s| s.to_str()) {
        Some("1") => diagnostic,
        Some("0" | "off") => false,
        _ => release_default,
    };
    let opt_in = |name: &str| {
        diagnostic && std::env::var_os(name).as_deref() == Some(std::ffi::OsStr::new("1"))
    };
    binding.fbo_handoff = match std::env::var_os("G31_GL_FBO_HANDOFF") {
        Some(v) => super::vertex::handoff::Mode::select(diagnostic, Some(v.as_os_str())),
        None if release_default => super::vertex::handoff::Mode::Pair,
        None => super::vertex::handoff::Mode::Off,
    };
    binding.retain_passes = binding.fbo_handoff == super::vertex::handoff::Mode::Batch
        && opt_in("G31_GL_RETAIN_PASSES");
    binding.continue_passes = binding.retain_passes && opt_in("G31_GL_CONTINUE_PASSES");
    if diagnostic && let Ok(rows) = std::env::var("G31_GL_TILE_ROWS") {
        binding.force_tile_rows = rows == "force";
        binding.tile_row_limit = rows.parse().ok();
    }
    let packed = std::env::var_os("G31_GL_PACKED");
    binding.packed_triangles = packed.as_deref() != Some(std::ffi::OsStr::new("0"));
    binding.packed_arrays = binding.packed_triangles && enabled("G31_GL_PACK_ARRAYS");
    binding.textures.utiled = enabled("G31_GL_UTILED");
    binding.indexed_lists = match packed.as_deref().and_then(|s| s.to_str()) {
        Some("indexed") => diagnostic,
        Some("0" | "1" | "mesh") => false,
        _ => release_default,
    };
    if enabled("G31_GL_BATCH_POOL") {
        let pool = if binding.indexed_lists && enabled("G31_GL_MESH_POOL") {
            if enabled("G31_GL_MESH_HEAP_REUSE") {
                g31_linux::BatchPool::with_retained_heaps()
            } else {
                g31_linux::BatchPool::with_transient_heaps()
            }
        } else {
            g31_linux::BatchPool::new()
        };
        let pool = if enabled("G31_GL_SPARSE_UPLOAD") {
            pool.with_sparse_upload()
        } else {
            pool
        };
        binding.clear_pool = binding.fbo_handoff == super::vertex::handoff::Mode::Batch
            && opt_in("G31_GL_CLEAR_POOL");
        let pool = if binding.clear_pool {
            pool.with_mixed_retention()
        } else {
            pool
        };
        binding.batch_pool = Some(
            if std::env::var_os("G31_LEGACY_POOL").as_deref() == Some(std::ffi::OsStr::new("1")) {
                pool
            } else {
                pool.with_fast_cache()
            },
        );
    }
    binding.mesh_lists = binding.indexed_lists
        || diagnostic && packed.as_deref() == Some(std::ffi::OsStr::new("mesh"));
    binding.trace_lists = binding.mesh_lists
        && std::env::var_os("G31_GL_LIST_TRACE").as_deref() == Some(std::ffi::OsStr::new("1"));
    binding.forward_pixels = enabled("G31_GL_FPK");
    binding.clear_work = binding.forward_pixels
        && binding.fbo_handoff == super::vertex::handoff::Mode::Batch
        && opt_in("G31_GL_CLEAR_WORK");
    binding.clip_budget = binding.clear_work && opt_in("G31_GL_CLIP_BUDGET");
    binding.adapt_budget = binding.clip_budget && opt_in("G31_GL_ADAPT_BUDGET");
    binding.corner_budget = binding.adapt_budget && opt_in("G31_GL_CORNER_BUDGET");
    // Row banding stays opt-in: release coalescing fits whole clear batches
    // in one JS0 without multi-band overhead.
    binding.band_passes =
        binding.continue_passes && binding.corner_budget && opt_in("G31_GL_BAND_PASSES");
    binding.mesh_alu = enabled("G31_GL_MESH_ALU");
    binding.fast_opt = enabled("G31_GL_FAST_OPT");
    binding.fragment_alu = g31_compiler::graphics::FragmentAlu {
        dual_alu: enabled("G31_GL_DUAL_ALU"),
        fau_pairs: enabled("G31_GL_FAU_PAIRS"),
        const_fold: enabled("G31_GL_CONST_FOLD"),
        uniform_alu: enabled("G31_GL_UNIFORM_ALU"),
        trig_share: enabled("G31_GL_TRIG_SHARE"),
        reuse_literals: enabled("G31_GL_REUSE_LITERALS"),
        port_schedule: enabled("G31_GL_PORT_SCHEDULE"),
        port_constants: enabled("G31_GL_PORT_CONSTANTS"),
    };
    binding.sample_alu = g31_compiler::graphics::SampleAlu {
        reuse: enabled("G31_GL_SAMPLE_REUSE"),
        direct_export: enabled("G31_GL_SAMPLE_EXPORT"),
    };
    binding.probe_trig = binding.fragment_alu.const_fold && opt_in("G31_GL_TRIG_FOLD");
    binding.staged_tint =
        std::env::var_os("G31_GL_TINT").as_deref() == Some(std::ffi::OsStr::new("staged"));
    if threaded {
        let Ok(encoder) = g31_linux::BatchEncoder::shared() else {
            return null_mut();
        };
        binding.batch_encoder = Some(encoder);
    }
    if enabled("G31_GL_LIBRARY") {
        super::objects::library::open(&binding);
    }
    allocate(Arc::new(Session {
        client,
        objects: group,
        owner: Mutex::new(None),
        state: std::cell::UnsafeCell::new(State { binding, error: 0 }),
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
    if !valid_copy_owner() {
        return false;
    }
    let ptr = CURRENT_STATE.get();
    if !ptr.is_null() {
        return ptr == expected.state.get();
    }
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
        // Drop any previous `Bound` first so its `Drop` clears the old
        // `CURRENT_STATE` before installing the new session pointer.
        *old = None;
        let ptr = session.state.get();
        *old = Some(Bound(session.clone()));
        CURRENT_STATE.set(ptr);
        true
    })
}
/// Run a command on the current context.
#[inline(always)]
pub(super) fn current<T: Default>(call: impl FnOnce(&mut Binding) -> Result<T>) -> T {
    within(|c| {
        c.repeat.forget();
        call(c)
    })
}
/// The same for draws and for commands that change nothing for them but their
/// vertices, the buffers of those, uniforms and textures. The next draw can then
/// take over everything else from the last one.
#[inline(always)]
pub(super) fn within<T: Default>(call: impl FnOnce(&mut Binding) -> Result<T>) -> T {
    let ptr = CURRENT_STATE.replace(null_mut());
    if ptr.is_null() {
        return T::default();
    }
    struct Restore(*mut State);
    impl Drop for Restore {
        #[inline(always)]
        fn drop(&mut self) {
            CURRENT_STATE.set(self.0);
        }
    }
    let _restore = Restore(ptr);
    // SAFETY: `CURRENT_STATE` is non-null only while this thread holds
    // exclusive ownership via `Session::owner`, and swapping to null prevents
    // re-entrant aliasing (restored on normal return or unwind by `Restore`).
    let state = unsafe { &mut *ptr };
    match call(&mut state.binding) {
        Ok(v) => v,
        Err(error) => {
            // A read-only sampling call can observe a failed writer
            // before it has a mutable binding to retire its token.
            if error == 0x507 && super::vertex::handoff::pending(&state.binding) {
                super::vertex::lose(&mut state.binding);
            }
            if state.error == 0 {
                state.error = error;
            }
            T::default()
        }
    }
}
/// A list retains its original session and program counter while a vendor
/// resolves the current read surface. It never lends a GL state lock to
/// the vendor. Ordinary list opcodes use one guard for the entire run.
pub(super) struct Playback<'a> {
    session: &'a Arc<Session>,
    state: Option<*mut State>,
    apply: g31_abi::copy::Apply,
}

impl Drop for Playback<'_> {
    fn drop(&mut self) {
        if let Some(ptr) = self.state.take() {
            CURRENT_STATE.set(ptr);
        }
    }
}

impl Playback<'_> {
    pub(super) fn binding(&mut self) -> &mut Binding {
        // SAFETY: `state` holds exclusive access while `CURRENT_STATE` is null.
        unsafe { &mut (*self.state.unwrap()).binding }
    }

    fn record(&mut self, error: u32) {
        if let Some(ptr) = self.state {
            // SAFETY: `state` holds exclusive access while `CURRENT_STATE` is null.
            let state = unsafe { &mut *ptr };
            if state.error == 0 {
                state.error = error;
            }
        }
    }

    pub(super) fn copy(
        &mut self,
        request: g31_abi::copy::Request,
        prior: &mut Option<u32>,
    ) -> bool {
        if let Some(error) = prior.take() {
            self.record(error);
        }
        if let Some(ptr) = self.state.take() {
            CURRENT_STATE.set(ptr);
        }
        COPY_PHASE.set(CopyPhase::Active);
        (self.apply)(request);
        if COPY_PHASE.replace(CopyPhase::Idle) == CopyPhase::Interrupted
            || !CURRENT.with_borrow(|b| b.as_ref().is_some_and(|b| Arc::ptr_eq(&b.0, self.session)))
        {
            // A native callback changed owner. There must be no visit to
            // a subsequent instruction, including one in an outer list.
            return false;
        }
        let ptr = CURRENT_STATE.replace(null_mut());
        if ptr.is_null() {
            return false;
        }
        self.state = Some(ptr);
        if super::vertex::lost(self.binding()) {
            self.record(0x507);
            return false;
        }
        true
    }
}

pub(super) fn playback(
    apply: g31_abi::copy::Apply,
    f: impl FnOnce(&mut Playback<'_>) -> Result<()>,
) {
    match COPY_PHASE.get() {
        CopyPhase::Active => return record_error(INVALID_OPERATION),
        CopyPhase::Interrupted => return,
        CopyPhase::Idle => (),
    }
    let Some(session) = CURRENT.with_borrow(|b| b.as_ref().map(|b| b.0.clone())) else {
        return;
    };
    let ptr = CURRENT_STATE.replace(null_mut());
    if ptr.is_null() {
        return;
    }
    let mut scope = Playback {
        session: &session,
        state: Some(ptr),
        apply,
    };
    if super::vertex::lost(scope.binding()) {
        return scope.record(0x507);
    }
    if let Err(e) = f(&mut scope) {
        scope.record(e);
    }
}

pub(super) extern "C" fn record_error(error: u32) {
    current::<()>(|_| Err(error))
}
extern "C" fn get_error() -> u32 {
    let ptr = CURRENT_STATE.replace(null_mut());
    if ptr.is_null() {
        return 0;
    }
    // SAFETY: exclusive ownership via `CURRENT_STATE`.
    let err = std::mem::take(unsafe { &mut (*ptr).error });
    CURRENT_STATE.set(ptr);
    err
}
extern "C" fn patch_parameter(key: u32, value: i32) {
    current(|c| {
        if c.legacy.in_begin() || c.client != Client::Es {
            return Err(INVALID_OPERATION);
        }
        if key != 0x8e72 {
            return Err(INVALID_ENUM);
        }
        if !(1..=32).contains(&value) {
            return Err(INVALID_VALUE);
        }
        c.patch_vertices = value as u32;
        Ok(())
    });
}
extern "C" fn create_shader(stage: u32) -> u32 {
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        if matches!(stage, 0x8e87 | 0x8e88) && c.client == Client::Es {
            return lock(&c.objects).create_shader(if stage == 0x8e88 {
                ShaderKind::Control
            } else {
                ShaderKind::Evaluation
            });
        }
        if stage == 0x8dd9 && !c.compatibility {
            return lock(&c.objects).create_shader(ShaderKind::Geometry);
        }
        if stage == compute::SHADER && c.client == Client::Es {
            return lock(&c.objects).create_shader(ShaderKind::Compute);
        }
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
        let mut objects = lock(&c.objects);
        let shader = objects.shader_mut(s)?;
        if c.compatibility {
            shader.compile_profile(c.client, true)
        } else {
            shader.compile(c.client)
        }
        Ok(())
    })
}
extern "C" fn link(p: u32) {
    // Device association can hold the vendor's display lock. Calibrate
    // once, on an opt-in program link, outside all context and object
    // locks. This job only accesses its own private buffers.
    let Some(device) = current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        if super::vertex::lost(c) {
            return Err(0x507);
        }
        if c.probe_trig
            && let Some(device) = c.frames.device.clone()
            && lock(&c.objects).program(p).is_ok()
        {
            c.probe_trig = false;
            return Ok(Some(device));
        }
        c.link(p)?;
        Ok(None)
    }) else {
        return;
    };
    let result = device.probe_trig_table(std::time::Duration::from_secs(5));
    current(|c| {
        if device.is_lost() || super::vertex::lost(c) {
            super::vertex::lose(c);
            return Err(0x507);
        }
        if c.frames
            .device
            .as_ref()
            .is_none_or(|d| d.id() != device.id())
        {
            return Err(INVALID_OPERATION);
        }
        c.trig = result.ok().map(Arc::new);
        c.link(p)
    })
}
extern "C" fn validate(p: u32) {
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        lock(&c.objects).validate(p)
    })
}
unsafe extern "C" fn attached_shaders(p: u32, capacity: i32, count: *mut i32, objects: *mut u32) {
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        if capacity < 0 || (capacity > 0 && objects.is_null()) {
            return Err(INVALID_VALUE);
        }
        let table = lock(&c.objects);
        let shaders = table.program(p)?.shaders();
        let n = shaders.len().min(capacity as usize);
        // SAFETY: caller has space for capacity names and optional count.
        unsafe {
            for (i, id) in shaders.iter().take(n).enumerate() {
                objects.add(i).write_unaligned(*id);
            }
            if !count.is_null() {
                count.write_unaligned(n as i32)
            }
        }
        Ok(())
    })
}
extern "C" fn use_program(p: u32) {
    current(|c| c.use_program(p))
}
extern "C" fn uniform1f(i: i32, x: f32) {
    within(|c| c.uniform(i, &[x]))
}
extern "C" fn uniform2f(i: i32, x: f32, y: f32) {
    within(|c| c.uniform(i, &[x, y]))
}
extern "C" fn uniform3f(i: i32, x: f32, y: f32, z: f32) {
    within(|c| c.uniform(i, &[x, y, z]))
}
extern "C" fn uniform4f(i: i32, x: f32, y: f32, z: f32, w: f32) {
    within(|c| c.uniform(i, &[x, y, z, w]))
}

unsafe extern "C" fn uniform_vector<const N: usize>(i: i32, count: i32, value: *const f32) {
    within(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        c.takes_uniforms()?;
        if count < 0 {
            return Err(INVALID_VALUE);
        }
        if i == -1 || count == 0 {
            return Ok(());
        }
        // SAFETY: GL requires `count * N` floats readable when `value` is non-null.
        unsafe { c.uniform_array_ptr(i, N, count as usize, value) }
    })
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
            if src.len().saturating_add(part.len()) > 1024 * 1024 {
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
fn parameter(t: &Objects, name: u32, pname: u32, is_shader: bool) -> Result<i32> {
    let len = |s: &str| if s.is_empty() { 0 } else { s.len() as i32 + 1 };
    let value = if is_shader {
        let shader = t.shader(name)?;
        match pname {
            0x8b4f => match shader.stage {
                ShaderKind::Graphics(Stage::Vertex) => 0x8b31,
                ShaderKind::Graphics(Stage::Fragment) => 0x8b30,
                ShaderKind::Compute | ShaderKind::Graphics(Stage::Compute) => {
                    compute::SHADER as i32
                }
                ShaderKind::Geometry => 0x8dd9,
                ShaderKind::Control => 0x8e88,
                ShaderKind::Evaluation => 0x8e87,
            },
            0x8b80 => shader.deleted.into(),
            0x8b81 => shader.compiled().into(),
            0x8b84 => len(&shader.log),
            0x8b88 => len(&shader.source),
            _ => return Err(INVALID_ENUM),
        }
    } else {
        let program = t.program(name)?;
        match pname {
            _ if let Some(value) = program::parameter(program, pname) => value,
            0x8916..=0x8918 | 0x887f => program.geometry_parameter(pname)?,
            0x8e75..=0x8e79 => program
                .patches()
                .ok_or(INVALID_OPERATION)?
                .parameter(pname)?,
            0x8c7f | 0x8c83 | 0x8c76 => super::feedback_program::parameter(program, pname)?,
            0x8b80 => program.deleted.into(),
            0x8b82 => program.linked().into(),
            0x8b83 => program.validated.into(),
            0x8b84 => len(&program.log),
            0x8b85 => program.shaders().len() as i32,
            0x8a35 => program
                .blocks()
                .iter()
                .map(|b| len(&b.name))
                .max()
                .unwrap_or(0),
            0x8a36 => program.blocks().len() as i32,
            0x92d9 => program.kernel().map_or(0, |k| k.counters.len()) as i32,
            0x8b86 => interface::linked_uniforms(program).count() as i32,
            0x8b87 => interface::max_name(interface::linked_uniforms(program)),
            0x8b89 => program
                .binary()
                .map_or(0, |p| interface::attributes(p).count() as i32),
            0x8b8a => program
                .binary()
                .map_or(0, |p| interface::max_name(interface::attributes(p))),
            _ => return Err(INVALID_ENUM),
        }
    };
    Ok(value)
}
fn query(name: u32, pname: u32, out: *mut i32, is_shader: bool) -> Result<()> {
    if out.is_null() {
        return Err(INVALID_VALUE);
    }
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        let table = lock(&c.objects);
        if !is_shader
            && (matches!(pname, 0x887f | 0x8e75..=0x8e79) && c.client != Client::Es
                || matches!(pname, 0x8916..=0x8918) && c.compatibility)
        {
            return Err(INVALID_ENUM);
        }
        if !is_shader && pname == compute::WORK_GROUP_SIZE && c.client == Client::Es {
            let local = table.program(name)?.local_size();
            let local = local.ok_or(INVALID_OPERATION)?;
            // SAFETY: GL_COMPUTE_WORK_GROUP_SIZE has three GLint outputs.
            unsafe {
                out.cast::<[i32; 3]>()
                    .write_unaligned(local.map(|v| v as i32))
            }
            return Ok(());
        }
        let value = parameter(&table, name, pname, is_shader)?;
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
pub(super) fn string_output(text: &str, size: i32, len: *mut i32, out: *mut c_char) -> Result<()> {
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
unsafe extern "C" fn bind_attribute(p: u32, index: u32, name: *const c_char) {
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        if name.is_null() {
            return Err(INVALID_VALUE);
        }
        // SAFETY: a GL attribute name is NUL-terminated and remains live
        // until the binding has been copied.
        let name = unsafe { CStr::from_ptr(name) }.to_bytes();
        lock(&c.objects).bind_attribute(p, index, name)
    })
}

unsafe extern "C" fn active<const UNIFORM: bool>(
    p: u32,
    index: u32,
    capacity: i32,
    length: *mut i32,
    size: *mut i32,
    ty: *mut u32,
    name: *mut c_char,
) {
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        let table = lock(&c.objects);
        let link = table.program(p)?;
        if capacity < 0 || size.is_null() || ty.is_null() {
            return Err(INVALID_VALUE);
        }
        let var = if UNIFORM {
            Some(interface::uniform_at(link, index)?)
        } else {
            link.binary()
                .ok()
                .and_then(|program| interface::attributes(program).nth(index as usize))
        }
        .ok_or(INVALID_VALUE)?;
        string_output(&var.name, capacity, length, name)?;
        let count = if UNIFORM {
            let member = link.member(var.index);
            member.map_or_else(
                || interface::array_size(link, &var),
                |m| m.array_size as i32,
            )
        } else {
            1
        };
        // SAFETY: two mandatory scalar outputs, validated above.
        unsafe {
            size.write_unaligned(count);
            ty.write_unaligned(var.ty)
        }
        Ok(())
    })
}

unsafe extern "C" fn get_uniform<const INTEGER: bool>(p: u32, location: i32, out: *mut c_void) {
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        if out.is_null() {
            return Err(INVALID_VALUE);
        }
        let value = lock(&c.objects).program(p)?.uniform_value(location)?;
        // SAFETY: glGetUniform requires space for the queried uniform's
        // complete value. Preserve integer precision for sampler queries.
        unsafe {
            match value {
                UniformValue::Uint(n) if INTEGER => out.cast::<i32>().write_unaligned(n as i32),
                UniformValue::Uint(n) => out.cast::<f32>().write_unaligned(n as f32),
                UniformValue::Int(n) | UniformValue::Sampler(n) if INTEGER => {
                    out.cast::<i32>().write_unaligned(n)
                }
                UniformValue::Int(n) | UniformValue::Sampler(n) => {
                    out.cast::<f32>().write_unaligned(n as f32)
                }
                UniformValue::Numeric(values, n) => {
                    for (i, &v) in values[..n].iter().enumerate() {
                        if INTEGER {
                            out.cast::<i32>().add(i).write_unaligned(v.round() as i32)
                        } else {
                            out.cast::<f32>().add(i).write_unaligned(v)
                        }
                    }
                }
            }
        }
        Ok(())
    })
}

fn location(p: u32, name: *const c_char, uniform: bool) -> i32 {
    current::<Option<i32>>(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        if name.is_null() {
            return Err(INVALID_VALUE);
        }
        // SAFETY: GL name is a borrowed NUL-terminated string.
        let name = unsafe { CStr::from_ptr(name) }.to_bytes();
        let t = lock(&c.objects);
        let link = t.program(p)?;
        if let Some(bin) = link.special() {
            return Ok(if uniform { bin.location(name) } else { None });
        }
        if name.starts_with(b"gl_") {
            link.binary()?;
            return Ok(None);
        }
        if uniform {
            let prog = link.binary()?;
            if let Some(var) = interface::find_uniform(prog, name) {
                return Ok(Some(link.public_location(var)));
            }
            if let Some(base) = name.strip_suffix(b"]")
                && let Some(bracket) = base.iter().rposition(|&b| b == b'[')
                && let Ok(elem_str) = std::str::from_utf8(&base[bracket + 1..])
                && let Ok(elem) = elem_str.parse::<usize>()
            {
                let stem = &base[..bracket];
                return Ok(prog
                    .public_uniforms()
                    .iter()
                    .enumerate()
                    .find(|(_, u)| {
                        u.array && u.name.as_bytes() == stem && elem < usize::from(u.array_len)
                    })
                    .map(|(idx, _)| link.public_location((idx as i32) | ((elem as i32) << 16))));
            }
            Ok(None)
        } else {
            link.attribute(name)
        }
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
    within(|c| c.set_integers(location, 1, true, &[unit as u32]))
}
unsafe extern "C" fn matrix4(location: i32, count: i32, transpose: u8, data: *const f32) {
    within(|ctx| {
        ctx.takes_uniforms()?;
        if count < 0 {
            return Err(INVALID_VALUE);
        }
        if count == 0 || location == -1 {
            return Ok(());
        }
        if data.is_null() {
            return Err(INVALID_VALUE);
        }
        // SAFETY: the caller supplies `count` 4 by 4 float matrices for the call.
        unsafe { ctx.uniform_matrix4_ptr(location, count as usize, transpose != 0, data) }
    })
}
const EXTENSIONS_LIST: &[&std::ffi::CStr] = &[
    c"GL_OES_EGL_image",
    c"GL_OES_depth_texture",
    c"GL_OES_packed_depth_stencil",
    c"GL_OES_standard_derivatives",
    c"GL_EXT_instanced_arrays",
    c"GL_EXT_shader_framebuffer_fetch",
    c"GL_EXT_shader_framebuffer_fetch_non_coherent",
    c"GL_EXT_copy_image",
    c"GL_OES_copy_image",
    c"GL_EXT_blend_func_extended",
    c"GL_EXT_color_buffer_float",
    c"GL_EXT_color_buffer_half_float",
    c"GL_EXT_float_blend",
    c"GL_EXT_render_snorm",
    c"GL_OES_texture_float_linear",
    c"GL_EXT_draw_buffers_indexed",
    c"GL_OES_draw_buffers_indexed",
    c"GL_OES_vertex_array_object",
    c"GL_EXT_map_buffer_range",
    c"GL_OES_mapbuffer",
    c"GL_EXT_draw_elements_base_vertex",
    c"GL_OES_draw_elements_base_vertex",
    c"GL_EXT_frag_depth",
    c"GL_EXT_discard_framebuffer",
    c"GL_EXT_texture_filter_anisotropic",
    c"GL_OES_compressed_ETC1_RGB8_texture",
    c"GL_EXT_compressed_ETC1_RGB8_sub_texture",
    c"GL_EXT_texture_compression_dxt1",
    c"GL_EXT_texture_compression_s3tc",
    c"GL_ANGLE_texture_compression_dxt3",
    c"GL_ANGLE_texture_compression_dxt5",
    c"GL_OES_rgb8_rgba8",
    c"GL_OES_depth24",
    c"GL_OES_texture_npot",
    c"GL_EXT_texture_format_BGRA8888",
    c"GL_EXT_read_format_bgra",
    c"GL_OES_shader_image_atomic",
    c"GL_KHR_texture_compression_astc_ldr",
];

fn extensions(c: &Binding) -> &'static [&'static CStr] {
    // All 14 ASTC footprints, including their sRGB variants, share the
    // same v7 feature bit. Do not advertise a host conversion as native.
    let astc = g31_linux::BlockFormat::Astc {
        width: 4,
        height: 4,
    };
    let native = c.client == Client::Es
        && c.frames.device.as_ref().is_some_and(|d| {
            [false, true].into_iter().all(|srgb| {
                let caps = d.info().block_support(astc, srgb);
                caps.sampled && caps.filterable
            })
        });
    &EXTENSIONS_LIST[..EXTENSIONS_LIST.len() - usize::from(!native)]
}

fn extension_string(names: &'static [&'static CStr]) -> &'static CStr {
    // Both glGetString and glGetStringi must enumerate the same names.
    static STRINGS: [std::sync::OnceLock<std::ffi::CString>; 2] =
        [const { std::sync::OnceLock::new() }; 2];
    STRINGS[usize::from(names.len() == EXTENSIONS_LIST.len())].get_or_init(|| {
        let bytes = names
            .iter()
            .map(|s| s.to_bytes())
            .collect::<Vec<_>>()
            .join(&b' ');
        std::ffi::CString::new(bytes).expect("extension names are C strings")
    })
}

extern "C" fn get_string(name: u32) -> *const u8 {
    current(|c| match name {
        0x1f00 => Ok(c"Gizlet".as_ptr().cast()),
        0x1f01 => Ok(c"Mali-G31 (Gizlet G31)".as_ptr().cast()),
        0x1f02 => Ok(match c.client {
            Client::Es => c"OpenGL ES 3.1 Gizlet G31",
            Client::Desktop => c"3.3.0 Gizlet G31",
        }
        .as_ptr()
        .cast()),
        0x8b8c => Ok(match c.client {
            Client::Es => c"OpenGL ES GLSL ES 3.10",
            Client::Desktop => c"3.30",
        }
        .as_ptr()
        .cast()),
        0x1f03 => Ok(extension_string(extensions(c)).as_ptr().cast()),
        _ => Err(INVALID_ENUM),
    })
}
extern "C" fn indexed_string(name: u32, index: u32) -> *const u8 {
    current(|c| {
        if name != 0x1f03 {
            return Err(INVALID_ENUM);
        }
        extensions(c)
            .get(index as usize)
            .map(|s| s.as_ptr().cast())
            .ok_or(INVALID_VALUE)
    })
}
pub(super) fn integer(c: &Binding, name: u32) -> Result<i32> {
    if c.legacy.in_begin() {
        return Err(INVALID_OPERATION);
    }
    Ok(match name {
        0x821b => 3,
        0x821c => match c.client {
            Client::Es => 1,
            Client::Desktop => 3,
        },
        0x821d => extensions(c).len() as i32,
        0x86a2 => super::texture::compressed_formats(c.client).count() as i32,
        0x8b8d => c.current() as i32,
        0x825a => c.pipelines.bound as i32,
        0x8cdf | 0x8824 => 8,
        0x88fc if !c.compatibility => 1,
        0xbf0 | 0xbf2 if c.client == Client::Desktop => c.raster.integer(name)?,
        0xbe0 | 0xbe1 if c.compatibility => c.raster.blend_param(name - 0xbe0 + 0x80c8, 0)?,
        0x0c02 => c.frames.selection(true, 0),
        0x0c01 if c.client == Client::Desktop => c.frames.selection(false, 0),
        0x8825..=0x882c => c.frames.selection(false, (name - 0x8825) as usize),
        0x0be2 | 0x80c8..=0x80cb | 0x8009 | 0x883d => c.raster.blend_param(name, 0)?,
        0x84e8 => 16384,
        0x8d57 => 4,
        0x80a8 => i32::from(c.frames.samples()? != 0),
        0x80a9 => c.frames.samples()? as i32,
        0x809d..=0x80a0 | 0x80aa | 0x80ab | 0x8e51 | 0x8e59 => {
            c.raster.samples.integer(c.client, name)?
        }
        0x0d02..=0x0d05 | 0x8b9a | 0x8b9b => super::pack::get(c, name)?,
        0x0cf2..=0x0cf5
        | 0x0d33
        | 0x8b4d
        | 0x84e0
        | 0x8069
        | 0x806a
        | 0x806d
        | 0x806e
        | 0x8073
        | 0x8514
        | 0x8c1d
        | 0x8919
        | 0x84fd
        | 0x84ff
        | 0x8c2b
        | 0x8c2c
        | 0x9104
        | 0x919f => super::texture::integer(c, name)?,
        // Only vertex and fragment programs accept uniform blocks here.
        0x8a2b | 0x8a2d => super::objects::blocks::PER_STAGE as i32,
        0x8a2e => (2 * super::objects::blocks::PER_STAGE) as i32,
        // Diagnostic geometry limits track the actual compiler. SSBO
        // atomics are independent of the atomic counter buffer interface.
        0x8de0 if !c.compatibility => 64,
        0x9123 if !c.compatibility => 4,
        0x9124 if !c.compatibility => 10,
        0x8de1 if !c.compatibility => 64 * 10,
        0x8ddf | 0x8a2c | 0x8c29 if !c.compatibility => 0,
        0x8e72 if c.client == Client::Es => c.patch_vertices as i32,
        0x8e5a | 0x8e7d if c.client == Client::Es => 32,
        0x8e7e if c.client == Client::Es => 64,
        0x886c | 0x886d | 0x8e83 if c.client == Client::Es => 4,
        0x8e86 if c.client == Client::Es => 9,
        0x8e85 if c.client == Client::Es => 4 * 32 + 6,
        0x8e84 if c.client == Client::Es => 6,
        0x8e7f..=0x8e82
        | 0x8e89
        | 0x8e8a
        | 0x92cd
        | 0x92ce
        | 0x92d3
        | 0x92d4
        | 0x90cb
        | 0x90cc
        | 0x90d9
            if c.client == Client::Es =>
        {
            0
        }
        0x90d8 if c.client == Client::Es => 1,
        0x92cf | 0x92d5 | 0x90cd if c.client == Client::Es => 0,
        0x90d7 if c.client == Client::Es => 1,
        0x90db | 0x90dc if c.client == Client::Es => super::vertex::MAX_BINDINGS as i32,
        0x90eb if c.client == Client::Es => compute::MAX_THREADS as i32,
        0x8262 if c.client == Client::Es => compute::MAX_SHARED as i32,
        0x8264 if c.client == Client::Es => COUNTER_BUFFERS as i32,
        0x8265 if c.client == Client::Es => MAX_COUNTERS as i32,
        0x91bb if c.client == Client::Es => super::objects::blocks::PER_STAGE as i32,
        0x91bc if c.client == Client::Es => super::MAX_SAMPLERS as i32,
        // An image has a unit that nothing else can change, so that there is no
        // use for more images than units.
        0x8f38 | 0x90cf | 0x91bd if c.client == Client::Es => super::texture::image::LIMIT as i32,
        // Images, storage buffers and the colors of a pass.
        0x8f39 if c.client == Client::Es => 32,
        0x90ca | 0x90ce if c.client == Client::Es => 0,
        super::raster::DITHER | 0x0b44..=0x0b46 => c.raster.integer(name)?,
        0x8ca6 | 0x8caa | 0x8ca7 => c.frames.query(name)?,
        _ => super::vertex::integer(c, name).or_else(|e| {
            if e == INVALID_ENUM && c.compatibility {
                c.legacy.integer(name)
            } else {
                Err(e)
            }
        })?,
    })
}
/// Keep list-valued queries consistent for integer, float and boolean
/// destinations. All supported compressed-format tokens fit exactly in f32.
pub(super) fn values(c: &Binding, name: u32, mut put: impl FnMut(usize, f32)) -> Result<bool> {
    if name == 0x86a3 {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        for (i, token) in super::texture::compressed_formats(c.client).enumerate() {
            put(i, token as f32);
        }
        return Ok(true);
    }
    super::raster::primitive::values(c, name, put)
}
unsafe extern "C" fn get_integer(name: u32, out: *mut i32) {
    current(|c| {
        if out.is_null() {
            return Err(INVALID_VALUE);
        }
        if name == super::vertex::query::TIMESTAMP {
            let value = super::vertex::query::server_time(c)?;
            // SAFETY: GL_TIMESTAMP returns one saturated signed integer.
            unsafe { out.write_unaligned(value.min(i32::MAX as u64) as i32) }
            return Ok(());
        }
        if values(c, name, |i, value| {
            // SAFETY: GL supplies the destination size for this name.
            unsafe { out.add(i).write_unaligned(value.round() as i32) }
        })? {
            return Ok(());
        }
        if let Some(answer) = super::queries::answer(c, name)? {
            for (i, v) in answer.integers().enumerate() {
                let v = v.clamp(i32::MIN.into(), i32::MAX.into()) as i32;
                // SAFETY: GL supplies the destination size for this name.
                unsafe { out.add(i).write_unaligned(v) }
            }
            return Ok(());
        }
        if name == 0x8005 {
            if c.legacy.in_begin() {
                return Err(INVALID_OPERATION);
            }
            let value = c
                .raster
                .blend_color
                .map(|v| (v as f64 * f64::from(i32::MAX)).round() as i32);
            // SAFETY: BLEND_COLOR returns four normalized components.
            unsafe { out.cast::<[i32; 4]>().write_unaligned(value) }
        } else if name == 0xc23 {
            if c.legacy.in_begin() {
                return Err(INVALID_OPERATION);
            }
            let value = c.raster.components(0)?.map(i32::from);
            // SAFETY: COLOR_WRITEMASK returns four components.
            unsafe { out.cast::<[i32; 4]>().write_unaligned(value) }
        } else {
            let value = integer(c, name)?;
            // SAFETY: integer only accepts scalar parameters.
            unsafe { out.write_unaligned(value) }
        }
        Ok(())
    })
}
unsafe extern "C" fn get_proc(name: *const c_char) -> *const c_void {
    if name.is_null() {
        return null();
    }
    // SAFETY: caller provides a valid GL command name.
    let name = unsafe { CStr::from_ptr(name) }.to_bytes();
    let compute = compute::lookup(name);
    if !compute.is_null() {
        return compute;
    }
    let uniform = uniform_lookup(name);
    if !uniform.is_null() {
        return uniform;
    }
    let arb = arb::lookup(name);
    if !arb.is_null() {
        return arb;
    }
    let program = program::lookup(name);
    if !program.is_null() {
        return program;
    }
    let legacy = super::legacy::lookup(name);
    if !legacy.is_null() {
        return legacy;
    }
    let tf = super::feedback_program::lookup(name);
    if !tf.is_null() {
        return tf;
    }
    let fragment = super::fragment::lookup(name);
    if !fragment.is_null() {
        return fragment;
    }
    let frame = super::framebuffer::lookup(name);
    if !frame.is_null() {
        return frame;
    }
    let texture = super::texture::lookup(name);
    if !texture.is_null() {
        return texture;
    }
    let query = super::queries::lookup(name);
    if !query.is_null() {
        return query;
    }
    let raster = super::raster::lookup(name);
    if !raster.is_null() {
        return raster;
    }
    macro_rules! commands{
        ($($gl:literal=>$f:expr),+ $(,)?)=>{match name{$($gl=>$f as *const c_void,)+_=>super::vertex::lookup(name)}}
    }
    commands! {
        b"glValidateProgram"=>validate, b"glGetAttachedShaders"=>attached_shaders,
        b"glBindAttribLocation"=>bind_attribute,
        b"glGetActiveUniform"=>active::<true>, b"glGetActiveAttrib"=>active::<false>,
        b"glGetUniformfv"=>get_uniform::<false>,b"glGetUniformiv"=>get_uniform::<true>,
        b"glUniform1fv"=>uniform_vector::<1>, b"glUniform2fv"=>uniform_vector::<2>,
        b"glUniform3fv"=>uniform_vector::<3>, b"glUniform4fv"=>uniform_vector::<4>,
        b"glGetString"=>get_string,
        b"glGetStringi"=>indexed_string,b"glGetIntegerv"=>get_integer,
        b"glUniform1i"=>uniform1i,
        b"glUniformMatrix4fv"=>matrix4,
        b"glPatchParameteri"=>patch_parameter,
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
    fn extension_string_and_indexed_names_match_for_each_texture_profile() {
        for len in [EXTENSIONS_LIST.len(), EXTENSIONS_LIST.len() - 1] {
            let names = &EXTENSIONS_LIST[..len];
            let legacy = extension_string(names);
            assert!(
                legacy
                    .to_bytes()
                    .split(|&b| b == b' ')
                    .eq(names.iter().map(|s| s.to_bytes()))
            );
            assert_eq!(
                legacy
                    .to_bytes()
                    .ends_with(b"GL_KHR_texture_compression_astc_ldr"),
                len == EXTENSIONS_LIST.len()
            );
        }
    }

    fn attached(vertex: &str, fragment: &str) -> u32 {
        let p = create_program();
        for (stage, text) in [(0x8b31, vertex), (0x8b30, fragment)] {
            let shader = create_shader(stage);
            // SAFETY: the slice is readable through its explicit byte length.
            unsafe { source(shader, 1, &text.as_ptr().cast(), &(text.len() as i32)) };
            compile(shader);
            attach(p, shader);
            delete_shader(shader);
        }
        p
    }
    const VS: &str = include_str!("../../../compiler/tests/shaders/gradient.vert");
    const FS: &str = include_str!("../../../compiler/tests/shaders/gradient.frag");
    #[test]
    fn mesh_schedule_is_selected_at_link_only_in_a_diagnostic_context() {
        let enabled = |key: &str| std::env::var_os(key).is_some_and(|v| v == "1");
        let mesh = enabled("G31_DIAGNOSTIC") && enabled("G31_GL_MESH_ALU");
        let v = include_str!("../../../compiler/tests/shaders/four.vert");
        let f = include_str!("../../../compiler/tests/shaders/four.frag");
        let mut vs = g31_compiler::graphics::compile_shader(Stage::Vertex, v).unwrap();
        let fs = g31_compiler::graphics::compile_shader(Stage::Fragment, f).unwrap();
        if mesh {
            vs.enable_mesh_alu();
        }
        let expected = g31_compiler::graphics::link(&vs, &fs).unwrap();
        // SAFETY: The context retains both shaders and the executable.
        unsafe {
            let ctx = create(0x30a0, null_mut());
            assert!(bind(ctx));
            let p = attached(v, f);
            link(p);
            use_program(p);
            assert_eq!(get_error(), 0);
            let packet = current(|c| c.record().map(Some)).unwrap();
            let linked = &packet.program;
            assert_eq!(
                &linked.code()[..linked.fragment_entry()],
                &expected.code()[..expected.fragment_entry()]
            );
            assert!(unbind(ctx));
            destroy(ctx);
        }
    }
    #[test]
    fn fragment_alu_options_require_diagnostics_and_are_independent() {
        let enabled = |key: &str| std::env::var_os(key).is_some_and(|v| v == "1");
        let diagnostic = enabled("G31_DIAGNOSTIC");
        // SAFETY: this thread retains the context until after unbind.
        unsafe {
            let ctx = create(0x30a0, null_mut());
            assert!(bind(ctx));
            assert!(current(|c| {
                assert_eq!(c.forward_pixels, diagnostic && enabled("G31_GL_FPK"));
                assert_eq!(
                    c.packed_arrays,
                    c.packed_triangles && diagnostic && enabled("G31_GL_PACK_ARRAYS")
                );
                assert_eq!(
                    c.clear_work,
                    c.forward_pixels
                        && std::env::var_os("G31_GL_FBO_HANDOFF").is_some_and(|s| s == "batch")
                        && enabled("G31_GL_CLEAR_WORK")
                );
                assert_eq!(
                    c.retain_passes,
                    diagnostic
                        && std::env::var_os("G31_GL_FBO_HANDOFF").is_some_and(|s| s == "batch")
                        && enabled("G31_GL_RETAIN_PASSES")
                );
                assert_eq!(
                    c.continue_passes,
                    c.retain_passes && enabled("G31_GL_CONTINUE_PASSES")
                );
                assert_eq!(c.clip_budget, c.clear_work && enabled("G31_GL_CLIP_BUDGET"));
                assert_eq!(
                    c.corner_budget,
                    c.adapt_budget && enabled("G31_GL_CORNER_BUDGET")
                );
                assert_eq!(
                    c.band_passes,
                    c.continue_passes && c.corner_budget && enabled("G31_GL_BAND_PASSES")
                );
                assert_eq!(
                    c.adapt_budget,
                    c.clip_budget && enabled("G31_GL_ADAPT_BUDGET")
                );
                assert_eq!(
                    c.fragment_alu.dual_alu,
                    diagnostic && enabled("G31_GL_DUAL_ALU")
                );
                assert_eq!(
                    c.fragment_alu.fau_pairs,
                    diagnostic && enabled("G31_GL_FAU_PAIRS")
                );
                assert_eq!(
                    c.fragment_alu.const_fold,
                    diagnostic && enabled("G31_GL_CONST_FOLD")
                );
                assert_eq!(c.textures.utiled, diagnostic && enabled("G31_GL_UTILED"));
                assert_eq!(
                    c.fragment_alu.uniform_alu,
                    diagnostic && enabled("G31_GL_UNIFORM_ALU")
                );
                assert_eq!(
                    c.fragment_alu.trig_share,
                    diagnostic && enabled("G31_GL_TRIG_SHARE")
                );
                assert_eq!(
                    c.fragment_alu.port_schedule,
                    diagnostic && enabled("G31_GL_PORT_SCHEDULE")
                );
                assert_eq!(
                    c.fragment_alu.port_constants,
                    diagnostic && enabled("G31_GL_PORT_CONSTANTS")
                );
                assert_eq!(
                    c.fragment_alu.reuse_literals,
                    diagnostic && enabled("G31_GL_REUSE_LITERALS")
                );
                assert_eq!(
                    c.sample_alu.reuse,
                    diagnostic && enabled("G31_GL_SAMPLE_REUSE")
                );
                assert_eq!(
                    c.sample_alu.direct_export,
                    diagnostic && enabled("G31_GL_SAMPLE_EXPORT")
                );
                Ok(true)
            }));
            assert!(unbind(ctx));
            destroy(ctx);
        }
    }
    #[test]
    fn texture_tint_staging_is_independent_of_discard_staging() {
        let staged =
            std::env::var_os("G31_GL_TINT").as_deref() == Some(std::ffi::OsStr::new("staged"));
        // SAFETY: all shader and context objects remain live through capture.
        unsafe {
            let ctx = create(0x30a0, null_mut());
            assert!(bind(ctx));
            let p = attached(
                include_str!("../../../compiler/tests/shaders/sampled.vert"),
                "#version 300 es\nprecision highp float;
                 in vec2 uv;uniform highp sampler2D image;uniform vec4 tint;out vec4 color;
                 void main(){color=texture(image,uv)*tint;}",
            );
            link(p);
            use_program(p);
            assert_eq!(get_error(), 0);
            let code = current(|c| c.record_discard().map(Some))
                .unwrap()
                .program
                .clone();
            let clauses = (code.code().len() - code.fragment_entry() - 112) / 16;
            assert!(!code.may_discard());
            assert_eq!(clauses, if staged { 16 } else { 8 });
            eprintln!("tint_staged={staged} fragment_clauses={clauses}");
            assert!(unbind(ctx));
            destroy(ctx);
        }
    }
    #[test]
    fn discard_staging_is_selected_when_the_context_is_created() {
        let staged =
            std::env::var_os("G31_GL_DISCARD").as_deref() == Some(std::ffi::OsStr::new("staged"));
        // SAFETY: the context retains all GL objects through this test.
        unsafe {
            let ctx = create(0x30a0, null_mut());
            assert!(bind(ctx));
            let p = attached(
                include_str!("../../../compiler/tests/shaders/sampled.vert"),
                "#version 300 es\nprecision highp float;
                 in vec2 uv;uniform highp sampler2D image;uniform float cutoff;out vec4 color;
                 void main(){vec4 t=texture(image,uv);if(t.a<cutoff)discard;color=t;}",
            );
            link(p);
            use_program(p);
            assert_eq!(get_error(), 0);
            let packet = current(|c| c.record_discard().map(Some)).unwrap();
            let program = &packet.program;
            let clauses = (program.code().len() - program.fragment_entry() - 112) / 16;
            assert!(program.may_discard());
            assert_eq!(clauses, if staged { 15 } else { 6 });
            eprintln!("staged={staged} fragment_clauses={clauses}");
            assert!(unbind(ctx));
            destroy(ctx);
        }
    }
    #[test]
    fn a_shared_ftransform_reads_the_drawing_context_and_hides_builtin_locations() {
        let vs = include_str!("../../../compiler/tests/shaders/compat.vert");
        let fs = include_str!("../../../compiler/tests/shaders/compat.frag");
        // SAFETY: the context handles are live throughout all command calls.
        unsafe {
            let a = create(g31_abi::DESKTOP_COMPAT, null_mut());
            let b = create(g31_abi::DESKTOP_COMPAT, a);
            let core = create(0x30a2, a);
            assert!(bind(a));
            let p = attached(vs, fs);
            link(p);
            use_program(p);
            let translate: extern "C" fn(f32, f32, f32) =
                std::mem::transmute(get_proc(c"glTranslatef".as_ptr()));
            assert_eq!(attrib_location(p, c"gl_Vertex".as_ptr()), -1);
            assert_eq!(
                uniform_location(p, c"gl_ModelViewProjectionMatrix".as_ptr()),
                -1
            );
            let tint = uniform_location(p, c"tint".as_ptr());
            assert!(tint >= 0);
            uniform4f(tint, 1., 0.25, 0.5, 1.);
            assert_eq!(get_error(), 0);
            let old = current(|c| c.record().map(Some)).unwrap();
            assert_eq!(old.locations[0], 0);
            assert_eq!(old.program.position_components(), 4);
            let uniforms = old.program.uniforms();
            let slot = uniforms
                .iter()
                .position(|u| u.name == "gl_ModelViewProjectionMatrix")
                .unwrap();
            let from = uniforms[slot].word as usize;
            assert_eq!(old.values[from + 12], 0.);
            matrix4(slot as i32, 1, 0, [0.; 16].as_ptr());
            assert_eq!(get_error(), INVALID_OPERATION);
            translate(2., -3., 4.);
            let moved = current(|c| c.record().map(Some)).unwrap();
            assert_eq!(&moved.values[from + 12..from + 16], &[2., -3., 4., 1.]);
            assert_eq!(old.values[from + 12], 0.);
            assert!(Arc::ptr_eq(&old.program, &moved.program));
            assert!(bind(b));
            use_program(p);
            let peer = current(|c| c.record().map(Some)).unwrap();
            assert_eq!(old.values, peer.values);
            assert!(bind(core));
            use_program(p);
            assert_eq!(get_error(), INVALID_OPERATION);
            let forbidden = attached(vs, fs);
            link(forbidden);
            let mut linked = 1;
            program_iv(forbidden, 0x8b82, &mut linked);
            assert_eq!((linked, get_error()), (0, 0));
            unbind(core);
            destroy(core);
            destroy(b);
            destroy(a);
        }
    }
    #[test]
    fn shared_program_installs_frozen_attribute_maps_per_context() {
        // SAFETY: both sessions own live handles, names are NUL terminated.
        unsafe {
            let a = create(0x30a0, null_mut());
            assert!(bind(a));
            let b = create(0x30a0, a);
            let p = attached(&VS.replace("layout(location = 0) ", ""), FS);
            let name = c"position".as_ptr();
            bind_attribute(p, 5, name);
            bind_attribute(p, 1, c"unused".as_ptr());
            link(p);
            use_program(p);
            assert_eq!(attrib_location(p, name), 5);
            assert_eq!(attrib_location(p, c"unused".as_ptr()), -1);
            let before = current(|c| c.record().map(Some)).unwrap();
            assert!(bind(b));
            use_program(p);
            bind_attribute(p, 8, name);
            assert_eq!(attrib_location(p, name), 5);
            link(p);
            assert_eq!(attrib_location(p, name), 8);
            assert_eq!(current(|c| Ok(c.record()?.locations[0])), 8);
            assert!(bind(a));
            assert_eq!(current(|c| Ok(c.record()?.locations[0])), 5);
            assert_eq!(before.locations[0], 5);
            use_program(p);
            assert_eq!(current(|c| Ok(c.record()?.locations[0])), 8);
            assert_eq!(get_error(), 0);
            bind_attribute(p, 16, name);
            assert_eq!(get_error(), INVALID_VALUE);
            bind_attribute(p, 0, c"gl_Position".as_ptr());
            assert_eq!(get_error(), INVALID_OPERATION);
            let explicit = attached(VS, FS);
            bind_attribute(explicit, 6, name);
            link(explicit);
            assert_eq!(attrib_location(explicit, name), 0);
            assert_eq!(get_error(), 0);
            unbind(a);
            destroy(a);
            destroy(b);
        }
    }

    #[test]
    fn reflection_truncation_vector_uniforms_and_noncurrent_readback() {
        // SAFETY: all output dimensions, object names and handles live for
        // the duration of their calls. The last lane is a guard value.
        unsafe {
            let a = create(0x30a0, null_mut());
            assert!(bind(a));
            let p = attached(VS, FS);
            link(p);
            use_program(p);
            for (what, expected) in [(0x8b86, 2), (0x8b87, 6), (0x8b89, 1), (0x8b8a, 9)] {
                let mut n = -1;
                program_iv(p, what, &mut n);
                assert_eq!(n, expected);
            }
            let mut name = [255u8; 6];
            let (mut size, mut ty, mut len) = (0, 0, -1);
            active::<false>(
                p,
                0,
                5,
                &mut len,
                &mut size,
                &mut ty,
                name.as_mut_ptr().cast(),
            );
            assert_eq!((len, size, ty), (4, 1, 0x8b50));
            assert_eq!(&name, b"posi\0\xff");
            active::<true>(p, 1, 0, &mut len, &mut size, &mut ty, null_mut());
            assert_eq!((len, size, ty), (0, 1, 0x8b52));
            let location = uniform_location(p, c"gain".as_ptr());
            let mut src = [0.1, 0.2, 0.4, 0.8];
            uniform_vector::<4>(location, 1, src.as_ptr());
            src.fill(0.);
            use_program(0);
            let mut value = [-1f32; 5];
            get_uniform::<false>(p, location, value.as_mut_ptr().cast());
            assert_eq!(value, [0.1, 0.2, 0.4, 0.8, -1.]);
            assert_eq!(get_error(), 0);
            use_program(p);
            uniform_vector::<3>(location, 1, src.as_ptr());
            assert_eq!(get_error(), INVALID_OPERATION);
            uniform_vector::<4>(location, 2, null());
            assert_eq!(get_error(), INVALID_OPERATION);
            active::<true>(p, 2, 0, &mut len, &mut size, &mut ty, null_mut());
            assert_eq!(get_error(), INVALID_VALUE);
            assert_eq!((len, size, ty), (0, 1, 0x8b52));
            unbind(a);
            destroy(a);
        }
    }

    #[test]
    fn active_slot_collision_fails_link_before_replacing_the_current_binding() {
        let src = include_str!("../../../compiler/tests/shaders/ui.vert")
            .replace("layout(location=0) ", "")
            .replace("layout(location=1) ", "");
        let fs = "#version 300 es\nprecision highp float; in vec2 uv; out vec4 outColor; void main(){outColor=vec4(uv,0.,1.);}";
        // SAFETY: shader sources remain live and the output is one GLint.
        unsafe {
            let a = create(0x30a0, null_mut());
            assert!(bind(a));
            let p = attached(&src, fs);
            bind_attribute(p, 0, c"vertexTexCoord".as_ptr());
            link(p);
            use_program(p);
            let pos = c"position".as_ptr();
            assert_eq!(attrib_location(p, pos), 1);
            bind_attribute(p, 0, pos);
            link(p);
            let mut linked = -1;
            program_iv(p, 0x8b82, &mut linked);
            assert_eq!((linked, get_error()), (0, 0));
            assert_eq!(current(|c| Ok(c.record()?.locations)), [1, 0, 0, 0]);
            bind_attribute(p, 7, pos);
            link(p);
            assert_eq!(current(|c| Ok(c.record()?.locations)), [7, 0, 0, 0]);
            assert_eq!(get_error(), 0);
            unbind(a);
            destroy(a);
        }
    }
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
    fn batch_pool_follows_its_context_and_does_not_require_an_encoder() {
        let selected = std::env::var_os("G31_DIAGNOSTIC").as_deref()
            == Some(std::ffi::OsStr::new("1"))
            && std::env::var_os("G31_GL_BATCH_POOL").as_deref() == Some(std::ffi::OsStr::new("1"));
        let clear = selected
            && std::env::var_os("G31_GL_FBO_HANDOFF").as_deref()
                == Some(std::ffi::OsStr::new("batch"))
            && std::env::var_os("G31_GL_CLEAR_POOL").as_deref() == Some(std::ffi::OsStr::new("1"));
        // SAFETY: these contexts are current only on the creating thread.
        unsafe {
            let a = create_with_checks(0x30a0, null_mut(), false);
            assert!(!a.is_null() && bind(a));
            let b = create_with_checks(0x30a0, a, true);
            assert!(!b.is_null());
            current(|c| {
                assert_eq!(c.batch_pool.is_some(), selected);
                assert_eq!(c.clear_pool, clear);
                assert!(c.batch_encoder.is_none());
                c.batch_pool = None;
                Ok(())
            });
            assert!(bind(b));
            current(|c| {
                assert_eq!(c.batch_pool.is_some(), selected);
                assert_eq!(c.clear_pool, clear);
                assert!(c.batch_encoder.is_some());
                Ok(())
            });
            assert!(bind(a));
            assert!(!current(|c| Ok(c.batch_pool.is_some())));
            assert!(unbind(a));
            destroy(b);
            destroy(a);
        }
    }
    #[test]
    fn batch_mode_follows_context_handoff_and_is_independent_of_shared_objects() {
        // SAFETY: both handles remain live until the new owner unbinds
        // and the joining thread regains exclusive access.
        unsafe {
            for api in [0x30a0, 0x30a2, g31_abi::DESKTOP_COMPAT] {
                let direct = create_with_checks(api, null_mut(), false);
                assert!(bind(direct));
                let threaded = create_with_checks(api, direct, true);
                assert!(!threaded.is_null());
                assert!(!current(|c| Ok(c.batch_encoder.is_some())));
                assert!(bind(threaded));
                assert!(current(|c| Ok(c.batch_encoder.is_some())));
                assert!(bind(direct));
                let key = threaded as usize;
                std::thread::spawn(move || {
                    let ctx = key as Handle;
                    assert!(bind(ctx));
                    assert!(current(|c| Ok(c.batch_encoder.is_some())));
                    assert!(unbind(ctx));
                })
                .join()
                .unwrap();
                assert!(!current(|c| Ok(c.batch_encoder.is_some())));
                assert!(unbind(direct));
                destroy(threaded);
                destroy(direct);
            }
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
