//! Opaque numbers are only lookup keys. The last current thread holds a strong
//! reference until unbind, including after destroy or display termination.
use super::*;
use crate::surface::{Render, Surface, registry};
pub(super) mod copy;
use std::{
    cell::RefCell,
    collections::HashMap,
    fs::OpenOptions,
    os::fd::AsRawFd,
    sync::{
        Arc, LazyLock, Mutex, MutexGuard, Weak,
        atomic::{AtomicUsize, Ordering},
    },
};
pub type Result<T> = std::result::Result<T, i32>;
pub const GBM: u32 = 0x31d7;
pub const WAYLAND: u32 = 0x31d8;
pub const XR24: u32 = u32::from_le_bytes(*b"XR24");
pub const AR24: u32 = u32::from_le_bytes(*b"AR24");
pub const CAP: u64 = g31_abi::LINEAR
    | g31_abi::CLEAR_RGBA8
    | g31_abi::SURFACES
    | g31_abi::DEVICE_PINS
    | g31_abi::SHADER_OBJECTS
    | g31_abi::CONDITIONAL_BIND
    | g31_abi::LINEAR_DRAWS
    | g31_abi::INTEROP
    | g31_abi::RASTER
    | g31_abi::FRAMEBUFFER
    | g31_abi::SURFACE_DEPTH
    | g31_abi::LEGACY_STATE
    | g31_abi::GL_COMPUTE
    | g31_abi::GL_PIXEL_TRANSFER
    | g31_abi::GL_FRAME_BLIT;
pub fn frames(table: &'static g31_abi::GlApi) -> &'static g31_abi::FrameApi {
    // SAFETY: FRAMEBUFFER and the complete core table are checked at negotiation.
    unsafe { &*(table.framebuffer)() }
}
pub fn api() -> Result<&'static g31_abi::Api> {
    g31_abi::core(CAP).ok_or(NOT_INITIALIZED)
}
pub fn interop() -> Result<&'static g31_abi::interop::Interop> {
    // SAFETY: the negotiated INTEROP feature covers this resident table.
    unsafe { (api()?.interop)().as_ref() }.ok_or(NOT_INITIALIZED)
}
pub fn dispatch() -> Result<&'static g31_abi::GlApi> {
    // SAFETY: negotiated an immutable table in the resident core.
    unsafe { (api()?.gl)().as_ref() }.ok_or(NOT_INITIALIZED)
}

pub fn id() -> Result<usize> {
    static NEXT: AtomicUsize = AtomicUsize::new(0x1000);
    NEXT.try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
        .map_err(|_| BAD_ALLOC)
}
pub fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub key: usize,
    pub id: i32,
    pub format: u32,
    pub depth_stencil: bool,
}
impl Config {
    fn all() -> Result<[Self; 4]> {
        let config = |n: i32| -> Result<Self> {
            Ok(Self {
                key: id()?,
                id: n,
                format: if n % 2 == 1 { XR24 } else { AR24 },
                depth_stencil: n > 2,
            })
        };
        Ok([config(1)?, config(2)?, config(3)?, config(4)?])
    }
}
pub struct Display {
    pub platform: u32,
    pub native: usize,
    pub generation: u64,
    pub render: Option<Arc<Render>>,
    pub configs: [Config; 4],
    pub diagnostic: bool,
    pub wayland: Option<Arc<Mutex<wayland::Session>>>,
    pub images: HashMap<usize, image::Imported>,
    pub syncs: HashMap<usize, Arc<sync::Sync>>,
    pub contexts: HashMap<usize, Arc<Mutex<Context>>>,
    pub surfaces: HashMap<usize, Arc<Mutex<Surface>>>,
    windows: HashMap<(usize, u64), Weak<Mutex<Surface>>>,
}
impl Display {
    pub fn ready(&self) -> Result<Arc<Render>> {
        self.render.clone().ok_or(NOT_INITIALIZED)
    }
    pub fn config(&self, config: P) -> Result<Config> {
        self.ready()?;
        self.configs
            .iter()
            .find(|c| c.key == config as usize && (self.diagnostic || !c.depth_stencil))
            .copied()
            .ok_or(BAD_CONFIG)
    }
    pub fn initialize(&mut self) -> Result<()> {
        if self.render.is_some() {
            return Ok(());
        }
        let api = api()?;
        let handle = if self.platform == device::PLATFORM {
            device::open(self.native as P)?
        } else if self.platform == GBM {
            (registry(api).pin_device)(self.native as P, self.generation)
        } else {
            (128..192)
                .find_map(|i| {
                    let fd = OpenOptions::new()
                        .read(true)
                        .write(true)
                        .open(format!("/dev/dri/renderD{i}"))
                        .ok()?;
                    // SAFETY: the kernel file stays alive until open takes its own reference.
                    let dev = unsafe { (api.open)(fd.as_raw_fd()) };
                    (!dev.is_null()).then_some(dev)
                })
                .unwrap_or(null_mut())
        };
        if handle.is_null() {
            return Err(NOT_INITIALIZED);
        }
        let render = Arc::new(Render { api, handle });
        if self.platform == WAYLAND {
            let timeout = std::time::Duration::from_secs(2);
            let client = if self.native == 0 {
                wayland::Session::connect_default(timeout)
            } else {
                // SAFETY: initialized only after explicit Wayland display selection.
                // The application's wl_display must outlive the EGL display.
                unsafe { wayland::Session::from_display(self.native as P, timeout) }
            }
            .map_err(|_| NOT_INITIALIZED)?;
            self.wayland = Some(Arc::new(Mutex::new(client)));
        }
        self.render = Some(render);
        // This opt-in never synthesizes a render device or changes EGL_CONFORMANT.
        self.diagnostic =
            std::env::var_os("G31_DIAGNOSTIC").as_deref() == Some(std::ffi::OsStr::new("1"));
        Ok(())
    }
    pub fn terminate(&mut self) {
        self.contexts.clear();
        self.images.clear();
        self.syncs.clear();
        self.surfaces.clear();
        self.render = None;
        self.wayland = None;
        self.diagnostic = false;
    }
    pub fn renders_window(&self, format: u32) -> bool {
        self.platform == GBM
            || self
                .wayland
                .as_ref()
                .is_some_and(|w| lock(w).formats().contains(&(format, 0)))
    }
    pub fn add_surface(&mut self, surface: Surface) -> Result<P> {
        // Destroying a handle does not end a current binding on another thread.
        let key = surface.native_key();
        self.windows.retain(|_, w| w.strong_count() > 0);
        if let Some(k) = key {
            if self.windows.contains_key(&k) {
                return Err(BAD_ALLOC);
            }
            self.windows.try_reserve(1).map_err(|_| BAD_ALLOC)?;
        }
        let handle = id()?;
        self.surfaces.try_reserve(1).map_err(|_| BAD_ALLOC)?;
        let reference = Arc::new(Mutex::new(surface));
        if let Some(k) = key {
            self.windows.insert(k, Arc::downgrade(&reference));
        }
        self.surfaces.insert(handle, reference);
        Ok(handle as P)
    }
}

static DISPLAYS: LazyLock<Mutex<HashMap<usize, Display>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
pub fn display<T>(handle: P, f: impl FnOnce(&mut Display) -> Result<T>) -> Result<T> {
    let mut guard = lock(&DISPLAYS);
    f(guard.get_mut(&(handle as usize)).ok_or(BAD_DISPLAY)?)
}
pub fn get_display(platform: u32, native: P) -> Result<P> {
    let generation = match platform {
        WAYLAND => 0,
        device::PLATFORM if device::valid(native) => 0,
        device::PLATFORM => return Err(0x322b),
        SURFACELESS | NONE if native.is_null() => 0,
        SURFACELESS => return Err(BAD_PARAMETER),
        GBM | NONE if !native.is_null() => {
            let generation = (registry(api()?).device_generation)(native);
            if generation == 0 {
                return Err(BAD_PARAMETER);
            }
            generation
        }
        _ => return Ok(null_mut()),
    };
    let platform = if platform == NONE {
        if native.is_null() { SURFACELESS } else { GBM }
    } else {
        platform
    };
    let mut ds = lock(&DISPLAYS);
    if let Some((handle, _)) = ds.iter().find(|(_, d)| {
        d.platform == platform && d.native == native as usize && d.generation == generation
    }) {
        return Ok(*handle as P);
    }
    let key = id()?;
    ds.try_reserve(1).map_err(|_| BAD_ALLOC)?;
    ds.insert(
        key,
        Display {
            platform,
            native: native as usize,
            generation,
            render: None,
            configs: Config::all()?,
            diagnostic: false,
            wayland: None,
            images: HashMap::new(),
            syncs: HashMap::new(),
            contexts: HashMap::new(),
            surfaces: HashMap::new(),
            windows: HashMap::new(),
        },
    );
    Ok(key as P)
}

#[derive(Default)]
pub struct Context {
    pub config_id: i32,
    pub client: u32,
    pub requested_major: i32,
    pub dependencies: Vec<Arc<sync::Sync>>,
    pub(super) markers: sync::Markers,
    pub color: [u8; 4],
    pub error: u32,
    pub lost: bool,
    // Retain the color-only pass kind across recoverable admission errors.
    pub(super) indirect_pending: bool,
    // A TLS owner can exit without unbinding. Only this exact draw
    // surface can then be reattached to retire its outstanding batch.
    poll_draw: Option<Weak<Mutex<Surface>>>,
    shader: Option<Shader>,
}
struct Shader {
    table: &'static g31_abi::GlApi,
    handle: P,
}
// SAFETY: core shader handles are serialized by a per-context mutex and have
// an independent bind check under the core's thread-ownership lock.
unsafe impl Send for Shader {}
impl Drop for Shader {
    fn drop(&mut self) {
        // SAFETY: this is the unique external context token.
        unsafe { (self.table.destroy)(self.handle) }
    }
}
impl Context {
    // EGL can retain a logical owner after GLX replaced the core binding
    // on this thread. Never apply that EGL owner's surface or errors to it.
    fn stale(&self) -> bool {
        self.shader.as_ref().is_some_and(|shader| {
            // SAFETY: this context owns the shader token for the check.
            !unsafe { (shader.table.is_current)(shader.handle) }
        })
    }
    pub(super) fn gl(&self) -> Option<&'static g31_abi::GlApi> {
        self.shader.as_ref().map(|shader| shader.table)
    }

    pub(super) fn lose(&mut self) {
        invalidate_fast_draw();
        self.lost = true;
        self.markers.settle(Err(CONTEXT_LOST));
        self.dependencies.clear();
    }
    #[inline]
    pub(super) fn arm_fast_draw(&self) {
        if let Some(shader) = &self.shader {
            FAST_DRAW.set(Some((shader.table.is_current, shader.handle)));
        }
    }
    // Unlike submit(), this path never drains compute or waits on an
    // imported dependency. Polling a raster generation is not a release
    // of later EGL fence commands, even when this one batch is complete.
    pub(super) fn poll_raster(&mut self, issue: impl FnOnce(bool) -> Result<i32>) -> Result<()> {
        if self.lost {
            return Err(CONTEXT_LOST);
        }
        for dependency in &self.dependencies {
            match dependency.ready() {
                Ok(true) => (),
                Ok(false) => return Ok(()),
                Err(e) => {
                    self.lose();
                    return Err(e);
                }
            }
        }
        self.dependencies.clear();
        match issue(self.indirect_pending) {
            Ok(g31_abi::OCCLUSION_PENDING | g31_abi::OCCLUSION_RETRY) => Ok(()),
            Ok(0) => {
                self.indirect_pending = false;
                Ok(())
            }
            Ok(error) => self.framebuffer_result(error),
            Err(e) => {
                if e == CONTEXT_LOST {
                    self.lose();
                }
                Err(e)
            }
        }
    }

    // The optional callback owns only user framebuffer transitions.
    // Marker, dependency and indirect paths go through submit unchanged.
    pub(super) fn switch_fbo(&mut self, target: u32, name: u32) -> Option<Result<()>> {
        self.switch_with(|context| {
            let switch = g31_abi::FrameHandoff::resident()?;
            switch.switch(frames(context.gl()?), target, name)
        })
    }

    pub(super) fn switch_with(
        &mut self,
        bind: impl FnOnce(&Self) -> Option<i32>,
    ) -> Option<Result<()>> {
        if self.lost
            || self.indirect_pending
            || self.poll_draw.is_some()
            || !self.dependencies.is_empty()
            || !self.markers.is_empty()
        {
            return None;
        }
        let code = bind(self)?;
        Some(self.framebuffer_result(code))
    }

    fn framebuffer_result(&mut self, code: i32) -> Result<()> {
        match code {
            0 => Ok(()),
            -1 => {
                self.lose();
                Err(CONTEXT_LOST)
            }
            g31_abi::NO_MEMORY => Err(BAD_ALLOC),
            _ => Err(BAD_SURFACE),
        }
    }
    pub fn new(
        client: u32,
        major: i32,
        minor: i32,
        config_id: i32,
        share: Option<&Arc<Mutex<Self>>>,
    ) -> Result<Self> {
        let table = dispatch()?;
        let share = share.map(|s| lock(s));
        if share.as_ref().is_some_and(|s| s.client != client) {
            return Err(BAD_MATCH);
        }
        let other = share
            .as_ref()
            .and_then(|s| s.shader.as_ref())
            .map_or(null_mut(), |s| s.handle);
        let selector = g31_abi::context_selector(client, major as u32, minor as u32);
        // SAFETY: display and optional share token stay borrowed through create.
        let handle = unsafe { (table.create)(selector, other) };
        if handle.is_null() {
            return Err(BAD_ALLOC);
        }
        Ok(Self {
            config_id,
            client,
            requested_major: major,
            shader: Some(Shader { table, handle }),
            ..Self::default()
        })
    }
}
struct Current {
    display: usize,
    context: Arc<Mutex<Context>>,
    draw: Option<Arc<Mutex<Surface>>>,
    read: Option<Arc<Mutex<Surface>>>,
}
// A weak token keeps the identity stable without making a detached
// context look busy. Different contexts share the same resident GL API.
pub(super) fn draw_owner() -> Option<Weak<Mutex<Context>>> {
    CURRENT.with_borrow(|slot| {
        let owner = &slot.as_ref()?.context;
        let context = lock(owner);
        (context.gl().is_some() && !context.stale()).then(|| Arc::downgrade(owner))
    })
}
thread_local! {
    static CURRENT:RefCell<Option<Current>>=const{RefCell::new(None)};
    static FAST_DRAW: std::cell::Cell<Option<(unsafe extern "C" fn(P) -> bool, P)>> =
        const { std::cell::Cell::new(None) };
}
#[inline]
pub(super) fn invalidate_fast_draw() {
    FAST_DRAW.set(None);
}
#[inline(always)]
pub(super) fn fast_draw_ready() -> bool {
    if let Some((is_curr, handle)) = FAST_DRAW.get() {
        // SAFETY: `FAST_DRAW` is armed only while `CURRENT` pins the context
        // owning `handle` and resident `table`, and cleared on every context
        // switch, unbind, loss, sync dependency, or indirect pending mark.
        if unsafe { is_curr(handle) } {
            return true;
        }
        FAST_DRAW.set(None);
    }
    false
}
fn busy<T>(target: &Arc<T>, ours: Option<&Arc<T>>) -> bool {
    Arc::strong_count(target) > 1 && !ours.is_some_and(|o| Arc::ptr_eq(o, target))
}
pub fn bound(display: P) -> Result<Arc<Mutex<Context>>> {
    CURRENT.with_borrow(|slot| {
        let current = slot
            .as_ref()
            .filter(|b| b.display == display as usize)
            .ok_or(BAD_MATCH)?;
        let guard = lock(&current.context);
        if guard.shader.is_none() || guard.stale() {
            return Err(BAD_MATCH);
        }
        if guard.lost {
            return Err(CONTEXT_LOST);
        }
        Ok(current.context.clone())
    })
}
pub fn before_gpu() -> Result<()> {
    CURRENT.with_borrow(|slot| {
        let Some(c) = slot else { return Ok(()) };
        let waits = {
            let mut context = lock(&c.context);
            if context.stale() {
                return Ok(());
            }
            if context.lost {
                return Err(CONTEXT_LOST);
            }
            std::mem::take(&mut context.dependencies)
        };
        // The display registry and context lock remain available to other
        // threads, including the owner materializing an outstanding fence.
        for wait in waits {
            if let Err(e) = wait.before_gpu() {
                lock(&c.context).lose();
                return Err(e);
            }
        }
        Ok(())
    })
}
pub(super) fn gl_error(error: i32) -> u32 {
    match error {
        BAD_ALLOC => 0x505,
        CONTEXT_LOST => 0x507,
        _ => 0x502,
    }
}

pub(super) fn blit(request: g31_abi::blit::Request) {
    CURRENT.with_borrow(|slot| {
        let Some(current) = slot else { return };
        let table = {
            let context = lock(&current.context);
            if context.stale() {
                return;
            }
            let Some(table) = context.gl() else {
                return;
            };
            table
        };
        if let Err(e) = request.validate() {
            return (table.record_error)(e);
        }
        if request.mask == 0 {
            return;
        }
        let frame = frames(table);
        let zs = request.mask & 0x500 != 0;
        // From a framebuffer object the core can record the copy as a draw,
        // also for the window.
        let can_defer_blit = !cfg!(any(test, debug_assertions))
            && !zs
            && (frame.bound)(true)
            && ((frame.bound)(false) || current.draw.is_some())
            && {
                let context = lock(&current.context);
                !context.lost
                    && !context.indirect_pending
                    && context.poll_draw.is_none()
                    && context.dependencies.is_empty()
                    && context.markers.is_empty()
            };
        // Do not retain a context or surface lock while resolving producer
        // fences, draining compute, and submitting the previous draw pass.
        if !can_defer_blit && let Err(e) = finish_current() {
            return (table.record_error)(gl_error(e));
        }
        // SAFETY: the EGL binding pins both surface owners. submit keeps
        // their image leases and depth storage locked until the copy ends.
        let copy = || unsafe {
            g31_abi::blit::submit(
                frame,
                request,
                current.read.as_ref(),
                current.draw.as_ref(),
                |surface| surface.blit_target(zs),
                |surface| surface.blit_complete(zs),
            )
        };
        let mut error = copy();
        if error == g31_abi::FRAME_DECLINED as u32 {
            if let Err(e) = finish_current() {
                return (table.record_error)(gl_error(e));
            }
            error = copy();
        }
        if error == 0x507 {
            lock(&current.context).lose();
            if !(frame.bound)(false)
                && let Some(draw) = &current.draw
            {
                lock(draw).lose();
            }
        }
        if error != 0 {
            (table.record_error)(error);
        }
    })
}

pub(super) fn poll_query() -> Result<()> {
    let api = api()?;
    // SAFETY: the vendor retains the negotiated core for this call.
    let query = unsafe { api.gl_occlusion() }.ok_or(NOT_INITIALIZED)?;
    poll_query_using(query)
}

fn poll_query_using(query: &'static g31_abi::GlOcclusion) -> Result<()> {
    current(false, Err(BAD_CONTEXT), |context, draw| {
        if !context.gl().is_some_and(|gl| std::ptr::eq(gl, &query.base)) {
            return Err(BAD_CONTEXT);
        }
        let mut submitted = None;
        context.poll_raster(|color_only| {
            if (frames(&query.base).bound)(false) {
                // SAFETY: the bound FBO supplies all its own attachments.
                Ok(unsafe { (query.poll)(null_mut(), null_mut(), 0, 0, 0, 0, null_mut(), false) })
            } else {
                match draw.ok_or(BAD_SURFACE)?.try_lock() {
                    Ok(mut target) => {
                        let rc = target.poll_query(query, color_only)?;
                        submitted = Some(rc);
                        Ok(rc)
                    }
                    Err(std::sync::TryLockError::WouldBlock) => Ok(g31_abi::OCCLUSION_RETRY),
                    Err(std::sync::TryLockError::Poisoned(_)) => Err(CONTEXT_LOST),
                }
            }
        })?;
        match submitted {
            Some(g31_abi::OCCLUSION_PENDING) => {
                context.poll_draw =
                    CURRENT.with_borrow(|slot| slot.as_ref()?.draw.as_ref().map(Arc::downgrade))
            }
            Some(0) => context.poll_draw = None,
            _ => (),
        }
        Ok(())
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SubmitMode {
    Flush,
    AsyncFlush,
    Finish,
    AsyncSwap,
    // Order a recorded user FBO pass before a dispatch. Its completion is
    // not a precondition: every core dispatch that reads an image joins
    // detached passes itself, and buffer producers carry their own fences.
    Compute,
}

pub fn flush_current() -> Result<()> {
    submit(SubmitMode::Flush, false)
}
pub fn async_flush_current() -> Result<()> {
    submit(SubmitMode::AsyncFlush, false)
}
pub fn finish_current() -> Result<()> {
    submit(SubmitMode::Finish, false)
}
pub fn compute_current() -> Result<()> {
    submit(SubmitMode::Compute, false)
}
fn swap_current() -> Result<()> {
    submit(SubmitMode::AsyncSwap, false)
}
pub(super) fn flush_indirect_current() -> Result<()> {
    submit(SubmitMode::Flush, true)
}
fn submit(mode: SubmitMode, indirect: bool) -> Result<()> {
    before_gpu()?;
    CURRENT.with_borrow(|slot| {
        let Some(current) = slot else { return Ok(()) };
        let mut context = lock(&current.context);
        let Some(table) = context.gl() else {
            return Ok(());
        };
        if context.stale() {
            return Ok(());
        }
        let pending = (table.pending)();
        if indirect && pending {
            context.indirect_pending = true;
            invalidate_fast_draw();
        }
        let fbo = frames(table);
        let fbo_bound = (fbo.bound)(false);
        if !cfg!(any(test, debug_assertions))
            && matches!(mode, SubmitMode::AsyncFlush | SubmitMode::AsyncSwap)
            && !indirect
            && !context.indirect_pending
            && !context.markers.has_blocking()
            && (fbo_bound
                || mode == SubmitMode::AsyncSwap
                || current.draw.as_ref().is_some_and(|s| lock(s).is_native()))
        {
            let saved = std::mem::take(&mut context.markers);
            let switched = context.switch_fbo(g31_abi::FRAME_FLUSH_ASYNC, 0);
            context.markers = saved;
            if let Some(result) = switched {
                if result.is_ok() {
                    context.markers.settle(Ok(()));
                } else if result == Err(CONTEXT_LOST) {
                    context.markers.settle(Err(CONTEXT_LOST));
                }
                return result;
            }
        }
        // Queue the last user FBO before waiting for earlier passes. A
        // synchronous flush/finish still drains compute, all detached jobs
        // and the framebuffer below. An unavailable handoff or a decline
        // leaves the original synchronous path in charge of this pass.
        if !cfg!(any(test, debug_assertions))
            && matches!(
                mode,
                SubmitMode::Flush | SubmitMode::Finish | SubmitMode::Compute
            )
            && fbo_bound
            && pending
            && !indirect
            && let Some(result) = context.switch_fbo(g31_abi::FRAME_FLUSH_ASYNC, 0)
        {
            result?;
            // The switch admitted no markers, indirect state or imported
            // dependencies, and left no recorded work on the bound FBO.
            // A dispatch is submitted after the queued pass; it need not
            // wait for that pass on the CPU.
            if mode == SubmitMode::Compute {
                return Ok(());
            }
        }
        let has_blocking_markers = context.markers.has_blocking();
        let defer_swap = !cfg!(any(test, debug_assertions))
            && matches!(mode, SubmitMode::AsyncSwap | SubmitMode::AsyncFlush)
            && !fbo_bound
            && !context.indirect_pending
            && !has_blocking_markers
            && (mode == SubmitMode::AsyncSwap
                || current.draw.as_ref().is_some_and(|s| lock(s).is_native()));
        // Compute dispatches submit immediately. Drain them before a render
        // pass or sync marker can signal completion of preceding commands.
        // For pipelined native swaps/flushes, vertex::surface drains compute/storage
        // directly while preserving in-flight FBO passes for GPU fs_wait chaining.
        if !defer_swap
            && (mode == SubmitMode::Finish || pending || !context.markers.is_empty())
            && (table.finish_compute)() != 0
        {
            context.lose();
            return Err(CONTEXT_LOST);
        }
        if fbo_bound {
            context.framebuffer_result((fbo.flush)())?;
        } else if let Some(target) = &current.draw {
            if let Err(e) = lock(target).flush(table, context.indirect_pending) {
                if e == CONTEXT_LOST {
                    context.lose();
                }
                return Err(e);
            }
            context.poll_draw = None;
            // Non-swap flushes and explicit finishes must retire any detached
            // default-surface pass before returning to readback or sync callers.
            if !defer_swap && (table.pending)() && (table.finish_compute)() != 0 {
                context.lose();
                return Err(CONTEXT_LOST);
            }
        } else if pending && (table.pending)() {
            // finish_compute can retire a detached user framebuffer.
            // A remaining default pass still requires a draw surface.
            return Err(BAD_SURFACE);
        }
        context.indirect_pending = false;
        context.markers.settle(Ok(()));
        Ok(())
    })
}
pub fn unbind() {
    invalidate_fast_draw();
    CURRENT.with_borrow_mut(|b| {
        if let Some(prev) = b.as_ref()
            && let Some(shader) = &lock(&prev.context).shader
        {
            // SAFETY: the old EGL binding pins the handle. A more recent GLX
            // binding on this thread must be left alone.
            unsafe {
                (shader.table.unbind)(shader.handle);
            }
        }
        *b = None;
        copy::rebound();
    });
}
/// What a thread owes the context that it leaves: its commands reach the GPU.
/// Passes in flight hold all they need, so nobody waits for them here. Flutter
/// releases its context after every frame.
pub fn leave_current() -> Result<()> {
    async_flush_current()
}
pub fn make_current(handle: P, draw: P, read: P, ctx: P) -> Result<()> {
    if copy::locked() {
        return Err(BAD_ACCESS);
    }
    if ctx.is_null() {
        // Validate before touching the old binding. A lost context cannot
        // flush again, but its owning thread must still be able to detach it.
        display(handle, |_| Ok(()))?;
        if !draw.is_null() || !read.is_null() {
            return Err(BAD_MATCH);
        }
        let result = leave_current();
        if result.is_ok() || result == Err(CONTEXT_LOST) {
            unbind();
        }
        return result;
    }
    leave_current()?;
    display(handle, |d| {
        d.ready()?;
        let c = d.contexts.get(&(ctx as usize)).ok_or(BAD_CONTEXT)?;
        if draw.is_null() != read.is_null() {
            return Err(BAD_MATCH);
        }
        CURRENT.with_borrow_mut(|prev| {
            let old = prev.as_ref();
            if busy(c, old.map(|b| &b.context)) {
                return Err(BAD_ACCESS);
            }
            let (config_id, pin) = {
                let next = lock(c);
                if next.lost {
                    return Err(CONTEXT_LOST);
                }
                (next.config_id, next.poll_draw.clone())
            };
            let owns = |surface: &Arc<Mutex<Surface>>| {
                pin.as_ref()
                    .is_some_and(|p| std::ptr::eq(p.as_ptr(), Arc::as_ptr(surface)))
            };
            let bind = |p: P| -> Result<Option<Arc<Mutex<Surface>>>> {
                if p.is_null() {
                    return Ok(None);
                }
                let s = d.surfaces.get(&(p as usize)).ok_or(BAD_SURFACE)?;
                // An expired owner is not proof of completion. Never
                // recycle a pending surface for an unrelated binding.
                if lock(s).polling && !owns(s) {
                    return Err(BAD_ACCESS);
                }
                if config_id != 0 && lock(s).config_id != config_id {
                    return Err(BAD_MATCH);
                }
                if busy(s, old.and_then(|b| b.draw.as_ref()))
                    && busy(s, old.and_then(|b| b.read.as_ref()))
                {
                    return Err(BAD_ACCESS);
                }
                Ok(Some(s.clone()))
            };
            let back = bind(draw)?;
            if pin.is_some() && !back.as_ref().is_some_and(owns) {
                return Err(BAD_ACCESS);
            }
            // One surface bound twice is still owned by a single thread.
            let front = if read == draw {
                back.clone()
            } else {
                bind(read)?
            };
            if let Some(shader) = &lock(c).shader {
                let render = d.ready()?;
                // SAFETY: both borrowed tokens remain live until the display
                // guard is released. The core pins its own render file.
                if !unsafe { (frames(shader.table).associate)(shader.handle, render.handle) } {
                    return Err(BAD_MATCH);
                }
                // SAFETY: the display retains c until after the new binding is installed.
                if !unsafe { (shader.table.bind)(shader.handle) } {
                    return Err(BAD_ACCESS);
                }
                let ([w, h], zs) = back.as_ref().map_or(([0, 0], false), |s| {
                    let surface = lock(s);
                    (surface.size, surface.depth_stencil)
                });
                if pin.is_none() {
                    (shader.table.configure)(w, h, zs);
                }
            }
            invalidate_fast_draw();
            *prev = Some(Current {
                display: handle as usize,
                context: c.clone(),
                draw: back,
                read: front,
            });
            copy::rebound();
            Ok(())
        })
    })
}

pub fn swap(handle: P, s: P) -> Result<()> {
    let surface = display(handle, |d| {
        d.ready()?;
        d.surfaces.get(&(s as usize)).cloned().ok_or(BAD_SURFACE)
    })?;
    let current = CURRENT.with_borrow(|c| {
        c.as_ref().is_some_and(|c| {
            c.display == handle as usize
                && c.draw.as_ref().is_some_and(|d| Arc::ptr_eq(d, &surface))
                && !lock(&c.context).stale()
        })
    });
    if !current {
        return Err(BAD_SURFACE);
    }
    if !cfg!(any(test, debug_assertions)) && lock(&surface).is_native() {
        swap_current()?;
    } else {
        finish_current()?;
    }
    lock(&surface).swap()
}
pub fn current<T>(
    read: bool,
    default: T,
    f: impl FnOnce(&mut Context, Option<&Mutex<Surface>>) -> T,
) -> T {
    CURRENT.with_borrow(|b| {
        let Some(c) = b.as_ref() else { return default };
        let mut context = lock(&c.context);
        if context.stale() {
            return default;
        }
        let surface = if read { &c.read } else { &c.draw };
        f(&mut context, surface.as_deref())
    })
}

#[cfg(test)]
mod indirect;
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn binding_excludes_other_threads_and_survives_destroy_until_unbind() {
        // A test-only logical display, with no GPU and no BO operations.
        // SAFETY: the linked test provider keeps the table alive.
        let api = unsafe { g31_abi::resolve(g31_core::g31_get_api_v1, CAP) }.unwrap();
        let key = id().unwrap();
        let ctx = id().unwrap();
        let reference = Arc::new(Mutex::new(Context::default()));
        let weak = Arc::downgrade(&reference);
        let mut d = Display {
            platform: GBM,
            native: key,
            generation: 1,
            render: Some(Arc::new(Render {
                api,
                handle: null_mut(),
            })),
            configs: Config::all().unwrap(),
            diagnostic: false,
            wayland: None,
            images: HashMap::new(),
            syncs: HashMap::new(),
            contexts: HashMap::new(),
            surfaces: HashMap::new(),
            windows: HashMap::new(),
        };
        d.contexts.insert(ctx, reference);
        lock(&DISPLAYS).insert(key, d);
        let bind = move || make_current(key as P, null_mut(), null_mut(), ctx as P);
        bind().unwrap();
        assert_eq!(std::thread::spawn(bind).join().unwrap(), Err(BAD_ACCESS));
        assert_eq!(
            make_current(key as P, null_mut(), null_mut(), id().unwrap() as P),
            Err(BAD_CONTEXT)
        );
        assert!(current(false, false, |_, _| true));
        unbind();
        std::thread::spawn(move || {
            bind().unwrap();
            display(key as P, |d| {
                d.terminate();
                Ok(())
            })
            .unwrap();
            assert!(current(false, false, |_, _| true));
            // Thread exit drops the final reference even without release_thread.
        })
        .join()
        .unwrap();
        assert!(weak.upgrade().is_none());
        lock(&DISPLAYS).remove(&key);
    }

    #[test]
    fn explicit_detach_validates_handles_then_releases_a_lost_core_binding() {
        let display = get_display(SURFACELESS, null_mut()).unwrap();
        // SAFETY: the CPU context needs no DRM file. Its owner remains
        // live after detachment so we can check the core TLS token as well.
        unsafe {
            let api = g31_abi::resolve(g31_core::g31_get_api_v1, CAP).unwrap();
            let table = &*(api.gl)();
            let handle = (table.create)(0x30a0, null_mut());
            assert!(!handle.is_null() && (table.bind)(handle));
            let context = Arc::new(Mutex::new(Context {
                shader: Some(Shader { table, handle }),
                ..Context::default()
            }));
            CURRENT.with_borrow_mut(|slot| {
                assert!(slot.is_none());
                *slot = Some(Current {
                    display: display as usize,
                    context: context.clone(),
                    draw: None,
                    read: None,
                })
            });
            lock(&context).lose();
            assert_eq!(finish_current(), Err(CONTEXT_LOST));
            let none = null_mut();
            assert_eq!(make_current(none, none, none, none), Err(BAD_DISPLAY));
            assert_eq!(make_current(display, handle, none, none), Err(BAD_MATCH));
            assert!((table.is_current)(handle));
            assert_eq!(make_current(display, none, none, none), Err(CONTEXT_LOST));
            assert!(!(table.is_current)(handle));
            assert!(CURRENT.with_borrow(|slot| slot.is_none()));
            assert_eq!(make_current(display, none, none, none), Ok(()));
        }
    }

    #[test]
    fn blit_pfn_preflight_needs_no_surface_and_does_not_flush_pending_work() {
        type Blit = extern "C" fn(i32, i32, i32, i32, i32, i32, i32, i32, u32, u32);
        // SAFETY: use the resident table for a host-only GL session. The
        // test installs this one owner in TLS and unbinds before dropping it.
        unsafe {
            let api = g31_abi::resolve(g31_core::g31_get_api_v1, CAP).unwrap();
            let table = &*(api.gl)();
            let handle = (table.create)(0x30a0, null_mut());
            assert!(!handle.is_null() && (table.bind)(handle));
            let context = Arc::new(Mutex::new(Context {
                shader: Some(Shader { table, handle }),
                client: 0x30a0,
                ..Default::default()
            }));
            CURRENT.with_borrow_mut(|slot| {
                assert!(slot.is_none());
                *slot = Some(Current {
                    display: 0,
                    context: context.clone(),
                    draw: None,
                    read: None,
                })
            });
            let entry = super::super::gl::proc(c"glBlitFramebuffer");
            assert!(!entry.is_null());
            assert_eq!(entry, super::super::gl::proc(c"glBlitFramebufferEXT"));
            let blit = std::mem::transmute::<Proc, Blit>(entry);
            let error = std::mem::transmute::<Proc, extern "C" fn() -> u32>((table.get_proc)(
                c"glGetError".as_ptr(),
            ));
            (table.configure)(16, 16, false);
            assert_eq!((table.clear_mask)(0x4000, 0), 0);
            for (mask, filter, expected) in [
                (0, 0x2600, 0),
                (0, 0x2700, 0x500),
                (1, 0x2600, 0x501),
                (0x400, 0x2601, 0x502),
            ] {
                blit(0, 0, 16, 16, 0, 0, 16, 16, mask, filter);
                assert_eq!(error(), expected);
                assert!((table.pending)());
            }
            (table.begin)(0);
            blit(0, 0, 16, 16, 0, 0, 16, 16, 0x4000, 0x2600);
            assert_eq!(error(), 0x506);
            let newer = (table.create)(0x30a2, null_mut());
            assert!(!newer.is_null() && (table.bind)(newer));
            blit(0, 0, 16, 16, 0, 0, 16, 16, 1, 0x2600);
            assert_eq!(error(), 0, "stale EGL owner modified the GLX session");
            assert!((table.bind)(handle));
            (table.destroy)(newer);
            lock(&context).lose();
            blit(0, 0, 16, 16, 0, 0, 16, 16, 0x4000, 0x2600);
            assert_eq!(error(), 0x507);
            unbind();
        }
    }

    #[test]
    fn framebuffer_errors_preserve_out_of_memory_and_sticky_loss() {
        let mut c = Context::default();
        for (code, egl, gl) in [
            (g31_abi::NO_MEMORY, BAD_ALLOC, 0x505),
            (g31_abi::INVALID_LAYOUT, BAD_SURFACE, 0x502),
            (g31_abi::BUSY, BAD_SURFACE, 0x502),
            (-1, CONTEXT_LOST, 0x507),
        ] {
            assert_eq!(c.framebuffer_result(code), Err(egl));
            assert_eq!(gl_error(egl), gl);
            assert_eq!(c.lost, egl == CONTEXT_LOST);
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn first_draw_consumes_the_server_wait_only_for_its_actual_egl_owner() {
        type Draw = unsafe extern "C" fn(u32, i32, u32, Proc, i32);
        // SAFETY: both core sessions are retained through their unbinds.
        // The failed producer has no hardware object or native image.
        unsafe {
            let api = g31_abi::resolve(g31_core::g31_get_api_v1, CAP).unwrap();
            let table = &*(api.gl)();
            let owner = (table.create)(0x30a0, null_mut());
            assert!(!owner.is_null() && (table.bind)(owner));
            let context = Arc::new(Mutex::new(Context {
                shader: Some(Shader {
                    table,
                    handle: owner,
                }),
                client: 0x30a0,
                dependencies: vec![sync::failed_dependency(&*(api.interop)())],
                ..Default::default()
            }));
            CURRENT.with_borrow_mut(|slot| {
                assert!(slot.is_none());
                *slot = Some(Current {
                    display: 0,
                    context: context.clone(),
                    draw: None,
                    read: None,
                });
            });
            let draw = super::super::gl::proc(c"glDrawElementsInstancedARB");
            let error = (table.get_proc)(c"glGetError".as_ptr());
            assert!(!draw.is_null() && !error.is_null());
            let draw = std::mem::transmute::<Proc, Draw>(draw);
            let error = std::mem::transmute::<Proc, extern "C" fn() -> u32>(error);
            let other = (table.create)(0x30a2, null_mut());
            assert!(!other.is_null() && (table.bind)(other));
            // Invalid count ensures a forwarded call would report 0x501
            // without ever dereferencing client indices.
            draw(4, -1, 0x1403, null(), 1);
            assert_eq!(error(), 0);
            assert_eq!(lock(&context).dependencies.len(), 1);
            assert!(!lock(&context).lost);
            assert!((table.bind)(owner));
            (table.destroy)(other);
            draw(4, -1, 0x1403, null(), 1);
            assert_eq!(error(), 0x507);
            assert_eq!(error(), 0);
            assert!(lock(&context).dependencies.is_empty());
            assert!(lock(&context).lost);
            assert!(!(table.pending)());
            unbind();
        }
    }

    #[test]
    fn stale_egl_wrappers_leave_the_new_core_binding_and_both_error_slots_untouched() {
        use std::ffi::CStr;
        // SAFETY: no display or GPU is opened. Keep each token alive while
        // using its actual core table and the corresponding EGL wrappers.
        unsafe {
            let api = g31_abi::resolve(g31_core::g31_get_api_v1, CAP).unwrap();
            let table = &*(api.gl)();
            let handle = (table.create)(0x30a0, null_mut());
            assert!(!handle.is_null() && (table.bind)(handle));
            let old = Arc::new(Mutex::new(Context {
                shader: Some(Shader { table, handle }),
                client: 0x30a0,
                color: [3, 5, 7, 9],
                ..Default::default()
            }));
            CURRENT.with_borrow_mut(|slot| {
                assert!(slot.is_none());
                *slot = Some(Current {
                    display: 0,
                    context: old.clone(),
                    draw: None,
                    read: None,
                });
            });
            let proc = |name: &CStr| {
                let p = super::super::gl::proc(name);
                assert!(!p.is_null(), "missing EGL wrapper {name:?}");
                p
            };
            let core = |name: &CStr| {
                let p = super::super::gl::wrapped(table, name);
                assert!(!p.is_null(), "missing core entry point {name:?}");
                p
            };
            let color = std::mem::transmute::<Proc, extern "C" fn(f32, f32, f32, f32)>(proc(
                c"glClearColor",
            ));
            let clear = std::mem::transmute::<Proc, extern "C" fn(u32)>(proc(c"glClear"));
            let bind =
                std::mem::transmute::<Proc, extern "C" fn(u32, u32)>(proc(c"glBindFramebuffer"));
            let read = std::mem::transmute::<
                Proc,
                unsafe extern "C" fn(i32, i32, i32, i32, u32, u32, P),
            >(proc(c"glReadPixels"));
            let compute = std::mem::transmute::<Proc, extern "C" fn(u32, u32, u32)>(proc(
                c"glDispatchCompute",
            ));
            let finish = std::mem::transmute::<Proc, extern "C" fn()>(proc(c"glFinish"));
            #[cfg(target_os = "linux")]
            let draw = std::mem::transmute::<Proc, unsafe extern "C" fn(u32, i32, i32)>(proc(
                c"glDrawArrays",
            ));
            let error = std::mem::transmute::<Proc, extern "C" fn() -> u32>(core(c"glGetError"));
            let generate = std::mem::transmute::<Proc, unsafe extern "C" fn(i32, *mut u32)>(core(
                c"glGenFramebuffers",
            ));
            type Two = extern "C" fn(u32, u32);
            let begin = std::mem::transmute::<Proc, Two>(core(c"glBeginQuery"));
            let end = std::mem::transmute::<Proc, extern "C" fn(u32)>(core(c"glEndQuery"));
            let counter = std::mem::transmute::<Proc, Two>(core(c"glQueryCounter"));
            let check_foreign = || {
                counter(0, 0x8e28);
                assert_eq!(error(), 0);
                for mode in [0x88bf, 0x8c87] {
                    begin(mode, 0);
                    assert_eq!(error(), 0);
                    end(mode);
                    assert_eq!(error(), 0);
                }
            };
            // An owned primitive query must not drain a pending clear
            // when the default surface is absent.
            let mut id = 0;
            let names = std::mem::transmute::<Proc, unsafe extern "C" fn(i32, *mut u32)>(core(
                c"glGenQueries",
            ));
            names(1, &mut id);
            assert_eq!((table.clear_mask)(0x4000, 0), 0);
            begin(0x8c87, id);
            end(0x8c87);
            assert_eq!(error(), 0);
            assert!((table.pending)());
            (table.begin)(0);
            #[cfg(target_os = "linux")]
            {
                // An ordinary draw must not flush the preceding clear to a
                // missing surface. The invalid count is diagnosed by core.
                assert_eq!((table.clear_mask)(0x4000, 0), 0);
                draw(4, 0, -1);
                assert_eq!(error(), 0x501);
                assert!((table.pending)());
                (table.begin)(0);
            }
            let newer = (table.create)(0x30a2, null_mut());
            assert!(!newer.is_null() && (table.bind)(newer));
            check_foreign(); // stale EGL owner
            let mut fbo = 0;
            generate(1, &mut fbo);
            assert_ne!(fbo, 0);
            let mut pixel = [0x5au8; 4];
            color(1., 0., 1., 1.);
            bind(0x8d40, fbo);
            clear(0x4000);
            read(0, 0, 1, 1, 0x1908, 0x1401, pixel.as_mut_ptr().cast());
            compute(1, 1, 1);
            #[cfg(target_os = "linux")]
            draw(4, 0, -1);
            finish();
            assert_eq!(error(), 0);
            assert!(!(table.pending)());
            assert!(!(frames(table).bound)(false));
            assert_eq!(pixel, [0x5a; 4]);
            assert_eq!(lock(&old).color, [3, 5, 7, 9]);
            assert_eq!(lock(&old).error, 0);
            lock(&old).lose();
            assert!(matches!(bound(null_mut()), Err(BAD_MATCH)));
            bind(0x8d40, fbo);
            finish();
            assert_eq!(error(), 0);
            assert!((table.bind)(handle));
            counter(0, 0x8e28);
            assert_eq!(error(), 0x507);
            #[cfg(target_os = "linux")]
            {
                draw(4, 0, -1);
                assert_eq!(error(), 0x507, "a lost context must stop before core draw");
            }
            bind(0x8d40, 0);
            assert_eq!(error(), 0x507);
            assert_eq!(error(), 0);
            unbind();
            assert!((table.bind)(newer));
            check_foreign(); // no EGL binding
            assert!((table.unbind)(newer));
            (table.destroy)(newer);
        }
    }

    #[test]
    fn lifetime_and_rebinding() {
        let a = Arc::new(0);
        let b = a.clone();
        assert!(busy(&a, None));
        assert!(!busy(&a, Some(&b)));
        drop(b);
        assert!(!busy(&a, None));
        let key = get_display(SURFACELESS, null_mut()).unwrap();
        assert_eq!(get_display(SURFACELESS, null_mut()), Ok(key));
        assert_eq!(
            make_current(
                key,
                std::ptr::dangling_mut::<u8>().cast(),
                null_mut(),
                null_mut()
            ),
            Err(BAD_MATCH)
        );
        assert_eq!(
            make_current(null_mut(), null_mut(), null_mut(), null_mut()),
            Err(BAD_DISPLAY)
        );
        assert!(make_current(key, null_mut(), null_mut(), null_mut()).is_ok());
    }
}
