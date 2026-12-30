//! GLVND dispatch remains responsible for thread-to-vendor routing. Each
//! direct context owns its local state, with a stable cross-display handle
//! and a separate, server-assigned GLX protocol XID.
use super::{
    P, Proc,
    config::{self, Config},
    drawable::{self, Drawable, Xid},
    x11::{Client, Screen, Visual, client, lock},
};
use std::{
    cell::RefCell,
    ffi::c_ulong,
    ptr::{null, null_mut},
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicBool, Ordering},
    },
};
use x11rb::{
    connection::Connection,
    protocol::{glx, xproto},
};
pub(super) mod texture_copy;

const RGBA_TYPE: u32 = 0x8014;
const INVALID_OPERATION: u32 = 0x502;
const INVALID_VALUE: u32 = 0x501;
const CONTEXT_LOST: u32 = 0x507;
const COLOR_BUFFER_BIT: u32 = 0x4000;

struct State {
    color: [u8; 4],
    lost: bool,
    record_error: extern "C" fn(u32),
    poll_draw: Option<Weak<Mutex<Drawable>>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SyncPoint {
    Flush,
    Finish,
    Switch,
}

impl State {
    fn fail(&mut self, error: u32) {
        self.lost |= error == CONTEXT_LOST;
        (self.record_error)(error)
    }

    /// Transform feedback submits its JS1 jobs immediately, even if raster
    /// discard leaves no queued color work. Complete those jobs on an
    /// explicit finish, a context switch, or before a dependent raster pass.
    fn submit(
        &mut self,
        point: SyncPoint,
        pending: bool,
        storage: impl FnOnce() -> u32,
        draw: impl FnOnce() -> Result<(), u32>,
    ) -> bool {
        if self.lost {
            return point == SyncPoint::Switch;
        }
        if (point != SyncPoint::Flush || pending) && storage() != 0 {
            self.fail(CONTEXT_LOST);
        } else if pending && let Err(error) = draw() {
            self.fail(error);
        } else {
            return true;
        }
        // Device loss is terminal, but must never pin the old binding
        // forever. Recoverable errors leave it current for a later retry.
        point == SyncPoint::Switch && self.lost
    }
}

struct Shared {
    api: &'static g31_abi::GlApi,
    handle: P,
}

// SAFETY: application commands use the core's thread-local binding. The
// GLX context permits only one active thread, and all sharing operations
// retain the source context through the call.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}
impl Shared {
    fn unbind(&self) -> bool {
        // SAFETY: this Shared keeps its expected context live. If EGL has
        // since replaced our binding, the core leaves that binding intact.
        unsafe { (self.api.unbind)(self.handle) }
    }
    fn current(&self) -> bool {
        // SAFETY: the external GLX reference pins this exact core handle.
        unsafe { (self.api.is_current)(self.handle) }
    }
    fn frame(&self) -> &'static g31_abi::FrameApi {
        // SAFETY: the shared core's negotiated FRAMEBUFFER feature
        // guarantees this resident, non-null table for the DSO lifetime.
        unsafe { &*(self.api.framebuffer)() }
    }
}
impl Drop for Shared {
    fn drop(&mut self) {
        // SAFETY: current GLX bindings retain their context through unbind.
        unsafe {
            (self.api.destroy)(self.handle);
        }
    }
}

pub struct Context {
    gl: Shared,
    owner: Weak<Client>,
    screen: Arc<Screen>,
    config_index: usize,
    xid: u32,
    bound: AtomicBool,
    state: Mutex<State>,
}
impl Drop for Context {
    fn drop(&mut self) {
        if let Some(client) = self.owner.upgrade()
            && let Some(_live) = client.subscriptions.connected()
            && let Ok(req) = glx::destroy_context(&client.conn, self.xid)
        {
            let _ = req.check();
        }
    }
}

struct Current {
    context: Arc<Context>,
    draw: Arc<Mutex<Drawable>>,
    read: Arc<Mutex<Drawable>>,
}
impl Drop for Current {
    fn drop(&mut self) {
        self.context.bound.store(false, Ordering::Release);
    }
}

thread_local! {static CURRENT:RefCell<Option<Current>>=const {RefCell::new(None)};}

fn lookup(c: &Client, p: P) -> Option<Arc<Context>> {
    lock(&c.contexts).get(&(p as usize)).cloned()
}

pub fn supported(cfg: &Config) -> bool {
    cfg.get(config::RENDER).unwrap_or(0) & 1 == 1
        && cfg.get(6) == Some(0)
        && [8, 9, 10].iter().all(|k| cfg.get(*k) == Some(8))
        && matches!(cfg.get(11), Some(0 | 8))
        && cfg.get(100_000).unwrap_or(0) == 0
        && matches!(
            (cfg.get(12), cfg.get(13)),
            (Some(0), Some(0)) | (Some(24), Some(8))
        )
}

enum Create<'a> {
    Visual,
    Config,
    Attributes(&'a [[u32; 2]]),
}
pub fn diagnostic() -> bool {
    std::env::var_os("G31_DIAGNOSTIC").as_deref() == Some(std::ffi::OsStr::new("1"))
}

fn validate_attributes(input: &[[u32; 2]], profile_supported: bool) -> bool {
    let (mut major, mut minor, mut profile) = (1, 0, 1);
    for &[key, value] in input {
        match key {
            0x2091 => major = value,
            0x2092 => minor = value,
            0x2094 if value == 0 => {}
            0x9126 if profile_supported => profile = value,
            _ => return false,
        }
    }
    // OpenGL profiles do not affect requests below 3.2. Never silently
    // downgrade a 3.2/3.3 compatibility request to a lower version.
    matches!((major, minor), (1, 0..=5) | (2, 0..=1) | (3, 0..=3))
        && ((major, minor) < (3, 2) || profile == 1)
}

fn create(
    c: &Arc<Client>,
    screen: Arc<Screen>,
    i: usize,
    share: P,
    request: Create<'_>,
) -> Option<P> {
    let render = screen.render.as_ref()?;
    if !diagnostic() {
        return None;
    }
    let cfg = &screen.configs[i];
    if !supported(cfg) {
        return None;
    }
    let shared = if share.is_null() {
        None
    } else {
        let parent = lookup(c, share)?;
        if !Arc::ptr_eq(&parent.screen, &screen) {
            return None;
        }
        Some(parent)
    };
    let share_id = shared.as_ref().map_or(0, |ctx| ctx.xid);
    let share = shared.as_ref().map_or(null_mut(), |ctx| ctx.gl.handle);
    // SAFETY: the screen requires SHADER_OBJECTS. All shared handles are
    // obtained from this same screen and remain live until creation returns.
    let api = unsafe { (render.api.gl)().as_ref() }?;
    let (major, minor) = match &request {
        Create::Attributes(attrs) => {
            let mut version = (1, 0);
            for &[k, v] in *attrs {
                match k {
                    0x2091 => version.0 = v,
                    0x2092 => version.1 = v,
                    _ => {}
                }
            }
            version
        }
        _ => (1, 0),
    };
    let selector = g31_abi::context_selector(0x30a2, major, minor);
    let handle = unsafe { (api.create)(selector, share) };
    if handle.is_null() {
        return None;
    }
    let gl = Shared { api, handle };
    // SAFETY: the direct G31 render file and its new GL session are live.
    if !unsafe { (gl.frame().associate)(gl.handle, render.handle) } {
        return None;
    }
    let xid = c.conn.generate_id().ok()?;
    let mut map = lock(&c.contexts);
    map.try_reserve(1).ok()?;
    match request {
        Create::Visual => glx::create_context(
            &c.conn,
            xid,
            cfg.visual,
            screen.index as u32,
            share_id,
            true,
        ),
        Create::Config => glx::create_new_context(
            &c.conn,
            xid,
            cfg.id,
            screen.index as u32,
            RGBA_TYPE,
            share_id,
            true,
        ),
        Create::Attributes(pairs) => glx::create_context_attribs_arb(
            &c.conn,
            xid,
            cfg.id,
            screen.index as u32,
            share_id,
            true,
            pairs.as_flattened(),
        ),
    }
    .ok()?
    .check()
    .ok()?;
    let context = Arc::new(Context {
        gl,
        owner: Arc::downgrade(c),
        screen,
        config_index: i,
        xid,
        bound: AtomicBool::new(false),
        state: Mutex::new(State {
            color: [0; 4],
            lost: false,
            record_error: api.record_error,
            poll_draw: None,
        }),
    });
    if !glx::is_direct(&c.conn, xid).ok()?.reply().ok()?.is_direct {
        return None;
    }
    let key = super::handles::allocate()?;
    map.insert(key, context);
    Some(key as P)
}

extern "C" fn new_context(d: P, config: P, ty: i32, share: P, direct: i32) -> P {
    if direct == 0 || ty as u32 != RGBA_TYPE {
        return null_mut();
    }
    let Some(c) = client(d) else {
        return null_mut();
    };
    let Some((screen, i)) = c.config(config) else {
        return null_mut();
    };
    create(&c, screen, i, share, Create::Config).unwrap_or(null_mut())
}

unsafe extern "C" fn attributes(d: P, config: P, share: P, direct: i32, p: *const i32) -> P {
    if direct == 0 {
        return null_mut();
    }
    let Some(c) = client(d) else {
        return null_mut();
    };
    let Some((screen, i)) = c.config(config) else {
        return null_mut();
    };
    if !screen.supports(b"GLX_ARB_create_context") {
        return null_mut();
    }
    // SAFETY: glXCreateContextAttribsARB requires terminated key/value pairs.
    let Some(attrs) = (unsafe { config::attributes(p, false) }) else {
        return null_mut();
    };
    if !validate_attributes(&attrs, screen.supports(b"GLX_ARB_create_context_profile")) {
        return null_mut();
    }
    create(&c, screen, i, share, Create::Attributes(&attrs)).unwrap_or(null_mut())
}

unsafe extern "C" fn legacy_context(d: P, v: *const Visual, share: P, direct: i32) -> P {
    if direct == 0 {
        return null_mut();
    }
    // SAFETY: glXCreateContext borrows a live XVisualInfo.
    let Some(v) = (unsafe { v.as_ref() }) else {
        return null_mut();
    };
    let Some(c) = client(d) else {
        return null_mut();
    };
    let Some(screen) = c.screen(v.screen) else {
        return null_mut();
    };
    let Some(i) = screen
        .configs
        .iter()
        .position(|cfg| supported(cfg) && cfg.visual != 0 && u64::from(cfg.visual) == v.visualid)
    else {
        return null_mut();
    };
    create(&c, screen, i, share, Create::Visual).unwrap_or(null_mut())
}

extern "C" fn destroy(d: P, p: P) {
    let Some(c) = client(d) else { return };
    let old = lock(&c.contexts).remove(&(p as usize));
    drop(old);
}

extern "C" fn is_direct(d: P, p: P) -> i32 {
    let Some(c) = client(d) else { return 0 };
    let Some(context) = lookup(&c, p) else {
        return 0;
    };
    i32::from(
        glx::is_direct(&c.conn, context.xid)
            .ok()
            .and_then(|q| q.reply().ok())
            .is_some_and(|r| r.is_direct),
    )
}

unsafe extern "C" fn query(d: P, p: P, key: i32, out: *mut i32) -> i32 {
    if out.is_null() {
        return 6;
    }
    let Some(c) = client(d) else { return 1 };
    let Some(ctx) = lookup(&c, p) else { return 5 };
    let Some(reply) = glx::query_context(&c.conn, ctx.xid)
        .ok()
        .and_then(|q| q.reply().ok())
    else {
        return 5;
    };
    let value = reply
        .attribs
        .as_chunks::<2>()
        .0
        .iter()
        .find_map(|&[k, v]| (k == key as u32).then_some(v));
    let Some(v) = value else { return 2 };
    // SAFETY: caller supplies one writable GLX integer.
    unsafe { out.write(v as i32) }
    0
}

extern "C" fn copy(d: P, src: P, dst: P, mask: c_ulong) {
    let Some(c) = client(d) else { return };
    let (Some(src), Some(dst)) = (lookup(&c, src), lookup(&c, dst)) else {
        return;
    };
    if !Arc::ptr_eq(&src.screen, &dst.screen) || dst.bound.load(Ordering::Acquire) {
        return;
    }
    // Current contexts are direct. Only the locally maintained color group
    // contains mutable GL attributes. Never ask the server to render.
    if mask & c_ulong::from(COLOR_BUFFER_BIT) != 0 {
        let color = lock(&src.state).color;
        lock(&dst.state).color = color;
    }
}

fn bind(d: P, draw: Xid, read: Xid, p: P) -> Option<()> {
    // Submit work from the previous matching binding before switching
    // either the context or the draw target. Never flush a newer EGL owner.
    if !CURRENT.with_borrow(|slot| {
        slot.as_ref().is_none_or(|current| {
            !current.context.gl.current()
                || current.context.owner.upgrade().is_none_or(|owner| {
                    let mut state = lock(&current.context.state);
                    realize(&owner, current, &mut state, SyncPoint::Switch)
                })
        })
    }) {
        return None;
    }
    if p.is_null() {
        if draw != 0 || read != 0 {
            return None;
        }
        return CURRENT.with_borrow_mut(|slot| {
            if let Some(current) = slot {
                // Even after a cross-API replacement the stale GLX TLS
                // owner must be released to allow thread migration.
                current.context.gl.unbind();
            }
            *slot = None;
            Some(())
        });
    }
    let c = client(d)?;
    let context = lookup(&c, p)?;
    if lock(&context.state).lost {
        return None;
    }
    let target = |xid: Xid| {
        drawable::lookup(
            &c,
            &context.screen,
            &context.screen.configs[context.config_index],
            xid.try_into().ok()?,
        )
    };
    let back = target(draw)?;
    let pin = lock(&context.state).poll_draw.clone();
    if !super::present::available_to(&pin, &back) {
        return None;
    }
    let [width, height] = {
        let mut draw = lock(&back);
        if !draw.targets.available(&context) {
            return None;
        }
        draw.resize(&c)?;
        draw.extent
    };
    let zs = context.screen.configs[context.config_index].get(12) == Some(24);
    let front = if read == draw {
        back.clone()
    } else {
        let target = target(read)?;
        if !lock(&target).targets.available(&context) {
            return None;
        }
        target
    };
    CURRENT.with_borrow_mut(|slot| {
        if let Some(current) = slot
            && Arc::ptr_eq(&current.context, &context)
        {
            // Another client API may have changed the active core context
            // on this thread since the previous GLX bind.
            if !unsafe { (context.gl.api.bind)(context.gl.handle) } {
                return None;
            }
            if pin.is_none() {
                (context.gl.api.configure)(width.into(), height.into(), zs);
            }
            current.draw = back;
            current.read = front;
            return Some(());
        }
        if context.bound.swap(true, Ordering::AcqRel) {
            return None;
        }
        // SAFETY: the new binding is exclusively reserved on this thread.
        // A failed bind leaves both previous GLX and core bindings intact.
        if !unsafe { (context.gl.api.bind)(context.gl.handle) } {
            context.bound.store(false, Ordering::Release);
            return None;
        }
        if pin.is_none() {
            (context.gl.api.configure)(width.into(), height.into(), zs);
        }
        *slot = Some(Current {
            context,
            draw: back,
            read: front,
        });
        Some(())
    })
}

extern "C" fn make_context_current(d: P, draw: Xid, read: Xid, p: P) -> i32 {
    i32::from(bind(d, draw, read, p).is_some())
}
extern "C" fn make_current(d: P, draw: Xid, p: P) -> i32 {
    make_context_current(d, draw, draw, p)
}

fn with_current<T: Default>(f: impl FnOnce(&Arc<Client>, &Current, &mut State) -> T) -> T {
    CURRENT.with_borrow(|slot| {
        let Some(cur) = slot else { return T::default() };
        if !cur.context.gl.current() {
            return T::default();
        }
        let Some(c) = cur.context.owner.upgrade() else {
            return T::default();
        };
        let mut state = lock(&cur.context.state);
        if state.lost {
            state.fail(CONTEXT_LOST);
            return T::default();
        }
        f(&c, cur, &mut state)
    })
}

fn realize(c: &Arc<Client>, current: &Current, state: &mut State, point: SyncPoint) -> bool {
    let gl = &current.context.gl;
    let mut pending = (gl.api.pending)();
    let ok = state.submit(
        point,
        pending,
        || (gl.api.finish_compute)(),
        || {
            // Storage completion may have retired the only outstanding
            // pass on a detached user FBO. Do not acquire or initialize a
            // default drawable for work which never targeted it.
            pending = (gl.api.pending)();
            if !pending {
                return Ok(());
            }
            let fb = gl.frame();
            if (fb.bound)(false) {
                super::present::flush_result((fb.flush)())
            } else {
                lock(&current.draw).flush(c, gl.api, &current.context)
            }
        },
    );
    if ok && !state.lost {
        if !pending {
            lock(&current.draw).targets.retired(&current.context);
        }
        state.poll_draw = None;
    }
    ok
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
    with_current(|c, current, state| {
        if let Err(error) = request.validate() {
            return state.fail(error);
        }
        if request.mask == 0 || !realize(c, current, state, SyncPoint::Finish) {
            return;
        }
        let zs = mask & 0x500 != 0;
        // SAFETY: the GLX context retains both drawables and the screen.
        // Keep the same Present back images pinned through completion.
        let result = unsafe {
            g31_abi::blit::submit(
                current.context.gl.frame(),
                request,
                Some(&current.read),
                Some(&current.draw),
                |d| d.blit_target(c, zs),
                |d| d.blit_complete(zs),
            )
        };
        if result != 0 {
            state.fail(result);
        }
    })
}

impl State {
    fn switch_fbo(&mut self, bind: impl FnOnce() -> Option<i32>) -> bool {
        if self.poll_draw.is_some() {
            return false;
        }
        let Some(rc) = bind() else { return false };
        if let Err(e) = super::present::flush_result(rc) {
            self.fail(e);
        }
        true
    }
}

extern "C" fn bind_framebuffer(target: u32, id: u32) {
    with_current(|c, current, state| {
        if state.switch_fbo(|| {
            g31_abi::FrameHandoff::resident()?.switch(current.context.gl.frame(), target, id)
        }) {
            return;
        }
        if !realize(c, current, state, SyncPoint::Flush) {
            return;
        }
        (current.context.gl.frame().bind)(target, id)
    })
}

extern "C" fn flush() {
    with_current(|c, current, state| {
        realize(c, current, state, SyncPoint::Flush);
    })
}

extern "C" fn finish() {
    with_current(|c, current, state| {
        realize(c, current, state, SyncPoint::Finish);
    })
}

pub(super) fn query_result(pending: bool, wait: bool) -> bool {
    with_current(|c, cur, state| {
        if !pending {
            return true;
        }
        if wait {
            return realize(c, cur, state, SyncPoint::Flush);
        }
        // SAFETY: resolve the optional tail on the live vendor rather
        // than widening an old or foreign GL dispatch table.
        let Some(query) = g31_abi::core(super::REQUIRED)
            .and_then(|api| unsafe { api.gl_occlusion() })
            .filter(|q| std::ptr::eq(&q.base, cur.context.gl.api))
        else {
            state.fail(INVALID_OPERATION);
            return false;
        };
        let status = if (cur.context.gl.frame().bound)(false) {
            // SAFETY: the bound FBO owns all attachments.
            let rc = unsafe { (query.poll)(null_mut(), null_mut(), 0, 0, 0, 0, null_mut(), false) };
            super::present::poll_result(rc)
        } else {
            match cur.draw.try_lock() {
                Ok(mut draw) => {
                    let status = draw.poll_query(c, query, &cur.context);
                    if status.is_ok() && draw.targets.available(&cur.context) {
                        state.poll_draw = draw.targets.polling().then(|| Arc::downgrade(&cur.draw));
                    }
                    status
                }
                Err(std::sync::TryLockError::WouldBlock) => Ok(()),
                Err(std::sync::TryLockError::Poisoned(_)) => Err(CONTEXT_LOST),
            }
        };
        if let Err(e) = status {
            state.fail(e);
            return false;
        }
        true
    })
}

// Defer symbol selection to the resident core. Empty or older tables
// cannot acquire an entry point merely because the vendor has a wrapper.
pub(super) fn wrap_query(name: &[u8], target: Proc) -> Proc {
    if target.is_null() {
        return target;
    }
    macro_rules! timed {
        (($($arg:ident),+), $boundary:expr) => {{
            type Call = extern "C" fn($(timed!(@word $arg)),+);
            static CALL: std::sync::OnceLock<Call> = std::sync::OnceLock::new();
            // SAFETY: the match arm selects the precise resident GL symbol.
            CALL.get_or_init(|| unsafe { std::mem::transmute::<Proc, Call>(target) });
            extern "C" fn invoke($($arg: u32),+) {
                if with_current(|c, cur, s| !$boundary || realize(c, cur, s, SyncPoint::Finish))
                    && let Some(call) = CALL.get()
                {
                    call($($arg),+)
                }
            }
            invoke as Proc
        }};
        (@word $arg:ident)=>{u32};
    }
    match name {
        b"glBeginQuery" => timed!((mode, id), mode == 0x88bf),
        b"glEndQuery" => timed!((mode), mode == 0x88bf),
        b"glQueryCounter" => timed!((id, mode), mode == 0x8e28),
        _ => target,
    }
}

extern "C" fn swap(d: P, xid: Xid) {
    let Some(c) = client(d) else { return };
    with_current(|owner, current, state| {
        if !Arc::ptr_eq(&c, owner) {
            return state.fail(INVALID_OPERATION);
        }
        if !realize(&c, current, state, SyncPoint::Flush) {
            return;
        }
        let mut target = lock(&current.draw);
        if u64::from(target.xid) != xid || target.swap(&c).is_none() {
            state.fail(INVALID_OPERATION)
        }
    })
}

extern "C" fn wait_gl() {
    with_current(|c, current, state| {
        if realize(c, current, state, SyncPoint::Finish) && c.conn.flush().is_err() {
            state.fail(INVALID_OPERATION)
        }
    })
}
extern "C" fn wait_x() {
    with_current(|c, _, state| {
        if xproto::get_input_focus(&c.conn)
            .ok()
            .and_then(|r| r.reply().ok())
            .is_none()
        {
            state.fail(INVALID_OPERATION)
        }
    })
}

extern "C" fn use_font(font: Xid, first: i32, count: i32, _base: i32) {
    with_current(|c, _, state| {
        if first < 0 || count < 0 || first.checked_add(count).is_none() {
            return state.fail(INVALID_VALUE);
        }
        if count == 0 {
            return;
        }
        let Ok(id) = u32::try_from(font) else {
            return state.fail(INVALID_VALUE);
        };
        if xproto::query_font(&c.conn, id)
            .ok()
            .and_then(|r| r.reply().ok())
            .is_none()
        {
            return state.fail(INVALID_VALUE);
        }
        // Bitmap display lists require the compatibility frontend. Do not
        // create bogus empty lists or send an indirect rendering request.
        state.fail(INVALID_OPERATION)
    })
}

extern "C" fn clear_color(r: f32, g: f32, b: f32, a: f32) {
    with_current(|_, current, s| {
        s.color = [r, g, b, a].map(|v| (v.clamp(0., 1.) * 255.).round_ties_even() as u8);
        current.context.gl.api.clear_color([r, g, b, a]);
    })
}
extern "C" fn clear(mask: u32) {
    with_current(|_, current, s| {
        if mask & !(COLOR_BUFFER_BIT | 0x100 | 0x400) != 0 {
            return s.fail(INVALID_VALUE);
        }
        let error = (current.context.gl.api.clear_mask)(mask, u32::from_le_bytes(s.color));
        if error != 0 {
            s.fail(error)
        }
    })
}
unsafe extern "C" fn read_pixels(x: i32, y: i32, w: i32, h: i32, format: u32, ty: u32, out: P) {
    with_current(|c, current, s| {
        if !realize(c, current, s, SyncPoint::Flush) {
            return;
        }
        let fb = current.context.gl.frame();
        if (fb.bound)(true) {
            // SAFETY: forwards the unmodified GL readback arguments.
            return unsafe { (fb.read)(x, y, w, h, format, ty, out) };
        }
        if w < 0 || h < 0 {
            return s.fail(INVALID_VALUE);
        }
        let request = g31_abi::pixel::Request {
            rect: [x, y, w, h],
            format,
            ty,
            data: out,
        };
        // SAFETY: GL supplies an output array or a PBO byte offset.
        if let Err(error) = unsafe { lock(&current.read).read(c, current.context.gl.api, request) }
        {
            s.fail(error)
        }
    })
}

pub fn proc(name: &[u8]) -> Proc {
    match name {
        b"glXCopyContext" => copy as Proc,
        b"glXCreateContext" => legacy_context as Proc,
        b"glXCreateNewContext" => new_context as Proc,
        b"glXCreateContextAttribsARB" => attributes as Proc,
        b"glXDestroyContext" => destroy as Proc,
        b"glXIsDirect" => is_direct as Proc,
        b"glXMakeCurrent" => make_current as Proc,
        b"glXMakeContextCurrent" => make_context_current as Proc,
        b"glXQueryContext" => query as Proc,
        b"glXSwapBuffers" => swap as Proc,
        b"glXUseXFont" => use_font as Proc,
        b"glXWaitGL" => wait_gl as Proc,
        b"glXWaitX" => wait_x as Proc,
        b"glClearColor" => clear_color as Proc,
        b"glClear" => clear as Proc,
        b"glFlush" => flush as Proc,
        b"glFinish" => finish as Proc,
        b"glBlitFramebuffer" | b"glBlitFramebufferEXT" => blit_framebuffer as Proc,
        b"glBindFramebuffer" | b"glBindFramebufferEXT" => bind_framebuffer as Proc,
        b"glReadPixels" => read_pixels as Proc,
        _ => null(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn framebuffer_switch_only_retries_when_the_extension_declines() {
        use std::cell::Cell;
        thread_local! {static ERROR:Cell<u32>=const {Cell::new(0)};}
        extern "C" fn record(error: u32) {
            ERROR.set(error);
        }
        assert_eq!(proc(b"glBindFramebuffer"), bind_framebuffer as Proc);
        assert_eq!(proc(b"glBindFramebufferEXT"), bind_framebuffer as Proc);
        let mut state = State {
            color: [0; 4],
            lost: false,
            record_error: record,
            poll_draw: Some(Weak::new()),
        };
        assert!(!state.switch_fbo(|| panic!("drawable poll still active")));
        assert!(state.poll_draw.take().is_some());
        assert!(!state.switch_fbo(|| None));
        for (status, error) in [
            (0, 0),
            (g31_abi::NO_MEMORY, 0x505),
            (g31_abi::INVALID_LAYOUT, INVALID_OPERATION),
            (-1, CONTEXT_LOST),
        ] {
            // A handled error must not enter realize() or legacy bind.
            assert!(state.switch_fbo(|| Some(status)));
            assert_eq!(ERROR.replace(0), error);
            assert_eq!(state.lost, status == -1);
        }
    }

    #[test]
    fn pure_feedback_flush_is_nonblocking_but_finish_wait_and_switch_drain() {
        use std::cell::Cell;
        assert_eq!(proc(b"glFlush"), flush as Proc);
        assert_eq!(proc(b"glFinish"), finish as Proc);
        assert_eq!(proc(b"glXWaitGL"), wait_gl as Proc);
        extern "C" fn record(_: u32) {}
        let mut state = State {
            color: [0; 4],
            lost: false,
            record_error: record,
            poll_draw: None,
        };
        let jobs = Cell::new(0);
        let retire = || {
            jobs.set(jobs.get() + 1);
            0
        };
        assert!(state.submit(SyncPoint::Flush, false, retire, || unreachable!()));
        assert_eq!(jobs.get(), 0);
        for point in [SyncPoint::Finish, SyncPoint::Switch] {
            let before = jobs.get();
            assert!(state.submit(point, false, retire, || unreachable!()));
            assert_eq!(jobs.get(), before + 1);
        }
        let submitted = Cell::new(false);
        assert!(state.submit(SyncPoint::Flush, true, retire, || {
            assert_eq!(jobs.get(), 3);
            submitted.set(true);
            Ok(())
        }));
        assert!(submitted.get() && !state.lost);
    }

    #[test]
    fn storage_fault_prevents_raster_and_x_wait_but_allows_detaching_lost_bindings() {
        use std::cell::Cell;
        thread_local! {static ERROR:Cell<u32>=const{Cell::new(0)};}
        extern "C" fn record(error: u32) {
            ERROR.set(error);
        }
        let mut state = State {
            color: [0; 4],
            lost: false,
            record_error: record,
            poll_draw: None,
        };
        let x_wait = state.submit(SyncPoint::Finish, false, || CONTEXT_LOST, || unreachable!());
        assert!(!x_wait && state.lost);
        assert_eq!(ERROR.replace(0), CONTEXT_LOST);
        assert!(!state.submit(
            SyncPoint::Finish,
            true,
            || unreachable!(),
            || unreachable!()
        ));
        assert!(state.submit(
            SyncPoint::Switch,
            true,
            || unreachable!(),
            || unreachable!()
        ));
        let mut old = State {
            color: [0; 4],
            lost: false,
            record_error: record,
            poll_draw: None,
        };
        // A recoverable allocation error keeps the previous context bound.
        assert!(!old.submit(
            SyncPoint::Switch,
            true,
            || 0,
            || super::super::present::flush_result(g31_abi::NO_MEMORY)
        ));
        assert!(!old.lost);
        assert_eq!(ERROR.replace(0), 0x505);
        // A later failed transform-feedback fence never flushes the draw or
        // reuses its partial results while still permitting a new owner.
        assert!(old.submit(SyncPoint::Switch, true, || CONTEXT_LOST, || unreachable!()));
        assert!(old.lost);
        assert_eq!(ERROR.get(), CONTEXT_LOST);
    }

    #[test]
    fn blit_aliases_are_routed_before_core_only_procs_and_loss_is_sticky() {
        assert_eq!(proc(b"glBlitFramebuffer"), blit_framebuffer as Proc);
        assert_eq!(proc(b"glBlitFramebufferEXT"), blit_framebuffer as Proc);
        // With no GLX context these entry points cannot open a display.
        blit_framebuffer(0, 0, 7, 8, 0, 0, 7, 8, 0x4000, 0x2600);
        extern "C" fn record(_: u32) {}
        let mut state = State {
            color: [0; 4],
            lost: false,
            record_error: record,
            poll_draw: None,
        };
        state.fail(INVALID_OPERATION);
        assert!(!state.lost);
        state.fail(CONTEXT_LOST);
        state.fail(INVALID_VALUE);
        assert!(state.lost);
    }

    #[test]
    fn version_and_profile_request_must_not_be_downgraded() {
        let req = |minor, mask| [[0x2091, 3], [0x2092, minor], [0x9126, mask]];
        assert!(validate_attributes(&req(1, 2), true));
        assert!(validate_attributes(&req(3, 1), true));
        assert!(!validate_attributes(&req(2, 2), true));
        assert!(!validate_attributes(&req(3, 2), true));
        assert!(!validate_attributes(&req(3, 3), true));
        assert!(!validate_attributes(&req(3, 1), false));
        assert!(!validate_attributes(&req(4, 1), true));
        assert!(!validate_attributes(&[[0x2094, 4]], true));
    }
    #[test]
    fn stale_glx_unbind_cannot_erase_the_new_egl_session() {
        // SAFETY: the test obtains the resident table directly and
        // transfers each newly allocated session to one Shared owner.
        let api =
            unsafe { g31_abi::resolve(g31_core::g31_get_api_v1, super::super::REQUIRED) }.unwrap();
        let gl = unsafe { (api.gl)().as_ref() }.unwrap();
        let session = |client| Shared {
            api: gl,
            handle: unsafe { (gl.create)(client, null_mut()) },
        };
        let desktop = session(0x30a2);
        let es = session(0x30a0);
        assert!(!desktop.handle.is_null() && !es.handle.is_null());
        // SAFETY: both owners remain live throughout these calls.
        unsafe {
            assert!((gl.bind)(desktop.handle));
            assert!((gl.bind)(es.handle));
        }
        assert!(!desktop.unbind());
        // No GLX owner remains. Neither timer nor primitive wrappers
        // may apply an operation to EGL's new thread-local core binding.
        unsafe {
            let get = |name: &std::ffi::CStr| {
                let p = wrap_query(name.to_bytes(), (gl.get_proc)(name.as_ptr()));
                assert!(!p.is_null());
                p
            };
            type Two = extern "C" fn(u32, u32);
            let begin = std::mem::transmute::<Proc, Two>(get(c"glBeginQuery"));
            let end = std::mem::transmute::<Proc, extern "C" fn(u32)>(get(c"glEndQuery"));
            let counter = std::mem::transmute::<Proc, Two>(get(c"glQueryCounter"));
            let error = std::mem::transmute::<Proc, extern "C" fn() -> u32>(get(c"glGetError"));
            counter(0, 0x8e28);
            assert_eq!(error(), 0);
            for mode in [0x88bf, 0x8c87] {
                begin(mode, 0);
                assert_eq!(error(), 0);
                end(mode);
                assert_eq!(error(), 0);
            }
        }
        assert!(es.unbind());
        assert!(!es.unbind());
    }
}
