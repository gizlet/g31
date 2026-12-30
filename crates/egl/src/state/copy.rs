//! Texture copies use GL coordinates and an ordered, pinned read target.
//! No client pixel pointer or pack/unpack buffer participates.
use super::*;
use g31_abi::{FrameCopy, FrameReplay, copy::Request};

thread_local! {
    static EPOCH:Cell<u64>=const{Cell::new(0)};
    static LOCKED:Cell<bool>=const{Cell::new(false)};
}

pub(super) fn rebound() {
    EPOCH.set(EPOCH.get().wrapping_add(1));
}

// Re-entering make-current or release-thread here would recursively
// flush a context or drawable whose mutex is held by this same thread.
pub(crate) fn locked() -> bool {
    LOCKED.get()
}
struct Guard;
impl Guard {
    fn enter() -> Self {
        LOCKED.set(true);
        Self
    }
}
impl Drop for Guard {
    fn drop(&mut self) {
        LOCKED.set(false);
    }
}

struct Binding {
    epoch: u64,
    context: Weak<Mutex<Context>>,
    read: Option<Weak<Mutex<Surface>>>,
    draw: Option<Weak<Mutex<Surface>>>,
}
impl Binding {
    fn snapshot(c: &Current) -> Self {
        Self {
            epoch: EPOCH.get(),
            context: Arc::downgrade(&c.context),
            read: c.read.as_ref().map(Arc::downgrade),
            draw: c.draw.as_ref().map(Arc::downgrade),
        }
    }
    fn matches(&self, c: &Current) -> bool {
        self.epoch == EPOCH.get()
            && self.context.as_ptr() == Arc::as_ptr(&c.context)
            && self.read.as_ref().map(Weak::as_ptr) == c.read.as_ref().map(Arc::as_ptr)
            && self.draw.as_ref().map(Weak::as_ptr) == c.draw.as_ref().map(Arc::as_ptr)
    }
}

#[cfg(test)]
mod tests;

fn extension() -> Option<&'static FrameCopy> {
    if let Some(table) = replay() {
        return Some(&table.base);
    }
    #[cfg(test)]
    if let Some(api) = tests::PROVIDER.get() {
        // SAFETY: the fixture retains the same resident table contract.
        return unsafe { api.frame_copy() };
    }
    // SAFETY: the negotiated core and its nested tables are resident.
    unsafe { api().ok()?.frame_copy() }
}

// Only the resident ABI is cached. Context ownership and the current
// drawable are thread-local and can change on every invocation.
fn replay() -> Option<&'static FrameReplay> {
    #[cfg(test)]
    if let Some(api) = tests::PROVIDER.get() {
        // SAFETY: this fixture also negotiates the full replay prefix.
        return unsafe { api.frame_replay() };
    }
    static TABLE: std::sync::OnceLock<Option<&'static FrameReplay>> = std::sync::OnceLock::new();
    // SAFETY: core and its negotiated extension are process-resident.
    *TABLE.get_or_init(|| unsafe { api().ok()?.frame_replay() })
}

/// A recognized name with no optional ABI must stop generic GL lookup.
pub(crate) fn lookup(name: &[u8]) -> Option<Proc> {
    let entry = match name {
        b"glCopyTexImage2D" => image as Proc,
        b"glCopyTexSubImage2D" => sub_image as Proc,
        b"glCopyTexSubImage3D" => sub_image_of_layer as Proc,
        // Older cores still own ordinary display lists. Let the existing
        // GL resolver supply them without probing past FrameCopy.
        b"glCallList" => return replay().map(|_| call as Proc),
        b"glCallLists" => return replay().map(|_| calls as Proc),
        _ => return None,
    };
    Some(if extension().is_some() { entry } else { null() })
}

extern "C" fn image(
    target: u32,
    level: i32,
    internal: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    border: i32,
) {
    record_copy(Request {
        target,
        level,
        internal,
        border,
        rect: [x, y, width, height],
        dst: [0, 0],
        sub: false,
        layer: 0,
    });
}
extern "C" fn sub_image(
    target: u32,
    level: i32,
    dx: i32,
    dy: i32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
) {
    let rect = [x, y, width, height];
    record_copy(Request::part(target, level, [dx, dy], rect));
}
extern "C" fn sub_image_of_layer(
    target: u32,
    level: i32,
    dx: i32,
    dy: i32,
    dz: i32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
) {
    let rect = [x, y, width, height];
    record_copy(Request::part_of_layer(target, level, [dx, dy, dz], rect));
}

fn owns(frame: &FrameReplay) -> bool {
    if locked() {
        return false;
    }
    current(false, false, |c, _| {
        let Some(table) = c.gl() else {
            return false;
        };
        if c.lost {
            (table.record_error)(0x507);
        } else if !std::ptr::eq((table.framebuffer)(), &frame.base.base) {
            (table.record_error)(0x502);
        } else {
            return true;
        }
        false
    })
}

fn record_copy(request: Request) {
    if let Some(frame) = replay() {
        if owns(frame) {
            (frame.copy)(request, submit_copy);
        }
    } else {
        submit_copy(request);
    }
}

extern "C" fn call(name: u32) {
    // Release TLS and the context mutex before a list can call back.
    if let Some(frame) = replay()
        && owns(frame)
    {
        (frame.call)(name, submit_copy);
    }
}
unsafe extern "C" fn calls(n: i32, ty: u32, lists: Proc) {
    if let Some(frame) = replay()
        && owns(frame)
    {
        // SAFETY: the caller supplies the GL offset array. Core copies
        // it during this call, including under GL_COMPILE.
        unsafe { (frame.calls)(n, ty, lists, submit_copy) }
    }
}

// Terminal execution, including nested replay. Calling frame.copy here
// would record the operation a second time during COMPILE_AND_EXECUTE.
extern "C" fn submit_copy(request: Request) {
    if locked() {
        return;
    }
    let Some(frame) = extension() else { return };
    let Some((owner, table, lost)) = CURRENT.with_borrow(|slot| {
        let bound = slot.as_ref()?;
        let c = lock(&bound.context);
        if c.stale() {
            return None;
        }
        Some((Binding::snapshot(bound), c.gl()?, c.lost))
    }) else {
        return;
    };
    if lost {
        return (table.record_error)(0x507);
    }
    if !std::ptr::eq((table.framebuffer)(), &frame.base) {
        return (table.record_error)(0x502);
    }
    if let Err(error) = request.validate() {
        return (table.record_error)(error);
    }
    // A copy from a user FBO is ordered by the core like any other draw:
    // it either records a deferred GPU copy behind the producing pass or
    // performs its own flush. Only EGL server waits must resolve first.
    // The window surface read still needs the full ordered flush below.
    let fbo_read = !cfg!(any(test, debug_assertions))
        && request.sub
        && (frame.base.bound)(true)
        && (frame.base.bound)(false)
        && CURRENT.with_borrow(|slot| {
            slot.as_ref().is_some_and(|b| {
                let c = lock(&b.context);
                !c.lost && c.poll_draw.is_none() && c.markers.is_empty()
            })
        });
    // Drop the outer TLS borrow and context lock before resolving server
    // waits. Flush draws only. A copy must not finish unrelated compute.
    let flushed = {
        let _guard = Guard::enter();
        if fbo_read {
            super::before_gpu()
        } else {
            flush_current()
        }
    };
    let Some((context, read, handle)) = CURRENT.with_borrow(|slot| {
        let bound = slot.as_ref()?;
        if !owner.matches(bound) {
            return None;
        }
        let handle = lock(&bound.context).shader.as_ref()?.handle;
        Some((bound.context.clone(), bound.read.clone(), handle))
    }) else {
        return;
    };
    // SAFETY: the retained context owns the handle. A native back-buffer
    // acquisition can call out to the surface registry before the copy.
    let active = || {
        CURRENT.with_borrow(|slot| slot.as_ref().is_some_and(|c| owner.matches(c)))
            && unsafe { (table.is_current)(handle) }
    };
    if !active() {
        return;
    }
    if let Err(error) = flushed {
        return (table.record_error)(gl_error(error));
    }
    let fbo = (frame.base.bound)(true);
    if !active() {
        return;
    }
    let error = if fbo {
        // SAFETY: the core resolves its current read FBO itself.
        unsafe { (frame.copy_tex)(request, null()) }
    } else if let Some(read) = read {
        let _guard = Guard::enter();
        let mut locked = lock(&read);
        match locked.blit_target(false) {
            // SAFETY: the read surface lock keeps storage alive through
            // this synchronous call. No depth image was requested.
            Ok(source) if active() => unsafe { (frame.copy_tex)(request, &source) },
            Ok(_) => return,
            Err(e) => e,
        }
    } else {
        0x506
    };
    if error == 0 || !active() {
        return;
    }
    if error == 0x507 {
        lock(&context).lose();
    }
    (table.record_error)(error);
}
