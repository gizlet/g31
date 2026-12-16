//! Texture copies use GL coordinates and an ordered, pinned read target.
//! No client pixel pointer or pack/unpack buffer participates.
use super::*;
use g31_abi::{FrameCopy, FrameReplay, copy::Request};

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
    record_copy(Request {
        target,
        level,
        internal: 0,
        border: 0,
        rect: [x, y, width, height],
        dst: [dx, dy],
        sub: true,
    });
}

fn owns(frame: &FrameReplay) -> bool {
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
    let Some(frame) = extension() else { return };
    let Some((owner, table, lost)) = CURRENT.with_borrow(|slot| {
        let bound = slot.as_ref()?;
        let c = lock(&bound.context);
        if c.stale() {
            return None;
        }
        Some((Arc::downgrade(&bound.context), c.gl()?, c.lost))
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
    // Drop the outer TLS borrow and context lock before resolving server
    // waits. Flush draws only. A copy must not finish unrelated compute.
    let flushed = flush_current();
    let Some((context, read, handle)) = CURRENT.with_borrow(|slot| {
        let bound = slot.as_ref()?;
        if owner.as_ptr() != Arc::as_ptr(&bound.context) {
            return None;
        }
        let handle = lock(&bound.context).shader.as_ref()?.handle;
        Some((bound.context.clone(), bound.read.clone(), handle))
    }) else {
        return;
    };
    // SAFETY: the retained context owns the handle. A native back-buffer
    // acquisition can call out to the surface registry before the copy.
    let active = || unsafe { (table.is_current)(handle) };
    if !active() {
        return;
    }
    if let Err(error) = flushed {
        return (table.record_error)(gl_error(error));
    }
    let error = if (frame.base.bound)(true) {
        // SAFETY: the core resolves its current read FBO itself.
        unsafe { (frame.copy_tex)(request, null()) }
    } else if let Some(read) = read {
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
