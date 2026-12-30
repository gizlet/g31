//! GL texture copies must follow the current read drawable, which may
//! differ from the one whose outstanding work is submitted first.
use super::*;
use g31_abi::{Api, FrameCopy, FrameReplay, blit::Target, copy::Request};

#[cfg(test)]
mod tests;

fn extension(api: &Api) -> Option<&FrameCopy> {
    // SAFETY: GLX negotiated a resident core. The optional feature is
    // checked before any access past the FrameApi prefix.
    unsafe { api.frame_copy() }
}

fn replay() -> Option<&'static FrameReplay> {
    static TABLE: std::sync::OnceLock<Option<&'static FrameReplay>> = std::sync::OnceLock::new();
    // SAFETY: the negotiated frame table belongs to the resident core.
    *TABLE.get_or_init(|| unsafe { g31_abi::core(crate::REQUIRED)?.frame_replay() })
}

pub(crate) fn lookup<'a>(name: &[u8], api: impl FnOnce() -> Option<&'a Api>) -> Option<Proc> {
    let entry = match name {
        b"glCopyTexImage2D" => image as Proc,
        b"glCopyTexSubImage2D" => sub_image as Proc,
        b"glCopyTexSubImage3D" => sub_image_of_layer as Proc,
        b"glCallList" | b"glCallLists" => {
            // SAFETY: only the current lookup borrows this provider. On
            // older cores let the general resolver find the original PFN.
            unsafe { api()?.frame_replay()? };
            return Some(if name == b"glCallList" {
                call as Proc
            } else {
                calls as Proc
            });
        }
        _ => return None,
    };
    Some(if api().and_then(extension).is_some() {
        entry
    } else {
        null()
    })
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
    with_current(|_, cur, state| {
        if !std::ptr::eq(cur.context.gl.frame(), &frame.base.base) {
            state.fail(INVALID_OPERATION);
            false
        } else {
            true
        }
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
    // The GLX state lock must not span playback. submit_copy takes
    // it only when an actual copy is encountered in the list.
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
        // SAFETY: the borrowed offset array is consumed synchronously.
        unsafe { (frame.calls)(n, ty, lists, submit_copy) }
    }
}

extern "C" fn submit_copy(request: Request) {
    with_current(|c, current, state| {
        let Some(frame) = replay()
            .map(|r| &r.base)
            .or_else(|| g31_abi::core(crate::REQUIRED).and_then(extension))
        else {
            return;
        };
        if !std::ptr::eq(current.context.gl.frame(), &frame.base) {
            return state.fail(INVALID_OPERATION);
        }
        // SAFETY: the current GLX context pins the read drawable and its
        // render file. The callback only borrows the initialized target.
        let result = unsafe {
            route(
                frame,
                request,
                || realize(c, current, state, SyncPoint::Flush) && current.context.gl.current(),
                &current.read,
                |read| {
                    let target = read.blit_target(c, false)?;
                    current
                        .context
                        .gl
                        .current()
                        .then_some(target)
                        .ok_or(INVALID_OPERATION)
                },
            )
        };
        if let Err(error) = result
            && current.context.gl.current()
        {
            state.fail(error);
        }
    })
}

// SAFETY: acquire must return a live target from this same core for
// the duration of the read guard. A failed flush already reported its error.
unsafe fn route<T>(
    frame: &FrameCopy,
    request: Request,
    flush: impl FnOnce() -> bool,
    read: &Mutex<T>,
    acquire: impl FnOnce(&mut T) -> Result<Target, u32>,
) -> Result<(), u32> {
    request.validate()?;
    if !flush() {
        return Ok(());
    }
    let error = if (frame.base.bound)(true) {
        // SAFETY: the null descriptor selects the core's read FBO.
        unsafe { (frame.copy_tex)(request, null()) }
    } else {
        let mut owner = lock(read);
        let source = acquire(&mut owner)?;
        // SAFETY: keep the read image locked during the synchronous copy.
        unsafe { (frame.copy_tex)(request, &source) }
    };
    if error == 0 { Ok(()) } else { Err(error) }
}
