//! GL texture copies must follow the current read drawable, which may
//! differ from the one whose outstanding work is submitted first.
use super::*;
use g31_abi::{Api, FrameCopy, blit::Target, copy::Request};

#[cfg(test)]
mod tests;

fn extension(api: &Api) -> Option<&FrameCopy> {
    // SAFETY: GLX negotiated a resident core. The optional feature is
    // checked before any access past the FrameApi prefix.
    unsafe { api.frame_copy() }
}

pub(crate) fn lookup<'a>(name: &[u8], api: impl FnOnce() -> Option<&'a Api>) -> Option<Proc> {
    let entry = match name {
        b"glCopyTexImage2D" => image as Proc,
        b"glCopyTexSubImage2D" => sub_image as Proc,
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
    submit_copy(Request {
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
    submit_copy(Request {
        target,
        level,
        internal: 0,
        border: 0,
        rect: [x, y, width, height],
        dst: [dx, dy],
        sub: true,
    });
}

fn submit_copy(request: Request) {
    with_current(|c, current, state| {
        let Some(frame) = g31_abi::core(crate::REQUIRED).and_then(extension) else {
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
