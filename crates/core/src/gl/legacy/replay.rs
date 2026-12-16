//! Store just the GL arguments in a display list. Resolve the read surface
//! only at the copy instruction, even in a nested or redefined list.
use super::*;
use crate::gl::{dispatch, framebuffer, legacy_draw};
use g31_abi::copy::{Apply, Request};
use std::ffi::c_void;

#[cfg(test)]
mod tests;

pub(super) trait Context {
    fn binding(&mut self) -> &mut Binding;
    fn copy(&mut self, request: Request, prior: &mut Option<u32>) -> bool;
}

impl Context for Binding {
    fn binding(&mut self) -> &mut Binding {
        self
    }
    fn copy(&mut self, request: Request, prior: &mut Option<u32>) -> bool {
        if let Err(e) = framebuffer::copy_fbo(self, request) {
            prior.get_or_insert(e);
        }
        true
    }
}
impl Context for dispatch::Playback<'_> {
    fn binding(&mut self) -> &mut Binding {
        self.binding()
    }
    fn copy(&mut self, request: Request, prior: &mut Option<u32>) -> bool {
        self.copy(request, prior)
    }
}

pub(in crate::gl) extern "C" fn copy(request: Request, apply: Apply) {
    dispatch::playback(apply, |scope| {
        let c = scope.binding();
        if recording_upload(c) {
            // Errors belong to execution. COMPILE_AND_EXECUTE reaches the
            // same check on this visit and on each subsequent replay.
            play(scope, Op::Copy(request), legacy_draw::submit)
        } else {
            if c.legacy.in_begin() {
                return Err(INVALID_OPERATION);
            }
            request.validate()?;
            scope.copy(request, &mut None);
            Ok(())
        }
    });
}

pub(in crate::gl) extern "C" fn call(name: u32, apply: Apply) {
    dispatch::playback(apply, |scope| {
        play(scope, Op::Call(name), legacy_draw::submit)
    });
}

/// # Safety
/// The GL caller lends the encoded list names for this call only.
pub(in crate::gl) unsafe extern "C" fn calls(
    n: i32,
    format: u32,
    src: *const c_void,
    apply: Apply,
) {
    dispatch::playback(apply, |scope| {
        if !scope.binding().compatibility {
            return Err(INVALID_OPERATION);
        }
        // SAFETY: consumed before playback, under the original GL contract.
        let op = match unsafe { entry::offsets(n, format, src) } {
            Ok(names) if names.is_empty() => return Ok(()),
            Ok(names) => Op::Calls(names),
            Err(e) => Op::Invalid(e),
        };
        play(scope, op, legacy_draw::submit)
    })
}
