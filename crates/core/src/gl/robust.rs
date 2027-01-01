//! `GL_KHR_robustness`: how a program hears that its context is lost, and queries that
//! write no more than it has room for. Lookups and accesses to buffers never leave their
//! memory in any context.
use super::{
    dispatch::{current, get_proc, within},
    objects::{INVALID_OPERATION, INVALID_VALUE, UniformValue, lock},
};
use std::{ffi::c_void, ptr::null};

const UNKNOWN_CONTEXT_RESET: u32 = 0x8255;

extern "C" fn reset_status() -> u32 {
    // Every other command of a lost context has an error.
    within(|c| {
        let told = c.reports_resets && super::vertex::lost(c);
        Ok(if told { UNKNOWN_CONTEXT_RESET } else { 0 })
    })
}

/// `glGetUniformfv` and the like, if there is room for the value.
unsafe fn uniform(
    command: &std::ffi::CStr,
    program: u32,
    location: i32,
    size: i32,
    out: *mut c_void,
) {
    let fits = current(|c| {
        let size = usize::try_from(size).map_err(|_| INVALID_VALUE)?;
        let value = lock(&c.objects).program(program)?.uniform_value(location)?;
        let words = match value {
            UniformValue::Numeric(_, n) => n,
            _ => 1,
        };
        if size < 4 * words {
            return Err(INVALID_OPERATION);
        }
        Ok(true)
    });
    if fits {
        // SAFETY: all of these commands have this signature, and the caller has room
        // for what they write.
        unsafe {
            let get = get_proc(command.as_ptr());
            type Get = unsafe extern "C" fn(u32, i32, *mut c_void);
            std::mem::transmute::<*const c_void, Get>(get)(program, location, out);
        }
    }
}
unsafe extern "C" fn floats(program: u32, location: i32, size: i32, out: *mut c_void) {
    // SAFETY: as for this command.
    unsafe { uniform(c"glGetUniformfv", program, location, size, out) }
}
unsafe extern "C" fn integers(program: u32, location: i32, size: i32, out: *mut c_void) {
    // SAFETY: as for this command.
    unsafe { uniform(c"glGetUniformiv", program, location, size, out) }
}
unsafe extern "C" fn unsigned(program: u32, location: i32, size: i32, out: *mut c_void) {
    // SAFETY: as for this command.
    unsafe { uniform(c"glGetUniformuiv", program, location, size, out) }
}

pub(super) fn lookup(name: &[u8]) -> *const c_void {
    match name {
        b"glGetGraphicsResetStatus" => reset_status as _,
        b"glGetnUniformfv" => floats as _,
        b"glGetnUniformiv" => integers as _,
        b"glGetnUniformuiv" => unsigned as _,
        _ => null(),
    }
}
