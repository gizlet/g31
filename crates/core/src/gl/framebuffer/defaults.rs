//! Framebuffers without any image. The program says how large they are, and
//! draws with them to count samples.
use super::*;

const WIDTH: u32 = 0x9310;
const HEIGHT: u32 = 0x9311;
const LAYERS: u32 = 0x9312;
const SAMPLES: u32 = 0x9313;
const FIXED_LOCATIONS: u32 = 0x9314;

#[derive(Clone, Copy, Default)]
pub(super) struct Defaults {
    size: [u32; 2],
    layers: u32,
    samples: u32,
    fixed: bool,
}

impl Defaults {
    /// None if the program has not said how large it is.
    pub fn extent(&self) -> Option<([u32; 2], u32)> {
        (!self.size.contains(&0)).then_some((self.size, self.samples()))
    }
    /// Passes have either one sample or four.
    pub fn samples(&self) -> u32 {
        if self.samples == 0 { 0 } else { 4 }
    }
}

pub(super) extern "C" fn set(target: u32, key: u32, value: i32) {
    if !leave_attachments() {
        return;
    }
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        // The window has no such state, and `frame_mut` refuses it.
        let defaults = &mut c.frames.frame_mut(target)?.defaults;
        let most = |most| {
            let number = u32::try_from(value).ok().filter(|&v| v <= most);
            number.ok_or(INVALID_VALUE)
        };
        match key {
            WIDTH => defaults.size[0] = most(16384)?,
            HEIGHT => defaults.size[1] = most(16384)?,
            LAYERS => defaults.layers = most(256)?,
            SAMPLES => defaults.samples = most(4)?,
            FIXED_LOCATIONS => defaults.fixed = value != 0,
            _ => return Err(INVALID_ENUM),
        }
        invalidate_completeness();
        Ok(())
    })
}

pub(super) unsafe extern "C" fn get(target: u32, key: u32, out: *mut i32) {
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        let defaults = c.frames.frame(target)?.defaults;
        let value = match key {
            WIDTH => defaults.size[0],
            HEIGHT => defaults.size[1],
            LAYERS => defaults.layers,
            SAMPLES => defaults.samples,
            FIXED_LOCATIONS => defaults.fixed.into(),
            _ => return Err(INVALID_ENUM),
        };
        if out.is_null() {
            return Err(INVALID_VALUE);
        }
        // SAFETY: one integer of the caller.
        unsafe { out.write_unaligned(value as i32) };
        Ok(())
    })
}
