//! Clear a single draw buffer or the attached depth/stencil aspects.
//! The clear values are arguments of this command, never persistent state.
use super::{
    INVALID_ENUM, INVALID_OPERATION, INVALID_VALUE, Result, c_void, current, null, vertex,
};
use g31_linux::ClearColor;

const COLOR: u32 = 0x1800;
const DEPTH: u32 = 0x1801;
const STENCIL: u32 = 0x1802;
const DEPTH_STENCIL: u32 = 0x84f9;

#[derive(Clone, Copy)]
enum Values {
    Float(*const f32),
    Signed(*const i32),
    Unsigned(*const u32),
    Pair(f32, i32),
}

/// # Safety
/// For a valid, active selector, the caller provides four values for color
/// or one value for the selected depth/stencil aspect. Nothing is retained.
unsafe fn issue(buffer: u32, index: i32, values: Values) {
    current(|c| {
        if c.legacy.in_begin() || vertex::lost(c) {
            return Err(INVALID_OPERATION);
        }
        let mask = match (buffer, values) {
            (COLOR, Values::Float(_) | Values::Signed(_) | Values::Unsigned(_)) => 0x4000,
            (DEPTH, Values::Float(_)) => 0x100,
            (STENCIL, Values::Signed(_)) => 0x400,
            (DEPTH_STENCIL, Values::Pair(..)) => 0x500,
            _ => return Err(INVALID_ENUM),
        };
        if !(0..8).contains(&index) || buffer != COLOR && index != 0 {
            return Err(INVALID_VALUE);
        }
        c.frames.require_draw()?;
        let (depth, stencil) = c.frames.aspects();
        let present = match buffer {
            COLOR => c.frames.draw_slots() & (1 << index) != 0,
            DEPTH => depth,
            STENCIL => stencil,
            _ => depth || stencil,
        };
        if !present || c.inputs.discard() {
            return Ok(());
        }

        let integers = c.frames.targets().integers >> index & 1 != 0;
        let mut state = if buffer == COLOR {
            c.raster.clone().routed(1 << index)
        } else {
            c.raster.clone()
        };
        // SAFETY: the checked selector determines the required element
        // count. Read unaligned client values immediately into this packet.
        let color = unsafe {
            match values {
                Values::Float(p) if buffer == DEPTH => {
                    state = state.with_clear(Some(read(p)?.max(0.)), None);
                    ClearColor::default()
                }
                Values::Signed(p) if buffer == STENCIL => {
                    state = state.with_clear(None, Some(read(p)?));
                    ClearColor::default()
                }
                Values::Pair(z, s) => {
                    state = state.with_clear(Some(z.max(0.)), Some(s));
                    ClearColor::default()
                }
                Values::Float(p) => ClearColor::floats(read(p.cast::<[f32; 4]>())?),
                Values::Signed(p) if integers => {
                    ClearColor::words(read(p.cast::<[i32; 4]>())?.map(|v| v as u32))
                }
                Values::Unsigned(p) if integers => ClearColor::words(read(p.cast())?),
                // Integers for a target without them have undefined results,
                // but that is not a GL error. Saturate the numeric arguments
                // to the normalized range.
                Values::Signed(p) => read(p.cast::<[i32; 4]>())?
                    .map(|v| if v > 0 { 255 } else { 0 })
                    .into(),
                Values::Unsigned(p) => read(p.cast::<[u32; 4]>())?
                    .map(|v| if v > 0 { 255 } else { 0 })
                    .into(),
            }
        };
        vertex::clear_bound(c, mask, color, state)
    })
}

unsafe fn read<T: Copy>(p: *const T) -> Result<T> {
    if p.is_null() {
        return Err(INVALID_VALUE);
    }
    // SAFETY: issue validates the selector and the caller supplies its span.
    Ok(unsafe { p.read_unaligned() })
}

unsafe extern "C" fn floats(buffer: u32, index: i32, values: *const f32) {
    // SAFETY: the application supplies the glClearBufferfv vector.
    unsafe { issue(buffer, index, Values::Float(values)) }
}
unsafe extern "C" fn signed(buffer: u32, index: i32, values: *const i32) {
    // SAFETY: the application supplies the glClearBufferiv vector.
    unsafe { issue(buffer, index, Values::Signed(values)) }
}
unsafe extern "C" fn unsigned(buffer: u32, index: i32, values: *const u32) {
    // SAFETY: the application supplies the glClearBufferuiv vector.
    unsafe { issue(buffer, index, Values::Unsigned(values)) }
}
extern "C" fn pair(buffer: u32, index: i32, depth: f32, stencil: i32) {
    // SAFETY: the pair carries no client memory.
    unsafe { issue(buffer, index, Values::Pair(depth, stencil)) }
}
pub(super) fn lookup(name: &[u8]) -> *const c_void {
    match name {
        b"glClearBufferfv" => floats as _,
        b"glClearBufferiv" => signed as _,
        b"glClearBufferuiv" => unsigned as _,
        b"glClearBufferfi" => pair as _,
        _ => null(),
    }
}
