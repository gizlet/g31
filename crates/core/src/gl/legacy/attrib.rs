//! Server attribute groups supported by the default desktop context.
//! A compiled list holds only the mask. All state belongs to the context
//! actually executing the command, including each fixed-function unit.
use super::*;
use crate::gl::{raster, vertex::CurrentValues};

pub(super) const MAX: usize = 16;
const CURRENT: u32 = 1;
const ENABLE: u32 = 0x2000;
const STACK_OVERFLOW: u32 = 0x503;
const STACK_UNDERFLOW: u32 = 0x504;

pub(super) struct Saved {
    mask: u32,
    current: Vertex,
    extra: [[f32; 4]; OLD_UNITS - 1],
    generic: CurrentValues,
    raster: raster::State,
    textures: u32,
    clip: u8,
    alpha: alpha::State,
}

pub(super) fn save(c: &mut Binding, mask: u32) -> Result<()> {
    if mask & !(CURRENT | ENABLE) != 0 {
        return Err(INVALID_OPERATION);
    }
    if c.legacy.attributes.len() >= MAX {
        return Err(STACK_OVERFLOW);
    }
    c.legacy
        .attributes
        .try_reserve(1)
        .map_err(|_| OUT_OF_MEMORY)?;
    c.legacy.attributes.push(Saved {
        mask,
        current: c.legacy.current,
        extra: c.legacy.other_coords,
        generic: CurrentValues::save(c),
        raster: c.raster.clone(),
        textures: c.legacy.enabled,
        clip: c.clip_mask,
        alpha: c.legacy.alpha,
    });
    Ok(())
}

pub(super) fn restore(c: &mut Binding) -> Result<()> {
    let old = c.legacy.attributes.pop().ok_or(STACK_UNDERFLOW)?;
    if old.mask & CURRENT != 0 {
        c.legacy.current = old.current;
        c.legacy.other_coords = old.extra;
        old.generic.restore(c);
    }
    if old.mask & ENABLE != 0 {
        // Primitive restart is client state. Follow the compatibility
        // stack's enable group for multisampling and polygon offset.
        c.raster.restore_enable(old.raster);
        c.legacy.enabled = old.textures;
        c.clip_mask = old.clip;
        c.legacy.alpha.enabled = old.alpha.enabled;
    }
    Ok(())
}
pub(super) extern "C" fn push(mask: u32) {
    emit(Op::PushAttrib(mask))
}
pub(super) extern "C" fn pop() {
    emit(Op::PopAttrib)
}
