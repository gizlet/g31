//! Draws whose numbers are in a buffer. The CPU reads them and goes on as if
//! the application had passed them, since the tiler of this GPU takes no
//! numbers from memory. If a dispatch fills the buffer, that means to wait
//! for it, as it does for vertices and indices.
use super::*;

pub(super) extern "C" fn arrays(mode: u32, offset: *const c_void) {
    if let Some([count, instances, first, _]) = numbers(offset.addr(), false) {
        // SAFETY: no enabled array is without a buffer.
        unsafe { draw(mode, first, count, None, Some(instances), 0, None) }
    }
}

pub(super) extern "C" fn elements(mode: u32, ty: u32, offset: *const c_void) {
    let width = match index_width(ty) {
        Ok(width) => width,
        Err(e) => return super::super::dispatch::record_error(e),
    };
    if let Some([count, instances, first, base, _]) = numbers(offset.addr(), true) {
        let index = Some(((first as u32 as usize).saturating_mul(width), width));
        // SAFETY: the indices come from a buffer, like the arrays.
        unsafe { draw(mode, 0, count, index, Some(instances), base, None) }
    }
}

/// The command at `offset`, or nothing and an error. Numbers beyond the
/// range of an `i32` become negative and end as an error of the draw.
fn numbers<const N: usize>(offset: usize, indexed: bool) -> Option<[i32; N]> {
    current(|c| {
        if c.client != Client::Es || c.legacy.in_begin() || c.inputs.feedback_running() {
            return Err(INVALID_OPERATION);
        }
        if lost(c) {
            return Err(0x507);
        }
        if !offset.is_multiple_of(4) {
            return Err(INVALID_VALUE);
        }
        c.inputs.vaos.validate_indirect(indexed)?;
        let store = c.inputs.storage.draw.as_ref().ok_or(INVALID_OPERATION)?;
        let mut bytes = lock(store);
        if bytes.mapping.is_some() {
            return Err(INVALID_OPERATION);
        }
        let end = offset.checked_add(4 * N).ok_or(INVALID_OPERATION)?;
        if end > bytes.data.len() {
            return Err(INVALID_OPERATION);
        }
        bytes.sync_range(offset..end)?;
        let (words, _) = bytes.data[offset..end].as_chunks::<4>();
        Ok(Some(std::array::from_fn(|i| i32::from_le_bytes(words[i]))))
    })
}
