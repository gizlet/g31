//! The atomic compiler and submit slots always share this concrete token.
//! Read only live push operands. The storage words and indirect arguments
//! remain on the GPU, including the initial counter value and the count.
use super::{Handle, allocate, c_char, null_mut, release, robust};
use g31_abi::AtomicInfo;
use g31_compiler::spirv::{Module, atomic};
use g31_linux::{AtomicProgram, Dispatch1D};

pub(super) type Counter = Module<atomic::Kernel>;

pub(super) unsafe extern "C" fn compile(
    code: *const u32,
    words: usize,
    entry: *const c_char,
    specs: *const u32,
    count: usize,
    out: *mut AtomicInfo,
) -> Handle {
    if out.is_null() || !out.is_aligned() {
        return null_mut();
    }
    // SAFETY: the caller owns the output structure through this call.
    unsafe { out.write(AtomicInfo::default()) };
    let Some(m) =
        (unsafe { super::compile_inputs(code, words, entry, specs, count, atomic::compile) })
    else {
        return null_mut();
    };
    let info = AtomicInfo {
        set: m.set,
        binding: m.binding,
        local_x: m.local_size[0],
        push_bytes: m.push_bytes,
        return_values: m.kernel.returns_values().into(),
        reserved: 0,
        push_mask: m.kernel.push_mask,
    };
    let token = allocate(m);
    if !token.is_null() {
        unsafe { out.write(info) };
    }
    token.cast()
}

pub(super) unsafe extern "C" fn destroy(token: Handle) {
    // SAFETY: null or the last reference to a token created by this slot.
    unsafe { release(token.cast::<Counter>()) }
}

// SAFETY: push covers the reflected block for this call. Padding and unused
// members may be uninitialized. Never construct a slice over those bytes.
pub(super) unsafe fn bind(
    m: &Counter,
    push: *const u8,
    bytes: usize,
) -> Option<(AtomicProgram, u32)> {
    if bytes != m.push_bytes as usize
        || bytes > 62 * 4
        || !bytes.is_multiple_of(4)
        || (bytes != 0 && push.is_null())
    {
        return None;
    }
    let program = m.kernel.resolve_with(|at| {
        let end = at.checked_mul(4)?.checked_add(4)?;
        if end > bytes {
            return None;
        }
        Some(u32::from_le(unsafe {
            push.add(end - 4).cast::<u32>().read_unaligned()
        }))
    })?;
    Some((program, m.local_size[0]))
}

pub(super) unsafe extern "C" fn submit(
    device: Handle,
    token: Handle,
    push: *const u8,
    bytes: usize,
    bo: Handle,
    offset: u64,
    groups: u32,
    range: u64,
) -> Handle {
    // SAFETY: Vulkan holds this compiler's token and both handles while submitting.
    let Some((d, m, b)) = (unsafe { robust::handles::<Counter>(device, token, bo) }) else {
        return null_mut();
    };
    if b.file_id() != d.id() || !robust::span(offset, range, b.size()) {
        return null_mut();
    }
    let Some((program, local)) = (unsafe { bind(m, push, bytes) }) else {
        return null_mut();
    };
    let Ok(grid) = Dispatch1D::new(groups, local) else {
        return null_mut();
    };
    // The ICD rejects short non-robust direct grids. The complete-range
    // path is identical. Never reduce the number of counter operations.
    let short = range < program.output_bytes(grid);
    crate::fence::issue(|| d.dispatch_atomic_vk(program, grid, b, offset, range, short, &[]))
}

#[cfg(test)]
mod tests;
