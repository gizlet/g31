//! Checked ABI for Vulkan memory-model compute programs.
use super::{Buffer, CStr, Device, Handle, allocate, c_char, null_mut, release};
use g31_abi::VisibilityInfo;
use g31_compiler::visibility::{self, Module};
use g31_linux::Dispatch1D;

#[cfg(test)]
mod tests;

pub(super) unsafe extern "C" fn compile(
    words: *const u32,
    count: usize,
    entry: *const c_char,
    specs: *const u32,
    n: usize,
    out: *mut VisibilityInfo,
) -> Handle {
    if out.is_null() || !out.is_aligned() {
        return null_mut();
    }
    unsafe { out.write(VisibilityInfo::default()) }
    if words.is_null()
        || !words.is_aligned()
        || !(5..=32768).contains(&count)
        || entry.is_null()
        || n > 62
        || n != 0 && (specs.is_null() || !specs.is_aligned())
    {
        return null_mut();
    }
    // SAFETY: the caller provides a live word array, entry string and any
    // specialization pairs. No references are stored in the result.
    let (code, entry, values) = unsafe {
        (
            std::slice::from_raw_parts(words, count),
            CStr::from_ptr(entry).to_str(),
            if n == 0 {
                &[][..]
            } else {
                std::slice::from_raw_parts(specs.cast::<[u32; 2]>(), n)
            },
        )
    };
    let Ok(name) = entry else { return null_mut() };
    let Ok(module) = visibility::compile(code, name, values) else {
        return null_mut();
    };
    let info = VisibilityInfo {
        set: module.set,
        binding: module.binding,
        local_x: module.local_x,
        producer: module.producer.into(),
        device_scope: module.device_scope.into(),
    };
    let token = allocate(module);
    if !token.is_null() {
        unsafe { out.write(info) }
    }
    token.cast()
}

pub(super) unsafe extern "C" fn destroy(token: Handle) {
    // SAFETY: final release of a token from compile, or null.
    unsafe { release(token.cast::<Module>()) }
}

fn check(
    module: &Module,
    offset: u64,
    groups: u32,
    range: u64,
    capacity: u64,
    values: &[u8],
) -> Option<(Dispatch1D, [u32; 3])> {
    let grid = Dispatch1D::new(groups, module.local_x).ok()?;
    if !offset.is_multiple_of(4)
        || range < grid.output_bytes() * 4
        || offset.checked_add(range)? > capacity
        || values.len() != if module.producer { 12 } else { 0 }
    {
        return None;
    }
    let mut params = [0u32; 3];
    for (out, word) in params.iter_mut().zip(values.as_chunks::<4>().0) {
        *out = u32::from_le_bytes(*word)
    }
    Some((grid, params))
}

pub(super) unsafe extern "C" fn submit(
    device: Handle,
    token: Handle,
    push: *const u8,
    bytes: usize,
    buffer: Handle,
    offset: u64,
    groups: u32,
    range: u64,
) -> Handle {
    if device.is_null()
        || !device.cast::<Device>().is_aligned()
        || token.is_null()
        || !token.cast::<Module>().is_aligned()
        || buffer.is_null()
        || !buffer.cast::<Buffer>().is_aligned()
        || !matches!(bytes, 0 | 12)
        || bytes != 0 && push.is_null()
    {
        return null_mut();
    }
    // SAFETY: immutable program, device and range-checked storage are
    // borrowed through this call. The return fence covers both jobs.
    let (device, module, buffer, values) = unsafe {
        (
            &*device.cast::<Device>(),
            &*token.cast::<Module>(),
            &*buffer.cast::<Buffer>(),
            if bytes == 0 {
                &[][..]
            } else {
                std::slice::from_raw_parts(push, bytes)
            },
        )
    };
    let Some((grid, params)) = check(module, offset, groups, range, buffer.size(), values) else {
        return null_mut();
    };
    crate::fence::issue(|| {
        device.dispatch_visibility(module.producer, grid, buffer, offset, params, &[])
    })
}
