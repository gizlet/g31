//! ABI bridge for the fixed-width G31 subgroup record shader.
use super::{Buffer, CStr, Device, Handle, allocate, c_char, null_mut, release};
use g31_abi::{SUBGROUP_STRIDE, SubgroupInfo};
use g31_compiler::subgroup::{self, Module};
use g31_linux::Dispatch1D;

#[cfg(test)]
mod tests;

pub(super) unsafe extern "C" fn compile(
    words: *const u32,
    count: usize,
    entry: *const c_char,
    specs: *const u32,
    n: usize,
    out: *mut SubgroupInfo,
) -> Handle {
    if out.is_null() || !out.is_aligned() {
        return null_mut();
    }
    // SAFETY: callers provide one writable record. A failed compile must
    // not leave the previous pipeline's dimensions in this output.
    unsafe {
        out.write(SubgroupInfo::default());
    }
    if words.is_null()
        || !words.is_aligned()
        || !(5..=32768).contains(&count)
        || entry.is_null()
        || n > 62
        || n != 0 && (specs.is_null() || !specs.is_aligned())
    {
        return null_mut();
    }
    // SAFETY: these aligned arrays and the terminated name are borrowed
    // only for this call. The compiled token contains no caller references.
    let (words, entry, specs) = unsafe {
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
    let Ok(name) = entry else {
        return null_mut();
    };
    let Ok(module) = subgroup::compile(words, name, specs) else {
        return null_mut();
    };
    let info = SubgroupInfo {
        set: module.set,
        binding: module.binding,
        local_x: module.local_x,
    };
    let token = allocate(module);
    if !token.is_null() {
        unsafe {
            out.write(info);
        }
    }
    token.cast()
}

pub(super) unsafe extern "C" fn destroy(token: Handle) {
    // SAFETY: token is null or the final owner of a result from compile.
    unsafe { release(token.cast::<Module>()) }
}

fn check(
    module: &Module,
    offset: u64,
    groups: u32,
    range: u64,
    capacity: u64,
) -> Option<Dispatch1D> {
    let grid = Dispatch1D::new(groups, module.local_x).ok()?;
    let bytes = u64::from(groups) * u64::from(module.local_x) * SUBGROUP_STRIDE;
    // Require every 32-byte row, including the unwritten tail on the
    // last invocation. The descriptor itself must fit its allocation.
    if !offset.is_multiple_of(4) || range < bytes || offset.checked_add(range)? > capacity {
        return None;
    }
    Some(grid)
}

pub(super) unsafe extern "C" fn submit(
    device: Handle,
    token: Handle,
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
    {
        return null_mut();
    }
    // SAFETY: the ICD pins all three typed handles through this call.
    // The submitted chain retains the output BO independently.
    let (d, module, bo) = unsafe {
        (
            &*device.cast::<Device>(),
            &*token.cast::<Module>(),
            &*buffer.cast::<Buffer>(),
        )
    };
    let Some(grid) = check(module, offset, groups, range, bo.size()) else {
        return null_mut();
    };
    crate::fence::issue(|| d.dispatch_subgroup(grid, bo, offset, &[]))
}
