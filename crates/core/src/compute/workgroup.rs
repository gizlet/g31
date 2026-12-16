//! A workgroup program owns its fixed local shape. The host only passes
//! group count, a bias and one descriptor span at dispatch.
use super::{Buffer, Device, Handle, allocate, c_char, null_mut, release};
use g31_abi::WorkgroupInfo;
use g31_compiler::workgroup::{self, Module};
use g31_linux::Dispatch1D;

pub(super) unsafe extern "C" fn limit(device: Handle) -> u32 {
    if device.is_null() || !device.cast::<Device>().is_aligned() {
        return 0;
    }
    // SAFETY: an open core device lives through this query.
    unsafe { (&*device.cast::<Device>()).workgroup_limit() }
}

pub(super) unsafe extern "C" fn compile(
    code: *const u32,
    words: usize,
    entry: *const c_char,
    specs: *const u32,
    count: usize,
    out: *mut WorkgroupInfo,
) -> Handle {
    if out.is_null() || !out.is_aligned() {
        return null_mut();
    }
    unsafe { out.write(WorkgroupInfo::default()) };
    let Some(m) =
        (unsafe { super::reflect_inputs(code, words, entry, specs, count, workgroup::compile) })
    else {
        return null_mut();
    };
    if m.local_x != m.program.local() {
        return null_mut();
    }
    let info = WorkgroupInfo {
        set: m.set,
        binding: m.binding,
        local_x: m.local_x,
        maintenance4: m.maintenance4.into(),
    };
    let token = allocate(m);
    if !token.is_null() {
        unsafe { out.write(info) };
    }
    token.cast()
}

pub(super) unsafe extern "C" fn destroy(token: Handle) {
    // SAFETY: null or the last reference to this compiler's token.
    unsafe { release(token.cast::<Module>()) }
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
    if device.is_null()
        || !device.cast::<Device>().is_aligned()
        || token.is_null()
        || !token.cast::<Module>().is_aligned()
        || bo.is_null()
        || !bo.cast::<Buffer>().is_aligned()
        || bytes != 4
        || push.is_null()
    {
        return null_mut();
    }
    // SAFETY: the caller retains all three objects until the submission
    // acquires its own references. The push word need not be aligned.
    let (d, m, b) = unsafe {
        (
            &*device.cast::<Device>(),
            &*token.cast::<Module>(),
            &*bo.cast::<Buffer>(),
        )
    };
    let Ok(grid) = Dispatch1D::new(groups, m.local_x) else {
        return null_mut();
    };
    if !super::robust::span(offset, range, b.size()) || m.local_x > d.workgroup_limit() {
        return null_mut();
    }
    let bias = u32::from_le(unsafe { push.cast::<u32>().read_unaligned() });
    crate::fence::issue(|| d.dispatch_workgroup(grid, b, offset, range, bias, &[]))
}
