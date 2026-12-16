//! The ICD owns the logical device's candidate set. Check all allocation
//! handles against one DRM file before crossing the Linux submit boundary.
use super::{Buffer, CStr, Device, Handle, allocate, c_char, null_mut, release};
use g31_abi::AddressInfo;
#[cfg(test)]
mod tests;
use g31_compiler::address::{self, Module};
use g31_linux::{Dispatch1D, MAX_ADDRESS_BUFFERS};

pub(super) unsafe extern "C" fn buffer_address(device: Handle, bo: Handle) -> u64 {
    if device.is_null()
        || !device.cast::<Device>().is_aligned()
        || bo.is_null()
        || !bo.cast::<Buffer>().is_aligned()
    {
        return 0;
    }
    // SAFETY: caller holds both correctly typed handles during the call.
    let (d, b) = unsafe { (&*device.cast::<Device>(), &*bo.cast::<Buffer>()) };
    d.buffer_address(b).unwrap_or(0)
}

pub(super) unsafe extern "C" fn compile(
    words: *const u32,
    count: usize,
    entry: *const c_char,
    specs: *const u32,
    n: usize,
    out: *mut AddressInfo,
) -> Handle {
    if out.is_null() || !out.is_aligned() {
        return null_mut();
    }
    unsafe { out.write(AddressInfo::default()) }
    if words.is_null()
        || !words.is_aligned()
        || !(5..=32768).contains(&count)
        || entry.is_null()
        || n > 62
        || n != 0 && (specs.is_null() || !specs.is_aligned())
    {
        return null_mut();
    }
    // SAFETY: all input arrays and the terminated entry string are valid
    // through this call. The resulting executable borrows none of them.
    let (words, name, specs) = unsafe {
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
    let Ok(name) = name else { return null_mut() };
    let Ok(program) = address::compile(words, name, specs) else {
        return null_mut();
    };
    let info = AddressInfo {
        operation: program.op as u32,
        local_x: program.local_x,
        push_bytes: program.op.push_bytes() as u32,
    };
    let token = allocate(program);
    if !token.is_null() {
        unsafe { out.write(info) }
    }
    token.cast()
}
pub(super) unsafe extern "C" fn destroy(token: Handle) {
    // SAFETY: exactly one release per successful compile.
    unsafe { release(token.cast::<Module>()) }
}
pub(super) unsafe extern "C" fn submit(
    device: Handle,
    token: Handle,
    push: *const u8,
    bytes: usize,
    groups: u32,
    list: *const Handle,
    count: usize,
) -> Handle {
    unsafe { dispatch(device, token, push, bytes, groups, list, count, None) }
}

pub(super) unsafe extern "C" fn submit_indirect(
    device: Handle,
    token: Handle,
    push: *const u8,
    bytes: usize,
    limit: u32,
    list: *const Handle,
    count: usize,
    cmd: *const g31_abi::IndirectDispatch,
) -> Handle {
    if cmd.is_null() || !cmd.is_aligned() || limit > 65535 {
        return null_mut();
    }
    // SAFETY: the command is borrowed through this callback only.
    let command = unsafe { *cmd };
    if command.robust != 0
        || command.reserved != 0
        || command.arguments.is_null()
        || !command.arguments.cast::<Buffer>().is_aligned()
        || !command.offset.is_multiple_of(4)
    {
        return null_mut();
    }
    unsafe {
        dispatch(
            device,
            token,
            push,
            bytes,
            limit,
            list,
            count,
            Some(command),
        )
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn dispatch(
    device: Handle,
    token: Handle,
    push: *const u8,
    bytes: usize,
    groups: u32,
    list: *const Handle,
    count: usize,
    command: Option<g31_abi::IndirectDispatch>,
) -> Handle {
    if device.is_null()
        || !device.cast::<Device>().is_aligned()
        || token.is_null()
        || !token.cast::<Module>().is_aligned()
        || push.is_null()
        || count != 0 && (list.is_null() || !list.is_aligned())
        || count > MAX_ADDRESS_BUFFERS
        || count == 0 && (command.is_none() || groups != 0)
    {
        return null_mut();
    }
    // SAFETY: all objects and the arrays holding this dispatch snapshot
    // remain live until the caller receives a fence or rejection.
    let (d, p, handles) = unsafe {
        (
            &*device.cast::<Device>(),
            &*token.cast::<Module>(),
            if count == 0 {
                &[][..]
            } else {
                std::slice::from_raw_parts(list, count)
            },
        )
    };
    if bytes != p.op.push_bytes() {
        return null_mut();
    }
    let input = unsafe { std::slice::from_raw_parts(push, bytes) };
    let mut buffers = Vec::new();
    if buffers.try_reserve_exact(count).is_err() {
        return null_mut();
    }
    for h in handles {
        if h.is_null() || !h.cast::<Buffer>().is_aligned() {
            return null_mut();
        }
        buffers.push(unsafe { &*h.cast::<Buffer>() });
    }
    if let Some(cmd) = command {
        // Even a zero upper bound needs a real argument buffer. Only the
        // GPU reads its command words and determines the job's actual size.
        let args = unsafe { &*cmd.arguments.cast::<Buffer>() };
        return crate::fence::issue(|| {
            d.dispatch_address_indirect(
                p.op,
                p.local_x,
                groups,
                input,
                &buffers,
                args,
                cmd.offset,
                &[],
            )
        });
    }
    let Ok(grid) = Dispatch1D::new(groups, p.local_x) else {
        return null_mut();
    };
    crate::fence::issue(|| d.dispatch_address(p.op, grid, input, &buffers, &[]))
}
