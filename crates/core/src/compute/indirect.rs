//! GPU indirect submission reuses the original compiler tokens. Each
//! function pointer determines its own program type. The argument BO is
//! retained by the Linux path and never mapped or decoded in the core.
use super::{
    Buffer, Handle, Module, ballot, null_mut,
    robust::{self, Program},
};
use g31_abi::{IndirectDispatch, IndirectSubmit};
use g31_compiler::{dot, subgroup, visibility};
use g31_linux::RobustProgram;

#[cfg(test)]
mod tests;

pub(super) const STANDARD: IndirectSubmit = submit::<Module>;
pub(super) const VISIBILITY: IndirectSubmit = submit::<visibility::Module>;
pub(super) const SUBGROUP: IndirectSubmit = submit::<subgroup::Module>;
pub(super) const BALLOT: IndirectSubmit = submit::<ballot::Program>;
pub(super) const DOT: IndirectSubmit = submit::<dot::Module>;

fn valid(cmd: &IndirectDispatch) -> bool {
    !cmd.arguments.is_null()
        && cmd.arguments.cast::<Buffer>().is_aligned()
        && cmd.robust <= 1
        && cmd.reserved == 0
        && cmd.offset.is_multiple_of(4)
        && cmd.offset.checked_add(12).is_some()
}

// SAFETY: push contains the program's initialized input words for this
// call. Unlike the dispatch arguments, these are ordinary caller bytes.
unsafe fn bind<'a, P: Program>(
    p: &'a P,
    push: *const u8,
    bytes: usize,
    values: &'a mut [u32; 62],
) -> Option<(RobustProgram<'a>, u32)> {
    if !robust::push_size(p, push, bytes) {
        return None;
    }
    let words = unsafe { robust::stage(p, push, bytes, values) };
    let (program, local) = p.bindings(words)?;
    if !(1..=64).contains(&local) {
        return None;
    }
    Some((program, local))
}

struct Submission<'a, P> {
    device: &'a super::Device,
    program: &'a P,
    output: &'a Buffer,
    args: &'a Buffer,
    cmd: &'a IndirectDispatch,
}

// SAFETY: callers select P only through the original ABI slot and
// retain all opaque handles and command metadata through submission.
unsafe fn request<'a, P>(
    device: Handle,
    token: Handle,
    dest: Handle,
    offset: u64,
    range: u64,
    command: *const IndirectDispatch,
) -> Option<Submission<'a, P>> {
    if command.is_null() || !command.is_aligned() {
        return None;
    }
    // SAFETY: the caller supplies a readable ABI descriptor, a live
    // device, its BO handles and the immutable token for this slot.
    let cmd = unsafe { &*command };
    if !valid(cmd) {
        return None;
    }
    let (d, p, b) = unsafe { robust::handles::<P>(device, token, dest) }?;
    let args = unsafe { &*cmd.arguments.cast::<Buffer>() };
    if b.file_id() != d.id()
        || args.file_id() != d.id()
        || !robust::span(offset, range, b.size())
        || !robust::span(cmd.offset, 12, args.size())
    {
        return None;
    }

    Some(Submission {
        device: d,
        program: p,
        output: b,
        args,
        cmd,
    })
}

unsafe extern "C" fn submit<P: Program>(
    device: Handle,
    token: Handle,
    push: *const u8,
    bytes: usize,
    dest: Handle,
    offset: u64,
    range: u64,
    command: *const IndirectDispatch,
) -> Handle {
    let Some(Submission {
        device: d,
        program: p,
        output: b,
        args,
        cmd,
    }) = (unsafe { request::<P>(device, token, dest, offset, range, command) })
    else {
        return null_mut();
    };
    let mut values = [0; 62];
    let Some((program, local)) = (unsafe { bind(p, push, bytes, &mut values) }) else {
        return null_mut();
    };
    crate::fence::issue(|| {
        d.dispatch_indirect(
            program,
            local,
            b,
            offset,
            range,
            cmd.robust != 0,
            args,
            cmd.offset,
            &[],
        )
    })
}

// The WLS token has its own fixed input shape and per-device limit.
// It cannot be presented to the ordinary indexed or record callbacks.
pub(super) unsafe extern "C" fn workgroup(
    device: Handle,
    token: Handle,
    push: *const u8,
    bytes: usize,
    dest: Handle,
    offset: u64,
    range: u64,
    command: *const IndirectDispatch,
) -> Handle {
    let Some(Submission {
        device: d,
        program: p,
        output: b,
        args,
        cmd,
    }) = (unsafe {
        request::<g31_compiler::workgroup::Module>(device, token, dest, offset, range, command)
    })
    else {
        return null_mut();
    };
    if bytes != 4
        || push.is_null()
        || p.local_x != p.program.local()
        || p.local_x > d.workgroup_limit()
    {
        return null_mut();
    }
    // SAFETY: the caller supplies a single, possibly unaligned push word.
    let bias = u32::from_le(unsafe { push.cast::<u32>().read_unaligned() });
    crate::fence::issue(|| {
        d.dispatch_workgroup_indirect(
            p.local_x,
            b,
            offset,
            range,
            cmd.robust != 0,
            bias,
            args,
            cmd.offset,
            &[],
        )
    })
}

pub(super) unsafe extern "C" fn atomic(
    device: Handle,
    token: Handle,
    push: *const u8,
    bytes: usize,
    dest: Handle,
    offset: u64,
    range: u64,
    command: *const IndirectDispatch,
) -> Handle {
    let Some(Submission {
        device: d,
        program: m,
        output: b,
        args,
        cmd,
    }) =
        (unsafe { request::<super::atomic::Counter>(device, token, dest, offset, range, command) })
    else {
        return null_mut();
    };
    let Some((program, local)) = (unsafe { super::atomic::bind(m, push, bytes) }) else {
        return null_mut();
    };
    crate::fence::issue(|| {
        d.dispatch_atomic_indirect_vk(
            program,
            local,
            b,
            offset,
            range,
            cmd.robust != 0,
            args,
            cmd.offset,
            &[],
        )
    })
}
