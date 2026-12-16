//! Checked core ABI for four-lane ballot and packed broadcast shaders.
use super::{Buffer, CStr, Device, Handle, allocate, c_char, null_mut, release};
use g31_abi::{self as abi, BallotInfo};
use g31_compiler::ballot::{self, Module, Source};
use g31_linux::{BallotOperation, Dispatch1D};

#[cfg(test)]
mod tests;

pub(super) struct Program {
    pub(super) info: BallotInfo,
    source: Source,
    pub(super) op: BallotOperation,
}

impl Program {
    fn new(module: Module) -> Option<Self> {
        let op = module.operation;
        let declared_push_mask = module.declared_push_mask;
        let (push_bytes, mut push_mask) = match op {
            BallotOperation::Ballot { .. } if matches!(declared_push_mask, 2 | 3) => (8, 2),
            BallotOperation::Packed { .. } if declared_push_mask == 1 => (4, 0),
            _ => return None,
        };
        if module.push_bytes != push_bytes
            || u64::from(module.stride) != op.stride()
            || !(1..=64).contains(&module.local_x)
        {
            return None;
        }
        match module.source {
            Source::Constant(lane) if lane < abi::SUBGROUP_SIZE => {}
            Source::Push { offset } if offset.is_multiple_of(4) && offset < push_bytes => {
                push_mask |= 1 << (offset / 4);
            }
            _ => return None,
        }
        // A raw two-member block may retain the unused source word. An
        // optimized block starting at byte four cannot supply that word.
        if push_mask & !declared_push_mask != 0 {
            return None;
        }
        // Whether a field is read and whether a feature is required are
        // independent. A specialization can resolve a source to a constant.
        let f = module.requires;
        if !f.basic || !f.ballot {
            return None;
        }
        let mut requires = 0;
        for (used, bit) in [
            (f.dynamic_id, abi::BALLOT_DYNAMIC),
            (f.extended_types, abi::BALLOT_EXTENDED),
            (f.int8, abi::BALLOT_INT8),
            (f.int16, abi::BALLOT_INT16),
            (f.float16, abi::BALLOT_FLOAT16),
            (f.int64, abi::BALLOT_INT64),
            (f.maintenance4, abi::BALLOT_MAINTENANCE4),
        ] {
            if used {
                requires |= bit;
            }
        }
        Some(Self {
            info: BallotInfo {
                set: module.set,
                binding: module.binding,
                local_x: module.local_x,
                stride: module.stride,
                push_bytes,
                requires,
                push_mask,
                declared_push_mask,
            },
            source: module.source,
            op,
        })
    }

    fn check(
        &self,
        offset: u64,
        groups: u32,
        range: u64,
        capacity: u64,
        bytes: usize,
    ) -> Option<Dispatch1D> {
        let grid = Dispatch1D::new(groups, self.info.local_x).ok()?;
        let required = u64::from(groups) * u64::from(self.info.local_x) * self.op.stride();
        if bytes != self.info.push_bytes as usize
            || !offset.is_multiple_of(4)
            || range < required
            || offset.checked_add(range)? > capacity
        {
            return None;
        }
        Some(grid)
    }

    pub(super) fn params(&self, read: impl Fn(usize) -> u32) -> Option<[u32; 2]> {
        let lane = match self.source {
            Source::Constant(lane) => lane,
            Source::Push { offset } => read(offset as usize),
        };
        // Do not infer the active mask from local X. A valid but inactive
        // source leaves the broadcast undefined, not the entire dispatch.
        if lane >= abi::SUBGROUP_SIZE {
            return None;
        }
        let predicate = match self.op {
            BallotOperation::Ballot { .. } => read(4),
            BallotOperation::Packed { .. } => 0,
        };
        Some([lane, predicate])
    }
}

pub(super) unsafe extern "C" fn compile(
    words: *const u32,
    count: usize,
    entry: *const c_char,
    specs: *const u32,
    n: usize,
    out: *mut BallotInfo,
) -> Handle {
    if out.is_null() || !out.is_aligned() {
        return null_mut();
    }
    // SAFETY: the caller provides one writable reflection record.
    unsafe {
        out.write(BallotInfo::default());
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
    // SAFETY: the aligned input slices and entry name live for this call.
    // No storage from the application survives reflection.
    let (code, name, values) = unsafe {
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
    let Ok(name) = name else {
        return null_mut();
    };
    let Some(program) = ballot::reflect(code, name, values)
        .ok()
        .and_then(Program::new)
    else {
        return null_mut();
    };
    let info = program.info;
    let token = allocate(program);
    if !token.is_null() {
        unsafe {
            out.write(info);
        }
    }
    token.cast()
}

pub(super) unsafe extern "C" fn destroy(token: Handle) {
    // SAFETY: final release of a token allocated by compile, or null.
    unsafe { release(token.cast::<Program>()) }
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
        || !token.cast::<Program>().is_aligned()
        || buffer.is_null()
        || !buffer.cast::<Buffer>().is_aligned()
        || push.is_null()
    {
        return null_mut();
    }
    // SAFETY: the caller pins the three typed handles until this call
    // returns. The BO lease is independently retained by the GPU job.
    let (d, p, b) = unsafe {
        (
            &*device.cast::<Device>(),
            &*token.cast::<Program>(),
            &*buffer.cast::<Buffer>(),
        )
    };
    let Some(grid) = p.check(offset, groups, range, b.size(), bytes) else {
        return null_mut();
    };
    // SAFETY: new() checked the reflected positions against push_bytes.
    // Read only used fields, so optimized-out words need no initialization.
    let Some(params) =
        p.params(|at| unsafe { u32::from_le(push.add(at).cast::<u32>().read_unaligned()) })
    else {
        return null_mut();
    };
    crate::fence::issue(|| d.dispatch_ballot(p.op, grid, b, offset, params, &[]))
}
