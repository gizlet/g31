//! Range-aware submissions use the typed handles produced by the
//! original compiler tables. No untrusted discriminant selects a cast.
use super::{Buffer, Device, Handle, Module, ballot, input_bytes, null_mut};
use g31_abi::RobustSubmit;
use g31_compiler::{dot, subgroup, visibility};
use g31_linux::{Dispatch1D, RobustProgram};

#[cfg(test)]
mod tests;

pub(super) const STANDARD: RobustSubmit = submit::<Module>;
pub(super) const VISIBILITY: RobustSubmit = submit::<visibility::Module>;
pub(super) const SUBGROUP: RobustSubmit = submit::<subgroup::Module>;
pub(super) const DOT: RobustSubmit = submit::<dot::Module>;
pub(super) const BALLOT: RobustSubmit = submit::<ballot::Program>;

pub(super) trait Program {
    fn input_words(&self) -> Option<usize>;
    // Local X comes from reflection. The execution grid for an indirect
    // submission is intentionally absent from this representation.
    fn bindings<'a>(&'a self, words: &'a [u32]) -> Option<(RobustProgram<'a>, u32)>;
    fn program<'a>(
        &'a self,
        words: &'a [u32],
        groups: u32,
    ) -> Option<(RobustProgram<'a>, Dispatch1D)> {
        let (program, local) = self.bindings(words)?;
        if matches!(program, RobustProgram::Scalar(..)) && groups != 1 {
            return None;
        }
        Some((program, Dispatch1D::new(groups, local).ok()?))
    }
    fn used(&self, index: usize) -> bool {
        index < 62
    }
}
impl Program for Module {
    fn input_words(&self) -> Option<usize> {
        Some(input_bytes(self)? / 4)
    }
    fn bindings<'a>(&'a self, words: &'a [u32]) -> Option<(RobustProgram<'a>, u32)> {
        let [x, 1, 1] = self.local_size else {
            return None;
        };
        let data = words.get(..usize::from(self.kernel.stats().input_words))?;
        let program = if self.kernel.indexed() {
            RobustProgram::Indexed(&self.kernel, data)
        } else {
            if x != 1 {
                return None;
            }
            RobustProgram::Scalar(&self.kernel, data)
        };
        Some((program, x))
    }
}
impl Program for visibility::Module {
    fn input_words(&self) -> Option<usize> {
        Some(if self.producer { 3 } else { 0 })
    }
    fn bindings<'a>(&'a self, words: &'a [u32]) -> Option<(RobustProgram<'a>, u32)> {
        let params = if self.producer {
            words.try_into().ok()?
        } else {
            [0; 3]
        };
        Some((
            RobustProgram::Visibility(self.producer, params),
            self.local_x,
        ))
    }
}
impl Program for subgroup::Module {
    fn input_words(&self) -> Option<usize> {
        Some(0)
    }
    fn bindings<'a>(&'a self, _: &'a [u32]) -> Option<(RobustProgram<'a>, u32)> {
        Some((RobustProgram::Subgroup, self.local_x))
    }
}
impl Program for dot::Module {
    fn input_words(&self) -> Option<usize> {
        Some(self.shape.push_words())
    }
    fn bindings<'a>(&'a self, words: &'a [u32]) -> Option<(RobustProgram<'a>, u32)> {
        Some((RobustProgram::Dot(self.shape, words), self.local_x))
    }
}
impl Program for ballot::Program {
    fn input_words(&self) -> Option<usize> {
        Some(self.info.push_bytes as usize / 4)
    }
    fn used(&self, index: usize) -> bool {
        self.info.push_mask & (1 << index) != 0
    }
    fn bindings<'a>(&'a self, words: &'a [u32]) -> Option<(RobustProgram<'a>, u32)> {
        let params = self.params(|at| words[at / 4])?;
        Some((RobustProgram::Ballot(self.op, params), self.info.local_x))
    }
}

pub(super) fn span(offset: u64, range: u64, capacity: u64) -> bool {
    offset.is_multiple_of(4)
        && range != 0
        && offset.checked_add(range).is_some_and(|end| end <= capacity)
}

fn arguments<P: Program>(p: &P, push: *const u8, bytes: usize, groups: u32) -> bool {
    (1..=65535).contains(&groups) && push_size(p, push, bytes)
}
pub(super) fn push_size<P: Program>(p: &P, push: *const u8, bytes: usize) -> bool {
    bytes <= 62 * 4
        && bytes.is_multiple_of(4)
        && (bytes == 0 || !push.is_null())
        && p.input_words() == Some(bytes / 4)
}

unsafe extern "C" fn submit<P: Program>(
    device: Handle,
    token: Handle,
    push: *const u8,
    bytes: usize,
    bo: Handle,
    offset: u64,
    groups: u32,
    range: u64,
) -> Handle {
    let Some((d, p, b)) = (unsafe { handles::<P>(device, token, bo) }) else {
        return null_mut();
    };
    if !arguments(p, push, bytes, groups) || !span(offset, range, b.size()) {
        return null_mut();
    }
    let mut values = [0u32; 62];
    let words = unsafe { stage(p, push, bytes, &mut values) };
    let Some((program, grid)) = p.program(words, groups) else {
        return null_mut();
    };
    crate::fence::issue(|| d.dispatch_robust(program, grid, b, offset, range, &[]))
}

// SAFETY: only the compile table's statically paired submit slot may
// borrow each opaque program. All handles live through the call.
pub(super) unsafe fn handles<'a, P>(
    device: Handle,
    token: Handle,
    bo: Handle,
) -> Option<(&'a Device, &'a P, &'a Buffer)> {
    if device.is_null()
        || !device.cast::<Device>().is_aligned()
        || token.is_null()
        || !token.cast::<P>().is_aligned()
        || bo.is_null()
        || !bo.cast::<Buffer>().is_aligned()
    {
        return None;
    }
    // SAFETY: each slot is paired with its compiler. The caller holds
    // all three immutable objects until the backend has its own leases.
    Some(unsafe {
        (
            &*device.cast::<Device>(),
            &*token.cast::<P>(),
            &*bo.cast::<Buffer>(),
        )
    })
}

// SAFETY: push_size checked bytes and the caller grants access to
// the reflected words. Descriptor data is never read through this pointer.
pub(super) unsafe fn stage<'a, P: Program>(
    p: &P,
    push: *const u8,
    bytes: usize,
    values: &'a mut [u32; 62],
) -> &'a [u32] {
    let words = &mut values[..bytes / 4];
    for (i, v) in words.iter_mut().enumerate() {
        // SAFETY: unused ballot fields may be uninitialized. Read only
        // the compiled inputs and allow unaligned application storage.
        if p.used(i) {
            *v = u32::from_le(unsafe { push.add(i * 4).cast::<u32>().read_unaligned() })
        }
    }

    words
}
