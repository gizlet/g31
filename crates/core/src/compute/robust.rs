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

trait Program {
    fn input_words(&self) -> Option<usize>;
    fn program<'a>(
        &'a self,
        words: &'a [u32],
        groups: u32,
    ) -> Option<(RobustProgram<'a>, Dispatch1D)>;
    fn used(&self, index: usize) -> bool {
        index < 62
    }
}
impl Program for Module {
    fn input_words(&self) -> Option<usize> {
        Some(input_bytes(self)? / 4)
    }
    fn program<'a>(
        &'a self,
        words: &'a [u32],
        groups: u32,
    ) -> Option<(RobustProgram<'a>, Dispatch1D)> {
        let [x, 1, 1] = self.local_size else {
            return None;
        };
        let grid = Dispatch1D::new(groups, x).ok()?;
        let data = words.get(..usize::from(self.kernel.stats().input_words))?;
        let program = if self.kernel.indexed() {
            RobustProgram::Indexed(&self.kernel, data)
        } else {
            if x != 1 || groups != 1 {
                return None;
            }
            RobustProgram::Scalar(&self.kernel, data)
        };
        Some((program, grid))
    }
}
impl Program for visibility::Module {
    fn input_words(&self) -> Option<usize> {
        Some(if self.producer { 3 } else { 0 })
    }
    fn program<'a>(
        &'a self,
        words: &'a [u32],
        groups: u32,
    ) -> Option<(RobustProgram<'a>, Dispatch1D)> {
        let params = if self.producer {
            words.try_into().ok()?
        } else {
            [0; 3]
        };
        Some((
            RobustProgram::Visibility(self.producer, params),
            Dispatch1D::new(groups, self.local_x).ok()?,
        ))
    }
}
impl Program for subgroup::Module {
    fn input_words(&self) -> Option<usize> {
        Some(0)
    }
    fn program<'a>(&'a self, _: &'a [u32], groups: u32) -> Option<(RobustProgram<'a>, Dispatch1D)> {
        Some((
            RobustProgram::Subgroup,
            Dispatch1D::new(groups, self.local_x).ok()?,
        ))
    }
}
impl Program for dot::Module {
    fn input_words(&self) -> Option<usize> {
        Some(self.shape.push_words())
    }
    fn program<'a>(
        &'a self,
        words: &'a [u32],
        groups: u32,
    ) -> Option<(RobustProgram<'a>, Dispatch1D)> {
        Some((
            RobustProgram::Dot(self.shape, words),
            Dispatch1D::new(groups, self.local_x).ok()?,
        ))
    }
}
impl Program for ballot::Program {
    fn input_words(&self) -> Option<usize> {
        Some(self.info.push_bytes as usize / 4)
    }
    fn used(&self, index: usize) -> bool {
        self.info.push_mask & (1 << index) != 0
    }
    fn program<'a>(
        &'a self,
        words: &'a [u32],
        groups: u32,
    ) -> Option<(RobustProgram<'a>, Dispatch1D)> {
        let params = self.params(|at| words[at / 4])?;
        Some((
            RobustProgram::Ballot(self.op, params),
            Dispatch1D::new(groups, self.info.local_x).ok()?,
        ))
    }
}

pub(super) fn span(offset: u64, range: u64, capacity: u64) -> bool {
    offset.is_multiple_of(4)
        && range != 0
        && offset.checked_add(range).is_some_and(|end| end <= capacity)
}

fn arguments<P: Program>(p: &P, push: *const u8, bytes: usize, groups: u32) -> bool {
    bytes <= 62 * 4
        && bytes.is_multiple_of(4)
        && (bytes == 0 || !push.is_null())
        && (1..=65535).contains(&groups)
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
    if device.is_null()
        || !device.cast::<Device>().is_aligned()
        || token.is_null()
        || !token.cast::<P>().is_aligned()
        || bo.is_null()
        || !bo.cast::<Buffer>().is_aligned()
    {
        return null_mut();
    }
    // SAFETY: each slot is paired with its compiler. The caller holds
    // all three immutable objects until the backend has its own leases.
    let (d, p, b) = unsafe {
        (
            &*device.cast::<Device>(),
            &*token.cast::<P>(),
            &*bo.cast::<Buffer>(),
        )
    };
    if !arguments(p, push, bytes, groups) || !span(offset, range, b.size()) {
        return null_mut();
    }
    let mut values = [0u32; 62];
    let words = &mut values[..bytes / 4];
    for (i, v) in words.iter_mut().enumerate() {
        // SAFETY: unused ballot fields may be uninitialized. Read only
        // the compiled inputs and allow unaligned application storage.
        if p.used(i) {
            *v = u32::from_le(unsafe { push.add(i * 4).cast::<u32>().read_unaligned() })
        }
    }
    let Some((program, grid)) = p.program(words, groups) else {
        return null_mut();
    };
    crate::fence::issue(|| d.dispatch_robust(program, grid, b, offset, range, &[]))
}
