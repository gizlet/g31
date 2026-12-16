//! The number of atomic side effects is never reduced to fit the range.
use super::*;
use crate::atomic::{Guarded, Program};

impl Plan {
    pub fn atomic(local: u32, range: u64, return_values: bool) -> Result<Self, Error> {
        Dispatch1D::new(1, local)?;
        if !(4..=u64::from(u32::MAX)).contains(&range) {
            return Err(Error::InvalidExtent);
        }
        let limit = if return_values {
            ((range - 4) / (4 * u64::from(local))).min(u64::from(GROUP_MAX)) as u32
        } else {
            GROUP_MAX
        };
        Ok(Self {
            kind: Kind::Atomic {
                return_values,
                unbound: false,
                vk_robust: None,
            },
            grid: Dispatch1D::new(limit.max(1), local)?,
            limit,
            stride: 0,
            range,
            guarded: false,
            empty_y_limit: GROUP_MAX,
        })
    }

    /// Bind only a private four-byte placeholder. The counter is absent
    /// from the application, so even a discard-only operation must never
    /// execute. A legal empty command still has a real retiring JM pair.
    pub fn atomic_unbound(local: u32, return_values: bool) -> Result<Self, Error> {
        let mut plan = Self::atomic(local, 4, true)?;
        plan.kind = Kind::Atomic {
            return_values,
            unbound: true,
            vk_robust: None,
        };
        Ok(plan)
    }
    pub fn is_atomic_unbound(self) -> bool {
        matches!(self.kind, Kind::Atomic { unbound: true, .. })
    }
    /// For an absent counter, the caller supplies a private four-byte
    /// counter. A robust binding with no room for any old value must
    /// already use the discard-only form.
    pub fn atomic_vk(
        local: u32,
        range: u64,
        return_values: bool,
        robust: bool,
    ) -> Result<Self, Error> {
        if range == 0 || (robust && return_values && range < 8) {
            return Err(Error::InvalidExtent);
        }
        let unbound = range < 4;
        let mut plan = if unbound && !robust {
            Self::atomic_unbound(local, return_values)?
        } else {
            Self::atomic(local, range.max(4), return_values)?
        };
        plan.kind = Kind::Atomic {
            return_values,
            unbound,
            vk_robust: Some(robust),
        };
        plan.empty_y_limit = 1;
        if robust && return_values && plan.limit < GROUP_MAX {
            plan.grid = Dispatch1D::new(GROUP_MAX, local)?;
            plan.limit = GROUP_MAX;
            Guarded::new(plan.grid, range)?;
            plan.guarded = true;
        }
        Ok(plan)
    }

    pub fn atomic_robust(self) -> Option<bool> {
        match self.kind {
            Kind::Atomic { vk_robust, .. } => vk_robust,
            _ => None,
        }
    }

    pub fn atomic_guard(self) -> Option<Guarded> {
        if self.guarded && self.atomic_robust() == Some(true) {
            // Both fields are set exclusively by atomic_vk after validation.
            Some(Guarded::new(self.grid, self.range).unwrap())
        } else {
            None
        }
    }

    pub fn prepare_atomic(
        self,
        a: Addresses,
        program: Program,
        code: &[u8],
    ) -> Result<Prepared, Error> {
        if !matches!(self.kind,Kind::Atomic{return_values,..} if return_values==program.return_values)
        {
            return Err(Error::InvalidJob);
        }
        let (consumer, output_bytes) = if let Some(guard) = self.atomic_guard() {
            if code != guard.code(program)? {
                return Err(Error::InvalidJob);
            }
            (
                guard.job(program, a.consumer, a.consumer_code, a.output, a.sink)?,
                guard.output_bytes(),
            )
        } else {
            if a.sink != 0 || code != program.code() {
                return Err(Error::InvalidJob);
            }
            // Only NULL may select a template with no valid nonzero group.
            let grid = (self.limit != 0).then_some(self.grid);
            (
                program.template(a.consumer, a.consumer_code, grid, a.output)?,
                grid.map_or(4, |g| program.output_bytes(g)),
            )
        };
        let mut prepared = self.arm(
            consumer,
            References {
                addresses: a,
                helper_code_bytes: kernel()?.code().len() as u64,
                consumer_code_bytes: code.len() as u64,
                output_bytes,
                sink_bytes: self.sink_bytes(),
                wls: None,
                sink_refs: Vec::new(),
            },
        )?;
        prepared.atomic_program = Some(program);
        Ok(prepared)
    }
}
