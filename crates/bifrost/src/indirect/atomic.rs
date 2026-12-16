//! The number of atomic side effects is never reduced to fit the range.
use super::*;
use crate::atomic::Program;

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
        };
        Ok(plan)
    }
    pub fn is_atomic_unbound(self) -> bool {
        matches!(self.kind, Kind::Atomic { unbound: true, .. })
    }
    pub fn prepare_atomic(
        self,
        a: Addresses,
        program: Program,
        code: &[u8],
    ) -> Result<Prepared, Error> {
        if !matches!(self.kind,Kind::Atomic{return_values,..} if return_values==program.return_values)
            || a.sink != 0
            || code != program.code()
        {
            return Err(Error::InvalidJob);
        }
        // A four-byte range with active returns admits only an empty
        // command. The existing 1D helper rejects any positive count
        // before it can select the placeholder's one-group grid.
        let grid = (self.limit != 0).then_some(self.grid);
        let consumer = program.template(a.consumer, a.consumer_code, grid, a.output)?;
        let mut prepared = self.arm(
            consumer,
            References {
                addresses: a,
                helper_code_bytes: kernel()?.code().len() as u64,
                consumer_code_bytes: code.len() as u64,
                output_bytes: grid.map_or(4, |g| program.output_bytes(g)),
                sink_bytes: 0,
                wls: None,
                sink_refs: Vec::new(),
            },
        )?;
        prepared.atomic_program = Some(program);
        Ok(prepared)
    }
}
