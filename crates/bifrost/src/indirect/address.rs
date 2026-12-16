//! Physical-storage consumers keep their original root set. The patcher
//! never dereferences a GPU address table. The submitter must retain the
//! full address closure, including late candidates, until retirement.
use super::*;
use crate::address::Operation;

impl Plan {
    /// The submitter bounds groups from all applicable roots. A zero
    /// bound produces a one-group placeholder that cannot execute.
    pub fn address(local_x: u32, max_groups: u32) -> Result<Self, Error> {
        Ok(Self {
            kind: Kind::Address,
            grid: Dispatch1D::new(max_groups.max(1), local_x)?,
            limit: max_groups,
            stride: 0,
            range: 0,
            guarded: false,
            empty_y_limit: 1,
        })
    }

    /// Encode the typed upper bound. Only the GPU can select a group count.
    pub fn address_template(self, a: Addresses, op: Operation, push: &[u8]) -> Result<Job, Error> {
        if self.kind != Kind::Address || a.sink != 0 {
            return Err(Error::InvalidJob);
        }
        let job = op.job(a.consumer, a.consumer_code, self.grid, push)?;
        if a.output != u64::from_le_bytes(job[320..328].try_into().unwrap()) {
            return Err(Error::InvalidAddress);
        }
        Ok(job)
    }

    /// Check every statically encoded root against the two private jobs
    /// and their executables. op.job already checked the consumer pair.
    /// Input arguments can refer to the same data as an address root.
    pub fn prepare_address(
        self,
        a: Addresses,
        op: Operation,
        push: &[u8],
        direct: &Job,
        code: &[u8],
    ) -> Result<Prepared, Error> {
        let expected = self.address_template(a, op, push)?;
        if expected != *direct || code != op.code() {
            return Err(Error::InvalidJob);
        }
        let length = self.grid.output_bytes();
        let roots = match op {
            Operation::Direct => [length, length, 0],
            Operation::Publish => [16, 4, 4],
            Operation::Indirect => [16, 0, 0],
        };
        let helper_code_bytes = kernel()?.code().len() as u64;
        let helper_end = end(a.helper, COMPUTE_BYTES as u64, 64)?;
        let code_end = end(a.helper_code, helper_code_bytes, 16)?;
        for (raw, span) in push.as_chunks::<8>().0.iter().zip(roots) {
            if span == 0 {
                continue;
            }
            let start = u64::from_le_bytes(*raw);
            let last = end(start, span, 4)?;
            if start < helper_end && a.helper < last || start < code_end && a.helper_code < last {
                return Err(Error::Overlap);
            }
        }
        self.arm(
            expected,
            References {
                addresses: a,
                helper_code_bytes,
                consumer_code_bytes: code.len() as u64,
                output_bytes: roots[0],
                sink_bytes: 0,
                sink_refs: Vec::new(),
                wls: None,
            },
        )
    }
}
