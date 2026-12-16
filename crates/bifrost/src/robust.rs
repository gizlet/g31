//! Word-granular protection for the driver's closed, X-only SSBO programs.
//! All effects are indexed by X and none of the programs observe the group
//! count. Trim only whole groups whose rows are entirely beyond the binding.
//! A retained partial group still executes its original lane operations.
use crate::{
    COMPUTE_BYTES, Dispatch1D, Error,
    compute::checked_record,
    end,
    isa::{self, ADD_NOP, FMA_NOP, extended, full_ports},
};

const NEXT: u128 = 3 << 11 | 1 << 16;
pub(crate) const GUARD_BYTES: usize = 96;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    original: Dispatch1D,
    live: Dispatch1D,
    stride: u64,
    range: u64,
    scratch: u64,
}

impl Plan {
    /// For a short but otherwise valid binding. Each job owns a distinct
    /// zeroed scratch allocation of at least 64 * stride bytes until retirement.
    pub fn new(grid: Dispatch1D, stride: u64, range: u64, scratch: u64) -> Result<Self, Error> {
        if !matches!(stride, 4 | 8 | 16 | 32 | 64 | 128) {
            return Err(Error::InvalidStride);
        }
        if range == 0 || range >= grid.output_bytes() / 4 * stride {
            return Err(Error::InvalidExtent);
        }
        end(scratch, 64 * stride, 4)?;
        let (_, local) = grid.dimensions();
        let groups = range.div_ceil(u64::from(local) * stride);
        let live = Dispatch1D::new(groups as u32, local)?;
        Ok(Self {
            original: grid,
            live,
            stride,
            range,
            scratch,
        })
    }
    pub fn original_grid(self) -> Dispatch1D {
        self.original
    }
    pub fn grid(self) -> Dispatch1D {
        self.live
    }
    pub fn stride(self) -> u64 {
        self.stride
    }
    pub fn range(self) -> u64 {
        self.range
    }
    pub fn scratch(self) -> u64 {
        self.scratch
    }
    pub fn scratch_bytes(self) -> u64 {
        64 * self.stride
    }

    pub(crate) fn require(self, stride: u64) -> Result<(), Error> {
        if self.stride == stride {
            Ok(())
        } else {
            Err(Error::InvalidStride)
        }
    }
    fn threshold(self, k: u64) -> u64 {
        self.range / self.stride + u64::from(k + 4 <= self.range % self.stride)
    }
    // r0 advances by 4 after each sequential store. It must be reselected
    // only when the threshold drops, at most once after the initial guard.
    pub(crate) fn select(self, k: u64) -> bool {
        k == 0 || k == ((self.range % self.stride) & !3)
    }
    pub(crate) fn record_bytes(self, base: usize, fields: u64) -> usize {
        let boundary = (self.range % self.stride) / 4;
        base + GUARD_BYTES * (1 + usize::from(boundary != 0 && boundary < fields))
    }

    /// Emit three v7 clauses. EC0 keeps even a full 62-word argument block
    /// intact. The comparison uses global X before any address wrap can affect
    /// the decision. At most one group's worth of consecutive X may redirect
    /// to scratch, so X modulo 64 assigns each such invocation its own row.
    pub(crate) fn guard(self, code: &mut Vec<u8>, addr: u8, tmp: u8, k: u64, msg: u8) {
        debug_assert!(k < self.stride && k.is_multiple_of(4));
        let (r, s) = full_ports(tmp, &[60], false).unwrap();
        let fields = (63 * self.stride) | u64::from(self.stride.ilog2()) << 32;
        code.extend(extended(
            r,
            0x319000 | s | 4 << 3 | 5 << 6,
            ADD_NOP,
            NEXT,
            fields,
        ));
        let (r, s) = full_ports(tmp, &[tmp], true).unwrap();
        code.extend(extended(r, FMA_NOP, 0xbc620 | s, NEXT, self.scratch + k));
        // CSEL.u32.ge addr, r60, threshold, tmp, addr. The third register
        // read port is legal for the fourth operand only in this ordering.
        let (r, s) = full_ports(addr, &[60, tmp, addr], false).unwrap();
        code.extend(extended(
            r,
            0x2e7000 | (s & 7) | 4 << 3 | (s & !7) << 3,
            ADD_NOP,
            NEXT | u128::from(msg) << 40,
            self.threshold(k),
        ));
    }

    /// Recover EC0 address literals for the BO graph after comparing the
    /// complete staged shader with a fresh encoding. Each pair is a byte
    /// offset within the scratch BO and its corresponding encoded VA.
    pub fn scratch_refs(self, code: &[u8]) -> Result<Vec<(u64, u64)>, Error> {
        let (body, tail) = code
            .split_at_checked(code.len().saturating_sub(isa::PREFETCH_PADDING))
            .ok_or(Error::Truncated)?;
        if tail != [0; isa::PREFETCH_PADDING] || !body.len().is_multiple_of(16) {
            return Err(Error::InvalidJob);
        }
        let mut refs = Vec::new();
        let mut at = if self.stride == crate::workgroup::STRIDE {
            // WLS accesses are relative to the local-storage descriptor,
            // not the private SSBO sink. Check the workgroup program before
            // skipping its three barriers and four segment-relative messages.
            let program = crate::workgroup::Program::new(self.live.dimensions().1)?;
            if program.robust_code(self)? != code {
                return Err(Error::InvalidJob);
            }
            crate::workgroup::OUTPUT_OFFSET
        } else {
            0
        };
        let mut previous = 0;
        let mut stores = 0;
        while at < body.len() {
            let w = u128::from_le_bytes(body[at..at + 16].try_into().unwrap());
            let msg = ((w >> 118) & 31) as u8;
            if msg == 0 {
                at += if w & 64 == 0 { 32 } else { 16 };
                continue;
            }
            // Derive the field from the message order, independently of
            // the encoded scratch offset. Visibility uses two registers.
            let (k, addr, tmp) = match (self.stride, previous, msg) {
                (16, 0, 5 | 6) => (0, 0, 12),
                (16, 0, 7) => (4, 0, 12),
                (16, 5, 6) => (8, 1, 12),
                (16, 7, 6) => (12, 1, 12),
                (4, 0, 6) => {
                    let result = (w >> 101) & 63;
                    (0, u8::from(result == 0), if result == 12 { 13 } else { 12 })
                }
                (8 | 32 | 64 | 128, _, 6) if stores < self.stride / 4 => (4 * stores, 0, 12),
                _ => return Err(Error::InvalidJob),
            };
            previous = msg;
            stores += 1;
            if self.stride == 16 || self.select(k) {
                let begin = at.checked_sub(GUARD_BYTES).ok_or(Error::Truncated)?;
                let field = &body[begin..at];
                let ec = u64::from_le_bytes(field[48..56].try_into().unwrap());
                let va = (ec >> 4) & !15 | u64::from(field[33] & 15);
                if va != self.scratch + k {
                    return Err(Error::InvalidAddress);
                }
                let mut expected = Vec::with_capacity(GUARD_BYTES);
                self.guard(&mut expected, addr, tmp, k, msg);
                if field != expected {
                    return Err(Error::InvalidJob);
                }
                refs.push((k, va));
            }
            at += 16;
        }
        if refs.is_empty() || at != body.len() {
            return Err(Error::InvalidJob);
        }
        Ok(refs)
    }

    pub(crate) fn job(
        self,
        job: u64,
        code: u64,
        base: u64,
        bytes: usize,
        params: &[u32],
    ) -> Result<[u8; COMPUTE_BYTES], Error> {
        let mut image = checked_record(job, code, bytes as u64, base, params, self.range)?;
        for (start, len) in [
            (job, COMPUTE_BYTES as u64),
            (code, bytes as u64),
            (base, self.range),
        ] {
            if self.scratch < start + len && start < self.scratch + self.scratch_bytes() {
                return Err(Error::Overlap);
            }
        }
        self.live.apply(&mut image);
        Ok(image)
    }

    /// Create the terminal address calculation and STORE for a compiled
    /// scalar or indexed kernel. Only the original result register is live.
    pub fn scalar_suffix(self, result: u8) -> Result<Vec<u8>, Error> {
        self.require(4)?;
        let mut suffix = isa::indexed_store_and_end(result)?;
        let addr = u8::from(result == 0);
        suffix[3][15] &= 7;
        let mut out = suffix[..4].as_flattened().to_vec();
        self.guard(&mut out, addr, if result == 12 { 13 } else { 12 }, 0, 6);
        out.extend(suffix[4]);
        Ok(out)
    }

    /// Companion to scalar_suffix. The compiler owns the verified prefix
    /// and supplies its size including the full zero prefetch tail.
    pub fn scalar_job(
        self,
        job: u64,
        code: u64,
        base: u64,
        bytes: usize,
        params: &[u32],
    ) -> Result<[u8; COMPUTE_BYTES], Error> {
        self.require(4)?;
        if bytes < 16 + 80 + GUARD_BYTES + isa::PREFETCH_PADDING {
            return Err(Error::Truncated);
        }
        self.job(job, code, base, bytes, params)
    }
}
