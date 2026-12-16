//! G31 workgroup-local storage (WLS) for a zero-initialized uint array.
//! Each invocation reads the reversed peer's initial word, publishes
//! global X + bias at its own index, and reads the peer's new word.
//! All lanes participate in every barrier, including short SSBO tails.
use crate::{
    COMPUTE_BYTES, Dispatch1D, Error, Scratch, Workgroups,
    compute::checked_record,
    isa::{ADD_NOP, FMA_NOP, PREFETCH_PADDING, clause, extended, full_ports},
    robust::Plan,
};

pub const STRIDE: u64 = 8;
const NEXT: u128 = 3 << 11 | 1 << 16;
const LOAD: u128 = 5;
const STORE: u128 = 6;
const BARRIER: u128 = 8;
const STAGING: u128 = 1 << 17;
const WAIT: u128 = 1 << 24;
const BEFORE_STORE: u128 = STORE << 40;
pub(crate) const OUTPUT_OFFSET: usize = 14 * 16;
const CODE_BYTES: usize = OUTPUT_OFFSET + 7 * 16 + PREFETCH_PADDING;

/// One compiled array shape. Array length and local X must agree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Program {
    local: u32,
}

/// A checked WLS plan for one dispatch shape, without per-thread TLS.
/// Allocate and retain a distinct WLS BO for each submitted job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Storage {
    grid: Dispatch1D,
    layout: Scratch,
}

impl Storage {
    /// The encoded grid, after any whole-group reduction for robust access.
    pub fn grid(self) -> Dispatch1D {
        self.grid
    }

    /// Required TLS and WLS byte counts, respectively.
    pub fn sizes(self) -> [u32; 2] {
        self.layout.sizes()
    }

    fn attach(
        self,
        mut image: [u8; COMPUTE_BYTES],
        wls: u64,
        regions: &[(u64, u64)],
    ) -> Result<[u8; COMPUTE_BYTES], Error> {
        // Scratch::encode checks 4 KiB alignment and the whole physical
        // allocation against the 32-bit VA window. The job builder has
        // already validated each of the other regions before this call.
        let descriptor = self.layout.encode(0, wls)?;
        let end = wls + u64::from(self.sizes()[1]);
        if regions
            .iter()
            .any(|&(start, len)| start < end && wls < start + len)
        {
            return Err(Error::Overlap);
        }
        image[209] |= 1 << 3; // RSD shader contains barrier, bit 11.
        image[240] |= 1 << 7; // Local XY in r55, alongside global X in r60.
        image[256..288].copy_from_slice(&descriptor);
        Ok(image)
    }
}

impl Program {
    pub fn new(local: u32) -> Result<Self, Error> {
        Dispatch1D::new(1, local)?;
        Ok(Self { local })
    }

    pub fn local(self) -> u32 {
        self.local
    }

    /// Size a per-job allocation from the device's physical shader mask
    /// and resident workgroup limit. For a protected dispatch supply
    /// plan.grid() so the instance count matches what JM will execute.
    pub fn scratch(
        self,
        grid: Dispatch1D,
        shader_present: u64,
        resident_per_core: u32,
    ) -> Result<Storage, Error> {
        let (groups, local) = grid.dimensions();
        if local != self.local {
            return Err(Error::InvalidExtent);
        }
        // No TLS: the nonzero thread multiplier is unused. WLS is indexed
        // by physical core ID and workgroup instance, not by thread.
        let layout = Scratch::plan(
            shader_present,
            1,
            0,
            Some(Workgroups {
                bytes_per_group: self.local * 4,
                resident_per_core,
                counts: Some([groups, 1, 1]),
            }),
        )?;
        Ok(Storage { grid, layout })
    }

    fn check(self, grid: Dispatch1D, storage: Storage) -> Result<(), Error> {
        if grid.dimensions().1 != self.local {
            return Err(Error::InvalidExtent);
        }
        if storage.grid != grid {
            return Err(Error::InvalidScratch);
        }
        Ok(())
    }

    /// The user VA is u0, the wrapping bias is u1.w0. The separate WLS
    /// pointer is in the local-storage descriptor at job byte 272.
    #[allow(clippy::too_many_arguments)]
    pub fn job(
        self,
        job: u64,
        code: u64,
        base: u64,
        grid: Dispatch1D,
        bias: u32,
        wls: u64,
        storage: Storage,
    ) -> Result<[u8; COMPUTE_BYTES], Error> {
        self.check(grid, storage)?;
        let output = grid.output_bytes() / 4 * STRIDE;
        let mut image = checked_record(job, code, CODE_BYTES as u64, base, &[bias], output)?;
        grid.apply(&mut image);
        storage.attach(
            image,
            wls,
            &[
                (job, COMPUTE_BYTES as u64),
                (code, CODE_BYTES as u64),
                (base, output),
            ],
        )
    }

    /// The WLS allocation and the sink for out-of-range stores are
    /// independent. WLS remains live even if every output word is short.
    #[allow(clippy::too_many_arguments)]
    pub fn robust_job(
        self,
        job: u64,
        code: u64,
        base: u64,
        plan: Plan,
        bias: u32,
        wls: u64,
        storage: Storage,
    ) -> Result<[u8; COMPUTE_BYTES], Error> {
        plan.require(STRIDE)?;
        self.check(plan.grid(), storage)?;
        let size = plan.record_bytes(CODE_BYTES, 2);
        let image = plan.job(job, code, base, size, &[bias])?;
        storage.attach(
            image,
            wls,
            &[
                (job, COMPUTE_BYTES as u64),
                (code, size as u64),
                (base, plan.range()),
                (plan.scratch(), plan.scratch_bytes()),
            ],
        )
    }

    pub fn code(self) -> Vec<u8> {
        self.emit(None)
    }

    pub fn robust_code(self, plan: Plan) -> Result<Vec<u8>, Error> {
        plan.require(STRIDE)?;
        if plan.grid().dimensions().1 != self.local {
            return Err(Error::InvalidExtent);
        }
        Ok(self.emit(Some(plan)))
    }

    fn emit(self, plan: Option<Plan>) -> Vec<u8> {
        let length = plan.map_or(CODE_BYTES, |p| p.record_bytes(CODE_BYTES, 2));
        let mut out = Vec::with_capacity(length);
        // r1 = 4 * local X, r2 = 4 * (local size - 1) - r1.
        let (r, s) = full_ports(1, &[55], false).unwrap();
        out.extend(clause(r, 0x700cc8 | s, ADD_NOP, NEXT));
        let (r, s) = full_ports(1, &[1], false).unwrap();
        out.extend(extended(r, 0x317118 | s, ADD_NOP, NEXT, 2));
        let (r, s) = full_ports(2, &[1], true).unwrap();
        out.extend(extended(
            r,
            FMA_NOP,
            0xbd604 | s << 3,
            NEXT,
            u64::from((self.local - 1) * 4),
        ));
        let (r, s) = full_ports(5, &[60], true).unwrap();
        out.extend(clause(r | 0x81, FMA_NOP, 0xbc620 | s, NEXT));
        let (r, _) = full_ports(3, &[], false).unwrap();
        out.extend(clause(r, 0x70196b, ADD_NOP, NEXT | BEFORE_STORE));

        // Each new group zeroes its own WLS slot, even when JM reuses a
        // dirty instance. The middle barrier prevents an early overwrite
        // before the slower lanes have captured their peer's initial value.
        shared(&mut out, STORE, 1, 3, Some(LOAD));
        shared(&mut out, LOAD, 2, 4, Some(STORE));
        shared(&mut out, STORE, 1, 5, Some(LOAD));
        shared(&mut out, LOAD, 2, 6, None);
        debug_assert_eq!(out.len(), OUTPUT_OFFSET);

        // Only output addresses may be redirected. There is no predication
        // or early lane exit before the final peer load.
        let (r, s) = full_ports(0, &[60], false).unwrap();
        out.extend(extended(
            r,
            0x317118 | s,
            ADD_NOP,
            NEXT,
            STRIDE.ilog2().into(),
        ));
        let (r, s) = full_ports(0, &[0], true).unwrap();
        for (field, stage) in [(0, 4u128), (4, 6)] {
            let guard = plan.filter(|p| p.select(field));
            let h = if guard.is_some() {
                NEXT
            } else {
                NEXT | BEFORE_STORE
            };
            if field == 0 {
                out.extend(clause(r | 0x80, FMA_NOP, 0xbc620 | s, h));
            } else {
                out.extend(extended(r, FMA_NOP, 0xbc620 | s, h, 4));
            }
            if let Some(p) = guard {
                p.guard(&mut out, 0, 12, field, STORE as u8);
            }
            let end = if field == 0 { NEXT | STAGING | WAIT } else { 0 };
            out.extend(clause(
                32 << 25 | 0x80,
                FMA_NOP,
                0x62c68,
                end | stage << 18 | STORE << 35,
            ));
        }
        out.extend([0; PREFETCH_PADDING]);
        debug_assert_eq!(out.len(), length);
        out
    }
}

// v7 LOAD/STORE.i32 use segment 2 (WLS), a register byte offset and a
// zero high word. Mesa 26.2.8 bi_scoreboard.c and bi_pack.c require
// BARRIER in slot seven, with all six normal slots drained beforehand
// and slot seven waited on immediately afterwards.
fn shared(out: &mut Vec<u8>, kind: u128, address: u128, stage: u128, after_barrier: Option<u128>) {
    let (op, staging) = if kind == LOAD {
        (0x60ca0, 0)
    } else {
        (0x62ca0, STAGING)
    };
    let dependency = if after_barrier.is_some() {
        0x3f << 24 | BARRIER << 40
    } else {
        WAIT
    };
    let h = NEXT | staging | stage << 18 | kind << 35 | dependency;
    out.extend(clause(32 << 25 | address << 20, FMA_NOP, op, h));
    if let Some(next) = after_barrier {
        let h = NEXT | 0x80 << 24 | 7 << 32 | BARRIER << 35 | next << 40;
        out.extend(clause(34 << 25, FMA_NOP, 0xd7874, h));
    }
}
