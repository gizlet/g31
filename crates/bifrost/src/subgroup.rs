//! Fixed-width Mali-G31 compute subgroups. Emit size, count, subgroup ID,
//! hardware lane and election in the first five words of each 32-byte row.
//! Only the global invocation X selects a row. The final three words are
//! owned by the caller.
use crate::{
    COMPUTE_BYTES, Dispatch1D, Error,
    compute::checked_record,
    isa::{self, ADD_NOP, FMA_NOP, clause, extended, full_ports},
};

/// Arm Mali-G31 Performance Counters Reference Guide, section 5.1.1.
/// This width is specific to G31. Other Bifrost v7 models use wider warps.
pub const SIZE: u32 = 4;
pub const STRIDE: u64 = 32;

const CODE_BYTES: usize = 24 * 16 + isa::PREFETCH_PADDING;
const NEXT: u128 = 3 << 11 | 1 << 16;
const STORE: u128 = 6;
const BEFORE_STORE: u128 = NEXT | (STORE << 40);

/// The only FAU uniform pair is the output VA. The launch also preloads
/// r55 (local XY) and r60 (global X). The checked span includes the guard
/// words of the last row and cannot wrap a 32-bit address calculation.
pub fn job(
    job_gpu: u64,
    code_gpu: u64,
    grid: Dispatch1D,
    base: u64,
) -> Result<[u8; COMPUTE_BYTES], Error> {
    let mut job = checked_record(
        job_gpu,
        code_gpu,
        CODE_BYTES as u64,
        base,
        &[],
        grid.output_bytes() / 4 * STRIDE,
    )?;
    grid.apply(&mut job);
    job[240] |= 1 << 7;
    Ok(job)
}

// Global STORE.i32 [r0, u0.w1]. A scalar transfer permits a word-aligned
// SSBO base. Protect the payload and wait for slot 0 before advancing to
// the next field. Keep the original store order across subgroup operations.
fn store(out: &mut Vec<u8>, stage: u8, last: bool) {
    let mut header = (u128::from(stage) << 18) | (STORE << 35);
    if !last {
        header |= NEXT | (1 << 17) | (1 << 24);
    }
    out.extend(clause((32 << 25) | 0x80, FMA_NOP, 0x62c68, header));
    if !last {
        // r1 holds four, the byte stride between consecutive uint fields.
        let (r, s) = full_ports(0, &[0, 1], true).unwrap();
        out.extend(clause(r, FMA_NOP, 0xbc600 | s, NEXT));
    }
}

/// Native JS1 program, including the zeroed prefetch window. Only the
/// local size affects the code. Group count is entirely a launch parameter.
pub fn code(grid: Dispatch1D) -> Vec<u8> {
    let mut out = Vec::with_capacity(CODE_BYTES);
    let (_, local) = grid.dimensions();

    // r0 = u0.w0 + (global X << 5).
    let (r, s) = full_ports(0, &[60], false).unwrap();
    out.extend(extended(
        r,
        0x317000 | s | (3 << 3) | (4 << 6),
        ADD_NOP,
        NEXT,
        u64::from(STRIDE.ilog2()),
    ));
    let (r, s) = full_ports(0, &[0], true).unwrap();
    out.extend(clause(r | 0x80, FMA_NOP, 0xbc620 | s, NEXT));

    for (dst, value) in [(1, SIZE), (2, local.div_ceil(SIZE))] {
        let (r, _) = full_ports(dst, &[], false).unwrap();
        out.extend(extended(r, 0x70196c, ADD_NOP, BEFORE_STORE, value.into()));
        store(&mut out, dst, false);
    }

    // The JM split keeps workgroups separate. Number each run of four
    // local X invocations within its own group, including a short final
    // run. A global shift would cross group boundaries for local X = 7.
    // RSHIFT_AND selects local X bits 2..15, discarding the Y half of r55.
    let (r, s) = full_ports(2, &[55], false).unwrap();
    out.extend(extended(
        r,
        0x309000 | s | (4 << 3) | (5 << 6),
        ADD_NOP,
        BEFORE_STORE,
        (u64::from(SIZE.ilog2()) << 32) | (u64::from(u16::MAX) >> SIZE.ilog2()),
    ));
    store(&mut out, 2, false);

    // FAU 1 is lane_id.x. The physical warp_id in FAU 2 is unrelated
    // to the workgroup-relative subgroup number written above.
    let (r, _) = full_ports(2, &[], false).unwrap();
    out.extend(clause(r | 1, 0x70196c, ADD_NOP, BEFORE_STORE));
    store(&mut out, 2, false);

    // Elect the lowest participating lane. Compare to self to produce
    // an all-ones predicate, then WMASK.subgroup4 with inactive fill 0.
    let (r, s) = full_ports(3, &[2, 2], true).unwrap();
    out.extend(clause(r, FMA_NOP, 0x7b700 | s, NEXT));
    let (r, s) = full_ports(3, &[3], true).unwrap();
    out.extend(clause(r, FMA_NOP, 0x3d710 | s, NEXT));
    // ctz(mask) = CLZ.u32(BITREV.i32(mask)). Every participating lane
    // observes a nonzero mask. ICMP.i32.eq returns a scalar 0 or 1.
    let (r, s) = full_ports(3, &[3], false).unwrap();
    for op in [0x701fc0, 0x701fd0] {
        out.extend(clause(r, op | s, ADD_NOP, NEXT));
    }
    let (r, s) = full_ports(3, &[2, 3], true).unwrap();
    out.extend(clause(r, FMA_NOP, 0x7b300 | s, BEFORE_STORE));
    store(&mut out, 3, true);

    debug_assert_eq!(out.len() + isa::PREFETCH_PADDING, CODE_BYTES);
    out.resize(CODE_BYTES, 0);
    out
}
