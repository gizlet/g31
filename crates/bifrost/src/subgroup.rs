//! Fixed-width Mali-G31 compute subgroups. Emit size, count, subgroup ID,
//! hardware lane and election in the first five words of each 32-byte row.
//! Only the global invocation X selects a row. The final three words are
//! owned by the caller.
use crate::{
    COMPUTE_BYTES, Dispatch1D, Error,
    compute::checked_record,
    isa::{self, record::Record},
    robust::Plan,
};

/// Arm Mali-G31 Performance Counters Reference Guide, section 5.1.1.
/// This width is specific to G31. Other Bifrost v7 models use wider warps.
pub const SIZE: u32 = 4;
pub const STRIDE: u64 = 32;

const CODE_BYTES: usize = 24 * 16 + isa::PREFETCH_PADDING;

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

pub fn robust_job(
    job: u64,
    code: u64,
    base: u64,
    plan: Plan,
) -> Result<[u8; COMPUTE_BYTES], Error> {
    plan.require(STRIDE)?;
    let mut image = plan.job(job, code, base, plan.record_bytes(CODE_BYTES, 5), &[])?;
    image[240] |= 1 << 7;
    Ok(image)
}

/// Native JS1 program including the zeroed prefetch tail.
pub fn code(grid: Dispatch1D) -> Vec<u8> {
    emit(grid, None)
}

pub fn robust_code(plan: Plan) -> Result<Vec<u8>, Error> {
    plan.require(STRIDE)?;
    Ok(emit(plan.grid(), Some(plan)))
}

fn emit(grid: Dispatch1D, plan: Option<Plan>) -> Vec<u8> {
    // The increment constant in r1 is also our first result, subgroup size.
    let mut b = Record::new(STRIDE, CODE_BYTES, plan, 1);
    let (_, local) = grid.dimensions();
    b.store(1, false);
    b.literal(2, local.div_ceil(SIZE));
    b.store(2, false);
    // Number local X runs within each workgroup, including a short final
    // run. Using global X here would cross group boundaries for local=7.
    // RSHIFT_AND selects bits 2..15, discarding the Y half of r55.
    b.immediate_pair(
        2,
        &[55],
        0x309000 | 4 << 3 | 5 << 6,
        (u64::from(SIZE.ilog2()) << 32) | (u64::from(u16::MAX) >> SIZE.ilog2()),
    );
    b.store(2, false);
    // Read lane_id.x from FAU 1. Redirecting individual stores leaves all
    // retained lanes active for the subgroup election.
    b.fma(2, &[], 0x70196c, 1);
    b.store(2, false);
    b.add(3, &[2, 2], 0x7b700, 0);
    b.add(3, &[3], 0x3d710, 0);
    // ctz(active) = CLZ.u32(BITREV.i32(mask)).
    b.fma(3, &[3], 0x701fc0, 0);
    b.fma(3, &[3], 0x701fd0, 0);
    b.add(3, &[2, 3], 0x7b300, 0);
    b.store(3, true);
    b.finish()
}
