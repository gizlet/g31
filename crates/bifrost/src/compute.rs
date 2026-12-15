//! One-invocation compute dispatch with a single scalar output. The command
//! image owns the mutable header, RSD, TLS descriptor and push uniforms, so
//! only the executable BO needs to be shared across concurrent submissions.

use crate::{Error, JobType, double, end, isa, single, word};

pub const COMPUTE_BYTES: usize = 576;

/// The caller owns three resident allocations. The executable must include
/// the final prefetch tail and lie in a single 16 MiB code segment. Inputs
/// are copied by value. u0 is reserved for the output address.
pub fn encode_scalar_compute(
    job_gpu: u64,
    code_gpu: u64,
    code_bytes: u64,
    dst_gpu: u64,
    inputs: &[u32],
) -> Result<[u8; COMPUTE_BYTES], Error> {
    if inputs.len() > usize::from(isa::MAX_INPUT_WORDS) {
        return Err(Error::InvalidUniform);
    }
    let job = job_gpu..end(job_gpu, COMPUTE_BYTES as u64, 64)?;
    let code = code_gpu..end(code_gpu, code_bytes, 16)?;
    let output = dst_gpu..end(dst_gpu, 4, 4)?;
    if !code_bytes.is_multiple_of(16)
        || code_bytes < 32 + isa::PREFETCH_PADDING as u64
        || code.start >> 24 != (code.end - 1) >> 24
    {
        return Err(Error::InvalidAddress);
    }
    let regions = [job, code, output];
    for (i, r) in regions.iter().enumerate() {
        if regions[..i]
            .iter()
            .any(|s| r.start < s.end && s.start < r.end)
        {
            return Err(Error::Overlap);
        }
    }

    Ok(compute_record(job_gpu, code_gpu, dst_gpu, inputs))
}

/// Shared fields for a validated, private JM compute job image. Multi-
/// invocation kernels replace the grid fields and enable their preloads.
pub(crate) fn compute_record(
    job_gpu: u64,
    code_gpu: u64,
    dst_gpu: u64,
    inputs: &[u32],
) -> [u8; COMPUTE_BYTES] {
    let mut b = [0; COMPUTE_BYTES];
    single(JobType::Compute, &mut b);
    // Match the JM compute barrier even for a single isolated dispatch.
    b[17] |= 1;
    // Local and group dimensions are all one. Each consumes zero bits in
    // the invocation bitfield, and the thread group split is zero as well.
    word(&mut b, 40, 3 << 26); // task split: sum ceil(log2(local_dim + 1))
    word(&mut b, 64, 0b11); // 64-bit Draw, four components
    double(&mut b, 112, job_gpu + 320);
    double(&mut b, 120, job_gpu + 192);
    double(&mut b, 176, job_gpu + 256);
    double(&mut b, 192, code_gpu);
    word(&mut b, 208, 2 << 12); // split file, 32 registers per thread
    let pairs = 1 + (inputs.len() as u32).div_ceil(2);
    word(&mut b, 240, pairs << 15);
    word(&mut b, 260, 31); // WLS disabled
    double(&mut b, 320, dst_gpu);
    for (i, &input) in inputs.iter().enumerate() {
        word(&mut b, 328 + i * 4, input);
    }
    b
}
