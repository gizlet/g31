//! Scalar and one-dimensional compute dispatches. The command
//! image owns the mutable header, RSD, TLS descriptor and push uniforms, so
//! only the executable BO needs to be shared across concurrent submissions.

use crate::{Error, JobType, double, end, isa, single, word};

pub const COMPUTE_BYTES: usize = 576;

/// A native X-only grid. A single JM descriptor encodes the exact group
/// and local counts, including partial execution quads. No padded stores.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dispatch1D {
    groups: u32,
    local: u32,
}
impl Dispatch1D {
    pub fn new(groups: u32, local: u32) -> Result<Self, Error> {
        if !(1..=65535).contains(&groups) || !(1..=64).contains(&local) {
            return Err(Error::InvalidExtent);
        }
        Ok(Self { groups, local })
    }
    pub fn dimensions(self) -> (u32, u32) {
        (self.groups, self.local)
    }
    pub fn output_bytes(self) -> u64 {
        // Widen before the multiply. The constructor caps this at
        // 65535 * 64 * 4 bytes, independent of the expression's u32 math.
        u64::from(self.groups) * u64::from(self.local) * 4
    }
    pub fn encode(
        self,
        job_gpu: u64,
        code_gpu: u64,
        code_bytes: u64,
        dst_gpu: u64,
        inputs: &[u32],
    ) -> Result<[u8; COMPUTE_BYTES], Error> {
        let mut record = checked_record(
            job_gpu,
            code_gpu,
            code_bytes,
            dst_gpu,
            inputs,
            self.output_bytes(),
        )?;
        self.apply(&mut record);
        Ok(record)
    }
    pub(crate) fn apply(self, record: &mut [u8; COMPUTE_BYTES]) {
        // V7 invocation fields store (size - 1) with shifts delimiting
        // local XYZ then group XYZ. The thread group split equals X's shift.
        let bits = |n: u32| u32::BITS - n.leading_zeros();
        let x = bits(self.local - 1);
        let y = x + bits(self.groups - 1);
        word(record, 32, (self.local - 1) | ((self.groups - 1) << x));
        word(
            record,
            36,
            x | x << 5 | x << 10 | y << 16 | y << 22 | x << 28,
        );
        word(record, 40, (bits(self.local) + 2) << 26);
        // Enable global X in r60, preserving the FAU push-pair count.
        record[241] |= 1 << 4;
    }
}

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
    checked_record(job_gpu, code_gpu, code_bytes, dst_gpu, inputs, 4)
}

pub(crate) fn checked_record(
    job_gpu: u64,
    code_gpu: u64,
    code_bytes: u64,
    dst_gpu: u64,
    inputs: &[u32],
    output_bytes: u64,
) -> Result<[u8; COMPUTE_BYTES], Error> {
    checked_dispatch(
        job_gpu,
        code_gpu,
        code_bytes,
        inputs,
        Some((dst_gpu, output_bytes)),
    )
}

/// Some image programs have no linear result stream. A missing output
/// encodes zero without manufacturing a pointer to unrelated storage.
pub(crate) fn checked_dispatch(
    job_gpu: u64,
    code_gpu: u64,
    code_bytes: u64,
    inputs: &[u32],
    output: Option<(u64, u64)>,
) -> Result<[u8; COMPUTE_BYTES], Error> {
    if inputs.len() > usize::from(isa::MAX_INPUT_WORDS) {
        return Err(Error::InvalidUniform);
    }
    let job = job_gpu..end(job_gpu, COMPUTE_BYTES as u64, 64)?;
    let code = code_gpu..end(code_gpu, code_bytes, 16)?;
    let output = match output {
        Some((va, bytes)) => va..end(va, bytes, 4)?,
        None => 0..0,
    };
    let dst_gpu = output.start;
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
