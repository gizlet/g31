//! Linear JS1 chains of ordered WRITE_VALUE and cache-maintenance jobs.
//! The kernel submission must retain the descriptor and every destination.
//! Verify JS_FEATURES on the selected slot before using CACHE_FLUSH.

use crate::{
    Error, JobHeader, JobType, WriteValue, decode::decode_write_payload, double,
    encode_write_value, end, word,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Transfer {
    Write {
        gpu: u64,
        value: WriteValue,
    },
    /// Clean and invalidate the shader cores, job manager and L2. Requires
    /// a slot supporting this job type. The tiler is a separate domain.
    CacheFlush,
}

impl Transfer {
    fn validate(self, job: u64, limit: u64) -> Result<bool, Error> {
        match self {
            Self::Write { gpu, value } => {
                let last = end(gpu, value.byte_len(), value.byte_len())?;
                if gpu < limit && job < last {
                    return Err(Error::Overlap);
                }
                Ok(value.needs_cycle_count())
            }
            Self::CacheFlush => Ok(false),
        }
    }
}

fn chain_end(base: u64, count: usize) -> Result<u64, Error> {
    if count == 0 || count > usize::from(u16::MAX) {
        return Err(Error::InvalidJob);
    }
    end(base, 64 * count as u64, 64)
}

/// Pack a fresh chain. Every job after the first depends on its predecessor
/// and carries a barrier. A true result requires CYCLE_COUNT on this submit.
pub fn encode_transfers(job_gpu: u64, ops: &[Transfer], buffer: &mut [u8]) -> Result<bool, Error> {
    let limit = chain_end(job_gpu, ops.len())?;
    if buffer.len() != 64 * ops.len() {
        return Err(Error::InvalidJob);
    }
    let mut uses_clock = false;
    for op in ops {
        uses_clock |= op.validate(job_gpu, limit)?;
    }
    for (i, (&op, b)) in ops.iter().zip(buffer.as_chunks_mut::<64>().0).enumerate() {
        let kind = match op {
            Transfer::Write { gpu, value } => {
                *b = encode_write_value(gpu, value)?;
                JobType::WriteValue
            }
            Transfer::CacheFlush => {
                b.fill(0);
                word(b, 32, 0b111 | (0b11 << 16));
                word(b, 36, 0b11);
                JobType::CacheFlush
            }
        };
        let index = i as u32 + 1;
        word(
            b,
            16,
            (index << 16) | (u32::from(i > 0) << 8) | ((kind as u32) << 1) | 1,
        );
        word(b, 20, index - 1);
        if i + 1 < ops.len() {
            double(b, 24, job_gpu + 64 * u64::from(index));
        }
    }
    Ok(uses_clock)
}

fn unpack(b: &[u8; 64]) -> Result<Transfer, Error> {
    let header = JobHeader::decode(b)?;
    match header.kind {
        JobType::WriteValue => {
            let (gpu, value) = decode_write_payload(b)?;
            Ok(Transfer::Write { gpu, value })
        }
        JobType::CacheFlush
            if b[32..40] == [7, 0, 3, 0, 3, 0, 0, 0] && b[40..].iter().all(|&x| x == 0) =>
        {
            Ok(Transfer::CacheFlush)
        }
        _ => Err(Error::InvalidJob),
    }
}

/// Validate a fresh, contiguous JS1 chain. The visitor receives no addresses
/// until all next pointers, dependency indices, ranges and padding are valid.
/// No GPU pointer contained in the input is ever dereferenced.
pub fn decode_transfers(
    job_gpu: u64,
    buffer: &[u8],
    mut visit: impl FnMut(Transfer),
) -> Result<bool, Error> {
    let (jobs, tail) = buffer.as_chunks::<64>();
    if !tail.is_empty() {
        return Err(Error::Truncated);
    }
    let limit = chain_end(job_gpu, jobs.len())?;
    let mut uses_clock = false;
    for (i, b) in jobs.iter().enumerate() {
        let header = JobHeader::decode(b)?;
        let expected = if i + 1 == jobs.len() {
            0
        } else {
            job_gpu + (i as u64 + 1) * 64
        };
        if header.index as usize != i + 1
            || header.dependencies != [i as u16, 0]
            || header.next != expected
            || header.barrier != (i > 0)
            || b[..16].iter().any(|&v| v != 0)
        {
            return Err(Error::InvalidJob);
        }
        uses_clock |= unpack(b)?.validate(job_gpu, limit)?;
    }
    for b in jobs {
        visit(unpack(b)?);
    }
    Ok(uses_clock)
}

/// Convert two ordered readings of the *same* system timestamp clock.
/// Supply an independently observed upper bound including tick quantization.
/// Callers must reject suspend, reset, frequency or clock-domain changes
/// before pairing samples. A bound spanning a full wrap is ambiguous.
pub fn ticks_to_ns(
    start: u64,
    end: u64,
    bits: u8,
    frequency: u64,
    max_elapsed_ns: u64,
) -> Result<u64, Error> {
    if frequency == 0 || !(1..=64).contains(&bits) {
        return Err(Error::InvalidClock);
    }
    const NS: u128 = 1_000_000_000;
    let modulus = 1u128 << bits;
    let upper = u128::from(max_elapsed_ns) * u128::from(frequency);
    if upper >= modulus * NS {
        return Err(Error::InvalidClock);
    }
    let ticks = u128::from(end.wrapping_sub(start)) & (modulus - 1);
    if ticks * NS > upper {
        return Err(Error::InvalidClock);
    }
    Ok((ticks * NS / u128::from(frequency)) as u64)
}
