//! JM v7 occlusion counters. The tiler records the address in its Draw
//! descriptor. Fragment processing writes one little-endian u64 per
//! physical core ID. The JS0 fence must retire before reading the report.
use crate::{
    Error, JobHeader, JobType, double, end,
    triangle::{FS, GEOMETRY_BYTES, TILER_JOB},
    word,
};

type Record = [u8; GEOMETRY_BYTES];

pub const DRAW: usize = TILER_JOB + 128;
pub const POINTER: usize = DRAW + 26 * 4;
pub const MASK: u32 = 3 << 3;
const RASTER: u32 = 0x1e0;
const COUNTER: u32 = 3 << 3;

/// Include holes in SHADER_PRESENT. Zero every byte before the first
/// counted primitive, even for a boolean query using the same counter.
pub fn bytes(shader_present: u64) -> Result<u64, Error> {
    if shader_present == 0 {
        return Err(Error::InvalidExtent);
    }
    Ok(u64::from(u64::BITS - shader_present.leading_zeros()) * 8)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Counter {
    gpu: u64,
    bytes: u64,
}

impl Counter {
    pub fn new(gpu: u64, shader_present: u64) -> Result<Self, Error> {
        let bytes = bytes(shader_present)?;
        end(gpu, bytes, 8)?;
        Ok(Self { gpu, bytes })
    }

    pub fn gpu(self) -> u64 {
        self.gpu
    }

    pub fn bytes(self) -> u64 {
        self.bytes
    }

    /// Accept exactly one complete counter image. V7 counts samples
    /// directly, with no conversion for single-sampled framebuffers.
    pub fn sum(self, report: &[u8]) -> Result<u64, Error> {
        if report.len() != self.bytes as usize {
            return Err(Error::Truncated);
        }
        report.as_chunks::<8>().0.iter().try_fold(0u64, |n, v| {
            n.checked_add(u64::from_le_bytes(*v))
                .ok_or(Error::InvalidExtent)
        })
    }

    /// Attach once to a fresh application record, before arming an
    /// indirect draw. A restore or helper never receives this call.
    pub fn apply(self, b: &mut Record) -> Result<(), Error> {
        validate(b, None)?;
        if JobHeader::decode(b)?.kind != JobType::Vertex
            || JobHeader::decode(&b[TILER_JOB..])?.kind != JobType::Tiler
            || b[..16] != [0; 16]
            || b[TILER_JOB..TILER_JOB + 16] != [0; 16]
        {
            return Err(Error::InvalidJob);
        }
        check_target(b, self.gpu, self.bytes)?;
        let bits = flags(b) | COUNTER;
        word(b, DRAW, bits);
        double(b, POINTER, self.gpu);
        Ok(())
    }
}

fn flags(b: &Record) -> u32 {
    u32::from_le_bytes(b[DRAW..DRAW + 4].try_into().unwrap())
}
fn address(b: &Record, at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

fn check_target(b: &Record, gpu: u64, len: u64) -> Result<(), Error> {
    // Depth/stencil restore exports Z/S from the shader. Ordinary color
    // restores are separated from application draws by the caller.
    let properties = u32::from_le_bytes(b[FS + 16..FS + 20].try_into().unwrap());
    let late_coverage = properties & (1 << 16) != 0 || b[550] & 2 != 0;
    if properties & ((3 << 8) | (3 << 19) | (1 << 28)) != 2 << 8
        || late_coverage && (properties & (0x3f << 19)) != (0xf << 21)
    {
        return Err(Error::InvalidJob);
    }
    let start = address(b, 24)
        .checked_sub(TILER_JOB as u64)
        .ok_or(Error::InvalidAddress)?;
    let stop = end(start, GEOMETRY_BYTES as u64, 64)?;
    let last = end(gpu, len, 8)?;
    if gpu < stop && start < last {
        return Err(Error::Overlap);
    }
    Ok(())
}

/// A syntactically valid pointer is not evidence of ownership. The job
/// graph must separately match the exact counter and its resident BO.
pub(crate) fn check_fields(b: &Record) -> Result<(), Error> {
    // The vertex job also has a Draw descriptor but never uses a query.
    if u32::from(b[64]) & MASK != 0 || address(b, 64 + 26 * 4) != 0 {
        return Err(Error::InvalidJob);
    }
    let gpu = address(b, POINTER);
    match flags(b) & !RASTER {
        3 if gpu == 0 => Ok(()),
        value if value == (3 | COUNTER) => check_target(b, gpu, 8),
        _ => Err(Error::InvalidJob),
    }
}

/// Verify the query policy for this slot, including disabled slots. The
/// helper may already have armed vertex/tiler headers as NULL jobs.
pub fn validate(b: &Record, expected: Option<Counter>) -> Result<(), Error> {
    check_fields(b)?;
    match expected {
        Some(c) if flags(b) & MASK == COUNTER && address(b, POINTER) == c.gpu => {
            check_target(b, c.gpu, c.bytes)
        }
        None if flags(b) & MASK == 0 => Ok(()),
        _ => Err(Error::InvalidJob),
    }
}
