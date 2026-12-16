//! GPU expansion of one indexed, per-vertex RG32F triangle-list batch.
//! Only immutable bounds enter the descriptor. Each execution loads fresh
//! unsigned indices and writes tightly packed XY words without conversion.
//! The submitter retains all BO generations and orders producers, this JS1
//! job, and the draw. A completion check cannot replace a successful fence.
use crate::{COMPUTE_BYTES, Dispatch1D, Error, end};
mod program;

pub const STREAM_OFFSET: u64 = 64;
pub const SCRATCH_BYTES: u64 = 40960;
pub const CODE_BYTES: usize = 21 * 16 + crate::isa::PREFETCH_PADDING;
pub const MAX_VERTICES: u32 = 3 * (1024 - 2);
const GUARD: u8 = 0xa5;

/// An absolute GPU address and a byte length in the same render file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub va: u64,
    pub bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Addresses {
    pub job: u64,
    pub code: u64,
    /// Already includes firstIndex and the number of indices consumed by
    /// earlier batches. The caller checks the whole draw before splitting.
    pub indices: Span,
    /// Bound vertex subrange starting before the attribute offset.
    pub vertices: Span,
    /// Private to this submission. The stream stays live through its draw.
    pub scratch: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    width: u32,
    count: u32,
    base: i32,
    attribute: u32,
    stride: u32,
    robust: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Prepared {
    job: [u8; COMPUTE_BYTES],
    code: [u8; CODE_BYTES],
    indices: Span,
    vertices: Option<Span>,
    stream: Span,
    status: Span,
    robust: bool,
    all_valid: bool,
}

impl Plan {
    /// Width is in bytes. Count includes complete triangles only. Apply
    /// the tighter MSAA restoration budget in the caller before splitting.
    pub fn new(
        width: u32,
        count: u32,
        base: i32,
        attribute: u32,
        stride: u32,
        robust: bool,
    ) -> Result<Self, Error> {
        if !matches!(width, 2 | 4)
            || !(3..=MAX_VERTICES).contains(&count)
            || !count.is_multiple_of(3)
        {
            return Err(Error::InvalidExtent);
        }
        if attribute > 2047 || stride > 2048 || !stride.is_multiple_of(4) {
            return Err(Error::InvalidStride);
        }
        Ok(Self {
            width,
            count,
            base,
            attribute,
            stride,
            robust,
        })
    }

    /// Solve 0 <= attribute + (raw + base) * stride <= bytes - 8
    /// in signed arithmetic. Subtract the lower bound before multiplying
    /// in the shader. The resulting valid offset can never wrap at 32 bits.
    fn window(self, span: Span) -> (u32, u32, Option<Span>) {
        let empty = (u32::MAX, 0, None);
        if span.bytes < 8 {
            return empty;
        }
        let top = if self.width == 2 {
            u32::from(u16::MAX)
        } else {
            u32::MAX
        };
        let attr = i64::from(self.attribute);
        let stride = i64::from(self.stride);
        let base = i64::from(self.base);
        // end() has already bounded the entire binding to the VA aperture.
        let last = span.bytes as i64 - 8;
        if stride == 0 {
            return if attr > last {
                empty
            } else {
                (
                    0,
                    top,
                    Some(Span {
                        va: span.va + attr as u64,
                        bytes: 8,
                    }),
                )
            };
        }
        let lo = (-attr.div_euclid(stride) - base).max(0);
        let hi = ((last - attr).div_euclid(stride) - base).min(i64::from(top));
        if lo > hi {
            return empty;
        }
        let first = attr + (lo + base) * stride;
        let covered = (hi - lo) * stride + 8;
        (
            lo as u32,
            hi as u32,
            Some(Span {
                va: span.va + first as u64,
                bytes: covered as u64,
            }),
        )
    }

    pub fn prepare(self, a: Addresses) -> Result<Prepared, Error> {
        let index_bytes = u64::from(self.width) * u64::from(self.count);
        if a.indices.bytes < index_bytes {
            return Err(Error::InvalidExtent);
        }
        // Both input bindings may name the same read-only bytes. Even
        // padding and the high endpoint of every private span are checked.
        let spans = [
            a.job..end(a.job, COMPUTE_BYTES as u64, 64)?,
            a.code..end(a.code, CODE_BYTES as u64, 16)?,
            a.scratch..end(a.scratch, SCRATCH_BYTES, 64)?,
            a.indices.va..end(a.indices.va, a.indices.bytes, u64::from(self.width))?,
            a.vertices.va..end(a.vertices.va, a.vertices.bytes, 1)?,
        ];
        for (i, r) in spans[..3].iter().enumerate() {
            if spans[i + 1..]
                .iter()
                .any(|s| r.start < s.end && s.start < r.end)
            {
                return Err(Error::Overlap);
            }
        }
        if !(a.vertices.va + u64::from(self.attribute)).is_multiple_of(4) {
            return Err(Error::Misaligned);
        }
        let stream = Span {
            va: a.scratch + STREAM_OFFSET,
            bytes: u64::from(self.count) * 8,
        };
        let status = Span {
            va: (stream.va + stream.bytes + 64).next_multiple_of(64),
            bytes: u64::from(self.count) * 4,
        };
        if status.va + status.bytes + 64 > a.scratch + SCRATCH_BYTES {
            return Err(Error::InvalidScratch);
        }
        let (lo, hi, vertices) = self.window(a.vertices);
        let origin = vertices.map_or(a.scratch, |v| v.va);
        // u0 is provided by Dispatch1D. Remaining pairs carry the first
        // index VA, zero VA, inclusive raw bounds, strides, vertex origin,
        // XY stride/fault marker, status VA and status stride respectively.
        let params = [
            a.indices.va as u32,
            0,
            a.scratch as u32,
            0,
            lo,
            hi,
            self.stride,
            self.width,
            origin as u32,
            0,
            8,
            1,
            status.va as u32,
            0,
            4,
            0,
        ];
        let job = Dispatch1D::new(self.count / 3, 3)?.encode(
            a.job,
            a.code,
            CODE_BYTES as u64,
            stream.va,
            &params,
        )?;
        Ok(Prepared {
            job,
            code: program::encode(self.width)?,
            indices: Span {
                va: a.indices.va,
                bytes: index_bytes,
            },
            vertices,
            stream,
            status,
            robust: self.robust,
            all_valid: lo == 0
                && hi
                    == if self.width == 2 {
                        u32::from(u16::MAX)
                    } else {
                        u32::MAX
                    },
        })
    }
}

// Retain every guard byte. A fixed-size equality check lets the compiler
// use wide loads even when a short stream leaves almost 40 KiB of padding.
pub(crate) fn uniform<const BYTE: u8>(bytes: &[u8]) -> bool {
    let (blocks, tail) = bytes.as_chunks::<64>();
    blocks.iter().all(|b| *b == [BYTE; 64]) && tail.iter().all(|&b| b == BYTE)
}

impl Prepared {
    pub fn job(&self) -> &[u8; COMPUTE_BYTES] {
        &self.job
    }
    pub fn code(&self) -> &[u8; CODE_BYTES] {
        &self.code
    }
    pub fn indices(&self) -> Span {
        self.indices
    }
    /// The actual reachable attribute interval. None means that the
    /// shader only references the private zero pair for position loads.
    pub fn vertices(&self) -> Option<Span> {
        self.vertices
    }
    pub fn stream(&self) -> Span {
        self.stream
    }
    pub fn status(&self) -> Span {
        self.status
    }

    /// Check the complete final images including reserved and prefetch bytes.
    pub fn validate(&self, job: &[u8], code: &[u8]) -> Result<(), Error> {
        if job != self.job || code != self.code {
            return Err(Error::InvalidJob);
        }
        Ok(())
    }

    /// Initialize the zero pair, all guards and one non-boolean sentinel
    /// per lane. No two invocations update the same status word.
    pub fn initialize(&self, scratch: &mut [u8]) -> Result<(), Error> {
        if scratch.len() != SCRATCH_BYTES as usize {
            return Err(Error::InvalidScratch);
        }
        scratch.fill(GUARD);
        scratch[..8].fill(0);
        Ok(())
    }
    pub fn completed(&self, job: &[u8], scratch: &[u8]) -> Result<(), Error> {
        if scratch.len() != SCRATCH_BYTES as usize {
            return Err(Error::InvalidScratch);
        }
        self.completed_parts(
            job,
            &scratch[..STREAM_OFFSET as usize],
            &scratch[(STREAM_OFFSET + self.stream.bytes) as usize..],
        )
    }

    /// After a successful fence, inspect the whole job, scratch prefix
    /// and suffix. The packed vertex payload need never be CPU-visible.
    pub fn completed_parts(&self, job: &[u8], prefix: &[u8], suffix: &[u8]) -> Result<(), Error> {
        if job.len() != COMPUTE_BYTES || job[..4] != 1u32.to_le_bytes() || job[4..] != self.job[4..]
        {
            return Err(Error::InvalidJob);
        }
        if prefix.len() != STREAM_OFFSET as usize
            || suffix.len() != (SCRATCH_BYTES - STREAM_OFFSET - self.stream.bytes) as usize
            || prefix[..8] != [0; 8]
            || prefix[8..].iter().any(|&b| b != GUARD)
        {
            return Err(Error::InvalidScratch);
        }
        let skip = (self.status.va - self.stream.va - self.stream.bytes) as usize;
        let (before, rest) = suffix.split_at(skip);
        let (statuses, after) = rest.split_at(self.status.bytes as usize);
        if !uniform::<GUARD>(before) || !uniform::<GUARD>(after) {
            return Err(Error::InvalidScratch);
        }
        // Most batches have valid input in every lane. If a single
        // status is exceptional, use the precise per-lane rules below.
        if self.vertices.is_some() && uniform::<0>(statuses) {
            return Ok(());
        }
        for word in statuses.as_chunks::<4>().0 {
            match u32::from_le_bytes(*word) {
                0 if self.vertices.is_some() => (),
                1 if self.all_valid => return Err(Error::InvalidScratch),
                1 if self.robust => (),
                1 => return Err(Error::InvalidAddress),
                _ => return Err(Error::InvalidScratch),
            }
        }
        Ok(())
    }
}
