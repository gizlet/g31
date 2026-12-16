//! Private JS1 helper for one bounded slice of an indirect triangle
//! list. Read the command on the GPU, gather three positions per lane and
//! select NULL or the original vertex/tiler types before geometry starts.
//! The caller owns resource generations and ordering across submissions.
pub use crate::gather::Span;
use crate::{
    COMPUTE_BYTES, Dispatch1D, Error, end,
    triangle::{GEOMETRY_BYTES, TILER_JOB, VS_PUSH},
    word,
};
mod geometry;
mod program;

pub const SCRATCH_BYTES: u64 = 65536;
pub const STREAM_OFFSET: u64 = 64;
pub const STATUS_OFFSET: u64 = 32768;
pub const MAX_VERTICES: u32 = 3072;
pub const MAX_INSTANCES: u32 = 4;
const GUARD: u8 = 0xa5;
const FIRST_DRAW_SLOT: usize = 6;
// The last 64 bytes of the private job are beyond all 22 FAU pairs.
// A masked command reads zeros there. Completion checks the entire job.
const EMPTY_COMMAND: u64 = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Plan {
    /// Zero for non-indexed draws or the index width in bytes. The
    /// one-byte form is reserved for fixed GLES commands without restart.
    pub width: u32,
    pub triangles: u32,
    /// Vertices skipped by earlier batches of this logical draw.
    pub first_lane: u32,
    pub restore: u32,
    pub instance: u32,
    pub max_instances: u32,
    /// Budget for complete triples. The command may contain two extra
    /// vertices at its end, which do not contribute a triangle.
    pub max_vertices: u32,
    pub stride: u32,
    pub attribute: u32,
    pub robust: bool,
    /// Whether drawIndirectFirstInstance was enabled.
    pub first_instance: bool,
    /// For counted draws the caller emits only ordinals 0..maxDrawCount.
    /// The GPU applies the additional unsigned draw_index < count predicate.
    pub counted: bool,
    pub draw_index: u32,
    /// Compiler-provided VS push slots for BaseVertex, BaseInstance and DrawIndex.
    pub draw_slots: [Option<u8>; 3],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Addresses {
    pub job: u64,
    pub code: u64,
    pub command: u64,
    /// Aligned address of the GPU-visible u32 count, for counted draws only.
    pub count: Option<u64>,
    pub indices: Option<Span>,
    pub vertices: Span,
    pub scratch: u64,
    /// First restoration or application record, before the +16 header field.
    pub geometry: u64,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Prepared {
    plan: Plan,
    addresses: Addresses,
    job: [u8; COMPUTE_BYTES],
    code: &'static [u8],
    vertices: Option<Span>,
    indices: Option<Span>,
}

impl Plan {
    fn validate(self) -> Result<(), Error> {
        if !matches!(self.width, 0 | 1 | 2 | 4)
            || self.width == 1 && self.counted
            || !matches!(self.restore, 0 | 2 | 8)
            || !(1..=1024 - self.restore).contains(&self.triangles)
            || !(1..=MAX_INSTANCES).contains(&self.max_instances)
            || self.instance >= self.max_instances
            || self.max_vertices > MAX_VERTICES
            || !self.max_vertices.is_multiple_of(3)
            || !self.first_lane.is_multiple_of(3)
            || self
                .first_lane
                .checked_add(3 * self.triangles)
                .is_none_or(|n| n > self.max_vertices)
        {
            return Err(Error::InvalidExtent);
        }
        if self.attribute > 2047 || self.stride > 2048 || !self.stride.is_multiple_of(4) {
            return Err(Error::InvalidStride);
        }
        for (i, slot) in self.draw_slots.into_iter().flatten().enumerate() {
            if usize::from(slot) != FIRST_DRAW_SLOT + i {
                return Err(Error::InvalidUniform);
            }
        }
        Ok(())
    }

    pub fn code_bytes(self) -> Result<usize, Error> {
        self.validate()?;
        Ok(program::get(self).len())
    }

    pub fn prepare(self, a: Addresses) -> Result<Prepared, Error> {
        self.validate()?;
        let code = program::get(self);
        if self.counted != a.count.is_some() {
            return Err(Error::InvalidAddress);
        }
        let command_bytes = if self.width == 0 { 16 } else { 20 };
        let input = match (self.width, a.indices) {
            (0, None) => Span { va: 0, bytes: 0 },
            (1 | 2 | 4, Some(i)) => i,
            _ => return Err(Error::InvalidAddress),
        };
        let private = [
            a.job..end(a.job, COMPUTE_BYTES as u64, 64)?,
            a.code..end(a.code, code.len() as u64, 16)?,
            a.geometry
                ..end(
                    a.geometry,
                    u64::from(self.triangles + self.restore) * GEOMETRY_BYTES as u64,
                    64,
                )?,
            a.scratch..end(a.scratch, SCRATCH_BYTES, 64)?,
        ];
        if a.code >> 24 != (private[1].end - 1) >> 24 {
            return Err(Error::InvalidAddress);
        }
        // All input bindings may alias one another, but no byte of
        // private storage, including a guard, may overlap another range.
        for (i, r) in private.iter().enumerate() {
            if private[i + 1..]
                .iter()
                .any(|s| r.start < s.end && s.start < r.end)
            {
                return Err(Error::Overlap);
            }
        }
        for (span, align) in [
            (
                Span {
                    va: a.command,
                    bytes: command_bytes,
                },
                4,
            ),
            (input, u64::from(self.width.max(1))),
            (a.vertices, 1),
            (
                Span {
                    va: a.count.unwrap_or(0),
                    bytes: if self.counted { 4 } else { 0 },
                },
                4,
            ),
        ] {
            if span.bytes == 0 {
                continue;
            }
            let last = end(span.va, span.bytes, align)?;
            if private.iter().any(|s| span.va < s.end && s.start < last) {
                return Err(Error::Overlap);
            }
        }
        if a.vertices.bytes != 0 && !(a.vertices.va + u64::from(self.attribute)).is_multiple_of(4) {
            return Err(Error::Misaligned);
        }
        let elements = input.bytes / u64::from(self.width.max(1));
        let indices = (elements != 0).then_some(Span {
            va: input.va,
            bytes: elements * u64::from(self.width),
        });
        // Decompose attribute = bias*stride + remainder before any
        // dynamic signed addition. The remaining window is always small
        // enough that a negative index cannot alias a valid element.
        let bias = self.attribute.checked_div(self.stride).unwrap_or(0);
        let rem = self.attribute - bias * self.stride;
        let available = a.vertices.bytes >= u64::from(rem) + 8;
        let capacity = if self.stride == 0 || !available {
            0
        } else {
            ((a.vertices.bytes - u64::from(rem) - 8) / u64::from(self.stride) + 1) as u32
        };
        let vertices = available.then(|| Span {
            va: a.vertices.va + u64::from(rem),
            bytes: u64::from(capacity.saturating_sub(1)) * u64::from(self.stride) + 8,
        });
        let stream = a.scratch + STREAM_OFFSET;
        let flags = a.geometry + u64::from(self.restore) * GEOMETRY_BYTES as u64 + 16;
        let params = [
            a.command as u32,
            0,
            indices.map_or(a.scratch, |i| i.va) as u32,
            0,
            a.scratch as u32,
            0,
            vertices.map_or(a.scratch, |v| v.va) as u32,
            0,
            flags as u32,
            0,
            (a.scratch + STATUS_OFFSET) as u32,
            0,
            1,
            3,
            4,
            8,
            24,
            GEOMETRY_BYTES as u32,
            TILER_JOB as u32,
            2 << 16,
            ((1 + 2 * self.restore) << 16) | 3,
            1 << 16,
            12,
            self.width,
            self.first_lane,
            self.instance,
            self.max_vertices + 2,
            self.max_instances,
            if self.first_instance { u32::MAX } else { 0 },
            elements as u32,
            bias,
            0x8000_0000 + bias,
            capacity,
            u32::from(self.stride == 0 && available),
            self.stride,
            u32::from(!self.robust),
            (VS_PUSH + 4 * FIRST_DRAW_SLOT - 16) as u32,
            if self.counted { self.draw_index } else { 0 },
            a.count.unwrap_or(0) as u32,
            0,
            (a.job + EMPTY_COMMAND) as u32,
            0,
        ];
        let mut job = Dispatch1D::new(self.triangles, 1)?.encode(
            a.job,
            a.code,
            code.len() as u64,
            stream,
            if self.counted { &params } else { &params[..38] },
        )?;
        word(&mut job, 208, 0); // Full v7 register file, r0..r29 plus r60.
        Ok(Prepared {
            plan: self,
            addresses: a,
            job,
            code,
            vertices,
            indices,
        })
    }
}

impl Prepared {
    pub fn job(&self) -> &[u8; COMPUTE_BYTES] {
        &self.job
    }
    pub fn code(&self) -> &[u8] {
        self.code
    }
    pub fn empty_command(&self) -> Option<Span> {
        self.plan.counted.then_some(Span {
            va: self.addresses.job + EMPTY_COMMAND,
            bytes: if self.plan.width == 0 { 16 } else { 20 },
        })
    }
    pub fn indices(&self) -> Option<Span> {
        self.indices
    }
    pub fn vertices(&self) -> Option<Span> {
        self.vertices
    }
    pub fn stream(&self) -> Span {
        Span {
            va: self.addresses.scratch + STREAM_OFFSET,
            bytes: u64::from(self.plan.triangles) * 24,
        }
    }
    pub fn status(&self) -> Span {
        Span {
            va: self.addresses.scratch + STATUS_OFFSET,
            bytes: u64::from(self.plan.triangles) * 4,
        }
    }
    /// Conservative span from the first mutable header through the
    /// last mutable field. No restore slot is part of this range.
    pub fn geometry(&self) -> Span {
        let start =
            self.addresses.geometry + u64::from(self.plan.restore) * GEOMETRY_BYTES as u64 + 16;
        let words = self.plan.draw_slots[..2].iter().flatten().count();
        let last = if words == 0 {
            TILER_JOB + 20
        } else {
            VS_PUSH + 4 * (FIRST_DRAW_SLOT + words)
        };
        Span {
            va: start,
            bytes: u64::from(self.plan.triangles - 1) * GEOMETRY_BYTES as u64 + (last - 16) as u64,
        }
    }
    pub fn validate(&self, job: &[u8], code: &[u8]) -> Result<(), Error> {
        if job != self.job || code != self.code {
            return Err(Error::InvalidJob);
        }
        Ok(())
    }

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
            &scratch[(STREAM_OFFSET + self.stream().bytes) as usize..],
        )
    }
    /// Call only on a successful producer and helper fence. No vertex
    /// payload, indirect arguments or indices are inspected by the CPU.
    pub fn completed_parts(&self, job: &[u8], prefix: &[u8], suffix: &[u8]) -> Result<(), Error> {
        if job.len() != COMPUTE_BYTES || job[..4] != 1u32.to_le_bytes() || job[4..] != self.job[4..]
        {
            return Err(Error::InvalidJob);
        }
        let after = STREAM_OFFSET + self.stream().bytes;
        if prefix.len() != STREAM_OFFSET as usize
            || suffix.len() != (SCRATCH_BYTES - after) as usize
            || prefix[..8] != [0; 8]
            || prefix[8..].iter().any(|&b| b != GUARD)
        {
            return Err(Error::InvalidScratch);
        }
        let (before, rest) = suffix.split_at((STATUS_OFFSET - after) as usize);
        let (statuses, tail) = rest.split_at(self.status().bytes as usize);
        if !crate::gather::uniform::<GUARD>(before) || !crate::gather::uniform::<GUARD>(tail) {
            return Err(Error::InvalidScratch);
        }
        let mut inactive = false;
        for (i, w) in statuses.as_chunks::<4>().0.iter().enumerate() {
            let unavailable_indices = self.plan.width != 0
                && self.indices.is_none_or(|span| {
                    span.bytes
                        < u64::from(self.plan.first_lane + 3 * (i as u32 + 1))
                            * u64::from(self.plan.width)
                });
            match u32::from_le_bytes(*w) {
                0 if !inactive
                    && !unavailable_indices
                    && (self.plan.robust || self.vertices.is_some()) => {}
                1 => inactive = true,
                3 | 5 | 7 => return Err(Error::InvalidAddress),
                _ => return Err(Error::InvalidScratch),
            }
        }
        Ok(())
    }
}
