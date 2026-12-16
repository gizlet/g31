//! A bounded chain of one-dimensional JS1 dispatches. Exact launch
//! dimensions make every invocation useful, including a short final job.
use crate::{COMPUTE_BYTES, Dispatch1D, Error, compute::compute_record, double, end, isa, word};

pub const CODE_BYTES: usize = 256;
const _: () = assert!(9 * 16 + isa::PREFETCH_PADDING <= CODE_BYTES);
const LOCAL: u64 = 64;
const MAX_GROUPS: u64 = 65535;

#[derive(Clone, Copy, Debug)]
pub enum Source {
    Copy(u64),
    Fill(u32),
}

/// Saturate only the integer values outside the destination's range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WordConversion {
    SignedToUnsigned,
    UnsignedToSigned,
}

#[derive(Clone, Copy, Debug)]
pub struct Blit {
    src: Source,
    dst: u64,
    bytes: u64,
    width: u64,
    conversion: Option<WordConversion>,
}

#[derive(Clone, Copy, Debug)]
pub struct Chunk {
    pub offset: u64,
    pub bytes: u64,
    local: u32,
    groups: u32,
}

impl Blit {
    pub fn new(src: Source, dst: u64, bytes: u64) -> Result<Self, Error> {
        let limit = end(dst, bytes, 1)?;
        let width = match src {
            Source::Copy(from) => {
                if end(from, bytes, 1)? > dst && from < limit {
                    return Err(Error::Overlap);
                }
                if (from | dst | bytes).is_multiple_of(4) {
                    4
                } else {
                    1
                }
            }
            Source::Fill(_) => {
                if !(dst | bytes).is_multiple_of(4) {
                    return Err(Error::Misaligned);
                }
                4
            }
        };
        Ok(Self {
            src,
            dst,
            bytes,
            width,
            conversion: None,
        })
    }

    pub fn clamped(mut self, conversion: WordConversion) -> Result<Self, Error> {
        if !matches!(self.src, Source::Copy(_)) || self.width != 4 || self.conversion.is_some() {
            return Err(Error::InvalidJob);
        }
        self.conversion = Some(conversion);
        Ok(self)
    }

    pub fn conversion(self) -> Option<WordConversion> {
        self.conversion
    }

    pub fn code(self) -> [u8; CODE_BYTES] {
        isa::blit_program(
            matches!(self.src, Source::Copy(_)),
            self.width == 1,
            self.conversion,
        )
    }

    pub fn element_bytes(self) -> u64 {
        self.width
    }

    pub fn chunks(self) -> impl Iterator<Item = Chunk> {
        let mut offset = 0;
        std::iter::from_fn(move || {
            let remaining = (self.bytes - offset) / self.width;
            if remaining == 0 {
                return None;
            }
            let local = remaining.min(LOCAL);
            let groups = (remaining / local).min(MAX_GROUPS);
            let bytes = local * groups * self.width;
            let chunk = Chunk {
                offset,
                bytes,
                local: local as u32,
                groups: groups as u32,
            };
            offset += bytes;
            Some(chunk)
        })
    }

    pub fn encode(self, job: u64, code: u64, out: &mut [[u8; COMPUTE_BYTES]]) -> Result<(), Error> {
        if out.len() != self.chunks().count() || out.len() > u16::MAX as usize {
            return Err(Error::InvalidJob);
        }
        let jobs = job..end(job, size_of_val(out) as u64, 64)?;
        let shader = code..end(code, CODE_BYTES as u64, 16)?;
        if code >> 24 != (shader.end - 1) >> 24 {
            return Err(Error::InvalidAddress);
        }
        if jobs.start < shader.end && shader.start < jobs.end {
            return Err(Error::Overlap);
        }
        let verify = |base| {
            for range in [&jobs, &shader] {
                if base < range.end && range.start < base + self.bytes {
                    return Err(Error::Overlap);
                }
            }
            Ok(())
        };
        verify(self.dst)?;
        if let Source::Copy(from) = self.src {
            verify(from)?;
        }
        let count = out.len();
        for (i, (dest, chunk)) in out.iter_mut().zip(self.chunks()).enumerate() {
            let gpu = job + (i * COMPUTE_BYTES) as u64;
            let input = match self.src {
                Source::Copy(from) => (from + chunk.offset) as u32,
                Source::Fill(pattern) => pattern,
            };
            *dest = compute_record(
                gpu,
                code,
                self.dst + chunk.offset,
                &[input, 0, self.width as u32],
            );
            // 64-bit COMPUTE job, barrier, previous index dependency.
            word(dest, 16, ((i as u32 + 1) << 16) | 0x109);
            word(dest, 20, i as u32);
            if i + 1 < count {
                double(dest, 24, gpu + COMPUTE_BYTES as u64);
            }
            Dispatch1D::new(chunk.groups, chunk.local)?.apply(dest);
        }
        Ok(())
    }
}
