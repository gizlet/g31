//! One native v7 2D compute grid over linear GL_RGBA8 planes. Each
//! invocation optionally reads one pixel at global XY and writes one
//! 32-bit pixel or one private sink word.
use crate::{COMPUTE_BYTES, Error, compute::checked_record, end, word};
use std::sync::Arc;

mod emit;
pub mod indirect;

/// Raw user uniform words and distinct floating literals share the final
/// 24 FAU pairs. u0..u7 contain bounds, addresses and pack constants.
/// A live image load also reserves u8..u11 for source parameters.
pub const MAX_INPUT_WORDS: usize = 48;
const SOURCE_WORDS: usize = 8;
pub const MAX_NODES: usize = 4096;
pub const OUTPUT_OFFSET: usize = 320;
pub const SCRATCH_OFFSET: usize = 328;
pub const SOURCE_OFFSET: usize = 384;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Expr {
    X,
    Y,
    /// RGBA lane (0..=3) of the shared readonly image at global XY.
    Load(u8),
    Literal(u32),
    Uniform(u8),
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    Fma(usize, usize, usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Grid {
    groups: [u32; 2],
    local: [u32; 2],
}

fn bits(n: u32) -> u32 {
    u32::BITS - n.leading_zeros()
}
fn size_ok(size: [u32; 2]) -> Result<(), Error> {
    if size.iter().all(|n| (1..=4096).contains(n)) {
        Ok(())
    } else {
        Err(Error::InvalidExtent)
    }
}

impl Grid {
    pub fn new(groups: [u32; 2], local: [u32; 2]) -> Result<Self, Error> {
        if groups.iter().any(|n| !(1..=65535).contains(n))
            || local.iter().any(|n| !(1..=64).contains(n))
            || local[0] * local[1] > 64
            || local
                .iter()
                .chain(&groups)
                .map(|n| bits(n - 1))
                .sum::<u32>()
                > 32
        {
            return Err(Error::InvalidExtent);
        }
        Ok(Self { groups, local })
    }
    pub fn dimensions(self) -> ([u32; 2], [u32; 2]) {
        (self.groups, self.local)
    }
    pub fn covered(self) -> [u32; 2] {
        std::array::from_fn(|i| self.local[i] * self.groups[i])
    }
    pub fn written(self, size: [u32; 2]) -> [u32; 2] {
        let grid = self.covered();
        std::array::from_fn(|i| size[i].min(grid[i]))
    }
    pub fn scratch_bytes(self, size: [u32; 2]) -> Result<u64, Error> {
        size_ok(size)?;
        let [w, h] = self.covered();
        let [x, y] = self.written(size);
        let n = 4 * (u64::from(w) * u64::from(h) - u64::from(x * y));
        if n > u64::from(u32::MAX) {
            return Err(Error::InvalidScratch);
        }
        Ok(n)
    }
    pub(crate) fn encode(self, b: &mut [u8; COMPUTE_BYTES]) {
        // V7 Invocation packs local and group XYZ in that order. Both Z
        // counts equal one, so they take zero bits. JM task split follows
        // pan_jm.c and differs from the workgroup X bit position.
        let [lx, ly] = self.local;
        let [gx, gy] = self.groups;
        let sy = bits(lx - 1);
        let groups = sy + bits(ly - 1);
        let wy = groups + bits(gx - 1);
        let wz = wy + bits(gy - 1);
        word(
            b,
            32,
            (lx - 1) | ((ly - 1) << sy) | ((gx - 1) << groups) | ((gy - 1) << wy),
        );
        word(
            b,
            36,
            sy | groups << 5 | groups << 10 | wy << 16 | wz << 22 | groups << 28,
        );
        word(b, 40, (bits(lx) + bits(ly) + 1) << 26);
        b[241] |= 3 << 4; // GlobalInvocationID.xy at r60,r61
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Target {
    /// First visible pixel and number of available bytes at that address.
    pub gpu: u64,
    pub bytes: u64,
    pub size: [u32; 2],
    pub stride: u32,
}
impl Target {
    pub(crate) fn span(self, grid: Grid) -> Result<Span, Error> {
        size_ok(self.size)?;
        if !self.stride.is_multiple_of(4) || self.stride < self.size[0] * 4 {
            return Err(Error::InvalidStride);
        }
        let bytes = |[w, h]: [u32; 2]| u64::from(h - 1) * u64::from(self.stride) + u64::from(4 * w);
        if bytes(self.size) > self.bytes {
            return Err(Error::InvalidAddress);
        }
        Ok(Span {
            va: self.gpu,
            bytes: bytes(grid.written(self.size)),
        })
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Addresses {
    pub job: u64,
    pub code: u64,
    pub scratch: Option<u64>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub va: u64,
    pub bytes: u64,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct References {
    pub output: Span,
    pub scratch: Option<Span>,
    pub source: Option<Span>,
}

#[derive(Debug, Clone)]
pub struct Kernel {
    code: Arc<[u8]>,
    unbound: Option<Arc<[u8]>>,
    inputs: usize,
    literals: Vec<u32>,
}
#[derive(Debug, Clone)]
pub struct Prepared {
    code: Arc<[u8]>,
    job: [u8; COMPUTE_BYTES],
    refs: References,
    grid: Grid,
    target: Target,
    input: Option<Target>,
}

impl Kernel {
    pub fn new(nodes: &[Expr], outputs: [usize; 4]) -> Result<Self, Error> {
        emit::compile(nodes, outputs)
    }
    pub fn code(&self) -> &[u8] {
        &self.code
    }
    pub fn reads_image(&self) -> bool {
        self.unbound.is_some()
    }
    fn variant(&self, bound: bool) -> &Arc<[u8]> {
        if bound {
            &self.code
        } else {
            self.unbound.as_ref().unwrap_or(&self.code)
        }
    }
    /// The unbound variant has no LOAD and is no larger than code().
    pub fn code_for_source(&self, bound: bool) -> &[u8] {
        self.variant(bound)
    }
    pub fn input_words(&self) -> usize {
        self.inputs
    }
    pub fn prepare(
        &self,
        grid: Grid,
        target: Target,
        a: Addresses,
        words: &[u32],
    ) -> Result<Prepared, Error> {
        self.prepare_with_source(grid, None, target, a, words)
    }
    pub fn prepare_with_source(
        &self,
        grid: Grid,
        source: Option<Target>,
        target: Target,
        a: Addresses,
        words: &[u32],
    ) -> Result<Prepared, Error> {
        if words.len() != self.inputs || (source.is_some() && !self.reads_image()) {
            return Err(Error::InvalidUniform);
        }
        let code = self.variant(source.is_some());
        let sink = grid.scratch_bytes(target.size)?;
        let output = target.span(grid)?;
        let [x, y] = grid.written(target.size);
        let [covered, _] = grid.covered();
        let mut args = [0; 62];
        args[..14].copy_from_slice(&[
            a.scratch.unwrap_or(0) as u32,
            0,
            x,
            y,
            target.stride,
            covered * 4,
            (covered - x) * 4,
            x * 4,
            x * y * 4,
            2,
            8,
            0,
            1f32.to_bits(),
            255f32.to_bits(),
        ]);
        let start = 14 + usize::from(self.reads_image()) * SOURCE_WORDS;
        if let Some(src) = source {
            let [sx, sy] = grid.written(src.size);
            // Split 1/255 to round the final fused result only once.
            let hi = 1.0f32 / 255.0;
            let lo = (1.0f64 / 255.0 - f64::from(hi)) as f32;
            args[14..start].copy_from_slice(&[
                src.gpu as u32,
                0,
                sx,
                sy,
                src.stride,
                255,
                hi.to_bits(),
                lo.to_bits(),
            ]);
        }
        let tail = start + words.len();
        let count = tail + self.literals.len();
        args[start..tail].copy_from_slice(words);
        args[tail..count].copy_from_slice(&self.literals);
        let mut job = checked_record(
            a.job,
            a.code,
            code.len() as u64,
            target.gpu,
            &args[..count],
            target.bytes,
        )?;
        grid.encode(&mut job);
        let disjoint = |va, bytes| {
            let limit = end(va, bytes, 4)?;
            for (base, len) in [
                (a.job, COMPUTE_BYTES as u64),
                (a.code, code.len() as u64),
                (target.gpu, target.bytes),
            ] {
                if base < limit && va < base + len {
                    return Err(Error::Overlap);
                }
            }
            Ok(limit)
        };
        let scratch = match (sink, a.scratch) {
            (0, None) => None,
            (0, Some(_)) | (_, None) => return Err(Error::InvalidScratch),
            (bytes, Some(va)) => {
                disjoint(va, bytes)?;
                Some(Span { va, bytes })
            }
        };
        let read_span = if let Some(src) = source {
            let limit = disjoint(src.gpu, src.bytes)?;
            if scratch.is_some_and(|s| s.va < limit && src.gpu < s.va + s.bytes) {
                return Err(Error::Overlap);
            }
            Some(src.span(grid)?)
        } else {
            None
        };
        Ok(Prepared {
            code: code.clone(),
            job,
            grid,
            target,
            input: source,
            refs: References {
                output,
                scratch,
                source: read_span,
            },
        })
    }
}

impl Prepared {
    pub fn code(&self) -> &[u8] {
        &self.code
    }
    pub fn job(&self) -> &[u8; COMPUTE_BYTES] {
        &self.job
    }
    pub fn refs(&self) -> References {
        self.refs
    }
    pub fn validate(&self, job: &[u8], code: &[u8]) -> Result<(), Error> {
        if job != self.job || code != self.code.as_ref() {
            return Err(Error::InvalidJob);
        }
        Ok(())
    }
}
