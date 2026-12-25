//! Straight-line 2D compute with one std430 vec4 array, optional workgroup
//! storage, and a final SSBO or linear RGBA8 store. Instructions are ordered,
//! including loads. Nothing can move across a workgroup barrier.
use crate::{
    COMPUTE_BYTES, Error, Scratch, Workgroups,
    compute::checked_record,
    end,
    image::{Grid, Span, Target},
    isa, word,
};
mod coverage;
mod emit;
#[cfg(test)]
mod tests;

pub const MAX_OPS: usize = 2048;
const RESERVED: usize = 4;
pub const MAX_INPUTS: usize = isa::MAX_INPUT_WORDS as usize - RESERVED;
pub const MAX_SHARED: u32 = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space {
    Storage,
    Shared,
}

/// IDs are earlier instruction indices. Each value holds one raw word.
/// Arrays always use 16-byte elements and lanes 0..4. `Image` writes the
/// current global invocation's XY pixel. `Rem` has a nonzero divisor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    X,
    Y,
    LocalX,
    LocalY,
    Literal(u32),
    Input(u8),
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    Xor(usize, usize),
    And(usize, usize),
    Or(usize, usize),
    Rem(usize, u32),
    ToFloat(usize),
    FAdd(usize, usize),
    FSub(usize, usize),
    FMul(usize, usize),
    Fma(usize, usize, usize),
    FMin(usize, usize),
    FMax(usize, usize),
    Load(Space, usize, u8),
    Store(Space, usize, [usize; 4]),
    Barrier,
    Image([usize; 4]),
}

impl Op {
    fn inputs(self) -> impl Iterator<Item = usize> {
        use Op::*;
        let mut ids = [0; 5];
        let n = match self {
            X | Y | LocalX | LocalY | Literal(_) | Input(_) | Barrier => 0,
            Rem(a, _) | ToFloat(a) | Load(_, a, _) => {
                ids[0] = a;
                1
            }
            Add(a, b)
            | Sub(a, b)
            | Mul(a, b)
            | Xor(a, b)
            | And(a, b)
            | Or(a, b)
            | FAdd(a, b)
            | FSub(a, b)
            | FMul(a, b)
            | FMin(a, b)
            | FMax(a, b) => {
                ids[..2].copy_from_slice(&[a, b]);
                2
            }
            Fma(a, b, c) => {
                ids[..3].copy_from_slice(&[a, b, c]);
                3
            }
            Store(_, a, v) => {
                ids = [a, v[0], v[1], v[2], v[3]];
                5
            }
            Image(v) => {
                ids[..4].copy_from_slice(&v);
                4
            }
        };
        ids.into_iter().take(n)
    }
    fn effect(self) -> bool {
        matches!(self, Self::Barrier | Self::Store(..) | Self::Image(..))
    }
    // Upper bounds for every possible lane. Saturating arithmetic gives a
    // conservative bound even when the shader's actual u32 math wraps.
    fn bound(self, b: &[u32], global: [u32; 2], local: [u32; 2]) -> u32 {
        use Op::*;
        match self {
            X => global[0] - 1,
            Y => global[1] - 1,
            LocalX => local[0] - 1,
            LocalY => local[1] - 1,
            Literal(n) => n,
            Add(x, y) => b[x].saturating_add(b[y]),
            Mul(x, y) => b[x].saturating_mul(b[y]),
            Rem(x, d) => b[x].min(d - 1),
            And(x, y) => b[x].min(b[y]),
            Xor(x, y) | Or(x, y) => u32::MAX
                .checked_shr((b[x] | b[y]).leading_zeros())
                .unwrap_or(0),
            _ => u32::MAX,
        }
    }
}

#[derive(Debug)]
pub(super) struct Program {
    bytes: Vec<u8>,
    narrow: bool,
}

#[derive(Debug)]
pub struct Kernel {
    ops: Vec<Op>,
    code: Program,
    short: Option<Program>,
    overwrite: Option<coverage::Affine>,
    local: [u32; 2],
    shared: u32,
    inputs: usize,
    reads: bool,
}

/// Descriptors are complete, disjoint ranges. `image` is present only for
/// a terminal image store. The shader never receives a host pointer.
#[derive(Clone, Copy, Debug)]
pub struct Launch<'a> {
    pub job: u64,
    pub code: u64,
    pub storage: Span,
    pub image: Option<Target>,
    pub wls: u64,
    pub words: &'a [u32],
}

#[derive(Clone, Copy, Debug)]
pub struct Plan<'a> {
    kernel: &'a Kernel,
    grid: Grid,
    scratch: Scratch,
    code: &'a [u8],
    narrow: bool,
    bytes: u64,
}

impl Kernel {
    pub fn new(local: [u32; 2], shared: u32, ops: &[Op]) -> Result<Self, Error> {
        Grid::new([1; 2], local)?;
        if ops.is_empty() || ops.len() > MAX_OPS || shared > MAX_SHARED {
            return Err(Error::InvalidJob);
        }
        let mut inputs = 0;
        let mut reads = false;
        let mut uses_shared = false;
        let mut last = vec![0; ops.len()];
        for (i, &op) in ops.iter().enumerate() {
            for id in op.inputs() {
                if id >= i || ops[id].effect() {
                    return Err(Error::InvalidJob);
                }
            }
            if matches!(op, Op::Store(Space::Storage, ..) | Op::Image(..)) != (i + 1 == ops.len()) {
                return Err(Error::InvalidJob);
            }
            match op {
                Op::Rem(_, 0) | Op::Load(_, _, 4..) => return Err(Error::InvalidJob),
                Op::Load(Space::Storage, ..) => reads = true,
                Op::Load(Space::Shared, ..) | Op::Store(Space::Shared, ..) | Op::Barrier => {
                    uses_shared = true
                }
                Op::Input(slot) => inputs = inputs.max(usize::from(slot) + 1),
                _ => (),
            }
        }
        if uses_shared != (shared != 0) || !reads && matches!(ops.last(), Some(Op::Image(..))) {
            return Err(Error::InvalidJob);
        }
        if inputs > MAX_INPUTS {
            return Err(Error::InvalidUniform);
        }
        // Keep effects in program order. Unused vector components and
        // compiler-generated constants do not need registers or clauses.
        for (i, &op) in ops.iter().enumerate().rev() {
            if op.effect() || last[i] != 0 {
                for id in op.inputs() {
                    last[id] = last[id].max(i);
                }
            }
        }
        let clear = if coverage::clear_needed(ops, local, shared) {
            shared
        } else {
            0
        };
        let code = emit::compile(local, clear, ops, &last, false)?;
        // A single compare/subtract is exact for n<2d. Keep the complete
        // unsigned division for larger grids and data-dependent operands.
        let short = if ops
            .iter()
            .any(|op| matches!(op,Op::Rem(_,d) if !d.is_power_of_two()))
        {
            let candidate = emit::compile(local, clear, ops, &last, true)?;
            (candidate.bytes.len() < code.bytes.len()).then_some(candidate)
        } else {
            None
        };
        let overwrite = if reads { None } else { coverage::output(ops) };
        Ok(Self {
            code,
            short,
            overwrite,
            ops: ops.to_vec(),
            local,
            shared,
            inputs,
            reads,
        })
    }
    pub fn code(&self) -> &[u8] {
        &self.code.bytes
    }
    pub fn input_words(&self) -> usize {
        self.inputs
    }
    pub fn local(&self) -> [u32; 2] {
        self.local
    }
    pub fn shared_vectors(&self) -> u32 {
        self.shared
    }
    pub fn reads_storage(&self) -> bool {
        self.reads
    }
    pub fn writes_image(&self) -> bool {
        matches!(self.ops.last(), Some(Op::Image(..)))
    }

    /// True only for one dense store per invocation with no SSBO reads.
    pub fn overwrites_storage(&self, grid: Grid) -> bool {
        self.local == grid.dimensions().1
            && self.overwrite.is_some_and(|map| map.dense(grid.covered()))
    }

    /// Prove every access over the actual launch domain, before allocating
    /// or submitting the job. Unknown data-dependent indices are accepted
    /// only when a mask or remainder proves a finite range.
    pub fn storage_bytes(&self, grid: Grid) -> Result<u64, Error> {
        self.bounds(grid).map(|(bytes, _)| bytes)
    }
    fn bounds(&self, grid: Grid) -> Result<(u64, bool), Error> {
        if grid.dimensions().1 != self.local {
            return Err(Error::InvalidExtent);
        }
        let mut b = Vec::with_capacity(self.ops.len());
        let mut bytes = 0;
        let mut short = true;
        for &op in &self.ops {
            if let Op::Rem(i, d) = op
                && !d.is_power_of_two()
            {
                short &= b[i] < d.saturating_mul(2) || d > u32::MAX / 2;
            }
            b.push(op.bound(&b, grid.covered(), self.local));
            if let Op::Load(space, i, _) | Op::Store(space, i, _) = op {
                match space {
                    Space::Shared if b[i] >= self.shared => return Err(Error::InvalidScratch),
                    Space::Shared => (),
                    Space::Storage => bytes = bytes.max((u64::from(b[i]) + 1) * 16),
                }
            }
        }
        if bytes > u64::from(u32::MAX) {
            return Err(Error::InvalidAddress);
        }
        Ok((bytes, short))
    }
    pub fn plan(
        &self,
        grid: Grid,
        shader_present: u64,
        resident_per_core: u32,
    ) -> Result<Plan<'_>, Error> {
        let (bytes, short) = self.bounds(grid)?;
        let prog = if short {
            self.short.as_ref().unwrap_or(&self.code)
        } else {
            &self.code
        };
        let [gx, gy] = grid.dimensions().0;
        let lanes = self.local[0] * self.local[1];
        // The cooperative initialization uses one whole round of lanes for
        // the final partial stripe. Padding is private to this group.
        let wls = (self.shared != 0).then_some(Workgroups {
            bytes_per_group: self.shared.next_multiple_of(lanes) * 16,
            resident_per_core,
            counts: Some([gx, gy, 1]),
        });
        let scratch = Scratch::plan(shader_present, 1, 0, wls)?;
        Ok(Plan {
            kernel: self,
            code: &prog.bytes,
            narrow: prog.narrow,
            grid,
            scratch,
            bytes,
        })
    }
}

impl<'a> Plan<'a> {
    /// Executable selected by this exact grid's range proof.
    pub fn code(self) -> &'a [u8] {
        self.code
    }
    pub fn storage_bytes(self) -> u64 {
        self.bytes
    }
    pub fn wls_bytes(self) -> u32 {
        self.scratch.sizes()[1]
    }
    pub fn encode(self, a: Launch<'_>) -> Result<[u8; COMPUTE_BYTES], Error> {
        if a.words.len() != self.kernel.input_words() {
            return Err(Error::InvalidUniform);
        }
        if a.storage.bytes < self.bytes || !a.storage.va.is_multiple_of(16) {
            return Err(Error::InvalidAddress);
        }
        if a.image.is_some() != self.kernel.writes_image() {
            return Err(Error::InvalidTarget);
        }
        let mut words = [0; isa::MAX_INPUT_WORDS as usize];
        if let Some(image) = a.image {
            image.span(self.grid)?;
            if self.grid.written(image.size) != self.grid.covered() {
                return Err(Error::InvalidExtent);
            }
            words[0] = image.gpu as u32;
            words[2] = image.stride;
        }
        words[RESERVED..RESERVED + a.words.len()].copy_from_slice(a.words);
        let code = self.code.len() as u64;
        let mut job = checked_record(
            a.job,
            a.code,
            code,
            a.storage.va,
            &words[..RESERVED + a.words.len()],
            a.storage.bytes,
        )?;
        let scratch = self.scratch.encode(0, a.wls)?;
        let spans = [
            (a.job, COMPUTE_BYTES as u64),
            (a.code, code),
            (a.storage.va, a.storage.bytes),
            (a.wls, u64::from(self.wls_bytes())),
        ];
        for (i, (base, len)) in spans.iter().enumerate() {
            if *len != 0
                && spans[..i]
                    .iter()
                    .any(|&(p, n)| *base < p + n && p < *base + len)
            {
                return Err(Error::Overlap);
            }
        }
        if let Some(image) = a.image {
            let limit = end(image.gpu, image.bytes, 4)?;
            if spans.iter().any(|&(p, n)| p < limit && image.gpu < p + n) {
                return Err(Error::Overlap);
            }
        }
        self.grid.encode(&mut job);
        // Prefer 32-register split file (r0..15 | r48..63) for full thread
        // occupancy on WLS-free kernels when no wide register (r16..47) was
        // allocated. Keep 64-register mode for WLS/barrier kernels so doubling
        // concurrent workgroups does not thrash Mali-G31's L2 cache on
        // shared-memory / cross-workgroup gathers.
        let wls = if self.wls_bytes() != 0 { 1 << 11 } else { 0 };
        let regs = if self.narrow && wls == 0 { 2 << 12 } else { 0 };
        word(&mut job, 208, regs | wls);
        job[240] |= 1 << 7;
        job[256..288].copy_from_slice(&scratch);
        Ok(job)
    }
}
