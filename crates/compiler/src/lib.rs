//! Typed straight-line SSA for scalar compute on Bifrost v7. The kernel
//! evaluates one expression per dispatch and stores exactly one 32-bit word.
//! Floating-point and integer source types are never implicitly converted.
#![forbid(unsafe_code)]
pub mod glsl;
pub use glsl::graphics;
pub mod spirv;

pub use g31_bifrost::COMPUTE_BYTES;
use g31_bifrost::{
    encode_scalar_compute,
    isa::{self, Alu},
};
use std::{collections::HashMap, fmt};

/// Bound compile-time CPU, code and temporary storage even on invalid input.
pub const MAX_NODES: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    BadOutput,
    TooManyNodes,
    InvalidReference { node: usize, reference: usize },
    TypeMismatch { node: usize },
    InputLayout,
    UniformLimit,
    RegisterPressure { node: usize },
    OutOfMemory,
    Encoding(g31_bifrost::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "scalar shader: {self:?}")
    }
}
impl std::error::Error for Error {}
impl From<g31_bifrost::Error> for Error {
    fn from(err: g31_bifrost::Error) -> Self {
        Self::Encoding(err)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Type {
    U32,
    F32,
}

/// Source operands are earlier indices into the same expression list.
/// A literal stores raw bits, including NaN payloads and signed zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Expr {
    Input(Type, u8),
    Literal(Type, u32),
    IAdd(usize, usize),
    ISub(usize, usize),
    IMul(usize, usize),
    FAdd(usize, usize),
    FSub(usize, usize),
    FMul(usize, usize),
    Fma(usize, usize, usize),
}

impl Expr {
    fn ty(self) -> Type {
        use Expr::*;
        match self {
            Input(t, _) | Literal(t, _) => t,
            IAdd(..) | ISub(..) | IMul(..) => Type::U32,
            FAdd(..) | FSub(..) | FMul(..) | Fma(..) => Type::F32,
        }
    }

    fn sources(self) -> impl DoubleEndedIterator<Item = usize> {
        use Expr::*;
        let mut src = [0; 3];
        let n = match self {
            Input(..) | Literal(..) => 0,
            IAdd(a, b) | ISub(a, b) | IMul(a, b) | FAdd(a, b) | FSub(a, b) | FMul(a, b) => {
                src[..2].copy_from_slice(&[a, b]);
                2
            }
            Fma(a, b, c) => {
                src = [a, b, c];
                3
            }
        };
        src.into_iter().take(n)
    }

    fn remap(self, map: &[usize]) -> Self {
        use Expr::*;
        match self {
            Input(..) | Literal(..) => self,
            IAdd(a, b) => IAdd(map[a], map[b]),
            ISub(a, b) => ISub(map[a], map[b]),
            IMul(a, b) => IMul(map[a], map[b]),
            FAdd(a, b) => FAdd(map[a], map[b]),
            FSub(a, b) => FSub(map[a], map[b]),
            FMul(a, b) => FMul(map[a], map[b]),
            Fma(a, b, c) => Fma(map[a], map[b], map[c]),
        }
    }

    fn fold(self, nodes: &[Expr]) -> Self {
        use Expr::*;
        let (x, y) = match self {
            IAdd(a, b) | ISub(a, b) | IMul(a, b) => (nodes[a], nodes[b]),
            // Preserve f32 operations, including rounding points and NaNs.
            _ => return self,
        };
        let (Literal(_, a), Literal(_, b)) = (x, y) else {
            return self;
        };
        Literal(
            Type::U32,
            match self {
                IAdd(..) => a.wrapping_add(b),
                ISub(..) => a.wrapping_sub(b),
                IMul(..) => a.wrapping_mul(b),
                _ => unreachable!(),
            },
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stats {
    pub clauses: usize,
    pub peak_registers: u8,
    pub input_words: u8,
    pub literal_words: u8,
    pub output: Type,
}

#[derive(Debug)]
pub struct ScalarKernel {
    code: Vec<u8>,
    stats: Stats,
    literals: [u32; isa::MAX_INPUT_WORDS as usize],
}

impl ScalarKernel {
    /// Machine code including the complete final 128-byte prefetch window.
    pub fn code(&self) -> &[u8] {
        &self.code
    }
    pub fn stats(&self) -> Stats {
        self.stats
    }

    /// The first eight uniform bytes at offset 320 are the output GPU VA.
    /// Supply exactly stats.input_words raw words starting at input slot 0.
    /// The compiler appends constants, with one zero word if padding is needed.
    pub fn job(
        &self,
        job_gpu: u64,
        code_gpu: u64,
        dst_gpu: u64,
        inputs: &[u32],
    ) -> Result<[u8; COMPUTE_BYTES], Error> {
        if inputs.len() != usize::from(self.stats.input_words) {
            return Err(Error::InputLayout);
        }
        let mut words = self.literals;
        words[..inputs.len()].copy_from_slice(inputs);
        let len = inputs.len() + usize::from(self.stats.literal_words);
        Ok(encode_scalar_compute(
            job_gpu,
            code_gpu,
            self.code.len() as u64,
            dst_gpu,
            &words[..len],
        )?)
    }
}

fn reserve<T>(len: usize) -> Result<Vec<T>, Error> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| Error::OutOfMemory)?;
    Ok(v)
}

/// Validate SSA type consistency and dominance before eliminating dead
/// expressions. No AST recursion. The only side effect is the terminal STORE.
pub fn compile(source: &[Expr], output: usize) -> Result<ScalarKernel, Error> {
    if source.len() > MAX_NODES {
        return Err(Error::TooManyNodes);
    }
    if output >= source.len() {
        return Err(Error::BadOutput);
    }
    let mut map = reserve(source.len())?;
    let mut nodes = reserve(source.len())?;
    let mut inputs = [None; isa::MAX_INPUT_WORDS as usize];
    let mut seen = HashMap::new();
    seen.try_reserve(source.len())
        .map_err(|_| Error::OutOfMemory)?;
    for (i, &expr) in source.iter().enumerate() {
        if let Expr::Input(ty, slot) = expr {
            let t = inputs
                .get_mut(usize::from(slot))
                .ok_or(Error::UniformLimit)?;
            if t.replace(ty).is_some_and(|prev| prev != ty) {
                return Err(Error::TypeMismatch { node: i });
            }
        }
        for reference in expr.sources() {
            if reference >= i {
                return Err(Error::InvalidReference { node: i, reference });
            }
            if source[reference].ty() != expr.ty() {
                return Err(Error::TypeMismatch { node: i });
            }
        }
        let simplified = expr.remap(&map).fold(&nodes);
        let canonical = *seen.entry(simplified).or_insert_with(|| {
            nodes.push(simplified);
            nodes.len() - 1
        });
        map.push(canonical);
    }
    emit(&nodes, map[output])
}

fn emit(nodes: &[Expr], output: usize) -> Result<ScalarKernel, Error> {
    let mut live = reserve(nodes.len())?;
    live.resize(nodes.len(), 0usize);
    live[output] = 1;
    let mut inputs = 0;
    for (i, &expr) in nodes.iter().enumerate().rev() {
        if live[i] == 0 {
            continue;
        }
        if let Expr::Input(_, slot) = expr {
            inputs = inputs.max(slot + 1);
        }
        for source in expr.sources() {
            live[source] += 1;
        }
    }
    let mut registers = reserve(nodes.len())?;
    registers.resize(nodes.len(), 0u8);
    let mut code = reserve((nodes.len() + 1) * 16 + isa::PREFETCH_PADDING)?;
    let mut constants = [0; isa::MAX_INPUT_WORDS as usize];
    let mut next_uniform = inputs;
    let mut occupied = 0u16;
    let mut peak = 0;
    for (i, &expr) in nodes.iter().enumerate() {
        if live[i] == 0 {
            continue;
        }
        let dst = occupied.trailing_ones() as u8;
        if dst >= 16 {
            return Err(Error::RegisterPressure { node: i });
        }
        occupied |= 1 << dst;
        peak = peak.max(occupied.count_ones() as u8);
        let r = |index: usize| registers[index];
        let op = match expr {
            Expr::Input(_, slot) => Alu::Uniform(slot),
            Expr::Literal(_, bits) => {
                let slot = next_uniform;
                *constants
                    .get_mut(usize::from(slot))
                    .ok_or(Error::UniformLimit)? = bits;
                next_uniform += 1;
                Alu::Uniform(slot)
            }
            Expr::IAdd(a, b) => Alu::Add(r(a), r(b)),
            Expr::ISub(a, b) => Alu::Sub(r(a), r(b)),
            Expr::IMul(a, b) => Alu::Mul(r(a), r(b)),
            Expr::FAdd(a, b) => Alu::FAdd(r(a), r(b)),
            Expr::FSub(a, b) => Alu::FSub(r(a), r(b)),
            Expr::FMul(a, b) => Alu::FMul(r(a), r(b)),
            Expr::Fma(a, b, c) => Alu::Fma(r(a), r(b), r(c)),
        };
        code.extend_from_slice(&isa::alu(dst, op, i == output)?);
        // Do not overlap a three-read FMA's last read and its write.
        for source in expr.sources() {
            live[source] -= 1;
            if live[source] == 0 {
                occupied &= !(1 << registers[source]);
            }
        }
        registers[i] = dst;
    }
    code.extend_from_slice(&isa::store_and_end(registers[output])?);
    let stats = Stats {
        clauses: code.len() / 16,
        peak_registers: peak,
        input_words: inputs,
        literal_words: next_uniform - inputs,
        output: nodes[output].ty(),
    };
    code.resize(code.len() + isa::PREFETCH_PADDING, 0);
    Ok(ScalarKernel {
        code,
        stats,
        literals: constants,
    })
}

/// A GPU read-back probe for wrapping (a * b) + c. All inputs arrive via
/// the dispatch and vary independently of compilation and code upload.
pub fn probe_kernel() -> Result<ScalarKernel, Error> {
    use Expr::*;
    compile(
        &[
            Input(Type::U32, 0),
            Input(Type::U32, 1),
            Input(Type::U32, 2),
            IMul(0, 1),
            IAdd(3, 2),
        ],
        4,
    )
}
