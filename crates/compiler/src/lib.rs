//! Typed straight-line SSA for scalar compute on Bifrost v7. The kernel
//! evaluates one expression and stores one 32-bit word per invocation.
//! Floating-point and integer source types are never implicitly converted.
#![forbid(unsafe_code)]
pub mod address;
pub mod ballot;
pub mod dot;
pub mod geometry;
pub mod glsl;
pub mod polygon;
mod quick;
pub use glsl::graphics;
pub mod spirv;
pub mod subgroup;
pub mod tessellation;
mod value;
mod vector;
pub mod visibility;
pub mod workgroup;

pub use g31_bifrost::COMPUTE_BYTES;
use g31_bifrost::{
    Dispatch1D, encode_scalar_compute,
    isa::{self, Alu},
};
use std::fmt;

/// Bound compile-time CPU, code and temporary storage even on invalid input.
pub const MAX_NODES: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    BadOutput,
    TooManyNodes,
    InvalidReference { node: usize, reference: usize },
    TypeMismatch { node: usize },
    InvalidShift { node: usize },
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
    I32,
}

/// Source operands are earlier indices into the same expression list.
/// A literal stores raw bits, including NaN payloads and signed zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Expr {
    /// Hardware global invocation index, only in an indexed kernel.
    GlobalInvocationX,
    Input(Type, u16),
    Literal(Type, u32),
    IAdd(usize, usize),
    ISub(usize, usize),
    IMul(usize, usize),
    SAdd(usize, usize),
    SSub(usize, usize),
    SMul(usize, usize),
    /// Explicit int/uint constructor. A typed SSA boundary, with no
    /// change to the bits in the register or the uniform block.
    ToSigned(usize),
    ToUnsigned(usize),
    Bitwise(isa::Bitwise, usize, usize),
    /// Interpret the input word as signed or unsigned and convert its value.
    IntegerToFloat {
        input: usize,
        signed: bool,
    },
    FAdd(usize, usize),
    FSub(usize, usize),
    FMul(usize, usize),
    Reciprocal(usize),
    ReciprocalSqrt(usize),
    Floor(usize),
    RoundEven(usize),
    /// Bifrost u6 lookup using the low six bits of the FP32 phase word.
    SinTable(usize),
    CosTable(usize),
    FMin(usize, usize),
    FMax(usize, usize),
    Fma(usize, usize, usize),
    /// Fused multiply-add with negated product: -a * b + c.
    FNma(usize, usize, usize),
    /// `CSEL.f32.<cmp>(a, b, 1.0, 0.0)` -> 1.0 or 0.0 (`F32`).
    FCompare(isa::FloatCmp, usize, usize),
    /// `CSEL.f32.gt(cond, 0.0, yes, no)` (`F32`).
    FSelect {
        cond: usize,
        yes: usize,
        no: usize,
    },
    /// Truncate `F32` toward zero to signed/unsigned 32-bit integer.
    FloatToInt {
        input: usize,
        signed: bool,
    },
    /// Round `F32` to nearest-even signed 32-bit integer (`+F32_TO_S32`).
    FloatToIntNearest(usize),
    /// Bifrost hardware `2^(scaled / 2^24)` (`+FEXP.f32(fixed, scaled)`).
    FExp {
        fixed: usize,
        scaled: usize,
    },
    /// Bifrost hardware `FREXPE.f32.log` unbiased exponent extraction.
    FrexpeLog(usize),
    /// Bifrost hardware `*FADD_LSCALE.f32(a, x)` (`-1.0 + mantissa`).
    FAddLScale(usize, usize),
    /// Bifrost hardware `+FLOGD.f32(x)` (`log2(m) / (m - 1.0)`).
    FLogD(usize),
    /// Bifrost hardware `*FADD.f32 dst, src.abs, #0.neg` (`abs(x)`).
    FAbs(usize),
    /// The same float. Between two operations it keeps them from becoming one, which would
    /// round in another way.
    Exact(usize),
    /// What the hardware finds in the bits of a word.
    Bits(isa::Bits, usize),
    /// A float times two to the power of a signed integer.
    Scale(usize, usize),
    /// Unsigned bounds clamp: `input >= limit ? 0 : input` (`U32`/`I32`).
    ClampIndex {
        input: usize,
        limit: u32,
    },
    /// Load one `F32` lane from the draw's uniform buffer at `base_word + index * stride_words + lane`.
    UniformLoad {
        base_word: u16,
        dynamic_index: Option<usize>,
        stride_words: u8,
        lane: u8,
        array_len: u16,
    },
    /// Hardware 2x2 fragment quad lane ID (`0..=3`, `FAU = 0x01` `lane_id.x`).
    LaneId,
    /// Cross-lane permute (`CLPER_OLD.i32`) within the 2x2 fragment quad (`data`, `lane`).
    ClperOld(usize, usize),
}

impl Expr {
    fn ty(self) -> Type {
        use Expr::*;
        match self {
            Input(t, _) | Literal(t, _) => t,
            SAdd(..) | SSub(..) | SMul(..) | ToSigned(..) => Type::I32,
            FloatToInt { signed: true, .. } | FloatToIntNearest(_) | FrexpeLog(_) => Type::I32,
            FloatToInt { signed: false, .. } | ClampIndex { .. } => Type::U32,
            ToUnsigned(..) | GlobalInvocationX | LaneId | IAdd(..) | ISub(..) | IMul(..)
            | Bitwise(..) | Bits(..) => Type::U32,
            IntegerToFloat { .. }
            | UniformLoad { .. }
            | Scale(..)
            | ClperOld(..)
            | FExp { .. }
            | FAddLScale(..)
            | FLogD(_)
            | FAbs(_)
            | Exact(_) => Type::F32,
            FAdd(..)
            | FSub(..)
            | FMul(..)
            | Fma(..)
            | FNma(..)
            | Reciprocal(_)
            | ReciprocalSqrt(_)
            | Floor(_)
            | RoundEven(_)
            | SinTable(_)
            | CosTable(_)
            | FMin(..)
            | FMax(..)
            | FCompare(..)
            | FSelect { .. } => Type::F32,
        }
    }

    fn sources(self) -> impl DoubleEndedIterator<Item = usize> {
        use Expr::*;
        let mut src = [0; 3];
        let n = match self {
            GlobalInvocationX | LaneId | Input(..) | Literal(..) => 0,
            UniformLoad {
                dynamic_index: None,
                ..
            } => 0,
            UniformLoad {
                dynamic_index: Some(idx),
                ..
            } => {
                src[0] = idx;
                1
            }
            ToSigned(input)
            | ToUnsigned(input)
            | IntegerToFloat { input, .. }
            | FloatToInt { input, .. }
            | FloatToIntNearest(input)
            | FrexpeLog(input)
            | FLogD(input)
            | FAbs(input)
            | Exact(input)
            | Bits(_, input)
            | ClampIndex { input, .. }
            | Reciprocal(input)
            | ReciprocalSqrt(input)
            | SinTable(input)
            | RoundEven(input)
            | CosTable(input)
            | Floor(input) => {
                src[0] = input;
                1
            }
            SAdd(a, b)
            | SSub(a, b)
            | SMul(a, b)
            | Bitwise(_, a, b)
            | IAdd(a, b)
            | ISub(a, b)
            | IMul(a, b)
            | FAdd(a, b)
            | FSub(a, b)
            | FMin(a, b)
            | FMax(a, b)
            | FMul(a, b)
            | FCompare(_, a, b)
            | FExp {
                fixed: a,
                scaled: b,
            }
            | FAddLScale(a, b)
            | Scale(a, b)
            | ClperOld(a, b) => {
                src[..2].copy_from_slice(&[a, b]);
                2
            }
            Fma(a, b, c)
            | FNma(a, b, c)
            | FSelect {
                cond: a,
                yes: b,
                no: c,
            } => {
                src = [a, b, c];
                3
            }
        };
        src.into_iter().take(n)
    }

    fn remap(self, map: &[usize]) -> Self {
        use Expr::*;
        match self {
            GlobalInvocationX | LaneId | Input(..) | Literal(..) => self,
            ToSigned(a) => ToSigned(map[a]),
            ToUnsigned(a) => ToUnsigned(map[a]),
            SAdd(a, b) => SAdd(map[a], map[b]),
            SSub(a, b) => SSub(map[a], map[b]),
            SMul(a, b) => SMul(map[a], map[b]),
            IAdd(a, b) => IAdd(map[a], map[b]),
            ISub(a, b) => ISub(map[a], map[b]),
            IMul(a, b) => IMul(map[a], map[b]),
            Bitwise(op, a, b) => Bitwise(op, map[a], map[b]),
            IntegerToFloat { input, signed } => IntegerToFloat {
                input: map[input],
                signed,
            },
            FloatToInt { input, signed } => FloatToInt {
                input: map[input],
                signed,
            },
            FloatToIntNearest(a) => FloatToIntNearest(map[a]),
            FExp { fixed, scaled } => FExp {
                fixed: map[fixed],
                scaled: map[scaled],
            },
            FrexpeLog(a) => FrexpeLog(map[a]),
            FAddLScale(a, b) => FAddLScale(map[a], map[b]),
            FLogD(a) => FLogD(map[a]),
            FAbs(a) => FAbs(map[a]),
            Exact(a) => Exact(map[a]),
            Bits(bits, a) => Bits(bits, map[a]),
            Scale(a, b) => Scale(map[a], map[b]),
            ClampIndex { input, limit } => ClampIndex {
                input: map[input],
                limit,
            },
            UniformLoad {
                base_word,
                dynamic_index,
                stride_words,
                lane,
                array_len,
            } => UniformLoad {
                base_word,
                dynamic_index: dynamic_index.map(|i| map[i]),
                stride_words,
                lane,
                array_len,
            },
            FAdd(a, b) => FAdd(map[a], map[b]),
            FSub(a, b) => FSub(map[a], map[b]),
            FMul(a, b) => FMul(map[a], map[b]),
            Reciprocal(a) => Reciprocal(map[a]),
            ReciprocalSqrt(a) => ReciprocalSqrt(map[a]),
            Floor(a) => Floor(map[a]),
            RoundEven(a) => RoundEven(map[a]),
            SinTable(a) => SinTable(map[a]),
            CosTable(a) => CosTable(map[a]),
            FMin(a, b) => FMin(map[a], map[b]),
            FMax(a, b) => FMax(map[a], map[b]),
            Fma(a, b, c) => Fma(map[a], map[b], map[c]),
            FNma(a, b, c) => FNma(map[a], map[b], map[c]),
            FCompare(cmp, a, b) => FCompare(cmp, map[a], map[b]),
            ClperOld(a, b) => ClperOld(map[a], map[b]),
            FSelect { cond, yes, no } => FSelect {
                cond: map[cond],
                yes: map[yes],
                no: map[no],
            },
        }
    }

    fn fold(self, nodes: &[Expr]) -> Self {
        use Expr::*;
        if let Bits(bits, a) = self
            && let Literal(_, word) = nodes[a]
        {
            return Literal(Type::U32, bits.of(word));
        }
        let (x, y) = match self {
            SAdd(a, b)
            | SSub(a, b)
            | SMul(a, b)
            | Bitwise(_, a, b)
            | IAdd(a, b)
            | ISub(a, b)
            | IMul(a, b) => (nodes[a], nodes[b]),
            // Preserve f32 operations, including rounding points and NaNs.
            _ => return self,
        };
        let (Literal(_, a), Literal(_, b)) = (x, y) else {
            return self;
        };
        Literal(
            self.ty(),
            match self {
                SAdd(..) | IAdd(..) => a.wrapping_add(b),
                SSub(..) | ISub(..) => a.wrapping_sub(b),
                SMul(..) | IMul(..) => a.wrapping_mul(b),
                Bitwise(kind, ..) => match kind {
                    isa::Bitwise::Shl if b < 32 => a << b,
                    isa::Bitwise::Shr if b < 32 => a >> b,
                    isa::Bitwise::AShr if b < 32 => ((a as i32) >> b) as u32,
                    isa::Bitwise::And => a & b,
                    isa::Bitwise::Or => a | b,
                    isa::Bitwise::Xor => a ^ b,
                    _ => return self,
                },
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
    indexed: bool,
}

impl ScalarKernel {
    /// Machine code including the complete final 128-byte prefetch window.
    pub fn code(&self) -> &[u8] {
        &self.code
    }
    pub fn stats(&self) -> Stats {
        self.stats
    }

    pub fn indexed(&self) -> bool {
        self.indexed
    }

    /// Replace only the final address calculation and STORE of this
    /// compiler's private, linear executable. All ALU results except
    /// the one staged for the final store are dead at this point.
    fn guarded_suffix(&self, plan: g31_bifrost::robust::Plan) -> Result<(usize, Vec<u8>), Error> {
        if !self.indexed && plan.original_grid().dimensions() != (1, 1) {
            return Err(Error::InputLayout);
        }
        let end = self.stats.clauses * 16;
        let prefix = end - if self.indexed { 80 } else { 16 };
        // The final STORE's staged value occupies instruction bits 101..106.
        let result = (self.code[end - 4] >> 5) | ((self.code[end - 3] & 7) << 3);
        let suffix = plan.scalar_suffix(result)?;
        Ok((prefix, suffix))
    }

    /// Per-job variant for a short SSBO. No input uniform is repurposed,
    /// including when all 62 available words are in use.
    pub fn robust_code(&self, plan: g31_bifrost::robust::Plan) -> Result<Vec<u8>, Error> {
        let (prefix, suffix) = self.guarded_suffix(plan)?;
        let mut code = reserve(prefix + suffix.len() + isa::PREFETCH_PADDING)?;
        code.extend_from_slice(&self.code[..prefix]);
        if !self.indexed {
            // The scalar ALU originally announced an immediate STORE.
            // The new suffix starts with address arithmetic instead.
            code[prefix - 1] &= 7;
        }
        code.extend(suffix);
        code.extend([0; isa::PREFETCH_PADDING]);
        Ok(code)
    }

    /// Keep the original push layout and preload r60 even for the one
    /// invocation scalar case. The scratch address lives in private EC0s.
    pub fn robust_job(
        &self,
        job_gpu: u64,
        code_gpu: u64,
        dst_gpu: u64,
        plan: g31_bifrost::robust::Plan,
        inputs: &[u32],
    ) -> Result<[u8; COMPUTE_BYTES], Error> {
        if inputs.len() != usize::from(self.stats.input_words) {
            return Err(Error::InputLayout);
        }
        let (prefix, suffix) = self.guarded_suffix(plan)?;
        let mut words = self.literals;
        words[..inputs.len()].copy_from_slice(inputs);
        let n = inputs.len() + usize::from(self.stats.literal_words);
        Ok(plan.scalar_job(
            job_gpu,
            code_gpu,
            dst_gpu,
            prefix + suffix.len() + isa::PREFETCH_PADDING,
            &words[..n],
        )?)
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
        self.record(job_gpu, code_gpu, dst_gpu, inputs, None)
    }

    /// One JS1 descriptor. The same executable runs on every invocation.
    pub fn job_1d(
        &self,
        job_gpu: u64,
        code_gpu: u64,
        dst_gpu: u64,
        inputs: &[u32],
        groups_x: u32,
        local_size_x: u32,
    ) -> Result<[u8; COMPUTE_BYTES], Error> {
        self.record(
            job_gpu,
            code_gpu,
            dst_gpu,
            inputs,
            Some(Dispatch1D::new(groups_x, local_size_x)?),
        )
    }

    fn record(
        &self,
        job_gpu: u64,
        code_gpu: u64,
        dst_gpu: u64,
        inputs: &[u32],
        grid: Option<Dispatch1D>,
    ) -> Result<[u8; COMPUTE_BYTES], Error> {
        if self.indexed != grid.is_some() || inputs.len() != usize::from(self.stats.input_words) {
            return Err(Error::InputLayout);
        }
        let mut words = self.literals;
        words[..inputs.len()].copy_from_slice(inputs);
        let len = inputs.len() + usize::from(self.stats.literal_words);
        if let Some(dispatch) = grid {
            return Ok(dispatch.encode(
                job_gpu,
                code_gpu,
                self.code.len() as u64,
                dst_gpu,
                &words[..len],
            )?);
        }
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
    lower(source, output, false)
}

/// Write one word to out.value[gl_GlobalInvocationID.x]. The index is
/// implicit in the store, even if the expression is a broadcast constant.
pub fn compile_indexed(source: &[Expr], output: usize) -> Result<ScalarKernel, Error> {
    lower(source, output, true)
}

fn lower(source: &[Expr], output: usize, indexed: bool) -> Result<ScalarKernel, Error> {
    if source.len() > MAX_NODES {
        return Err(Error::TooManyNodes);
    }
    if output >= source.len() {
        return Err(Error::BadOutput);
    }
    let mut map = reserve(source.len())?;
    let mut nodes = reserve(source.len())?;
    let mut inputs = [None; isa::MAX_INPUT_WORDS as usize];
    let mut seen = quick::Map::default();
    seen.try_reserve(source.len())
        .map_err(|_| Error::OutOfMemory)?;
    for (i, &expr) in source.iter().enumerate() {
        if !indexed && expr == Expr::GlobalInvocationX {
            return Err(Error::InputLayout);
        }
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
            let operand = match expr {
                Expr::ToSigned(_) | Expr::IntegerToFloat { .. } => Type::U32,
                Expr::ToUnsigned(_) => Type::I32,
                _ => expr.ty(),
            };
            if source[reference].ty() != operand {
                return Err(Error::TypeMismatch { node: i });
            }
        }
        let remapped = expr.remap(&map);
        // Validate against the typed source above, then reuse the
        // original word. This also avoids spending a register on a cast.
        if let Expr::ToSigned(word) | Expr::ToUnsigned(word) = remapped {
            map.push(word);
            continue;
        }
        // Validate the folded count before eliminating dead nodes. The
        // physical shift reads only the low byte of the register. The
        // validated uint count can alias a signed literal after a cast.
        if let Expr::Bitwise(isa::Bitwise::Shl | isa::Bitwise::Shr | isa::Bitwise::AShr, _, count) =
            remapped
            && !matches!(nodes[count], Expr::Literal(Type::U32 | Type::I32, 0..=31))
        {
            return Err(Error::InvalidShift { node: i });
        }
        let simplified = remapped.fold(&nodes);
        let canonical = *seen.entry(simplified).or_insert_with(|| {
            nodes.push(simplified);
            nodes.len() - 1
        });
        map.push(canonical);
    }
    emit(&nodes, map[output], indexed, source[output].ty())
}

fn emit(
    nodes: &[Expr],
    output: usize,
    indexed: bool,
    output_type: Type,
) -> Result<ScalarKernel, Error> {
    let mut live = reserve(nodes.len())?;
    live.resize(nodes.len(), 0usize);
    live[output] = 1;
    let mut inputs = 0;
    for (i, &expr) in nodes.iter().enumerate().rev() {
        if live[i] == 0 {
            continue;
        }
        if let Expr::Input(_, slot) = expr {
            inputs = inputs.max(slot as u8 + 1);
        }
        for source in expr.sources() {
            live[source] += 1;
        }
    }
    let mut registers = reserve(nodes.len())?;
    registers.resize(nodes.len(), 0u8);
    let suffix = if indexed { 5 } else { 1 };
    let mut code = reserve((nodes.len() + suffix) * 16 + isa::PREFETCH_PADDING)?;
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
            Expr::GlobalInvocationX => Alu::GlobalInvocationX,
            Expr::Input(_, slot) => Alu::Uniform(slot as u8),
            Expr::Literal(_, bits) => {
                let slot = next_uniform;
                *constants
                    .get_mut(usize::from(slot))
                    .ok_or(Error::UniformLimit)? = bits;
                next_uniform += 1;
                Alu::Uniform(slot)
            }
            Expr::ToSigned(_) | Expr::ToUnsigned(_) => {
                unreachable!("integer constructors are register aliases")
            }
            Expr::SAdd(a, b) | Expr::IAdd(a, b) => Alu::Add(r(a), r(b)),
            Expr::SSub(a, b) | Expr::ISub(a, b) => Alu::Sub(r(a), r(b)),
            Expr::SMul(a, b) | Expr::IMul(a, b) => Alu::Mul(r(a), r(b)),
            Expr::Bitwise(op, a, b) => Alu::Bitwise {
                left: r(a),
                right: r(b),
                op,
            },
            Expr::IntegerToFloat { input, signed } => Alu::IntegerToFloat {
                src: r(input),
                signed,
            },
            Expr::FAdd(a, b) => Alu::FAdd(r(a), r(b)),
            Expr::FSub(a, b) => Alu::FSub(r(a), r(b)),
            Expr::FMul(a, b) => Alu::FMul(r(a), r(b)),
            Expr::Reciprocal(a) => Alu::Reciprocal(r(a)),
            Expr::ReciprocalSqrt(a) => Alu::ReciprocalSqrt(r(a)),
            Expr::Floor(a) => Alu::Floor(r(a)),
            Expr::RoundEven(a) => Alu::RoundEven(r(a)),
            Expr::SinTable(a) => Alu::SinTable(r(a)),
            Expr::CosTable(a) => Alu::CosTable(r(a)),
            Expr::FMin(a, b) => Alu::FMin(r(a), r(b)),
            Expr::FMax(a, b) => Alu::FMax(r(a), r(b)),
            Expr::Fma(a, b, c) => Alu::Fma(r(a), r(b), r(c)),
            Expr::FNma(..)
            | Expr::FCompare(..)
            | Expr::FSelect { .. }
            | Expr::FloatToInt { .. }
            | Expr::FloatToIntNearest(_)
            | Expr::FExp { .. }
            | Expr::FrexpeLog(_)
            | Expr::FAddLScale(..)
            | Expr::FLogD(_)
            | Expr::FAbs(_)
            | Expr::Exact(_)
            | Expr::Bits(..)
            | Expr::Scale(..)
            | Expr::ClampIndex { .. }
            | Expr::UniformLoad { .. }
            | Expr::LaneId
            | Expr::ClperOld(..) => {
                unreachable!("graphics-only expression in scalar compute")
            }
        };
        code.extend_from_slice(&isa::alu(dst, op, i == output && !indexed)?);
        // Do not overlap a three-read FMA's last read and its write.
        for source in expr.sources() {
            live[source] -= 1;
            if live[source] == 0 {
                occupied &= !(1 << registers[source]);
            }
        }
        registers[i] = dst;
    }
    if indexed {
        peak = peak.max(2);
        code.extend_from_slice(isa::indexed_store_and_end(registers[output])?.as_flattened());
    } else {
        code.extend_from_slice(&isa::store_and_end(registers[output])?);
    }
    let stats = Stats {
        clauses: code.len() / 16,
        peak_registers: peak,
        input_words: inputs,
        literal_words: next_uniform - inputs,
        output: output_type,
    };
    code.resize(code.len() + isa::PREFETCH_PADDING, 0);
    Ok(ScalarKernel {
        code,
        stats,
        literals: constants,
        indexed,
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

#[cfg(test)]
mod indexed_tests {
    use super::{Expr::*, Type::*, *};
    const JOB: u64 = 0x0200_0000;
    const CODE: u64 = 0x0300_0000;
    const BASE: u64 = 0xffff_0000;

    fn word(b: &[u8], offset: usize) -> u32 {
        u32::from_le_bytes(b[offset..offset + 4].try_into().unwrap())
    }

    // Test-only decoder of the MOV/IMUL/IADD/ISUB and STORE fields.
    // Feed the physical r60 preload, then return the effective GPU address
    // and raw staging value without performing any store on the host.
    fn decode(kernel: &ScalarKernel, job: &[u8; COMPUTE_BYTES], id: u32) -> (u64, u32) {
        let preload = word(job, 240);
        assert_eq!(preload & 0x7fff, 1 << 12);
        let mut reg = [None; 64];
        reg[60] = Some(id);
        let end = 16 * kernel.stats.clauses;
        assert_eq!(&kernel.code()[end..], &[0; 112]);
        for (i, packet) in kernel.code()[..end].as_chunks::<16>().0.iter().enumerate() {
            let [a, b, c, d] = std::array::from_fn(|i| word(packet, 4 * i));
            assert_eq!(a & 0xf8, 0x48);
            let ctrl = b >> 7 & 15;
            let r1 = b >> 1 & 63;
            let mode = if ctrl == 0 { r1 >> 2 } else { ctrl };
            let read = |sel: u32| match sel & 7 {
                0 => {
                    let low = a >> 28 | ((b & 1) << 4);
                    let high = if ctrl == 0 { (r1 & 1) << 5 } else { 0 };
                    reg[(low | high) as usize].unwrap()
                }
                1 => {
                    assert_ne!(ctrl, 0);
                    reg[r1 as usize].unwrap()
                }
                s @ (4 | 5) => {
                    let pair = (a >> 8 & 255) - 128;
                    assert!(pair < preload >> 15);
                    word(job, 320 + 8 * pair as usize + 4 * (s - 4) as usize)
                }
                _ => panic!("unexpected register selector"),
            };
            let fma = (b >> 11) | ((c & 3) << 21);
            let add = ((c >> 2) & 0x1ffff) | ((a & 7) << 17);
            if i + 1 == kernel.stats.clauses {
                assert_eq!((fma, add, mode), (0x701963, 0x62c68, 8));
                assert_eq!(d & !(63 << 5), 6 << 22);
                let address = u64::from(read(add)) | (u64::from(read(add >> 3)) << 32);
                return (address, reg[(d >> 5 & 63) as usize].unwrap());
            }
            assert_eq!(
                d,
                if i + 2 == kernel.stats.clauses {
                    0x30000808
                } else {
                    8
                }
            );
            let value = match (mode, fma & !7, add & !63) {
                (9, 0x701968, _) => read(fma),
                (9, 0x73c0c8, _) => (u64::from(read(fma)) * u64::from(read(fma >> 3))) as u32,
                (13, _, 0xbc600) => read(add).wrapping_add(read(add >> 3)),
                (13, _, 0xbd600) => read(add).wrapping_sub(read(add >> 3)),
                _ => panic!("unexpected instruction {mode} {fma:x} {add:x}"),
            };
            reg[(a >> 16 & 63) as usize] = Some(value);
        }
        panic!("missing indexed store")
    }

    #[test]
    fn index_is_an_ssa_operand_and_the_address_not_a_uniform() {
        let k = compile_indexed(
            &[
                GlobalInvocationX,
                Input(U32, 0),
                IMul(0, 1),
                Literal(U32, 29),
                IAdd(2, 3),
                GlobalInvocationX,
                ISub(4, 5),
            ],
            6,
        )
        .unwrap();
        assert!(k.indexed());
        assert_eq!(
            (k.stats.input_words, k.stats.literal_words, k.stats.clauses),
            (1, 1, 11)
        );
        let m = 0xffff_fff3;
        let g = k.job_1d(JOB, CODE, BASE, &[m], 19, 37).unwrap();
        assert_eq!((word(&g, 328), word(&g, 332)), (m, 29));
        for i in [0, 1, 35, 36, 37, 38, 63, 64, 19 * 37 - 1] {
            let (at, value) = decode(&k, &g, i);
            assert_eq!(at, BASE + 4 * u64::from(i));
            assert_eq!(value, i.wrapping_mul(m).wrapping_add(29).wrapping_sub(i));
        }
        let count = 65535u32 * 64;
        let g = k
            .job_1d(
                JOB,
                CODE,
                (1u64 << 32) - 4 * u64::from(count),
                &[m],
                65535,
                64,
            )
            .unwrap();
        assert_eq!(decode(&k, &g, count - 1).0, 0xffff_fffc);
    }

    #[test]
    fn broadcast_and_identity_do_not_change_the_declared_push_layout() {
        let identity = compile_indexed(&[GlobalInvocationX], 0).unwrap();
        let g = identity.job_1d(JOB, CODE, BASE, &[], 3, 5).unwrap();
        assert_eq!(identity.stats.peak_registers, 2);
        assert_eq!(word(&g, 240), 0x9000);
        assert_eq!(decode(&identity, &g, 14), (BASE + 56, 14));
        let float = compile_indexed(&[Input(F32, 61)], 0).unwrap();
        let raw = 0x8000_0000;
        let g = float.job_1d(JOB, CODE, BASE, &[raw; 62], 7, 9).unwrap();
        assert_eq!(word(&g, 240), (32 << 15) | (1 << 12));
        assert_eq!(decode(&float, &g, 62), (BASE + 248, raw));
        assert!(float.job_1d(JOB, CODE, BASE, &[raw; 61], 1, 1).is_err());
    }

    #[test]
    fn scalar_and_indexed_kernel_contracts_cannot_be_interchanged() {
        assert_eq!(
            compile(&[GlobalInvocationX], 0).unwrap_err(),
            Error::InputLayout
        );
        assert_eq!(
            compile(&[GlobalInvocationX, Literal(U32, 1)], 1).unwrap_err(),
            Error::InputLayout
        );
        assert_eq!(
            compile_indexed(&[GlobalInvocationX, Literal(F32, 0), FAdd(0, 1)], 2).unwrap_err(),
            Error::TypeMismatch { node: 2 }
        );
        let k = compile_indexed(&[GlobalInvocationX], 0).unwrap();
        assert!(k.job(JOB, CODE, BASE, &[]).is_err());
        assert!(k.job_1d(JOB, CODE, BASE, &[], 1, 0).is_err());
        assert!(k.job_1d(JOB, CODE, BASE, &[], 65535, 64).is_err());
        let s = probe_kernel().unwrap();
        assert!(!s.indexed());
        assert!(s.job_1d(JOB, CODE, BASE, &[1, 2, 3], 1, 1).is_err());
    }
}
