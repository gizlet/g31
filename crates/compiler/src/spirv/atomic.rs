//! A single device-scope, relaxed integer RMW on the first 32-bit word.
//! Its optional ticket stream starts at word one. No operand may depend
//! on an invocation or a GPU read. All side effects remain on the GPU.
use super::{
    Effect, Expr, FrontendError, Kind, Module, Parser, Type, define, id, node, parse_module,
};
use g31_bifrost::atomic::{Operation, Program};

#[derive(Debug, Clone, Copy)]
enum Operand {
    Literal(u32),
    Push(u8),
}
impl Operand {
    fn read(self, get: &mut impl FnMut(usize) -> Option<u32>) -> Option<u32> {
        match self {
            Self::Literal(x) => Some(x),
            Self::Push(at) => get(usize::from(at)),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Kernel {
    op: Operation,
    step: Operand,
    compare: Operand,
    pub(super) return_values: bool,
    /// One bit per statically read push word, including sparse offsets.
    pub push_mask: u64,
}
impl Kernel {
    pub fn returns_values(&self) -> bool {
        self.return_values
    }
    pub fn resolve(&self, words: &[u32]) -> Option<Program> {
        self.resolve_with(|i| words.get(i).copied())
    }
    pub fn resolve_with(&self, mut get: impl FnMut(usize) -> Option<u32>) -> Option<Program> {
        Some(Program {
            op: self.op,
            step: self.step.read(&mut get)?,
            compare: self.compare.read(&mut get)?,
            return_values: self.return_values,
        })
    }
}

pub fn compile(
    bytes: &[u8],
    entry: &str,
    specs: &[(u32, u32)],
) -> Result<Module<Kernel>, FrontendError> {
    parse_module(bytes, entry, specs, Effect::Atomic(None), |p| {
        match p.effect {
            Effect::Atomic(Some(mut k)) => {
                // No UBO can enter this profile. Include every static push
                // load, independently of folding and value liveness.
                for e in &p.nodes {
                    if let Expr::Input(_, i) = e {
                        k.push_mask |= 1u64 << i;
                    }
                }
                Ok(k)
            }
            _ => Err(FrontendError::Entry),
        }
    })
}

impl<'a> Parser<'a> {
    fn word_source(&self, mut index: usize) -> Option<Expr> {
        while let Expr::ToSigned(n) | Expr::ToUnsigned(n) = *self.nodes.get(index)? {
            index = n;
        }
        self.nodes.get(index).copied()
    }

    pub(super) fn destination(&self, ty: u32, index: u32) -> Option<Kind<'a>> {
        if let Effect::Store(_) = self.effect {
            self.global_x(index)?;
            return Some(Kind::OutputPointer(ty));
        }
        if !matches!(id(&self.ids, ty)?, Kind::Scalar(Type::I32 | Type::U32)) {
            return None;
        }
        if self.member_index(index) == Some(0) {
            return Some(Kind::Counter(ty));
        }
        let Kind::Value { node, .. } = id(&self.ids, index)? else {
            return None;
        };
        let (Expr::IAdd(a, b) | Expr::SAdd(a, b)) = self.word_source(node)? else {
            return None;
        };
        let one = |n| matches!(n, Expr::Literal(Type::I32 | Type::U32, 1));
        let (a, b) = (self.word_source(a)?, self.word_source(b)?);
        ((a == Expr::GlobalInvocationX && one(b)) || (b == Expr::GlobalInvocationX && one(a)))
            .then_some(Kind::Ticket(ty))
    }

    fn operand(&self, v: u32, ty: u32) -> Option<Operand> {
        match self.word_source(node(&self.ids, v, ty)?)? {
            Expr::Literal(Type::I32 | Type::U32, word) => Some(Operand::Literal(word)),
            Expr::Input(Type::I32 | Type::U32, i) if u32::from(i) < self.push_bytes / 4 => {
                Some(Operand::Push(i as u8))
            }
            _ => None,
        }
    }

    pub(super) fn atomic(&mut self, op: u16, args: &[u32]) -> Option<()> {
        let &[ty, result, pointer, scope, semantics, ref operands @ ..] = args else {
            return None;
        };
        if !matches!(self.effect, Effect::Atomic(None))
            || id(&self.ids, pointer)? != Kind::Counter(ty)
            || self.member_index(scope)? != 1
            || self.member_index(semantics)? != 0
        {
            return None;
        }
        let operation = match op {
            229 => Operation::Exchange,
            230 => Operation::CompSwap,
            234 => Operation::Add,
            236 => Operation::SignedMin,
            237 => Operation::Min,
            238 => Operation::SignedMax,
            239 => Operation::Max,
            240 => Operation::And,
            241 => Operation::Or,
            242 => Operation::Xor,
            _ => return None,
        };
        // SPIR-V carries the unequal memory semantics, replacement and
        // comparator in that order. Both outcomes must be Relaxed.
        let (step, compare) = match (operation, operands) {
            (Operation::CompSwap, [unequal, v, cmp]) if self.member_index(*unequal)? == 0 => {
                (self.operand(*v, ty)?, self.operand(*cmp, ty)?)
            }
            (Operation::CompSwap, _) => return None,
            (_, [v]) => (self.operand(*v, ty)?, Operand::Literal(0)),
            _ => return None,
        };
        define(&mut self.ids, result, Kind::OldValue(ty))?;
        self.effect = Effect::Atomic(Some(Kernel {
            op: operation,
            step,
            compare,
            return_values: false,
            push_mask: 0,
        }));
        Some(())
    }
}
