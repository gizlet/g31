//! Single-word integer RMW with optional old values at 1 + global X.
//! Only literals and uniform arithmetic can feed the instruction. All
//! reads of SSBO values, including add-zero, stay in the GPU program.
use super::*;
use g31_bifrost::atomic::{Operation, Program};

const MAX_TERMS: usize = 64;

#[derive(Debug)]
pub struct AtomicModule<'a> {
    pub kernel: AtomicKernel,
    pub ty: Type,
    pub version: u16,
    pub local_size: [u32; 3],
    pub block: &'a str,
    pub instance: Option<&'a str>,
    pub member: &'a str,
    pub indexed: bool,
    pub binding: u32,
    pub uniforms: Vec<Uniform<'a>>,
}

#[derive(Debug, Clone, Copy)]
enum Term {
    Word(u32),
    Uniform(u8),
    Add(u8, u8),
    Sub(u8, u8),
    Mul(u8, u8),
}

// Scalar integer expressions that are invariant across invocations.
// All roots use one dispatch snapshot and preserve raw bits through casts.
#[derive(Debug)]
pub(super) struct Terms<const N: usize> {
    terms: Vec<Term>,
    outputs: [u8; N],
}
impl<const N: usize> Terms<N> {
    pub(super) fn new(p: &Parser<'_>, roots: [usize; N], line: usize) -> Result<Self> {
        let live = p.live(&roots);
        let mut indices = [0u8; MAX_NODES];
        let mut terms =
            reserve(p.nodes.len().min(MAX_TERMS)).map_err(|_| error(line, "out of memory"))?;
        for (i, &e) in p.nodes.iter().enumerate() {
            if !live[i] {
                continue;
            }
            if let Expr::ToSigned(src) | Expr::ToUnsigned(src) = e {
                indices[i] = indices[src];
                continue;
            }
            if terms.len() == MAX_TERMS {
                return Err(error(p.lines[i], "atomic operand too large"));
            }
            indices[i] = terms.len() as u8;
            terms.push(match e {
                Expr::Input(Type::U32 | Type::I32, at) => Term::Uniform(at as u8),
                Expr::Literal(Type::U32 | Type::I32, v) => Term::Word(v),
                Expr::SAdd(a, b) | Expr::IAdd(a, b) => Term::Add(indices[a], indices[b]),
                Expr::SSub(a, b) | Expr::ISub(a, b) => Term::Sub(indices[a], indices[b]),
                Expr::SMul(a, b) | Expr::IMul(a, b) => Term::Mul(indices[a], indices[b]),
                _ => {
                    return Err(error(
                        p.lines[i],
                        "expected uniform or constant integer arithmetic",
                    ));
                }
            })
        }

        Ok(Self {
            terms,
            outputs: roots.map(|r| indices[r]),
        })
    }
    pub(super) fn resolve(&self, words: &[u32]) -> Option<[u32; N]> {
        let mut values = [0u32; MAX_TERMS];
        for (i, &term) in self.terms.iter().enumerate() {
            values[i] = match term {
                Term::Word(v) => v,
                Term::Uniform(at) => *words.get(at as usize)?,
                Term::Add(a, b) => values[a as usize].wrapping_add(values[b as usize]),
                Term::Sub(a, b) => values[a as usize].wrapping_sub(values[b as usize]),
                Term::Mul(a, b) => values[a as usize].wrapping_mul(values[b as usize]),
            }
        }

        Some(self.outputs.map(|i| values[usize::from(i)]))
    }
}

#[derive(Debug)]
pub struct AtomicKernel {
    op: Operation,
    operands: Terms<2>,
    return_values: bool,
}
impl AtomicKernel {
    pub(super) fn new(
        p: &Parser<'_>,
        op: Operation,
        step: usize,
        compare: Option<usize>,
        return_values: bool,
        line: usize,
    ) -> Result<Self> {
        Ok(Self {
            op,
            operands: Terms::new(p, [step, compare.unwrap_or(step)], line)?,
            return_values,
        })
    }
    /// Compare-and-swap takes compare then replacement in the source language.
    pub fn resolve(&self, words: &[u32]) -> Option<Program> {
        let [step, compare] = self.operands.resolve(words)?;
        Some(Program {
            op: self.op,
            step,
            compare: if self.op == Operation::CompSwap {
                compare
            } else {
                0
            },
            return_values: self.return_values,
        })
    }
}

// Only ordered comparisons depend on the signed interpretation of
// the 32-bit word. Equality, bitwise operations and addition use raw bits.
pub(super) fn typed(op: Operation, ty: Type) -> Operation {
    match (op, ty) {
        (Operation::Min, Type::I32) => Operation::SignedMin,
        (Operation::Max, Type::I32) => Operation::SignedMax,
        _ => op,
    }
}
pub(super) fn operand(p: &mut Parser<'_>, ty: Type) -> Result<usize> {
    let line = p.current().line;
    let node = p.expr(0, 0)?;
    if p.nodes[node].ty() != ty {
        return Err(error(
            line,
            "atomic operand must match the integer storage type",
        ));
    }
    Ok(node)
}
fn operation(name: &str) -> Option<Operation> {
    suffix(name.strip_prefix("atomic")?)
}
pub(super) fn suffix(name: &str) -> Option<Operation> {
    Some(match name {
        "Add" => Operation::Add,
        "Min" => Operation::Min,
        "Max" => Operation::Max,
        "And" => Operation::And,
        "Or" => Operation::Or,
        "Xor" => Operation::Xor,
        "Exchange" => Operation::Exchange,
        "CompSwap" => Operation::CompSwap,
        _ => return None,
    })
}
fn call(tokens: &[Token<'_>]) -> bool {
    matches!(tokens,[id,paren,..] if paren.text=="("&&operation(id.text).is_some())
}
pub(super) fn has_call(p: &Parser<'_>) -> bool {
    p.tokens.windows(2).any(call)
}
pub(super) fn call_here(p: &Parser<'_>) -> bool {
    call(&p.tokens[p.at..])
}

// The linker's exact range computation depends on the counter at word
// zero and one distinct destination per invocation after the counter.
fn result_place(p: &mut Parser<'_>, s: &Storage<'_>) -> Result<()> {
    let line = p.storage_name(s)?;
    if !s.indexed {
        return Err(error(line, "atomic return needs a runtime array"));
    }
    p.expect("[")?;
    let index = p.expr(0, 0)?;
    let (Expr::IAdd(a, b) | Expr::SAdd(a, b)) = p.index_base(index) else {
        return Err(error(line, "expected atomic result at global X plus one"));
    };
    if !matches!(
        (p.index_base(a), p.index_base(b)),
        (
            Expr::GlobalInvocationX,
            Expr::Literal(Type::U32 | Type::I32, 1)
        ) | (
            Expr::Literal(Type::U32 | Type::I32, 1),
            Expr::GlobalInvocationX
        )
    ) {
        return Err(error(line, "atomic result may alias another invocation"));
    }
    p.expect("]")?;
    p.expect("=")
}

pub(super) fn compile(mut p: Parser<'_>) -> Result<AtomicModule<'_>> {
    let interface = p.interface(false)?;
    let s = interface
        .storage
        .as_ref()
        .ok_or(error(p.current().line, "missing atomic block"))?;
    if s.write_only || s.ty == Type::F32 {
        return Err(error(
            p.current().line,
            "expected a read/write highp integer storage block",
        ));
    }
    let old = p.prologue(Some(s), s.ty)?;
    let inline = old.is_none() && !call_here(&p);
    if inline {
        result_place(&mut p, s)?;
    }
    let id = p.take()?;
    // A variable with the same name hides the built-in function. A
    // member behind a named instance does not enter the global scope.
    if p.names.iter().any(|&(name, _)| name == id.text)
        || s.exposed() == id.text
        || old == Some(id.text)
    {
        return Err(error(id.line, "atomic built-in shadowed by a variable"));
    }
    let op = typed(
        operation(id.text).ok_or(error(id.line, "expected one atomic memory operation"))?,
        s.ty,
    );
    p.expect("(")?;
    p.storage_name(s)?;
    if s.indexed {
        p.expect("[")?;
        // No uniform may select a different word after the range check.
        let index = p.expr(0, 0)?;
        if Terms::new(&p, [index], id.line)?.resolve(&[]) != Some([0]) {
            return Err(error(
                p.current().line,
                "expected the shared counter at index zero",
            ));
        }
        p.expect("]")?;
    }
    p.expect(",")?;
    let compare = if op == Operation::CompSwap {
        let lhs = operand(&mut p, s.ty)?;
        p.expect(",")?;
        Some(lhs)
    } else {
        None
    };
    let step = operand(&mut p, s.ty)?;
    p.expect(")")?;
    p.expect(";")?;
    let mut return_values = inline;
    if let Some(name) = old
        && p.current().text != "}"
    {
        result_place(&mut p, s)?;
        let local = p.take()?;
        if local.text != name {
            return Err(error(local.line, "expected the original atomic value"));
        }
        p.expect(";")?;
        return_values = true;
    }
    p.expect("}")?;
    if !p.current().text.is_empty() {
        return Err(error(
            p.current().line,
            "extra tokens after atomic operation",
        ));
    }
    let live = p.live(&[step, compare.unwrap_or(step)]);
    let uniforms = p.assign(&interface, &live)?;
    let kernel = AtomicKernel::new(&p, op, step, compare, return_values, id.line)?;
    Ok(AtomicModule {
        kernel,
        ty: s.ty,
        version: p.version,
        local_size: interface.local_size,
        binding: s.binding,
        block: s.block,
        member: s.member,
        instance: s.instance,
        indexed: s.indexed,
        uniforms,
    })
}
