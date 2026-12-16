//! Single-word unsigned RMW with optional old values at 1 + global X.
//! Only literals and uniform arithmetic can feed the instruction. All
//! reads of SSBO values, including add-zero, stay in the GPU program.
use super::*;
use g31_bifrost::atomic::{Operation, Program};

const MAX_TERMS: usize = 64;

#[derive(Debug)]
pub struct AtomicModule<'a> {
    pub kernel: AtomicKernel,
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

#[derive(Debug)]
pub struct AtomicKernel {
    op: Operation,
    terms: Vec<Term>,
    step: u8,
    compare: Option<u8>,
    return_values: bool,
}

impl AtomicKernel {
    /// Snapshot only invocation-invariant uint operands. A compare-and-swap
    /// uses compare followed by replacement in the source language.
    pub fn resolve(&self, words: &[u32]) -> Option<Program> {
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
        Some(Program {
            op: self.op,
            step: values[self.step as usize],
            compare: self.compare.map_or(0, |i| values[i as usize]),
            return_values: self.return_values,
        })
    }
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
    let Expr::IAdd(a, b) = p.nodes[index] else {
        return Err(error(line, "expected atomic result at global X plus one"));
    };
    if !matches!(
        (p.nodes[a], p.nodes[b]),
        (Expr::GlobalInvocationX, Expr::Literal(Type::U32, 1))
            | (Expr::Literal(Type::U32, 1), Expr::GlobalInvocationX)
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
    if s.write_only || s.ty != Type::U32 {
        return Err(error(
            p.current().line,
            "expected a read/write highp uint storage block",
        ));
    }
    let old = p.prologue(Some(s))?;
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
    let op = operation(id.text).ok_or(error(id.line, "expected one atomic memory operation"))?;
    p.expect("(")?;
    p.storage_name(s)?;
    if s.indexed {
        p.expect("[")?;
        if !p.eat("0") && !p.eat("0u") {
            return Err(error(
                p.current().line,
                "expected the shared counter at index zero",
            ));
        }
        p.expect("]")?;
    }
    p.expect(",")?;
    let compare = if op == Operation::CompSwap {
        let lhs = p.expr(0, 0)?;
        p.expect(",")?;
        Some(lhs)
    } else {
        None
    };
    let step = p.expr(0, 0)?;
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
    let (kernel, uniforms) = lower(
        &mut p,
        &interface,
        op,
        step,
        compare,
        return_values,
        id.line,
    )?;
    Ok(AtomicModule {
        kernel,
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

pub(super) fn lower<'a>(
    p: &mut Parser<'a>,
    interface: &Interface<'a>,
    op: Operation,
    step: usize,
    compare: Option<usize>,
    return_values: bool,
    line: usize,
) -> Result<(AtomicKernel, Vec<Uniform<'a>>)> {
    let live = p.live(&[step, compare.unwrap_or(step)]);
    let uniforms = p.assign(interface, &live)?;
    let mut indices = [0u8; MAX_NODES];
    let mut terms =
        reserve(p.nodes.len().min(MAX_TERMS)).map_err(|_| error(line, "out of memory"))?;
    for (i, &e) in p.nodes.iter().enumerate() {
        if !live[i] {
            continue;
        }
        if terms.len() == MAX_TERMS {
            return Err(error(p.lines[i], "atomic operand too large"));
        }
        indices[i] = terms.len() as u8;
        terms.push(match e {
            Expr::Input(Type::U32, at) => Term::Uniform(at),
            Expr::Literal(Type::U32, v) => Term::Word(v),
            Expr::IAdd(a, b) => Term::Add(indices[a], indices[b]),
            Expr::ISub(a, b) => Term::Sub(indices[a], indices[b]),
            Expr::IMul(a, b) => Term::Mul(indices[a], indices[b]),
            _ => {
                return Err(error(
                    p.lines[i],
                    "expected uniform or constant uint arithmetic",
                ));
            }
        })
    }
    Ok((
        AtomicKernel {
            op,
            terms,
            step: indices[step],
            compare: compare.map(|i| indices[i]),
            return_values,
        },
        uniforms,
    ))
}
