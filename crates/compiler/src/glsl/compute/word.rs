//! An unsigned image word can be shared by all workgroups. Its address
//! comes from the selected immutable level and two checked signed literals.
//! Optional output words go to an entirely separate std430 stream.
use super::*;
use crate::glsl::ImageInput;
use g31_bifrost::{atomic::Operation, word::Program};

#[derive(Debug)]
pub struct WordStream<'a> {
    pub binding: u32,
    pub block: &'a str,
    pub member: &'a str,
    pub instance: Option<&'a str>,
}
#[derive(Debug)]
pub struct WordModule<'a> {
    pub version: u16,
    pub image: ImageInput<'a>,
    pub stream: Option<WordStream<'a>>,
    pub xy: [i32; 2],
    pub local_size: [u32; 3],
    pub uniforms: Vec<Uniform<'a>>,
    pub kernel: Option<AtomicKernel>,
}
impl WordModule<'_> {
    pub fn resolve(&self, words: &[u32]) -> Option<Program> {
        Some(match &self.kernel {
            Some(k) => Program::Atomic(k.resolve(words)?),
            None => Program::Load,
        })
    }
}

pub(super) struct Declaration<'a> {
    name: &'a str,
    location: Option<u8>,
    binding: u32,
    readonly: bool,
}
pub(super) fn declaration<'a>(
    p: &mut Parser<'a>,
    occupied: &mut u64,
    default_high: bool,
) -> Result<Declaration<'a>> {
    let line = p.current().line;
    let (mut format, mut binding, mut location) = (false, None, None);
    loop {
        match p.take()?.text {
            "r32ui" if !format => format = true,
            "binding" if binding.is_none() => {
                p.expect("=")?;
                binding = Some(p.decimal()?);
            }
            "location" if location.is_none() => {
                p.expect("=")?;
                let n = p.decimal()?;
                if n as usize >= SLOTS || *occupied & (1 << n) != 0 {
                    return Err(error(line, "invalid or duplicate image location"));
                }
                *occupied |= 1 << n;
                location = Some(n as u8);
            }
            _ => return Err(error(line, "invalid R32UI layout")),
        }
        if !p.eat(",") {
            break;
        }
    }
    p.expect(")")?;
    let (mut uniform, mut high, mut readonly, mut coherent, mut restrict) =
        (false, false, false, false, false);
    loop {
        match p.current().text {
            "uniform" if !uniform => uniform = true,
            "highp" if !high => high = true,
            "coherent" if !coherent => coherent = true,
            "restrict" if !restrict => restrict = true,
            "readonly" if !readonly => readonly = true,
            _ => break,
        }
        p.take()?;
    }
    if !format || !uniform || !(high || default_high) {
        return Err(error(line, "expected highp r32ui uniform"));
    }
    p.expect("uimage2D")?;
    let name = compute_identifier(p)?;
    p.expect(";")?;
    Ok(Declaration {
        name,
        binding: binding.unwrap_or(0),
        location,
        readonly,
    })
}
fn operation(id: &str) -> Option<Operation> {
    atomic::suffix(id.strip_prefix("imageAtomic")?)
}
pub(super) fn call_here(p: &Parser<'_>) -> bool {
    let id = p.current().text;
    (id == "imageLoad" || operation(id).is_some())
        && p.tokens.get(p.at + 1).is_some_and(|t| t.text == "(")
}
fn coordinate(p: &mut Parser<'_>) -> Result<i32> {
    let line = p.current().line;
    let negative = p.eat("-");
    let n = i64::from(p.decimal()?);
    i32::try_from(if negative { -n } else { n })
        .map_err(|_| error(line, "image coordinate outside signed range"))
}
fn destination(p: &mut Parser<'_>, s: Option<&Storage<'_>>) -> Result<()> {
    let line = p.current().line;
    let s = s.ok_or(error(line, "missing output storage"))?;
    p.storage_name(s)?;
    p.expect("[")?;
    let index = p.expr(0, 0)?;
    if p.nodes[index] != Expr::GlobalInvocationX {
        return Err(error(line, "image result requires global X"));
    }
    p.expect("]")?;
    p.expect("=")
}
pub(super) fn compile(mut p: Parser<'_>) -> Result<WordModule<'_>> {
    let mut interface = p.interface(true)?;
    let line = p.current().line;
    let decl = interface
        .image
        .take()
        .ok_or(error(line, "expected R32UI image"))?;
    let location = if let Some(n) = decl.location {
        n
    } else {
        let n = interface.occupied.trailing_ones();
        if n as usize >= SLOTS {
            return Err(error(line, "image uniform exceeds location limit"));
        }
        interface.occupied |= 1 << n;
        n as u8
    };
    let image = ImageInput {
        name: decl.name,
        location,
        binding: decl.binding,
    };
    let block = interface.storage.as_ref();
    if block.is_some_and(|s| {
        !s.indexed || s.ty != Type::U32 || s.exposed() == decl.name || s.block == decl.name
    }) {
        return Err(error(
            line,
            "expected a distinct uint array for image results",
        ));
    }
    let old = p.prologue(block)?;
    if old == Some(decl.name) || p.names.iter().any(|&(n, _)| n == decl.name) {
        return Err(error(line, "image name redeclared"));
    }
    let inline = old.is_none() && !call_here(&p);
    if inline {
        destination(&mut p, block)?;
    }
    let id = p.take()?;
    if p.names.iter().any(|&(n, _)| n == id.text)
        || decl.name == id.text
        || old == Some(id.text)
        || block.is_some_and(|s| s.exposed() == id.text)
    {
        return Err(error(id.line, "image built-in shadowed by a variable"));
    }
    p.expect("(")?;
    if p.take()?.text != decl.name {
        return Err(error(id.line, "expected the declared unsigned image"));
    }
    p.expect(",")?;
    p.expect("ivec2")?;
    p.expect("(")?;
    let x = coordinate(&mut p)?;
    let y = if p.eat(",") { coordinate(&mut p)? } else { x };
    p.expect(")")?;
    let args = if id.text == "imageLoad" {
        p.expect(")")?;
        p.expect(".")?;
        if !matches!(p.take()?.text, "x" | "r" | "s") {
            return Err(error(id.line, "expected the red channel of imageLoad"));
        }
        None
    } else {
        if p.version != 320 || decl.readonly {
            return Err(error(
                id.line,
                "image atomic requires ESSL 3.20 and a read/write image",
            ));
        }
        let op = operation(id.text).ok_or(error(id.line, "unsupported image operation"))?;
        p.expect(",")?;
        let compare = if op == Operation::CompSwap {
            let term = p.expr(0, 0)?;
            p.expect(",")?;
            Some(term)
        } else {
            None
        };
        let step = p.expr(0, 0)?;
        p.expect(")")?;
        Some((op, step, compare))
    };
    p.expect(";")?;
    let mut returns = inline;
    if let Some(name) = old
        && p.current().text != "}"
    {
        destination(&mut p, block)?;
        if p.take()?.text != name {
            return Err(error(id.line, "expected unmodified image result"));
        }
        p.expect(";")?;
        returns = true;
    }
    p.expect("}")?;
    if !p.current().text.is_empty() {
        return Err(error(
            p.current().line,
            "extra statements after image operation",
        ));
    }
    if !returns && (args.is_none() || block.is_some()) {
        return Err(error(
            line,
            "expected a used output stream or a standalone atomic",
        ));
    }
    let stream = block.map(|s| WordStream {
        binding: s.binding,
        block: s.block,
        member: s.member,
        instance: s.instance,
    });
    let (kernel, uniforms) = match args {
        None => (None, Vec::new()),
        Some((op, step, compare)) => {
            let (k, u) = atomic::lower(&mut p, &interface, op, step, compare, returns, id.line)?;
            (Some(k), u)
        }
    };
    Ok(WordModule {
        version: p.version,
        image,
        stream,
        xy: [x, y],
        local_size: interface.local_size,
        uniforms,
        kernel,
    })
}
