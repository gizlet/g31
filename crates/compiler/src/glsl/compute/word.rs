//! An integer image word can be shared by all workgroups. Its address
//! comes from the selected immutable level and two dispatch-invariant integer expressions.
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
/// The image address is resolved once per dispatch, before waiting on any producer.
#[derive(Debug)]
pub struct WordCoordinates(atomic::Terms<2>);
impl WordCoordinates {
    pub fn resolve(&self, words: &[u32]) -> Option<[i32; 2]> {
        Some(self.0.resolve(words)?.map(|v| v as i32))
    }
}

#[derive(Debug)]
pub struct WordModule<'a> {
    pub version: u16,
    pub ty: Type,
    pub image: ImageInput<'a>,
    pub stream: Option<WordStream<'a>>,
    pub xy: WordCoordinates,
    pub local_size: [u32; 3],
    pub uniforms: Vec<Uniform<'a>>,
    pub kernel: Option<AtomicKernel>,
}
impl WordModule<'_> {
    pub fn resolve(&self, words: &[u32]) -> Option<Program> {
        self.xy.resolve(words)?;
        Some(match &self.kernel {
            Some(k) => Program::Atomic(k.resolve(words)?),
            None => Program::Load,
        })
    }
}

#[derive(Default, Clone, Copy)]
pub(super) struct Precision {
    pub signed: bool,
    pub unsigned: bool,
}

pub(super) struct Declaration<'a> {
    ty: Type,
    name: &'a str,
    location: Option<u8>,
    binding: u32,
    readonly: bool,
}
pub(super) fn declaration<'a>(
    p: &mut Parser<'a>,
    occupied: &mut u64,
    default_high: Precision,
) -> Result<Declaration<'a>> {
    let line = p.current().line;
    let (mut format, mut binding, mut location) = (None, None, None);
    loop {
        match p.take()?.text {
            "r32ui" if format.is_none() => format = Some(Type::U32),
            "r32i" if format.is_none() => format = Some(Type::I32),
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
            _ => return Err(error(line, "invalid integer image layout")),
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
    let (name, ty, default_precision) = match format {
        Some(Type::I32) => ("iimage2D", Type::I32, default_high.signed),
        Some(Type::U32) => ("uimage2D", Type::U32, default_high.unsigned),
        _ => return Err(error(line, "expected r32i or r32ui layout")),
    };
    if !uniform || !(high || default_precision) {
        return Err(error(line, "expected highp integer image uniform"));
    }
    p.expect(name)?;
    let name = compute_identifier(p)?;
    p.expect(";")?;
    Ok(Declaration {
        ty,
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
fn destination(p: &mut Parser<'_>, s: Option<&Storage<'_>>) -> Result<()> {
    let line = p.current().line;
    let s = s.ok_or(error(line, "missing output storage"))?;
    p.storage_name(s)?;
    p.expect("[")?;
    let index = p.expr(0, 0)?;
    if p.index_base(index) != Expr::GlobalInvocationX {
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
        .ok_or(error(line, "expected r32i or r32ui image"))?;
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
        !s.indexed || s.ty != decl.ty || s.exposed() == decl.name || s.block == decl.name
    }) {
        return Err(error(
            line,
            "expected a distinct array matching the image integer type",
        ));
    }
    let old = p.prologue(block, decl.ty)?;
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
        return Err(error(id.line, "expected the declared integer image"));
    }
    p.expect(",")?;
    p.expect("ivec2")?;
    p.expect("(")?;
    let x = p.expr(0, 0)?;
    let y = if p.eat(",") { p.expr(0, 0)? } else { x };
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
        let op = atomic::typed(
            operation(id.text).ok_or(error(id.line, "unsupported image operation"))?,
            decl.ty,
        );
        p.expect(",")?;
        let compare = if op == Operation::CompSwap {
            let term = atomic::operand(&mut p, decl.ty)?;
            p.expect(",")?;
            Some(term)
        } else {
            None
        };
        let step = atomic::operand(&mut p, decl.ty)?;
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
    // Include coordinates even for imageLoad, which has no atomic operands.
    let live = match args {
        Some((_, step, compare)) => p.live(&[x, y, step, compare.unwrap_or(step)]),
        None => p.live(&[x, y]),
    };
    let uniforms = p.assign(&interface, &live)?;
    let xy = WordCoordinates(atomic::Terms::new(&p, [x, y], id.line)?);
    let kernel = args
        .map(|(op, step, compare)| AtomicKernel::new(&p, op, step, compare, returns, id.line))
        .transpose()?;
    Ok(WordModule {
        version: p.version,
        ty: decl.ty,
        image,
        stream,
        xy,
        local_size: interface.local_size,
        uniforms,
        kernel,
    })
}
