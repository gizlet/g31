//! Vulkan scalar compute frontend for logical GLSL450 SPIR-V 1.3–1.6.
//! Accept one straight-line GLCompute entry, one output SSBO member,
//! optional scalar push constants and scalar specialization constants.
//! Unknown features, extra entry points and side effects are rejected.
//! Opcode numbers follow Khronos' SPIR-V and GLSL.std.450 grammars.
use crate::{Error, Expr, MAX_NODES, ScalarKernel, Type, compile, reserve};
use std::fmt;

pub(crate) const MAX_WORDS: usize = MAX_NODES * 8;
const PUSH: u32 = 9;
const STORAGE: u32 = 12;

#[derive(Debug, PartialEq, Eq)]
pub enum FrontendError {
    Header,
    ResourceLimit,
    Instruction { word: usize, opcode: u16 },
    Entry,
    Layout,
    Specialization,
    Lowering(Error),
}

impl fmt::Display for FrontendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SPIR-V scalar compute: {self:?}")
    }
}
impl std::error::Error for FrontendError {}

#[derive(Debug)]
pub struct Module {
    pub kernel: ScalarKernel,
    pub set: u32,
    pub binding: u32,
    /// Size of the declared push block. The kernel consumes words up to
    /// its last live member, including any gaps between declared offsets.
    pub push_bytes: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind<'a> {
    Unused,
    Import,
    Void,
    FunctionType,
    Function,
    Label,
    SignedIndex,
    Scalar(Type),
    Vector3(u32),
    Struct(&'a [u32]),
    Pointer(u32, u32),
    Variable(u32, u32),
    Constant {
        ty: u32,
        word: u32,
        node: Option<usize>,
        spec: bool,
    },
    Workgroup,
    Access {
        class: u32,
        ty: u32,
        offset: u32,
    },
    Value {
        ty: u32,
        node: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct Decorations {
    block: bool,
    non_readable: bool,
    spec_id: Option<u32>,
    set: Option<u32>,
    binding: Option<u32>,
    workgroup_size: bool,
    members: u64,
    unreadable_members: u64,
}

#[derive(Debug, Clone, Copy)]
struct Id<'a> {
    kind: Kind<'a>,
    decorations: Decorations,
}

impl Id<'_> {
    fn accepts_decorations(&self) -> bool {
        let mut d = self.decorations;
        match self.kind {
            Kind::Struct(fields) => {
                if !d.block
                    || d.members != ((1u64 << fields.len()) - 1)
                    || (d.unreadable_members & !d.members) != 0
                {
                    return false;
                }
                d.block = false;
                d.members = 0;
                d.unreadable_members = 0;
            }
            Kind::Variable(STORAGE, _) => {
                if d.set.take().is_none() || d.binding.take().is_none() {
                    return false;
                }
                d.non_readable = false;
            }
            Kind::Workgroup => d.workgroup_size = false,
            Kind::Constant { spec: true, .. } => d.spec_id = None,
            _ => {}
        }
        d == Decorations::default()
    }
}

fn id<'a>(ids: &[Id<'a>], n: u32) -> Option<Kind<'a>> {
    ids.get(n as usize)
        .map(|s| s.kind)
        .filter(|k| *k != Kind::Unused)
}

fn define<'a>(ids: &mut [Id<'a>], n: u32, kind: Kind<'a>) -> Option<()> {
    let v = ids.get_mut(n as usize)?;
    if n == 0 || v.kind != Kind::Unused {
        return None;
    }
    v.kind = kind;
    Some(())
}

fn node(ids: &[Id<'_>], n: u32, ty: u32) -> Option<usize> {
    match id(ids, n)? {
        Kind::Value { ty: t, node }
        | Kind::Constant {
            ty: t,
            node: Some(node),
            ..
        } if t == ty => Some(node),
        _ => None,
    }
}

pub(crate) fn string_prefix<'a>(words: &'a [u32], name: &str) -> Option<&'a [u32]> {
    if name.is_empty() || name.as_bytes().contains(&0) {
        return None;
    }
    let n = (name.len() + 1).div_ceil(4);
    let (head, rest) = words.split_at_checked(n)?;
    for (i, b) in head.iter().flat_map(|x| x.to_le_bytes()).enumerate() {
        if b != name.as_bytes().get(i).copied().unwrap_or(0) {
            return None;
        }
    }
    Some(rest)
}

fn decorate(ids: &mut [Id<'_>], op: u16, args: &[u32]) -> Option<()> {
    let (&target, payload) = args.split_first()?;
    if target == 0 {
        return None;
    }
    let d = &mut ids.get_mut(target as usize)?.decorations;
    match (op, payload) {
        (71, [1, n]) if d.spec_id.is_none() => d.spec_id = Some(*n),
        (71, [2]) if !d.block => d.block = true,
        (71, [11, 25]) if !d.workgroup_size => d.workgroup_size = true,
        (71, [25]) if !d.non_readable => d.non_readable = true,
        (71, [33, n]) if d.binding.is_none() => d.binding = Some(*n),
        (71, [34, n]) if d.set.is_none() => d.set = Some(*n),
        (72, [member, 35, offset])
            if *member < 62 && *offset == 4 * member && d.members & (1 << member) == 0 =>
        {
            d.members |= 1 << member
        }
        (72, [member, 25]) if *member < 62 && d.unreadable_members & (1 << member) == 0 => {
            d.unreadable_members |= 1 << member
        }
        _ => return None,
    }
    Some(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Capability,
    Imports,
    Entry,
    LocalSize,
    Decorations,
    Declarations,
    Label,
    Body,
    Return,
    End,
    Done,
}

struct Parser<'a> {
    ids: Vec<Id<'a>>,
    nodes: Vec<Expr>,
    phase: Phase,
    entry_id: u32,
    interfaces: &'a [u32],
    variables: [Option<u32>; 2],
    push_bytes: u32,
    output: Option<usize>,
}

impl<'a> Parser<'a> {
    fn push(&mut self, e: Expr) -> Option<usize> {
        if self.nodes.len() >= MAX_NODES {
            return None;
        }
        self.nodes.push(e);
        Some(self.nodes.len() - 1)
    }

    fn parse(&mut self, op: u16, args: &'a [u32], entry: &str, specs: &[(u32, u32)]) -> Option<()> {
        use Kind::*;
        use Phase::{
            Body, Capability, Declarations, Decorations, Done, End, Entry, Imports, LocalSize,
            Return,
        };
        match (self.phase, op, args) {
            (Capability, 17, [1]) => self.phase = Imports,
            (Imports, 11, [n, name @ ..])
                if string_prefix(name, "GLSL.std.450") == Some(&[][..]) =>
            {
                define(&mut self.ids, *n, Import)?
            }
            (Imports, 14, [0, 1]) => self.phase = Entry,
            (Entry, 15, [5, n, name @ ..]) => {
                self.entry_id = *n;
                self.interfaces = string_prefix(name, entry)?;
                self.phase = LocalSize;
            }
            (LocalSize, 16, [n, 17, 1, 1, 1]) if *n == self.entry_id => self.phase = Decorations,
            (Decorations, 71 | 72, _) => decorate(&mut self.ids, op, args)?,
            (Decorations | Declarations, 19..=59, _) => {
                self.phase = Declarations;
                self.declare(op, args, specs)?;
            }
            (Phase::Label, 248, [n]) => {
                define(&mut self.ids, *n, Kind::Label)?;
                self.phase = Body;
            }
            (Body, 65, [ptr, n, base, index]) => {
                let Variable(class, block) = id(&self.ids, *base)? else {
                    return None;
                };
                let Struct(fields) = id(&self.ids, block)? else {
                    return None;
                };
                let Constant {
                    ty: it,
                    word: i,
                    spec: false,
                    ..
                } = id(&self.ids, *index)?
                else {
                    return None;
                };
                if !matches!(id(&self.ids, it)?, SignedIndex | Scalar(Type::U32)) {
                    return None;
                }
                let ty = *fields.get(i as usize)?;
                if id(&self.ids, *ptr)? != Pointer(class, ty) {
                    return None;
                }
                define(
                    &mut self.ids,
                    *n,
                    Access {
                        class,
                        ty,
                        offset: i,
                    },
                )?;
            }
            (Body, 61, [ty, n, p]) => {
                let Access {
                    class: PUSH,
                    ty: field,
                    offset,
                } = id(&self.ids, *p)?
                else {
                    return None;
                };
                if field != *ty {
                    return None;
                }
                let Scalar(t) = id(&self.ids, *ty)? else {
                    return None;
                };
                let node = self.push(Expr::Input(t, offset as u8))?;
                define(&mut self.ids, *n, Value { ty: *ty, node })?;
            }
            (Body, 128..=133, [ty, n, x, y]) => {
                let i = node(&self.ids, *x, *ty)?;
                let j = node(&self.ids, *y, *ty)?;
                let e = match op {
                    128 => Expr::IAdd(i, j),
                    129 => Expr::FAdd(i, j),
                    130 => Expr::ISub(i, j),
                    131 => Expr::FSub(i, j),
                    132 => Expr::IMul(i, j),
                    133 => Expr::FMul(i, j),
                    _ => return None,
                };
                if id(&self.ids, *ty)? != Scalar(e.ty()) {
                    return None;
                }
                let node = self.push(e)?;
                define(&mut self.ids, *n, Value { ty: *ty, node })?;
            }
            (Body, 12, [ty, n, ext, 50, x, y, z]) => {
                if id(&self.ids, *ext)? != Import || id(&self.ids, *ty)? != Scalar(Type::F32) {
                    return None;
                }
                let nref = |v| node(&self.ids, v, *ty);
                let e = Expr::Fma(nref(*x)?, nref(*y)?, nref(*z)?);
                let node = self.push(e)?;
                define(&mut self.ids, *n, Value { ty: *ty, node })?;
            }
            (Body, 62, [p, v]) => {
                let Access {
                    class: STORAGE,
                    ty,
                    offset: 0,
                } = id(&self.ids, *p)?
                else {
                    return None;
                };
                self.output = Some(node(&self.ids, *v, ty)?);
                self.phase = Return;
            }
            (Return, 253, []) => self.phase = End,
            (End, 56, []) => self.phase = Done,
            _ => return None,
        }
        Some(())
    }

    fn declare(&mut self, op: u16, args: &'a [u32], specs: &[(u32, u32)]) -> Option<()> {
        use Kind::*;
        let table = &self.ids;
        let (n, kind) = match (op, args) {
            (19, [n]) => (*n, Void),
            (21, [n, 32, 0]) => (*n, Scalar(Type::U32)),
            (21, [n, 32, 1]) => (*n, SignedIndex),
            (22, [n, 32]) => (*n, Scalar(Type::F32)),
            (23, [n, t, 3]) if id(table, *t)? == Scalar(Type::U32) => (*n, Vector3(*t)),
            (30, [n, fields @ ..])
                if !fields.is_empty()
                    && fields.len() <= 62
                    && fields
                        .iter()
                        .all(|&f| matches!(id(table, f), Some(Scalar(_)))) =>
            {
                (*n, Struct(fields))
            }
            (32, [n, class @ (PUSH | STORAGE), p])
                if matches!(id(table, *p)?, Struct(_) | Scalar(_)) =>
            {
                (*n, Pointer(*class, *p))
            }
            (33, [n, t]) if id(table, *t)? == Void => (*n, FunctionType),
            (43 | 50, [ty, n, default]) => {
                let spec = op == 50;
                let mut word = *default;
                if spec {
                    let key = table.get(*n as usize)?.decorations.spec_id?;
                    if let Some((_, value)) = specs.iter().find(|(k, _)| *k == key) {
                        word = *value;
                    }
                }
                let value = match id(table, *ty)? {
                    SignedIndex if !spec => None,
                    Scalar(t) => Some(self.push(Expr::Literal(t, word))?),
                    _ => return None,
                };
                (
                    *n,
                    Constant {
                        ty: *ty,
                        word,
                        node: value,
                        spec,
                    },
                )
            }
            (44, [ty, n, x, y, z]) => {
                let Vector3(t) = id(table, *ty)? else {
                    return None;
                };
                for &v in [x, y, z] {
                    if !matches!(id(table,v)?,Constant{ty:et,word:1,spec:false,..} if et==t) {
                        return None;
                    }
                }
                (*n, Workgroup)
            }
            (59, [ptr, n, class]) => {
                let Pointer(c, block) = id(table, *ptr)? else {
                    return None;
                };
                let Struct(fields) = id(table, block)? else {
                    return None;
                };
                if c != *class {
                    return None;
                }
                let slot = match c {
                    STORAGE if fields.len() == 1 => 0,
                    PUSH if table[block as usize].decorations.unreadable_members == 0 => {
                        self.push_bytes = fields.len() as u32 * 4;
                        1
                    }
                    _ => return None,
                };
                if self.variables[slot].replace(*n).is_some() {
                    return None;
                }
                (*n, Variable(c, block))
            }
            (54, [ty, n, 0, sig])
                if *n == self.entry_id
                    && id(table, *ty)? == Void
                    && id(table, *sig)? == FunctionType =>
            {
                self.phase = Phase::Label;
                (*n, Function)
            }
            _ => return None,
        };
        define(&mut self.ids, n, kind)
    }
}

/// Compile one named entry. Specialization keys are SpecId decorations,
/// values are raw 32-bit words. Duplicate or unrecognized keys are rejected.
pub fn compile_spirv(
    bytes: &[u8],
    entry: &str,
    specs: &[(u32, u32)],
) -> Result<Module, FrontendError> {
    use FrontendError::*;
    if bytes.len() > MAX_WORDS * 4 || entry.len() > 256 || specs.len() > 62 {
        return Err(ResourceLimit);
    }
    if !bytes.len().is_multiple_of(4) || bytes.len() < 20 {
        return Err(Header);
    }
    let mut words = reserve(bytes.len() / 4).map_err(Lowering)?;
    words.extend(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes),
    );
    let [
        0x0723_0203,
        version @ (0x10300 | 0x10400 | 0x10500 | 0x10600),
        _,
        bound,
        0,
        ..,
    ] = words[..]
    else {
        return Err(Header);
    };
    if !(2..=MAX_NODES as u32).contains(&bound) {
        return Err(ResourceLimit);
    }
    let mut ids = reserve(bound as usize).map_err(Lowering)?;
    ids.resize(
        bound as usize,
        Id {
            kind: Kind::Unused,
            decorations: Decorations::default(),
        },
    );
    let mut parser = Parser {
        ids,
        nodes: reserve(MAX_NODES).map_err(Lowering)?,
        phase: Phase::Capability,
        interfaces: &[],
        entry_id: 0,
        variables: [None; 2],
        push_bytes: 0,
        output: None,
    };
    let mut word = 5;
    while word < words.len() {
        let length = (words[word] >> 16) as usize;
        let opcode = words[word] as u16;
        let err = Instruction { word, opcode };
        if length == 0 || word + length > words.len() {
            return Err(err);
        }
        parser
            .parse(opcode, &words[word + 1..word + length], entry, specs)
            .ok_or(err)?;
        word += length;
    }
    if parser.phase != Phase::Done {
        return Err(Entry);
    }
    let interfaces = parser.interfaces;
    let vars = parser.variables;
    if version < 0x10400 {
        if !interfaces.is_empty() {
            return Err(Entry);
        }
    } else if interfaces.len() != vars.iter().flatten().count()
        || !vars.iter().flatten().all(|n| interfaces.contains(n))
    {
        return Err(Entry);
    }
    if !parser.ids.iter().all(Id::accepts_decorations) {
        return Err(Layout);
    }
    for (i, &(key, _)) in specs.iter().enumerate() {
        if specs[..i].iter().any(|&(k, _)| key == k)
            || !parser
                .ids
                .iter()
                .any(|d| d.decorations.spec_id == Some(key))
        {
            return Err(Specialization);
        }
    }
    let ssbo = vars[0].ok_or(Layout)? as usize;
    let d = parser.ids[ssbo].decorations;
    Ok(Module {
        kernel: compile(&parser.nodes, parser.output.ok_or(Entry)?).map_err(Lowering)?,
        set: d.set.ok_or(Layout)?,
        binding: d.binding.ok_or(Layout)?,
        push_bytes: parser.push_bytes,
    })
}
