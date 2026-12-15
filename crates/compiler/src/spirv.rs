//! Vulkan compute frontend for logical GLSL450 SPIR-V 1.0–1.6.
//! One straight-line GLCompute entry stores either a single scalar or
//! one 32-bit word per invocation at the exact global X index.
//! Unknown features, extra entry points and side effects are rejected.
//! Opcode numbers follow Khronos' SPIR-V and GLSL.std.450 grammars.
use crate::{Error, Expr, MAX_NODES, ScalarKernel, Type, compile, compile_indexed, reserve};
use std::fmt;

pub(crate) const MAX_WORDS: usize = MAX_NODES * 8;
const INPUT: u32 = 1;
const UNIFORM: u32 = 2;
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
        write!(f, "SPIR-V compute: {self:?}")
    }
}
impl std::error::Error for FrontendError {}

#[derive(Debug)]
pub struct Module {
    pub kernel: ScalarKernel,
    pub set: u32,
    pub binding: u32,
    /// Reflected local workgroup shape in X/Y/Z order.
    pub local_size: [u32; 3],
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
    RuntimeArray(u32),
    Struct(&'a [u32]),
    Pointer(u32, u32),
    Variable(u32, u32),
    Constant {
        ty: u32,
        word: u32,
        node: Option<usize>,
        spec: bool,
    },
    VectorConstant([u32; 3]),
    PushField(u32, u8),
    GlobalXPointer(u32),
    InvocationVector(u32),
    ArrayPointer(u32, u32),
    OutputPointer(u32),
    Value {
        ty: u32,
        node: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct Decorations {
    block: bool,
    buffer_block: bool,
    global_id: bool,
    array_stride: bool,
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
                if d.block == d.buffer_block
                    || d.members != ((1u64 << fields.len()) - 1)
                    || (d.unreadable_members & !d.members) != 0
                {
                    return false;
                }
                d.block = false;
                d.buffer_block = false;
                d.members = 0;
                d.unreadable_members = 0;
            }
            Kind::Variable(INPUT, _) if d.global_id => d.global_id = false,
            Kind::Variable(INPUT, _) => return false,
            Kind::RuntimeArray(_) if d.array_stride => d.array_stride = false,
            Kind::RuntimeArray(_) => return false,
            Kind::Variable(STORAGE | UNIFORM, _) => {
                if d.set.take().is_none() || d.binding.take().is_none() {
                    return false;
                }
                d.non_readable = false;
            }
            Kind::VectorConstant(_) => d.workgroup_size = false,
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
        (71, [2]) if !d.block && !d.buffer_block => d.block = true,
        (71, [3]) if !d.block && !d.buffer_block => d.buffer_block = true,
        (71, [6, 4]) if !d.array_stride => d.array_stride = true,
        (71, [11, 28]) if !d.global_id => d.global_id = true,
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

// Execution modes precede decorations and constant declarations. Keep
// LocalSizeId references unresolved until the entire module is typed and
// specialization values have replaced the original OpSpecConstant words.
enum GroupSize {
    Literal([u32; 3]),
    Ids([u32; 3]),
}

impl GroupSize {
    fn resolve(&self, ids: &[Id<'_>]) -> Option<[u32; 3]> {
        let shape = match *self {
            Self::Literal(literal) => literal,
            Self::Ids(operands) => {
                let mut shape = [0; 3];
                for (dst, operand) in shape.iter_mut().zip(operands) {
                    let Kind::Constant { ty, word, .. } = id(ids, operand)? else {
                        return None;
                    };
                    // SPIR-V consumes the scalar as unsigned, independent
                    // of the signedness of its OpTypeInt declaration.
                    if !matches!(id(ids, ty)?, Kind::Scalar(Type::U32) | Kind::SignedIndex) {
                        return None;
                    }
                    *dst = word;
                }
                shape
            }
        };
        matches!(shape, [1..=64, 1, 1]).then_some(shape)
    }
}

struct Parser<'a> {
    ids: Vec<Id<'a>>,
    nodes: Vec<Expr>,
    phase: Phase,
    entry_id: u32,
    interfaces: &'a [u32],
    // SSBO, push block and GlobalInvocationId input, respectively.
    variables: [Option<u32>; 3],
    version: u32,
    local_size: GroupSize,
    indexed: bool,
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
            (LocalSize, 16, [n, 17, x @ 1..=64, 1, 1]) if *n == self.entry_id => {
                self.local_size = GroupSize::Literal([*x, 1, 1]);
                self.phase = Decorations;
            }
            (LocalSize, 331, [n, 38, x, y, z])
                if self.version >= 0x10200 && *n == self.entry_id =>
            {
                self.local_size = GroupSize::Ids([*x, *y, *z]);
                self.phase = Decorations;
            }
            (Decorations, 71 | 72, _) => decorate(&mut self.ids, op, args)?,
            (Decorations | Declarations, 19..=59, _) => {
                self.phase = Declarations;
                self.declare(op, args, specs)?;
            }
            (Phase::Label, 248, [n]) => {
                define(&mut self.ids, *n, Kind::Label)?;
                self.phase = Body;
            }
            (Body, 65 | 66, [ptr, n, base, indices @ ..]) => {
                let access = self.access(*ptr, *base, indices)?;
                define(&mut self.ids, *n, access)?;
            }
            (Body, 61, [ty, n, ptr]) => {
                let kind = match id(&self.ids, *ptr)? {
                    PushField(field, offset) if field == *ty => {
                        let Scalar(t) = id(&self.ids, field)? else {
                            return None;
                        };
                        let node = self.push(Expr::Input(t, offset))?;
                        Value { ty: field, node }
                    }
                    GlobalXPointer(field) if field == *ty => {
                        let node = self.push(Expr::GlobalInvocationX)?;
                        Value { ty: field, node }
                    }
                    Variable(INPUT, vector) if vector == *ty => {
                        let Vector3(element) = id(&self.ids, vector)? else {
                            return None;
                        };
                        InvocationVector(element)
                    }
                    _ => return None,
                };
                define(&mut self.ids, *n, kind)?;
            }
            (Body, 81, [ty, n, vector, 0]) if id(&self.ids, *vector)? == InvocationVector(*ty) => {
                let node = self.push(Expr::GlobalInvocationX)?;
                define(&mut self.ids, *n, Value { ty: *ty, node })?;
            }
            (Body, 83, [ty, n, source]) => {
                let node = node(&self.ids, *source, *ty)?;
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
                let OutputPointer(ty) = id(&self.ids, *p)? else {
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

    fn member_index(&self, index: u32) -> Option<usize> {
        let Kind::Constant {
            ty,
            word,
            spec: false,
            ..
        } = id(&self.ids, index)?
        else {
            return None;
        };
        matches!(
            id(&self.ids, ty)?,
            Kind::SignedIndex | Kind::Scalar(Type::U32)
        )
        .then_some(word as usize)
    }

    fn global_x(&self, index: u32) -> Option<()> {
        let Kind::Value { ty, node } = id(&self.ids, index)? else {
            return None;
        };
        // The submitter bounds exactly groups_x * local_size_x words.
        // Arithmetic on the index, even an apparent identity, is outside
        // that proof. A typed OpCopyObject retains the original SSA node.
        (id(&self.ids, ty)? == Kind::Scalar(Type::U32)
            && self.nodes.get(node) == Some(&Expr::GlobalInvocationX))
        .then_some(())
    }

    fn access(&self, ptr: u32, base: u32, indices: &[u32]) -> Option<Kind<'a>> {
        use Kind::*;
        let (class, pointee, access) = match (id(&self.ids, base)?, indices) {
            (Variable(INPUT, vector), [index]) if self.member_index(*index)? == 0 => {
                let Vector3(t) = id(&self.ids, vector)? else {
                    return None;
                };
                (INPUT, t, GlobalXPointer(t))
            }
            (Variable(PUSH, block), [index]) => {
                let Struct(fields) = id(&self.ids, block)? else {
                    return None;
                };
                let i = self.member_index(*index)?;
                let field = *fields.get(i)?;
                (PUSH, field, PushField(field, i as u8))
            }
            (Variable(class @ (UNIFORM | STORAGE), block), [member, tail @ ..])
                if self.member_index(*member)? == 0 =>
            {
                let Struct([field]) = id(&self.ids, block)? else {
                    return None;
                };
                match (id(&self.ids, *field)?, tail) {
                    (Scalar(_), []) => (class, *field, OutputPointer(*field)),
                    (RuntimeArray(t), []) => (class, *field, ArrayPointer(class, t)),
                    (RuntimeArray(t), [index]) => {
                        self.global_x(*index)?;
                        (class, t, OutputPointer(t))
                    }
                    _ => return None,
                }
            }
            (ArrayPointer(class, t), [index]) => {
                self.global_x(*index)?;
                (class, t, OutputPointer(t))
            }
            _ => return None,
        };
        (id(&self.ids, ptr)? == Pointer(class, pointee)).then_some(access)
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
            (29, [n, t]) if matches!(id(table, *t)?, Scalar(_)) => (*n, RuntimeArray(*t)),
            (30, [n, field]) if matches!(id(table, *field)?, RuntimeArray(_)) => {
                (*n, Struct(&args[1..]))
            }
            (30, [n, fields @ ..])
                if !fields.is_empty()
                    && fields.len() <= 62
                    && fields
                        .iter()
                        .all(|&f| matches!(id(table, f), Some(Scalar(_)))) =>
            {
                (*n, Struct(fields))
            }
            (32, [n, class, p]) => {
                let ty = id(table, *p)?;
                let valid = match *class {
                    INPUT => matches!(ty, Vector3(_) | Scalar(Type::U32)),
                    PUSH => matches!(ty, Struct(_) | Scalar(_)),
                    STORAGE | UNIFORM
                        if (*class == STORAGE && self.version >= 0x10300)
                            || (*class == UNIFORM && self.version <= 0x10300) =>
                    {
                        matches!(ty, Struct(_) | Scalar(_) | RuntimeArray(_))
                    }
                    _ => false,
                };
                if !valid {
                    return None;
                }
                (*n, Pointer(*class, *p))
            }
            (33, [n, t]) if id(table, *t)? == Void => (*n, FunctionType),
            (43 | 50, [ty, n, default]) => {
                let spec = op == 50;
                let mut word = *default;
                if spec
                    && let Some(key) = table.get(*n as usize)?.decorations.spec_id
                    && let Some((_, value)) = specs.iter().find(|(k, _)| *k == key)
                {
                    word = *value;
                }
                let value = match id(table, *ty)? {
                    SignedIndex => None,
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
            (44 | 51, [ty, n, x, y, z]) => {
                let Vector3(t) = id(table, *ty)? else {
                    return None;
                };
                let mut shape = [0; 3];
                for (dst, &v) in shape.iter_mut().zip([x, y, z]) {
                    let Constant {
                        ty: et, word, spec, ..
                    } = id(table, v)?
                    else {
                        return None;
                    };
                    if et != t || (op == 44 && spec) {
                        return None;
                    }
                    *dst = word;
                }
                (*n, VectorConstant(shape))
            }
            (59, [ptr, n, class]) => {
                let Pointer(c, block) = id(table, *ptr)? else {
                    return None;
                };
                if c != *class {
                    return None;
                }
                let decorations = table.get(block as usize)?.decorations;
                let slot = match (c, id(table, block)?) {
                    (INPUT, Vector3(_)) => 2,
                    (STORAGE | UNIFORM, Struct([field]))
                        if (c == STORAGE && decorations.block)
                            || (c == UNIFORM && decorations.buffer_block) =>
                    {
                        self.indexed = matches!(id(table, *field)?, RuntimeArray(_));
                        0
                    }
                    (PUSH, Struct(fields))
                        if decorations.block
                            && decorations.unreadable_members == 0
                            && fields
                                .iter()
                                .all(|&f| matches!(id(table, f), Some(Scalar(_)))) =>
                    {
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
        version @ (0x10000 | 0x10100 | 0x10200 | 0x10300 | 0x10400 | 0x10500 | 0x10600),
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
        variables: [None; 3],
        version,
        local_size: GroupSize::Literal([1; 3]),
        indexed: false,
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
    // SPIR-V 1.0–1.3 lists only Input/Output storage classes.
    // From 1.4 onward also require the storage and push variables.
    let expected = if version < 0x10400 {
        &vars[2..]
    } else {
        &vars[..]
    };
    if interfaces.len() != expected.iter().flatten().count()
        || !expected.iter().flatten().all(|n| interfaces.contains(n))
    {
        return Err(Entry);
    }
    let local_size = parser.local_size.resolve(&parser.ids).ok_or(Layout)?;
    // Require consistent effective dimensions when old glslang output
    // also contains a WorkgroupSize composite. The same shape bounds all
    // indexed writes and programs the job descriptor.
    if parser.indexed != vars[2].is_some()
        || (!parser.indexed && local_size != [1; 3])
        || parser.ids.iter().any(|id| {
            id.decorations.workgroup_size
                && matches!(id.kind, Kind::VectorConstant(words) if words != local_size)
        })
        || parser
            .ids
            .iter()
            .filter(|id| id.decorations.workgroup_size)
            .count()
            > 1
        || !parser.ids.iter().all(Id::accepts_decorations)
    {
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
    let lower = if parser.indexed {
        compile_indexed
    } else {
        compile
    };
    Ok(Module {
        kernel: lower(&parser.nodes, parser.output.ok_or(Entry)?).map_err(Lowering)?,
        set: d.set.ok_or(Layout)?,
        binding: d.binding.ok_or(Layout)?,
        local_size,
        push_bytes: parser.push_bytes,
    })
}
