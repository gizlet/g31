//! Vulkan compute frontend for Logical GLSL450 and Vulkan SPIR-V 1.0–1.6.
//! One straight-line GLCompute entry stores either a single scalar or
//! one 32-bit word per invocation at the exact global X index.
//! Unknown features, extra entry points and side effects are rejected.
//! Opcode numbers follow Khronos' SPIR-V and GLSL.std.450 grammars.
use crate::{Error, Expr, MAX_NODES, ScalarKernel, Type, compile, compile_indexed, reserve};
use std::fmt;
mod annotations;
pub mod atomic;
mod layout;
mod scalar;
pub mod scatter;
pub(crate) mod structured;
pub mod vector;
use annotations::Offsets;
use layout::Layout as BlockLayout;

pub(crate) const MAX_WORDS: usize = MAX_NODES * 8;
const INPUT: u32 = 1;
const UNIFORM: u32 = 2;
const PUSH: u32 = 9;
const STORAGE: u32 = 12;
const FUNCTION: u32 = 7;

/// Capability and extension prefix shared by ordinary compute and graphics
/// programs. Scoped memory operations still require dedicated lowering.
#[derive(Default)]
pub(crate) struct LogicalModel {
    shader: bool,
    vulkan: bool,
    device_scope: bool,
    extension: bool,
}

impl LogicalModel {
    pub(crate) fn declare(&mut self, op: u16, args: &[u32]) -> Option<()> {
        match (op, args) {
            (17, [capability]) if !self.extension => match capability {
                1 => self.shader = true,
                5345 => self.vulkan = true,
                5346 => self.device_scope = true,
                _ => return None,
            },
            (10, name) if string_prefix(name, "SPV_KHR_vulkan_memory_model") == Some(&[]) => {
                self.extension = true;
            }
            _ => return None,
        }
        Some(())
    }

    pub(crate) fn accepts(&self, version: u32, model: u32) -> bool {
        // The KHR extension requires SPIR-V 1.3 and was incorporated
        // into 1.5. VulkanMemoryModel and the Vulkan model imply each
        // other. The ICD additionally checks the logical device features.
        if !self.shader || self.extension && version < 0x10300 {
            return false;
        }
        match model {
            1 => !self.vulkan && !self.device_scope,
            3 => self.vulkan && (version >= 0x10500 || self.extension),
            _ => false,
        }
    }
}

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

/// One scalar read in a uniform buffer or inline uniform block. Offset is
/// measured in bytes relative to the start of that descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UniformWord {
    pub set: u32,
    pub binding: u32,
    pub offset: u32,
}

/// Declared span of one fixed Uniform Block, including unused members
/// and internal gaps up to the last data byte. Final padding is excluded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UniformBlock {
    pub set: u32,
    pub binding: u32,
    pub bytes: u32,
}

#[derive(Debug)]
pub struct Module<K = ScalarKernel> {
    pub kernel: K,
    pub set: u32,
    pub binding: u32,
    /// Reflected local workgroup shape in X/Y/Z order.
    pub local_size: [u32; 3],
    /// Complete declared push block, including trailing unused words.
    pub push_bytes: u32,
    /// Additional packed words following the full declared push range.
    pub uniforms: Vec<UniformWord>,
    /// One entry per declared Uniform variable, in SPIR-V ID order.
    /// The caller applies device and descriptor-type limits separately.
    pub uniform_blocks: Vec<UniformBlock>,
    /// True if any declared uniform block requires uniformBufferStandardLayout.
    pub standard_layout: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind<'a> {
    Unused,
    Import,
    Void,
    FunctionType,
    Function,
    Label,
    Scalar(Type),
    Vector(u32, u32),
    Array(u32, u32, BlockLayout),
    RuntimeArray(u32),
    // The sole runtime array of a storage descriptor has no fixed size.
    Struct(&'a [u32], Option<BlockLayout>),
    Pointer(u32, u32),
    Variable(u32, u32),
    Constant {
        ty: u32,
        word: u32,
        node: usize,
        spec: bool,
    },
    VectorConstant([u32; 3]),
    PushField(u32, u8),
    UniformBlock(u32),
    UniformField(u32, UniformWord),
    Local(u32, Option<usize>),
    GlobalXPointer(u32),
    InvocationVector(u32),
    ArrayPointer(u32, u32),
    OutputPointer(u32),
    Counter(u32),
    Ticket(u32),
    OldValue(u32),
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
    array_stride: Option<u32>,
    non_readable: bool,
    spec_id: Option<u32>,
    set: Option<u32>,
    binding: Option<u32>,
    workgroup_size: bool,
    members: usize,
    unreadable_member: bool,
    named: bool,
    named_members: usize,
}

#[derive(Debug, Clone, Copy)]
struct Id<'a> {
    kind: Kind<'a>,
    decorations: Decorations,
}

impl Id<'_> {
    fn accepts_decorations(&self) -> bool {
        let mut d = self.decorations;
        if d.named && self.kind == Kind::Unused {
            return false;
        }
        d.named = false;
        match self.kind {
            Kind::Struct(fields, layout) => {
                if !d.block && !d.buffer_block && (d.unreadable_member || layout.is_none())
                    || d.members != fields.len()
                    || d.named_members > fields.len()
                {
                    return false;
                }
                d.block = false;
                d.buffer_block = false;
                d.members = 0;
                d.named_members = 0;
                d.unreadable_member = false;
            }
            Kind::Variable(INPUT, _) if d.global_id => d.global_id = false,
            Kind::Variable(INPUT, _) => return false,
            Kind::RuntimeArray(_) if d.array_stride == Some(4) => d.array_stride = None,
            Kind::RuntimeArray(_) => return false,
            Kind::Array(..) => d.array_stride = None,
            Kind::Variable(STORAGE | UNIFORM, _) | Kind::UniformBlock(_) => {
                if d.set.take().is_none() || d.binding.take().is_none() {
                    return false;
                }
                if matches!(self.kind, Kind::UniformBlock(_)) && d.non_readable {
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

fn value(ids: &[Id<'_>], n: u32) -> Option<(u32, usize)> {
    match id(ids, n)? {
        Kind::Value { ty, node } | Kind::Constant { ty, node, .. } => Some((ty, node)),
        _ => None,
    }
}

fn node(ids: &[Id<'_>], n: u32, ty: u32) -> Option<usize> {
    let (actual, node) = value(ids, n)?;
    (ty == actual).then_some(node)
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

fn decorate(ids: &mut [Id<'_>], offsets: &mut Offsets, op: u16, args: &[u32]) -> Option<()> {
    let (&target, payload) = args.split_first()?;
    if target == 0 {
        return None;
    }
    let d = &mut ids.get_mut(target as usize)?.decorations;
    match (op, payload) {
        (71, [1, n]) if d.spec_id.is_none() => d.spec_id = Some(*n),
        (71, [2]) if !d.block && !d.buffer_block => d.block = true,
        (71, [3]) if !d.block && !d.buffer_block => d.buffer_block = true,
        (71, [6, stride])
            if d.array_stride.is_none() && *stride > 0 && stride.is_multiple_of(4) =>
        {
            d.array_stride = Some(*stride)
        }
        (71, [11, 28]) if !d.global_id => d.global_id = true,
        (71, [11, 25]) if !d.workgroup_size => d.workgroup_size = true,
        (71, [25]) if !d.non_readable => d.non_readable = true,
        (71, [33, n]) if d.binding.is_none() => d.binding = Some(*n),
        (71, [34, n]) if d.set.is_none() => d.set = Some(*n),
        (72, [member, 35, offset]) => {
            offsets.add(target, *member, *offset)?;
            d.members += 1;
        }
        (72, [0, 25]) if !d.unreadable_member => d.unreadable_member = true,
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
    Debug,
    Decorations,
    Declarations,
    Label,
    Locals,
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
                    if !matches!(id(ids, ty)?, Kind::Scalar(Type::U32 | Type::I32)) {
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

enum Effect {
    Store(Option<usize>),
    Atomic(Option<atomic::Kernel>),
}

struct Parser<'a> {
    ids: Vec<Id<'a>>,
    model: LogicalModel,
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
    offsets: Offsets,
    standard_layout: bool,
    uniforms: Vec<UniformWord>,
    effect: Effect,
}

impl<'a> Parser<'a> {
    fn uniform_slot(&mut self, word: UniformWord) -> Option<u8> {
        let base = self.push_bytes as usize / 4;
        let index = if let Some(i) = self.uniforms.iter().position(|&entry| entry == word) {
            i
        } else {
            let i = self.uniforms.len();
            if base + i >= usize::from(crate::isa::MAX_INPUT_WORDS) {
                return None;
            }
            self.uniforms.try_reserve(1).ok()?;
            self.uniforms.push(word);
            i
        };
        u8::try_from(base + index).ok()
    }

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
            (Capability, 17 | 10, _) => self.model.declare(op, args)?,
            (Capability | Imports, 11, [n, name @ ..])
                if string_prefix(name, "GLSL.std.450") == Some(&[][..]) =>
            {
                self.phase = Imports;
                define(&mut self.ids, *n, Import)?
            }
            (Capability | Imports, 14, [0, model])
                if self.model.accepts(self.version, *model)
                    && (*model == 1 || matches!(self.effect, Effect::Store(_))) =>
            {
                self.phase = Entry
            }
            (Entry, 15, [5, n, name @ ..]) => {
                self.entry_id = *n;
                self.interfaces = string_prefix(name, entry)?;
                self.phase = LocalSize;
            }
            (LocalSize, 16, [n, 17, x @ 1..=64, 1, 1]) if *n == self.entry_id => {
                self.local_size = GroupSize::Literal([*x, 1, 1]);
                self.phase = Phase::Debug;
            }
            (LocalSize, 331, [n, 38, x, y, z])
                if self.version >= 0x10200 && *n == self.entry_id =>
            {
                self.local_size = GroupSize::Ids([*x, *y, *z]);
                self.phase = Phase::Debug;
            }
            (Phase::Debug, 3..=6 | 330, _) => annotations::debug(&mut self.ids, op, args)?,
            (Phase::Debug | Decorations, 71 | 72, _) => {
                self.phase = Decorations;
                decorate(&mut self.ids, &mut self.offsets, op, args)?
            }
            (Phase::Debug | Decorations, 19..=59, _) => {
                self.offsets.finish()?;
                self.phase = Declarations;
                self.declare(op, args, specs)?;
            }
            (Declarations, 19..=59, _) => self.declare(op, args, specs)?,
            (Phase::Label, 248, [n]) => {
                define(&mut self.ids, *n, Kind::Label)?;
                self.phase = Phase::Locals;
            }
            (Phase::Locals, 59, [ptr, n, FUNCTION]) => {
                let Pointer(FUNCTION, ty) = id(&self.ids, *ptr)? else {
                    return None;
                };
                define(&mut self.ids, *n, Local(ty, None))?;
            }
            (Phase::Locals, _, _) => {
                self.phase = Body;
                return self.parse(op, args, entry, specs);
            }
            (Body, 65 | 66, [ptr, n, base, indices @ ..]) => {
                let access = self.access(*ptr, *base, indices)?;
                define(&mut self.ids, *n, access)?;
            }
            (Body, 61, [ty, n, ptr]) => {
                let kind = match id(&self.ids, *ptr)? {
                    Local(t, Some(node)) if t == *ty => Value { ty: t, node },
                    UniformField(t, word) if t == *ty => {
                        let Scalar(ty) = id(&self.ids, t)? else {
                            return None;
                        };
                        let slot = self.uniform_slot(word)?;
                        let node = self.push(Expr::Input(ty, slot.into()))?;
                        Value { ty: t, node }
                    }
                    PushField(field, offset) if field == *ty => {
                        let Scalar(t) = id(&self.ids, field)? else {
                            return None;
                        };
                        let node = self.push(Expr::Input(t, offset.into()))?;
                        Value { ty: field, node }
                    }
                    GlobalXPointer(field) if field == *ty => {
                        let node = self.push(Expr::GlobalInvocationX)?;
                        Value { ty: field, node }
                    }
                    Variable(INPUT, vector) if vector == *ty => {
                        let Vector(element, 3) = id(&self.ids, vector)? else {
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
            (Body, 229 | 230 | 234 | 236..=242, _) => self.atomic(op, args)?,
            (Body, 83, [ty, n, source]) if id(&self.ids, *source)? == OldValue(*ty) => {
                define(&mut self.ids, *n, OldValue(*ty))?;
            }
            (Body, 83, [ty, n, source]) => {
                let node = node(&self.ids, *source, *ty)?;
                define(&mut self.ids, *n, Value { ty: *ty, node })?;
            }
            (Body, 124 | 126 | 128..=133, [ty, n, operands @ ..]) => {
                let node = self.scalar(op, *ty, operands)?;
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
            (Body, 62, [p, v]) => match id(&self.ids, *p)? {
                Local(ty, _) => {
                    self.ids[*p as usize].kind = Local(ty, Some(node(&self.ids, *v, ty)?));
                }
                OutputPointer(ty) => {
                    let Effect::Store(ref mut output) = self.effect else {
                        return None;
                    };
                    *output = Some(node(&self.ids, *v, ty)?);
                    self.phase = Return;
                }
                Ticket(ty) if id(&self.ids, *v)? == OldValue(ty) => {
                    let Effect::Atomic(Some(ref mut k)) = self.effect else {
                        return None;
                    };
                    k.return_values = true;
                    self.phase = Return;
                }
                _ => return None,
            },
            (Body, 253, []) if matches!(self.effect, Effect::Atomic(Some(_))) => self.phase = End,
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
        matches!(id(&self.ids, ty)?, Kind::Scalar(Type::U32 | Type::I32)).then_some(word as usize)
    }

    fn global_x(&self, index: u32) -> Option<()> {
        let Kind::Value { ty, mut node } = id(&self.ids, index)? else {
            return None;
        };
        // The admitted X range (65535 * 64 lanes) fits both types.
        // Copies and 32-bit integer bitcasts preserve the exact index.
        // Reject arithmetic before folding, including x + 0.
        if !matches!(id(&self.ids, ty)?, Kind::Scalar(Type::I32 | Type::U32)) {
            return None;
        }
        while let Expr::ToSigned(i) | Expr::ToUnsigned(i) = *self.nodes.get(node)? {
            node = i;
        }
        (self.nodes[node] == Expr::GlobalInvocationX).then_some(())
    }

    fn uniform_access(
        &self,
        mut ty: u32,
        mut word: UniformWord,
        indices: &[u32],
    ) -> Option<(u32, u32, Kind<'a>)> {
        for &index in indices {
            let n = self.member_index(index)? as u32;
            let (field, delta) = match id(&self.ids, ty)? {
                Kind::Struct(fields, Some(_)) => {
                    (*fields.get(n as usize)?, self.offsets.get(ty, n as usize)?)
                }
                Kind::Array(t, len, _) if n < len => {
                    let stride = self.ids.get(ty as usize)?.decorations.array_stride?;
                    (t, stride.checked_mul(n)?)
                }
                Kind::Vector(t, width) if n < width => (t, 4 * n),
                _ => return None,
            };
            word.offset = word.offset.checked_add(delta)?;
            ty = field;
        }
        Some((UNIFORM, ty, Kind::UniformField(ty, word)))
    }

    fn access(&self, ptr: u32, base: u32, indices: &[u32]) -> Option<Kind<'a>> {
        use Kind::*;
        let (class, pointee, access) = match (id(&self.ids, base)?, indices) {
            (Variable(INPUT, vector), [index]) if self.member_index(*index)? == 0 => {
                let Vector(t, 3) = id(&self.ids, vector)? else {
                    return None;
                };
                (INPUT, t, GlobalXPointer(t))
            }
            (Variable(PUSH, block), [index]) => {
                let Struct(fields, _) = id(&self.ids, block)? else {
                    return None;
                };
                let i = self.member_index(*index)?;
                let field = *fields.get(i)?;
                let word = u8::try_from(self.offsets.get(block, i)? / 4).ok()?;
                (PUSH, field, PushField(field, word))
            }
            (UniformBlock(block), [_, ..]) => {
                let d = self.ids.get(base as usize)?.decorations;
                let word = UniformWord {
                    set: d.set?,
                    binding: d.binding?,
                    offset: 0,
                };
                self.uniform_access(block, word, indices)?
            }
            (UniformField(field, word), [_, ..]) => self.uniform_access(field, word, indices)?,
            (Variable(class @ (UNIFORM | STORAGE), block), [member, tail @ ..])
                if self.member_index(*member)? == 0 =>
            {
                let Struct([field], _) = id(&self.ids, block)? else {
                    return None;
                };
                match (id(&self.ids, *field)?, tail) {
                    (Scalar(_), []) => (class, *field, OutputPointer(*field)),
                    (RuntimeArray(t), []) => (class, *field, ArrayPointer(class, t)),
                    (RuntimeArray(t), [index]) => (class, t, self.destination(t, *index)?),
                    _ => return None,
                }
            }
            (ArrayPointer(class, t), [index]) => (class, t, self.destination(t, *index)?),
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
            (21, [n, 32, 1]) => (*n, Scalar(Type::I32)),
            (22, [n, 32]) => (*n, Scalar(Type::F32)),
            (23, [n, t, width @ 2..=4]) if matches!(id(table, *t)?, Scalar(_)) => {
                (*n, Vector(*t, *width))
            }
            (28, [n, t, length]) => {
                let len = self.member_index(*length)? as u32;
                let stride = table.get(*n as usize)?.decorations.array_stride?;
                let layout = BlockLayout::array(table, *t, len, stride)?;
                (*n, Array(*t, len, layout))
            }
            (29, [n, t]) if matches!(id(table, *t)?, Scalar(_)) => (*n, RuntimeArray(*t)),
            (30, [n, field]) if matches!(id(table, *field)?, RuntimeArray(_)) => {
                (*n, Struct(&args[1..], None))
            }
            (30, [n, fields @ ..]) if (1..=MAX_NODES).contains(&fields.len()) => {
                let layout = BlockLayout::record(table, &self.offsets, *n, fields)?;
                (*n, Struct(fields, Some(layout)))
            }
            (32, [n, class, p]) => {
                let ty = id(table, *p)?;
                let valid = match *class {
                    INPUT => match ty {
                        Vector(t, 3) => id(table, t)? == Scalar(Type::U32),
                        Scalar(Type::U32) => true,
                        _ => false,
                    },
                    FUNCTION => matches!(ty, Scalar(_)),
                    PUSH => matches!(ty, Struct(..) | Scalar(_)),
                    UNIFORM => {
                        matches!(ty, Struct(..) | Scalar(_) | Array(..) | Vector(..))
                            || (self.version <= 0x10300 && matches!(ty, RuntimeArray(_)))
                    }
                    STORAGE if self.version >= 0x10300 => {
                        matches!(ty, Struct(..) | Scalar(_) | RuntimeArray(_))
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
                let Scalar(t) = id(table, *ty)? else {
                    return None;
                };
                let value = self.push(Expr::Literal(t, word))?;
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
                let Vector(t, 3) = id(table, *ty)? else {
                    return None;
                };
                if id(table, t)? != Scalar(Type::U32) {
                    return None;
                }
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
                    (INPUT, Vector(_, 3)) => 2,
                    (STORAGE | UNIFORM, Struct([field], _))
                        if (c == STORAGE && decorations.block)
                            || (c == UNIFORM
                                && self.version <= 0x10300
                                && decorations.buffer_block) =>
                    {
                        if self.offsets.get(block, 0)? != 0
                            || !matches!(id(table, *field)?, Scalar(_) | RuntimeArray(_))
                        {
                            return None;
                        }
                        if matches!(self.effect, Effect::Atomic(_))
                            && (decorations.unreadable_member
                                || table.get(*n as usize)?.decorations.non_readable)
                        {
                            return None;
                        }
                        self.indexed = matches!(id(table, *field)?, RuntimeArray(_));
                        0
                    }
                    (UNIFORM, Struct(_, Some(layout)))
                        if decorations.block && !decorations.unreadable_member =>
                    {
                        if matches!(self.effect, Effect::Atomic(_)) {
                            return None;
                        }
                        self.standard_layout |= layout.requires_standard()?;
                        return define(&mut self.ids, *n, UniformBlock(block));
                    }
                    (PUSH, Struct(fields, _))
                        if decorations.block
                            && !decorations.unreadable_member
                            && fields.len() <= usize::from(crate::isa::MAX_INPUT_WORDS)
                            && fields
                                .iter()
                                .all(|&f| matches!(id(table, f), Some(Scalar(_)))) =>
                    {
                        for i in 0..fields.len() {
                            let offset = self.offsets.get(block, i)?;
                            if offset / 4 >= u32::from(crate::isa::MAX_INPUT_WORDS)
                                || (matches!(self.effect, Effect::Store(_))
                                    && offset != 4 * i as u32)
                            {
                                return None;
                            }
                            self.push_bytes = self.push_bytes.max(offset + 4);
                        }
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
        // Logical modules cannot duplicate a scalar type declaration.
        // There are only three supported scalar types, so this scan
        // runs at most four times before a malformed module is rejected.
        if matches!(kind, Scalar(_)) && self.ids.iter().any(|slot| slot.kind == kind) {
            return None;
        }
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
    parse_module(bytes, entry, specs, Effect::Store(None), |parser| {
        let Effect::Store(Some(output)) = parser.effect else {
            return Err(FrontendError::Entry);
        };
        let lower = if parser.indexed {
            compile_indexed
        } else {
            compile
        };
        lower(&parser.nodes, output).map_err(FrontendError::Lowering)
    })
}

fn parse_module<K>(
    bytes: &[u8],
    entry: &str,
    specs: &[(u32, u32)],
    effect: Effect,
    lower: impl FnOnce(&Parser<'_>) -> Result<K, FrontendError>,
) -> Result<Module<K>, FrontendError> {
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
        model: LogicalModel::default(),
        nodes: reserve(MAX_NODES).map_err(Lowering)?,
        phase: Phase::Capability,
        interfaces: &[],
        entry_id: 0,
        variables: [None; 3],
        version,
        local_size: GroupSize::Literal([1; 3]),
        indexed: false,
        push_bytes: 0,
        uniforms: Vec::new(),
        offsets: Offsets::default(),
        standard_layout: false,
        effect,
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
    // From 1.4 onward include storage, push and uniform blocks.
    let ssbo = vars[0].ok_or(Layout)? as usize;
    let d = parser.ids[ssbo].decorations;
    let mut blocks = 0;
    let mut uniform_blocks = Vec::new();
    for (i, slot) in parser.ids.iter().enumerate() {
        if let Kind::UniformBlock(ty) = slot.kind {
            let u = slot.decorations;
            if (u.set, u.binding) == (d.set, d.binding) {
                return Err(Layout);
            }
            if version >= 0x10400 {
                if !interfaces.contains(&(i as u32)) {
                    return Err(Entry);
                }
                blocks += 1;
            }
            let Some(Kind::Struct(_, Some(layout))) = id(&parser.ids, ty) else {
                return Err(Layout);
            };
            uniform_blocks.try_reserve(1).map_err(|_| ResourceLimit)?;
            uniform_blocks.push(UniformBlock {
                set: u.set.ok_or(Layout)?,
                binding: u.binding.ok_or(Layout)?,
                bytes: layout.occupied,
            });
        }
    }
    let expected = if version < 0x10400 {
        &vars[2..]
    } else {
        &vars[..]
    };
    if interfaces.len() != expected.iter().flatten().count() + blocks
        || !expected.iter().flatten().all(|n| interfaces.contains(n))
    {
        return Err(Entry);
    }
    let local_size = parser.local_size.resolve(&parser.ids).ok_or(Layout)?;
    // Require consistent effective dimensions when old glslang output
    // also contains a WorkgroupSize composite. The same shape bounds all
    // indexed writes and programs the job descriptor.
    let invalid_grid = match parser.effect {
        Effect::Store(_) => {
            parser.indexed != vars[2].is_some() || (!parser.indexed && local_size != [1; 3])
        }
        Effect::Atomic(Some(k)) => !parser.indexed || (k.return_values && vars[2].is_none()),
        Effect::Atomic(None) => true,
    };
    if invalid_grid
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
    let kernel = lower(&parser)?;
    Ok(Module {
        uniforms: parser.uniforms,
        uniform_blocks,
        standard_layout: parser.standard_layout,
        kernel,
        set: d.set.ok_or(Layout)?,
        binding: d.binding.ok_or(Layout)?,
        local_size,
        push_bytes: parser.push_bytes,
    })
}
