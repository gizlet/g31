//! Validate the fixed Workgroup exchange before selecting its v7 program.
//! Each local lane owns a single zero-initialized uint. A peer is the lane
//! at local_size_x - 1 - local_x, which can belong to another subgroup.
pub use crate::spirv::FrontendError as Error;
use crate::spirv::structured::{self, Def, FUNCTION, INPUT, Model, PUSH, STORAGE, Type, WORKGROUP};
pub use g31_bifrost::workgroup::Program;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Module {
    pub set: u32,
    pub binding: u32,
    pub local_x: u32,
    pub maintenance4: bool,
    pub program: Program,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Value {
    GlobalId,
    LocalId,
    GlobalX,
    LocalX,
    Peer,
    Bias,
    Payload,
    Initial,
    Published,
    Row,
}

impl Value {
    fn x(self) -> Option<Self> {
        match self {
            Self::GlobalId => Some(Self::GlobalX),
            Self::LocalId => Some(Self::LocalX),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Place {
    GlobalX,
    LocalX,
    FunctionX(u32),
    Bias,
    Owned,
    Peer,
    Output,
}
type Parser<'a> = structured::Parser<'a, Value, Place>;

// Only a single, uniform path reaches each barrier. Distinguish the two
// reads even when glslang reuses one AccessChain across the barriers.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Zeroed,
    ReadInitial,
    CanPublish,
    Wrote,
    CanReadPeer,
    ReadPeer,
    Stored,
}

impl Parser<'_> {
    fn interface(&self, local: u32) -> Option<(u32, u32)> {
        self.input?;
        self.local_input?;
        let Def::Global(wls) = self.def(self.shared?)? else {
            return None;
        };
        let Type::Fixed(t, n) = self.ty(self.pointer(wls, WORKGROUP)?)? else {
            return None;
        };
        if n != local || self.ty(t)? != Type::Uint {
            return None;
        }
        let Def::Global(push) = self.def(self.push?)? else {
            return None;
        };
        let [bias] = self.block(self.pointer(push, PUSH)?, &[0], 0, 0)? else {
            return None;
        };
        if *bias != t {
            return None;
        }
        let output = self.storage?;
        let Def::Global(ptr) = self.def(output)? else {
            return None;
        };
        let [array] = self.block(self.pointer(ptr, STORAGE)?, &[0], 0, 1)? else {
            return None;
        };
        let Type::Array(row) = self.ty(*array)? else {
            return None;
        };
        if self.stride(*array)? != 8 || self.ty(row)? != Type::Packed(t, 2) {
            return None;
        }
        self.descriptor(output)
    }

    fn uint(&self, id: u32) -> Option<Value> {
        let Def::Value(ty, v) = self.def(id)? else {
            return None;
        };
        (self.ty(ty)? == Type::Uint).then_some(v)
    }

    fn access(&self, ptr: u32, base: u32, indices: &[u32]) -> Option<Place> {
        let root = match self.def(base)? {
            Def::Global(root) => root,
            Def::Local(root, _) => {
                let [zero] = indices else { return None };
                let t = self.pointer(ptr, FUNCTION)?;
                return (self.integer(*zero, false)? == 0
                    && self.ty(self.pointer(root, FUNCTION)?)? == Type::Vector(t))
                .then_some(Place::FunctionX(base));
            }
            _ => return None,
        };
        let Type::Pointer(class, _) = self.ty(root)? else {
            return None;
        };
        let pointee = self.ty(self.pointer(ptr, class)?)?;
        match (class, pointee, indices) {
            (INPUT, Type::Uint, [zero]) if self.integer(*zero, false)? == 0 => {
                if Some(base) == self.input {
                    Some(Place::GlobalX)
                } else if Some(base) == self.local_input {
                    Some(Place::LocalX)
                } else {
                    None
                }
            }
            (PUSH, Type::Uint, [zero])
                if Some(base) == self.push && self.integer(*zero, false)? == 0 =>
            {
                Some(Place::Bias)
            }
            (WORKGROUP, Type::Uint, [index]) if Some(base) == self.shared => {
                match self.uint(*index)? {
                    Value::LocalX => Some(Place::Owned),
                    Value::Peer => Some(Place::Peer),
                    _ => None,
                }
            }
            (STORAGE, Type::Packed(_, 2), [zero, x])
                if Some(base) == self.storage
                    && self.integer(*zero, false)? == 0
                    && self.uint(*x)? == Value::GlobalX =>
            {
                Some(Place::Output)
            }
            _ => None,
        }
    }

    fn load(&mut self, ty: u32, id: u32, from: u32, phase: &mut Phase) -> Option<()> {
        let (ptr, class, value) = match self.def(from)? {
            Def::Global(p) if self.input == Some(from) => (p, INPUT, Value::GlobalId),
            Def::Global(p) if self.local_input == Some(from) => (p, INPUT, Value::LocalId),
            Def::Local(p, Some(v)) => (p, FUNCTION, v),
            Def::Pointer(p, Place::FunctionX(base)) => {
                // OpAccessChain selects a location. The vector can be
                // reassigned before this load, so read its current value.
                let Def::Local(_, Some(v)) = self.def(base)? else {
                    return None;
                };
                (p, FUNCTION, v.x()?)
            }
            Def::Pointer(p, Place::GlobalX) => (p, INPUT, Value::GlobalX),
            Def::Pointer(p, Place::LocalX) => (p, INPUT, Value::LocalX),
            Def::Pointer(p, Place::Bias) => (p, PUSH, Value::Bias),
            Def::Pointer(p, Place::Peer) => {
                let value = match *phase {
                    Phase::Zeroed => {
                        *phase = Phase::ReadInitial;
                        Value::Initial
                    }
                    Phase::CanReadPeer => {
                        *phase = Phase::ReadPeer;
                        Value::Published
                    }
                    _ => return None,
                };
                (p, WORKGROUP, value)
            }
            _ => return None,
        };
        if self.pointer(ptr, class)? != ty {
            return None;
        }
        self.define(id, Def::Value(ty, value))
    }

    fn body(&mut self, local: u32) -> Option<Module> {
        let (set, binding) = self.interface(local)?;
        let mut phase = Phase::Zeroed;
        loop {
            let instruction = self.next()?;
            if phase == Phase::Stored {
                if instruction != (253, &[][..]) {
                    return None;
                }
                break;
            }
            match instruction {
                (65 | 66, [ptr, id, base, indices @ ..]) => {
                    let place = self.access(*ptr, *base, indices)?;
                    self.define(*id, Def::Pointer(*ptr, place))?;
                }
                (61, [ty, id, from]) => self.load(*ty, *id, *from, &mut phase)?,
                (81, [ty, id, input, 0]) => {
                    let Def::Value(vector, v) = self.def(*input)? else {
                        return None;
                    };
                    if self.ty(vector)? != Type::Vector(*ty) {
                        return None;
                    }
                    self.define(*id, Def::Value(*ty, v.x()?))?;
                }
                (62, [target, v]) => match self.def(*target)? {
                    Def::Local(ptr, _) => self.store_local(*target, ptr, *v)?,
                    Def::Pointer(_, Place::Owned)
                        if phase == Phase::CanPublish && self.uint(*v)? == Value::Payload =>
                    {
                        phase = Phase::Wrote;
                    }
                    Def::Pointer(ptr, Place::Output)
                        if phase == Phase::ReadPeer
                            && self.value(*v, self.pointer(ptr, STORAGE)?)? == Value::Row =>
                    {
                        phase = Phase::Stored;
                    }
                    _ => return None,
                },
                (130, [ty, id, last, local_id])
                    if self.ty(*ty)? == Type::Uint
                        && self.value(*local_id, *ty)? == Value::LocalX =>
                {
                    let Def::Constant { ty: t, word, .. } = self.def(*last)? else {
                        return None;
                    };
                    if t != *ty || word != local - 1 {
                        return None;
                    }
                    self.define(*id, Def::Value(*ty, Value::Peer))?;
                }
                (128, [ty, id, a, b])
                    if self.ty(*ty)? == Type::Uint
                        && matches!(
                            (self.value(*a, *ty)?, self.value(*b, *ty)?),
                            (Value::GlobalX, Value::Bias) | (Value::Bias, Value::GlobalX)
                        ) =>
                {
                    self.define(*id, Def::Value(*ty, Value::Payload))?;
                }
                (224, [exec, memory, semantics]) => {
                    // Workgroup scope on both sides and exactly
                    // AcquireRelease | WorkgroupMemory. No memory-only
                    // barrier can stand in for this control rendezvous.
                    for (id, want) in [(*exec, 2), (*memory, 2), (*semantics, 0x108)] {
                        let Def::Constant {
                            ty,
                            word,
                            special: false,
                        } = self.def(id)?
                        else {
                            return None;
                        };
                        if self.ty(ty)? != Type::Uint || word != want {
                            return None;
                        }
                    }
                    phase = match phase {
                        Phase::ReadInitial => Phase::CanPublish,
                        Phase::Wrote => Phase::CanReadPeer,
                        _ => return None,
                    }
                }
                (80, [ty, id, a, b])
                    if matches!(self.ty(*ty)?, Type::Packed(_, 2))
                        && self.uint(*a)? == Value::Initial
                        && self.uint(*b)? == Value::Published =>
                {
                    self.define(*id, Def::Value(*ty, Value::Row))?;
                }
                _ => return None,
            }
        }
        Some(Module {
            set,
            binding,
            local_x: local,
            maintenance4: self.size_id,
            program: Program::new(local).ok()?,
        })
    }
}

/// Compile a single compute entry with glslang's raw or optimized SSA.
/// The client must enable shaderZeroInitializeWorkgroupMemory. LocalSizeId
/// additionally requires maintenance4, as reported by the returned module.
pub fn compile(words: &[u32], entry: &str, specs: &[[u32; 2]]) -> Result<Module, Error> {
    Parser::compile(words, entry, specs, Model::Workgroup, Parser::body)
}
