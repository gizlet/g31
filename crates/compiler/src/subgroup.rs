//! Compute subgroup BASIC records. Each invocation writes the first five
//! uint fields of its own eight-word row. The last three are untouched.
pub use crate::spirv::FrontendError as Error;
use crate::spirv::structured::{self, Def, FUNCTION, INPUT, Model, STORAGE, Type};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Module {
    pub set: u32,
    pub binding: u32,
    pub local_x: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Value {
    Global,
    X,
    Election,
    Field(usize),
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Place {
    X,
    Field(usize),
}
type Parser<'a> = structured::Parser<'a, Value, Place>;

impl Parser<'_> {
    fn interface(&self, local_x: u32) -> Option<Module> {
        self.input?;
        let ssbo = self.storage?;
        let (set, binding) = self.descriptor(ssbo)?;
        let Def::Global(ptr) = self.def(ssbo)? else {
            return None;
        };
        let block = self.pointer(ptr, STORAGE)?;
        let [array] = self.block(block, &[0], 0, 1)? else {
            return None;
        };
        let Type::Array(record) = self.ty(*array)? else {
            return None;
        };
        let fields = self.block(record, &[0, 4, 8, 12, 16, 20, 24, 28], 0, 0)?;
        if !fields.iter().all(|&ty| self.ty(ty) == Some(Type::Uint)) {
            return None;
        }
        Some(Module {
            set,
            binding,
            local_x,
        })
    }
    fn access(&self, ptr: u32, base: u32, indices: &[u32]) -> Option<Place> {
        let Def::Global(root) = self.def(base)? else {
            return None;
        };
        let Type::Pointer(class, _) = self.ty(root)? else {
            return None;
        };
        let ty = self.pointer(ptr, class)?;
        if self.ty(ty)? != Type::Uint {
            return None;
        }
        match (class, indices) {
            (INPUT, [lane]) if self.input == Some(base) && self.integer(*lane, false)? == 0 => {
                Some(Place::X)
            }
            (STORAGE, [outer, x, member])
                if self.integer(*outer, false)? == 0 && self.value(*x, ty)? == Value::X =>
            {
                let field = self.integer(*member, false)? as usize;
                (field < 5).then_some(Place::Field(field))
            }
            _ => None,
        }
    }

    fn load(&mut self, ty: u32, id: u32, from: u32) -> Option<()> {
        let (ptr, class, v) = match self.def(from)? {
            Def::Global(p) if self.input == Some(from) => (p, INPUT, Value::Global),
            Def::Global(p) => (p, INPUT, Value::Field(self.subgroup_input(from, id)?)),
            Def::Pointer(p, Place::X) => (p, INPUT, Value::X),
            Def::Local(p, Some(v)) => (p, FUNCTION, v),
            _ => return None,
        };
        if self.pointer(ptr, class)? != ty {
            return None;
        }
        self.define(id, Def::Value(ty, v))
    }
    fn selected(&self, id: u32, ty: u32, expected: u32) -> bool {
        matches!(self.def(id),Some(Def::Constant{ty:t,word,special:false}) if ty==t && word==expected)
    }

    fn store_operands(&self, flags: &[u32]) -> bool {
        if self.vulkan_memory {
            // Require NonPrivatePointer, optionally with the verified
            // word alignment. No volatile or MakePointerAvailable access.
            matches!(flags, [0x20] | [0x22, 4])
        } else {
            flags.is_empty()
        }
    }
    fn barrier(&self, op: u16, args: &[u32]) -> Option<()> {
        // No branch, shared storage, atomics or external loads are legal
        // in this dialect. The five ordered stores target disjoint rows
        // per invocation and no lane can observe an intermediate write.
        // Under Vulkan memory semantics admit only a buffer-scoped
        // AcquireRelease memory barrier. There is no Make operation or
        // external observation to fold into the per-lane store sequence.
        let (scope, semantics) = match (op, args) {
            (224, [execution, memory, semantics]) if self.integer(*execution, false)? == 3 => {
                (*memory, *semantics)
            }
            (225, [memory, semantics]) => (*memory, *semantics),
            _ => return None,
        };
        if self.integer(scope, false)? != 3 {
            return None;
        }
        let mask = self.integer(semantics, false)?;
        if self.vulkan_memory {
            return (op == 225 && mask == 0x48).then_some(());
        }
        match (op, mask) {
            // AcquireRelease with Uniform, Workgroup and Image memory.
            // glslang also includes AtomicCounterMemory (0x400).
            (224 | 225, 0x948 | 0xd48) | (225, 0x48 | 0x108 | 0x808) => Some(()),
            _ => None,
        }
    }

    fn interpret(&mut self, local_x: u32) -> Option<Module> {
        let module = self.interface(local_x)?;
        let mut next = 0;
        let mut election = false;
        loop {
            match self.next()? {
                (65 | 66, [ptr, id, base, indices @ ..]) => {
                    let place = self.access(*ptr, *base, indices)?;
                    self.define(*id, Def::Pointer(*ptr, place))?;
                }
                (61, [ty, id, from]) => self.load(*ty, *id, *from)?,
                (62, [to, source, flags @ ..]) => match self.def(*to)? {
                    Def::Local(ptr, _) if flags.is_empty() => {
                        self.store_local(*to, ptr, *source)?
                    }
                    Def::Pointer(ptr, Place::Field(n))
                        if n == next && self.store_operands(flags) =>
                    {
                        let ty = self.pointer(ptr, STORAGE)?;
                        if self.value(*source, ty)? != Value::Field(n) {
                            return None;
                        }
                        next += 1;
                    }
                    _ => return None,
                },
                (81, [ty, id, vector, 0]) => {
                    let Def::Value(v, Value::Global) = self.def(*vector)? else {
                        return None;
                    };
                    if self.ty(v)? != Type::Vector(*ty) {
                        return None;
                    }
                    self.define(*id, Def::Value(*ty, Value::X))?;
                }
                (83, [ty, id, v]) => self.define(*id, Def::Value(*ty, self.value(*v, *ty)?))?,
                (333, [ty, id, scope])
                    if next == 4
                        && !election
                        && self.ty(*ty)? == Type::Bool
                        && self.integer(*scope, false)? == 3 =>
                {
                    election = true;
                    self.define(*id, Def::Value(*ty, Value::Election))?;
                }
                (169, [ty, id, cond, yes, no])
                    if self.ty(*ty)? == Type::Uint
                        && matches!(self.def(*cond)?, Def::Value(_, Value::Election))
                        && self.selected(*yes, *ty, 1)
                        && self.selected(*no, *ty, 0) =>
                {
                    self.define(*id, Def::Value(*ty, Value::Field(4)))?;
                }
                (op @ (224 | 225), args) if (1..=4).contains(&next) && !election => {
                    self.barrier(op, args)?
                }
                (253, []) => break,
                _ => return None,
            }
        }
        (next == 5 && election).then_some(module)
    }
}

/// Check the single-entry subgroup operation and its specialized grid.
/// Host-side pipeline creation separately validates requested subgroup sizes.
pub fn compile(words: &[u32], entry: &str, specs: &[[u32; 2]]) -> Result<Module, Error> {
    Parser::compile(words, entry, specs, Model::Subgroup, Parser::interpret)
}
