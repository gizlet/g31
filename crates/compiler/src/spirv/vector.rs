//! Bounded GLCompute reader for 2D vector storage programs. The frontend
//! lowers numeric values into the same SSA as ESSL. Pointers carry a checked
//! storage class and pointee type and cannot become numeric values.
use super::{FrontendError, MAX_WORDS, string_prefix};
use crate::{
    Type::{self, F32, I32, U32},
    reserve,
    vector::{Builder, Value},
};
use g31_bifrost::vector::{Kernel, MAX_SHARED, Op, Space};
mod body;

const IMAGE: u32 = 0;
const INPUT: u32 = 1;
const UNIFORM: u32 = 2;
const SHARED: u32 = 4;
const PRIVATE: u32 = 6;
const FUNCTION: u32 = 7;
const STORAGE: u32 = 12;

/// Each binding is `[descriptor set, binding]`. An active uniform descriptor
/// supplies four consecutive raw words at byte offset zero.
#[derive(Debug)]
pub struct Module {
    pub kernel: Kernel,
    pub storage: [u32; 2],
    pub uniform: Option<[u32; 2]>,
    pub image: Option<[u32; 2]>,
}

pub fn compile(code: &[u8], entry: &str, specs: &[(u32, u32)]) -> Result<Module, FrontendError> {
    if !specs.is_empty() {
        return Err(FrontendError::Specialization);
    }
    if code.len() > MAX_WORDS * 4 {
        return Err(FrontendError::ResourceLimit);
    }
    if !code.len().is_multiple_of(4) {
        return Err(FrontendError::Header);
    }
    let mut words = reserve(code.len() / 4).map_err(FrontendError::Lowering)?;
    words.extend(
        code.as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes),
    );
    let [0x07230203, version, _, bound, 0, tail @ ..] = words.as_slice() else {
        return Err(FrontendError::Header);
    };
    if !matches!(
        version,
        0x10000 | 0x10100 | 0x10200 | 0x10300 | 0x10400 | 0x10500 | 0x10600
    ) || !(2..=4096).contains(bound)
    {
        return Err(FrontendError::Header);
    }
    let mut ids = reserve(*bound as usize).map_err(FrontendError::Lowering)?;
    ids.resize(*bound as usize, Id::default());
    let mut reader = Reader {
        ids,
        b: Builder::default(),
        storage: None,
        uniform: None,
        image: None,
        shared: 0,
        dirty: false,
        scope: 0,
        functions: 0,
    };
    let local = reader
        .parse(Cursor(tail), entry, *version)
        .ok_or(FrontendError::Layout)?;
    let kernel = Kernel::new(local, reader.shared, &reader.b.ops)
        .map_err(|e| FrontendError::Lowering(e.into()))?;
    if kernel.writes_image() != reader.image.is_some() || !matches!(kernel.input_words(), 0 | 4) {
        return Err(FrontendError::Layout);
    }
    Ok(Module {
        storage: reader.storage.ok_or(FrontendError::Layout)?,
        uniform: reader.uniform.filter(|_| kernel.input_words() > 0),
        image: reader.image,
        kernel,
    })
}

#[derive(Clone, Copy)]
struct Cursor<'a>(&'a [u32]);
impl<'a> Cursor<'a> {
    fn next(&mut self) -> Option<(u16, &'a [u32])> {
        let &head = self.0.first()?;
        let (inst, tail) = self.0.split_at_checked((head >> 16) as usize)?;
        self.0 = tail;
        Some((head as u16, inst.get(1..)?))
    }
    fn peek(self) -> Option<u16> {
        self.0.first().map(|w| *w as u16)
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Ty {
    Void,
    Bool,
    Num(Type, usize),
    Signature(u32),
    Image,
    Struct(u32),
    Array(u32, Option<u32>),
    Ptr(u32, u32),
}
#[derive(Clone, Copy)]
enum Data {
    Num(Value),
    Uniform,
    Null,
    Image,
    LocalIndex,
    Predicate,
}
#[derive(Clone, Copy)]
enum Ptr {
    Var(Option<Data>),
    Builtin(u32),
    Uniform,
    Image,
    Array(Space),
    Element(Space, Value),
}
#[derive(Clone, Copy, Default)]
enum Def<'a> {
    #[default]
    Empty,
    Type(Ty),
    Data(u32, Data),
    Pointer(u32, u32, Ptr),
    Import,
    Function(Cursor<'a>),
    Seen,
}
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Decor {
    set: Option<u32>,
    binding: Option<u32>,
    builtin: Option<u32>,
    stride: bool,
    block: bool,
    offset: bool,
    write_only: bool,
}
#[derive(Clone, Copy, Default)]
struct Id<'a> {
    def: Def<'a>,
    decor: Decor,
    scope: u32,
}
struct Reader<'a> {
    ids: Vec<Id<'a>>,
    b: Builder,
    storage: Option<[u32; 2]>,
    uniform: Option<[u32; 2]>,
    image: Option<[u32; 2]>,
    shared: u32,
    dirty: bool,
    scope: u32,
    functions: u32,
}
impl<'a> Reader<'a> {
    fn define(&mut self, id: u32, def: Def<'a>) -> Option<()> {
        let slot = self.ids.get_mut(id as usize)?;
        if id == 0 || !matches!(slot.def, Def::Empty) {
            return None;
        }
        slot.def = def;
        slot.scope = self.scope;
        Some(())
    }
    fn def(&self, id: u32) -> Option<Def<'a>> {
        let slot = self.ids.get(id as usize)?;
        (slot.scope == 0 || slot.scope == self.scope).then_some(slot.def)
    }
    fn ty(&self, id: u32) -> Option<Ty> {
        if let Def::Type(t) = self.def(id)? {
            Some(t)
        } else {
            None
        }
    }
    fn numeric(&self, id: u32) -> Option<(Type, usize)> {
        if let Ty::Num(t, n) = self.ty(id)? {
            Some((t, n))
        } else {
            None
        }
    }
    fn data(&self, id: u32) -> Option<(u32, Data)> {
        if let Def::Data(t, v) = self.def(id)? {
            Some((t, v))
        } else {
            None
        }
    }
    fn value(&self, id: u32) -> Option<Value> {
        if let (_, Data::Num(v)) = self.data(id)? {
            Some(v)
        } else {
            None
        }
    }
    fn constant(&self, id: u32) -> Option<u32> {
        let i = self.value(id)?.index().ok()?;
        if let Op::Literal(x) = self.b.ops[i] {
            Some(x)
        } else {
            None
        }
    }
    fn put(&mut self, id: u32, ty: u32, v: Value) -> Option<()> {
        if self.numeric(ty)? != (v.ty, v.len) {
            return None;
        }
        self.define(id, Def::Data(ty, Data::Num(v)))
    }
    fn vector(&mut self, ty: u32, id: u32, fields: &[u32]) -> Option<()> {
        let (t, n) = self.numeric(ty)?;
        if n < 2 || fields.len() != n {
            return None;
        }
        let mut v = Value {
            ty: t,
            lanes: [0; 4],
            len: n,
        };
        for (out, &field) in v.lanes.iter_mut().zip(fields) {
            *out = self.value(field)?.expect(t, 1).ok()?.lanes[0];
        }
        self.put(id, ty, v)
    }
    fn decorate(&mut self, op: u16, args: &[u32]) -> Option<()> {
        let (&id, rest) = args.split_first()?;
        let slot = self.ids.get_mut(id as usize)?;
        if id == 0 || !matches!(slot.def, Def::Empty) {
            return None;
        }
        let d = &mut slot.decor;
        match (op, rest) {
            (71, [2]) if !d.block => d.block = true,
            (71, [6, 16]) if !d.stride => d.stride = true,
            (71, [11, b @ 27..=29]) if d.builtin.is_none() => d.builtin = Some(*b),
            (71, [25]) if !d.write_only => d.write_only = true,
            (71, [33, n]) if d.binding.is_none() => d.binding = Some(*n),
            (71, [34, n]) if d.set.is_none() => d.set = Some(*n),
            (72, [0, 35, 0]) if !d.offset => d.offset = true,
            _ => return None,
        }
        Some(())
    }
    fn decor(&self, id: u32) -> Option<Decor> {
        Some(self.ids.get(id as usize)?.decor)
    }
    fn descriptor(&self, d: Decor) -> Option<[u32; 2]> {
        let desc = [d.set?, d.binding?];
        (![self.storage, self.uniform, self.image].contains(&Some(desc))).then_some(desc)
    }
    fn global(&mut self, ty: u32, id: u32, class: u32, initial: &[u32]) -> Option<()> {
        let Ty::Ptr(c, elem) = self.ty(ty)? else {
            return None;
        };
        if c != class || class != PRIVATE && !initial.is_empty() {
            return None;
        }
        let d = self.decor(id)?;
        let ptr = match (class, self.ty(elem)?) {
            (INPUT, Ty::Num(U32, n)) => {
                let b = d.builtin?;
                if n != if b == 29 { 1 } else { 3 } {
                    return None;
                }
                Ptr::Builtin(b)
            }
            (PRIVATE, Ty::Num(..)) => Ptr::Var(self.initial(elem, initial)?),
            (STORAGE, Ty::Struct(array)) if self.storage.is_none() && self.decor(elem)?.block => {
                let Ty::Array(_, None) = self.ty(array)? else {
                    return None;
                };
                self.storage = Some(self.descriptor(d)?);
                Ptr::Array(Space::Storage)
            }
            (UNIFORM, Ty::Struct(field)) if self.uniform.is_none() && self.decor(elem)?.block => {
                // SPIR-V writers may wrap the declared block in another
                // single-member record. Every supported field is at byte 0.
                let mut current = field;
                while let Ty::Struct(next) = self.ty(current)? {
                    if self.decor(current)?.block {
                        return None;
                    }
                    current = next;
                }
                if self.numeric(current) != (Some((F32, 4))) {
                    return None;
                }
                self.uniform = Some(self.descriptor(d)?);
                Ptr::Uniform
            }
            (SHARED, Ty::Array(_, Some(n))) if self.shared == 0 => {
                self.shared = n;
                Ptr::Array(Space::Shared)
            }
            (IMAGE, Ty::Image) if self.image.is_none() && d.write_only => {
                self.image = Some(self.descriptor(d)?);
                Ptr::Image
            }
            _ => return None,
        };
        self.define(id, Def::Pointer(class, elem, ptr))
    }
    fn declaration(&mut self, op: u16, args: &[u32]) -> Option<()> {
        let (&id, rest) = args.split_first()?;
        let ty = match (op, rest) {
            (19, []) => Ty::Void,
            (20, []) => Ty::Bool,
            (21, [32, s @ 0..=1]) => Ty::Num(if *s == 0 { U32 } else { I32 }, 1),
            (22, [32]) => Ty::Num(F32, 1),
            (23, [scalar, n @ 2..=4]) => {
                let (t, 1) = self.numeric(*scalar)? else {
                    return None;
                };
                Ty::Num(t, *n as usize)
            }
            (25, [t, 1, 0, 0, 0, 2, 4]) if self.ty(*t) == Some(Ty::Num(F32, 1)) => Ty::Image,
            (28, [t, len]) if self.ty(*t) == Some(Ty::Num(F32, 4)) => {
                let n = self.constant(*len)?;
                if !(1..=MAX_SHARED).contains(&n) {
                    return None;
                }
                Ty::Array(*t, Some(n))
            }
            (29, [t]) if self.ty(*t) == Some(Ty::Num(F32, 4)) && self.decor(id)?.stride => {
                Ty::Array(*t, None)
            }
            (30, [t]) if self.ty(*t).is_some() && self.decor(id)?.offset => Ty::Struct(*t),
            (32, [class, t]) if self.ty(*t).is_some() => Ty::Ptr(*class, *t),
            (33, [ret]) if self.ty(*ret) == Some(Ty::Void) => Ty::Signature(*ret),
            (43, [result, n]) => {
                let (t, 1) = self.numeric(id)? else {
                    return None;
                };
                let v = self.b.scalar(t, Op::Literal(*n)).ok()?;
                return self.put(*result, id, v);
            }
            (44, [result, fields @ ..]) => return self.vector(id, *result, fields),
            (46, [result]) if matches!(self.ty(id)?, Ty::Num(..) | Ty::Array(_, Some(_))) => {
                return self.define(*result, Def::Data(id, Data::Null));
            }
            (59, [result, class, initial @ ..]) => {
                return self.global(id, *result, *class, initial);
            }
            _ => return None,
        };
        self.define(id, Def::Type(ty))
    }
    fn parse(&mut self, mut c: Cursor<'a>, name: &str, version: u32) -> Option<[u32; 2]> {
        let (17, [1]) = c.next()? else { return None };
        let mut ext = false;
        if c.peek() == Some(10) {
            if !string_prefix(c.next()?.1, "SPV_KHR_storage_buffer_storage_class")?.is_empty() {
                return None;
            }
            ext = true;
        }
        if version < 0x10300 && !ext {
            return None;
        }
        if c.peek() == Some(11) {
            let (&id, words) = c.next()?.1.split_first()?;
            if !string_prefix(words, "GLSL.std.450")?.is_empty() {
                return None;
            }
            self.define(id, Def::Import)?;
        }
        let (14, [0, 1]) = c.next()? else { return None };
        let (15, [5, entry, words @ ..]) = c.next()? else {
            return None;
        };
        let interface = string_prefix(words, name)?;
        let (16, [fun, 17, x, y, 1]) = c.next()? else {
            return None;
        };
        if entry != fun {
            return None;
        }
        while matches!(c.peek(), Some(71 | 72)) {
            let (op, args) = c.next()?;
            self.decorate(op, args)?;
        }
        while c.peek() != Some(54) {
            let (op, args) = c.next()?;
            self.declaration(op, args)?;
        }
        for (i, &id) in interface.iter().enumerate() {
            let Def::Pointer(class, ..) = self.def(id)? else {
                return None;
            };
            if (version < 0x10400 && class != INPUT) || interface[..i].contains(&id) {
                return None;
            }
        }
        for (id, slot) in self.ids.iter().enumerate() {
            let mut d = slot.decor;
            match slot.def {
                Def::Pointer(class, ..) => {
                    if (class == INPUT || version >= 0x10400) && !interface.contains(&(id as u32)) {
                        return None;
                    }
                    if class == INPUT {
                        d.builtin = None;
                    }
                    if matches!(class, IMAGE | UNIFORM | STORAGE) {
                        d.set = None;
                        d.binding = None;
                    }
                    if class == IMAGE {
                        d.write_only = false;
                    }
                }
                Def::Type(Ty::Array(..)) => d.stride = false,
                Def::Type(Ty::Struct(_)) => {
                    d.block = false;
                    d.offset = false;
                }
                _ => (),
            }
            if d != Decor::default() {
                return None;
            }
        }
        while !c.0.is_empty() {
            let (54, [ret, id, 0, sig]) = c.next()? else {
                return None;
            };
            if self.ty(*sig) != Some(Ty::Signature(*ret)) || self.functions >= 8 {
                return None;
            }
            self.define(*id, Def::Function(c))?;
            self.functions += 1;
            while c.peek() != Some(56) {
                c.next()?;
            }
            let (56, []) = c.next()? else { return None };
        }
        self.call(*entry)?;
        (self.functions == 0).then_some([*x, *y])
    }
}
