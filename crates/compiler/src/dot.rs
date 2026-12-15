//! Integer dot products for the six-field G31 storage workload. The
//! straight-line proof ties every encoded operand to its original push
//! bits or global X. Result signedness is determined by the dot opcode,
//! including packed integers without the Int8 capability.
pub use crate::spirv::FrontendError as Error;
use crate::spirv::structured::{self, Def, FUNCTION, INPUT, Model, PUSH, STORAGE, Type, UNIFORM};
pub use g31_bifrost::dot::Shape;

mod body;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Module {
    pub set: u32,
    pub binding: u32,
    pub local_x: u32,
    pub shape: Shape,
    pub packed: bool,
    pub maintenance4: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Value {
    Invocation,
    X,
    // Per-component bit offsets from the beginning of the push block.
    // The high bit records XOR with global X before unpacking word zero.
    Parts([u16; 4]),
    Result(u8),
}
const XOR: u16 = 1 << 15;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Place {
    X,
    Push(u16),
    Output(u8),
}
type Parser<'a> = structured::Parser<'a, Value, Place>;

struct Interface {
    words: usize,
    storage_class: u32,
}

impl Parser<'_> {
    fn interface(&self) -> Option<Interface> {
        self.input?;
        let Def::Global(out) = self.def(self.storage?)? else {
            return None;
        };
        let Type::Pointer(storage_class @ (STORAGE | UNIFORM), block) = self.ty(out)? else {
            return None;
        };
        let [runtime] = self.block(block, &[0], 0, 1)? else {
            return None;
        };
        let Type::Array(row) = self.ty(*runtime)? else {
            return None;
        };
        let fields = self.block(row, &[0, 4, 8, 12, 16, 20, 24, 28], 0, 0)?;
        if !fields.iter().all(|&t| self.ty(t) == Some(Type::Uint)) {
            return None;
        }
        let Def::Global(p) = self.def(self.push?)? else {
            return None;
        };
        let push = self.pointer(p, PUSH)?;
        let Type::Struct(types) = self.ty(push)? else {
            return None;
        };
        let words = types.len();
        if !matches!(words, 3 | 5 | 7 | 9) || !types.iter().all(|&t| self.ty(t) == Some(Type::Uint))
        {
            return None;
        }
        self.block(push, &[0, 4, 8, 12, 16, 20, 24, 28, 32][..words], 0, 0)?;
        Some(Interface {
            words,
            storage_class,
        })
    }

    fn access(&self, iface: &Interface, ptr: u32, base: u32, indices: &[u32]) -> Option<Place> {
        let Def::Global(root) = self.def(base)? else {
            return None;
        };
        let Type::Pointer(class, _) = self.ty(root)? else {
            return None;
        };
        if self.ty(self.pointer(ptr, class)?)? != Type::Uint {
            return None;
        }
        match indices {
            [i] if self.input == Some(base) && self.integer(*i, false)? == 0 => Some(Place::X),
            [i] if self.push == Some(base) => {
                let at = self.integer(*i, false)? as usize;
                (at < iface.words).then(|| Place::Push((32 * at) as u16))
            }
            [zero, x, i] if self.storage == Some(base) && self.integer(*zero, false)? == 0 => {
                let Def::Value(t, Value::X) = self.def(*x)? else {
                    return None;
                };
                if self.ty(t)? != Type::Uint {
                    return None;
                }
                let field = self.integer(*i, false)?;
                (field < 6).then_some(Place::Output(field as u8))
            }
            _ => None,
        }
    }

    fn load(&mut self, ty: u32, id: u32, from: u32) -> Option<()> {
        let (pointer, class, value) = match self.def(from)? {
            Def::Global(p) if self.input == Some(from) => (p, INPUT, Value::Invocation),
            Def::Pointer(p, Place::X) => (p, INPUT, Value::X),
            Def::Pointer(p, Place::Push(bit)) => (p, PUSH, Value::Parts([bit, 0, 0, 0])),
            Def::Local(p, Some(v)) => (p, FUNCTION, v),
            _ => return None,
        };
        if self.pointer(pointer, class)? != ty {
            return None;
        }
        self.define(id, Def::Value(ty, value))
    }
}

/// Reflect one bounded entry point. Physical-device feature gates are
/// checked separately at pipeline creation, including on cache hits.
pub fn reflect(words: &[u32], entry: &str, specs: &[[u32; 2]]) -> Result<Module, Error> {
    Parser::compile(words, entry, specs, Model::Dot, Parser::interpret)
}
