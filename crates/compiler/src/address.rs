//! Restricted PhysicalStorageBuffer64 compute frontend. First check SPIR-V
//! types and byte layout, then interpret the entry's straight-line SSA with
//! symbolic values. A kernel is selected only after every physical memory
//! access and the final value reaching every store have been accounted for.
pub use crate::spirv::FrontendError as Error;
use crate::{
    MAX_NODES, reserve,
    spirv::{MAX_WORDS, string_prefix},
};
pub use g31_bifrost::address::Operation;
mod body;
mod types;

const INPUT: u32 = 1;
const FUNCTION: u32 = 7;
const PUSH: u32 = 9;
const PHYSICAL: u32 = 5349;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Module {
    pub op: Operation,
    pub local_x: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Type<'a> {
    Void,
    Signature,
    Uint,
    Int,
    Vector(u32),
    Array(u32),
    Struct(&'a [u32]),
    Pointer(u32, u32),
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Def<'a> {
    Empty,
    Import,
    Forward,
    Type(Type<'a>),
    Global(u32),
    Function,
    Label,
    Constant { ty: u32, word: u32, special: bool },
    Composite([u32; 3]),
    Local(u32, Option<body::Value>),
    Pointer(u32, body::Place),
    Value(u32, body::Value),
}
#[derive(Default, Clone, Copy, PartialEq, Eq)]
struct Decoration {
    block: bool,
    builtin: Option<u32>,
    stride: bool,
    spec: Option<u32>,
    offset: [Option<u32>; 4],
    read_only: u8,
    write_only: u8,
}
#[derive(Clone, Copy)]
struct Id<'a> {
    def: Def<'a>,
    decor: Decoration,
    named: bool,
    members: u8,
}
struct Parser<'a> {
    ids: Vec<Id<'a>>,
    code: &'a [u32],
    at: usize,
    word: usize,
    op: u16,
    push: Option<u32>,
    input: Option<u32>,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<u16> {
        self.code.get(self.at).map(|w| *w as u16)
    }
    fn next(&mut self) -> Option<(u16, &'a [u32])> {
        self.word = self.at;
        self.op = self.peek()?;
        let end = self.at + ((self.code[self.at] >> 16) as usize);
        let args = self.code.get(self.at + 1..end)?;
        self.at = end;
        Some((self.op, args))
    }
    fn def(&self, n: u32) -> Option<Def<'a>> {
        let def = self.ids.get(n as usize)?.def;
        (def != Def::Empty).then_some(def)
    }
    fn define(&mut self, n: u32, def: Def<'a>) -> Option<()> {
        let old = &mut self.ids.get_mut(n as usize)?.def;
        if n == 0 || *old != Def::Empty {
            return None;
        }
        *old = def;
        Some(())
    }
    fn ty(&self, n: u32) -> Option<Type<'a>> {
        if let Def::Type(ty) = self.def(n)? {
            Some(ty)
        } else {
            None
        }
    }
    fn pointer(&self, n: u32, storage: u32) -> Option<u32> {
        let Type::Pointer(class, element) = self.ty(n)? else {
            return None;
        };
        (class == storage).then_some(element)
    }
    fn integer(&self, n: u32, specialize: bool) -> Option<u32> {
        let Def::Constant { word, special, .. } = self.def(n)? else {
            return None;
        };
        (specialize || !special).then_some(word)
    }

    fn parse(&mut self, name: &str, specs: &[[u32; 2]]) -> Option<Module> {
        // Shader and PhysicalStorageBufferAddresses. No additional
        // capabilities, alternate memory models or additional entries.
        match (self.next()?, self.next()?) {
            ((17, [1]), (17, [5347])) | ((17, [5347]), (17, [1])) => (),
            _ => return None,
        }
        if self.peek() == Some(10) {
            if !string_prefix(self.next()?.1, "SPV_KHR_physical_storage_buffer")?.is_empty() {
                return None;
            }
        } else if self.code[1] < 0x10500 {
            return None;
        }
        if self.peek() == Some(11) {
            let (_, [id, text @ ..]) = self.next()? else {
                return None;
            };
            if !string_prefix(text, "GLSL.std.450")?.is_empty() {
                return None;
            }
            self.define(*id, Def::Import)?;
        }
        let (14, [5348, 1]) = self.next()? else {
            return None;
        };
        let (15, [5, entry, tail @ ..]) = self.next()? else {
            return None;
        };
        let interfaces = string_prefix(tail, name)?;
        let (mode, [target, kind, x, y, z]) = self.next()? else {
            return None;
        };
        if target != entry || !matches!((mode, *kind), (16, 17) | (331, 38)) {
            return None;
        }
        while matches!(self.peek()?, 3..=6 | 330) {
            let (op, args) = self.next()?;
            self.debug(op, args)?;
        }
        while matches!(self.peek()?, 71 | 72) {
            let (op, args) = self.next()?;
            self.decorate(op, args)?;
        }
        while self.peek()? != 54 {
            let (op, args) = self.next()?;
            self.declare(op, args, specs)?;
        }
        let (54, [ret, id, 0, sig]) = self.next()? else {
            return None;
        };
        if id != entry || self.ty(*ret)? != Type::Void || self.ty(*sig)? != Type::Signature {
            return None;
        }
        self.define(*id, Def::Function)?;
        let local = if mode == 331 {
            [
                self.integer(*x, true)?,
                self.integer(*y, true)?,
                self.integer(*z, true)?,
            ]
        } else {
            [*x, *y, *z]
        };
        let [local_x @ 1..=64, 1, 1] = local else {
            return None;
        };
        let op = self.layout(interfaces)?;
        if op == Operation::Publish && local_x != 1 {
            return None;
        }
        let (248, [label]) = self.next()? else {
            return None;
        };
        self.define(*label, Def::Label)?;
        self.body(op)?;
        self.metadata(local)?;
        Some(Module { op, local_x })
    }
}

/// Validate one compute entry. Specialization pairs are [SpecId, raw u32].
/// The submitter must enforce a single group for Publish and validate all
/// effective VA ranges against the retained address space before dispatch.
pub fn compile(words: &[u32], entry: &str, specs: &[[u32; 2]]) -> Result<Module, Error> {
    if words.len() > MAX_WORDS || specs.len() > 62 || entry.len() > 256 {
        return Err(Error::ResourceLimit);
    }
    let [
        0x0723_0203,
        0x10300 | 0x10400 | 0x10500 | 0x10600,
        _,
        bound,
        0,
        ..,
    ] = words
    else {
        return Err(Error::Header);
    };
    if !(2..=MAX_NODES as u32).contains(bound) {
        return Err(Error::ResourceLimit);
    }
    let mut ids = reserve(*bound as usize).map_err(Error::Lowering)?;
    ids.resize(
        *bound as usize,
        Id {
            def: Def::Empty,
            decor: Decoration::default(),
            named: false,
            members: 0,
        },
    );
    let mut parser = Parser {
        ids,
        code: words,
        at: 5,
        word: 5,
        op: 0,
        push: None,
        input: None,
    };
    let m = parser.parse(entry, specs).ok_or(Error::Instruction {
        word: parser.word,
        opcode: parser.op,
    })?;
    for (i, [key, _]) in specs.iter().enumerate() {
        if specs[..i].iter().any(|s| s[0] == *key)
            || !parser.ids.iter().any(|v| v.decor.spec == Some(*key))
        {
            return Err(Error::Specialization);
        }
    }
    Ok(m)
}
