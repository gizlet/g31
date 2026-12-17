//! Shared reader for bounded, single-entry compute dialects. Type IDs,
//! declarations and decorations are common. Each dialect supplies its own
//! symbolic SSA value and pointer types, so the two memory models cannot
//! exchange pointers or reinterpret one another's instructions.
use super::{FrontendError as Error, MAX_WORDS, string_prefix};
use crate::{MAX_NODES, reserve};
mod types;

pub(crate) const INPUT: u32 = 1;
pub(crate) const UNIFORM: u32 = 2;
pub(crate) const WORKGROUP: u32 = 4;
pub(crate) const FUNCTION: u32 = 7;
pub(crate) const PUSH: u32 = 9;
pub(crate) const STORAGE: u32 = 12;
pub(crate) const PHYSICAL: u32 = 5349;
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Model {
    Physical,
    Logical,
    Subgroup,
    Ballot,
    Dot,
    Workgroup,
    Scatter,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Type<'a> {
    Void,
    Signature,
    Uint,
    Int,
    Bool,
    Unsigned(u32),
    Signed(u32),
    Half,
    Packed(u32, u32),
    Fixed(u32, u32),
    Vector(u32),
    Array(u32),
    Struct(&'a [u32]),
    Pointer(u32, u32),
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Def<'a, V, P> {
    Empty,
    Import,
    Forward,
    Type(Type<'a>),
    Global(u32),
    Function,
    Label,
    Constant { ty: u32, word: u32, special: bool },
    Composite([u32; 3]),
    Table(u32, &'a [u32]),
    NullArray(u32),
    Local(u32, Option<V>),
    Pointer(u32, P),
    Value(u32, V),
}
#[derive(Default, Clone, Copy, PartialEq, Eq)]
struct Decoration {
    block: bool,
    buffer_block: bool,
    builtin: Option<u32>,
    stride: Option<u32>,
    spec: Option<u32>,
    set: Option<u32>,
    binding: Option<u32>,
    // Offset + 1 keeps an absent entry distinct from byte zero while
    // retaining one word per member. Offsets are required to be aligned.
    offset: [Option<std::num::NonZeroU32>; 17],
    relaxed: bool,
    non_readable: bool,
    read_only: u32,
    write_only: u32,
}
#[derive(Clone, Copy)]
struct Id<'a, V, P> {
    def: Def<'a, V, P>,
    decor: Decoration,
    named: bool,
    members: u32,
}
pub(crate) struct Parser<'a, V, P> {
    ids: Vec<Id<'a, V, P>>,
    code: &'a [u32],
    at: usize,
    word: usize,
    op: u16,
    pub(crate) push: Option<u32>,
    pub(crate) input: Option<u32>,
    pub(crate) local_input: Option<u32>,
    pub(crate) shared: Option<u32>,
    pub(crate) storage: Option<u32>,
    subgroup: [Option<u32>; 9],
    pub(crate) scalar_caps: u8,
    pub(crate) dot_inputs: u8,
    storage_class_extension: bool,
    specialized_group: bool,
    pub(crate) size_id: bool,
    pub(crate) device_scope: bool,
    pub(crate) vulkan_memory: bool,
    model: Model,
}

impl<'a, V: Copy + Eq, P: Copy + Eq> Parser<'a, V, P> {
    pub(crate) fn peek(&self) -> Option<u16> {
        self.code.get(self.at).map(|w| *w as u16)
    }
    pub(crate) fn initial_label(&self) -> Option<u32> {
        self.ids
            .iter()
            .position(|id| id.def == Def::Label)
            .map(|i| i as u32)
    }
    pub(crate) fn next(&mut self) -> Option<(u16, &'a [u32])> {
        self.word = self.at;
        self.op = self.peek()?;
        let end = self.at + ((self.code[self.at] >> 16) as usize);
        let args = self.code.get(self.at + 1..end)?;
        self.at = end;
        Some((self.op, args))
    }
    pub(crate) fn def(&self, n: u32) -> Option<Def<'a, V, P>> {
        let def = self.ids.get(n as usize)?.def;
        (def != Def::Empty).then_some(def)
    }
    pub(crate) fn define(&mut self, n: u32, def: Def<'a, V, P>) -> Option<()> {
        let old = &mut self.ids.get_mut(n as usize)?.def;
        if n == 0 || *old != Def::Empty {
            return None;
        }
        *old = def;
        Some(())
    }
    pub(crate) fn ty(&self, n: u32) -> Option<Type<'a>> {
        if let Def::Type(ty) = self.def(n)? {
            Some(ty)
        } else {
            None
        }
    }
    pub(crate) fn pointer(&self, n: u32, storage: u32) -> Option<u32> {
        let Type::Pointer(class, element) = self.ty(n)? else {
            return None;
        };
        (class == storage).then_some(element)
    }
    pub(crate) fn integer(&self, n: u32, specialize: bool) -> Option<u32> {
        let Def::Constant { word, special, .. } = self.def(n)? else {
            return None;
        };
        (specialize || !special).then_some(word)
    }

    pub(crate) fn value(&self, id: u32, expected: u32) -> Option<V> {
        let Def::Value(ty, v) = self.def(id)? else {
            return None;
        };
        (ty == expected).then_some(v)
    }
    pub(crate) fn store_local(&mut self, id: u32, ptr: u32, value: u32) -> Option<()> {
        let v = self.value(value, self.pointer(ptr, FUNCTION)?)?;
        self.assign_local(id, v)
    }
    pub(crate) fn assign_local(&mut self, id: u32, v: V) -> Option<()> {
        let Def::Local(_, slot) = &mut self.ids.get_mut(id as usize)?.def else {
            return None;
        };
        *slot = Some(v);
        Some(())
    }
    pub(crate) fn descriptor(&self, id: u32) -> Option<(u32, u32)> {
        let d = self.ids.get(id as usize)?.decor;
        Some((d.set?, d.binding?))
    }

    pub(crate) fn version(&self) -> u32 {
        self.code[1]
    }
    pub(crate) fn stride(&self, id: u32) -> Option<u32> {
        self.ids.get(id as usize)?.decor.stride
    }
    pub(crate) fn field_offset(&self, id: u32, index: usize) -> Option<u32> {
        self.ids
            .get(id as usize)?
            .decor
            .offset
            .get(index)
            .copied()
            .flatten()
            .map(|offset| offset.get() - 1)
    }
    pub(crate) fn builtin(&self, id: u32) -> Option<u32> {
        self.ids.get(id as usize)?.decor.builtin
    }

    fn parse(&mut self, name: &str, specs: &[[u32; 2]]) -> Option<u32> {
        // Addressing model and memory model are independent. Physical
        // storage pointers can use either GLSL450 or Vulkan, whereas the
        // logical release/acquire interpreter requires Vulkan throughout.
        const SHADER: u8 = 1;
        const ADDRESS: u8 = 2;
        const VULKAN: u8 = 4;
        const DEVICE: u8 = 8;
        const BASIC: u8 = 16;
        const BALLOT: u8 = 32;
        const DOT: u8 = 64;
        let mut capabilities = 0;
        while self.peek()? == 17 {
            let (_, [cap]) = self.next()? else {
                return None;
            };
            let bit = match *cap {
                1 => SHADER,
                5347 if self.model == Model::Physical => ADDRESS,
                5345 if matches!(
                    self.model,
                    Model::Physical | Model::Logical | Model::Subgroup
                ) =>
                {
                    VULKAN
                }
                5346 if matches!(self.model, Model::Physical | Model::Logical) => DEVICE,
                61 if matches!(self.model, Model::Subgroup | Model::Ballot) => BASIC,
                64 if self.model == Model::Ballot => BALLOT,
                6019 if self.model == Model::Dot => DOT,
                c @ 6016..=6018 if self.model == Model::Dot => {
                    let flag = 1 << (c - 6016);
                    if self.dot_inputs & flag != 0 {
                        return None;
                    }
                    self.dot_inputs |= flag;
                    continue;
                }
                w @ (9 | 11 | 22 | 39)
                    if self.model == Model::Ballot
                        || self.model == Model::Dot && matches!(w, 22 | 39) =>
                {
                    let flag = 1 << [39, 22, 9, 11].iter().position(|&k| k == w)?;
                    if self.scalar_caps & flag != 0 {
                        return None;
                    }
                    self.scalar_caps |= flag;
                    continue;
                }
                _ => return None,
            };
            if capabilities & bit != 0 {
                return None;
            }
            capabilities |= bit;
        }
        let required = SHADER
            | match self.model {
                Model::Physical => ADDRESS,
                Model::Logical => VULKAN,
                Model::Subgroup => BASIC,
                Model::Ballot => BASIC | BALLOT,
                Model::Dot => DOT,
                Model::Workgroup | Model::Scatter => 0,
            };
        self.device_scope = capabilities & DEVICE != 0;
        self.vulkan_memory = capabilities & VULKAN != 0;
        if capabilities & required != required || self.device_scope && !self.vulkan_memory {
            return None;
        }
        let memory = [
            if self.model == Model::Physical {
                5348
            } else {
                0
            },
            if self.vulkan_memory { 3 } else { 1 },
        ];

        // Physical pointers and Vulkan memory semantics became core in
        // SPIR-V 1.5, integer dot products in 1.6.
        let mut extensions = 0;
        while self.peek() == Some(10) {
            let text = self.next()?.1;
            let bit = if string_prefix(text, "SPV_KHR_physical_storage_buffer") == Some(&[][..]) {
                ADDRESS
            } else if string_prefix(text, "SPV_KHR_vulkan_memory_model") == Some(&[][..]) {
                VULKAN
            } else if string_prefix(text, "SPV_KHR_integer_dot_product") == Some(&[][..]) {
                DOT
            } else if self.model == Model::Dot
                && string_prefix(text, "SPV_KHR_storage_buffer_storage_class") == Some(&[][..])
            {
                if std::mem::replace(&mut self.storage_class_extension, true) {
                    return None;
                }
                continue;
            } else {
                return None;
            };
            if extensions & bit != 0 || capabilities & bit == 0 {
                return None;
            }
            extensions |= bit;
        }
        if self.code[1] < 0x10500
            && extensions & (ADDRESS | VULKAN) != capabilities & (ADDRESS | VULKAN)
            || self.code[1] < 0x10600 && capabilities & DOT != 0 && extensions & DOT == 0
        {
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
        if self.next()? != (14, &memory[..]) {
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
        self.size_id = mode == 331;
        if self.size_id && self.version() < 0x10200 {
            return None;
        }
        let local = if self.size_id {
            [
                self.integer(*x, true)?,
                self.integer(*y, true)?,
                self.integer(*z, true)?,
            ]
        } else {
            [*x, *y, *z]
        };
        // With the legacy GLSL specialization form a decorated
        // WorkgroupSize composite takes precedence over literal LocalSize.
        // The dot dialect permits this override only for a specialization
        // composite. Its plain literal dimensions must agree.
        let effective = if (matches!(self.model, Model::Subgroup | Model::Ballot)
            || self.specialized_group)
            && mode == 16
        {
            self.ids
                .iter()
                .find_map(|id| match id.def {
                    Def::Composite(size) if id.decor.builtin == Some(25) => Some(size),
                    _ => None,
                })
                .unwrap_or(local)
        } else {
            local
        };
        let [local_x @ 1..=64, 1, 1] = effective else {
            return None;
        };
        if local.contains(&0) {
            return None;
        }
        let all = self.code[1] >= 0x10400;
        let mut expected = [
            self.input,
            self.local_input,
            all.then_some(self.shared).flatten(),
            all.then_some(self.push).flatten(),
            all.then_some(self.storage).flatten(),
        ]
        .into_iter()
        .chain(self.subgroup)
        .flatten();
        if interfaces.len() != expected.clone().count()
            || !expected.all(|id| interfaces.contains(&id))
        {
            return None;
        }
        let (248, [label]) = self.next()? else {
            return None;
        };
        self.define(*label, Def::Label)?;
        while self.peek()? == 59 {
            let (_, [ptr, id, FUNCTION]) = self.next()? else {
                return None;
            };
            let ty = self.ty(self.pointer(*ptr, FUNCTION)?)?;
            if ty != Type::Uint
                && !(self.model == Model::Scatter && matches!(ty, Type::Fixed(..)))
                && !(self.model == Model::Ballot
                    && matches!(ty, Type::Bool | Type::Packed(..) | Type::Unsigned(64)))
                && !(matches!(self.model, Model::Dot | Model::Workgroup)
                    && matches!(ty, Type::Packed(..) | Type::Vector(_)))
            {
                return None;
            }
            self.define(*id, Def::Local(*ptr, None))?;
        }
        Some(local_x)
    }
    pub(crate) fn compile<M>(
        words: &'a [u32],
        entry: &str,
        specs: &[[u32; 2]],
        model: Model,
        body: impl FnOnce(&mut Self, u32) -> Option<M>,
    ) -> Result<M, Error> {
        if words.len() > MAX_WORDS || specs.len() > 62 || entry.len() > 256 {
            return Err(Error::ResourceLimit);
        }
        let [
            0x0723_0203,
            0x10000 | 0x10100 | 0x10200 | 0x10300 | 0x10400 | 0x10500 | 0x10600,
            _,
            bound,
            0,
            ..,
        ] = words
        else {
            return Err(Error::Header);
        };
        if words[1] < 0x10300 && model != Model::Dot {
            return Err(Error::Header);
        }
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
        let mut parser = Self {
            storage: None,
            subgroup: [None; 9],
            scalar_caps: 0,
            dot_inputs: 0,
            storage_class_extension: false,
            specialized_group: false,
            size_id: false,
            device_scope: false,
            vulkan_memory: false,
            model,
            ids,
            code: words,
            at: 5,
            word: 5,
            op: 0,
            push: None,
            input: None,
            local_input: None,
            shared: None,
        };
        let m = parser
            .parse(entry, specs)
            .and_then(|x| {
                let m = body(&mut parser, x)?;
                let (56, []) = parser.next()? else {
                    return None;
                };
                if parser.at != parser.code.len() {
                    return None;
                }
                parser.metadata([x, 1, 1])?;
                Some(m)
            })
            .ok_or(Error::Instruction {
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
}
