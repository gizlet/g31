//! Bounded structured control flow for single-invocation storage updates.
//! Arithmetic inputs stay GPU values. Branch stores become predicated effects
//! on distinct literal word addresses. No SSBO load is speculated across a branch.
use super::{
    FrontendError, MAX_WORDS,
    structured::{Def, FUNCTION, Model, PUSH, Parser, STORAGE, Type},
};
use crate::reserve;
pub use g31_bifrost::scatter::{MAX_BYTES, MAX_NODES, MAX_PUSH_BYTES, MAX_STORES, Node, Store};
mod control;
mod words;

/// Submit only for a single invocation and one bound storage range of
/// at least `required_bytes`. An inactive store must not touch that range.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Program {
    pub set: u32,
    pub binding: u32,
    pub push_bytes: u32,
    pub push_mask: u32,
    pub required_bytes: u32,
    pub size_id: bool,
    pub nodes: Vec<Node>,
    pub stores: Vec<Store>,
}

/// Parse a little-endian SPIR-V module with a full-length entry name.
/// All SSA references are node indices. Storage and push indices count words.
pub fn compile(code: &[u8], entry: &str, specs: &[(u32, u32)]) -> Result<Program, FrontendError> {
    if !code.len().is_multiple_of(4) {
        return Err(FrontendError::Header);
    }
    if code.len() > MAX_WORDS * 4 || specs.len() > 62 {
        return Err(FrontendError::ResourceLimit);
    }
    let mut words = reserve(code.len() / 4).map_err(FrontendError::Lowering)?;
    words.extend(
        code.as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes),
    );
    let mut values = reserve(specs.len()).map_err(FrontendError::Lowering)?;
    values.extend(specs.iter().map(|&(k, v)| [k, v]));
    Reader::compile(&words, entry, &values, Model::Scatter, |parser, local| {
        if local != 1 || parser.input.is_some() {
            return None;
        }
        Builder::new(parser)?.compile()
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Value {
    block: u64,
    id: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Address {
    Storage(u32),
    Push(u32),
    Table { index: u32, array: u32 },
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Pointer {
    block: u64,
    address: Address,
}
type Reader<'a> = Parser<'a, Value, Pointer>;

struct Builder<'p, 'a> {
    parser: &'p mut Reader<'a>,
    nodes: Vec<Node>,
    blocks: u32,
    storage: u32,
    push_bytes: u32,
}

impl<'p, 'a> Builder<'p, 'a> {
    fn new(parser: &'p mut Reader<'a>) -> Option<Self> {
        let storage = parser.storage?;
        let Def::Global(ptr) = parser.def(storage)? else {
            return None;
        };
        let block = parser.pointer(ptr, STORAGE)?;
        let Type::Struct([array]) = parser.ty(block)? else {
            return None;
        };
        let Type::Array(element) = parser.ty(*array)? else {
            return None;
        };
        if parser.field_offset(block, 0)? != 0
            || parser.stride(*array)? != 4
            || parser.ty(element)? != Type::Uint
        {
            return None;
        }
        let mut push_bytes = 0;
        if let Some(var) = parser.push {
            let Def::Global(ptr) = parser.def(var)? else {
                return None;
            };
            let layout = parser.pointer(ptr, PUSH)?;
            let Type::Struct(fields) = parser.ty(layout)? else {
                return None;
            };
            for (i, &field) in fields.iter().enumerate() {
                let offset = parser.field_offset(layout, i)?;
                if parser.ty(field)? != Type::Uint
                    || offset < push_bytes
                    || offset >= MAX_PUSH_BYTES
                {
                    return None;
                }
                push_bytes = offset + 4;
            }
        }
        Some(Self {
            parser,
            nodes: reserve(MAX_NODES).ok()?,
            blocks: 1,
            storage,
            push_bytes,
        })
    }

    fn compile(mut self) -> Option<Program> {
        let label = self.parser.initial_label()?;
        let mut block = control::Block::entry(label);
        self.region(&mut block, None, 0)?;
        if block.stores.is_empty() {
            return None;
        }
        let (set, binding) = self.parser.descriptor(self.storage)?;
        let mut required_bytes = 0;
        let mut push_mask = 0;
        for s in &block.stores {
            required_bytes = required_bytes.max((s.word + 1) * 4);
        }
        for node in &self.nodes {
            match *node {
                Node::Read(word) => {
                    if block.stores.iter().any(|s| s.word == word) {
                        return None;
                    }
                    required_bytes = required_bytes.max((word + 1) * 4);
                }
                Node::Push(word) => push_mask |= 1 << word,
                _ => (),
            }
        }
        Some(Program {
            set,
            binding,
            push_bytes: self.push_bytes,
            push_mask,
            required_bytes,
            size_id: self.parser.size_id,
            nodes: self.nodes,
            stores: block.stores,
        })
    }

    fn emit(&mut self, node: Node) -> Option<u32> {
        if let Some(i) = self.nodes.iter().position(|x| *x == node) {
            return Some(i as u32);
        }
        let id = self.nodes.len();
        if id >= MAX_NODES {
            return None;
        }
        self.nodes.push(node);
        Some(id as u32)
    }
    fn select(&mut self, cond: u32, yes: u32, no: u32) -> Option<u32> {
        if yes == no {
            return Some(yes);
        }
        match self.nodes[cond as usize] {
            Node::Literal(0) => Some(no),
            Node::Literal(_) => Some(yes),
            _ => self.emit(Node::Select(cond, yes, no)),
        }
    }
    fn equal(&mut self, a: u32, b: u32) -> Option<u32> {
        if let (Node::Literal(x), Node::Literal(y)) =
            (self.nodes[a as usize], self.nodes[b as usize])
        {
            return self.emit(Node::Literal(u32::from(x == y)));
        }
        self.emit(Node::Equal(a, b))
    }
    fn not(&mut self, v: u32) -> Option<u32> {
        let zero = self.emit(Node::Literal(0))?;
        self.equal(v, zero)
    }
}
