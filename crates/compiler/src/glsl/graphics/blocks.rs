//! Uniform-block front end. Resource records describe the whole block. Static
//! operands independently allocate scalar inputs, indexed locally until link.
use super::{Language, Parser, Result, Stage, error, lex, preamble};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

mod access;
mod layout;
mod link;
mod parser;
#[cfg(test)]
mod tests;

use layout::{Kind, Node, Rule, Variants};

const BLOCK_BYTES: u32 = 16384;
const STAGE_BLOCKS: u32 = 12;
/// Buffers that a stage can change.
pub const STAGE_BUFFERS: u32 = 16;
/// The same for a compute shader of Vulkan, with its uniform buffers.
pub const TRANSLATED_BUFFERS: u32 = 32;
const DEPTH: u8 = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scalar {
    Float,
    Int,
    Uint,
    Bool,
}

/// A scalar or vector has one column. Matrices are always indexed by column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub scalar: Scalar,
    pub columns: u8,
    pub rows: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Precision {
    Low,
    Medium,
    High,
}
impl Precision {
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "lowp" => Self::Low,
            "mediump" => Self::Medium,
            "highp" => Self::High,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Packing {
    #[default]
    Shared,
    /// Its members have the places that a shared block has. A program asks for
    /// them, and none of them is left out.
    Packed,
    Std140,
    Std430,
}

#[derive(Debug, Default, Clone, Copy)]
struct Qualifiers {
    packing: Option<Packing>,
    row_major: Option<bool>,
    binding: Option<u32>,
}

#[derive(Clone, Debug)]
struct Definition {
    name: String,
    instance: Option<String>,
    dimensions: Vec<u32>,
    binding: Option<u32>,
    packing: Packing,
    record: Arc<Node>,
    first: usize,
    count: u32,
    line: usize,
}
impl Definition {
    fn end(&self) -> usize {
        self.first + self.count as usize
    }
    fn place(&self, name: &str) -> Option<(Place, &[u32])> {
        let block = Place {
            block: self.first,
            offset: 0,
            node: self.record.clone(),
        };
        match &self.instance {
            Some(instance) if instance == name => Some((block, &self.dimensions[..])),
            Some(_) => None,
            None => Some((block.field(name)?, &[][..])),
        }
    }
}

/// A block, or an array of them, whose buffers a shader can change.
#[derive(Clone, Debug)]
pub(super) struct Storage {
    block: Definition,
    pub reads: bool,
    pub writes: bool,
}

#[derive(Clone, Debug)]
pub struct Declarations {
    stage: Stage,
    language: Language,
    precision: [Option<Precision>; 2],
    defaults: Qualifiers,
    globals: BTreeSet<String>,
    default_uniforms: BTreeSet<String>,
    binding_points: u32,
    structures: Vec<(String, Variants)>,
    definitions: Vec<Definition>,
    storage: Vec<Storage>,
    pub(super) most_storage: u32,
    storage_defaults: Qualifiers,
    blocks: u32,
    words: Vec<Word>,
    inputs: BTreeMap<(usize, u32), usize>,
    /// Integer constants that can be the length of an array.
    constants: Vec<(String, u32)>,
    /// Nothing here has to do with what the other stage declares.
    apart: bool,
}

/// Scalar inputs in logical GLSL order. Slots index the stage
/// remapping returned by `Interface::slots`, never a uniform location.
#[derive(Debug, PartialEq, Eq)]
pub struct Selection {
    pub shape: Shape,
    pub slots: Vec<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Word {
    pub block: usize,
    pub offset: u32,
    pub scalar: Scalar,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Uniform {
    pub name: String,
    /// First block index for arrays of interface blocks.
    pub block: usize,
    pub shape: Shape,
    pub offset: u32,
    pub array_size: u32,
    pub array_stride: u32,
    pub matrix_stride: u32,
    pub row_major: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Block {
    pub name: String,
    pub size: u32,
    pub binding: u32,
    pub members: std::ops::Range<usize>,
    pub vertex: bool,
    pub fragment: bool,
}

/// A buffer that a shader can change.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Buffer {
    pub name: String,
    pub binding: u32,
    /// Bytes that it needs, with one element in an array without a length.
    pub size: u32,
    /// Whether the shader changes something in it.
    pub changed: bool,
    pub variables: Vec<BufferVariable>,
}

/// A part of such a buffer, as programs can ask for it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufferVariable {
    /// The size of an array without a length is 0.
    pub inner: Uniform,
    /// Elements of the array that the block has as a member, and the bytes from
    /// one to the next. Only the first one is listed.
    pub outer_size: u32,
    pub outer_stride: u32,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Interface {
    pub blocks: Vec<Block>,
    pub uniforms: Vec<Uniform>,
    pub words: Vec<Word>,
    slots: [Vec<usize>; 2],
}

/// A part of a block, with its type and where it starts.
#[derive(Clone, Debug)]
pub(super) struct Place {
    pub block: usize,
    /// Bytes from the start of the block.
    pub offset: u32,
    node: Arc<Node>,
}
pub(super) enum Part<'n> {
    /// Name of the structure.
    Record(&'n str),
    /// Number of elements, and bytes from one to the next.
    Array(u32, u32),
    /// Whether the rows of a matrix are stored one after the other.
    Value(Shape, bool),
}
impl Place {
    /// An unsigned integer.
    pub fn word(block: usize, offset: u32) -> Self {
        let shape = Shape {
            scalar: Scalar::Uint,
            columns: 1,
            rows: 1,
        };
        let [node, ..] = shape.values(None);
        Self {
            block,
            offset,
            node,
        }
    }
    pub fn part(&self) -> Part<'_> {
        match &self.node.kind {
            Kind::Record(name, _) => Part::Record(name),
            Kind::Array(_, count, stride) => Part::Array(*count, *stride),
            Kind::Value(shape, row_major, _) => Part::Value(*shape, *row_major),
        }
    }
    /// Bytes from one column of a matrix to the next, or from one row to the
    /// next if those are stored one after the other.
    pub fn stride(&self) -> u32 {
        self.node.align
    }
    pub fn fields(&self) -> Vec<Self> {
        let fields = self.node.members().iter();
        fields.map(|f| self.inside(f.offset, &f.node)).collect()
    }
    pub fn field(&self, name: &str) -> Option<Self> {
        let field = self.node.members().iter().find(|f| f.name == name)?;
        Some(self.inside(field.offset, &field.node))
    }
    /// The first element of an array.
    pub fn element(&self) -> Self {
        match &self.node.kind {
            Kind::Array(node, ..) => self.inside(0, node),
            _ => self.clone(),
        }
    }
    fn inside(&self, offset: u32, node: &Arc<Node>) -> Self {
        Self {
            block: self.block,
            offset: self.offset + offset,
            node: node.clone(),
        }
    }
}

/// Where in a block the loads of a general shader start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Slice {
    pub block: usize,
    pub word: u16,
}

impl Declarations {
    /// Parse a #version directive and a sequence of declarations. Reader can
    /// call `declaration` in its own global loop, keeping a single token stream.
    pub fn parse(stage: Stage, source: &str) -> Result<Self> {
        Self::parse_with_bindings(stage, source, 72)
    }

    /// Binding count belongs to the context, not the shader language.
    pub fn parse_with_bindings(stage: Stage, source: &str, binding_points: u32) -> Result<Self> {
        let (mut p, language, _) = preamble(stage, source, false)?;
        let mut result = Self::new(stage, language, binding_points);
        while !p.current().text.is_empty() {
            if !result.declaration(&mut p)? {
                return Err(error(
                    p.current().line,
                    "expected a uniform block declaration",
                ));
            }
        }
        Ok(result)
    }

    pub(super) fn new(stage: Stage, language: Language, binding_points: u32) -> Self {
        let precision = if stage == Stage::Fragment {
            [None, Some(Precision::Medium)]
        } else {
            [Some(Precision::High); 2]
        };
        Self {
            stage,
            language,
            precision,
            defaults: Qualifiers::default(),
            globals: BTreeSet::new(),
            default_uniforms: BTreeSet::new(),
            binding_points,
            inputs: BTreeMap::new(),
            structures: Vec::new(),
            definitions: Vec::new(),
            storage: Vec::new(),
            most_storage: STAGE_BUFFERS,
            storage_defaults: Qualifiers::default(),
            blocks: 0,
            words: Vec::new(),
            constants: Vec::new(),
            apart: false,
        }
    }

    /// Blocks of a program that a pipeline uses with another one. Their names
    /// get `prefix`.
    pub(super) fn keep_apart(&mut self, prefix: &str, language: Language) {
        self.apart = true;
        self.language = language;
        for block in &mut self.definitions {
            block.name.insert_str(0, prefix);
        }
    }

    /// Register every default-block declaration even if it later becomes
    /// inactive. The ordinary linker still owns its type and location.
    pub fn default_uniform(&mut self, name: &str, line: usize) -> Result<()> {
        self.global(name, line)?;
        self.default_uniforms.insert(name.to_owned());
        Ok(())
    }

    pub(super) fn global(&mut self, name: &str, line: usize) -> Result<()> {
        if !self.globals.insert(name.to_owned()) {
            return Err(error(line, "duplicate global name"));
        }
        Ok(())
    }

    pub(super) fn has_blocks(&self) -> bool {
        !self.definitions.is_empty()
    }

    /// What a float has without a precision of its own.
    pub(super) fn float_precision(&self) -> Option<Precision> {
        self.precision[0]
    }

    pub(super) fn set_precision(&mut self, ty: &str, qual: &str) {
        let Some(p) = Precision::parse(qual) else {
            return;
        };
        match ty {
            "float" => self.precision[0] = Some(p),
            "int" => self.precision[1] = Some(p),
            _ => {}
        }
    }

    /// The name of a block in a program, with the subscripts of an array.
    pub(super) fn block_name(&self, block: usize) -> Option<String> {
        self.definitions.iter().find_map(|d| {
            let element = u32::try_from(block.checked_sub(d.first)?).ok()?;
            (element < d.count).then(|| d.resource_name(element))
        })
    }

    /// What `name` stands for outside of all functions: the instance of a block
    /// with the dimensions of its array, or a member of a block without one.
    pub(super) fn place(&self, name: &str) -> Option<(Place, &[u32])> {
        self.definitions.iter().find_map(|d| d.place(name))
    }

    /// The same for a buffer that the shader can change.
    pub(super) fn storage_place(&self, name: &str) -> Option<(Place, &[u32], &Storage)> {
        self.storage.iter().find_map(|s| {
            let (place, dimensions) = s.block.place(name)?;
            Some((place, dimensions, s))
        })
    }

    /// Where a variable of this type can be behind the first `bytes` of the
    /// memory of a workgroup, and the first byte behind it.
    pub(super) fn workgroup_place(
        &self,
        ty: &str,
        dimensions: &[u32],
        bytes: u32,
        line: usize,
    ) -> Result<Option<(Place, u32)>> {
        let named = self.structures.iter().find(|(name, _)| name == ty);
        let nodes = match named {
            Some((_, nodes)) => Some(nodes.clone()),
            None => Shape::parse(ty).map(|shape| shape.values(None)),
        };
        let Some(nodes) = nodes else {
            return Ok(None);
        };
        let node = &nodes[Rule::Std430.variant(false)];
        let node = Node::array(node.clone(), dimensions, Rule::Std430, line)?;
        // Whole vectors are loaded and stored at once.
        let offset = bytes.next_multiple_of(node.align.max(16));
        let end = offset + node.bytes;
        let block = 0;
        Ok(Some((
            Place {
                block,
                offset,
                node,
            },
            end,
        )))
    }

    /// Make an integer constant known, or hide one of the same name.
    pub(super) fn constant(&mut self, name: &str, value: Option<u32>) {
        self.constants.retain(|(n, _)| n != name);
        self.constants
            .extend(value.map(|value| (name.to_owned(), value)));
    }
}
