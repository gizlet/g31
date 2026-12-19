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

use layout::{Kind, Node, Pair};

const BLOCK_BYTES: u32 = 16384;
const STAGE_BLOCKS: u32 = 12;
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
enum Precision {
    Low,
    Medium,
    High,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Packing {
    #[default]
    Shared,
    Std140,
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

#[derive(Clone, Debug)]
pub struct Declarations {
    stage: Stage,
    language: Language,
    precision: [Option<Precision>; 2],
    defaults: Qualifiers,
    globals: BTreeSet<String>,
    default_uniforms: BTreeSet<String>,
    binding_points: u32,
    structures: Vec<(String, Pair)>,
    definitions: Vec<Definition>,
    blocks: u32,
    words: Vec<Word>,
    inputs: BTreeMap<(usize, u32), usize>,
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

#[derive(Debug, PartialEq, Eq)]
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

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Interface {
    pub blocks: Vec<Block>,
    pub uniforms: Vec<Uniform>,
    pub words: Vec<Word>,
    slots: [Vec<usize>; 2],
}

/// Flattened uniform-block member descriptor for `Profile::General` dynamic/static UBO loads.
#[derive(Clone, Debug)]
pub(super) struct GeneralMember {
    pub name: String,
    pub block: usize,
    pub word_offset: u16,
    pub width: usize,
    pub columns: usize,
    pub rows: usize,
    pub class: super::Class,
    pub array_len: u16,
    pub stride_words: u8,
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
            blocks: 0,
            words: Vec::new(),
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

    pub(super) fn set_precision(&mut self, ty: &str, qual: &str) {
        let p = match qual {
            "lowp" => Precision::Low,
            "mediump" => Precision::Medium,
            "highp" => Precision::High,
            _ => return,
        };
        match ty {
            "float" => self.precision[0] = Some(p),
            "int" => self.precision[1] = Some(p),
            _ => {}
        }
    }

    pub(super) fn block_name(&self, idx: usize) -> Option<&str> {
        self.definitions
            .iter()
            .find(|d| idx >= d.first && idx < d.first + d.count as usize)
            .map(|d| d.name.as_str())
    }

    pub(super) fn general_members(&self) -> Vec<GeneralMember> {
        let mut out = Vec::new();
        for d in &self.definitions {
            if d.instance.is_some() || d.count != 1 {
                continue;
            }
            for field in d.record.members() {
                if !field.offset.is_multiple_of(4) || field.offset / 4 > u32::from(u16::MAX) {
                    continue;
                }
                let word_offset = (field.offset / 4) as u16;
                let (shape, row_major, array_len, stride_words) = match &field.node.kind {
                    Kind::Value(shape, row_major, _) => (*shape, *row_major, 1u16, 0u8),
                    Kind::Array(child, count, stride)
                        if stride.is_multiple_of(4)
                            && *stride / 4 <= u32::from(u8::MAX)
                            && *count <= u32::from(u16::MAX) =>
                    {
                        let Kind::Value(shape, row_major, _) = &child.kind else {
                            continue;
                        };
                        (*shape, *row_major, *count as u16, (*stride / 4) as u8)
                    }
                    _ => continue,
                };
                if row_major {
                    continue;
                }
                let class = match shape.scalar {
                    Scalar::Float | Scalar::Bool => super::Class::Float,
                    Scalar::Int => super::Class::Sint,
                    Scalar::Uint => super::Class::Uint,
                };
                let columns = usize::from(shape.columns);
                let rows = usize::from(shape.rows);
                out.push(GeneralMember {
                    name: field.name.clone(),
                    block: d.first,
                    word_offset,
                    width: columns * rows,
                    columns,
                    rows,
                    class,
                    array_len,
                    stride_words,
                });
            }
        }
        out
    }
}
