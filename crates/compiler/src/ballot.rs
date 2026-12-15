//! Typed lowering for straight-line G31 subgroup ballot and broadcast.
//! All collectives, source indices, addresses and output words are checked
//! against the native operation before a program can be selected.
//! Pipeline features are distinct from the reflected lane source.
use crate::spirv::{
    FrontendError,
    structured::{self, Def, FUNCTION, INPUT, Model, PUSH, STORAGE, Type},
};
mod body;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    Constant(u32),
    Push { offset: u32 },
}
pub use g31_bifrost::ballot::Operation;
use g31_bifrost::subgroup::SIZE;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Features {
    pub basic: bool,
    pub ballot: bool,
    /// Required when a broadcast ID is an SSA result, even when its
    /// value is constant-propagated to a known lane.
    pub dynamic_id: bool,
    pub extended_types: bool,
    pub int8: bool,
    pub int16: bool,
    pub float16: bool,
    pub int64: bool,
    pub maintenance4: bool,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Module {
    pub set: u32,
    pub binding: u32,
    pub local_x: u32,
    pub stride: u32,
    pub push_bytes: u32,
    /// All words declared by the SPIR-V push block, including unused members.
    /// Pipeline layout compatibility depends on the entire declaration.
    pub declared_push_mask: u32,
    pub source: Source,
    pub operation: Operation,
    pub requires: Features,
}
#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    Spirv(FrontendError),
    NonUniformId,
    DynamicIdBeforeSpirv15,
    UnsupportedSource,
    InactiveOrOutOfBoundsLane,
    Missing(&'static str),
}
impl Module {
    /// Apply at every pipeline creation, including imported or cached keys.
    pub fn check_features(&self, enabled: Features) -> Result<(), Error> {
        macro_rules! check {
            ($field:ident,$name:literal) => {
                if self.requires.$field && !enabled.$field {
                    return Err(Error::Missing($name));
                }
            };
        }
        check!(basic, "VK_SUBGROUP_FEATURE_BASIC_BIT");
        check!(ballot, "VK_SUBGROUP_FEATURE_BALLOT_BIT");
        check!(dynamic_id, "subgroupBroadcastDynamicId");
        check!(extended_types, "shaderSubgroupExtendedTypes");
        check!(int8, "shaderInt8");
        check!(int16, "shaderInt16");
        check!(float16, "shaderFloat16");
        check!(int64, "shaderInt64");
        check!(maintenance4, "maintenance4");
        Ok(())
    }

    /// Resolve only the source operand. Constant programs do not read an
    /// unused push word, including when the optimized block starts at 4.
    pub fn source_id(&self, push: &[u32]) -> Result<u32, Error> {
        let id = match self.source {
            Source::Constant(id) => id,
            Source::Push { offset }
                if offset.is_multiple_of(4)
                    && offset
                        .checked_add(4)
                        .is_some_and(|end| end <= self.push_bytes) =>
            {
                *push
                    .get((offset / 4) as usize)
                    .ok_or(Error::UnsupportedSource)?
            }
            Source::Push { .. } => return Err(Error::UnsupportedSource),
        };
        if id >= SIZE {
            return Err(Error::InactiveOrOutOfBoundsLane);
        }
        Ok(id)
    }

    /// Check one execution instance with a known active mask. An inactive
    /// source poisons the selected value only. The dispatcher must still
    /// produce the other defined fields using the original source ID.
    pub fn source_lane(&self, push: &[u32], active: u32) -> Result<u32, Error> {
        let id = self.source_id(push)?;
        if active >> SIZE != 0 || active & (1 << id) == 0 {
            return Err(Error::InactiveOrOutOfBoundsLane);
        }
        Ok(id)
    }
}

type Parser<'a> = structured::Parser<'a, body::Value, body::Place>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Shape {
    Ballot,
    Packed,
}
impl Shape {
    fn words(self) -> usize {
        if self == Self::Packed { 8 } else { 19 }
    }
    fn push(self) -> u32 {
        if self == Self::Packed { 4 } else { 8 }
    }
}

struct Interface {
    shape: Shape,
    set: u32,
    binding: u32,
    row: u32,
    push: u32,
    declared_push_mask: u32,
}
impl Parser<'_> {
    fn interface(&self) -> Option<Interface> {
        self.input?;
        let storage = self.storage?;
        let (set, binding) = self.descriptor(storage)?;
        let Def::Global(sp) = self.def(storage)? else {
            return None;
        };
        let outer = self.pointer(sp, STORAGE)?;
        let [array] = self.block(outer, &[0], 0, 1)? else {
            return None;
        };
        let Type::Array(row) = self.ty(*array)? else {
            return None;
        };
        let Def::Global(pp) = self.def(self.push?)? else {
            return None;
        };
        let push = self.pointer(pp, PUSH)?;
        let (shape, params) = match self.stride(*array)? {
            128 => {
                let fields = self.block(
                    row,
                    &[
                        0, 4, 8, 12, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76,
                    ],
                    0,
                    0,
                )?;
                for (i, &t) in fields.iter().enumerate() {
                    match (i, self.ty(t)?) {
                        (3, Type::Fixed(_, 4)) | (16, Type::Fixed(_, 13)) => (),
                        (3 | 16, _) => return None,
                        (_, Type::Uint) => (),
                        _ => return None,
                    }
                }
                // The optimizer may remove the fixed source field. Its
                // surviving predicate retains byte offset four.
                (
                    Shape::Ballot,
                    self.block(push, &[0, 4], 0, 0)
                        .or_else(|| self.block(push, &[4], 0, 0))?,
                )
            }
            64 => {
                let fields = self.block(row, &[0, 32], 0, 0)?;
                if !fields
                    .iter()
                    .all(|&t| matches!(self.ty(t), Some(Type::Fixed(_, 8))))
                {
                    return None;
                }
                (Shape::Packed, self.block(push, &[0], 0, 0)?)
            }
            _ => return None,
        };
        if !params.iter().all(|&t| self.ty(t) == Some(Type::Uint)) {
            return None;
        }
        if self.scalar_caps != if shape == Shape::Packed { 15 } else { 0 } {
            return None;
        }
        Some(Interface {
            shape,
            set,
            binding,
            row,
            push,
            declared_push_mask: match (shape, params.len()) {
                (Shape::Ballot, 2) => 0b11,
                (Shape::Ballot, 1) => 0b10,
                (Shape::Packed, 1) => 0b01,
                _ => return None,
            },
        })
    }
}

/// Reflect without trusting metadata supplied by a cache or a caller.
pub fn reflect(words: &[u32], entry: &str, specs: &[[u32; 2]]) -> Result<Module, Error> {
    let mut diagnostic = None;
    Parser::compile(words, entry, specs, Model::Ballot, |p, local_x| {
        let interface = p.interface()?;
        p.interpret(interface, local_x, &mut diagnostic)
    })
    .map_err(|e| diagnostic.unwrap_or(Error::Spirv(e)))
}

pub fn compile(
    words: &[u32],
    entry: &str,
    specs: &[[u32; 2]],
    enabled: Features,
) -> Result<Module, Error> {
    let module = reflect(words, entry, specs)?;
    module.check_features(enabled)?;
    Ok(module)
}
