//! Restricted PhysicalStorageBuffer64 compute frontend. First check SPIR-V
//! types and byte layout, then interpret the entry's straight-line SSA with
//! symbolic values. A kernel is selected only after every physical memory
//! access and the final value reaching every store have been accounted for.
pub use crate::spirv::FrontendError as Error;
use crate::spirv::structured::{Def, FUNCTION, INPUT, Model, PHYSICAL, PUSH, Type};
pub use g31_bifrost::address::Operation;
mod body;
mod types;

type Parser<'a> = crate::spirv::structured::Parser<'a, body::Value, body::Place>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Module {
    pub op: Operation,
    pub local_x: u32,
}

/// Validate one compute entry. Specialization pairs are [SpecId, raw u32].
/// The submitter must enforce a single group for Publish and validate all
/// effective VA ranges against the retained address space before dispatch.
pub fn compile(words: &[u32], entry: &str, specs: &[[u32; 2]]) -> Result<Module, Error> {
    Parser::compile(words, entry, specs, Model::Physical, |parser, local_x| {
        let op = parser.layout()?;
        if op == Operation::Publish && local_x != 1 {
            return None;
        }
        parser.body(op)?;
        Some(Module { op, local_x })
    })
}
