//! Device-independent recording, allocation and execution for the G31 driver.
#![forbid(unsafe_code)]

mod chain;

pub use chain::{Address, AddressSpace, Bo, Chain, CheckedChain, Mapping};

/// Internal errors. API front ends decide how to report each at the call boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    InvalidRange,
    InvalidAlignment,
    ForeignFile,
    StaleObject,
    MappingConflict,
    UnreachableAddress,
    UncoveredAddress,
    MissingCycleCounter,
    OutOfMemory,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for Error {}
