//! Device-independent recording, allocation and execution for the G31 driver.
#![forbid(unsafe_code)]

mod access;
mod batch;
mod bell;
mod buffer;
mod command;
pub use access::{Access, Hazard, ImageRange, Mode, Stage};
pub use command::{Commands, Descriptor, Instance, Recorder, Resolved, ViewId};
mod chain;
mod habit;
mod queue;
pub use batch::{BatchDispatch, BatchEncoder, BatchProof, RenderGraph};
pub use bell::Bell;
pub use buffer::{Binding, BufferId, Buffers, Snapshot, Update, UploadStats, atom_range};
pub use habit::Habit;
pub use queue::{
    Binary, Cancellation, Device, Point, Poll, QueueStats, Submit, Ticket, Timeline, WaitMode,
    Waker,
};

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
    BudgetExceeded,
    Busy,
    DeviceLost,
    Timeout,
    Cancelled,
    InvalidSync,
    FenceFailed(i32),
    FenceUnknown,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for Error {}
