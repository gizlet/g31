//! Explicit EGL Wayland platform path. An opaque caller pointer is never
//! tested as a Wayland object by platform autodetection. Attach only from a
//! caller that opted into Wayland and supplied its display and EGL window.
#[path = "../../abi/wayland/feedback.rs"]
mod feedback;
mod native;
mod release;
mod session;
pub use native::{Geometry, Window};
pub use session::{Frame, Session};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    BadWindow,
    WrongDisplay,
    AbiMismatch,
    AlreadyBound,
    InvalidGeometry,
    UnsupportedFormat,
    UnsupportedSync,
    WouldBlock,
    Disconnected,
    InvalidFeedback,
    OutOfMemory,
    LibraryUnavailable,
    Stale,
    Timeout,
}
