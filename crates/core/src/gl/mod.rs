//! GL and GLES share core object lifetimes, while each client validates its own language.
const MAX_ATTRIBS: usize = 16;
mod compute;
mod dispatch;
mod feedback_program;
mod fragment;
mod framebuffer;
mod interface;
mod legacy;
mod legacy_draw;
pub mod objects;
mod pack;
mod raster;
mod resources;
mod texture;
mod vertex;
pub use dispatch::table;
pub(crate) use vertex::{WaitSource, push_server_wait, snapshot_current_fences};
