//! GL and GLES share core object lifetimes, while each client validates its own language.
const MAX_ATTRIBS: usize = 16;
mod compute;
mod dispatch;
mod framebuffer;
mod interface;
mod legacy;
mod legacy_draw;
pub mod objects;
mod raster;
mod resources;
mod texture;
mod vertex;
pub use dispatch::table;
