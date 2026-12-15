//! GL and GLES share core object lifetimes, while each client validates its own language.
mod dispatch;
mod framebuffer;
mod legacy;
mod legacy_draw;
pub mod objects;
mod raster;
mod texture;
mod vertex;
pub use dispatch::table;
