//! Ordered, sparse multiple-render-target passes on one v7 tiler chain.
pub(super) mod frame;
mod load;
mod stream;
use super::{
    Program, SampleMode,
    batch::vertex_bindings,
    invalid,
    pass::{footprint, quad, restore_shader},
};
use crate::{
    BlendMode, Buffer, ColorAttachment, ColorLoad, DepthStencil, Device, Fence, MAX_BATCH_DRAWS,
    RasterDraw, RasterState, RectClear, SampledImage, Sampler,
};
pub(super) use frame::{Batch, Frame};
use std::{io, sync::OnceLock, time::Duration};

/// A color slot at its actual fragment-output location. The first active
/// attachment determines the extent and the stride in each Triangle.
#[derive(Clone, Copy, Debug)]
pub struct MrtColor<'a> {
    pub target: ColorAttachment<'a>,
    /// XR24/XB24 have no alpha channel. Seed the tile destination alpha
    /// with one and leave it unchanged on all draws, including restores.
    pub opaque: bool,
    pub offset: u64,
    pub load: ColorLoad<'a>,
}

fn writable(mut masks: [u8; 8], opaque: u8) -> [u8; 8] {
    for (index, mask) in masks.iter_mut().enumerate() {
        if opaque & (1 << index) != 0 {
            *mask &= 7;
        }
    }
    masks
}

/// Color masks and blend operations are indexed by physical target slot.
/// They supersede the single-target fields of RasterState and RectClear.
/// A clear's depth/stencil aspects execute once, even for multiple colors.
#[derive(Clone, Copy, Debug)]
#[allow(
    clippy::large_enum_variant,
    reason = "Draws are inline and captured by the caller's bounded command stream"
)]
pub enum MrtOp<'a> {
    Draw {
        draw: RasterDraw<'a>,
        blend: &'a [BlendMode; 8],
        masks: [u8; 8],
    },
    Clear {
        clear: RectClear,
        masks: [u8; 8],
    },
}
