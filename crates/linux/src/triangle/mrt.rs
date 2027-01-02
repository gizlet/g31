//! Ordered, sparse multiple-render-target passes on one v7 tiler chain.
pub(super) mod frame;
mod load;
mod stream;
// A progress-thread step cannot wait on a patch queued by that same step.
pub(crate) const MAX_GS_PATCHES: usize = 16;
use super::{
    Program, SampleMode,
    batch::vertex_bindings,
    invalid,
    pass::{self, depths, quad, restore_shader},
};
use crate::ClearColor;
use crate::{
    BlendMode, Buffer, ColorAttachment, ColorLoad, DepthStencil, Device, Fence, MAX_BATCH_DRAWS,
    RasterDraw, RasterState, RectClear, SampledImage,
};
pub(super) use frame::{Batch, Frame};
use std::{io, sync::OnceLock, time::Duration};
#[cfg(test)]
pub(super) use stream::Pass;
pub(super) use stream::{Span, check};

/// A color slot at its actual fragment-output location. The first active
/// attachment determines the extent and the stride in each Triangle.
#[derive(Clone, Copy, Debug)]
pub struct MrtColor<'a> {
    pub target: ColorAttachment<'a>,
    /// XR24/XB24 have no alpha channel. Seed the tile destination alpha
    /// with one and leave it unchanged on all draws, including restores.
    pub opaque: bool,
    /// How the image stores its colors. The buffer cannot tell if it holds
    /// several images.
    pub format: crate::TargetFormat,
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
    /// One original triangle, with its ordered edge or point slots
    /// obtained from the GPU expansion. Barrier indices count this once.
    Expanded {
        draw: RasterDraw<'a>,
        blend: &'a [BlendMode; 8],
        masks: [u8; 8],
        source: &'a crate::Expanded<'a>,
        triangle: u32,
    },
    Clear {
        clear: RectClear,
        masks: [u8; 8],
    },
}

impl<'a> MrtOp<'a> {
    fn raster(&self) -> io::Result<RasterDraw<'a>> {
        match self {
            Self::Draw { draw, .. } if !draw.draw.program.polygon_input() => Ok(*draw),
            Self::Expanded {
                draw,
                source,
                triangle,
                ..
            } => source.raster(*draw, *triangle),
            _ => Err(invalid("expected a draw with matching vertex storage")),
        }
    }
    fn slots(&self) -> usize {
        match self {
            Self::Expanded { source, .. } => source.slots(),
            _ => 1,
        }
    }
    /// Every generated primitive has its own vertex slot, but inherits
    /// the original primitive ID. Internal clears and restore draws
    /// never advance an application counter.
    pub(in crate::triangle) fn append_draw(
        &self,
        initial: ClearColor,
        draws: &mut Vec<RasterDraw<'a>>,
        streams: &mut super::polygon::Streams<'a>,
    ) -> io::Result<u8> {
        let mut item = self.raster()?;
        item.draw.triangle.clear = initial;
        if let Self::Expanded {
            source, triangle, ..
        } = self
        {
            streams.add(draws.len(), source, *triangle)?;
        }
        draws.extend(std::iter::repeat_n(item, self.slots()));
        Ok(item.draw.program.output_mask())
    }
}
