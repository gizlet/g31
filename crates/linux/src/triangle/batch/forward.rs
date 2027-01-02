//! Allow the hardware to resolve opaque overdraw within a single tile.
//! Draw order, BO residency and the number of draw records are unchanged.
use super::*;
use g31_bifrost::raster::ForwardPixels;

impl Device {
    /// Permit the additional full-viewport bound during the final
    /// validation of opaque batches on this device view.
    pub fn with_clipped_budget(mut self) -> Self {
        self.1.clip_budget = true;
        self
    }

    /// Enable the additional full-viewport lattice count on this view.
    pub fn with_corner_budget(mut self) -> Self {
        self.1.corner_budget = true;
        self.with_clipped_budget()
    }

    /// Let other threads help to write long passes. This is for callers that somebody waits
    /// for while most cores have nothing to do.
    pub fn with_helpers(&self) -> Self {
        let mut view = self.clone();
        view.1.helpers = true;
        view
    }

    /// Enable forward pixel kill on this device view's eligible GL passes.
    /// No state is changed on the render file or any sibling device view.
    pub fn with_forward_pixel_kill(&self) -> Self {
        let mut view = self.clone();
        view.1.forward_pixels = true;
        view
    }
}

/// Explicit clear provenance survives expansion to two consecutive triangles.
/// A regular draw with an Always depth test is not a clear.
#[derive(Default)]
pub(in crate::triangle) struct Policy {
    enabled: bool,
    pub(in crate::triangle) bound_work: bool,
    pub(in crate::triangle) clip_budget: bool,
    pub(in crate::triangle) corner_budget: bool,
    pub(in crate::triangle) bands: Option<OpaqueBands>,
    clears: [u64; input::MAX_BATCH_DRAWS.div_ceil(64)],
}
impl Policy {
    pub(in crate::triangle) fn new(enabled: bool) -> Self {
        Self {
            enabled,
            ..Default::default()
        }
    }
    pub(super) fn clear(&self, i: usize) -> bool {
        self.clears[i / 64] & (1 << (i % 64)) != 0
    }
    pub(in crate::triangle) fn clear_pair(&mut self, first: usize) -> io::Result<()> {
        if first > input::MAX_BATCH_DRAWS - 2 {
            return Err(invalid("invalid clear pair index"));
        }
        for i in [first, first + 1] {
            self.clears[i / 64] |= 1 << (i % 64);
        }
        Ok(())
    }
}
impl Plan<'_> {
    pub(super) fn forward_pixels(&self, i: usize) -> ForwardPixels {
        if !self.forward.enabled
            || self.mode != SampleMode::Single
            || (self.order != StoreOrder::Rgba && super::strict_audit())
            || self.mrt.is_some()
            || self.stream.is_some()
            || self.suballocated
            || self.queries.buffers().len() != 0
        {
            return ForwardPixels::Disabled;
        }
        forward_pixels_single(
            true,
            self.draws[i].program,
            &self.states[i],
            self.forward.clear(i),
        )
    }
}

pub(super) fn forward_pixels_single(
    enabled: bool,
    p: &Program,
    state: &RasterState,
    clear: bool,
) -> ForwardPixels {
    if !enabled
        || p.restores_depth()
        || p.writes_depth()
        || p.reads_tile()
        || p.output_mask() != 1
        || p.dual_source()
        || p.broadcast_color()
        || p.writes_point_size()
        || p.reads_point_coord()
        || p.polygon_input()
        || p.buffer_sampler()
        || !p.draws_apart()
    {
        return ForwardPixels::Disabled;
    }
    if p.may_discard() {
        ForwardPixels::for_discard(state)
    } else {
        ForwardPixels::for_state(state, clear)
    }
}

/// Write what `policy` permits into the state of a fragment shader, once all
/// else that belongs to the state is there.
pub(super) fn apply(
    policy: ForwardPixels,
    state: &RasterState,
    record: &mut [u8; GEOMETRY_BYTES],
    program: &Program,
    format: crate::TargetFormat,
) -> io::Result<()> {
    policy
        .apply_shader_target_format(state, record, quad_helpers(program), format)
        .map_err(io::Error::other)?;
    if policy == ForwardPixels::Disabled {
        return Ok(());
    }
    let mut change = |at: usize, edit: &dyn Fn(u32) -> u32| {
        let at = triangle::FS + at;
        let old = u32::from_le_bytes(record[at..at + 4].try_into().unwrap());
        record[at..at + 4].copy_from_slice(&edit(old).to_le_bytes());
    };
    match policy {
        ForwardPixels::Clear
            if state.stencil.is_none() && state.color_mask == 15 && state.scissor.is_none() =>
        {
            change(16, &|p| {
                (p & !(0x3f << 19)) | (1 << 19) | (1 << 20) | (2 << 21) | (2 << 23)
            });
        }
        ForwardPixels::Replace | ForwardPixels::BeKilled
            if state.depth.is_none() && state.stencil.is_none() =>
        {
            change(16, &|p| (p & !(0xf << 21)) | (2 << 21) | (2 << 23));
        }
        _ => {}
    }
    if matches!(
        state.blend,
        g31_bifrost::raster::BlendMode::Replace | g31_bifrost::raster::BlendMode::SrcAlpha
    ) && !state.alpha_to_coverage
    {
        change(32, &|p| p | (3 << 22));
    }
    Ok(())
}
