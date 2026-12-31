//! A pool view scoped to one already merged GL color/clear pass.
//! All operation expansion, address proofs and submission still go
//! through the same single-sample render_pass_at path.
use super::*;
use crate::triangle::pass::Work;
use crate::{ColorAttachment, ColorLoad, RenderOp};
use std::num::NonZeroU32;

// Only complete passes made of host snapshots are eligible. There can
// be no hidden GPU input dependency or attachment load between bands.
fn band_budget(
    ops: &[RenderOp<'_>],
    size: [u32; 2],
    has_depth: bool,
    segments: usize,
    row_limit: NonZeroU32,
) -> Option<OpaqueBands> {
    if !(2..=32).contains(&segments) || !candidate(ops, size, has_depth, true) {
        return None;
    }
    let clears = ops
        .iter()
        .filter(|op| matches!(op, RenderOp::Clear(_)))
        .count();
    if clears + 1 < segments {
        return None;
    }
    band_heap_bytes(size, ops.len() + clears)?;
    let mut proof = OpaqueBands::new(size, clears)?;
    for op in ops {
        if let RenderOp::Draw(d) = op
            && !proof.include(
                d.draw.program,
                &d.state,
                std::slice::from_ref(&d.draw.triangle.points),
            )
        {
            return None;
        }
    }
    let rows = proof.rows()?;
    // Never grow the number of submissions to save a target writeback.
    // A stricter caller limit must not be silently overridden.
    (rows.limited(row_limit) == rows
        && (rows.jobs() as usize) < (2 * segments).min(crate::submit::SINGLE))
    .then_some(proof)
}

fn candidate(ops: &[RenderOp<'_>], size: [u32; 2], has_depth: bool, bound_work: bool) -> bool {
    if ops.len() > 128
        || !matches!(ops.first(), Some(RenderOp::Draw(_)))
        || !matches!(ops.last(), Some(RenderOp::Draw(_)))
    {
        return false;
    }
    let mut clears = 0;
    let mut prior_clear = false;
    for op in ops {
        match op {
            RenderOp::Clear(c) => {
                if prior_clear
                    || c.color_mask != 15
                    || c.scissor.is_some()
                    || c.depth.is_some() != has_depth
                    || c.stencil.is_some() && !has_depth
                    || c.stencil.is_some_and(|(_, mask)| mask != 255)
                    || c.state(has_depth).is_err()
                {
                    return false;
                }
                clears += 1;
                prior_clear = true;
            }
            RenderOp::Draw(d) => {
                if d.occlusion.is_some()
                    || d.extra.is_some()
                    || d.draw.program.restores_depth()
                    || d.draw.program.writes_depth()
                    || d.draw.program.reads_tile()
                    || d.draw.program.polygon_input()
                    || d.draw.program.dual_source()
                    || d.draw.program.output_mask() != 1
                    || blends::single(&d.state)[0].is_some_and(|s| s.needs_shader())
                    || d.texture.is_some_and(|image| {
                        image.views().any(|v| {
                            v.attachment_load
                                || v.sampled_plane().is_some()
                                || v.buffer.is_imported()
                                || v.source.as_ref().is_some_and(Buffer::is_imported)
                        })
                    })
                {
                    return false;
                }
                prior_clear = false;
            }
        }
    }
    // Every intervening Clear expands to two triangles.
    clears > 0
        && ops.len() + clears <= 128
        && (bound_work
            || Device::fits_clear_batch(
                size,
                ops.iter().filter_map(|op| match op {
                    RenderOp::Draw(d) => Some((d.draw.program, 1)),
                    RenderOp::Clear(_) => None,
                }),
                clears,
            ))
}

impl Device {
    /// Reuse private storage only for a complete sequence of local draws
    /// separated by unmasked clears. No submitted prefix can be replayed.
    pub fn render_clear_batch_at(
        &self,
        dst: ColorAttachment<'_>,
        offset: u32,
        initial: ClearColor,
        ops: &[RenderOp<'_>],
        depth: Option<DepthStencil<'_>>,
    ) -> io::Result<Fence> {
        self.for_clear_batch(dst, ops, depth, false).render_pass_at(
            dst,
            offset,
            ColorLoad::Clear(initial),
            ops,
            depth,
            &[],
        )
    }

    /// Submit an extended single-target pass only if the final draw
    /// descriptors independently satisfy the covered-tile bound.
    pub fn render_opaque_batch_at(
        &self,
        dst: ColorAttachment<'_>,
        offset: u32,
        initial: ClearColor,
        ops: &[RenderOp<'_>],
        depth: Option<DepthStencil<'_>>,
        cache: bool,
    ) -> io::Result<Fence> {
        if ops.is_empty() || ops.len() > 128 || dst.bgra {
            return Err(invalid("invalid bounded clear pass"));
        }
        let view = if cache {
            self.for_clear_batch(dst, ops, depth, true)
        } else {
            self.clone()
        };
        view.issue_pass(
            dst,
            offset,
            ColorLoad::Clear(initial),
            ops,
            depth,
            &[],
            None,
            SampleMode::Single,
            Work::Opaque,
        )
    }

    /// Try to share a tiler list among successive local full-clear passes.
    /// None is an ordinary decline before any work. Errors cannot be
    /// retried because the submission may already have reached the kernel.
    #[allow(
        clippy::too_many_arguments,
        reason = "A checked ordered pass plus the recording and row limits"
    )]
    pub fn try_render_banded_batch_at(
        &self,
        dst: ColorAttachment<'_>,
        offset: u32,
        initial: ClearColor,
        ops: &[RenderOp<'_>],
        depth: Option<DepthStencil<'_>>,
        cache: bool,
        segments: usize,
        row_limit: NonZeroU32,
    ) -> io::Result<Option<Fence>> {
        if !self.1.forward_pixels
            || !self.1.corner_budget
            || !self.1.clip_budget
            || dst.bgra
            || dst.buffer.is_imported()
            || dst.buffer.file_id() != self.id()
            || depth.is_some_and(|z| {
                z.buffer.is_imported()
                    || z.buffer.file_id() != self.id()
                    || z.buffer.shares_image(dst.buffer)
            })
        {
            return Ok(None);
        }
        let Some(proof) = band_budget(ops, dst.size, depth.is_some(), segments, row_limit) else {
            return Ok(None);
        };
        let view = if cache {
            self.for_clear_batch(dst, ops, depth, true)
        } else {
            self.clone()
        };
        view.issue_pass(
            dst,
            offset,
            ColorLoad::Clear(initial),
            ops,
            depth,
            &[],
            None,
            SampleMode::Single,
            Work::Bands(proof),
        )
        .map(Some)
    }

    fn for_clear_batch(
        &self,
        dst: ColorAttachment<'_>,
        ops: &[RenderOp<'_>],
        depth: Option<DepthStencil<'_>>,
        bound_work: bool,
    ) -> Self {
        let mut once = self.clone();
        if let Some(pool) = once.1.pool.as_mut() {
            pool.ordered = !dst.bgra
                && dst.buffer.file_id() == self.id()
                && !dst.buffer.is_imported()
                && depth.is_none_or(|z| {
                    z.buffer.file_id() == self.id()
                        && !z.buffer.is_imported()
                        && !z.buffer.shares_image(dst.buffer)
                })
                && candidate(ops, dst.size, depth.is_some(), bound_work);
        }
        once
    }
}

#[cfg(test)]
mod tests;
