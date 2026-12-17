//! A pool view scoped to one already merged GL color/clear pass.
//! All operation expansion, address proofs and submission still go
//! through the same single-sample render_pass_at path.
use super::*;
use crate::{ColorAttachment, ColorLoad, RenderOp};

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
        initial: [u8; 4],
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
        initial: [u8; 4],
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
            true,
        )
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
