//! Try one shared tiler list for a complete, unsubmitted lane. Original
//! packets and all output leases stay live until the lane retires.
use super::*;

pub(super) fn capacity<'a>(segments: impl Iterator<Item = (Target, &'a Draws)>) -> Option<usize> {
    let mut first = None;
    let (mut bytes, mut packets, mut triangles, mut ops) = (0, 0, 0, 0);
    for (i, (target, d)) in segments.enumerate() {
        if *first.get_or_insert(target) != target
            || !d.clear_work
            || d.packets.is_empty()
            || d.packets.len() != d.images.len()
        {
            return None;
        }
        let clears = d.clears.len() + usize::from(i > 0);
        bytes += d.bytes;
        packets += d.packets.len();
        triangles += d.triangles + 2 * clears;
        ops += d.triangles + clears;
        if bytes > MAX_BYTES || packets > g31_linux::MAX_PACKED_DRAWS || triangles > MAX_TRIANGLES {
            return None;
        }
    }
    Some(ops)
}

impl Batch {
    pub(super) fn try_bands(
        &self,
        rest: &[Self],
        max_rows: NonZeroU32,
    ) -> std::io::Result<Option<Fence>> {
        let segments = std::iter::once(self).chain(rest);
        let Some(count) = capacity(segments.clone().map(|b| (b.target, &b.draws))) else {
            return Ok(None);
        };
        // A decline must leave the original per-segment encoders usable.
        // No mutations of the recorded clears, packets or sampler arrays.
        let expanded = polygon::Prepared::default();
        let mut ops = Vec::new();
        if ops.try_reserve_exact(count).is_err() {
            return Ok(None);
        }
        let keep_zs = !segments.clone().all(Batch::elides_zs);
        for (index, b) in segments.enumerate() {
            let draws = &b.draws;
            let Ok(mut commands) = b.layout_with_zs(keep_zs).commands(
                &b.color,
                &draws.packets,
                &[],
                stream::ImageList::Slice(&draws.images),
                &expanded,
            ) else {
                return Ok(None);
            };
            if !commands.mrt.is_empty()
                || commands.ops.len() != draws.triangles
                || draws.insert_clears(&mut commands.ops, !keep_zs).is_err()
            {
                return Ok(None);
            }
            if index > 0 {
                // Only the very first clear stays in the framebuffer.
                let mut clear = b.first;
                if !keep_zs {
                    clear.depth = None;
                    clear.stencil = None;
                }
                ops.push(RenderOp::Clear(clear));
            }
            ops.append(&mut commands.ops);
        }
        if ops.len() != count {
            return Ok(None);
        }
        self.device
            .clone()
            .with_corner_budget()
            .try_render_banded_batch_at(
                stream::color(&self.color),
                self.color.offset,
                self.first.color,
                &ops,
                keep_zs.then(|| self.zbuffer()).flatten(),
                self.draws.clear_pool,
                1 + rest.len(),
                max_rows,
            )
    }
}
