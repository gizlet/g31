//! Large single-sample fragment workloads can cover a pass using
//! disjoint JS0 tile rows and the same JS1 polygon list.
use super::*;
mod opaque;
use crate::{ColorAttachment, ColorLoad, RenderOp};
pub use opaque::OpaqueBudget;

// An embedded constant consumes instruction storage even though it does
// not count as an ALU tuple. Keep the larger cost for both admission and
// subdivision so a smaller tuple count cannot disable long-job protection.
fn fragment_cost(p: &Program) -> usize {
    let words = p
        .code()
        .len()
        .saturating_sub(p.fragment_entry())
        .saturating_sub(g31_bifrost::isa::PREFETCH_PADDING)
        / 16;
    words
        .saturating_add(p.reused_literals())
        .saturating_add(p.saved_sample_words())
        .saturating_add(p.fragment_schedule().saved_words())
        .max(p.fragment_tuples())
}

impl Device {
    /// A merged pass cannot be split into tile rows. Charge every primitive
    /// for the whole target, including the two triangles per intervening
    /// clear. This is an admission test, never permission to elide draws.
    pub fn fits_clear_batch<'a>(
        size: [u32; 2],
        draws: impl Iterator<Item = (&'a Program, usize)>,
        clears: usize,
    ) -> bool {
        let cost =
            |p: &Program| (fragment_cost(p) + g31_bifrost::isa::PREFETCH_PADDING / 16) as u64;
        let mut total = 0u64;
        if clears != 0 {
            let Ok(shader) = super::super::pass::clear_shader() else {
                return false;
            };
            total = cost(shader).saturating_mul(2).saturating_mul(clears as u64);
        }
        for (p, count) in draws {
            let words = cost(p);
            if words >= 1024 || count == 0 {
                return false;
            }
            total = total.saturating_add(words.saturating_mul(count as u64));
        }
        total != 0
            && size.into_iter().fold(total, |n, extent| {
                n.saturating_mul(u64::from(extent.div_ceil(16)))
            }) <= ROW_BUDGET
    }

    /// Conservatively count full-coverage primitives before choosing a submit
    /// path. A long shader that exceeds one job must never fall back to a
    /// monolithic JS0, even when a pass needs unsupported state.
    pub fn needs_fragment_bands<'a>(
        size: [u32; 2],
        draws: impl Iterator<Item = (&'a Program, usize)>,
    ) -> bool {
        let mut total = 0u64;
        let mut longest = 0;
        for (p, count) in draws {
            let n = fragment_cost(p) as u64;
            longest = longest.max(n);
            total = total.saturating_add(n.saturating_mul(count as u64));
        }
        longest >= 1024
            && size.into_iter().fold(total, |n, extent| {
                n.saturating_mul(u64::from(extent.div_ceil(16)))
            }) > ROW_BUDGET
    }

    /// Try one complete pass. Only a pre-submit decline returns Ok(None).
    /// Force applies the same bounds to lighter shaders for diagnostics.
    #[allow(
        clippy::too_many_arguments,
        reason = "Single-target pass contract plus diagnostic mode"
    )]
    pub fn try_render_tiled(
        &self,
        dst: ColorAttachment<'_>,
        offset: u64,
        load: ColorLoad<'_>,
        ops: &[RenderOp<'_>],
        depth: Option<DepthStencil<'_>>,
        restore: bool,
        inputs: &[&Fence],
        force: bool,
    ) -> io::Result<Option<Fence>> {
        self.try_render_tiled_with_limit(
            dst, offset, load, ops, depth, restore, inputs, force, None,
        )
    }

    /// A diagnostic limit may split an already admitted pass more finely.
    /// It cannot increase per-job work or relax the job count limit.
    #[allow(
        clippy::too_many_arguments,
        reason = "Existing single-target contract plus an optional row limit"
    )]
    pub fn try_render_tiled_with_limit(
        &self,
        dst: ColorAttachment<'_>,
        offset: u64,
        load: ColorLoad<'_>,
        ops: &[RenderOp<'_>],
        depth: Option<DepthStencil<'_>>,
        restore: bool,
        inputs: &[&Fence],
        force: bool,
        row_limit: Option<std::num::NonZeroU32>,
    ) -> io::Result<Option<Fence>> {
        let ColorLoad::Clear(clear) = load else {
            return Ok(None);
        };
        if restore || !inputs.is_empty() || dst.bgra {
            return Ok(None);
        }
        let Some(regions) = schedule(dst.size, ops, force)? else {
            return Ok(None);
        };
        let regions = limit_rows(regions, row_limit);
        let offset = u32::try_from(offset).map_err(|_| invalid("tiled color offset overflow"))?;
        dst.validate(self, offset)?;
        if let Some(d) = depth
            && (d.buffer.file_id() != self.id()
                || d.buffer.is_heap()
                || d.buffer.shares_image(dst.buffer)
                || !(0.0..=1.0).contains(&d.clear_depth)
                || d.buffer.size()
                    < u64::from(crate::triangle::pass::footprint(dst.size, d.stride)?))
        {
            return Err(invalid("invalid tiled D24S8 attachment"));
        }
        let mut commands = Vec::new();
        commands
            .try_reserve_exact(ops.len())
            .map_err(io::Error::other)?;
        for op in ops {
            let RenderOp::Draw(d) = op else {
                return Err(invalid("expected ordinary tiled draw"));
            };
            let mut cmd = d.draw;
            if cmd.triangle.size != dst.size || cmd.triangle.stride != dst.stride {
                return Err(invalid("tiled draw dimensions mismatch"));
            }
            cmd.triangle.clear = clear;
            commands.push(cmd);
        }
        let mut plan = Plan::new(&commands)?;
        plan.depth = depth.map(DepthInfo::from);
        plan.output_offset = offset;
        for (state, op) in plan.states.iter_mut().zip(ops) {
            let RenderOp::Draw(draw) = op else {
                return Err(invalid("missing tiled state"));
            };
            draw.state
                .validate_raster(dst.size, depth.is_some())
                .map_err(io::Error::other)?;
            *state = draw.state;
        }
        plan.link_blends()?;
        self.submit_tiled(&plan, regions, dst.buffer, depth.map(|d| d.buffer))
            .map(Some)
    }
}

use g31_bifrost::fragment::Rows;
use g31_execution::CheckedChain;
use std::sync::Arc;

const MAX_JOBS: u32 = 32;
fn limit_rows(original: Rows, limit: Option<std::num::NonZeroU32>) -> Rows {
    let Some(n) = limit else { return original };
    let candidate = original.limited(n);
    if candidate.jobs() <= MAX_JOBS {
        candidate
    } else {
        original
    }
}
// Count executable tuples for overlapping fragment work. An embedded
// constant occupies one more quadword but executes no additional ALU.
const ROW_BUDGET: u64 = 1 << 19;
fn schedule(size: [u32; 2], ops: &[RenderOp<'_>], force: bool) -> io::Result<Option<Rows>> {
    if ops.is_empty() || ops.len() > 16 || size.iter().any(|v| !(1..=16384).contains(v)) {
        return Ok(None);
    }
    let mut total = 0u64;
    let mut longest = 0;
    for op in ops {
        let RenderOp::Draw(d) = op else {
            return Ok(None);
        };
        let p = d.draw.program;
        if d.texture.is_some()
            || d.extra.is_some()
            || d.occlusion.is_some()
            || d.state.primitive != crate::Primitive::Triangles
            || p.sampler().is_some()
            || p.polygon_input()
            || p.output_mask() != 1
            || p.dual_source()
            || p.writes_point_size()
            || p.clip_distance_mask() != 0
            || p.restores_depth()
            || p.vertex_only()
            || p.may_discard()
            || blends::single(&d.state)[0].is_some_and(|c| c.needs_shader())
        {
            return Ok(None);
        }
        let n = fragment_cost(p);
        if n == 0 {
            return Err(invalid("invalid fragment instruction count"));
        }
        total += n as u64;
        longest = longest.max(n);
    }
    if !force && longest < 1024 {
        return Ok(None);
    }
    if force {
        total = total.max(8192);
    }
    divide(size, total)
}

fn divide(size: [u32; 2], weight: u64) -> io::Result<Option<Rows>> {
    let [w, h] = size.map(|x| u64::from(x.div_ceil(16)));
    let per_row = w
        .checked_mul(weight)
        .ok_or(invalid("fragment tile cost overflow"))?;
    let rows = ROW_BUDGET
        .checked_div(per_row)
        .filter(|n| *n != 0)
        .ok_or(invalid("fragment row exceeds partition budget"))?;
    if rows >= h {
        return Ok(None);
    }
    let bands = Rows::new(size, rows as u32).map_err(io::Error::other)?;
    if bands.jobs() > MAX_JOBS {
        return Err(invalid("too many fragment tile jobs"));
    }
    Ok(Some(bands))
}

struct Partition {
    draws: Vec<[u8; GEOMETRY_BYTES]>,
    fragments: Vec<u8>,
    vertex: CheckedChain<'static>,
    jobs: Vec<CheckedChain<'static>>,
}

// Keep the descriptor image and all of its checked roots together. A
// fragment record owns its header, framebuffer and sample table, so GPU
// completion writes for one job cannot overwrite another job's header.
fn partition(
    plan: &Plan<'_>,
    bands: Rows,
    mappings: [Mapping; 5],
    features: u64,
) -> io::Result<Partition> {
    let [geometry, fragment, code, heap, dst] = mappings;
    let packet = plan.encode(
        Addresses {
            geometry: geometry.gpu_va,
            fragment: fragment.gpu_va,
            code: code.gpu_va,
            heap: heap.gpu_va,
            target: dst.gpu_va,
        },
        features,
    )?;
    let stride = plan.fragment_bytes();
    let len = stride * bands.jobs() as usize;
    if len as u64 > fragment.size {
        return Err(invalid("short partition storage"));
    }
    let mut fragments = Vec::new();
    fragments.try_reserve_exact(len).map_err(io::Error::other)?;
    let mut jobs = Vec::new();
    jobs.try_reserve_exact(bands.jobs() as usize)
        .map_err(io::Error::other)?;
    let mut vertex = None;
    for i in 0..bands.jobs() {
        let offset = fragments.len();
        let gpu = fragment
            .gpu_va
            .checked_add(offset as u64)
            .ok_or(invalid("partition address overflow"))?;
        fragments.extend_from_slice(&packet.fragment[..stride]);
        let f = &mut fragments[offset..];
        bands
            .bind_at(i, fragment.gpu_va, gpu, f)
            .map_err(io::Error::other)?;
        bands.validate(i, gpu, f).map_err(io::Error::other)?;
        let (space, first, second) = plan.graph_at(&packet, mappings, offset as u32, f)?;
        let space = Arc::new(space);
        if i == 0 {
            vertex = Some(space.check_shared(&first).map_err(io::Error::other)?);
        }
        jobs.push(space.check_shared(&second).map_err(io::Error::other)?);
    }
    Ok(Partition {
        draws: packet.draws,
        fragments,
        vertex: vertex.ok_or(invalid("empty fragment schedule"))?,
        jobs,
    })
}

impl Device {
    fn submit_tiled(
        &self,
        plan: &Plan<'_>,
        bands: Rows,
        dst: &Buffer,
        depth: Option<&Buffer>,
    ) -> io::Result<Fence> {
        if !(2..=MAX_JOBS).contains(&bands.jobs()) {
            return Err(invalid("invalid partition count"));
        }
        let pool::Scratch {
            geometry,
            fragment,
            code,
            heap,
            cache,
        } = pool::acquire_tiled(self, plan, bands.jobs())?;
        let sealed = partition(
            plan,
            bands,
            [&geometry, &fragment, &code, &heap, dst].map(Buffer::mapping),
            self.info().tiler_features,
        )?;
        // Reserve the full chain before its first ioctl. Any failure,
        // including a partially accepted prefix, drops the checkout.
        let vt_ticket = self.reserve_job()?;
        let mut tickets = Vec::new();
        tickets
            .try_reserve_exact(sealed.jobs.len())
            .map_err(io::Error::other)?;
        for _ in &sealed.jobs {
            tickets.push(self.reserve_job()?);
        }
        geometry.write(0, sealed.draws.as_flattened())?;
        fragment.write(0, &sealed.fragments)?;
        if !cache.hit() {
            code.write(0, &plan.code)?;
        }
        let mut ready = self.submit_reserved(
            &sealed.vertex,
            &[&geometry, &code, &heap],
            &[],
            Stage::VertexTiler,
            ImageUse::None,
            Some(vt_ticket),
        )?;
        let buffers = [
            &geometry,
            &code,
            &heap,
            &fragment,
            dst,
            depth.unwrap_or(dst),
        ];
        let pins = &buffers[..5 + usize::from(depth.is_some())];
        for (proof, ticket) in sealed.jobs.iter().zip(tickets) {
            ready = self.submit_reserved(
                proof,
                pins,
                &[&ready],
                Stage::Fragment,
                ImageUse::Fragment {
                    samples: SampleReads::default(),
                    writer: None,
                },
                Some(ticket),
            )?;
        }
        cache.publish(&geometry, &fragment, code, heap, &ready);
        Ok(ready)
    }
}

#[cfg(test)]
mod tests;
