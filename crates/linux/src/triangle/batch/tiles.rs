//! Large single-sample fragment workloads can cover a pass using
//! disjoint JS0 tile rows and the same JS1 polygon list.
use super::*;
mod opaque;
use crate::{ColorAttachment, ColorLoad, RenderOp};
pub(in crate::triangle) use opaque::OpaqueBands;
pub use opaque::OpaqueBudget;

// An embedded constant consumes instruction storage even though it does
// not count as an ALU tuple. Keep the larger cost for both admission and
// subdivision so a smaller tuple count cannot disable long-job protection.
pub(super) fn fragment_cost(p: &Program) -> usize {
    let words = p
        .fragment_end()
        .saturating_sub(p.fragment_entry())
        .saturating_sub(g31_bifrost::isa::PREFETCH_PADDING)
        / 16;
    words
        .saturating_add(p.reused_literals())
        .saturating_add(p.saved_sample_words())
        .saturating_add(p.fragment_schedule().saved_words())
        .max(p.fragment_tuples())
}

/// How often one draw covers a tile at most, as far as the cost goes.
const MESH_LAYERS: usize = 4;

fn scissor_tiles([width, height]: [u32; 2], flip_y: bool, scissor: Option<[i32; 4]>) -> u64 {
    let Some([x, y, w, h]) = scissor else {
        return u64::from(width.div_ceil(16)) * u64::from(height.div_ceil(16));
    };
    let span = |start: i64, len: i32, extent: u32| {
        let lo = start.clamp(0, i64::from(extent)) as u32;
        let hi = (start + i64::from(len)).clamp(0, i64::from(extent)) as u32;
        if hi <= lo {
            0
        } else {
            u64::from(hi.div_ceil(16) - lo / 16)
        }
    };
    let y = if flip_y {
        i64::from(height) - i64::from(y) - i64::from(h)
    } else {
        i64::from(y)
    };
    span(i64::from(x), w, width) * span(y, h, height)
}

fn clear_batch_budget() -> u64 {
    if strict_audit() {
        ROW_BUDGET
    } else {
        // Release clear-separated passes enable hardware FPK so occluded
        // earlier frames are killed inside the tile buffer; allow coalescing
        // up to 24 frames/FBO cleanly into one JS0 pass without splitting.
        1 << 22
    }
}

fn clear_fragment_cost(p: &Program) -> usize {
    if !strict_audit() && p.fast_scheduled() {
        return (p
            .fragment_end()
            .saturating_sub(p.fragment_entry())
            .saturating_sub(g31_bifrost::isa::PREFETCH_PADDING)
            / 16)
            .max(1);
    }
    fragment_cost(p)
}

impl Device {
    /// A single fragment job must fit the entire merged pass. Charge
    /// every primitive, including the two triangles per intervening clear.
    /// The retained row path proves its complete schedule separately.
    pub fn fits_clear_batch<'a>(
        size: [u32; 2],
        draws: impl Iterator<Item = (&'a Program, usize)>,
        clears: usize,
    ) -> bool {
        let cost =
            |p: &Program| (clear_fragment_cost(p) + g31_bifrost::isa::PREFETCH_PADDING / 16) as u64;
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
            }) <= clear_batch_budget()
    }

    /// Conservatively count full-coverage primitives before choosing a submit
    /// path. A long shader that exceeds one job must never fall back to a
    /// monolithic JS0, even when a pass needs unsupported state.
    pub fn needs_fragment_bands<'a>(
        size: [u32; 2],
        draws: impl Iterator<Item = (&'a Program, usize)>,
    ) -> bool {
        Self::needs_scissored_fragment_bands(size, false, draws.map(|(p, n)| (p, n, None)))
    }

    /// Compute `(max_fragment_cost, total_tile_weighted_cost)` for a slice of
    /// scissored draws so incremental continuation appends do not rescan prior
    /// segments in O(N^2). The triangles of a mesh lie beside each other, and
    /// only a few behind each other.
    pub fn scissored_fragment_band_stats<'a>(
        size: [u32; 2],
        flip_y: bool,
        draws: impl Iterator<Item = (&'a Program, usize, Option<[i32; 4]>)>,
    ) -> (u64, u64) {
        let mut total = 0u64;
        let mut longest = 0u64;
        let mut last: Option<(&Program, u64)> = None;
        for (p, count, scissor) in draws {
            // Most draws have the program of the one before.
            let known = last.filter(|(old, _)| std::ptr::eq(*old, p));
            let (_, n) = *last.insert(known.unwrap_or_else(|| (p, fragment_cost(p) as u64)));
            longest = longest.max(n);
            let tiles = scissor_tiles(size, flip_y, scissor);
            let layers = count.min(MESH_LAYERS) as u64;
            total = total.saturating_add(n.saturating_mul(layers).saturating_mul(tiles));
        }
        (longest, total)
    }

    pub fn exceeds_scissored_fragment_bands(longest: u64, total: u64) -> bool {
        let (min_longest, budget) = if strict_audit() {
            (1024, ROW_BUDGET)
        } else {
            (4096, 1 << 22)
        };
        longest >= min_longest && total > budget
    }

    /// Charge every tile intersecting each draw's scissor, including partial
    /// edge tiles. A pass already restricted by the caller can then retain
    /// normal Keep/clear semantics without repartitioning the whole target.
    /// This is admission only. The full viewport and draw state are unchanged.
    pub fn needs_scissored_fragment_bands<'a>(
        size: [u32; 2],
        flip_y: bool,
        draws: impl Iterator<Item = (&'a Program, usize, Option<[i32; 4]>)>,
    ) -> bool {
        let (longest, total) = Self::scissored_fragment_band_stats(size, flip_y, draws);
        Self::exceeds_scissored_fragment_bands(longest, total)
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
                || !d.fits(dst.size)?)
        {
            return Err(invalid("invalid tiled depth attachment"));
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
        plan.color_layout = dst.buffer.storage_layout();
        plan.target_formats[0] = dst.buffer.target_format();
        if plan.color_layout.is_afbc() {
            plan.output_bytes = u64::from(
                g31_bifrost::afbc_tiled_layout(dst.size, 4)
                    .map_err(io::Error::other)?
                    .total_bytes,
            );
        }
        plan.depth = depth.map(DepthInfo::from);
        plan.output_offset = offset;
        for (i, (state, op)) in plan.states.iter_mut().zip(ops).enumerate() {
            let RenderOp::Draw(draw) = op else {
                return Err(invalid("missing tiled state"));
            };
            draw.validate_extra()?;
            if let Some(rows) = draw.extra {
                if plan.extra.is_empty() {
                    plan.extra
                        .try_reserve_exact(ops.len())
                        .map_err(io::Error::other)?;
                    plan.extra.resize(ops.len(), None);
                }
                plan.extra[i] = Some(rows);
            }
            draw.state
                .validate_raster(dst.size, depth.is_some())
                .map_err(io::Error::other)?;
            *state = draw.state;
        }
        plan.link_blends()?;
        plan.prepare_tls(self.info())?;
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
            || (d.extra.is_some() && (!p.is_general() || p.general_attributes().len() > 4))
            || d.occlusion.is_some()
            || d.state.primitive != crate::Primitive::Triangles
            || p.sampler().is_some()
            || p.polygon_input()
            || p.output_mask() != 1
            || p.dual_source()
            || p.writes_point_size()
            || p.clip_distance_mask() != 0
            || p.restores_depth()
            || p.writes_depth()
            || p.reads_tile()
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
        .ok_or_else(|| invalid("fragment tile cost overflow"))?;
    let rows = ROW_BUDGET
        .checked_div(per_row)
        .filter(|n| *n != 0)
        .ok_or_else(|| invalid("fragment row exceeds partition budget"))?;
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
    aux: Vec<u8>,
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
    let mut packet = plan.encode(
        Addresses {
            geometry: geometry.gpu_va,
            fragment: fragment.gpu_va,
            code: code.gpu_va,
            heap: heap.gpu_va,
            target: dst.gpu_va,
        },
        features,
    )?;
    plan.bind_tls(&mut packet, geometry)?;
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
            .ok_or_else(|| invalid("partition address overflow"))?;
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
        draws: std::mem::take(&mut packet.draws),
        aux: std::mem::take(&mut packet.aux),
        fragments,
        vertex: vertex.ok_or_else(|| invalid("empty fragment schedule"))?,
        jobs,
    })
}

impl Partition {
    fn upload_geometry(&self, geometry: &Buffer) -> io::Result<()> {
        let bytes = self.draws.as_flattened();
        geometry.write(0, bytes)?;
        if !self.aux.is_empty() {
            geometry.write(bytes.len() as u64, &self.aux)?;
        }
        Ok(())
    }

    // Fail before JS1 if any later root would consume a different BO,
    // generation, address, extent or synchronization domain. The submit
    // path independently repeats the same check at each ioctl boundary.
    fn verify_pins(&self, file: u64, pins: &[&Buffer], vertex_end: usize) -> io::Result<()> {
        let mut maps = Vec::new();
        maps.try_reserve_exact(pins.len())
            .map_err(io::Error::other)?;
        maps.extend(pins.iter().map(|bo| bo.mapping()));
        maps[..vertex_end].sort_unstable_by_key(|m| m.handle);
        crate::submit::validate(&self.vertex, file, &maps[..vertex_end])?;
        maps.sort_unstable_by_key(|m| m.handle);
        for job in &self.jobs {
            crate::submit::validate(job, file, &maps)?;
        }
        Ok(())
    }

    // Reserve the full chain before uploading or issuing anything. After
    // JS1 acceptance a failed prefix is never retried or published.
    fn issue<T, F>(
        &self,
        mut reserve: impl FnMut() -> io::Result<T>,
        upload: impl FnOnce() -> io::Result<()>,
        mut submit: impl FnMut(&CheckedChain<'_>, T, Option<&F>) -> io::Result<F>,
    ) -> io::Result<F> {
        let vt = reserve()?;
        let mut tickets = Vec::new();
        tickets
            .try_reserve_exact(self.jobs.len())
            .map_err(io::Error::other)?;
        for _ in &self.jobs {
            tickets.push(reserve()?);
        }
        upload()?;
        let mut ready = submit(&self.vertex, vt, None)?;
        for (job, ticket) in self.jobs.iter().zip(tickets) {
            ready = submit(job, ticket, Some(&ready))?;
        }
        Ok(ready)
    }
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
        self.issue_partition(plan, bands, dst, None, depth)
            .map(|job| job.finish)
    }

    // Only the caller of this internal entry can establish that there are
    // no external commands or input fences. The final graph validates the
    // clear pairs, every bound and each relocated framebuffer independently.
    pub(super) fn submit_bands(
        &self,
        plan: &Plan<'_>,
        rows: Rows,
        dst: &Buffer,
        textures: &[&Buffer],
        depth: Option<&Buffer>,
    ) -> io::Result<super::super::Submitted> {
        self.check_bands(plan, rows, dst, textures, depth)?;
        self.issue_partition(plan, rows, dst, Some(textures), depth)
    }

    fn check_bands(
        &self,
        plan: &Plan<'_>,
        rows: Rows,
        dst: &Buffer,
        textures: &[&Buffer],
        depth: Option<&Buffer>,
    ) -> io::Result<()> {
        let local =
            |bo: &Buffer| bo.file_id() == self.id() && bo.transfer_data() && !bo.is_imported();
        if !(2..crate::submit::SINGLE).contains(&(rows.jobs() as usize))
            || !plan.forward.bound_work
            || plan.forward.bands.and_then(|budget| budget.rows()) != Some(rows)
            || !pool::ordered_plan(plan)
            || !plan.extra.is_empty()
            || !plan.sampled_planes.is_empty()
            || !local(dst)
            || !plan.output_offset.is_multiple_of(64)
            || u64::from(plan.output_offset)
                .checked_add(plan.output_bytes)
                .is_none_or(|end| end > dst.size())
            || plan.depth.map(|z| z.mapping) != depth.map(Buffer::mapping)
        {
            return Err(invalid("invalid ordered tile pass"));
        }
        if let (Some(z), Some(bo)) = (plan.depth, depth)
            && (!local(bo)
                || bo.shares_image(dst)
                || !(0.0..=1.0).contains(&z.depth)
                || z.surface()?.bytes
                    < u64::from(crate::triangle::pass::plane_bytes(
                        plan.draws[0].triangle.size,
                        z.stride,
                        z.format.bytes(),
                    )?))
        {
            return Err(invalid("invalid ordered tile depth"));
        }
        if textures.iter().any(|bo| {
            !local(bo) || bo.shares_image(dst) || depth.is_some_and(|z| bo.shares_image(z))
        }) || plan
            .textures
            .iter()
            .flatten()
            .chain(plan.secondary.iter().flatten().copied())
            .any(|t| t.shared() || t.texels().is_some())
        {
            return Err(invalid("expected private ordered tile textures"));
        }
        Ok(())
    }

    fn issue_partition(
        &self,
        plan: &Plan<'_>,
        bands: Rows,
        dst: &Buffer,
        ordered: Option<&[&Buffer]>,
        depth: Option<&Buffer>,
    ) -> io::Result<super::super::Submitted> {
        drop_checksums(plan.written(dst, depth));
        let pool::Scratch {
            geometry,
            fragment,
            code,
            heap,
            cache,
        } = pool::acquire_tiled(self, plan, bands.jobs(), ordered.is_some())?;
        let textures = ordered.unwrap_or_default();
        if !strict_audit() {
            let mut packet = plan.encode(
                Addresses {
                    geometry: geometry.gpu_va(),
                    fragment: fragment.gpu_va(),
                    code: code.gpu_va(),
                    heap: heap.gpu_va(),
                    target: dst.gpu_va(),
                },
                self.info().tiler_features,
            )?;
            plan.bind_tls(&mut packet, geometry.mapping())?;
            let stride = plan.fragment_bytes();
            let len = stride * bands.jobs() as usize;
            if len as u64 > fragment.size() {
                return Err(invalid("short partition storage"));
            }
            let mut fragments = Vec::new();
            fragments.try_reserve_exact(len).map_err(io::Error::other)?;
            let mut vt_bos: Vec<&Buffer> = vec![&geometry, &code, &heap];
            unique_bos(&mut vt_bos);
            let vt_maps: Vec<Mapping> = vt_bos.iter().map(|b| b.mapping()).collect();
            let vertex = CheckedChain::from_mappings(self.id(), geometry.gpu_va(), false, &vt_maps)
                .map_err(io::Error::other)?;
            let mut fs_bos: Vec<&Buffer> =
                Vec::with_capacity(5 + usize::from(depth.is_some()) + textures.len());
            fs_bos.push(&geometry);
            fs_bos.push(&fragment);
            fs_bos.push(&code);
            fs_bos.push(&heap);
            fs_bos.push(dst);
            if let Some(z) = depth {
                fs_bos.push(z);
            }
            fs_bos.extend_from_slice(textures);
            unique_bos(&mut fs_bos);
            let fs_maps: Vec<Mapping> = fs_bos.iter().map(|b| b.mapping()).collect();
            let mut jobs = Vec::with_capacity(bands.jobs() as usize);
            for i in 0..bands.jobs() {
                let offset = fragments.len();
                let gpu = fragment
                    .gpu_va()
                    .checked_add(offset as u64)
                    .ok_or_else(|| invalid("partition address overflow"))?;
                fragments.extend_from_slice(&packet.fragment[..stride]);
                let f = &mut fragments[offset..];
                bands
                    .bind_at(i, fragment.gpu_va(), gpu, f)
                    .map_err(io::Error::other)?;
                jobs.push(
                    CheckedChain::from_mappings(self.id(), gpu, false, &fs_maps)
                        .map_err(io::Error::other)?,
                );
            }
            let sealed = Partition {
                draws: std::mem::take(&mut packet.draws),
                aux: std::mem::take(&mut packet.aux),
                fragments,
                vertex,
                jobs,
            };
            let finish = sealed.issue(
                || self.reserve_job(),
                || {
                    sealed.upload_geometry(&geometry)?;
                    fragment.write(0, &sealed.fragments)?;
                    if !cache.code_hit() {
                        plan.write_code(&code)?;
                    }
                    Ok(())
                },
                |proof, ticket, prior| match prior {
                    None => self.submit_reserved(
                        proof,
                        &vt_bos,
                        &[],
                        Stage::VertexTiler,
                        ImageUse::None,
                        Some(ticket),
                    ),
                    Some(ready) => self.submit_reserved(
                        proof,
                        &fs_bos,
                        &[ready],
                        Stage::Fragment,
                        ImageUse::Fragment {
                            samples: SampleReads::default(),
                            writer: None,
                        },
                        Some(ticket),
                    ),
                },
            )?;
            cache.publish(&geometry, &fragment, code, heap, &finish);
            return Ok(super::super::Submitted {
                geometry,
                fragment,
                finish,
            });
        }
        let sealed = partition(
            plan,
            bands,
            [&geometry, &fragment, &code, &heap, dst].map(Buffer::mapping),
            self.info().tiler_features,
        )?;
        let fixed = [
            &geometry,
            &code,
            &heap,
            &fragment,
            dst,
            depth.unwrap_or(dst),
        ];
        let fixed = &fixed[..5 + usize::from(depth.is_some())];
        let mut sampled = Vec::new();
        let vertex_end = 3 + textures.len();
        let pins = if textures.is_empty() {
            fixed
        } else {
            sampled
                .try_reserve_exact(fixed.len() + textures.len())
                .map_err(io::Error::other)?;
            sampled.extend_from_slice(&fixed[..3]);
            sampled.extend_from_slice(textures);
            sampled.extend_from_slice(&fixed[3..]);
            &sampled
        };
        if ordered.is_some() {
            sealed.verify_pins(self.id(), pins, vertex_end)?;
        }
        let finish = sealed.issue(
            || self.reserve_job(),
            || {
                sealed.upload_geometry(&geometry)?;
                fragment.write(0, &sealed.fragments)?;
                if !cache.code_hit() {
                    plan.write_code(&code)?;
                }
                Ok(())
            },
            |proof, ticket, prior| match prior {
                None => self.submit_reserved(
                    proof,
                    &pins[..vertex_end],
                    &[],
                    Stage::VertexTiler,
                    ImageUse::None,
                    Some(ticket),
                ),
                Some(ready) => self.submit_reserved(
                    proof,
                    pins,
                    &[ready],
                    Stage::Fragment,
                    ImageUse::Fragment {
                        samples: SampleReads::default(),
                        writer: None,
                    },
                    Some(ticket),
                ),
            },
        )?;
        cache.publish(&geometry, &fragment, code, heap, &finish);
        Ok(super::super::Submitted {
            geometry,
            fragment,
            finish,
        })
    }
}

#[cfg(test)]
mod tests;
