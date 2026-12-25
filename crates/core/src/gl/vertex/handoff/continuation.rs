//! Continue an offscreen pass across independent ping-pong passes on a second
//! framebuffer. Keep each pass's original queue entry, image leases, wait list
//! and completion token; only the immutable command packets wait to launch.
use super::*;
use std::cell::{Cell, RefCell};

const MAX_SEGMENTS: u8 = 32;

#[derive(Default)]
pub(super) struct Deferred(RefCell<Option<Segment>>, Cell<bool>);

struct Segment {
    main: Retained,
    color: Option<Retained>,
    path: Switches,
}

struct Retained {
    work: FboWorkBox,
    bytes: usize,
    jobs: usize,
    shader_bytes: usize,
    any_large_shader: bool,
    band_stats: Option<(u64, u64)>,
}

/// The current GL context can hold one main pass and the independent
/// color pass that interrupts it. The only accepted transition is a direct
/// return to the main pass. Validate both image reservations on each visit.
#[derive(Clone, Copy)]
struct Switches {
    fbo: u32,
    other: u32,
    returning: bool,
    segments: u8,
}
impl Switches {
    fn start(fbo: u32, other: u32) -> Self {
        Self {
            fbo,
            other,
            returning: false,
            segments: 1,
        }
    }
    fn crosses(self, current: u32, next: u32) -> bool {
        !self.returning && current == self.other && next == self.fbo
    }
    fn expects_color(self, current: u32, next: u32) -> bool {
        self.returning && self.segments == 1 && current == self.other && next == self.fbo
    }
    fn resumes(self, current: u32) -> bool {
        self.returning && current == self.fbo
    }
    fn continue_to(&mut self, next: u32) -> bool {
        self.segments = self.segments.saturating_add(1);
        self.returning = false;
        self.segments < MAX_SEGMENTS && next == self.other
    }
}

fn fail(w: FboWork) {
    release_write_slot(&w.write_slot, false);
    if let Some(slot) = &w.held_slot {
        release_write_slot(slot, false);
    }
    w.worker_slot.finish(WorkerState::Failed);
    w.done.complete(false);
}
fn launch(work: FboWorkBox) -> std::io::Result<()> {
    work.worker_slot.finish(WorkerState::Building);
    if let Err(w) = send_fbo_work(work) {
        fail(w.into_inner());
        return Err(std::io::Error::other("closed pass queue"));
    }
    Ok(())
}

fn same_plane(a: &Plane, b: &Plane) -> bool {
    a.buffer.file_id() == b.buffer.file_id()
        && a.buffer.handle() == b.buffer.handle()
        && a.buffer.mapping().reservation == b.buffer.mapping().reservation
        && a.format == b.format
        && a.stride == b.stride
        && a.offset == b.offset
        && a.samples == b.samples
        && a.size == b.size
        && Arc::ptr_eq(&a.initialized, &b.initialized)
}

fn inputs(packet: &Packet) -> impl Iterator<Item = &crate::gl::texture::Sample> {
    [
        packet.state.texture.as_ref(),
        packet.state.second_texture.as_deref(),
    ]
    .into_iter()
    .flatten()
    .chain(packet.state.extra_textures.iter())
}
#[inline]
fn sample_frozen(s: &crate::gl::texture::Sample, device_id: u64) -> bool {
    !s.is_texel_buffer()
        && (s.host_snapshot()
            || s.gpu_buffer()
                .is_some_and(|b| b.private_image() && b.file_id() == device_id))
}

#[inline]
pub(super) fn packet_frozen(packet: &Packet, device_id: u64) -> bool {
    if packet.copy_rect.is_some() || packet.state.program.reads_tile() {
        return false;
    }
    if let Some(s) = &packet.state.texture
        && !sample_frozen(s, device_id)
    {
        return false;
    }
    if let Some(s) = packet.state.second_texture.as_deref()
        && !sample_frozen(s, device_id)
    {
        return false;
    }
    packet
        .state
        .extra_textures
        .iter()
        .all(|s| sample_frozen(s, device_id))
}

fn outputs_overlap_ids(pass: &Pass, ids: &[u64]) -> bool {
    ids.iter().any(|&id| pass.outputs_contain(id))
}

fn pass_outputs_overlap_other(pass: &Pass, other: &Pass) -> bool {
    let Some(out) = pass.outputs else {
        return true;
    };
    other.outputs_contain(out.color)
        || out.depth.is_some_and(|d| other.outputs_contain(d))
        || pass
            .extra_outputs
            .iter()
            .any(|&id| other.outputs_contain(id))
}

fn pass_held_overlaps_outputs(pass: &Pass, other: &Pass) -> bool {
    pass.extra_held.iter().any(|&id| other.outputs_contain(id))
}

pub(super) fn disjoint(prior: &Pass, next: Outputs) -> bool {
    next.depth.is_none()
        && prior.outputs_independent(next, &[])
        && !prior.reads.contains(&next.color)
        && !prior.extra_held.contains(&next.color)
        && !prior.leases_transferred
        && !prior.superseded
}

// Leave room for both preloads (color + depth) and all per-draw descriptors.
pub(super) fn fits(
    count: usize,
    jobs: usize,
    triangles: usize,
    bytes: usize,
    shader_bytes: usize,
) -> bool {
    let max_draws = if indexed::strict_audit() {
        60
    } else {
        g31_linux::MAX_PACKED_DRAWS - 4
    };
    count <= max_draws
        && jobs <= max_draws
        && triangles <= g31_linux::MAX_MESH_PASS_TRIANGLES - 4
        && bytes <= 8 << 20
        && shader_bytes <= 4 << 20
}

pub(super) struct Incoming<'a> {
    pub(super) dst: &'a Plane,
    pub(super) depth: Option<&'a Plane>,
    pub(super) out: Outputs,
    pub(super) layout: &'a stream::Layout,
    pub(super) target: u32,
    pub(super) elide_zs: bool,
    pub(super) jobs: usize,
    pub(super) shader_bytes: usize,
    pub(super) any_large_shader: bool,
    pub(super) all_frozen: bool,
    pub(super) any_writes_zs_or_stencil: bool,
    pub(super) sampled_ids: &'a [u64],
}

impl Segment {
    fn launch(self) -> std::io::Result<()> {
        // Neither pass may wait on the other. Retire the second token on
        // failure even if the first queue is already closed.
        let result = launch(self.main.work);
        if let Some(color) = self.color {
            if result.is_err() {
                fail(color.work.into_inner());
            } else {
                launch(color.work)?;
            }
        }
        result
    }
}

impl Deferred {
    #[inline(always)]
    pub(super) fn is_active(&self) -> bool {
        self.1.get()
    }
    #[inline]
    fn take_segment(&self) -> Option<Segment> {
        if !self.1.get() {
            return None;
        }
        self.1.set(false);
        self.0.take()
    }
    #[inline]
    fn set_segment(&self, s: Segment) {
        self.0.replace(Some(s));
        self.1.set(true);
    }
    pub(super) fn cancel(&self) {
        if let Some(s) = self.take_segment() {
            fail(s.main.work.into_inner());
            if let Some(color) = s.color {
                fail(color.work.into_inner());
            }
        }
    }
    pub(super) fn dispatch(&self) -> std::io::Result<()> {
        if let Some(s) = self.take_segment() {
            s.launch()?;
        }
        Ok(())
    }
    #[inline]
    pub(super) fn expects_color(&self, current: u32, next: u32) -> bool {
        self.1.get()
            && self
                .0
                .borrow()
                .as_ref()
                .is_some_and(|s| s.color.is_none() && s.path.expects_color(current, next))
    }

    // Only the first crossing gets here. Its original queue entry retains
    // all waits and leases, including a possible earlier writer. A drain
    // during lease acquisition may already have dispatched the main pass.
    pub(super) fn submit_color(
        &self,
        work: FboWorkBox,
        bytes: usize,
        jobs: usize,
        shader_bytes: usize,
        any_large_shader: bool,
        all_frozen: bool,
    ) -> std::io::Result<()> {
        let mut saved = self.0.borrow_mut();
        if let Some(s) = saved.as_mut()
            && s.path.returning
            && s.path.segments == 1
            && s.color.is_none()
            && !work.layout.attached
            && !work.discard_zs
            && work.clears.is_empty()
            && work.dst.buffer.private_image()
            && all_frozen
            && fits(
                work.pending.len(),
                jobs,
                work.layout.operations,
                bytes,
                shader_bytes,
            )
            && work.depth.as_ref().is_none_or(|z| {
                work.elide_zs
                    && z.buffer.private_image()
                    && matches!(
                        work.depth_publish,
                        crate::gl::framebuffer::DepthPublish::Keep
                            | crate::gl::framebuffer::DepthPublish::UniformClear(_, _)
                    )
            })
        {
            work.worker_slot.finish(WorkerState::Parked);
            s.color = Some(Retained {
                work,
                bytes,
                jobs,
                shader_bytes,
                any_large_shader,
                band_stats: None,
            });
            Ok(())
        } else {
            drop(saved);
            launch(work)
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn save(
        &self,
        work: FboWorkBox,
        fbo: u32,
        other: u32,
        bytes: usize,
        jobs: usize,
        shader_bytes: usize,
        any_large_shader: bool,
    ) -> std::io::Result<()> {
        self.dispatch()?;
        let mut work = work;
        let plen = work.pending.len();
        if work.pending.capacity() < 128 && plen < 128 {
            let _ = work.pending.try_reserve(128 - plen);
        }
        let rlen = work.rasters.len();
        if work.rasters.capacity() < 128 && rlen < 128 {
            let _ = work.rasters.try_reserve(128 - rlen);
        }
        work.worker_slot.finish(WorkerState::Parked);
        self.set_segment(Segment {
            main: Retained {
                work,
                bytes,
                jobs,
                shader_bytes,
                any_large_shader,
                band_stats: None,
            },
            color: None,
            path: Switches::start(fbo, other),
        });
        Ok(())
    }
}

impl Drop for Deferred {
    fn drop(&mut self) {
        self.cancel();
    }
}

impl Retained {
    fn knows_waits(&self, c: &Binding) -> bool {
        c.inputs.server_waits.iter().all(|f| {
            self.work
                .server_waits
                .iter()
                .any(|prior| f.id() == prior.id() && f.file_id() == prior.file_id())
        })
    }

    fn can_append(
        &mut self,
        c: &Binding,
        layout: &stream::Layout,
        incoming_jobs: usize,
        incoming_shader_bytes: usize,
        incoming_large_shader: bool,
        rasters: &[g31_linux::RasterState],
    ) -> bool {
        let w = &mut self.work;
        let ops = w.layout.operations + layout.operations;
        if !fits(
            w.pending.len() + c.inputs.pending.len(),
            self.jobs + incoming_jobs,
            ops,
            self.bytes + c.inputs.packet_bytes(),
            self.shader_bytes + incoming_shader_bytes,
        ) {
            return false;
        }
        if self.any_large_shader || incoming_large_shader {
            let (base_longest, base_total) = *self.band_stats.get_or_insert_with(|| {
                g31_linux::Device::scissored_fragment_band_stats(
                    w.dst.size,
                    false,
                    w.pending
                        .iter()
                        .map(|p| (&*p.state.program, p.primitives(), p.raster.scissor_box())),
                )
            });
            let (inc_longest, inc_total) = g31_linux::Device::scissored_fragment_band_stats(
                w.dst.size,
                false,
                c.inputs
                    .pending
                    .iter()
                    .map(|p| (&*p.state.program, p.primitives(), p.raster.scissor_box())),
            );
            if g31_linux::Device::exceeds_scissored_fragment_bands(
                base_longest.max(inc_longest),
                base_total.saturating_add(inc_total),
            ) {
                return false;
            }
        }
        w.pending.try_reserve(c.inputs.pending.len()).is_ok()
            && w.rasters.try_reserve(rasters.len()).is_ok()
    }

    fn commit_append(
        &mut self,
        c: &mut Binding,
        layout: &stream::Layout,
        incoming_jobs: usize,
        incoming_shader_bytes: usize,
        incoming_large_shader: bool,
        rasters: &mut Vec<g31_linux::RasterState>,
    ) {
        let w = &mut self.work;
        if let Some((base_longest, base_total)) = &mut self.band_stats {
            let (inc_longest, inc_total) = g31_linux::Device::scissored_fragment_band_stats(
                w.dst.size,
                false,
                c.inputs
                    .pending
                    .iter()
                    .map(|p| (&*p.state.program, p.primitives(), p.raster.scissor_box())),
            );
            *base_longest = (*base_longest).max(inc_longest);
            *base_total = base_total.saturating_add(inc_total);
        }
        self.bytes += c.inputs.packet_bytes();
        self.jobs += incoming_jobs;
        self.shader_bytes += incoming_shader_bytes;
        self.any_large_shader |= incoming_large_shader;
        w.layout.operations += layout.operations;
        w.pending.append(&mut c.inputs.pending);
        w.rasters.append(rasters);
        c.inputs.submitted(true);
    }
}

fn attach_incoming_reads(
    c: &mut Binding,
    target_ret: &mut Retained,
    mut target_idx: usize,
    mut other_idx: Option<usize>,
    other_worker: Option<&Arc<WorkerSlot>>,
    sampled_ids: &[u64],
) -> std::io::Result<bool> {
    if sampled_ids.is_empty() {
        return Ok(true);
    }
    let target_pass = &c.inputs.detached.0[target_idx];
    if outputs_overlap_ids(target_pass, sampled_ids) {
        return Ok(false);
    }
    if let Some(oi) = other_idx {
        let other_pass = &c.inputs.detached.0[oi];
        if outputs_overlap_ids(other_pass, sampled_ids)
            || sampled_ids
                .iter()
                .any(|id| other_pass.extra_held.contains(id))
        {
            return Ok(false);
        }
    }
    let mut new_sampled = SmallIds::new();
    for &id in sampled_ids {
        if !target_pass.extra_held.contains(&id)
            && !target_ret.work.deferred_skip_ids.contains(&id)
            && !target_pass.reads.contains(&id)
        {
            new_sampled.push(id);
        }
    }
    if new_sampled.is_empty() {
        return Ok(true);
    }
    // Lazily reap already-completed passes only when a newly sampled GPU texture
    // matches an earlier entry in the detached queue.
    let has_in_flight = c.inputs.detached.0.iter().any(|p| {
        p.extra_held.iter().any(|id| new_sampled.contains(id))
            || (!p.leases_transferred && outputs_overlap_ids(p, &new_sampled))
    });
    if has_in_flight {
        if advance(c, 0).is_err() {
            return Err(std::io::Error::other("detached pass failed"));
        }
        let Some(new_ti) = c.inputs.detached.0.iter().position(|p| {
            p.worker
                .as_ref()
                .is_some_and(|w| Arc::ptr_eq(w, &target_ret.work.worker_slot))
        }) else {
            return Ok(false);
        };
        target_idx = new_ti;
        if let Some(ow) = other_worker {
            other_idx = c
                .inputs
                .detached
                .0
                .iter()
                .position(|p| p.worker.as_ref().is_some_and(|w| Arc::ptr_eq(w, ow)));
            if other_idx.is_none() {
                return Ok(false);
            }
        }
    }
    let target_pass = &c.inputs.detached.0[target_idx];
    for (idx, p) in c.inputs.detached.0.iter().enumerate() {
        let touches_held = p.extra_held.iter().any(|id| new_sampled.contains(id));
        let touches_out = !p.leases_transferred && outputs_overlap_ids(p, &new_sampled);
        if !touches_held && !touches_out {
            continue;
        }
        if idx >= target_idx || p.outputs.is_none() {
            return Ok(false);
        }
        if touches_out
            && (pass_outputs_overlap_other(p, target_pass)
                || other_idx
                    .is_some_and(|oi| pass_outputs_overlap_other(p, &c.inputs.detached.0[oi])))
        {
            return Ok(false);
        }
        if touches_held
            && (pass_held_overlaps_outputs(p, target_pass)
                || other_idx
                    .is_some_and(|oi| pass_held_overlaps_outputs(p, &c.inputs.detached.0[oi])))
        {
            return Ok(false);
        }
    }
    let set = match c
        .inputs
        .detached
        .steal_read_chain_inner(&new_sampled, DeferRead::DeferredWriteOnly)
    {
        ReadChain::AllRetired => {
            let target_pass = &mut c.inputs.detached.0[target_idx];
            for &id in new_sampled.iter() {
                if !target_pass.reads.contains(&id) && !target_pass.extra_held.contains(&id) {
                    target_pass.reads.push(id);
                }
            }
            return Ok(true);
        }
        ReadChain::Cannot => return Ok(false),
        ReadChain::Chained(set) => set,
    };
    let ReadSet {
        leases,
        waits: dependencies,
        deferred,
        mut held,
    } = set;
    let mut new_deferred = SmallDeferredReads::default();
    let mut new_skip = SmallIds::new();
    for (slot, ids) in deferred {
        if ids.is_empty() {
            return Ok(false);
        }
        let mut buffers = SmallBufs::default();
        held.extend_from_slice(&ids);
        for &id in ids.iter() {
            if new_sampled.contains(&id) {
                let Some(buffer) = c.inputs.pending.iter().find_map(|p| {
                    inputs(p).find_map(|s| s.gpu_buffer().filter(|b| b.mapping().reservation == id))
                }) else {
                    return Ok(false);
                };
                buffers.push(buffer.clone());
                if !new_skip.contains(&id) {
                    new_skip.push(id);
                }
            }
        }
        new_deferred.push((slot, buffers, ids));
    }
    if !leases.is_empty() || !new_deferred.is_empty() {
        match target_ret.work.held_slot.as_ref() {
            Some(slot) => {
                if !leases.is_empty() {
                    let mut g = slot.lock().unwrap_or_else(|e| e.into_inner());
                    match g.leases.as_mut() {
                        Some(existing) => existing.extend(leases),
                        None => g.leases = Some(leases),
                    }
                }
            }
            None => {
                let slot = new_write_slot((!leases.is_empty()).then_some(leases));
                target_ret.work.held_slot = Some(slot.clone());
                c.inputs.detached.0[target_idx].held_slot = Some(slot);
            }
        }
    }
    if !new_deferred.is_empty() {
        let dst_deferred = target_ret.work.deferred_reads.get_mut();
        for item in new_deferred {
            dst_deferred.push(item);
        }
    }
    for &id in new_skip.iter() {
        if !target_ret.work.deferred_skip_ids.contains(&id) {
            target_ret.work.deferred_skip_ids.push(id);
        }
    }
    for dependency in dependencies {
        if !target_ret
            .work
            .fs_waits
            .iter()
            .any(|other| match (other, &dependency) {
                (WaitSource::Pending(a), WaitSource::Pending(b)) => Arc::ptr_eq(a, b),
                (WaitSource::Ready(a), WaitSource::Ready(b)) => a.id() == b.id(),
                _ => false,
            })
        {
            target_ret.work.fs_waits.push(dependency);
        }
    }
    let target_pass = &mut c.inputs.detached.0[target_idx];
    for &id in held.iter() {
        if !target_pass.extra_held.contains(&id) {
            target_pass.extra_held.push(id);
        }
        target_pass.reads.retain(|&r| r != id);
    }
    for &id in new_sampled.iter() {
        if !target_pass.extra_held.contains(&id) && !target_pass.reads.contains(&id) {
            target_pass.reads.push(id);
        }
    }
    Ok(true)
}

// Called after the usual array, program, raster, image and band admission.
// No observations or server waits may be crossed. In the intervening pass
// only one independent color plane is writable and every sampled image is
// disjoint from both retained passes' outputs.
pub(super) fn resume(
    c: &mut Binding,
    incoming: Incoming<'_>,
    rasters: &mut Vec<g31_linux::RasterState>,
) -> std::io::Result<bool> {
    let Some(mut s) = c.inputs.detached.1.take_segment() else {
        return Ok(false);
    };
    let Incoming {
        dst,
        depth,
        out,
        layout,
        target,
        elide_zs,
        jobs,
        shader_bytes,
        any_large_shader,
        all_frozen,
        any_writes_zs_or_stencil,
        sampled_ids,
    } = incoming;
    let Some(main_idx) = c.inputs.detached.0.iter().rposition(|p| {
        p.worker
            .as_ref()
            .is_some_and(|worker| Arc::ptr_eq(worker, &s.main.work.worker_slot))
    }) else {
        s.launch()?;
        return Ok(false);
    };
    let color_idx = s.color.as_ref().and_then(|color| {
        c.inputs.detached.0.iter().rposition(|p| {
            p.worker
                .as_ref()
                .is_some_and(|worker| Arc::ptr_eq(worker, &color.work.worker_slot))
        })
    });
    if s.color.is_some() && color_idx.is_none() {
        s.launch()?;
        return Ok(false);
    }
    // Never move a newer server dependency ahead of an older draw.
    let neutral = c.inputs.clear.is_none()
        && !c.inputs.reset_zs
        && !c.inputs.discard_zs
        && c.inputs.clears.is_empty()
        && s.main.knows_waits(c)
        && Arc::strong_count(&c.objects) == 2
        && dst.buffer.private_image()
        && all_frozen;
    if neutral
        && s.path.crosses(c.frames.draw_name(), target)
        && out.depth.is_none()
        && !layout.attached
        && !outputs_overlap_ids(&c.inputs.detached.0[main_idx], sampled_ids)
        && !sampled_ids
            .iter()
            .any(|id| c.inputs.detached.0[main_idx].extra_held.contains(id))
        && disjoint(&c.inputs.detached.0[main_idx], out)
    {
        let main_worker = s.main.work.worker_slot.clone();
        let appended = if let Some(color) = &mut s.color {
            let ci = color_idx.unwrap();
            // Even an unused depth attachment must retain its identity. A
            // different backing image or a changed wait set closes both passes.
            let same_depth = match (&color.work.depth, depth) {
                (None, None) => true,
                (Some(a), Some(b)) => same_plane(a, b) && b.buffer.private_image(),
                _ => false,
            };
            if !same_depth
                || color.work.elide_zs != elide_zs
                || !same_plane(&color.work.dst, dst)
                || !color.knows_waits(c)
                || !color.can_append(c, layout, jobs, shader_bytes, any_large_shader, rasters)
            {
                s.launch()?;
                return Ok(false);
            }
            let attached = match attach_incoming_reads(
                c,
                color,
                ci,
                Some(main_idx),
                Some(&main_worker),
                sampled_ids,
            ) {
                Ok(ok) => ok,
                Err(e) => {
                    fail(s.main.work.into_inner());
                    if let Some(col) = s.color {
                        fail(col.work.into_inner());
                    }
                    return Err(e);
                }
            };
            if !attached {
                s.launch()?;
                return Ok(false);
            }
            color.commit_append(c, layout, jobs, shader_bytes, any_large_shader, rasters);
            true
        } else {
            false
        };
        s.path.returning = true;
        c.inputs.detached.1.set_segment(s);
        return Ok(appended);
    }
    let same_depth = match (&s.main.work.depth, depth) {
        (None, None) => true,
        (Some(a), Some(b)) => same_plane(a, b) && b.buffer.private_image(),
        _ => false,
    };
    let compatible = neutral
        && s.path.resumes(c.frames.draw_name())
        && same_plane(&s.main.work.dst, dst)
        && same_depth
        && s.main.work.layout.attached == layout.attached
        && s.main.work.elide_zs == elide_zs
        && s.main.work.layout.has_depth == layout.has_depth
        && s.main.work.layout.has_stencil == layout.has_stencil
        && (!s.main.work.depth_only_restore || !any_writes_zs_or_stencil);
    if compatible
        && s.main
            .can_append(c, layout, jobs, shader_bytes, any_large_shader, rasters)
    {
        let color_worker = s.color.as_ref().map(|col| col.work.worker_slot.clone());
        let attached = match attach_incoming_reads(
            c,
            &mut s.main,
            main_idx,
            color_idx,
            color_worker.as_ref(),
            sampled_ids,
        ) {
            Ok(ok) => ok,
            Err(e) => {
                fail(s.main.work.into_inner());
                if let Some(col) = s.color {
                    fail(col.work.into_inner());
                }
                return Err(e);
            }
        };
        if attached {
            s.main
                .commit_append(c, layout, jobs, shader_bytes, any_large_shader, rasters);
            if s.path.continue_to(target) {
                c.inputs.detached.1.set_segment(s);
            } else {
                s.launch()?;
            }
            return Ok(true);
        }
    }
    s.launch()?;
    Ok(false)
}

pub(super) fn may_save(
    work: &FboWork,
    bytes: usize,
    jobs: usize,
    shader_bytes: usize,
    all_frozen: bool,
    c: &Binding,
) -> bool {
    // The session and its binding hold two references to an unshared namespace.
    // Imported or exported planes cannot defer submission across a switch.
    let depth_ok = if work.layout.attached {
        !work.elide_zs
            && work
                .depth
                .as_ref()
                .is_some_and(|p| p.buffer.private_image())
    } else if super::mt_app_heavy() {
        work.depth.as_ref().is_none_or(|z| {
            work.elide_zs
                && z.buffer.private_image()
                && matches!(
                    work.depth_publish,
                    crate::gl::framebuffer::DepthPublish::Keep
                        | crate::gl::framebuffer::DepthPublish::UniformClear(_, _)
                )
        })
    } else {
        work.depth.as_ref().is_some_and(|z| {
            work.elide_zs
                && z.buffer.private_image()
                && matches!(
                    work.depth_publish,
                    crate::gl::framebuffer::DepthPublish::Keep
                        | crate::gl::framebuffer::DepthPublish::UniformClear(_, _)
                )
        })
    };
    !work.discard_zs
        && work.clears.is_empty()
        && Arc::strong_count(&c.objects) == 2
        && work.dst.buffer.private_image()
        && depth_ok
        && all_frozen
        && fits(
            work.pending.len(),
            jobs,
            work.layout.operations,
            bytes,
            shader_bytes,
        )
}

#[cfg(test)]
mod tests {
    use super::{MAX_SEGMENTS, Switches};
    #[test]
    fn a_switch_must_return_directly_to_the_original_target() {
        let mut path = Switches::start(7, 11);
        assert!(!path.resumes(7));
        assert!(!path.expects_color(11, 7));
        assert!(!path.crosses(11, 0));
        assert!(!path.crosses(8, 7));
        assert!(!path.crosses(11, 8));
        assert!(path.crosses(11, 7));
        path.returning = true;
        assert!(path.expects_color(11, 7));
        assert!(!path.expects_color(11, 8));
        assert!(!path.crosses(11, 7));
        assert!(!path.resumes(11));
        assert!(path.resumes(7));
        assert!(!path.continue_to(19));
    }
    #[test]
    fn segment_limit_forces_submission() {
        let mut path = Switches::start(7, 11);
        for segment in 2..=MAX_SEGMENTS {
            assert!(path.crosses(11, 7));
            path.returning = true;
            assert_eq!(path.expects_color(11, 7), segment == 2);
            assert!(path.resumes(7));
            assert_eq!(path.continue_to(11), segment < MAX_SEGMENTS);
        }
    }
}
