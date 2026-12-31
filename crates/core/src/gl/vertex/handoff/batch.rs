//! Coalesce only independent, fully initialized local framebuffers.  The
//! first clear becomes the attachment load.  Each later clear remains a
//! draw at its exact position, even if a subsequent draw covers it.
use super::*;
use crate::gl::{framebuffer::acquire_writes, texture::Prepared};
use g31_linux::{ColorLoad, DepthStencil, Fence, ImageWrite, RectClear, RenderOp, StreamPermit};
use std::cell::{Cell, RefCell};
use std::num::NonZeroU32;
mod bands;
mod burst;
mod lane;
use lane::Lane;

type History = burst::Burst<Cost>;
use burst::Bound;

const LOST: u32 = 0x507;
const MAX_BYTES: usize = 2 << 20;
const MAX_TRIANGLES: usize = 128;

// Only the current context owner touches these slots. Texture capture
// has an immutable binding, but must publish a pending render-to-texture
// result before it can materialize an image. Take the slots before I/O.
#[derive(Default)]
pub(in crate::gl::vertex) struct OpenBatches {
    slots: RefCell<Vec<Lane>>,
    meshes: RefCell<Vec<MeshLane>>,
    mesh_stream_skip: Cell<u8>,
    band_limit: Cell<Option<NonZeroU32>>,
    failed: Cell<bool>,
    // Move the bounded prediction state between captures. Allocating
    // target metadata is allowed only before transferring pending draws.
    history: Cell<Option<History>>,
}

struct MeshLane {
    target: Target,
    device: Device,
    color: Plane,
    depth: Option<Plane>,
    mesh: Arc<g31_linux::IndexedMesh>,
    program: Arc<g31_compiler::graphics::Program>,
    state: g31_linux::RasterState,
    max_frames: usize,
    frames: Vec<(RectClear, Vec<f32>)>,
    write: Vec<ImageWrite>,
    fs_wait: Option<Fence>,
}

impl MeshLane {
    fn submit(self) -> Result<Pass> {
        let target = stream::color(&self.color);
        let first = self.frames[0].0;
        let ds = self.depth.as_ref().map(|p| DepthStencil {
            format: g31_linux::DepthFormat::D24S8,
            offset: 0,
            buffer: &p.buffer,
            stride: p.stride,
            clear_depth: first.depth.unwrap_or(1.0),
            clear_stencil: first.stencil.map_or(0, |(v, _)| v),
        });
        let fs_wait = self.fs_wait.as_ref();
        let fence = if self.frames.len() == 1 {
            match self
                .device
                .try_submit_indexed_fast(
                    &self.mesh,
                    &self.program,
                    &self.frames[0].1,
                    self.state,
                    target,
                    0,
                    first.color,
                    ds,
                    fs_wait,
                )
                .map_err(|_| LOST)?
            {
                Some(fence) => fence,
                None => {
                    let one = [g31_linux::MeshFrame {
                        clear: first,
                        uniforms: &self.frames[0].1,
                    }];
                    self.device
                        .submit_indexed_coalesced(
                            &self.mesh,
                            &self.program,
                            self.state,
                            target,
                            0,
                            ds,
                            &one,
                            fs_wait,
                        )
                        .map_err(|_| LOST)?
                }
            }
        } else {
            let refs: Vec<g31_linux::MeshFrame<'_>> = self
                .frames
                .iter()
                .map(|(clear, uniforms)| g31_linux::MeshFrame {
                    clear: *clear,
                    uniforms,
                })
                .collect();
            self.device
                .submit_indexed_coalesced(
                    &self.mesh,
                    &self.program,
                    self.state,
                    target,
                    0,
                    ds,
                    &refs,
                    fs_wait,
                )
                .map_err(|_| LOST)?
        };
        let (token, done) = running::Running::pair();
        let write_slot: WriteSlot = super::new_write_slot(Some(self.write));
        let slot_cb = write_slot.clone();
        if let Some(z) = &self.depth {
            let stencil = self.state.stencil.is_some()
                || self
                    .frames
                    .last()
                    .is_some_and(|(clear, _)| clear.stencil.is_some_and(|(v, _)| v != 0));
            z.initialized
                .publish(crate::gl::framebuffer::DepthPublish::Materialized, stencil);
        }
        let pass_fence = fence.clone();
        fence.on_complete(move |ok| {
            super::release_write_slot(&slot_cb, ok);
            done(ok);
        });
        Ok(Pass {
            token,
            outputs: Some(self.target.outputs),
            extra_outputs: SmallIds::new(),
            fence: Some(pass_fence),
            write_slot: Some(write_slot),
            held_slot: None,
            worker: None,
            extra_held: SmallIds::new(),
            reads: SmallIds::new(),
            leases_transferred: false,
            deferred_write: false,
            held_deferred_steal: false,
            superseded: false,
        })
    }
}

impl OpenBatches {
    pub(super) fn has_slots(&self) -> bool {
        !self.slots.borrow().is_empty()
    }

    pub(super) fn pending(&self) -> bool {
        self.failed.get() || !self.slots.borrow().is_empty() || !self.meshes.borrow().is_empty()
    }

    pub(super) fn submit(&self, boundary: bool) -> Result<Queue> {
        if self.failed.get() {
            return Err(LOST);
        }
        if boundary {
            self.mesh_stream_skip.set(0);
        }
        // An internal split keeps the tentative history in append().
        // Leave nothing here if submitting the prefix fails, or if the
        // new draw has to fall back before acquiring its write leases.
        let prior = self.history.take();
        let mut queue = Queue::default();
        let slots = self.slots.take();
        let meshes = self.meshes.take();
        let limit = self
            .band_limit
            .take()
            .filter(|_| lane::room_for_clears(&slots));
        for batch in slots {
            queue.push(batch.submit(limit)?);
        }
        for mesh in meshes {
            queue.push(mesh.submit()?);
        }
        if boundary && let Some(mut history) = prior {
            history.seal();
            self.history.set(Some(history));
        }
        Ok(queue)
    }

    pub(super) fn finish(&self) -> Result<()> {
        self.submit(true)
            .and_then(|q| q.wait_all().map_err(|_| LOST))
            .inspect_err(|_| self.failed.set(true))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Target {
    outputs: Outputs,
    generation: u64,
    depth_generation: Option<u64>,
    size: [u32; 2],
    offset: u32,
    stride: u32,
    aspects: (bool, bool),
}

enum Action {
    Begin,
    Append(usize),
    Continue(usize),
    Drain,
}

fn select(targets: impl Iterator<Item = Target>, next: Target, retain: bool) -> Action {
    let mut count = 0;
    let mut latest = None;
    for (i, previous) in targets.enumerate() {
        if previous == next {
            // Older segments are sealed, even when they have room for
            // this particular draw. Each target belongs to just one lane.
            latest = Some(i);
        } else if !previous.outputs.independent(next.outputs) {
            return Action::Drain;
        }
        count += 1;
    }
    if let Some(i) = latest {
        Action::Append(i)
    } else if count < 2 || retain && count < lane::MAX_TARGETS {
        Action::Begin
    } else {
        Action::Drain
    }
}

#[derive(Default)]
struct Draws {
    clear_pool: bool,
    clear_work: bool,
    clip_budget: bool,
    corner_budget: bool,
    packets: Vec<Packet>,
    images: Vec<Option<Prepared>>,
    // Indices count triangles, before inserting the intermediate clears.
    clears: Vec<(usize, RectClear)>,
    triangles: usize,
    bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Cost {
    ordinary: u64,
    clipped: u64,
    corners: u64,
    triangles: usize,
    packets: usize,
    bytes: usize,
}

impl Cost {
    fn estimate(size: [u32; 2], inputs: &Inputs, corners: bool) -> Option<(Self, [usize; 3])> {
        let mut ordinary = g31_linux::OpaqueBudget::new(size, 1)?;
        let mut clipped = if corners {
            g31_linux::OpaqueBudget::with_corner_tiles(size, 1)?
        } else {
            g31_linux::OpaqueBudget::new(size, 1)?
        };
        clipped.clip_to_framebuffer();
        for p in &inputs.pending {
            let state = eligible_raster(size, p)?;
            if !ordinary.include(&p.state.program, &state, &p.vertices)
                || !clipped.include(&p.state.program, &state, &p.vertices)
            {
                return None;
            }
        }
        let (normal_work, normal_capacity) = ordinary.repeat_estimate()?;
        let (clipped_work, clip_capacity) = clipped.without_corner_estimate()?;
        let (corner_work, corner_capacity) = clipped.repeat_estimate()?;
        let cost = Self {
            ordinary: normal_work,
            clipped: clipped_work,
            corners: corner_work,
            triangles: inputs.operation_count(),
            packets: inputs.pending.len(),
            bytes: inputs.packet_bytes(),
        };
        let cap = ((MAX_TRIANGLES + 2) / cost.triangles.checked_add(2)?)
            .min(g31_linux::MAX_PACKED_DRAWS.checked_div(cost.packets)?)
            .min(MAX_BYTES.checked_div(cost.bytes)?);
        let limits = [normal_capacity, clip_capacity, corner_capacity];
        Some((cost, limits.map(|limit| limit.min(cap))))
    }
}

fn eligible_raster(size: [u32; 2], p: &Packet) -> Option<g31_linux::RasterState> {
    if p.mesh()
        || p.generated.is_some()
        || p.occlusion.is_some()
        || p.raster.expands()
        || p.position_z.is_some()
        || p.position_w.is_some()
        || p.blend0() != g31_linux::BlendMode::Replace
    {
        return None;
    }
    let mut state = p.raster.resolve(size[1], false, true).ok()?;
    p.raster.samples.apply(&mut state, 0);
    Some(state)
}

fn packed_quad_packet(p: &Packet) -> bool {
    if cfg!(any(test, debug_assertions)) {
        return false;
    }
    let prog = &p.state.program;
    let n = p.primitives();
    (2..=g31_linux::MAX_PACKED_TRIANGLES).contains(&n)
        && p.per_instance == n
        && !p.mesh()
        && p.indexed.is_none()
        && p.occlusion.is_none()
        && p.generated.is_none()
        && p.extra.is_none()
        && p.position_z.is_none()
        && p.position_w.is_none()
        && p.colors.is_none()
        && p.flat_integer.is_none()
        && p.uv.as_deref().is_some_and(|u| u.len() == n)
        && p.state.texture.is_some()
        && p.raster.passes() == 1
        && !p.raster.expands()
        && p.raster.scissor_box().is_none()
        && !matches!(
            p.blend0(),
            g31_linux::BlendMode::Logic(_)
                | g31_linux::BlendMode::Arithmetic(_)
                | g31_linux::BlendMode::Advanced(_)
        )
        && prog.position_components() == 2
        && prog.uv_attribute().is_some()
        && prog.color_attribute().is_none()
        && prog.interpolator_count() == 1
        && prog.needs_sampled_image()
        && !prog.buffer_sampler()
        && prog.output_mask() == 1
        && !prog.dual_source()
        && !prog.vertex_only()
        && !prog.polygon_input()
        && !prog.writes_point_size()
        && !prog.reads_point_coord()
        && prog.clip_distance_mask() == 0
        && prog.flat_mask() == 0
        && !prog.may_discard()
        && !prog.restores_depth()
        && !prog.writes_depth()
        && !prog.reads_tile()
        && !prog.fragment_reads_instance_id()
        && (!prog.reads_instance_id() || prog.hw_instance_id())
        && !prog.reads_primitive_id()
        && prog.flat_integer_attribute().is_none()
        && prog.draw_slots() == [None; 3]
}

impl Draws {
    fn accepts(&self, size: [u32; 2], inputs: &Inputs) -> bool {
        // Starting a deferred pass is useful only when another pass of
        // comparable size would fit. Otherwise keep normal GPU pipelining.
        let copies = if self.packets.is_empty() { 2 } else { 1 };
        let boundaries = self.clears.len() + 1;
        let n = inputs.operation_count();
        let packed_quads = !cfg!(any(test, debug_assertions))
            && self.packets.iter().all(packed_quad_packet)
            && inputs.pending.iter().all(packed_quad_packet);
        let draw_count_ok = if packed_quads {
            self.packets.len() + inputs.pending.len() * copies + boundaries <= MAX_TRIANGLES
        } else {
            self.triangles + n * copies + 2 * boundaries <= MAX_TRIANGLES
                && self.packets.len() + inputs.pending.len() * copies <= g31_linux::MAX_PACKED_DRAWS
        };
        n > 0
            && draw_count_ok
            && self.bytes + inputs.packet_bytes() * copies <= MAX_BYTES
            && (Device::fits_clear_batch(
                size,
                self.packets
                    .iter()
                    .map(|p| (p.state.program.as_ref(), p.primitives()))
                    .chain(
                        inputs
                            .pending
                            .iter()
                            .map(|p| (p.state.program.as_ref(), p.primitives() * copies)),
                    ),
                boundaries,
            ) || self.clear_work
                && !self.packets.is_empty()
                && self.prove(size, inputs, boundaries))
    }

    // No new path for a single draw or a previously ineligible first
    // pass. Only extend an already admissible batch of frozen packets.
    fn prove(&self, size: [u32; 2], inputs: &Inputs, clears: usize) -> bool {
        let make = if self.corner_budget && self.clip_budget {
            g31_linux::OpaqueBudget::with_corner_tiles
        } else {
            g31_linux::OpaqueBudget::new
        };
        let Some(mut budget) = make(size, clears) else {
            return false;
        };
        if self.clip_budget {
            budget.clip_to_framebuffer();
        }
        self.packets.iter().chain(&inputs.pending).all(|p| {
            eligible_raster(size, p)
                .is_some_and(|s| budget.include(&p.state.program, &s, &p.vertices))
        })
    }

    fn reserve(&mut self, n: usize) -> Result<()> {
        self.packets
            .try_reserve_exact(n)
            .map_err(|_| OUT_OF_MEMORY)?;
        self.images
            .try_reserve_exact(n)
            .map_err(|_| OUT_OF_MEMORY)?;
        self.clears.try_reserve_exact(1).map_err(|_| OUT_OF_MEMORY)
    }

    fn append(&mut self, inputs: &mut Inputs, mut images: Vec<Option<Prepared>>, clear: RectClear) {
        if !self.packets.is_empty() {
            self.clears.push((self.triangles, clear));
        }
        self.triangles += inputs.operation_count();
        self.bytes += inputs.packet_bytes();
        self.packets.append(&mut inputs.pending);
        self.images.append(&mut images);
        inputs.submitted(true);
    }

    fn encode_packed_clears(
        &self,
        device: &Device,
        color: &Plane,
        depth: Option<DepthStencil<'_>>,
        layout: stream::Layout,
        initial: [u8; 4],
    ) -> Result<Option<Fence>> {
        if self.packets.len() + self.clears.len() > g31_linux::MAX_BATCH_DRAWS
            || self.images.len() != self.packets.len()
        {
            return Ok(None);
        }
        let mut ops = Vec::with_capacity(self.packets.len() + self.clears.len());
        let mut clear_iter = self.clears.iter().peekable();
        let mut tri_cursor = 0usize;
        let strip_zs = depth.is_none();
        for (packet, image) in self.packets.iter().zip(&self.images) {
            while let Some(&&(at, mut clear)) = clear_iter.peek() {
                if at != tri_cursor {
                    break;
                }
                clear_iter.next();
                if strip_zs {
                    clear.depth = None;
                    clear.stencil = None;
                }
                ops.push(g31_linux::PackedClearOp::Clear(clear));
            }
            let (Some(prepared), Some(uv)) = (image.as_ref(), packet.uv.as_deref()) else {
                return Ok(None);
            };
            let state = layout.raster(packet, color.size[1], 0)?;
            let (mut state, external) =
                polygon::state_for(packet, state, 0, 0, color.size, layout.has_depth)?;
            if external {
                return Ok(None);
            }
            state.uv = None;
            state.colors = None;
            state.position_z = None;
            ops.push(g31_linux::PackedClearOp::Quad {
                program: &packet.state.program,
                uniforms: &packet.state.values,
                texture: &prepared.image,
                state,
                points: &packet.vertices,
                uv,
            });
            tri_cursor += packet.primitives();
        }
        if clear_iter.peek().is_some() {
            return Ok(None);
        }
        let target = stream::color(color);
        device
            .try_submit_packed_clear_batch(
                target,
                u64::from(color.offset),
                initial,
                &ops,
                depth,
                None,
            )
            .map_err(|_| LOST)
    }

    fn encode(
        &self,
        device: &Device,
        color: &Plane,
        depth: Option<DepthStencil<'_>>,
        layout: stream::Layout,
        load: ColorLoad<'_>,
    ) -> Result<Fence> {
        if !cfg!(any(test, debug_assertions))
            && !self.clears.is_empty()
            && let ColorLoad::Clear(initial) = load
            && self.packets.iter().all(packed_quad_packet)
            && let Some(fence) = self.encode_packed_clears(device, color, depth, layout, initial)?
        {
            return Ok(fence);
        }
        let expanded = polygon::Prepared::default();
        let images = stream::ImageList::Slice(&self.images);
        let mut commands = layout.commands(color, &self.packets, &[], images, &expanded)?;
        let ops = &mut commands.ops;
        if !commands.mrt.is_empty() || ops.len() != self.triangles {
            return Err(LOST);
        }
        let target = stream::color(color);
        if self.clears.is_empty() {
            let mut counts = [0; g31_linux::MAX_PACKED_DRAWS];
            for (slot, p) in counts.iter_mut().zip(&self.packets) {
                *slot = p.primitives();
            }
            if let Some(fence) = device
                .try_render_packed(
                    target,
                    u64::from(color.offset),
                    load,
                    ops,
                    &counts[..self.packets.len()],
                    depth,
                    false,
                    &[],
                )
                .map_err(|_| LOST)?
            {
                return Ok(fence);
            }
        }
        self.insert_clears(ops, depth.is_none())?;
        if self.clear_work
            && !self.clears.is_empty()
            && !Device::fits_clear_batch(
                target.size,
                self.packets
                    .iter()
                    .map(|p| (p.state.program.as_ref(), p.primitives())),
                self.clears.len(),
            )
        {
            let ColorLoad::Clear(initial) = load else {
                return Err(LOST);
            };
            return device
                .render_opaque_batch_at(target, color.offset, initial, ops, depth, self.clear_pool)
                .map_err(|_| LOST);
        }
        if self.clear_pool
            && !self.clears.is_empty()
            && let ColorLoad::Clear(initial) = load
        {
            return device
                .render_clear_batch_at(target, color.offset, initial, ops, depth)
                .map_err(|_| LOST);
        }
        device
            .render_pass_at(target, color.offset, load, ops, depth, &[])
            .map_err(|_| LOST)
    }

    fn insert_clears(&self, ops: &mut Vec<RenderOp<'_>>, strip_zs: bool) -> Result<()> {
        if self.clears.last().is_some_and(|p| p.0 >= ops.len()) {
            return Err(LOST);
        }
        ops.try_reserve_exact(self.clears.len()).map_err(|_| LOST)?;
        for &(index, mut clear) in self.clears.iter().rev() {
            if strip_zs {
                clear.depth = None;
                clear.stencil = None;
            }
            ops.insert(index, RenderOp::Clear(clear));
        }
        Ok(())
    }
}

struct Batch {
    target: Target,
    device: Device,
    color: Plane,
    depth: Option<Plane>,
    /// The clears of the depth plane need not be stored. Decided once, because
    /// a worker encodes the batch.
    keeps_no_clear: bool,
    first: RectClear,
    draws: Draws,
}
impl Batch {
    fn elides_zs(&self) -> bool {
        self.keeps_no_clear && self.draws.packets.iter().all(|p| !p.raster.uses_zs())
    }

    fn dirties_stencil(&self) -> bool {
        let clears = self.draws.clears.iter().map(|(_, c)| c);
        self.draws.packets.iter().any(|p| p.raster.uses_stencil())
            || clears
                .chain([&self.first])
                .any(|c| c.stencil.is_some_and(|(v, _)| v != 0))
    }

    fn depth_publish(&self) -> crate::gl::framebuffer::DepthPublish {
        if self.elides_zs() {
            let last = self
                .draws
                .clears
                .last()
                .map(|(_, c)| *c)
                .unwrap_or(self.first);
            crate::gl::framebuffer::DepthPublish::UniformClear(
                last.depth.unwrap_or(1.0),
                last.stencil.map_or(0, |(v, _)| v),
            )
        } else {
            crate::gl::framebuffer::DepthPublish::Materialized
        }
    }

    fn layout_with_zs(&self, keep_zs: bool) -> stream::Layout {
        let (has_depth, has_stencil) = self.target.aspects;
        stream::Layout {
            multi: false,
            opaque: false,
            flip_y: false,
            attached: keep_zs && self.depth.is_some(),
            has_depth: keep_zs && has_depth,
            has_stencil: keep_zs && has_stencil,
            operations: self.draws.triangles,
        }
    }

    fn zbuffer(&self) -> Option<DepthStencil<'_>> {
        self.depth.as_ref().map(|p| DepthStencil {
            format: g31_linux::DepthFormat::D24S8,
            offset: 0,
            buffer: &p.buffer,
            stride: p.stride,
            clear_depth: self.first.depth.unwrap_or(1.0),
            clear_stencil: self.first.stencil.map_or(0, |(value, _)| value),
        })
    }

    fn encode(&self) -> std::io::Result<Fence> {
        let keep_zs = !self.elides_zs();
        self.draws
            .encode(
                &self.device,
                &self.color,
                keep_zs.then(|| self.zbuffer()).flatten(),
                self.layout_with_zs(keep_zs),
                ColorLoad::Clear(self.first.color),
            )
            .map_err(|_| std::io::Error::other("invalid merged offscreen pass"))
    }
}

// External boundaries end the predictor's history. A work-only
// split is a continuation. No prediction ever admits additional work.
fn choose<'a>(
    batches: impl Iterator<Item = (Target, &'a Draws)> + Clone,
    i: &Inputs,
    target: Target,
    retain: bool,
    continue_passes: bool,
) -> Result<(Action, bool)> {
    let action = select(batches.clone().map(|(t, _)| t), target, retain);
    if matches!(action, Action::Drain) {
        return Ok((Action::Drain, true));
    }
    // Only a per-target split may reuse an existing writer. Charge the
    // new segment separately, with a load clear instead of a clear draw.
    if let Action::Append(index) = action
        && !batches
            .clone()
            .nth(index)
            .ok_or(LOST)?
            .1
            .accepts(target.size, i)
    {
        if retain && continue_passes {
            if batches.clone().count() < lane::MAX_TARGETS
                && lane::fits(batches.map(|(_, d)| d), i, false)
            {
                return Ok((Action::Continue(index), false));
            }
            // The recording as a whole ran out of space. New segments
            // can no longer be predicted independently past this point.
            return Ok((Action::Drain, true));
        }
        return Ok((Action::Drain, false));
    }
    let append = matches!(action, Action::Append(_));
    if retain
        && (continue_passes || batches.clone().count() + usize::from(!append) > 2)
        && !lane::fits(batches.map(|(_, d)| d), i, append)
    {
        return Ok((Action::Drain, true));
    }
    Ok((action, false))
}

fn try_append_mesh(
    c: &mut Binding,
    device: &Device,
    outputs: Outputs,
    color: &Plane,
    depth: Option<&Plane>,
) -> Result<bool> {
    if !c.packed_triangles
        || !c.indexed_lists
        || c.trace_lists
        || c.force_tile_rows
        || c.batch_encoder.is_some()
        || color.offset != 0
        || color.bgra()
        || color.samples != 0
        || c.inputs.pending.len() != 1
    {
        return Ok(false);
    }
    let skip = c.inputs.open_batches.mesh_stream_skip.get();
    if skip > 0 {
        c.inputs.open_batches.mesh_stream_skip.set(skip - 1);
        return Ok(false);
    }
    let p = &c.inputs.pending[0];
    let Some(indexed) = &p.indexed else {
        return Ok(false);
    };
    let prog = &p.state.program;
    if p.occlusion.is_some()
        || p.generated.is_some()
        || p.extra.is_some()
        || p.state.texture.is_some()
        || p.state.second_texture.is_some()
        || p.blend0() != g31_linux::BlendMode::Replace
        || p.flat_integer.is_some()
        || p.position_w.is_some()
        || p.raster.passes() != 1
        || prog.four_attributes().is_none()
        || prog.output_mask() != 1
        || prog.needs_sampled_image()
        || prog.may_discard()
        || prog.fragment_reads_instance_id()
        || (prog.reads_instance_id() && !prog.hw_instance_id())
        || prog.reads_primitive_id()
        || prog.clip_distance_mask() != 0
        || prog.writes_point_size()
        || prog.interpolator_count() != 1
        || p.state.values.len() != prog.uniform_words()
    {
        return Ok(false);
    }
    // Chunk size of 6 frames per FBO balances JS1/JS0 pipeline overlap
    // (eliminating the end-of-batch tail bubble) against coalesced DRAM writeback.
    const MESH_CHUNK_FRAMES: usize = 6;
    let mesh = indexed.mesh.clone();
    let per_out = mesh.output_bytes().max(64);
    let max_by_mem = (16usize << 20) / per_out;
    let max_by_tris = 600_000usize / mesh.triangles().max(1);
    let max_frames = max_by_mem.min(max_by_tris).min(MESH_CHUNK_FRAMES);
    if max_frames < 2 {
        return Ok(false);
    }
    let aspects = c.frames.aspects();
    let layout = stream::Layout {
        multi: false,
        opaque: color.lacks_alpha(),
        flip_y: false,
        attached: depth.is_some(),
        has_depth: depth.is_some() && aspects.0,
        has_stencil: depth.is_some() && aspects.1,
        operations: 1,
    };
    let Ok(base_state) = layout.raster(p, color.size[1], 0) else {
        return Ok(false);
    };
    let Ok((mut state, external)) =
        polygon::state_for(p, base_state, 0, 0, color.size, layout.has_depth)
    else {
        return Ok(false);
    };
    if external {
        return Ok(false);
    }
    state.uv = None;
    state.colors = None;
    state.position_z = None;
    let program = prog.clone();
    let target = Target {
        outputs,
        generation: color.buffer.generation(),
        depth_generation: depth.map(|d| d.buffer.generation()),
        size: color.size,
        offset: color.offset,
        stride: color.stride,
        aspects,
    };
    let clear = RectClear {
        color: c.inputs.clear.ok_or(INVALID_OPERATION)?.to_le_bytes(),
        color_mask: 15,
        depth: (depth.is_some() && aspects.0).then_some(c.inputs.depth),
        stencil: (depth.is_some() && aspects.1).then_some((c.inputs.stencil, 255)),
        ..RectClear::default()
    };
    if !c.inputs.open_batches.slots.borrow().is_empty() {
        dispatch_open(c, true)?;
    }

    enum MeshAction {
        Append(usize),
        Begin,
        StreamSkip,
        Drain,
    }
    let action = {
        let lanes = c.inputs.open_batches.meshes.borrow();
        let mut found = None;
        let mut conflict = false;
        for (idx, lane) in lanes.iter().enumerate() {
            if lane.target == target {
                if Arc::ptr_eq(&lane.mesh, &mesh)
                    && Arc::ptr_eq(&lane.program, &program)
                    && lane.state == state
                    && lane.frames.len() < lane.max_frames
                {
                    found = Some(idx);
                } else {
                    conflict = true;
                }
            } else if !lane.target.outputs.independent(target.outputs) {
                conflict = true;
            }
        }
        if let Some(idx) = found {
            MeshAction::Append(idx)
        } else if conflict {
            MeshAction::Drain
        } else if lanes.len() < 2 {
            MeshAction::Begin
        } else if lanes.iter().all(|l| l.frames.len() == 1) {
            MeshAction::StreamSkip
        } else {
            MeshAction::Drain
        }
    };

    match action {
        MeshAction::StreamSkip => {
            // >2 distinct FBOs at 1 frame each (e.g. max2-many): flush the 2
            // buffered single-frame lanes asynchronously without stalling and
            // stream directly via the pipelined fast path.
            dispatch_open(c, false)?;
            c.inputs.open_batches.mesh_stream_skip.set(32);
            return Ok(false);
        }
        MeshAction::Drain => {
            dispatch_open(c, false)?;
        }
        MeshAction::Append(_) | MeshAction::Begin => {}
    }

    if let MeshAction::Append(idx) = action {
        let values = std::mem::take(&mut c.inputs.pending[0].state.values);
        let full = {
            let lanes = c.inputs.open_batches.meshes.get_mut();
            lanes[idx].frames.push((clear, values.to_vec()));
            lanes[idx].frames.len() >= lanes[idx].max_frames
        };
        c.inputs.submitted(true);
        if full {
            // Submit this full chunk asynchronously right now so JS1 starts
            // executing on Mali-G31 while CPU continues recording later frames.
            let lane = c.inputs.open_batches.meshes.get_mut().remove(idx);
            let pass = lane.submit().inspect_err(|_| {
                c.inputs.open_batches.failed.set(true);
                lose(c);
            })?;
            c.inputs.detached.push(pass);
            // Reap finished passes without stalling; cap in-flight chunks at 4.
            if c.inputs.detached.len() > 4 {
                advance(c, c.inputs.detached.len() - 4)?;
            } else {
                advance(c, 0)?;
            }
        }
        return Ok(true);
    }

    // Starting a new MeshLane: chain behind any in-flight chunk on the same
    // FBO via ChainedWrite + fs_wait so JS1 runs immediately with zero stall.
    if !c.inputs.detached.is_empty() {
        advance(c, 0)?;
    }
    if c.inputs.detached.len() >= 4 {
        advance(c, 1)?;
    }
    let (write, fs_wait) = if c.inputs.detached.can_chain_same_fbo(outputs, &[])
        && let Some(mut chained) = c.inputs.detached.steal_chain(outputs, &[])
    {
        let fence = chained.fs_waits[0].resolve().map_err(|_| 0x507u32)?;
        let leases = chained.take_target_leases();
        (leases, Some(fence))
    } else {
        let prefix = c.inputs.detached.prefix_capped(Some(outputs), 4);
        if prefix > 0 {
            advance(c, prefix)?;
        }
        let Ok(write) =
            acquire_writes(std::iter::once(&color.buffer).chain(depth.iter().map(|z| &z.buffer)))
        else {
            return Ok(false);
        };
        (write, None)
    };
    let dev = c
        .batch_pool
        .as_ref()
        .map_or_else(|| device.clone(), |pool| device.with_batch_pool(pool));
    let dev = if c.forward_pixels {
        dev.with_forward_pixel_kill()
    } else {
        dev
    };
    let values = std::mem::take(&mut c.inputs.pending[0].state.values);
    let mut frames = Vec::with_capacity(max_frames);
    frames.push((clear, values.to_vec()));
    c.inputs.open_batches.meshes.get_mut().push(MeshLane {
        target,
        device: dev,
        color: color.clone(),
        depth: depth.cloned(),
        mesh,
        program,
        state,
        max_frames,
        frames,
        write,
        fs_wait,
    });
    c.inputs.submitted(true);
    Ok(true)
}

pub(super) fn append(
    c: &mut Binding,
    device: &Device,
    outputs: Outputs,
    color: &Plane,
    depth: Option<&Plane>,
) -> Result<bool> {
    if c.inputs.pending.len() == 1 && c.inputs.pending[0].indexed.is_some() {
        if try_append_mesh(c, device, outputs, color, depth)? {
            return Ok(true);
        }
        return Ok(false);
    }
    if !c.inputs.open_batches.meshes.borrow().is_empty() {
        dispatch_open(c, true)?;
    }
    let i = &c.inputs;
    if !c.packed_triangles
        || c.force_tile_rows
        || c.batch_encoder.is_some()
        || i.pending.iter().any(|p| {
            p.mesh()
                // A programmable blend adds its own fragment program
                // outside the primary shader's instruction budget. In release
                // mode, multi-layer blended passes also lose CPU/GPU pipelining
                // when coalesced because non-opaque layers cannot kill each other.
                || matches!(p.blend0(), g31_linux::BlendMode::Logic(_)
                    | g31_linux::BlendMode::Arithmetic(_) | g31_linux::BlendMode::Advanced(_))
                || (!cfg!(any(test, debug_assertions))
                    && p.blend0() != g31_linux::BlendMode::Replace)
                || p.state.program.dual_source()
                || p.flat_integer.is_some()
                || p.position_w.is_some()
                || p.raster.passes() != 1
                || p.per_instance != p.primitives()
                || p.per_instance == 0
        })
    {
        return Ok(false);
    }
    let aspects = c.frames.aspects();
    let target = Target {
        outputs,
        generation: color.buffer.generation(),
        depth_generation: depth.map(|p| p.buffer.generation()),
        size: color.size,
        offset: color.offset,
        stride: color.stride,
        aspects,
    };
    let clear = RectClear {
        color: i.clear.ok_or(INVALID_OPERATION)?.to_le_bytes(),
        color_mask: 15,
        depth: aspects.0.then_some(i.depth),
        stencil: aspects.1.then_some((i.stencil, 255)),
        ..RectClear::default()
    };
    let (mut action, external) = choose(
        i.open_batches
            .slots
            .borrow()
            .iter()
            .flat_map(Lane::batches)
            .map(|b| (b.target, &b.draws)),
        i,
        target,
        c.retain_passes,
        c.continue_passes,
    )?;
    // Simulate all eligible bounds before touching the stream. Only publish
    // this update after successful capture and append. A split caused
    // solely by capacity must not terminate the observation window.
    let mut history = c.adapt_budget.then(|| {
        i.open_batches
            .history
            .take()
            .unwrap_or_else(|| History::new(c.continue_passes))
    });
    let bound = if let Some(h) = history.as_mut() {
        if external {
            h.seal();
        }
        if let Some((cost, limits)) = Cost::estimate(target.size, i, c.corner_budget) {
            let max_targets = if c.corner_budget && c.retain_passes && limits[2] > limits[1] {
                lane::forecast_limit(cost, limits[2])
            } else {
                2
            };
            h.observe_up_to(target, cost, limits, max_targets)
        } else {
            h.invalidate();
            Bound::Ordinary
        }
    } else if c.clip_budget {
        Bound::Clipped
    } else {
        Bound::Ordinary
    };
    let mut fresh = Draws {
        clear_pool: c.clear_pool,
        clear_work: c.clear_work,
        clip_budget: bound != Bound::Ordinary,
        corner_budget: bound == Bound::Corners,
        ..Default::default()
    };
    let n = i.pending.len();
    if !matches!(action, Action::Append(_)) && !fresh.accepts(target.size, i) {
        return Ok(false);
    }
    if matches!(action, Action::Drain) {
        dispatch_open(c, external)?;
        action = Action::Begin;
    }
    // No detached producer can own the new output. Other open batches
    // either share this exact attachment pair or are disjoint.
    if !c.inputs.detached.is_empty() {
        advance(c, c.inputs.detached.len())?;
    }
    let i = &mut c.inputs;
    let mut images = Vec::new();
    images.try_reserve_exact(n).map_err(|_| OUT_OF_MEMORY)?;
    for packet in &i.pending {
        let image = packet
            .state
            .texture
            .as_ref()
            .map(|s| {
                s.prepare_draw_all(
                    device,
                    packet.state.second_texture.as_deref(),
                    &packet.state.extra_textures,
                    &[],
                    &[],
                    Others::Report,
                )
            })
            .transpose();
        match image {
            Ok(image) => images.push(image),
            Err(_) => return Ok(false),
        }
    }
    let slots = i.open_batches.slots.get_mut();
    let position = if let Action::Append(index) = action {
        let at = lane::Position::locate(slots, index)?;
        at.draws(slots, target)?.reserve(n)?;
        at
    } else {
        fresh.reserve(n)?;
        let device = c
            .batch_pool
            .as_ref()
            .map_or_else(|| device.clone(), |pool| device.with_batch_pool(pool));
        let device = if c.forward_pixels {
            device.with_forward_pixel_kill()
        } else {
            device
        };
        let device = if fresh.corner_budget {
            device.with_corner_budget()
        } else if fresh.clip_budget {
            device.with_clipped_budget()
        } else {
            device
        };
        let batch = Batch {
            target,
            device,
            color: color.clone(),
            depth: depth.cloned(),
            keeps_no_clear: depth.is_some_and(|z| z.samples == 0 && z.can_be_left_out(true)),
            first: clear,
            draws: fresh,
        };
        let inserted = if let Action::Continue(index) = action {
            Lane::extend(slots, index, batch)?
        } else {
            Lane::push(slots, batch)?
        };
        let Some(at) = inserted else {
            return Ok(false);
        };
        at
    };
    // Keep the exact location across submitted(), which also borrows
    // Inputs. Looking up by target alone could reopen an older segment.
    let mut draws = std::mem::take(position.draws(slots, target)?);
    draws.append(i, images, clear);
    *position.draws(i.open_batches.slots.get_mut(), target)? = draws;
    *i.open_batches.history.get_mut() = history;
    i.open_batches.band_limit.set(
        c.band_passes
            .then_some(c.tile_row_limit.unwrap_or(NonZeroU32::MAX)),
    );
    Ok(true)
}

#[cfg(test)]
mod tests;
