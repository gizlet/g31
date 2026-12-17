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
    band_limit: Cell<Option<NonZeroU32>>,
    failed: Cell<bool>,
    // Move the bounded prediction state between captures. Allocating
    // target metadata is allowed only before transferring pending draws.
    history: Cell<Option<History>>,
}

impl OpenBatches {
    pub(super) fn pending(&self) -> bool {
        self.failed.get() || !self.slots.borrow().is_empty()
    }

    pub(super) fn submit(&self, boundary: bool) -> Result<Queue> {
        if self.failed.get() {
            return Err(LOST);
        }
        // An internal split keeps the tentative history in append().
        // Leave nothing here if submitting the prefix fails, or if the
        // new draw has to fall back before acquiring its write leases.
        let prior = self.history.take();
        let mut queue = Queue::default();
        let slots = self.slots.take();
        let limit = self
            .band_limit
            .take()
            .filter(|_| lane::room_for_clears(&slots));
        for (slot, batch) in slots.into_iter().enumerate() {
            queue.0[slot] = Some(batch.submit(limit)?);
        }
        if boundary && let Some(mut history) = prior {
            history.seal();
            self.history.set(Some(history));
        }
        Ok(queue)
    }

    pub(super) fn finish(&self) -> Result<()> {
        self.submit(true)
            .and_then(|q| q.wait(2).map_err(|_| LOST))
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
        || p.blends[0] != g31_linux::BlendMode::Replace
    {
        return None;
    }
    let mut state = p.raster.resolve(size[1], false, true).ok()?;
    p.raster.samples.apply(&mut state, 0);
    Some(state)
}

impl Draws {
    fn accepts(&self, size: [u32; 2], inputs: &Inputs) -> bool {
        // Starting a deferred pass is useful only when another pass of
        // comparable size would fit. Otherwise keep normal GPU pipelining.
        let copies = if self.packets.is_empty() { 2 } else { 1 };
        let boundaries = self.clears.len() + 1;
        let n = inputs.operation_count();
        n > 0
            && self.triangles + n * copies + 2 * boundaries <= MAX_TRIANGLES
            && self.packets.len() + inputs.pending.len() * copies <= g31_linux::MAX_PACKED_DRAWS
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

    fn encode(
        &self,
        device: &Device,
        color: &Plane,
        depth: Option<DepthStencil<'_>>,
        layout: stream::Layout,
        load: ColorLoad<'_>,
    ) -> Result<Fence> {
        let expanded = polygon::Prepared::default();
        let mut commands = layout.commands(color, &self.packets, &[], &self.images, &expanded)?;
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
    first: RectClear,
    draws: Draws,
}
impl Batch {
    fn elides_zs(&self) -> bool {
        self.depth
            .as_ref()
            .is_some_and(|z| !z.buffer.is_imported() && z.samples == 0)
            && self.draws.packets.iter().all(|p| !p.raster.uses_zs())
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
            flip_y: false,
            attached: keep_zs && self.depth.is_some(),
            has_depth: keep_zs && has_depth,
            has_stencil: keep_zs && has_stencil,
            operations: self.draws.triangles,
        }
    }

    fn zbuffer(&self) -> Option<DepthStencil<'_>> {
        self.depth.as_ref().map(|p| DepthStencil {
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

pub(super) fn append(
    c: &mut Binding,
    device: &Device,
    outputs: Outputs,
    color: &Plane,
    depth: Option<&Plane>,
) -> Result<bool> {
    let i = &c.inputs;
    if !c.packed_triangles
        || c.force_tile_rows
        || c.batch_encoder.is_some()
        || i.pending.iter().any(|p| {
            p.mesh()
                // A programmable blend adds its own fragment program
                // outside the primary shader's instruction budget.
                || matches!(p.blends[0], g31_linux::BlendMode::Logic(_)
                    | g31_linux::BlendMode::Arithmetic(_) | g31_linux::BlendMode::Advanced(_))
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
        scissor: None,
        depth: aspects.0.then_some(i.depth),
        stencil: aspects.1.then_some((i.stencil, 255)),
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
    if c.inputs.detached.0[0].is_some() {
        advance(c, 2)?;
    }
    let i = &mut c.inputs;
    let mut images = Vec::new();
    images.try_reserve_exact(n).map_err(|_| OUT_OF_MEMORY)?;
    for packet in &i.pending {
        let image = packet
            .state
            .texture
            .as_ref()
            .map(|s| s.prepare_draw(device, packet.state.second_texture.as_deref()))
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
