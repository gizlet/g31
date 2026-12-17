//! Hand a submitted offscreen pass to the per-file completion service.
//! A binding can record more CPU packets, but never submits a dependent
//! pass or publishes a sync marker before the previous result is known.
use super::super::framebuffer::{Colors, Plane};
use super::*;
use g31_linux::Device;
use std::collections::VecDeque;
use std::time::Duration;
mod batch;
pub(super) use batch::OpenBatches;
const TIMEOUT: Duration = Duration::from_secs(5);
const MAX_INFLIGHT: usize = 3;

type WriteSlot = Arc<Mutex<Option<Vec<g31_linux::ImageWrite>>>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gl) enum Mode {
    Off,
    Single,
    Pair,
    Batch,
}
impl Mode {
    pub(in crate::gl) fn select(diagnostic: bool, value: Option<&std::ffi::OsStr>) -> Self {
        match (diagnostic, value.and_then(|s| s.to_str())) {
            (true, Some("1")) => Self::Single,
            (true, Some("2")) => Self::Pair,
            (true, Some("batch")) => Self::Batch,
            _ => Self::Off,
        }
    }
}

// A reservation follows the allocation through PRIME aliases and is not
// recycled with a framebuffer name, texture level or GEM handle.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Outputs {
    file: u64,
    color: u64,
    depth: Option<u64>,
}
impl Outputs {
    fn independent(self, other: Self) -> bool {
        self.file == other.file
            && self.color != other.color
            && self.depth != Some(other.color)
            && other.depth != Some(self.color)
            && (self.depth.is_none() || self.depth != other.depth)
    }
}

struct Pass {
    token: gpu_draw::Running,
    // None denotes a pass whose reads or writes need full serialization.
    outputs: Option<Outputs>,
    fence: Option<g31_linux::Fence>,
    write_slot: Option<WriteSlot>,
}
#[derive(Default)]
pub(super) struct Queue(VecDeque<Pass>);

impl Queue {
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn len(&self) -> usize {
        self.0.len()
    }

    fn push(&mut self, pass: Pass) {
        self.0.push_back(pass);
    }

    fn append(&mut self, mut other: Queue) {
        self.0.append(&mut other.0);
    }

    // Consume the shortest prefix that leaves a free slot and no conflict.
    #[cfg_attr(not(test), allow(dead_code))]
    fn prefix(&self, next: Option<Outputs>) -> usize {
        self.prefix_capped(next, 2)
    }

    fn prefix_capped(&self, next: Option<Outputs>, cap: usize) -> usize {
        let conflict = self
            .0
            .iter()
            .rposition(|p| !p.outputs.zip(next).is_some_and(|(a, b)| a.independent(b)));
        let full = self.0.len().saturating_sub(cap.saturating_sub(1));
        conflict.map_or(full, |i| (i + 1).max(full))
    }

    /// True if every in-flight pass either is independent of `next` or writes
    /// the exact same local color/depth reservation with a chainable lease.
    fn can_chain_same_fbo(&self, next: Outputs) -> bool {
        self.0.iter().all(|p| match p.outputs {
            Some(o) if o.independent(next) => true,
            Some(o) if o == next => p.fence.is_some() && p.write_slot.is_some(),
            _ => false,
        })
    }

    fn steal_chain(&self, next: Outputs) -> Option<ChainedWrite> {
        let prev = self.0.iter().rev().find(|p| p.outputs == Some(next))?;
        let fence = prev.fence.as_ref()?.clone();
        let slot = prev.write_slot.as_ref()?;
        let leases = slot.lock().unwrap_or_else(|e| e.into_inner()).take()?;
        Some(ChainedWrite::new(leases, fence))
    }

    fn wait(&self, count: usize) -> std::io::Result<()> {
        let start = std::time::Instant::now();
        for pass in self.0.iter().take(count) {
            pass.token.wait(TIMEOUT.saturating_sub(start.elapsed()))?;
        }
        Ok(())
    }

    fn wait_all(&self) -> std::io::Result<()> {
        self.wait(self.0.len())
    }

    fn advance(&mut self, count: usize) -> std::io::Result<()> {
        self.wait(count)?;
        self.0.drain(..count);
        // Check every remaining pass even when the oldest is still active. A
        // late failure cannot hide behind an unrelated outstanding pass.
        let mut first_err = None;
        self.0.retain(|pass| match pass.token.poll() {
            Ok(true) => false,
            Ok(false) => true,
            Err(e) => {
                if first_err.is_none() {
                    first_err = Some(e);
                }
                true
            }
        });
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

/// These passes have left their framebuffers. They do not belong to the
/// current attachment's dirty mask or participate in its discard logic.
pub(in crate::gl) fn pending(c: &Binding) -> bool {
    c.inputs.open_batches.pending() || !c.inputs.detached.is_empty()
}

fn advance(c: &mut Binding, count: usize) -> Result<()> {
    if c.inputs.detached.advance(count).is_err() {
        lose(c);
        return Err(0x507);
    }
    Ok(())
}

pub(in crate::gl) fn ready(c: &mut Binding, wait: bool) -> Result<bool> {
    if wait {
        dispatch_batches(c)?;
    }
    if pending(c) {
        let count = if wait { c.inputs.detached.len() } else { 0 };
        advance(c, count)?;
    }
    Ok(!pending(c))
}
pub(in crate::gl) fn join(c: &mut Binding) -> Result<()> {
    ready(c, true).map(|_| ())
}

/// Texture selection can materialize a mip chain during draw recording,
/// before the next submission. Never wait while holding a texture lock.
pub(in crate::gl) fn before_sample(c: &Binding, unit: i32) -> Result<()> {
    if pending(c) && c.textures.has_gpu_level(unit) {
        if lost(c) {
            return Err(0x507);
        }
        c.inputs.open_batches.finish()?;
        c.inputs.detached.wait_all().map_err(|_| 0x507u32)?;
    }
    Ok(())
}

fn local_outputs(
    c: &Binding,
    device: &Device,
    color: &Plane,
    depth: Option<&Plane>,
) -> Option<Outputs> {
    if !matches!(c.fbo_handoff, Mode::Pair | Mode::Batch)
        || c.trace_lists
        || color.buffer.is_imported()
        || color.buffer.file_id() != device.id()
        || depth.is_some_and(|z| z.buffer.is_imported() || z.buffer.file_id() != device.id())
        || c.inputs.pending.iter().any(|p| {
            [p.state.texture.as_ref(), p.state.second_texture.as_deref()]
                .into_iter()
                .flatten()
                .any(|s| !s.host_snapshot())
        })
    {
        return None;
    }
    Some(Outputs {
        file: device.id(),
        color: color.buffer.mapping().reservation,
        depth: depth.map(|z| z.buffer.mapping().reservation),
    })
}

pub(in crate::gl) fn eligible(c: &Binding) -> bool {
    let i = &c.inputs;
    !lost(c)
        && i.flight.is_none()
        && !i.feedback_running()
        && i.queries.can_detach()
        && i.gpu_draw.is_none()
        && i.clear.is_some()
        && !i.pending.is_empty()
        && i.clears.is_empty()
        && i.barriers.is_empty()
        && written_slots(c) == 1
        && i.pending.iter().all(|p| {
            p.occlusion.is_none()
                && p.generated.is_none()
                && !p.raster.expands()
                && p.state.program.output_mask() == 1
        })
}

/// A decline precedes command construction. After a kernel submission
/// every failure is terminal and may not re-enter the ordered path.
pub(in crate::gl) fn submit(
    c: &mut Binding,
    device: &Device,
    colors: &Colors,
    depth: Option<&Plane>,
) -> i32 {
    if colors[1..].iter().any(Option::is_some)
        || colors[0]
            .as_ref()
            .is_none_or(|p| p.samples != 0 || p.opaque() || p.bgra() || !valid_target(device, p))
        || depth.is_some() && !c.inputs.reset_zs
    {
        return g31_abi::FRAME_DECLINED;
    }
    let outputs = colors[0]
        .as_ref()
        .and_then(|color| local_outputs(c, device, color, depth));
    if c.fbo_handoff == Mode::Batch
        && let (Some(key), Some(plane)) = (outputs, &colors[0])
    {
        match batch::append(c, device, key, plane, depth) {
            Ok(true) => return 0,
            Ok(false) => (),
            Err(OUT_OF_MEMORY) => return g31_abi::NO_MEMORY,
            Err(_) => {
                lose(c);
                return -1;
            }
        }
    }
    if dispatch_batches(c).is_err() {
        return -1;
    }
    // Reap already-finished passes without stalling.
    if !c.inputs.detached.is_empty() && advance(c, 0).is_err() {
        return -1;
    }
    let cap = if c.fbo_handoff == Mode::Batch {
        MAX_INFLIGHT
    } else {
        2
    };
    let mut chained = None;
    if c.fbo_handoff == Mode::Batch
        && let Some(out) = outputs
        && c.inputs.clear.is_some()
        && (depth.is_none() || c.inputs.reset_zs)
        && c.inputs.detached.can_chain_same_fbo(out)
    {
        if c.inputs.detached.len() >= cap && advance(c, 1).is_err() {
            return -1;
        }
        chained = c.inputs.detached.steal_chain(out);
    }
    if chained.is_none() {
        let prefix = c.inputs.detached.prefix_capped(outputs, cap);
        if advance(c, prefix).is_err() {
            return -1;
        }
    }
    if device.is_lost() {
        drop(chained);
        lose(c);
        return -1;
    }
    let job = match submit_bound_with(c, device, colors, depth, false, false, chained) {
        Ok(job) => job,
        Err(OUT_OF_MEMORY) => return g31_abi::NO_MEMORY,
        Err(0x507) => {
            lose(c);
            return -1;
        }
        Err(_) => return g31_abi::INVALID_LAYOUT,
    };
    let Flush::Active {
        fence,
        write,
        depth_publish,
        _reads,
    } = job
    else {
        return job.wait(depth, || lose(c));
    };
    let (token, done) = gpu_draw::Running::pair();
    let write_slot: WriteSlot = Arc::new(Mutex::new(Some(write)));
    let slot_cb = write_slot.clone();
    let initialized = depth.map(|p| p.initialized.clone());
    let pass_fence = fence.clone();
    fence.on_complete(move |ok| {
        let leases = slot_cb.lock().unwrap_or_else(|e| e.into_inner()).take();
        if ok {
            if let Some(z) = initialized {
                z.publish(depth_publish);
            }
            if let Some(leases) = leases {
                for lease in leases {
                    lease.complete();
                }
            }
        } else {
            drop(leases);
        }
        drop(_reads);
        done(ok);
    });
    c.inputs.detached.push(Pass {
        token,
        outputs,
        fence: Some(pass_fence),
        write_slot: Some(write_slot),
    });
    0
}

pub(in crate::gl) fn prior(c: &mut Binding) -> Result<()> {
    if matches!(c.fbo_handoff, Mode::Pair | Mode::Batch) && storage::raster_ready(c)? {
        return Ok(());
    }
    storage::progress(c, true)
}

pub(in crate::gl) fn dispatch_batches(c: &mut Binding) -> Result<()> {
    dispatch_open(c, true)
}

fn dispatch_open(c: &mut Binding, boundary: bool) -> Result<()> {
    if c.inputs.open_batches.pending() {
        let has_slots = c.inputs.open_batches.has_slots();
        if lost(c) || (has_slots && !c.inputs.detached.is_empty()) {
            lose(c);
            return Err(0x507);
        }
        let queued = c
            .inputs
            .open_batches
            .submit(boundary)
            .inspect_err(|_| lose(c))?;
        c.inputs.detached.append(queued);
    }
    Ok(())
}

#[cfg(test)]
mod tests;
