//! Hand a submitted offscreen pass to the per-file completion service.
//! A binding can record more CPU packets, but never submits a dependent
//! pass or publishes a sync marker before the previous result is known.
use super::super::framebuffer::{Colors, Plane};
use super::*;
use g31_linux::Device;
use std::time::Duration;
const TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gl) enum Mode {
    Off,
    Single,
    Pair,
}
impl Mode {
    pub(in crate::gl) fn select(diagnostic: bool, value: Option<&std::ffi::OsStr>) -> Self {
        match (diagnostic, value.and_then(|s| s.to_str())) {
            (true, Some("1")) => Self::Single,
            (true, Some("2")) => Self::Pair,
            _ => Self::Off,
        }
    }
}

// A reservation follows the allocation through PRIME aliases and is not
// recycled with a framebuffer name, texture level or GEM handle.
#[derive(Clone, Copy)]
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
}
#[derive(Default)]
pub(super) struct Queue([Option<Pass>; 2]);

impl Queue {
    // Consume the shortest prefix that leaves a free slot and no conflict.
    // With two active passes even an independent third waits for the oldest.
    fn prefix(&self, next: Option<Outputs>) -> usize {
        self.0
            .iter()
            .rposition(|slot| {
                slot.as_ref()
                    .is_some_and(|p| !p.outputs.zip(next).is_some_and(|(a, b)| a.independent(b)))
            })
            .map_or(usize::from(self.0[1].is_some()), |i| i + 1)
    }

    fn wait(&self, count: usize) -> std::io::Result<()> {
        let start = std::time::Instant::now();
        for pass in self.0[..count].iter().flatten() {
            pass.token.wait(TIMEOUT.saturating_sub(start.elapsed()))?;
        }
        Ok(())
    }

    fn advance(&mut self, count: usize) -> std::io::Result<()> {
        self.wait(count)?;
        // Check the second result even when the first is not ready. A
        // late failure cannot hide behind an unrelated outstanding pass.
        for (i, slot) in self.0.iter_mut().enumerate() {
            if let Some(pass) = slot
                && (i < count || pass.token.poll()?)
            {
                *slot = None;
            }
        }
        if self.0[0].is_none() {
            self.0.swap(0, 1);
        }
        Ok(())
    }
}

/// These passes have left their framebuffers. They do not belong to the
/// current attachment's dirty mask or participate in its discard logic.
pub(in crate::gl) fn pending(c: &Binding) -> bool {
    c.inputs.detached.0.iter().any(Option::is_some)
}

fn advance(c: &mut Binding, count: usize) -> Result<()> {
    if c.inputs.detached.advance(count).is_err() {
        lose(c);
        return Err(0x507);
    }
    Ok(())
}

pub(in crate::gl) fn ready(c: &mut Binding, wait: bool) -> Result<bool> {
    if pending(c) {
        advance(c, if wait { 2 } else { 0 })?;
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
        c.inputs.detached.wait(2).map_err(|_| 0x507u32)?;
    }
    Ok(())
}

fn local_outputs(
    c: &Binding,
    device: &Device,
    color: &Plane,
    depth: Option<&Plane>,
) -> Option<Outputs> {
    if c.fbo_handoff != Mode::Pair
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
    let prefix = c.inputs.detached.prefix(outputs);
    if advance(c, prefix).is_err() {
        return -1;
    }
    let slot = usize::from(pending(c));
    let permit = match device.reserve_stream() {
        Ok(permit) => permit,
        Err(_) if device.is_lost() => {
            lose(c);
            return -1;
        }
        Err(_) => return g31_abi::FRAME_DECLINED,
    };
    let job = match submit_bound(c, device, colors, depth, false, false) {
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
        _reads,
    } = job
    else {
        return job.wait(depth, || lose(c));
    };
    let initialized = depth.map(|p| p.initialized.clone());
    let (token, done) = gpu_draw::Running::pair();
    let registration = permit.observe(fence, TIMEOUT, move |ok| {
        if ok {
            if let Some(z) = initialized {
                z.store(true, Ordering::Release);
            }
            for lease in write {
                lease.complete();
            }
        } else {
            drop(write);
        }
        drop(_reads);
        done(ok);
    });
    if registration.is_err() {
        lose(c);
        return -1;
    }
    c.inputs.detached.0[slot] = Some(Pass { token, outputs });
    0
}

pub(in crate::gl) fn prior(c: &mut Binding) -> Result<()> {
    if c.fbo_handoff == Mode::Pair && storage::raster_ready(c)? {
        return Ok(());
    }
    storage::progress(c, true)
}

#[cfg(test)]
mod tests;
