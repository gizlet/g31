//! Hand a submitted offscreen pass to the per-file completion service.
//! A binding can record more CPU packets, but never submits a dependent
//! pass or publishes a sync marker before the previous result is known.
use super::super::framebuffer::{Colors, Plane};
use super::*;
use g31_linux::Device;
use std::time::Duration;
const TIMEOUT: Duration = Duration::from_secs(5);

/// Unlike query flights, this pass already left its framebuffer. Keep it
/// out of the current attachment's dirty mask and clear/discard logic.
pub(in crate::gl) fn pending(c: &Binding) -> bool {
    c.inputs.detached.is_some()
}

pub(in crate::gl) fn ready(c: &mut Binding, wait: bool) -> Result<bool> {
    let Some(token) = &c.inputs.detached else {
        return Ok(true);
    };
    match if wait {
        token.wait(TIMEOUT).map(|()| true)
    } else {
        token.poll()
    } {
        Ok(true) => {
            c.inputs.detached = None;
            Ok(true)
        }
        Ok(false) => Ok(false),
        Err(_) => {
            c.inputs.detached = None;
            lose(c);
            Err(0x507)
        }
    }
}
pub(in crate::gl) fn join(c: &mut Binding) -> Result<()> {
    ready(c, true).map(|_| ())
}

/// Texture selection can materialize a mip chain during draw recording,
/// before the next submission. Never wait while holding a texture lock.
pub(in crate::gl) fn before_sample(c: &Binding, unit: i32) -> Result<()> {
    if let Some(token) = &c.inputs.detached
        && c.textures.has_gpu_level(unit)
    {
        token.wait(TIMEOUT).map_err(|_| 0x507u32)?;
    }
    Ok(())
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
    c.inputs.detached = Some(token);
    0
}

pub(in crate::gl) fn prior(c: &mut Binding) -> Result<()> {
    storage::progress(c, true)
}

#[cfg(test)]
mod tests;
