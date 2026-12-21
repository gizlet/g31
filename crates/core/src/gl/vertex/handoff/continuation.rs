//! Continue a depth pass across independent single-draw color passes.
//! Keep its original queue entry, image leases, wait list and completion token.
//! Only the immutable command packets have not yet gone to a worker.
use super::*;
use std::cell::RefCell;

#[derive(Default)]
pub(super) struct Deferred(RefCell<Option<Segment>>);

struct Segment {
    main: Retained,
    color: Option<Retained>,
    path: Switches,
}

struct Retained {
    work: Box<FboWork>,
    bytes: usize,
}

/// The current GL context can hold one depth pass and the independent
/// color pass that interrupts it. The only accepted transition is a direct
/// return to the depth pass. Validate both image reservations on each visit.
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
    fn resumes(self, current: u32) -> bool {
        self.returning && current == self.fbo
    }
    fn continue_to(&mut self, next: u32) -> bool {
        self.segments += 1;
        self.returning = false;
        self.segments < 4 && next == self.other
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
fn launch(work: Box<FboWork>) -> std::io::Result<()> {
    work.worker_slot.finish(WorkerState::Building);
    let Some(workers) = fbo_workers() else {
        fail(*work);
        return Err(std::io::Error::other("missing pass queue"));
    };
    if let Err(e) = workers[work.lane].send(WorkerMsg::Submit(work)) {
        if let WorkerMsg::Submit(w) = e.0 {
            fail(*w);
        }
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
fn frozen(packet: &Packet) -> bool {
    packet.copy_rect.is_none()
        && !packet.state.program.reads_tile()
        && inputs(packet).all(|s| s.host_snapshot() && !s.is_texel_buffer())
}

pub(super) fn disjoint(prior: &Pass, next: Outputs) -> bool {
    next.depth.is_none()
        && prior.outputs_independent(next, &[])
        && !prior.reads.contains(&next.color)
        && !prior.extra_held.contains(&next.color)
        && !prior.leases_transferred
        && !prior.superseded
}

// Leave room for both preloads and all per-draw descriptors. These limits
// are deliberately tighter than the individual packed submission limits.
pub(super) fn fits(count: usize, triangles: usize, bytes: usize, shader_bytes: usize) -> bool {
    count <= 64
        && triangles <= g31_linux::MAX_MESH_PASS_TRIANGLES / 2
        && bytes <= 4 << 20
        && shader_bytes <= 2 << 20
}

pub(super) struct Incoming<'a> {
    pub(super) dst: &'a Plane,
    pub(super) depth: Option<&'a Plane>,
    pub(super) out: Outputs,
    pub(super) layout: &'a stream::Layout,
    pub(super) target: u32,
}

impl Segment {
    fn launch(self) -> std::io::Result<()> {
        // Neither pass may wait on the other. Retire the second token on
        // failure even if the first queue is already closed.
        let result = launch(self.main.work);
        if let Some(color) = self.color {
            if result.is_err() {
                fail(*color.work);
            } else {
                launch(color.work)?;
            }
        }
        result
    }
}

impl Deferred {
    pub(super) fn cancel(&self) {
        if let Some(s) = self.0.take() {
            fail(*s.main.work);
            if let Some(color) = s.color {
                fail(*color.work);
            }
        }
    }
    pub(super) fn dispatch(&self) -> std::io::Result<()> {
        if let Some(s) = self.0.take() {
            s.launch()?;
        }
        Ok(())
    }

    // Only the first crossing gets here. Its original queue entry retains
    // all waits and leases, including a possible earlier writer. A drain
    // during lease acquisition may already have dispatched the depth pass.
    pub(super) fn submit_color(&self, work: Box<FboWork>, bytes: usize) -> std::io::Result<()> {
        let mut saved = self.0.borrow_mut();
        if let Some(s) = saved.as_mut()
            && s.path.returning
            && s.path.segments == 1
            && s.color.is_none()
            && !work.layout.attached
            && work.keep_color
            && work.pending.len() == 1
            && bytes <= 4 << 20
            && work.depth.as_ref().is_none_or(|z| {
                work.elide_zs
                    && z.buffer.private_image()
                    && matches!(
                        work.depth_publish,
                        crate::gl::framebuffer::DepthPublish::Keep
                    )
            })
        {
            work.worker_slot.finish(WorkerState::Parked);
            s.color = Some(Retained { work, bytes });
            Ok(())
        } else {
            drop(saved);
            launch(work)
        }
    }
    pub(super) fn save(
        &self,
        work: Box<FboWork>,
        fbo: u32,
        other: u32,
        bytes: usize,
    ) -> std::io::Result<()> {
        self.dispatch()?;
        work.worker_slot.finish(WorkerState::Parked);
        self.0.replace(Some(Segment {
            main: Retained { work, bytes },
            color: None,
            path: Switches::start(fbo, other),
        }));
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

    fn append(
        &mut self,
        c: &mut Binding,
        layout: &stream::Layout,
        rasters: &mut Vec<g31_linux::RasterState>,
    ) -> bool {
        let w = &mut self.work;
        let packets = w.pending.iter().chain(c.inputs.pending.iter());
        let ops = w.layout.operations + layout.operations;
        if !fits(
            w.pending.len() + c.inputs.pending.len(),
            ops,
            self.bytes + c.inputs.packet_bytes(),
            packets.clone().map(|p| p.state.program.code().len()).sum(),
        ) || g31_linux::Device::needs_scissored_fragment_bands(
            w.dst.size,
            false,
            packets.map(|p| (&*p.state.program, p.primitives(), p.raster.scissor_box())),
        ) || w.pending.try_reserve_exact(c.inputs.pending.len()).is_err()
            || w.rasters.try_reserve_exact(rasters.len()).is_err()
        {
            return false;
        }
        self.bytes += c.inputs.packet_bytes();
        w.layout.operations = ops;
        w.pending.append(&mut c.inputs.pending);
        w.rasters.append(rasters);
        c.inputs.submitted(true);
        true
    }
}

// Called after the usual array, program, raster, image and band admission.
// No observations or server waits may be crossed. In the intervening pass
// only one independent color plane is writable and every sampler is frozen.
pub(super) fn resume(
    c: &mut Binding,
    incoming: Incoming<'_>,
    rasters: &mut Vec<g31_linux::RasterState>,
) -> std::io::Result<bool> {
    let Some(mut s) = c.inputs.detached.1.0.take() else {
        return Ok(false);
    };
    let Incoming {
        dst,
        depth,
        out,
        layout,
        target,
    } = incoming;
    let w = &s.main.work;
    // Never move a newer server dependency ahead of an older draw.
    let neutral = c.inputs.clear.is_none()
        && !c.inputs.reset_zs
        && !c.inputs.discard_zs
        && c.inputs.clears.is_empty()
        && s.main.knows_waits(c)
        && Arc::strong_count(&c.objects) == 2
        && dst.buffer.private_image()
        && c.inputs.pending.iter().all(frozen);
    if neutral
        && s.path.crosses(c.frames.draw_name(), target)
        && c.inputs.pending.len() == 1
        && out.depth.is_none()
        && c.inputs
            .detached
            .0
            .iter()
            .find(|p| {
                p.worker
                    .as_ref()
                    .is_some_and(|worker| Arc::ptr_eq(worker, &w.worker_slot))
            })
            .is_some_and(|p| disjoint(p, out))
    {
        let appended = if let Some(color) = &mut s.color {
            // Even an unused depth attachment must retain its identity. A
            // different backing image or a changed wait set closes both passes.
            let same_depth = match (&color.work.depth, depth) {
                (None, None) => true,
                (Some(a), Some(b)) => same_plane(a, b) && b.buffer.private_image(),
                _ => false,
            };
            if !same_depth
                || !same_plane(&color.work.dst, dst)
                || !color.knows_waits(c)
                || !color.append(c, layout, rasters)
            {
                s.launch()?;
                return Ok(false);
            }
            true
        } else {
            false
        };
        s.path.returning = true;
        c.inputs.detached.1.0.replace(Some(s));
        return Ok(appended);
    }
    let compatible = neutral
        && s.path.resumes(c.frames.draw_name())
        && same_plane(&w.dst, dst)
        && depth
            .zip(w.depth.as_ref())
            .is_some_and(|(a, b)| same_plane(a, b))
        && layout.attached
        && w.layout.has_depth == layout.has_depth
        && w.layout.has_stencil == layout.has_stencil
        && (!w.depth_only_restore
            || c.inputs
                .pending
                .iter()
                .all(|p| !p.raster.writes_zs() && !p.raster.uses_stencil()));
    if compatible && s.main.append(c, layout, rasters) {
        if s.path.continue_to(target) {
            c.inputs.detached.1.0.replace(Some(s));
        } else {
            s.launch()?;
        }
        return Ok(true);
    }
    s.launch()?;
    Ok(false)
}

pub(super) fn may_save(work: &FboWork, bytes: usize, c: &Binding) -> bool {
    // The session and its binding hold two references to an unshared namespace.
    // Imported or exported planes cannot defer submission across a switch.
    let private = |p: &Packet| {
        p.copy_rect.is_none()
            && !p.state.program.reads_tile()
            && inputs(p).all(|t| {
                t.host_snapshot()
                    || t.gpu_buffer()
                        .is_some_and(|b| b.private_image() && b.file_id() == work.device.id())
            })
    };
    work.keep_color
        && work.layout.attached
        && !work.elide_zs
        && !work.discard_zs
        && (work.full_zs_restore || work.depth_only_restore)
        && work.clears.is_empty()
        && Arc::strong_count(&c.objects) == 2
        && work.dst.buffer.private_image()
        && work
            .depth
            .as_ref()
            .is_some_and(|p| p.buffer.private_image())
        && work.pending.len() <= 8
        && bytes <= 4 << 20
        && work.pending.iter().all(private)
}

#[cfg(test)]
mod tests {
    use super::Switches;
    #[test]
    fn a_switch_must_return_directly_to_the_original_target() {
        let mut path = Switches::start(7, 11);
        assert!(!path.resumes(7));
        assert!(!path.crosses(11, 0));
        assert!(!path.crosses(8, 7));
        assert!(!path.crosses(11, 8));
        assert!(path.crosses(11, 7));
        path.returning = true;
        assert!(!path.crosses(11, 7));
        assert!(!path.resumes(11));
        assert!(path.resumes(7));
        assert!(!path.continue_to(19));
    }
    #[test]
    fn the_fourth_depth_segment_forces_submission() {
        let mut path = Switches::start(7, 11);
        for segment in 2..=4 {
            assert!(path.crosses(11, 7));
            path.returning = true;
            assert!(path.resumes(7));
            assert_eq!(path.continue_to(11), segment < 4);
        }
    }
}
