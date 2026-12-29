//! A GLES indirect call forms an isolated pass. The EGL vendor first
//! submits the preceding pass. Only binding ranges and immutable input BO
//! leases cross this boundary. No command, index or vertex is expanded here.
use super::*;
use crate::gl::{
    framebuffer::{Colors, Plane},
    raster,
};
use g31_compiler::graphics::Program;
use g31_linux::{ColorAttachment, Device, IndirectBatch, RasterState};
use std::{io, time::Duration};

const TRIANGLE_BUDGET: usize =
    (g31_abi::INDIRECT_VERTICES / 3 * g31_abi::INDIRECT_INSTANCES) as usize;

pub(super) extern "C" fn arrays(mode: u32, indirect: *const c_void) {
    command(|c| record(c, mode, None, indirect.addr()))
}
pub(super) extern "C" fn elements(mode: u32, ty: u32, indirect: *const c_void) {
    command(|c| record(c, mode, Some(ty), indirect.addr()))
}

struct Fixed {
    occlusion: Option<query::Occlusion>,
    program: Arc<Program>,
    raster: raster::State,
    samples: u32,
}
impl Fixed {
    fn resolve(&self, size: [u32; 2], flip_y: bool, depth_stencil: bool) -> Result<RasterState> {
        let mut state = self.raster.resolve(size[1], flip_y, depth_stencil)?;
        self.raster.samples.apply(&mut state, self.samples);
        g31_linux::validate_gles_indirect(&self.program, size, self.samples == 4, state)
            .map_err(|_| INVALID_OPERATION)?;
        Ok(state)
    }
}

enum Sources {
    Gpu(storage::DrawInputs),
    // Inspect identities and offsets at the capture boundary in tests.
    // No fake Buffer or host rendering path is exposed to the submitter.
    #[cfg(test)]
    Inspection(storage::DrawInputs<usize>),
}
pub(super) struct Packet {
    fixed: Fixed,
    sources: Sources,
}

impl Packet {
    pub(super) fn occlusion(&self) -> Option<&query::Occlusion> {
        self.fixed.occlusion.as_ref()
    }
    pub(super) fn mark_failed(&self) {
        if let Some(q) = self.occlusion() {
            q.mark_failed();
        }
    }
    pub(super) fn written_slots(&self) -> u8 {
        self.fixed.program.written_colors()
    }
}

#[cfg(test)]
impl Packet {
    pub(super) fn inspect(&self) -> &storage::DrawInputs<usize> {
        let Sources::Inspection(inputs) = &self.sources else {
            panic!("test expected an inspection packet")
        };
        inputs
    }
    pub(super) fn state(&self, size: [u32; 2], flip_y: bool) -> (usize, u32, RasterState) {
        (
            Arc::as_ptr(&self.fixed.program).addr(),
            self.fixed.samples,
            self.fixed.resolve(size, flip_y, false).unwrap(),
        )
    }
}

fn record(c: &mut Binding, mode: u32, ty: Option<u32>, offset: usize) -> Result<()> {
    if c.client != Client::Es {
        return Err(INVALID_OPERATION);
    }
    match mode {
        TRIANGLES => (),
        0..=3 | 5 | 6 | PATCHES => return Err(INVALID_OPERATION),
        _ => return Err(INVALID_ENUM),
    }
    let width = ty.map(index_width).transpose()?.unwrap_or(0) as u32;
    if !offset.is_multiple_of(4) {
        return Err(INVALID_VALUE);
    }
    // Arbitrary work and depth/stencil clears cannot be combined with
    // this pass. A prior full color clear can still be consumed once.
    if !c.inputs.pending.is_empty()
        || !c.inputs.barriers.is_empty()
        || !c.inputs.clears.is_empty()
        || c.inputs.reset_zs
    {
        return Err(INVALID_OPERATION);
    }
    admit(c, TRIANGLE_BUDGET)?;
    if c.inputs.feedback_running()
        || c.inputs.queries.needs_generated()
        || c.inputs.discard()
        || c.geometry().is_some()
        || c.frames.draw_slots() != 1
        || c.clip_mask != 0
    {
        return Err(INVALID_OPERATION);
    }
    c.raster.ensure_blend_cache();
    c.validate_blend()?;
    let draw = c.record()?;
    if draw.locations[0] != 0
        || !draw.values.is_empty()
        || draw.texture.is_some()
        || draw.texel_extent.is_some()
        || draw.program.vertex_only()
        || draw.program.dual_source()
    {
        return Err(INVALID_OPERATION);
    }
    let outputs = draw.program.written_colors();
    let fixed = Fixed {
        occlusion: c.inputs.queries.occlusion(),
        program: draw.program.clone(),
        raster: c
            .raster
            .for_primitive(c.client, TRIANGLES, false)?
            .routed(outputs),
        samples: c.frames.samples()?,
    };
    // Orientation and height are attributes of the actual target, which
    // the vendor passes at flush. Reject unsupported state before any BO
    // copies. Validate the resolved storage-space rectangle again there.
    let (z, s) = c.frames.aspects();
    fixed.resolve([1, 1], false, z || s)?;
    #[cfg(test)]
    if c.inputs.inspect_indirect {
        let sources = Sources::Inspection(storage::inspect_draw(c, offset, width)?);
        c.inputs.gpu_draw = Some(Box::new(Packet { fixed, sources }));
        return Ok(());
    }
    let sources = Sources::Gpu(storage::draw_inputs(c, offset, width)?);
    c.inputs.gpu_draw = Some(Box::new(Packet { fixed, sources }));
    Ok(())
}

pub(super) struct Submission {
    // The Linux token pins memory through the final fence. Keep the GL
    // budget charges as well, even after the producer history is orphaned.
    _packet: Box<Packet>,
    group: g31_linux::PreparedIndirectGroup,
}

impl Submission {
    pub(super) fn execute(self) -> io::Result<()> {
        let result = self.group.launch(Duration::from_secs(5));
        if result.is_err() {
            self._packet.mark_failed();
        }
        result
    }

    pub(super) fn start(self) -> io::Result<Running> {
        let (run, finish) = Running::pair();
        let packet = self._packet;
        self.group.start(Duration::from_secs(5), move |ok| {
            if !ok {
                packet.mark_failed();
            }
            drop(packet);
            finish(ok);
        })?;
        Ok(run)
    }
}

static ANY_RUNNING_FAILED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[derive(Debug)]
struct RunningInner {
    state: std::sync::atomic::AtomicU8,
    waiters: std::sync::atomic::AtomicU8,
    done: std::sync::Mutex<Option<bool>>,
    wake: std::sync::Condvar,
}

#[derive(Debug)]
pub(super) struct Completion(Arc<RunningInner>);

impl Completion {
    pub(super) fn complete(self, ok: bool) {
        if !ok {
            ANY_RUNNING_FAILED.store(true, Ordering::Release);
        }
        self.0.state.store(if ok { 1 } else { 2 }, Ordering::SeqCst);
        if self.0.waiters.load(Ordering::SeqCst) != 0 {
            let mut guard = self.0.done.lock().unwrap_or_else(|e| e.into_inner());
            *guard = Some(ok);
            drop(guard);
            self.0.wake.notify_all();
        }
    }
}

pub(super) struct Running(Arc<RunningInner>);
impl Running {
    #[inline]
    pub(super) fn any_failed() -> bool {
        ANY_RUNNING_FAILED.load(Ordering::Acquire)
    }

    pub(super) fn pair_completion() -> (Self, Completion) {
        let shared = Arc::new(RunningInner {
            state: std::sync::atomic::AtomicU8::new(0),
            waiters: std::sync::atomic::AtomicU8::new(0),
            done: std::sync::Mutex::new(None),
            wake: std::sync::Condvar::new(),
        });
        (Self(shared.clone()), Completion(shared))
    }

    pub(super) fn pair() -> (Self, impl FnOnce(bool) + Send + 'static) {
        let (running, done) = Self::pair_completion();
        (running, move |ok| done.complete(ok))
    }
    #[cfg(test)]
    pub(super) fn mock() -> (Self, impl FnOnce(bool) + Send + 'static) {
        Self::pair()
    }

    fn result(value: Option<bool>) -> io::Result<bool> {
        match value {
            Some(false) => Err(io::Error::other("graphics pass failed")),
            other => Ok(other.is_some()),
        }
    }

    pub(super) fn poll(&self) -> io::Result<bool> {
        match self.0.state.load(Ordering::Acquire) {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(io::Error::other("graphics pass failed")),
        }
    }

    pub(super) fn wait(&self, timeout: Duration) -> io::Result<()> {
        match self.0.state.load(Ordering::Acquire) {
            1 => return Ok(()),
            2 => return Err(io::Error::other("graphics pass failed")),
            _ => {}
        }
        self.0.waiters.fetch_add(1, Ordering::SeqCst);
        let state = self.0.state.load(Ordering::SeqCst);
        if state != 0 {
            self.0.waiters.fetch_sub(1, Ordering::Release);
            return if state == 1 {
                Ok(())
            } else {
                Err(io::Error::other("graphics pass failed"))
            };
        }
        let guard = self
            .0
            .done
            .lock()
            .map_err(|_| io::Error::other("interrupted graphics completion"))?;
        let (value, _) = self
            .0
            .wake
            .wait_timeout_while(guard, timeout, |v| {
                v.is_none() && self.0.state.load(Ordering::Acquire) == 0
            })
            .map_err(|_| io::Error::other("interrupted graphics wait"))?;
        self.0.waiters.fetch_sub(1, Ordering::Release);
        let final_state = self.0.state.load(Ordering::Acquire);
        if final_state == 1 {
            Ok(())
        } else if final_state == 2 {
            Err(io::Error::other("graphics pass failed"))
        } else if Self::result(*value)? {
            Ok(())
        } else {
            Err(io::ErrorKind::TimedOut.into())
        }
    }
}

// Validate everything the caller can retry before removing the pending
// packet. Linux alone owns the exclusive destination lease across slices.
pub(super) fn take(
    c: &mut Binding,
    device: &Device,
    colors: &Colors,
    flip_y: bool,
) -> Result<Flush> {
    let pending = c.inputs.gpu_draw.as_ref().ok_or(INVALID_OPERATION)?;
    let target = colors[0].as_ref().ok_or(INVALID_OPERATION)?;
    let (z, s) = c.frames.aspects();
    if c.inputs.submission_failed
        || pending.fixed.samples != target.samples
        || colors[1..].iter().any(Option::is_some)
        || !c.inputs.pending.is_empty()
        || !c.inputs.clears.is_empty()
        || !c.inputs.barriers.is_empty()
        || c.inputs.reset_zs
    {
        return Err(INVALID_OPERATION);
    }
    let state = pending.fixed.resolve(target.size, flip_y, z || s)?;

    match reserve(
        c,
        |packet, clear| packet.prepare(device, target, state, clear),
        || device.is_lost(),
    ) {
        Ok((packet, group)) => Ok(Flush::Indirect(Box::new(Submission {
            _packet: packet,
            group,
        }))),
        Err(code) => Ok(Flush::Rejected(code)),
    }
}

// Reserving never submits. A busy target or a failed allocation leaves
// every captured input in place. After this point even a late WouldBlock
// is terminal: replaying an already issued prefix could duplicate writes.
pub(super) fn reserve<T>(
    c: &mut Binding,
    prepare: impl FnOnce(&Packet, Option<[u8; 4]>) -> io::Result<T>,
    lost: impl FnOnce() -> bool,
) -> std::result::Result<(Box<Packet>, T), i32> {
    let packet = c.inputs.gpu_draw.as_ref().ok_or(g31_abi::INVALID_LAYOUT)?;
    let clear = c.inputs.clear.map(u32::to_le_bytes);
    let group = match prepare(packet, clear) {
        Ok(group) => group,
        Err(_) if lost() => {
            packet.mark_failed();
            c.inputs.gpu_draw.take();
            c.inputs.submitted(false);
            return Err(-1);
        }
        Err(e) => {
            return Err(match e.kind() {
                io::ErrorKind::WouldBlock => g31_abi::BUSY,
                io::ErrorKind::OutOfMemory => g31_abi::NO_MEMORY,
                _ => g31_abi::INVALID_LAYOUT,
            });
        }
    };
    let packet = c.inputs.gpu_draw.take().ok_or(g31_abi::INVALID_LAYOUT)?;
    c.inputs.submitted(true);
    Ok((packet, group))
}

impl Packet {
    fn prepare(
        &self,
        device: &Device,
        dst: &Plane,
        state: RasterState,
        clear: Option<[u8; 4]>,
    ) -> io::Result<g31_linux::PreparedIndirectGroup> {
        #[cfg(not(test))]
        let Sources::Gpu(inputs) = &self.sources;
        #[cfg(test)]
        let inputs = match &self.sources {
            Sources::Gpu(gpu) => gpu,
            Sources::Inspection(_) => {
                return Err(io::Error::other("inspection cannot submit a draw"));
            }
        };
        let draw = IndirectBatch {
            program: &self.fixed.program,
            command: &inputs.command.buffer,
            command_offset: inputs.command.offset,
            vertices: &inputs.vertices.buffer,
            vertex_offset: inputs.vertices.offset,
            vertex_bytes: inputs.vertices.bytes,
            stride: inputs.stride,
            attribute: 0,
            indices: inputs
                .indices
                .as_ref()
                .map(|(i, w)| (&i.buffer, i.offset, i.bytes, *w)),
            first_instance: false,
            robust: false,
            draw_index: 0,
            first_lane: 0,
            instance: 0,
            count: g31_abi::INDIRECT_VERTICES,
            max_vertices: g31_abi::INDIRECT_VERTICES,
            max_instances: g31_abi::INDIRECT_INSTANCES,
            count_buffer: None,
        };
        let target = ColorAttachment {
            buffer: &dst.buffer,
            size: dst.size,
            stride: dst.stride,
            bgra: dst.bgra(),
        };
        let query = self
            .fixed
            .occlusion
            .as_ref()
            .map(|q| q.report(device))
            .transpose()
            .map_err(|e| {
                if e == OUT_OF_MEMORY {
                    io::ErrorKind::OutOfMemory
                } else {
                    io::ErrorKind::Other
                }
            })?;
        device
            .prepare_indirect_group_at_with_occlusion(
                target,
                dst.offset,
                clear,
                draw,
                self.fixed.program.clone(),
                dst.samples == 4,
                &[],
                state,
                query.as_ref(),
            )?
            .reserve_progress()
    }
}

#[cfg(test)]
#[test]
fn poll_never_waits_and_terminal_errors_survive_repeated_observation() {
    for ok in [false, true] {
        let (job, done) = Running::mock();
        assert!(!job.poll().unwrap());
        assert_eq!(
            job.wait(Duration::ZERO).unwrap_err().kind(),
            io::ErrorKind::TimedOut
        );
        std::thread::scope(|scope| {
            let waiter = scope.spawn(|| job.wait(Duration::from_secs(5)));
            done(ok);
            assert_eq!(waiter.join().unwrap().is_ok(), ok);
        });
        for _ in 0..2 {
            assert_eq!(job.poll().ok(), ok.then_some(true));
            assert_eq!(job.wait(Duration::ZERO).is_ok(), ok);
        }
    }
}
