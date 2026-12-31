//! Vulkan command-pool and queue lifecycle for transfers, clears and compute.
//! The diagnostic device shares the same ready queue and lifetime rules.
//! Recordings own their payloads. The queue pins BOs at submission.

mod layouts;
pub(crate) use layouts::Projections;
mod render;
#[cfg(all(test, target_os = "linux"))]
pub(crate) mod sealed;
#[cfg(test)]
mod tests;
use crate::device::{address, event, general, graphics::vk_fast, query, transfer};
pub use render::Image;
pub(crate) use render::Render;
use render::{Clear, Work};

use ash::vk::{self, CommandBufferLevel as Level, CommandBufferUsageFlags as Usage};
use g31_execution::{Commands, Device, Error, Recorder, Submit, Ticket};
use std::sync::{
    Arc, Mutex, Weak,
    atomic::{AtomicBool, AtomicU64, Ordering},
};

type Result<T> = std::result::Result<T, Error>;

// Bound both the original recording and the stream expanded from secondary
// buffers. A small update repeated many times must not bypass BO budgets.
pub(crate) const MAX_OPS: usize = 65_536;
pub(crate) const INLINE_LIMIT: usize = 16 << 20;
#[derive(Default, Clone, Copy)]
struct Budget {
    ops: usize,
    inline: usize,
}
impl Budget {
    fn after(&self, op: &Op) -> Result<Self> {
        let extra = match op {
            Op::Transfer(t) => t.retained_bytes(),
            Op::VkPass(p) => p.clear_count() * size_of::<g31_abi::vk::DepthClear>(),
            Op::Compute(c) => c.retained_bytes(),
            Op::VkDispatch(d) => d.retained_bytes(),
            Op::Event(e) => e.retained_bytes(),
            _ => 0,
        };
        let ops = 1 + match op {
            Op::Graphics(packet) => packet.preparation_ops(),
            Op::VkPass(p) => p.clear_count(),
            Op::Query(q) => q.extra_ops(),
            Op::Event(e) => e.extra_ops(),
            _ => 0,
        };
        if ops > MAX_OPS - self.ops || extra > INLINE_LIMIT - self.inline {
            return Err(Error::BudgetExceeded);
        }
        Ok(Self {
            ops: self.ops + ops,
            inline: self.inline + extra,
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum State {
    Initial,
    Recording,
    Executable,
    Pending,
    Invalid,
    Freed,
}

enum Op {
    Graphics(crate::device::graphics::Recorded),
    VkPass(vk_fast::RecordedPass),
    VkBlit(vk_fast::RecordedBlit),
    VkCopy(vk_fast::RecordedCopy),
    VkClear(vk_fast::RecordedClear),
    VkDispatch(general::Recorded),
    Layout(layouts::Transition),
    Clear(Clear),
    Compute(crate::device::Recorded),
    Address(address::Recorded),
    Transfer(transfer::Recorded),
    Event(event::Recorded),
    Query(query::Recorded),
    Samples(query::samples::Command),
    Secondary(Arc<Buffer>, Arc<AtomicBool>),
}

enum Recording {
    Initial,
    Open(Recorder<Op>),
    Sealed(Commands<Op>),
    Invalid,
    Freed,
}

struct Data {
    budget: Budget,
    recording: Recording,
    usage: Usage,
    pending: Vec<Ticket>,
    // Resetting a secondary invalidates every primary referencing that version.
    generation: Arc<AtomicBool>,
    parents: Vec<Weak<AtomicBool>>,
}

impl Data {
    fn push(&mut self, operation: Op, accesses: &[g31_execution::Access]) -> Result<()> {
        let Recording::Open(stream) = &mut self.recording else {
            return Err(Error::InvalidSync);
        };
        let next = self.budget.after(&operation)?;
        if matches!(operation, Op::Address(_)) {
            stream.uses_device_addresses();
        }
        stream.record(operation, accesses)?;
        self.budget = next;
        Ok(())
    }
    fn new() -> Self {
        Self {
            budget: Budget::default(),
            recording: Recording::Initial,
            usage: Usage::empty(),
            pending: Vec::new(),
            generation: Arc::new(AtomicBool::new(true)),
            parents: Vec::new(),
        }
    }

    fn invalidate(&mut self) {
        self.generation.store(false, Ordering::Release);
        for parent in self.parents.drain(..).filter_map(|p| p.upgrade()) {
            parent.store(false, Ordering::Release);
        }
        self.recording = Recording::Invalid;
    }

    fn reset(&mut self) {
        self.invalidate();
        *self = Self::new();
    }

    fn simultaneous(&self) -> bool {
        self.usage.contains(Usage::SIMULTANEOUS_USE) && !self.usage.contains(Usage::ONE_TIME_SUBMIT)
    }

    fn state(&mut self) -> State {
        if matches!(self.recording, Recording::Freed) {
            return State::Freed;
        }
        let mut failed = false;
        let completed = !self.pending.is_empty();
        self.pending.retain(|ticket| match ticket.status() {
            None => true,
            Some(result) => {
                failed |= result.is_err();
                false
            }
        });
        if failed {
            self.generation.store(false, Ordering::Release);
        }
        if !self.pending.is_empty() {
            return State::Pending;
        }
        if !self.generation.load(Ordering::Acquire)
            || (completed && self.usage.contains(Usage::ONE_TIME_SUBMIT))
        {
            self.invalidate();
        }
        match self.recording {
            Recording::Initial => State::Initial,
            Recording::Open(_) => State::Recording,
            Recording::Sealed(_) => State::Executable,
            Recording::Invalid => State::Invalid,
            Recording::Freed => State::Freed,
        }
    }
}

/// A single real queue family. The shared lock serializes pool mutations
/// with atomic acceptance of primary and secondary recordings. Appending a
/// regular command only requires the recording's own lock.
pub struct Queue {
    service: Device,
    domain: Arc<Mutex<()>>,
    pub(crate) render: Option<Arc<Render>>,
    pub(crate) vk_session: Option<Arc<vk_fast::Session>>,
    submit_seq: AtomicU64,
}

impl Queue {
    pub fn open(node: std::os::fd::BorrowedFd<'_>, pending: usize) -> Result<Self> {
        Self::from_render(Render::open(node)?, pending)
    }
    pub(crate) fn from_render(render: Arc<Render>, pending: usize) -> Result<Self> {
        let vk_session = crate::device::graphics::vk_table(&render)
            .and_then(|ops| vk_fast::Session::new(render.clone(), ops));
        Ok(Self {
            service: Device::staged(pending)?,
            domain: Arc::new(Mutex::new(())),
            render: Some(render),
            vk_session,
            submit_seq: AtomicU64::new(1),
        })
    }

    pub fn sync(&self) -> &Device {
        &self.service
    }

    pub fn pool(&self, flags: vk::CommandPoolCreateFlags) -> Result<Pool> {
        let allowed = vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER
            | vk::CommandPoolCreateFlags::TRANSIENT;
        if !allowed.contains(flags) {
            return Err(Error::InvalidRange);
        }
        Ok(Pool {
            domain: self.domain.clone(),
            members: Vec::new(),
            reset_buffer: flags.contains(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
        })
    }

    pub fn image(&self, width: u32, height: u32) -> Result<Arc<Image>> {
        let device = self.render.as_ref().ok_or(Error::DeviceLost)?;
        Image::new(device.clone(), self.domain.clone(), width, height)
    }

    /// Copy all command references at submit time. Timeline waits retain
    /// only logical work. Hardware descriptors are private to each clear.
    pub fn submit(&self, buffers: &[Arc<Buffer>], submit: Submit) -> Result<Ticket> {
        if submit.queue != 0 {
            return Err(Error::InvalidSync);
        }
        let _lock = self.domain.lock().unwrap();
        let mut batch = Batch {
            session: self.vk_session.clone(),
            ..Batch::default()
        };
        for buffer in buffers {
            if !Arc::ptr_eq(&self.domain, &buffer.domain) || buffer.level != Level::PRIMARY {
                return Err(Error::InvalidSync);
            }
            if let Err(err) = batch.collect(buffer) {
                if matches!(err, Error::StaleObject) {
                    buffer
                        .data
                        .lock()
                        .unwrap()
                        .generation
                        .store(false, Ordering::Release);
                }
                return Err(err);
            }
        }
        if let Some(render) = &self.render
            && batch.work.iter().any(|work| !work.belongs_to(render))
        {
            return Err(Error::ForeignFile);
        }
        // Image waits can be held behind a timeline or discarded after a
        // failed job. Keep their projected layouts separate until retirement.
        let cancel = self.service.cancellation();
        let commit = batch.layouts.reserve(&cancel)?;
        let projection = commit.as_ref().map(layouts::Commit::admission);
        let submit_id = self.submit_seq.fetch_add(1, Ordering::Relaxed);
        let light = commit.is_none() && Work::light(&batch.work);
        let vk_session = self.vk_session.clone();
        let handover = render::Handover::default();
        let handed = handover.clone();
        let waker = self.service.waker();
        // Even without any work, waits hold back all that follows, and the
        // ticket follows all that came before.
        let ticket = self.service.submit_staged(
            submit,
            light,
            move || render::encode(batch.work, cancel, submit_id, vk_session, handover),
            move || Ok(render::finish(&handed, commit, waker)),
        )?;
        // The sole queue's domain lock remains held. These are projected
        // layouts at queue tail, never a GPU completion or visibility signal.
        if let Some(p) = projection {
            p.admit();
        } else {
            batch.layouts.publish();
        }
        for buffer in batch.buffers {
            buffer.data.lock().unwrap().pending.push(ticket.clone());
        }
        Ok(ticket)
    }
}

#[derive(Default)]
struct Batch {
    session: Option<Arc<vk_fast::Session>>,
    vertices: crate::device::graphics::VertexScratch,
    addresses: Option<Arc<address::Snapshot>>,
    layouts: layouts::Pending,
    budget: Budget,
    buffers: Vec<Arc<Buffer>>,
    work: Vec<Work>,
}

impl Batch {
    fn collect(&mut self, buffer: &Arc<Buffer>) -> Result<()> {
        let mut data = buffer.data.lock().unwrap();
        let state = data.state();
        let repeated = self.buffers.iter().any(|b| Arc::ptr_eq(b, buffer));
        if state != State::Executable && state != State::Pending {
            return Err(Error::InvalidSync);
        }
        if !data.simultaneous() && (state == State::Pending || repeated) {
            return Err(Error::Busy);
        }
        if !repeated {
            data.pending
                .try_reserve(1)
                .map_err(|_| Error::OutOfMemory)?;
            self.buffers
                .try_reserve(1)
                .map_err(|_| Error::OutOfMemory)?;
            self.buffers.push(buffer.clone());
        }
        let Recording::Sealed(stream) = &data.recording else {
            return Err(Error::InvalidSync);
        };
        // Each submission counts samples anew.
        let mut uses = query::samples::Uses::new(self.session.as_ref());
        // Local to this recording and admission. Any intervening op,
        // even one without GPU work, breaks a run of identical gathers.
        let mut prepared = None;
        for (op, _) in stream.iter() {
            let prior = prepared.take();
            self.budget = self.budget.after(op)?;
            self.work.try_reserve(1).map_err(|_| Error::OutOfMemory)?;
            match op {
                Op::Graphics(packet) => {
                    if let Some(mut draw) = packet.resolve()? {
                        // Validate the view selected at queue admission, including
                        // update-after-bind replacements and every visible mip.
                        if let Some((image, parts, layout)) = draw.sampled_parts() {
                            for part in parts.iter() {
                                self.layouts.apply(&layouts::Transition::new(
                                    image,
                                    part,
                                    Some(layout),
                                    None,
                                ))?;
                            }
                        }
                        if packet.preparation_ops() != 0 {
                            self.work
                                .try_reserve(1 + packet.preparation_ops())
                                .map_err(|_| Error::OutOfMemory)?;
                            if let Some(gather) = draw.prepare_indices(&mut self.vertices)? {
                                // The first gather remains a dependency of every
                                // raster in its run. A failed fence stops them all.
                                if let Some(i) = prior
                                    && let Some(Work::Gather(old)) = self.work.get(i)
                                    && gather.repeats(old)
                                {
                                    prepared = Some(i);
                                } else {
                                    prepared = Some(self.work.len());
                                    self.work.push(Work::Gather(gather));
                                }
                            } else {
                                let ops = draw.prepare_vertices(&mut self.vertices)?;
                                self.work
                                    .extend(ops.into_iter().flatten().map(Work::Transfer));
                            }
                        }
                        self.work.push(Work::Graphics(draw));
                    }
                }
                Op::VkPass(pass) => {
                    let resolved = pass.resolve(Some(&mut uses))?;
                    for (image, parts, layout) in resolved.sampled_parts() {
                        for part in parts.iter() {
                            self.layouts.apply_ref(image, part, Some(layout), None)?;
                        }
                    }
                    self.work.push(Work::VkPass(resolved));
                }
                Op::VkBlit(blit) => {
                    let resolved = blit.resolve()?;
                    let (image, part) = resolved.src.place(resolved.src_mip);
                    let layout = Some(resolved.src_layout);
                    self.layouts.apply_ref(&image, part, layout, None)?;
                    if let Some(Work::VkBlit(prev)) = self.work.last_mut()
                        && prev.try_merge(&resolved)
                    {
                        continue;
                    }
                    self.work.push(Work::VkBlit(resolved));
                }
                Op::VkCopy(copy) => {
                    self.work.push(Work::VkCopy(copy.resolve()?));
                }
                Op::VkClear(clear) => self.work.push(Work::VkClear(clear.resolve()?)),
                Op::VkDispatch(dispatch) => {
                    let resolved = dispatch.resolve()?;
                    for (image, parts, layout) in resolved.sampled_parts() {
                        for part in parts.iter() {
                            self.layouts.apply_ref(image, part, Some(layout), None)?;
                        }
                    }
                    self.work.push(Work::VkDispatch(resolved));
                }
                Op::Layout(layout) => self.layouts.apply(layout)?,
                Op::Event(event) => {
                    let job = event.resolve()?;
                    event.wait_images(|image, part, before, after| {
                        self.layouts
                            .wait(&layouts::Transition::new(image, part, before, after))
                    })?;
                    self.work.push(Work::Event(job));
                }
                Op::Query(q) => self.work.push(Work::Query(q.resolve()?)),
                Op::Samples(q) => self.work.push(Work::Samples(q.resolve(&mut uses)?)),
                Op::Transfer(transfer) => self.work.push(Work::Transfer(transfer.resolve()?)),
                Op::Clear(clear) => self.work.push(Work::Clear(clear.clone())),
                Op::Compute(dispatch) => {
                    let resolved = dispatch.resolve()?;
                    if let Some(image) = &resolved.storage_image {
                        self.layouts.apply_ref(
                            image,
                            0,
                            Some(ash::vk::ImageLayout::GENERAL),
                            None,
                        )?;
                    }
                    self.work.push(Work::Compute(resolved));
                }
                Op::Address(packet) => self
                    .work
                    .push(Work::Address(packet.resolve(&mut self.addresses)?)),
                Op::Secondary(child, generation) => {
                    if !generation.load(Ordering::Acquire) {
                        return Err(Error::StaleObject);
                    }
                    self.collect(child)?;
                }
            }
        }
        Ok(())
    }
}

pub struct Pool {
    domain: Arc<Mutex<()>>,
    members: Vec<Weak<Buffer>>,
    reset_buffer: bool,
}

impl Pool {
    pub fn allocate(&mut self, level: Level) -> Result<Arc<Buffer>> {
        if !matches!(level, Level::PRIMARY | Level::SECONDARY) {
            return Err(Error::InvalidRange);
        }
        let buffer = Arc::new(Buffer {
            domain: self.domain.clone(),
            reset_buffer: self.reset_buffer,
            level,
            recording: AtomicBool::new(false),
            data: Mutex::new(Data::new()),
        });
        self.members.retain(|m| m.strong_count() > 0);
        self.members.push(Arc::downgrade(&buffer));
        Ok(buffer)
    }

    pub fn reset(&mut self) -> Result<()> {
        let _lock = self.domain.lock().unwrap();
        let live = || self.members.iter().filter_map(Weak::upgrade);
        if live().any(|b| b.data.lock().unwrap().state() == State::Pending) {
            return Err(Error::Busy);
        }
        for buffer in live() {
            buffer.data.lock().unwrap().reset();
            buffer.recording.store(false, Ordering::Release);
        }
        Ok(())
    }

    pub fn free(&mut self, buffer: &Arc<Buffer>) -> Result<()> {
        let _lock = self.domain.lock().unwrap();
        let index = self
            .members
            .iter()
            .position(|m| m.as_ptr() == Arc::as_ptr(buffer))
            .ok_or(Error::StaleObject)?;
        let mut data = buffer.data.lock().unwrap();
        if data.state() == State::Pending {
            return Err(Error::Busy);
        }
        data.invalidate();
        data.recording = Recording::Freed;
        buffer.recording.store(false, Ordering::Release);
        self.members.swap_remove(index);
        Ok(())
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        let _lock = self.domain.lock().unwrap();
        for buffer in self.members.iter().filter_map(Weak::upgrade) {
            let mut data = buffer.data.lock().unwrap();
            data.invalidate();
            data.recording = Recording::Freed;
            buffer.recording.store(false, Ordering::Release);
        }
    }
}

pub struct Buffer {
    domain: Arc<Mutex<()>>,
    reset_buffer: bool,
    level: Level,
    recording: AtomicBool,
    data: Mutex<Data>,
}

impl Buffer {
    pub(crate) fn primary(&self) -> bool {
        self.level == Level::PRIMARY
    }
    pub(crate) fn is_recording(&self) -> bool {
        self.recording.load(Ordering::Acquire)
    }
    pub(crate) fn quick_state(&self) -> State {
        self.data.lock().unwrap().state()
    }
    pub fn state(&self) -> State {
        let _lock = self.domain.lock().unwrap();
        self.inspect(&mut std::collections::HashSet::new())
    }

    // The caller owns the shared domain lock. execute() only permits
    // primary -> secondary edges, so this takes at most two data locks in
    // that order. Inspect a repeated simultaneous-use generation once.
    fn inspect(&self, seen: &mut std::collections::HashSet<*const AtomicBool>) -> State {
        let mut data = self.data.lock().unwrap();
        if let Recording::Sealed(stream) = &data.recording {
            let invalid = stream.iter().any(|(op, _)| match op {
                Op::Graphics(packet) => packet.resolve_for(false).is_err(),
                Op::VkPass(packet) => packet.resolve(None).is_err(),
                Op::VkBlit(packet) => packet.resolve().is_err(),
                Op::VkCopy(packet) => packet.resolve().is_err(),
                Op::VkClear(clear) => clear.resolve().is_err(),
                Op::VkDispatch(packet) => packet.resolve().is_err(),
                Op::Clear(_) => false,
                Op::Compute(packet) => !packet.live(),
                Op::Address(packet) => !packet.live(),
                Op::Event(event) => !event.live(),
                Op::Query(q) => !q.live(),
                Op::Samples(q) => !q.live(),
                Op::Transfer(transfer) => transfer.resolve().is_err(),
                Op::Layout(layout) => layout.resolve().is_err(),
                Op::Secondary(child, generation) => {
                    if generation.load(Ordering::Acquire) && seen.insert(Arc::as_ptr(generation)) {
                        child.inspect(seen);
                    }
                    !generation.load(Ordering::Acquire)
                }
            });
            if invalid {
                data.generation.store(false, Ordering::Release);
            }
        }
        data.state()
    }

    pub fn begin(&self, usage: Usage) -> Result<()> {
        // A primary command buffer continues no pass, whatever it says.
        let usage = usage & !Usage::RENDER_PASS_CONTINUE;
        let allowed = Usage::ONE_TIME_SUBMIT | Usage::SIMULTANEOUS_USE;
        if !allowed.contains(usage) || (self.level == Level::PRIMARY && usage.contains(allowed)) {
            return Err(Error::InvalidSync);
        }
        let _lock = self.domain.lock().unwrap();
        let mut data = self.data.lock().unwrap();
        match data.state() {
            State::Initial => (),
            State::Pending | State::Recording => return Err(Error::Busy),
            State::Freed => return Err(Error::StaleObject),
            _ if !self.reset_buffer => return Err(Error::InvalidSync),
            _ => data.reset(),
        }
        data.usage = usage;
        data.recording = Recording::Open(Recorder::new(0));
        self.recording.store(true, Ordering::Release);
        Ok(())
    }

    pub fn reset(&self) -> Result<()> {
        if !self.reset_buffer {
            return Err(Error::InvalidSync);
        }
        let _lock = self.domain.lock().unwrap();
        let mut data = self.data.lock().unwrap();
        match data.state() {
            State::Pending => Err(Error::Busy),
            State::Freed => Err(Error::StaleObject),
            _ => {
                data.reset();
                self.recording.store(false, Ordering::Release);
                Ok(())
            }
        }
    }

    pub(crate) fn query(
        &self,
        op: query::Recorded,
        accesses: &[g31_execution::Access],
    ) -> Result<()> {
        self.data.lock().unwrap().push(Op::Query(op), accesses)
    }
    pub(crate) fn samples(
        &self,
        command: query::samples::Command,
        accesses: &[g31_execution::Access],
    ) -> Result<()> {
        self.data
            .lock()
            .unwrap()
            .push(Op::Samples(command), accesses)
    }
    pub(crate) fn event(&self, operation: event::Recorded) -> Result<()> {
        self.data.lock().unwrap().push(Op::Event(operation), &[])
    }
    pub(crate) fn graphics(&self, packet: crate::device::graphics::Recorded) -> Result<()> {
        let mut data = self.data.lock().unwrap();
        if let Some(draw) = packet.resolve_for(false)? {
            let (vertices, target) = draw.accesses();
            if let Some((args, counter, index)) = draw.indirect_access() {
                if draw.sampled_access()?.is_some() {
                    return Err(Error::InvalidRange);
                }
                if let Some(c) = counter {
                    return match (vertices, index) {
                        (Some(v), Some(i)) => {
                            data.push(Op::Graphics(packet), &[args, c, i, v, target])
                        }
                        (Some(v), None) | (None, Some(v)) => {
                            data.push(Op::Graphics(packet), &[args, c, v, target])
                        }
                        (None, None) => data.push(Op::Graphics(packet), &[args, c, target]),
                    };
                }
                return match (vertices, index) {
                    (Some(v), Some(i)) => data.push(Op::Graphics(packet), &[args, i, v, target]),
                    (Some(v), None) | (None, Some(v)) => {
                        data.push(Op::Graphics(packet), &[args, v, target])
                    }
                    (None, None) => data.push(Op::Graphics(packet), &[args, target]),
                };
            }
            if let Some(i) = draw.index_access() {
                let v = vertices.ok_or(Error::InvalidRange)?;
                return match draw.sampled_access()? {
                    Some(s) => data.push(Op::Graphics(packet), &[i, v, s, target]),
                    None => data.push(Op::Graphics(packet), &[i, v, target]),
                };
            }
            match (vertices, draw.sampled_access()?) {
                (Some(v), Some(s)) => data.push(Op::Graphics(packet), &[v, s, target]),
                (Some(v), None) | (None, Some(v)) => data.push(Op::Graphics(packet), &[v, target]),
                (None, None) => data.push(Op::Graphics(packet), &[target]),
            }
        } else {
            data.push(Op::Graphics(packet), &[])
        }
    }
    pub(crate) fn image_layout(
        &self,
        image: &Arc<crate::device::image::Binding>,
        before: Option<vk::ImageLayout>,
        after: Option<vk::ImageLayout>,
    ) -> Result<()> {
        self.image_layout_at(image, 0, before, after)
    }

    pub(crate) fn image_layout_at(
        &self,
        image: &Arc<crate::device::image::Binding>,
        part: u32,
        before: Option<vk::ImageLayout>,
        after: Option<vk::ImageLayout>,
    ) -> Result<()> {
        if part >= image.parts() {
            return Err(Error::InvalidRange);
        }
        self.data.lock().unwrap().push(
            Op::Layout(layouts::Transition::new(image, part, before, after)),
            &[],
        )
    }

    pub(crate) fn transfer(&self, operation: transfer::Recorded) -> Result<()> {
        let mut data = self.data.lock().unwrap();
        let (read, write) = operation.resolve()?.accesses();
        if let Some(read) = read {
            data.push(Op::Transfer(operation), &[read, write])
        } else {
            data.push(Op::Transfer(operation), &[write])
        }
    }

    pub(crate) fn address(&self, operation: address::Recorded) -> Result<()> {
        self.data.lock().unwrap().push(Op::Address(operation), &[])
    }

    pub(crate) fn dispatch(&self, operation: crate::device::Recorded) -> Result<()> {
        self.data.lock().unwrap().push(Op::Compute(operation), &[])
    }

    pub(crate) fn vk_dispatch(&self, operation: general::Recorded) -> Result<()> {
        self.data
            .lock()
            .unwrap()
            .push(Op::VkDispatch(operation), &[])
    }

    pub(crate) fn vk_pass(&self, operation: vk_fast::RecordedPass) -> Result<()> {
        let accesses = operation.attachment_accesses()?;
        self.data
            .lock()
            .unwrap()
            .push(Op::VkPass(operation), &accesses)
    }

    pub(crate) fn vk_blit(&self, operation: vk_fast::RecordedBlit) -> Result<()> {
        self.data.lock().unwrap().push(Op::VkBlit(operation), &[])
    }

    pub(crate) fn vk_clear(&self, operation: vk_fast::RecordedClear) -> Result<()> {
        let access = operation.resolve()?.access();
        self.data
            .lock()
            .unwrap()
            .push(Op::VkClear(operation), &[access])
    }

    pub(crate) fn vk_copy(&self, operation: vk_fast::RecordedCopy) -> Result<()> {
        self.data.lock().unwrap().push(Op::VkCopy(operation), &[])
    }

    pub(crate) fn invalidate_recording(&self) {
        let mut data = self.data.lock().unwrap();
        if matches!(data.recording, Recording::Open(_)) {
            data.invalidate();
            self.recording.store(false, Ordering::Release);
        }
    }

    pub fn clear(&self, image: &Arc<Image>, rgba: [u8; 4]) -> Result<()> {
        if !Arc::ptr_eq(&self.domain, &image.domain) {
            return Err(Error::ForeignFile);
        }
        let mut data = self.data.lock().unwrap();
        if data.state() != State::Recording {
            return Err(Error::InvalidSync);
        }
        let clear = Clear {
            image: image.clone(),
            rgba: u32::from_le_bytes(rgba),
        };
        data.push(Op::Clear(clear), &[image.access()])
    }

    pub fn execute(&self, secondary: &Arc<Buffer>) -> Result<()> {
        if self.level != Level::PRIMARY
            || secondary.level != Level::SECONDARY
            || !Arc::ptr_eq(&self.domain, &secondary.domain)
        {
            return Err(Error::InvalidSync);
        }
        let _lock = self.domain.lock().unwrap();
        let mut parent = self.data.lock().unwrap();
        if parent.state() != State::Recording {
            return Err(Error::InvalidSync);
        }
        let mut child = secondary.data.lock().unwrap();
        let state = child.state();
        if !(state == State::Executable || state == State::Pending && child.simultaneous()) {
            return Err(Error::InvalidSync);
        }
        child.parents.retain(|p| p.strong_count() > 0);
        let same_parent = child
            .parents
            .iter()
            .any(|p| p.as_ptr() == Arc::as_ptr(&parent.generation));
        if !child.simultaneous() && same_parent {
            return Err(Error::InvalidSync);
        }
        child
            .parents
            .try_reserve(1)
            .map_err(|_| Error::OutOfMemory)?;
        if let (Recording::Open(primary), Recording::Sealed(commands)) =
            (&mut parent.recording, &child.recording)
            && commands.uses_device_addresses()
        {
            primary.uses_device_addresses();
        }
        parent.push(
            Op::Secondary(secondary.clone(), child.generation.clone()),
            &[],
        )?;
        if !child.simultaneous() {
            for parent in child.parents.drain(..).filter_map(|p| p.upgrade()) {
                parent.store(false, Ordering::Release);
            }
        }
        if !same_parent {
            child.parents.push(Arc::downgrade(&parent.generation));
        }
        Ok(())
    }

    pub fn end(&self) -> Result<()> {
        let mut data = self.data.lock().unwrap();
        if data.state() != State::Recording {
            return Err(Error::InvalidSync);
        }
        let Recording::Open(recorder) = std::mem::replace(&mut data.recording, Recording::Invalid)
        else {
            return Err(Error::InvalidSync);
        };
        self.recording.store(false, Ordering::Release);
        data.recording = Recording::Sealed(recorder.seal());
        Ok(())
    }
}

#[cfg(test)]
pub(crate) fn host_fixture() -> Queue {
    Queue {
        service: Device::new(8, 1).unwrap(),
        domain: Arc::new(Mutex::new(())),
        render: None,
        vk_session: None,
        submit_seq: AtomicU64::new(1),
    }
}

#[cfg(test)]
fn inspect_work<T>(buffer: &Arc<Buffer>, select: impl Fn(Work) -> Option<T>) -> Result<Vec<T>> {
    let _lock = buffer.domain.lock().unwrap();
    let mut batch = Batch::default();
    // Resolve the real weak references and layout transitions in order,
    // without publishing layouts or admitting work to a device.
    batch.collect(buffer)?;
    batch
        .work
        .into_iter()
        .map(|work| select(work).ok_or(Error::InvalidSync))
        .collect()
}

/// Drive real collection and retirement manually to count poll boundaries
/// without conflating them with wall-clock scheduling of a test thread.
#[cfg(test)]
pub(crate) fn query_poll_fixture(
    buffer: &Arc<Buffer>,
    cancel: g31_execution::Cancellation,
) -> Result<g31_execution::Poll> {
    let jobs = inspect_work(buffer, |work| {
        matches!(work, Work::Query(_)).then_some(work)
    })?;
    render::encode(jobs, cancel, 0, None, render::Handover::default())
}

#[cfg(test)]
pub(crate) fn layout_poll_fixture(
    buffer: &Arc<Buffer>,
    cancel: g31_execution::Cancellation,
) -> Result<g31_execution::Poll> {
    let _lock = buffer.domain.lock().unwrap();
    let mut batch = Batch::default();
    batch.collect(buffer)?;
    let commit = batch.layouts.reserve(&cancel)?.ok_or(Error::InvalidRange)?;
    commit.admission().admit();
    let handover = render::Handover::default();
    let mut encode = render::encode(batch.work, cancel, 0, None, handover.clone())?;
    let mut finish = render::finish(&handover, Some(commit), g31_execution::Waker::default());
    let mut handed = false;
    Ok(Box::new(move || {
        handed = handed || encode()?;
        Ok(handed && finish()?)
    }))
}

#[cfg(test)]
pub(crate) fn inspect_addresses(buffer: &Arc<Buffer>) -> Result<Vec<address::Invocation>> {
    inspect_work(buffer, |w| match w {
        Work::Address(a) => Some(a),
        _ => None,
    })
}

#[cfg(test)]
pub(crate) fn inspect_vk_passes(buffer: &Arc<Buffer>) -> Result<Vec<vk_fast::ResolvedPass>> {
    inspect_work(buffer, |work| match work {
        Work::VkPass(pass) => Some(pass),
        _ => None,
    })
}

/// The same where there is other work as well.
#[cfg(test)]
pub(crate) fn find_vk_passes(buffer: &Arc<Buffer>) -> Result<Vec<vk_fast::ResolvedPass>> {
    let pass = |work| match work {
        Work::VkPass(pass) => Some(pass),
        _ => None,
    };
    Ok((inspect_work(buffer, Some)?.into_iter().filter_map(pass)).collect())
}

#[cfg(test)]
pub(crate) fn inspect_vk_dispatches(buffer: &Arc<Buffer>) -> Result<Vec<general::Resolved>> {
    inspect_work(buffer, |work| match work {
        Work::VkDispatch(dispatch) => Some(dispatch),
        _ => None,
    })
}

#[cfg(test)]
pub(crate) fn inspect_vk_blits(buffer: &Arc<Buffer>) -> Result<Vec<vk_fast::ResolvedBlit>> {
    inspect_work(buffer, |work| match work {
        Work::VkBlit(blit) => Some(blit),
        _ => None,
    })
}

#[cfg(test)]
pub(crate) fn inspect_vk_readback(
    buffer: &Arc<Buffer>,
) -> Result<(Vec<vk_fast::ResolvedPass>, vk_fast::ResolvedCopy)> {
    let _lock = buffer.domain.lock().unwrap();
    let mut batch = Batch::default();
    batch.collect(buffer)?;
    let Some(Work::VkCopy(copy)) = batch.work.pop() else {
        return Err(Error::InvalidSync);
    };
    let passes = batch
        .work
        .into_iter()
        .map(|w| match w {
            Work::VkPass(pass) => Ok(pass),
            _ => Err(Error::InvalidSync),
        })
        .collect::<Result<_>>()?;
    Ok((passes, copy))
}

#[cfg(test)]
pub(crate) fn inspect_graphics(
    buffer: &Arc<Buffer>,
) -> Result<Vec<crate::device::graphics::Invocation>> {
    inspect_work(buffer, |work| match work {
        Work::Graphics(draw) => Some(draw),
        _ => None,
    })
}

#[cfg(test)]
pub(crate) fn inspect_msaa_resolve(
    buffer: &Arc<Buffer>,
) -> Result<(vk_fast::ResolvedPass, crate::device::graphics::Invocation)> {
    let _lock = buffer.domain.lock().unwrap();
    let mut batch = Batch::default();
    batch.collect(buffer)?;
    let mut work = batch.work.into_iter();
    match (work.next(), work.next(), work.next()) {
        (Some(Work::VkPass(pass)), Some(Work::Graphics(resolve)), None) => Ok((pass, resolve)),
        _ => Err(Error::InvalidSync),
    }
}

#[cfg(test)]
pub(crate) fn inspect_transfers(buffer: &Arc<Buffer>) -> Result<Vec<transfer::Invocation>> {
    inspect_work(buffer, |work| match work {
        Work::Transfer(op) => Some(op),
        _ => None,
    })
}

#[cfg(test)]
pub(crate) fn inspect_dispatches(buffer: &Arc<Buffer>) -> Result<Vec<crate::device::Invocation>> {
    inspect_work(buffer, |work| match work {
        Work::Compute(cmd) => Some(cmd),
        _ => None,
    })
}
