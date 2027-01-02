//! SSBO kernels use a private GPU output for the exact written
//! interval. The shared GL store waits for it on first use. Dispatching
//! contexts also retain the fence across deletion, orphaning and rebinding.
use super::*;
mod atomic;
pub(in crate::gl) use atomic::dispatch_atomic;
mod frozen;
mod geometry;
mod image;
pub(in crate::gl) use image::{dispatch_image, dispatch_vector, dispatch_word};
mod indirect;
mod kernel;
pub(in crate::gl) use kernel::{dispatch_kernel, find_images};
pub(super) use kernel::{sampled_images, write_resident};
mod texels;
pub(super) mod uniform;
use g31_compiler::{ScalarKernel, graphics::COUNTER_BUFFERS};
use g31_linux::{Buffer, Device, Fence, MemoryKind, Spares, Status};
pub(super) use geometry::{GeometryJob, preflight_geometry, publish_geometry};
pub(in crate::gl) use indirect::dispatch_indirect;
use std::{
    ops::Range,
    sync::atomic::AtomicBool,
    time::{Duration, Instant},
};

pub(super) const SHADER: u32 = 0x90d2;
/// Buffers with atomic counters.
pub(super) const COUNTERS: u32 = 0x92c0;
pub(super) const INDIRECT: u32 = 0x90ee;
pub(super) const DRAW: u32 = 0x8f3f;
const BINDING: u32 = 0x90d3;
const START: u32 = 0x90d4;
const SIZE: u32 = 0x90d5;
const COUNTER_BINDING: u32 = 0x92c1;
const COUNTER_START: u32 = 0x92c2;
const COUNTER_SIZE: u32 = 0x92c3;
pub(in crate::gl) const MAX_BINDINGS: usize = 16;
const ALIGN: usize = 4;
const COUNTS: [u32; 3] = [65535, 1, 1];
const LOCAL: [u32; 3] = [64, 1, 1];
const CONTEXT_LOST: u32 = 0x0507;
const TIMEOUT: Duration = Duration::from_secs(5);
const MAX_PENDING: usize = 32;

struct Indexed {
    store: Store,
    // Base tracks resizes. Explicit ranges retain the exact query values,
    // but never authorize accesses beyond the current store's byte length.
    span: Option<Range<usize>>,
}
impl Indexed {
    fn output(&self, capacity: usize, len: usize) -> Result<Range<usize>> {
        let span = self.span.clone().unwrap_or(0..capacity);
        let end = span
            .start
            .checked_add(len)
            .filter(|end| *end <= span.end && *end <= capacity)
            .ok_or(INVALID_OPERATION)?;
        Ok(span.start..end)
    }

    /// What there is of `len` bytes.
    fn part(&self, capacity: usize, len: usize) -> Range<usize> {
        let span = self.span.clone().unwrap_or(0..capacity);
        let end = span.start.saturating_add(len).min(span.end).min(capacity);
        span.start..end.max(span.start)
    }
}

// An orphaned command keeps its GL page charge until this dispatch
// retires, independently of how long the output stays in the GL store.
struct Submission {
    write: Arc<Write>,
    _command: Option<frozen::Frozen>,
}

#[derive(Default)]
pub(super) struct Bindings {
    pub generic: Option<Store>,
    pub indirect: Option<Store>,
    pub draw: Option<Store>,
    slots: [Option<Indexed>; MAX_BINDINGS],
    /// The same for the buffers of atomic counters.
    pub counter: Option<Store>,
    counters: [Option<Indexed>; COUNTER_BUFFERS],
    pending: VecDeque<Submission>,
    images: image::Queue,
    // A discarded raster packet and an unobserved output have no Write
    // to retain their submission. Track each final JS1 fence separately.
    generated: VecDeque<Fence>,
    /// Outputs of earlier captures and dispatches.
    spares: Arc<Spares>,
    codes: codes::Codes,
    issued: u64,
    last_feedback: u64,
    failed: Arc<AtomicBool>,
}
impl Bindings {
    fn track(&mut self, write: Arc<Write>, command: Option<frozen::Frozen>) {
        self.pending.push_back(Submission {
            write,
            _command: command,
        });
    }
    pub fn forget(&mut self, store: &Store) {
        let points = [
            &mut self.generic,
            &mut self.indirect,
            &mut self.draw,
            &mut self.counter,
        ];
        for slot in points {
            if slot.as_ref().is_some_and(|s| Arc::ptr_eq(s, store)) {
                *slot = None;
            }
        }
        for slot in self.slots.iter_mut().chain(&mut self.counters) {
            if slot.as_ref().is_some_and(|s| Arc::ptr_eq(&s.store, store)) {
                *slot = None;
            }
        }
    }

    pub(super) fn fail_generated(&self) {
        // Every published Write holds this same validity latch, even
        // when its next reader lives in a different shared context.
        self.failed.store(true, Ordering::Release)
    }
    pub(super) fn feedback_sequence(&self) -> u64 {
        self.last_feedback
    }
    /// Poll only up to the query's own high-water mark. A later dispatch
    /// or capture must not delay a result already ready on the GPU.
    pub(super) fn query_ready(&mut self, sequence: u64, wait: bool) -> Result<bool> {
        if self.failed.load(Ordering::Acquire) {
            return Err(CONTEXT_LOST);
        }
        let start = Instant::now();
        while self.issued - (self.pending.len() as u64) < sequence {
            let w = &self.pending.front().ok_or(INVALID_OPERATION)?.write;
            if !wait && w.fence.status() == Status::Active {
                return Ok(false);
            }
            w.wait(TIMEOUT.saturating_sub(start.elapsed()))?;
            self.pending.pop_front();
        }
        Ok(true)
    }
    fn poll(&mut self, drain: bool) -> Result<()> {
        if self.pending.is_empty() && self.generated.is_empty() {
            return Ok(());
        }
        let start = Instant::now();
        retire_generated(
            &mut self.generated,
            drain,
            |f| f.status() == Status::Active,
            |f| {
                f.wait(TIMEOUT.saturating_sub(start.elapsed()))
                    .map_err(|_| CONTEXT_LOST)
            },
        )
        .inspect_err(|_| self.failed.store(true, Ordering::Release))?;
        while let Some(Submission { write, .. }) = self.pending.front() {
            if write.failed.load(Ordering::Acquire) {
                return Err(CONTEXT_LOST);
            }
            if !drain && self.pending.len() < MAX_PENDING && write.fence.status() == Status::Active
            {
                break;
            }
            write.wait(TIMEOUT.saturating_sub(start.elapsed()))?;
            self.pending.pop_front();
        }
        Ok(())
    }
}

// Keep at most two complete generation chains in flight per context,
// across calls and across clears. A full drain includes the newest one.
fn retire_generated<T>(
    queue: &mut VecDeque<T>,
    drain: bool,
    active: impl Fn(&T) -> bool,
    mut wait: impl FnMut(&T) -> Result<()>,
) -> Result<()> {
    while let Some(fence) = queue.front() {
        if !drain && queue.len() < 2 && active(fence) {
            break;
        }
        wait(fence)?;
        queue.pop_front();
    }
    Ok(())
}

#[derive(Debug)]
struct Charge {
    budget: Arc<AtomicUsize>,
    bytes: usize,
}
impl Charge {
    fn reserve(budget: &Arc<AtomicUsize>, bytes: usize) -> Result<Self> {
        budget
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                n.checked_add(bytes).filter(|n| *n <= LIMIT)
            })
            .map_err(|_| OUT_OF_MEMORY)?;
        Ok(Self {
            budget: budget.clone(),
            bytes,
        })
    }
}
impl Drop for Charge {
    fn drop(&mut self) {
        self.budget.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

pub(super) struct Write {
    projection: Option<geometry::Projection>,
    target: Range<usize>,
    buffer: Buffer,
    fence: Fence,
    // A later readback can fail after glFinish retired the fence. Keep a
    // loss latch independent of queue membership and client buffer names.
    failed: Arc<AtomicBool>,
    _charge: Arc<Charge>,
    heir: Option<Arc<Heir>>,
    /// The part of the buffer object that has been read back already.
    known: Mutex<Range<usize>>,
}
impl Write {
    /// Stands for a job that leaves nothing in buffer objects, so that whoever
    /// waits for all jobs waits for it, too.
    fn nowhere(storage: &Bindings, code: &Buffer, fence: Fence) -> Arc<Self> {
        Arc::new(Self {
            projection: None,
            target: 0..0,
            buffer: code.clone(),
            fence,
            failed: storage.failed.clone(),
            _charge: Arc::new(Charge {
                budget: Arc::default(),
                bytes: 0,
            }),
            heir: None,
            known: Mutex::default(),
        })
    }
}
/// Hands a buffer on once nothing needs its bytes any more. Writes that follow
/// each other in the same memory share it.
struct Heir {
    buffer: Buffer,
    to: Arc<Spares>,
    failed: Arc<AtomicBool>,
}
impl Heir {
    fn new(storage: &Bindings, buffer: &Buffer) -> Arc<Self> {
        Arc::new(Self {
            buffer: buffer.clone(),
            to: storage.spares.clone(),
            failed: storage.failed.clone(),
        })
    }
}
impl Drop for Heir {
    fn drop(&mut self) {
        if !self.failed.load(Ordering::Acquire) {
            self.to.give(self.buffer.clone());
        }
    }
}
impl Write {
    /// Bytes from `from` on, of the target.
    fn read(&self, from: u64, dst: &mut [u8]) -> Result<()> {
        match &self.projection {
            Some(projection) => self.taken(projection.read(&self.buffer, dst)),
            None => self.read_memory(from, dst),
        }
    }
    /// Bytes of the memory that the job has written to. The caller has waited for it.
    fn read_memory(&self, from: u64, dst: &mut [u8]) -> Result<()> {
        self.taken(self.buffer.read_ended(from, dst))
    }
    fn taken(&self, read: std::io::Result<()>) -> Result<()> {
        read.map_err(|err| {
            if err.kind() == std::io::ErrorKind::OutOfMemory {
                return OUT_OF_MEMORY;
            }
            self.failed.store(true, Ordering::Release);
            CONTEXT_LOST
        })
    }
    fn wait(&self, timeout: Duration) -> Result<()> {
        if self.failed.load(Ordering::Acquire) || self.fence.wait(timeout).is_err() {
            self.failed.store(true, Ordering::Release);
            return Err(CONTEXT_LOST);
        }
        Ok(())
    }
}

impl Bytes {
    /// Where the GPU has these bytes from its last job for them, or is going to
    /// have them. Jobs that read them there wait for it by themselves.
    pub(super) fn written_on(&self, device: &Device, range: Range<usize>) -> Option<(Buffer, u64)> {
        let overlaps = |w: &&Arc<Write>| w.target.start < range.end && range.start < w.target.end;
        let write = self.writes.iter().rev().find(overlaps)?;
        let whole = covered(&range, &write.target)
            && write.projection.is_none()
            && write.buffer.file_id() == device.id()
            && !write.failed.load(Ordering::Acquire);
        whole.then(|| {
            (
                write.buffer.clone(),
                (range.start - write.target.start) as u64,
            )
        })
    }

    /// The write that has left the newest of all bytes in one buffer object.
    pub(super) fn resident(&self) -> Option<&Arc<Write>> {
        let whole = |w: &&Arc<Write>| {
            self.writes.len() == 1 && w.projection.is_none() && w.target == (0..self.data.len())
        };
        self.writes.back().filter(whole)
    }

    /// Makes the data right in `range` for somebody who only reads them. A
    /// buffer object that has the newest bytes keeps them.
    pub(super) fn read_range(&mut self, range: Range<usize>) -> Result<()> {
        let Some(write) = self.resident().cloned() else {
            return self.sync_range(range);
        };
        let mut known = write.known.lock().unwrap_or_else(|e| e.into_inner());
        if range.is_empty() || covered(&range, &known) {
            return Ok(());
        }
        write.wait(TIMEOUT)?;
        let bytes = &mut self.data[range.clone()];
        write.read(range.start as u64, bytes)?;
        let apart = known.is_empty() || range.start > known.end || known.start > range.end;
        *known = match apart {
            true => range,
            false => known.start.min(range.start)..known.end.max(range.end),
        };
        Ok(())
    }

    /// The bytes in `range` are about to change, and nobody needs the old ones.
    /// Those around them can still be with the GPU.
    pub(super) fn overwrite(&mut self, range: Range<usize>) -> Result<()> {
        if self.writes.iter().all(|w| covered(&w.target, &range)) {
            self.writes.clear();
        }
        self.sync_range(range)
    }

    pub(super) fn sync_range(&mut self, range: Range<usize>) -> Result<()> {
        if self.writes.is_empty() {
            return Ok(());
        }
        self.flush_overlays();
        // Resolve the prefix through the last overlapping write. This
        // preserves program order for partially overlapping dispatches while
        // independent CPU updates need not wait for another region's BO.
        let count = prefix(self.writes.iter().map(|w| &w.target), range);
        let start = Instant::now();
        for _ in 0..count {
            let write = self.writes.front().ok_or(INVALID_OPERATION)?;
            write.wait(TIMEOUT.saturating_sub(start.elapsed()))?;
            let dst = self
                .data
                .get_mut(write.target.clone())
                .ok_or(INVALID_OPERATION)?;
            // The shader cannot read old bytes and writes a tightly packed
            // prefix. The CPU copy preserves both neighbors of that prefix.
            write.read(0, dst)?;
            self.writes.pop_front();
            self.bump();
        }
        Ok(())
    }
}

fn prefix<'a>(
    writes: impl DoubleEndedIterator<Item = &'a Range<usize>> + ExactSizeIterator,
    range: Range<usize>,
) -> usize {
    if range.is_empty() {
        return 0;
    }
    let mut writes = writes;
    writes
        .rposition(|w| w.start < range.end && range.start < w.end)
        .map_or(0, |i| i + 1)
}

fn covered(old: &Range<usize>, new: &Range<usize>) -> bool {
    old.start >= new.start && old.end <= new.end
}

pub(super) fn readable(store: &Store) -> Result<StoreGuard<'_>> {
    let mut bytes = lock(store);
    if bytes.mapping.is_some() {
        return Err(INVALID_OPERATION);
    }
    let n = bytes.data.len();
    bytes.sync_range(0..n)?;
    Ok(bytes)
}

pub(super) fn readable_raw(store: &Store) -> Result<StoreGuard<'_>> {
    let mut bytes = lock_raw(store);
    if bytes.mapping.is_some() {
        return Err(INVALID_OPERATION);
    }
    let n = bytes.data.len();
    bytes.sync_range(0..n)?;
    Ok(bytes)
}

// Ordinary recording may throttle when a queue is full. Availability
// queries can only reap completed work, even at the high-water mark.
pub(super) fn raster_ready(c: &mut Binding) -> Result<bool> {
    let storage = &c.inputs.storage;
    if storage.failed.load(Ordering::Acquire)
        || c.frames.device.as_ref().is_some_and(Device::is_lost)
    {
        return Err(CONTEXT_LOST);
    }
    if storage
        .generated
        .iter()
        .any(|f| f.status() == Status::Active)
        || storage
            .pending
            .iter()
            .any(|s| s.write.fence.status() == Status::Active)
    {
        return Ok(false);
    }
    progress(c, false)?;
    Ok(c.inputs.storage.images.is_empty() && c.inputs.queries.poll_timers()?)
}

/// Like `raster_ready`, for flushing an ordinary offscreen FBO pass (`flush_to`).
/// An active SSBO write (`storage.pending`) never alters FBO attachments or
/// texture planes, and every VBO/EBO/UBO/TBO read already synced overlapping
/// writes during draw recording. Still check failure latches, generated
/// geometry, pending image publications, and timer queries.
pub(super) fn fbo_ready(c: &mut Binding) -> Result<bool> {
    let storage = &c.inputs.storage;
    if storage.failed.load(Ordering::Acquire)
        || c.frames.device.as_ref().is_some_and(Device::is_lost)
        || storage.pending.iter().any(|s| {
            s.write.failed.load(Ordering::Acquire)
                || !matches!(s.write.fence.status(), Status::Active | Status::Success)
        })
    {
        return Err(CONTEXT_LOST);
    }
    if storage
        .generated
        .iter()
        .any(|f| f.status() == Status::Active)
    {
        return Ok(false);
    }
    progress(c, false)?;
    Ok(c.inputs.storage.images.is_empty() && c.inputs.queries.poll_timers()?)
}

pub(super) fn progress(c: &mut Binding, all: bool) -> Result<()> {
    if all && super::drain_server_waits(c).is_err() {
        super::lose(c);
        return Err(CONTEXT_LOST);
    }
    super::handoff::ready(c, all)?;
    progress_storage_only(c, all)
}

pub(super) fn progress_storage_only(c: &mut Binding, all: bool) -> Result<()> {
    if c.inputs.submission_failed
        || c.inputs.storage.failed.load(Ordering::Acquire)
        || c.frames.device.as_ref().is_some_and(Device::is_lost)
        || c.inputs.storage.poll(all).is_err()
        || all && c.inputs.queries.finish_timers().is_err()
    {
        super::lose(c);
        return Err(CONTEXT_LOST);
    }
    c.inputs.storage.images.poll(all).inspect_err(|&err| {
        if err == CONTEXT_LOST {
            super::give_up(&mut c.inputs.submission_failed);
        }
    })
}

// A private image remains invisible to a surviving share group until
// published. No external GL owner remains to receive a retirement error.
pub(in crate::gl) fn retire_images(c: &mut Binding) {
    if !c.inputs.storage.images.is_empty() {
        let _ = image::drain(c);
    }
}

pub(in crate::gl) extern "C" fn finish() -> u32 {
    current(|c| Ok(progress(c, true).err().unwrap_or(0)))
}

fn bind(target: u32, index: u32, name: u32, range: Option<(isize, isize)>) {
    command(|c| {
        if target == uniform::TARGET {
            return uniform::bind(c, index, name, range);
        }
        if target == feedback::BUFFER {
            return feedback::bind_buffer(c, index, name, range);
        }
        if c.client != Client::Es {
            return Err(INVALID_ENUM);
        }
        let storage = &mut c.inputs.storage;
        let (generic, slots) = match target {
            SHADER => (&mut storage.generic, &mut storage.slots[..]),
            COUNTERS => (&mut storage.counter, &mut storage.counters[..]),
            _ => return Err(INVALID_ENUM),
        };
        let slot = slots.get_mut(index as usize).ok_or(INVALID_VALUE)?;
        let span = match range {
            Some((offset, size)) if name != 0 => {
                let start = usize::try_from(offset).map_err(|_| INVALID_VALUE)?;
                if !start.is_multiple_of(ALIGN) || size <= 0 {
                    return Err(INVALID_VALUE);
                }
                Some(start..start.checked_add(size as usize).ok_or(INVALID_VALUE)?)
            }
            _ => None,
        };
        let buffer = lock(&c.objects).buffers.bind(name, true)?;
        *generic = buffer.clone();
        *slot = buffer.map(|store| Indexed { store, span });
        Ok(())
    })
}
extern "C" fn base(target: u32, index: u32, name: u32) {
    bind(target, index, name, None)
}
extern "C" fn range(target: u32, index: u32, name: u32, offset: isize, size: isize) {
    bind(target, index, name, Some((offset, size)))
}

pub(super) fn integer(c: &Binding, name: u32) -> Result<i32> {
    match name {
        BINDING => Ok(number(&c.inputs.storage.generic)),
        COUNTER_BINDING => Ok(number(&c.inputs.storage.counter)),
        0x90ef => Ok(number(&c.inputs.storage.indirect)),
        0x8f43 => Ok(number(&c.inputs.storage.draw)),
        0x90d6 | 0x90da => Ok(0),
        0x90dd => Ok(MAX_BINDINGS as i32),
        // Bytes of a storage block, as many as ES 3.1 asks for.
        0x90de => Ok(1 << 27),
        0x90df => Ok(ALIGN as i32),
        _ => Err(INVALID_ENUM),
    }
}

fn indexed(c: &Binding, name: u32, index: u32) -> Result<i64> {
    if matches!(name, 0x8a28..=0x8a2a) {
        return c.inputs.uniform.indexed(c.client, name, index);
    }
    if matches!(name, 0x8c8f | 0x8c84 | 0x8c85) {
        return c.inputs.feedback.indexed(c.client, name, index);
    }
    if name == 0x0be2 || c.client == Client::Es && matches!(name, 0x80c8..=0x80cb | 0x8009 | 0x883d)
    {
        return c.raster.blend_param(name, index).map(i64::from);
    }
    if matches!(name, 0x82d6..=0x82d8 | 0x8f4f) {
        return vao::bindings::indexed(c, name, index);
    }
    if name == 0x8e52 {
        if index != 0 {
            return Err(INVALID_VALUE);
        }
        return Ok(i64::from(c.raster.samples.mask as i32));
    }
    if c.client != Client::Es {
        return Err(INVALID_ENUM);
    }
    let i = index as usize;
    match name {
        0x8f3a..=0x8f3e | 0x906e => crate::gl::texture::image::indexed(c, name, index),
        0x91be | 0x91bf => {
            let dims = if name == 0x91be {
                crate::gl::compute::MAX_GROUPS
            } else {
                crate::gl::compute::MAX_LOCAL
            };
            Ok(i64::from(*dims.get(i).ok_or(INVALID_VALUE)?))
        }
        BINDING | START | SIZE | COUNTER_BINDING | COUNTER_START | COUNTER_SIZE => {
            let slots = match name {
                BINDING | START | SIZE => &c.inputs.storage.slots[..],
                _ => &c.inputs.storage.counters[..],
            };
            let Some(b) = slots.get(i).ok_or(INVALID_VALUE)? else {
                return Ok(0);
            };
            // GLES 3.1 §6.7 returns zero for unspecified start/size
            // (BindBufferBase), independent of the current allocation.
            Ok(match name {
                BINDING | COUNTER_BINDING => i64::from(lock(&b.store).name),
                START | COUNTER_START => b.span.as_ref().map_or(0, |r| r.start as i64),
                _ => b.span.as_ref().map_or(0, |r| r.len() as i64),
            })
        }
        _ => Err(INVALID_ENUM),
    }
}
unsafe extern "C" fn query(name: u32, index: u32, out: *mut i32) {
    command(|c| {
        if out.is_null() {
            return Err(INVALID_VALUE);
        }
        if name == 0xc23 {
            let value = c.raster.components(index)?.map(i32::from);
            // SAFETY: COLOR_WRITEMASK returns exactly four components.
            unsafe { out.cast::<[i32; 4]>().write_unaligned(value) }
            return Ok(());
        }
        let v = indexed(c, name, index)?;
        let value = if matches!(name, BINDING | COUNTER_BINDING | uniform::BINDING | 0x8f3a) {
            v as i32
        } else {
            i32::try_from(v).unwrap_or(i32::MAX)
        };
        // SAFETY: this API writes one caller-provided integer.
        unsafe { out.write_unaligned(value) }
        Ok(())
    })
}
unsafe extern "C" fn query64(name: u32, index: u32, out: *mut i64) {
    command(|c| {
        if out.is_null() {
            return Err(INVALID_VALUE);
        }
        if name == 0xc23 {
            let value = c.raster.components(index)?.map(i64::from);
            // SAFETY: COLOR_WRITEMASK returns exactly four components.
            unsafe { out.cast::<[i64; 4]>().write_unaligned(value) }
            return Ok(());
        }
        let value = indexed(c, name, index)?;
        unsafe { out.write_unaligned(value) }
        Ok(())
    })
}
unsafe extern "C" fn integer64(name: u32, out: *mut i64) {
    command(|c| {
        if out.is_null() {
            return Err(INVALID_VALUE);
        }
        if name == crate::gl::legacy::alpha::REFERENCE && c.compatibility {
            let value = (f64::from(c.legacy.alpha.reference) * i64::MAX as f64).round() as i64;
            // SAFETY: GL_ALPHA_TEST_REF returns a single normalized number.
            unsafe { out.write_unaligned(value) }
            return Ok(());
        }
        if name == query::TIMESTAMP {
            let value = query::server_time(c)?;
            // SAFETY: GL_TIMESTAMP returns a single integer.
            unsafe { out.write_unaligned(value.min(i64::MAX as u64) as i64) }
            return Ok(());
        }
        if super::super::dispatch::values(c, name, |i, v| {
            // SAFETY: only a documented range query emits the second value.
            unsafe { out.add(i).write_unaligned(v.round() as i64) }
        })? {
            return Ok(());
        }
        if let Some(answer) = super::super::queries::answer(c, name)? {
            for (i, v) in answer.integers().enumerate() {
                // SAFETY: GL supplies the destination size for this name.
                unsafe { out.add(i).write_unaligned(v) }
            }
            return Ok(());
        }
        if name == 0x8005 {
            let value = c
                .raster
                .blend_color
                .map(|v| (f64::from(v) * f64::from(i32::MAX)).round() as i64);
            // SAFETY: four normalized GLints promoted to 64-bit components.
            unsafe { out.cast::<[i64; 4]>().write_unaligned(value) }
            return Ok(());
        }
        if name == 0xc23 {
            let value = c.raster.components(0)?.map(i64::from);
            // SAFETY: COLOR_WRITEMASK returns exactly four components.
            unsafe { out.cast::<[i64; 4]>().write_unaligned(value) }
            return Ok(());
        }
        let value = if name == uniform::BINDING {
            // Do not sign-extend a GLuint name through a GLint query.
            c.inputs
                .uniform
                .generic
                .as_ref()
                .map_or(0, |s| i64::from(lock(s).name))
        } else {
            i64::from(super::super::dispatch::integer(c, name)?)
        };
        unsafe { out.write_unaligned(value) }
        Ok(())
    })
}

fn boolean(name: u32, index: Option<u32>, out: *mut u8) {
    command(|c| {
        if out.is_null() {
            return Err(INVALID_VALUE);
        }
        if index.is_none()
            && super::super::dispatch::values(c, name, |i, v| {
                // SAFETY: same scalar or two-component GLboolean contract.
                unsafe { out.add(i).write(u8::from(v != 0.)) }
            })?
        {
            return Ok(());
        }
        if index.is_none()
            && let Some(answer) = super::super::queries::answer(c, name)?
        {
            for (i, v) in answer.floats().enumerate() {
                // SAFETY: GL supplies the destination size for this name.
                unsafe { out.add(i).write(u8::from(v != 0.)) }
            }
            return Ok(());
        }
        if name == crate::gl::legacy::alpha::REFERENCE && c.compatibility && index.is_none() {
            // SAFETY: GL_ALPHA_TEST_REF returns a single boolean.
            unsafe { out.write(u8::from(c.legacy.alpha.reference != 0.)) }
        } else if name == 0x8005 && index.is_none() {
            let value = c.raster.blend_color.map(|v| u8::from(v != 0.));
            // SAFETY: four GLboolean components in the application array.
            unsafe { out.cast::<[u8; 4]>().write_unaligned(value) }
        } else if name == 0xc23 {
            let value = c.raster.components(index.unwrap_or(0))?;
            // SAFETY: the GLboolean destination contains four components.
            unsafe { out.cast::<[u8; 4]>().write_unaligned(value) }
        } else {
            let value = if let Some(i) = index {
                indexed(c, name, i)? != 0
            } else {
                super::super::dispatch::integer(c, name)? != 0
            };
            // SAFETY: only scalar parameters reach this branch.
            unsafe { out.write(value.into()) }
        }
        Ok(())
    })
}
unsafe extern "C" fn get_boolean(name: u32, out: *mut u8) {
    boolean(name, None, out)
}
unsafe extern "C" fn get_boolean_i(name: u32, index: u32, out: *mut u8) {
    boolean(name, Some(index), out)
}

fn order(mask: u32, valid: u32) {
    command(|c| {
        if c.client != Client::Es {
            return Err(INVALID_OPERATION);
        }
        if mask != u32::MAX && mask & !valid != 0 {
            return Err(INVALID_VALUE);
        }
        if image::observes_writes(mask) {
            image::drain(c)?;
        }
        // Submission already occurred. All supported consumers take the
        // store lock and acquire its exact fence before reading. Poll only
        // for faults and retirement here, without stalling unrelated BOs.
        progress(c, false)
    })
}
extern "C" fn barrier(mask: u32) {
    order(mask, 0x3fef)
}
extern "C" fn by_region(mask: u32) {
    order(mask, 0x342c)
}

fn arguments(c: &Binding, offset: isize) -> Result<(Store, Range<usize>)> {
    if c.client != Client::Es || c.legacy.in_begin() {
        return Err(INVALID_OPERATION);
    }
    if c.inputs.submission_failed || c.inputs.storage.failed.load(Ordering::Acquire) {
        return Err(CONTEXT_LOST);
    }
    let offset = usize::try_from(offset).map_err(|_| INVALID_VALUE)?;
    if !offset.is_multiple_of(4) {
        return Err(INVALID_VALUE);
    }
    let store = c
        .inputs
        .storage
        .indirect
        .as_ref()
        .ok_or(INVALID_OPERATION)?;
    let b = lock(store);
    if b.mapping.is_some() {
        return Err(INVALID_OPERATION);
    }
    let end = offset
        .checked_add(12)
        .filter(|&n| n <= b.data.len())
        .ok_or(INVALID_OPERATION)?;
    Ok((store.clone(), offset..end))
}

/// The numbers of workgroups that are in a buffer, once the GPU has written
/// them.
pub(in crate::gl) fn indirect_groups(c: &Binding, offset: isize) -> Result<[u32; 3]> {
    let (store, range) = arguments(c, offset)?;
    let mut bytes = lock(&store);
    bytes.read_range(range.clone())?;
    let words = bytes.data[range].as_chunks::<4>().0;
    Ok(std::array::from_fn(|i| u32::from_le_bytes(words[i])))
}

/// Only the CPU fixture can inspect command words. Even in a shared
/// context it must not map a GPU-produced argument to emulate a dispatch.
pub(in crate::gl) fn indirect(c: &Binding, offset: isize) -> Result<[u32; 3]> {
    if c.frames.device.is_some() {
        return Err(INVALID_OPERATION);
    }
    let (store, range) = arguments(c, offset)?;
    let b = lock(&store);
    if b.mapping.is_some() || prefix(b.writes.iter().map(|w| &w.target), range.clone()) != 0 {
        return Err(INVALID_OPERATION);
    }
    let words = b
        .data
        .get(range)
        .ok_or(INVALID_OPERATION)?
        .as_chunks::<4>()
        .0;
    Ok(std::array::from_fn(|i| u32::from_le_bytes(words[i])))
}

fn output_bytes(indexed: bool, local: [u32; 3], groups: [u32; 3]) -> Result<usize> {
    if groups.into_iter().zip(COUNTS).any(|(v, max)| v > max) {
        return Err(INVALID_VALUE);
    }
    if local
        .into_iter()
        .zip(LOCAL)
        .any(|(v, max)| !(1..=max).contains(&v))
    {
        return Err(INVALID_OPERATION);
    }
    if groups.contains(&0) {
        return Ok(0);
    }
    if !indexed && (local != [1; 3] || groups != [1; 3]) {
        return Err(INVALID_OPERATION);
    }
    Ok(groups[0] as usize * local[0] as usize * 4)
}

fn classify(device: &Device, err: std::io::Error) -> u32 {
    use std::io::ErrorKind::*;
    if device.is_lost() {
        return CONTEXT_LOST;
    }
    match err.kind() {
        OutOfMemory | WouldBlock => OUT_OF_MEMORY,
        InvalidInput | Unsupported => INVALID_OPERATION,
        _ => CONTEXT_LOST,
    }
}

pub(in crate::gl) fn dispatch(
    c: &mut Binding,
    slot: u32,
    kernel: &ScalarKernel,
    words: &[u32],
    local: [u32; 3],
    groups: [u32; 3],
    indexed: bool,
) -> Result<()> {
    if c.client != Client::Es
        || c.legacy.in_begin()
        || indexed != kernel.indexed()
        || words.len() != usize::from(kernel.stats().input_words)
    {
        return Err(INVALID_OPERATION);
    }
    let len = output_bytes(indexed, local, groups)?;
    progress(c, false)?;
    if len == 0 {
        return Ok(());
    }
    let device = c.frames.device.as_ref().ok_or(INVALID_OPERATION)?;
    let buffers = &mut c.inputs.storage;
    let binding = buffers
        .slots
        .get(slot as usize)
        .and_then(Option::as_ref)
        .ok_or(INVALID_OPERATION)?;
    let store = binding.store.clone();
    let mut bytes = lock(&store);
    if bytes.mapping.is_some() {
        return Err(INVALID_OPERATION);
    }
    let target = binding.output(bytes.data.len(), len)?;
    if bytes
        .writes
        .iter()
        .any(|w| w.failed.load(Ordering::Acquire))
    {
        super::give_up(&mut c.inputs.submission_failed);
        return Err(CONTEXT_LOST);
    }
    let capacity = bytes.data.len();
    // A predecessor may belong to another context. A failed import must
    // also poison this context, even when the failed write leaves the store.
    let observe = |&error: &u32| {
        if error == CONTEXT_LOST {
            buffers.failed.store(true, Ordering::Release);
        }
    };
    if bytes.writes.len() >= MAX_PENDING
        || bytes
            .writes
            .back()
            .is_some_and(|prev| prev.buffer.file_id() != device.id())
    {
        // Sync objects are file-local. A new device cannot import an
        // internal dependency by reusing the old numeric sync handle.
        bytes.sync_range(0..capacity).inspect_err(observe)?;
    }
    bytes.writes.try_reserve(1).map_err(|_| OUT_OF_MEMORY)?;
    buffers.pending.try_reserve(1).map_err(|_| OUT_OF_MEMORY)?;
    let size = len.next_multiple_of(device.info().page_size as usize);
    let charge = match Charge::reserve(&bytes.gpu_budget, size) {
        Ok(charge) => charge,
        Err(_) => {
            bytes.sync_range(0..capacity).inspect_err(observe)?;
            buffers.poll(true)?;
            Charge::reserve(&bytes.gpu_budget, size)?
        }
    };
    let output = device.allocate(len as u32, MemoryKind::Data).map_err(|e| {
        let code = classify(device, e);
        if code == CONTEXT_LOST {
            super::give_up(&mut c.inputs.submission_failed);
        }
        code
    })?;
    // Each dispatch owns a new destination. No GEM buffer with an
    // outstanding exclusive GPU write is reused as staging storage.
    let previous = bytes.writes.back().map(|w| &w.fence);
    let result = if indexed {
        device.dispatch_1d_at(
            kernel,
            words,
            &output,
            0,
            groups[0],
            local[0],
            previous.as_slice(),
        )
    } else {
        device.dispatch_scalar_at(kernel, words, &output, 0, previous.as_slice())
    };
    let fence = result.map_err(|e| {
        let code = classify(device, e);
        if code == CONTEXT_LOST {
            super::give_up(&mut c.inputs.submission_failed);
        }
        code
    })?;
    let write = Arc::new(Write {
        projection: None,
        buffer: output,
        target,
        fence,
        failed: buffers.failed.clone(),
        _charge: Arc::new(charge),
        heir: None,
        known: Mutex::default(),
    });
    // Discard a superseded readback only after the replacement has been
    // accepted. The dispatching context still observes every fence.
    bytes
        .writes
        .retain(|old| !covered(&old.target, &write.target));
    bytes.writes.push_back(write.clone());
    buffers.track(write, None);
    buffers.issued += 1;
    Ok(())
}

/// A single vertex job produces up to four streams. Acquire distinct stores
/// in pointer order, but bind GPU outputs in variation order. The same GL
/// buffer may be used for disjoint ranges in separate streams.
///
/// `run` starts the job. It gets a buffer for each target, with room for `room`
/// vertices, of which the store takes the first `vertices`.
pub(super) fn capture(
    buffers: &mut Bindings,
    device: &Device,
    targets: &[feedback::Target],
    strides: &[u32],
    [vertices, room]: [usize; 2],
    run: impl FnOnce(&[&Buffer], &[&Fence]) -> std::io::Result<Fence>,
) -> Result<()> {
    if targets.is_empty() || targets.len() > 4 || vertices == 0 || room < vertices {
        return Err(INVALID_OPERATION);
    }
    if buffers.failed.load(Ordering::Acquire) || device.is_lost() {
        return Err(CONTEXT_LOST);
    }
    buffers.poll(buffers.pending.len() + targets.len() > MAX_PENDING)?;
    if strides.len() != targets.len()
        || targets
            .iter()
            .zip(strides)
            .any(|(t, &s)| vertices.checked_mul(s as usize) != Some(t.range.len()))
    {
        return Err(INVALID_OPERATION);
    }
    let mut stores = Vec::new();
    stores
        .try_reserve_exact(targets.len())
        .map_err(|_| OUT_OF_MEMORY)?;
    for (i, t) in targets.iter().enumerate() {
        if t.range.is_empty()
            || targets[..i].iter().any(|other| {
                Arc::ptr_eq(&t.store, &other.store)
                    && t.range.start < other.range.end
                    && other.range.start < t.range.end
            })
        {
            return Err(INVALID_OPERATION);
        }
        stores.push(&t.store)
    }
    stores.sort_unstable_by_key(|s| Arc::as_ptr(s));
    stores.dedup_by(|a, b| Arc::ptr_eq(a, b));
    let mut locked = Vec::new();
    locked
        .try_reserve_exact(stores.len())
        .map_err(|_| OUT_OF_MEMORY)?;
    let which = |t: &feedback::Target| {
        stores
            .iter()
            .position(|s| Arc::ptr_eq(s, &t.store))
            .unwrap()
    };
    for store in &stores {
        let mut bytes = lock(store);
        if bytes.mapping.is_some() {
            return Err(INVALID_OPERATION);
        }
        if bytes
            .writes
            .iter()
            .any(|w| w.failed.load(Ordering::Acquire))
        {
            return Err(CONTEXT_LOST);
        }
        if bytes.writes.len() + targets.len() > MAX_PENDING
            || bytes
                .writes
                .back()
                .is_some_and(|w| w.buffer.file_id() != device.id())
        {
            let n = bytes.data.len();
            bytes.sync_range(0..n)?;
        }
        bytes
            .writes
            .try_reserve(targets.len())
            .map_err(|_| OUT_OF_MEMORY)?;
        locked.push(bytes)
    }
    if targets
        .iter()
        .any(|t| t.range.end > locked[which(t)].data.len())
    {
        return Err(INVALID_OPERATION);
    }
    buffers
        .pending
        .try_reserve(targets.len())
        .map_err(|_| OUT_OF_MEMORY)?;
    let next = buffers
        .issued
        .checked_add(targets.len() as u64)
        .ok_or(OUT_OF_MEMORY)?;
    let mut outputs = Vec::new();
    outputs
        .try_reserve_exact(targets.len())
        .map_err(|_| OUT_OF_MEMORY)?;
    for (t, &stride) in targets.iter().zip(strides) {
        let len = room * stride as usize;
        let size = len.next_multiple_of(device.info().page_size as usize);
        let budget = &locked[which(t)].gpu_budget;
        let charge = match Charge::reserve(budget, size) {
            Ok(charge) => charge,
            Err(_) => {
                buffers.poll(true)?;
                for b in &mut locked {
                    let n = b.data.len();
                    b.sync_range(0..n)?;
                }
                Charge::reserve(&locked[which(t)].gpu_budget, size)?
            }
        };
        let bo = match buffers.spares.take(device, len as u32, MemoryKind::Data) {
            Some(bo) => bo,
            None => device
                .allocate(len as u32, MemoryKind::Data)
                .map_err(|e| classify(device, e))?,
        };
        outputs.push((bo, charge));
    }
    // Each previous queue entry is ordered after its store's predecessor.
    // Keep dependencies on all participating stores. New writes to distinct
    // subranges use private BOs and cannot overwrite an earlier snapshot.
    let mut deps = Vec::new();
    let mut dst = Vec::new();
    deps.try_reserve_exact(locked.len())
        .map_err(|_| OUT_OF_MEMORY)?;
    dst.try_reserve_exact(outputs.len())
        .map_err(|_| OUT_OF_MEMORY)?;
    deps.extend(
        locked
            .iter()
            .filter_map(|b| b.writes.back().map(|w| &w.fence)),
    );
    dst.extend(outputs.iter().map(|(buffer, _)| buffer));
    let fence = run(&dst, &deps).map_err(|e| classify(device, e))?;
    for (t, (buffer, charge)) in targets.iter().zip(outputs) {
        let bytes = &mut locked[which(t)];
        let heir = Heir::new(buffers, &buffer);
        let w = Arc::new(Write {
            projection: None,
            buffer,
            target: t.range.clone(),
            fence: fence.clone(),
            failed: buffers.failed.clone(),
            _charge: Arc::new(charge),
            heir: Some(heir),
            known: Mutex::default(),
        });
        bytes.writes.retain(|old| !covered(&old.target, &t.range));
        bytes.writes.push_back(w.clone());
        buffers.track(w, None);
    }
    buffers.issued = next;
    buffers.last_feedback = next;
    Ok(())
}

pub(super) fn lookup(name: &[u8]) -> *const c_void {
    match name {
        b"glBindBufferBase" => base as _,
        b"glBindBufferRange" => range as _,
        b"glGetBooleanv" => get_boolean as _,
        b"glGetBooleani_v" => get_boolean_i as _,
        b"glGetIntegeri_v" => query as _,
        b"glGetInteger64i_v" => query64 as _,
        b"glGetInteger64v" => integer64 as _,
        b"glMemoryBarrier" => barrier as _,
        b"glMemoryBarrierByRegion" => by_region as _,
        _ => null(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn generation_fences_survive_clears_and_unobserved_draws_until_finish() {
        let mut q = VecDeque::new();
        let mut waited = Vec::new();
        for value in 0..6 {
            retire_generated(
                &mut q,
                false,
                |_| true,
                |f| {
                    waited.push(*f);
                    Ok(())
                },
            )
            .unwrap();
            q.push_back(value);
            assert!(q.len() <= 2);
        }
        assert_eq!(waited, [0, 1, 2, 3]);
        assert_eq!(
            retire_generated(&mut q, false, |_| true, |_| Err(CONTEXT_LOST)),
            Err(CONTEXT_LOST)
        );
        assert_eq!(q, [4, 5]);
        retire_generated(
            &mut q,
            true,
            |_| true,
            |f| {
                waited.push(*f);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(waited, [0, 1, 2, 3, 4, 5]);
        assert!(q.is_empty());
        q.push_back(6);
        retire_generated(&mut q, false, |_| false, |_| Ok(())).unwrap();
        assert!(q.is_empty());
    }
    use crate::gl::dispatch::table;
    use std::ptr::null_mut;

    macro_rules! entry {
        ($api:ident, $name:literal, $sig:ty) => {{
            let addr = ($api.get_proc)($name.as_ptr());
            assert!(!addr.is_null());
            std::mem::transmute::<*const c_void, $sig>(addr)
        }};
    }

    #[test]
    fn indexed_ranges_are_transactional_and_base_tracks_reallocation() {
        // SAFETY: ordinary GL commands against a CPU-only ES context.
        unsafe {
            let api = &*table();
            let ctx = (api.create)(0x30a0, null_mut());
            assert!((api.bind)(ctx));
            let bind = entry!(
                api,
                c"glBindBufferRange",
                extern "C" fn(u32, u32, u32, isize, isize)
            );
            let base = entry!(api, c"glBindBufferBase", extern "C" fn(u32, u32, u32));
            let index = entry!(
                api,
                c"glGetIntegeri_v",
                unsafe extern "C" fn(u32, u32, *mut i32)
            );
            let wide = entry!(
                api,
                c"glGetInteger64i_v",
                unsafe extern "C" fn(u32, u32, *mut i64)
            );
            let error = entry!(api, c"glGetError", extern "C" fn() -> u32);
            let mut names = [0; 2];
            generate(2, names.as_mut_ptr());
            // The range can be selected before its backing store exists.
            bind(SHADER, 2, names[0], 4, 12);
            data(SHADER, 24, null(), 0x88e8);
            base(SHADER, 7, names[1]);
            data(SHADER, 64, null(), 0x88e8);
            assert_eq!(error(), 0);
            let get = |key, i| {
                let mut out = [-1i64; 2];
                wide(key, i, out.as_mut_ptr());
                assert_eq!(out[1], -1);
                out[0]
            };
            assert_eq!(get(BINDING, 2), i64::from(names[0]));
            assert_eq!([get(START, 2), get(SIZE, 2)], [4, 12]);
            assert_eq!([get(START, 7), get(SIZE, 7)], [0, 0]);
            for size in [64, 8] {
                data(SHADER, size, null(), 0x88e8);
                current(|c| {
                    let slots = &c.inputs.storage.slots;
                    let dynamic = slots[7].as_ref().unwrap();
                    let len = lock(&dynamic.store).data.len();
                    assert_eq!(len, size as usize);
                    assert_eq!(dynamic.output(len, len), Ok(0..len));
                    assert_eq!(dynamic.output(len, len + 1), Err(INVALID_OPERATION));
                    let explicit = slots[2].as_ref().unwrap();
                    assert_eq!(explicit.output(24, 12), Ok(4..16));
                    assert_eq!(explicit.output(24, 16), Err(INVALID_OPERATION));
                    assert_eq!(explicit.output(15, 12), Err(INVALID_OPERATION));
                    Ok(())
                });
            }
            for (slot, offset, len) in [(16, 0, 8), (2, 2, 12), (2, -4, 1), (2, 0, 0), (2, 4, -1)] {
                bind(SHADER, slot, names[0], offset, len);
                assert_eq!(error(), INVALID_VALUE);
                assert_eq!([get(START, 2), get(SIZE, 2)], [4, 12]);
                assert_eq!(current(|c| integer(c, BINDING)), names[1] as i32);
            }
            let mut limited = [-1i32; 2];
            let large = (i32::MAX as isize) + 1;
            bind(SHADER, 6, names[0], large, 4);
            assert_eq!(get(START, 6), large as i64);
            index(START, 6, limited.as_mut_ptr());
            assert_eq!(limited, [i32::MAX, -1]);
            assert_eq!(get(0x91be, 0), 65535);
            assert_eq!(
                [get(0x91bf, 0), get(0x91bf, 1), get(0x91bf, 2)],
                [128, 128, 64]
            );
            assert_eq!(get(0x91be, 3), -1);
            assert_eq!(error(), INVALID_VALUE);
            bind(SHADER, 2, 0, -1, -1);
            assert_eq!([get(BINDING, 2), get(START, 2), get(SIZE, 2)], [0, 0, 0]);
            assert_eq!(current(|c| integer(c, BINDING)), 0);
            delete(2, names.as_ptr());
            assert_eq!(get(BINDING, 6), 0);
            assert_eq!(get(BINDING, 7), 0);
            assert_eq!(error(), 0);
            assert!((api.unbind)(ctx));
            (api.destroy)(ctx);
        }
    }

    #[test]
    fn shared_indirect_mapping_and_copy_survive_other_contexts_name_reuse() {
        // SAFETY: the mapped pointers are used only until successful unmap.
        unsafe {
            let api = &*table();
            let first = (api.create)(0x30a0, null_mut());
            let second = (api.create)(0x30a0, first);
            assert!((api.bind)(first));
            let map = entry!(
                api,
                c"glMapBufferRange",
                extern "C" fn(u32, isize, isize, u32) -> Handle
            );
            let unmap = entry!(api, c"glUnmapBuffer", extern "C" fn(u32) -> u8);
            let copy = entry!(
                api,
                c"glCopyBufferSubData",
                extern "C" fn(u32, u32, isize, isize, isize)
            );
            let error = entry!(api, c"glGetError", extern "C" fn() -> u32);
            let mut name = 0;
            generate(1, &mut name);
            base(SHADER, 1, name);
            bind_buffer(INDIRECT, name);
            let seed = [0xffff_ffffu32, 23, 1, 1];
            data(SHADER, 16, seed.as_ptr().cast(), 0x88e8);
            let old = current(|c| Ok(Arc::downgrade(c.inputs.storage.indirect.as_ref().unwrap())));
            assert!((api.bind)(second));
            range(SHADER, 2, name, 4, 12);
            bind_buffer(INDIRECT, name);
            let captured = current(|c| indirect(c, 4));
            assert_eq!(captured, [23, 1, 1]);
            for (offset, code) in [
                (-4, INVALID_VALUE),
                (1, INVALID_VALUE),
                (8, INVALID_OPERATION),
                (isize::MAX - 3, INVALID_OPERATION),
            ] {
                current(|c| indirect(c, offset));
                assert_eq!(error(), code);
            }
            assert!((api.bind)(first));
            delete(1, &name);
            assert_eq!(current(|c| integer(c, 0x90ef)), 0);
            assert_eq!(current(|c| indexed(c, BINDING, 1)), 0);
            let mut fresh = 0;
            generate(1, &mut fresh);
            assert_eq!(fresh, name);
            bind_buffer(SHADER, fresh);
            data(SHADER, 24, [0x55u8; 24].as_ptr().cast(), 0x88e4);
            assert!((api.bind)(second));
            assert!(old.upgrade().is_some());
            let ptr = map(INDIRECT, 4, 12, 3).cast::<u32>();
            assert!(!ptr.is_null());
            ptr.write(17);
            current(|c| indirect(c, 4));
            assert_eq!(error(), INVALID_OPERATION);
            assert_eq!(unmap(SHADER), 1);
            assert_eq!(current(|c| indirect(c, 4)), [17, 1, 1]);
            assert_eq!(captured, [23, 1, 1]);
            bind_buffer(SHADER, fresh);
            copy(INDIRECT, SHADER, 4, 8, 12);
            let read = map(SHADER, 0, 24, 1).cast::<u32>();
            assert!(!read.is_null());
            assert_eq!(
                std::slice::from_raw_parts(read, 6),
                &[0x55555555, 0x55555555, 17, 1, 1, 0x55555555]
            );
            assert_eq!(unmap(SHADER), 1);
            delete(1, &fresh);
            // Same numeric name, different Arc. The original bindings stay live.
            assert_eq!(current(|c| indexed(c, BINDING, 2)), i64::from(name));
            assert_eq!(current(|c| indirect(c, 4)), [17, 1, 1]);
            base(SHADER, 2, 0);
            bind_buffer(INDIRECT, 0);
            assert!(old.upgrade().is_none());
            assert_eq!(error(), 0);
            assert!((api.unbind)(second));
            (api.destroy)(second);
            (api.destroy)(first);
        }
    }

    #[test]
    fn dispatch_dimensions_ranges_and_missing_device_are_checked_before_any_write() {
        assert_eq!(
            output_bytes(true, [64, 1, 1], [65535, 1, 1]),
            Ok(64 * 65535 * 4)
        );
        assert_eq!(output_bytes(true, [7, 1, 1], [3, 1, 1]), Ok(84));
        assert_eq!(
            output_bytes(true, [65, 1, 1], [1; 3]),
            Err(INVALID_OPERATION)
        );
        assert_eq!(
            output_bytes(true, [1; 3], [65536, 1, 1]),
            Err(INVALID_VALUE)
        );
        assert_eq!(output_bytes(true, [1; 3], [1, 2, 1]), Err(INVALID_VALUE));
        assert_eq!(
            output_bytes(false, [1; 3], [2, 1, 1]),
            Err(INVALID_OPERATION)
        );
        let mut c = Binding::new(Client::Es, Group::default());
        let kernel = g31_compiler::probe_kernel().unwrap();
        assert_eq!(
            dispatch(&mut c, 0, &kernel, &[1, 2, 3], [1; 3], [0, 1, 1], false),
            Ok(())
        );
        assert_eq!(
            dispatch(&mut c, 0, &kernel, &[1, 2, 3], [1; 3], [1; 3], false),
            Err(INVALID_OPERATION)
        );
        assert_eq!(
            dispatch(&mut c, 0, &kernel, &[1, 2, 3], [1; 3], [1; 3], true),
            Err(INVALID_OPERATION)
        );
        assert!(c.inputs.storage.pending.is_empty());
        assert_eq!(indirect(&c, 0), Err(INVALID_OPERATION));
    }

    #[test]
    fn disjoint_updates_do_not_require_stale_or_unrelated_bytes() {
        let writes = [4..16, 24..32, 12..20, 60..64];
        for (range, n) in [
            (0..4, 0),
            (4..8, 1),
            (28..32, 2),
            (8..16, 3),
            (20..24, 0),
            (60..64, 4),
            (8..8, 0),
        ] {
            assert_eq!(prefix(writes.iter(), range), n);
        }
        assert!(!covered(&(4..16), &(12..20)));
        assert!(covered(&(4..16), &(0..16)));
        let budget = Arc::new(AtomicUsize::new(0));
        let hold = Charge::reserve(&budget, LIMIT).unwrap();
        assert!(Charge::reserve(&budget, 1).is_err());
        assert_eq!(budget.load(Ordering::Acquire), LIMIT);
        drop(hold);
        assert_eq!(budget.load(Ordering::Acquire), 0);
    }

    #[test]
    fn barriers_and_new_buffer_targets_require_es_but_general_queries_still_work() {
        unsafe {
            let api = &*table();
            for client in [0x30a2, g31_abi::DESKTOP_COMPAT, 0x30a0] {
                let c = (api.create)(client, null_mut());
                assert!((api.bind)(c));
                let error = entry!(api, c"glGetError", extern "C" fn() -> u32);
                let wide = entry!(api, c"glGetInteger64v", unsafe extern "C" fn(u32, *mut i64));
                let memory = entry!(api, c"glMemoryBarrier", extern "C" fn(u32));
                let region = entry!(api, c"glMemoryBarrierByRegion", extern "C" fn(u32));
                let mut max = -1;
                wide(0x8869, &mut max);
                assert_eq!(max, MAX_ATTRIBS as i64);
                let es = client == 0x30a0;
                for target in [SHADER, INDIRECT] {
                    bind_buffer(target, 0);
                    assert_eq!(error(), if es { 0 } else { INVALID_ENUM });
                }
                memory(u32::MAX);
                assert_eq!(error(), if es { 0 } else { INVALID_OPERATION });
                if es {
                    memory(0x2043);
                    region(0x2000);
                    assert_eq!(error(), 0);
                    region(1);
                    assert_eq!(error(), INVALID_VALUE);
                    memory(0x10);
                    assert_eq!(error(), INVALID_VALUE);
                    wide(0x90de, &mut max);
                    assert_eq!(max, 1 << 27);
                    assert_eq!(finish(), 0);
                }
                assert!((api.unbind)(c));
                (api.destroy)(c);
            }
        }
    }
}
