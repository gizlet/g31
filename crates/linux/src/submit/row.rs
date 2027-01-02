//! Jobs without triangles that go to the kernel together.
//!
//! A call of the kernel takes the CPU as long as all other work for such a job, and the GPU
//! stands still between two jobs. While it is busy with others, jobs wait here for company.
//! They become one chain, which the kernel gets when the GPU has only one other job left,
//! when somebody needs what one of them leaves, or before any other job.
use super::*;
use std::ptr::NonNull;
use std::sync::{MutexGuard, TryLockError, atomic::AtomicU64};

/// Callers that one row takes jobs of.
const MOST: usize = 64;
/// Jobs of others that a row waits for.
const WAITS: usize = 12;
/// Buffers that the kernel has to know for it.
const BUFFERS: usize = 256;

/// Where the last of some jobs has the address of the next one.
pub(crate) struct Link(NonNull<u8>);

// SAFETY: this is only an address. Who makes it promises that nobody else writes there.
unsafe impl Send for Link {}

impl Link {
    /// # Safety
    /// The eight bytes there are mapped as long as the buffers of the jobs live, and nobody
    /// else uses them before the GPU has the jobs.
    pub unsafe fn new(at: NonNull<u8>) -> Self {
        Self(at)
    }

    fn set(&self, next: u64) {
        let next = next.to_le_bytes();
        // SAFETY: as whoever made this has promised.
        unsafe { std::ptr::copy_nonoverlapping(next.as_ptr(), self.0.as_ptr(), next.len()) };
    }
}

/// Jobs that follow each other, and what they have to do with others. All of them can run at
/// the same time.
pub(crate) struct Joining<'a> {
    pub first: u64,
    pub link: Link,
    /// Buffers that they read, such as vertices, and those that they write.
    pub read: &'a [&'a Buffer],
    pub written: &'a [&'a Buffer],
    pub readers: Readers<'a>,
    /// What has to stay until they have ended.
    pub kept: Vec<Buffer>,
    /// Images that the caller has the leases of.
    pub owned: &'a [crate::ImageWrite],
    pub waits: &'a [&'a Fence],
}

/// Jobs on their way to the kernel.
pub(super) struct Work {
    pub first: u64,
    pub fence: Fence,
    permit: Permit,
    /// The kernel puts jobs that name the same buffer in order.
    named: Vec<Buffer>,
    handles: Vec<u32>,
    kept: Vec<Buffer>,
    waits: Vec<Fence>,
    leases: Leases,
}

struct Row {
    device: Device,
    work: Work,
    link: Link,
    /// The buffers that its jobs write.
    written: Vec<u32>,
    callers: usize,
}

/// The jobs of a render file that wait for others to join them.
#[derive(Default)]
pub(crate) struct Waiting {
    /// The number of their fence, or 0 if there are none.
    fence: AtomicU64,
    row: Mutex<Option<Box<Row>>>,
    numbers: AtomicUsize,
}

impl std::fmt::Debug for Waiting {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let fence = self.fence.load(Ordering::Relaxed);
        f.debug_struct("Waiting").field("fence", &fence).finish()
    }
}

impl Work {
    pub fn new(first: u64, fence: Fence, permit: Permit) -> Self {
        Self {
            first,
            fence,
            permit,
            named: Vec::new(),
            handles: Vec::new(),
            kept: Vec::new(),
            waits: Vec::new(),
            leases: Leases::default(),
        }
    }

    pub fn name<'a>(&mut self, buffers: impl IntoIterator<Item = &'a Buffer>) {
        for buffer in buffers {
            let handle = buffer.handle();
            if !self.handles.contains(&handle) {
                self.handles.push(handle);
                self.named.push(buffer.clone());
            }
        }
    }

    pub fn keep(&mut self, buffers: Vec<Buffer>) {
        for buffer in buffers {
            // The last ones are nearly always the same.
            let known = |b: &Buffer| b.handle() == buffer.handle();
            if !self.kept.iter().rev().take(4).any(known) {
                self.kept.push(buffer);
            }
        }
    }

    /// Wait for these, as far as they have not ended yet.
    pub fn wait_for(&mut self, device: &Device, fences: &[&Fence]) -> io::Result<()> {
        for &fence in fences {
            if fence.0.render.id != device.id() {
                return Err(invalid("foreign syncobj"));
            }
            if fence.0.id == self.fence.0.id {
                continue;
            }
            fence.require_attached()?;
            let status = fence.status();
            if status != Status::Active {
                status.result()?;
            } else if !self.waits.iter().any(|f| f.0.id == fence.0.id) {
                self.waits.push(fence.clone());
            }
        }
        Ok(())
    }

    /// Take the leases of the images that the jobs read and write.
    pub fn lease(
        &mut self,
        writers: &[&Buffer],
        readers: Readers<'_>,
        owned: &[crate::ImageWrite],
        waits: &[&Fence],
    ) -> io::Result<()> {
        let owns = |buffer: &Buffer| owned.iter().any(|lease| lease.owns(buffer));
        let mut new = Leases::default();
        let mut take = || {
            for &image in readers.images {
                if writers.iter().any(|w| w.shares_image(image)) || owns(image) {
                    continue;
                }
                let read = image.image_read_after(waits);
                let read = read.or_else(|e| match readers.beside_others {
                    true => image.image_read_shared(),
                    false => Err(e),
                })?;
                new._samples.0.push(read);
            }
            for &image in writers {
                if owns(image) {
                    // The next pass with tile checksums may run under this lease.
                    image.invalidate_crc();
                } else {
                    new.writes.push(image.begin_image_write(None)?);
                }
            }
            Ok(())
        };
        if let Err(e) = take() {
            new.release(true);
            return Err(e);
        }
        new.tag(&self.fence);
        self.leases._samples.0.append(&mut new._samples.0);
        self.leases.writes.append(&mut new.writes);
        Ok(())
    }
}

impl Row {
    /// Whether these jobs can run beside those that are here.
    fn takes(&self, jobs: &Joining<'_>) -> bool {
        let writes = |buffer: &&Buffer| self.written.contains(&buffer.handle());
        let uses = |buffer: &&Buffer| self.work.handles.contains(&buffer.handle());
        self.callers < MOST
            && self.work.named.len() < BUFFERS
            && self.work.waits.len() + jobs.waits.len() <= WAITS
            && !jobs.read.iter().any(writes)
            && !jobs.readers.images.iter().any(writes)
            && !jobs.written.iter().any(uses)
    }

    fn add(&mut self, jobs: Joining<'_>) -> io::Result<()> {
        let work = &mut self.work;
        work.wait_for(&self.device, jobs.waits)?;
        work.lease(jobs.written, jobs.readers, jobs.owned, jobs.waits)?;
        let named = jobs.read.iter().chain(jobs.written);
        let named = named.chain(jobs.readers.images).copied();
        // The kernel does not know of the jobs yet.
        named.clone().for_each(Buffer::mark_submitted);
        work.name(named);
        work.keep(jobs.kept);
        self.written.extend(jobs.written.iter().map(|b| b.handle()));
        match self.callers {
            0 => work.first = jobs.first,
            _ => self.link.set(jobs.first),
        }
        self.link = jobs.link;
        self.callers += 1;
        Ok(())
    }
}

impl Waiting {
    fn lock(&self) -> MutexGuard<'_, Option<Box<Row>>> {
        self.row.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The number of the fence of these jobs, or 0.
    pub fn fence(&self) -> u64 {
        self.fence.load(Ordering::SeqCst)
    }

    /// Give all jobs to the kernel.
    pub fn submit(&self) -> io::Result<()> {
        match self.fence() {
            0 => Ok(()),
            _ => self.submit_row(&mut self.lock()),
        }
    }

    /// The same if one of them uses this buffer.
    pub fn submit_users(&self, buffer: u32) -> io::Result<()> {
        if self.fence() == 0 {
            return Ok(());
        }
        let mut row = self.lock();
        let uses = |row: &Row| row.work.handles.contains(&buffer);
        match row.as_deref().is_some_and(uses) {
            true => self.submit_row(&mut row),
            false => Ok(()),
        }
    }

    /// The same once the GPU has little else to do. The thread that retires jobs calls this,
    /// and others wait for that one.
    pub fn submit_idle(&self) {
        if self.fence() == 0 {
            return;
        }
        let mut row = match self.row.try_lock() {
            Ok(row) => row,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            // Who has it looks whether the GPU is idle, too.
            Err(TryLockError::WouldBlock) => return,
        };
        let Some(device) = row.as_ref().map(|row| row.device.clone()) else {
            return;
        };
        if !device.service().is_ok_and(|service| service.has_room()) {
            return;
        }
        // Behind a closed gate there is another job, which comes back to this thread.
        if let Ok(gate) = device.0.heap_fault_gate.try_read() {
            let _ = self.submit_through(&mut row, gate);
        }
    }

    fn submit_row(&self, row: &mut Option<Box<Row>>) -> io::Result<()> {
        let Some(device) = row.as_ref().map(|row| row.device.clone()) else {
            return Ok(());
        };
        let gate = device.0.pass_gate();
        self.submit_through(row, gate)
    }

    fn submit_through(
        &self,
        row: &mut Option<Box<Row>>,
        gate: RwLockReadGuard<'_, ()>,
    ) -> io::Result<()> {
        let Some(all) = row.take() else {
            return Ok(());
        };
        let Row { device, work, .. } = *all;
        let fence = work.fence.clone();
        let result = device.submit_work(work, &gate);
        self.fence.store(0, Ordering::SeqCst);
        if let Err(e) = &result {
            fence.finish(Status::Failed(e.raw_os_error().unwrap_or(libc::EIO)));
        }
        result
    }
}

impl Device {
    /// The number of the first of `count` jobs. Those of one row have different numbers.
    pub(crate) fn job_numbers(&self, count: usize) -> u16 {
        const END: usize = u16::MAX as usize;
        let next = |at: usize| if at + count > END { 1 } else { at.max(1) };
        let numbers = &self.0.row.numbers;
        let update = |at| Some(next(at) + count);
        let before = numbers.try_update(Ordering::Relaxed, Ordering::Relaxed, update);
        next(before.unwrap_or_default()) as u16
    }

    /// Let these jobs wait for others as long as the GPU is busy.
    pub(crate) fn join_row(&self, jobs: Joining<'_>) -> io::Result<Fence> {
        if self.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        // Passes that wait for company were there before.
        self.0.chains.submit()?;
        let waiting = &self.0.row;
        let mut guard = waiting.lock();
        if guard.as_ref().is_some_and(|row| !row.takes(&jobs)) {
            waiting.submit_row(&mut guard)?;
        }
        let service = self.service()?;
        if guard.is_none() {
            let permit = service.take_waiting()?;
            let fence = Fence::create(self, false)?;
            *guard = Some(Box::new(Row {
                device: self.clone(),
                work: Work::new(jobs.first, fence, permit),
                link: Link(NonNull::dangling()),
                written: Vec::new(),
                callers: 0,
            }));
        }
        let Some(row) = &mut *guard else {
            return Err(invalid("no row of jobs"));
        };
        let fence = row.work.fence.clone();
        let added = row.add(jobs);
        if row.callers == 0 {
            *guard = None;
            waiting.fence.store(0, Ordering::SeqCst);
            return added.and(Err(invalid("a row without jobs")));
        }
        waiting.fence.store(fence.id(), Ordering::SeqCst);
        added?;
        // The thread that retires jobs may have looked already.
        if service.has_room() {
            waiting.submit_row(&mut guard)?;
        }
        Ok(fence)
    }

    /// Give jobs without triangles to the kernel. Nobody closes the gate meanwhile.
    pub(super) fn submit_work(
        &self,
        work: Work,
        _gate: &RwLockReadGuard<'_, ()>,
    ) -> io::Result<()> {
        let Work {
            first,
            fence,
            permit,
            mut named,
            handles,
            mut kept,
            waits,
            leases,
        } = work;
        let mut syncs = Vec::with_capacity(waits.len());
        for wait in &waits {
            let status = wait.status();
            if status != Status::Active {
                status.result()?;
            } else {
                syncs.push(wait.0.handle);
            }
        }
        // Each of them gets locked once, in the same order as everywhere else.
        named.append(&mut kept);
        named.sort_unstable_by_key(Buffer::handle);
        named.dedup_by_key(|buffer| buffer.handle());
        let buffers = named;
        let request = |list: &[u32]| list.as_ptr() as u64;
        let mut req = drm::Submit {
            jc: first,
            in_syncs: if syncs.is_empty() { 0 } else { request(&syncs) },
            in_sync_count: syncs.len() as u32,
            out_sync: fence.0.handle,
            bo_handles: request(&handles),
            bo_handle_count: u32::try_from(handles.len()).map_err(io::Error::other)?,
            requirements: 0,
            ..Default::default()
        };
        let reservation = Reservation {
            permit,
            fence,
            spare: None,
        };
        let (mut pending, _) = reservation.pending(waits, buffers);
        pending.leases = leases;
        let mut locks = Vec::new();
        for buffer in &pending.buffers {
            if !(buffer.is_heap() || buffer.is_sealed() || buffer.is_client_ordered()) {
                locks.push(buffer.lock()?);
            }
        }
        if self.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        pending.buffers.iter().for_each(Buffer::mark_submitted);
        memory::memory_barrier();
        if let Err(error) = issue(&self.0, &mut req) {
            std::mem::take(&mut pending.leases).release(true);
            return Err(error);
        }
        pending.leases.accepted();
        pending.fence.0.deferred.store(false, Ordering::Release);
        drop(locks);
        pending.fast_retire = !cfg!(any(test, debug_assertions));
        self.service()?.enqueue_quiet(pending)
    }
}
