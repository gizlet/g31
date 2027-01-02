//! Small passes that go to the kernel together.
//!
//! The two calls of the kernel for a pass take the CPU longer than the rest of its work, and
//! they push the code of the driver out of the caches. Who has several small passes to submit
//! can collect them: their vertex jobs become one chain of jobs, their fragment jobs another
//! one, and the kernel gets each chain once. The GPU keeps the jobs of a chain in order.
use super::*;
use crate::memory::Later;
use crate::triangle::batch::retire_heap;
use g31_bifrost::chain::{JOB_NUMBERS, NEXT_JOB, encode_texture_flush, fragment_numbers};
use std::sync::{MutexGuard, atomic::AtomicU64};

/// Passes of one chain.
const MOST: usize = 16;
/// Other jobs that a chain waits for.
const WAITS: usize = 8;
/// The fragment shaders of a chain run about so many tuples, which takes the GPU some
/// milliseconds. Everybody else has to wait for the end of a chain, and the kernel ends it
/// after half a second.
const WORK: u64 = 32 << 20;
/// Numbers that a small pass has for its jobs.
pub(crate) const JOBS: usize = 8;

/// The passes of a render file that wait for others to join them.
#[derive(Debug, Default)]
pub(crate) struct Chains {
    /// How many callers are collecting passes.
    open: AtomicUsize,
    /// The number of their fence, or 0 if there are none.
    waiting: AtomicU64,
    chain: Mutex<Option<Box<Chain>>>,
    numbers: AtomicUsize,
}

/// A small pass: where its jobs are, and what it has to do with others. The buffers among its
/// jobs keep all of that memory, and the GPU has none of it yet.
pub(crate) struct Place<'a> {
    /// Where the last vertex or tiler job has the address of the next one. A pass that only
    /// clears has no such job.
    pub link: Option<Later>,
    pub fragment: Later,
    /// Memory for another job.
    pub flush: Later,
    /// The number before those of its jobs.
    pub first: u16,
    /// The images that the pass draws to.
    pub written: &'a [&'a Buffer],
    /// The heap of the tiler, and the end of the part that the pass uses.
    pub heap: Option<(Buffer, u32)>,
    /// The tuples that its fragment shaders run.
    pub work: u64,
}

/// Jobs of one pass or of several.
pub(crate) struct Jobs {
    pub vertex: u64,
    pub vertex_buffers: Vec<u32>,
    pub fragment: u64,
    pub fragment_buffers: Vec<u32>,
    pub buffers: Vec<Buffer>,
    pub(crate) samples: SampleReads,
}

struct Chain {
    device: Device,
    fence: Fence,
    permit: Permit,
    jobs: Jobs,
    /// Where the last vertex or tiler job has the address of the next one.
    last_vertex: Option<Later>,
    /// The last fragment job and its number.
    last_fragment: (Later, u16),
    written: Vec<u32>,
    vertex_waits: Vec<Fence>,
    fragment_waits: Vec<Fence>,
    /// The heap whose rest the next pass can have, and where that starts.
    heap: Option<(Buffer, u32)>,
    /// Heaps that are full.
    full: Vec<Buffer>,
    passes: usize,
    work: u64,
}

impl std::fmt::Debug for Chain {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Chain")
            .field("fence", &self.fence)
            .field("passes", &self.passes)
            .finish_non_exhaustive()
    }
}

impl Chains {
    fn lock(&self) -> MutexGuard<'_, Option<Box<Chain>>> {
        self.chain.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Give the passes that wait to the kernel.
    pub(super) fn submit(&self) -> io::Result<()> {
        if self.waiting.load(Ordering::Acquire) == 0 {
            return Ok(());
        }
        self.submit_waiting(&mut self.lock(), None)
    }

    /// The same before a wait for `fence`. Nothing that the kernel has already needs the passes
    /// here, and who waits for that can have locks that the submission wants.
    pub(super) fn submit_for(&self, fence: &Fence) -> io::Result<()> {
        match self.waiting.load(Ordering::Acquire) == fence.id() {
            true => self.submit(),
            false => Ok(()),
        }
    }

    /// The same if one of them uses this buffer, which the kernel does not know yet.
    pub(crate) fn submit_users(&self, buffer: u32) -> io::Result<()> {
        if self.waiting.load(Ordering::Acquire) == 0 {
            return Ok(());
        }
        let mut chain = self.lock();
        let uses = |chain: &Chain| chain.jobs.buffers.iter().any(|b| b.handle() == buffer);
        match chain.as_deref().is_some_and(uses) {
            true => self.submit_waiting(&mut chain, None),
            false => Ok(()),
        }
    }

    /// The heap with the handle `kept` has another pass already.
    fn submit_waiting(&self, chain: &mut Option<Box<Chain>>, kept: Option<u32>) -> io::Result<()> {
        let Some(all) = chain.take() else {
            return Ok(());
        };
        let Chain {
            device,
            fence,
            permit,
            mut jobs,
            vertex_waits,
            fragment_waits,
            heap,
            full,
            ..
        } = *all;
        // Each of them gets locked, in the same order as everywhere else.
        jobs.buffers.sort_unstable_by_key(Buffer::handle);
        jobs.buffers.dedup_by_key(|buffer| buffer.handle());
        let vertex: Vec<&Fence> = vertex_waits.iter().collect();
        let fragment: Vec<&Fence> = fragment_waits.iter().collect();
        let result = device.submit_jobs(jobs, &vertex, &fragment, Some((fence.clone(), permit)));
        self.waiting.store(0, Ordering::Release);
        match result {
            Ok(_) => {
                let heaps = full.into_iter().chain(heap.map(|(heap, _)| heap));
                for heap in heaps.filter(|heap| Some(heap.handle()) != kept) {
                    retire_heap(&device, heap, &fence);
                }
                Ok(())
            }
            Err(e) => {
                fence.finish(Status::Failed(e.raw_os_error().unwrap_or(libc::EIO)));
                Err(e)
            }
        }
    }
}

impl Render {
    /// Jobs that wait for company go to the kernel if one of them uses this buffer.
    pub(crate) fn submit_users(&self, buffer: u32) -> io::Result<()> {
        self.row.submit_users(buffer)?;
        self.chains.submit_users(buffer)
    }

    /// The same before a wait for `fence`, if it is theirs.
    pub(super) fn submit_for(&self, fence: &Fence) -> io::Result<()> {
        if self.row.fence() == fence.id() {
            self.row.submit()?;
        }
        self.chains.submit_for(fence)
    }
}

impl Device {
    /// From here to the matching `submit_collected`, small passes wait for others.
    pub fn collect_passes(&self) {
        self.0.chains.open.fetch_add(1, Ordering::AcqRel);
    }

    /// The end of `collect_passes`.
    pub fn submit_collected(&self) -> io::Result<()> {
        self.0.chains.open.fetch_sub(1, Ordering::AcqRel);
        self.submit_chain()
    }

    /// Give all that waits for company to the kernel. Work that takes the CPU longer begins with
    /// this, so that the GPU has something to do meanwhile.
    pub fn submit_chain(&self) -> io::Result<()> {
        self.0.row.submit()?;
        self.0.chains.submit()
    }

    /// Whether the next small pass waits for others. If the GPU has nothing else to do, it
    /// starts with the first one at once.
    pub(crate) fn collects(&self) -> io::Result<bool> {
        let chains = &self.0.chains;
        Ok(chains.open.load(Ordering::Acquire) != 0
            && (chains.waiting.load(Ordering::Acquire) != 0 || self.service()?.is_busy()))
    }

    /// The number before those of the jobs of a small pass.
    pub(crate) fn first_job(&self) -> u16 {
        let pass = self.0.chains.numbers.fetch_add(1, Ordering::Relaxed);
        ((pass % 1024 + 1) * JOBS) as u16
    }

    /// So much of the heap of the passes that wait, and where it starts.
    pub(crate) fn part_of_heap(&self, bytes: u32) -> Option<(Buffer, u32)> {
        let mut guard = self.0.chains.lock();
        let chain = guard.as_mut().filter(|chain| chain.passes < MOST)?;
        let (heap, free) = chain.heap.as_mut()?;
        let (start, end) = (*free, free.checked_add(bytes)?);
        (u64::from(end) <= heap.size()).then(|| {
            *free = end;
            (heap.clone(), start)
        })
    }

    /// Let a small pass wait for others.
    pub(crate) fn join_chain(
        &self,
        place: Place<'_>,
        jobs: Jobs,
        vertex_waits: &[&Fence],
        fragment_waits: &[&Fence],
    ) -> io::Result<Fence> {
        // The kernel does not know of it yet.
        jobs.buffers.iter().for_each(Buffer::mark_submitted);
        let chains = &self.0.chains;
        let mut guard = chains.lock();
        let mut heap = place.heap.clone();
        if let Some(chain) = &*guard {
            // Vertex shaders run before all fragment shaders of their chain.
            let own = |f: &&Fence| f.id() == chain.fence.id();
            let drawn = |h: &u32| chain.written.contains(h);
            if chain.passes >= MOST
                || vertex_waits.iter().any(own)
                || jobs.vertex_buffers.iter().any(drawn)
                || chain.vertex_waits.len() + vertex_waits.len() > WAITS
                || chain.fragment_waits.len() + fragment_waits.len() > WAITS
            {
                // The rest of a heap that the last pass there has a part of stays here.
                if let (Some((own, end)), Some((last, free))) = (&mut heap, &chain.heap)
                    && own.handle() == last.handle()
                {
                    *end = *free;
                }
                let kept = heap.as_ref().map(|(heap, _)| heap.handle());
                chains.submit_waiting(&mut guard, kept)?;
            }
        }
        if let Some(chain) = &mut *guard {
            chain.link(&place, &jobs);
            chain.add(place, jobs, [vertex_waits, fragment_waits]);
        } else {
            let permit = self.service()?.take_waiting()?;
            let cloned = |waits: &[&Fence]| waits.iter().map(|&f| f.clone()).collect();
            let number = place.first + 2;
            number_fragment(place.fragment, number, 0);
            let fence = Fence::create(self, false)?;
            let id = fence.id();
            *guard = Some(Box::new(Chain {
                device: self.clone(),
                fence,
                permit,
                last_vertex: place.link,
                last_fragment: (place.fragment, number),
                written: place.written.iter().map(|b| b.handle()).collect(),
                vertex_waits: cloned(vertex_waits),
                fragment_waits: cloned(fragment_waits),
                heap,
                full: Vec::new(),
                jobs,
                passes: 1,
                work: place.work,
            }));
            chains.waiting.store(id, Ordering::Release);
        }
        let chain = guard
            .as_ref()
            .ok_or_else(|| invalid("no chain of passes"))?;
        let (fence, work) = (chain.fence.clone(), chain.work);
        if work > WORK {
            chains.submit_waiting(&mut guard, None)?;
        }
        Ok(fence)
    }
}

impl Chain {
    /// Have the jobs of a pass follow those that are there.
    fn link(&mut self, place: &Place<'_>, jobs: &Jobs) {
        let flush = place.first + 1;
        let (before, last) = self.last_fragment;
        let job = encode_texture_flush(flush, last, place.fragment.gpu);
        // SAFETY: the buffers of the chain and of `jobs` keep the memory, and the GPU has none
        // of these jobs yet.
        unsafe {
            if let Some(link) = place.link {
                match self.last_vertex.replace(link) {
                    Some(before) => before.write(&jobs.vertex.to_le_bytes()),
                    None => self.jobs.vertex = jobs.vertex,
                }
            }
            place.flush.write(&job);
            before
                .from(NEXT_JOB, 8)
                .write(&place.flush.gpu.to_le_bytes());
        }
        number_fragment(place.fragment, flush + 1, flush);
        self.last_fragment = (place.fragment, flush + 1);
    }

    fn add(&mut self, place: Place<'_>, jobs: Jobs, [vertex, fragment]: [&[&Fence]; 2]) {
        fn join(list: &mut Vec<u32>, more: impl IntoIterator<Item = u32>) {
            for handle in more {
                if !list.contains(&handle) {
                    list.push(handle);
                }
            }
        }
        let all = &mut self.jobs;
        join(&mut all.vertex_buffers, jobs.vertex_buffers);
        join(&mut all.fragment_buffers, jobs.fragment_buffers);
        join(&mut self.written, place.written.iter().map(|b| b.handle()));
        all.buffers.extend(jobs.buffers);
        all.samples.0.extend(jobs.samples.0);
        let own = self.fence.id();
        for (list, more) in [
            (&mut self.vertex_waits, vertex),
            (&mut self.fragment_waits, fragment),
        ] {
            for &fence in more {
                if fence.id() != own && !list.iter().any(|f| f.id() == fence.id()) {
                    list.push(fence.clone());
                }
            }
        }
        if let Some(heap) = place.heap {
            let own = heap.0.handle();
            match self.heap.replace(heap) {
                Some((old, _)) if old.handle() != own => self.full.push(old),
                // What others have taken since stays theirs.
                Some((_, free)) => {
                    if let Some((_, end)) = &mut self.heap {
                        *end = free.max(*end);
                    }
                }
                None => (),
            }
        }
        self.passes += 1;
        self.work += place.work;
    }
}

/// Write the number of a fragment job, and that of the one which has to end before it.
fn number_fragment(job: Later, number: u16, after: u16) {
    let numbers = fragment_numbers(number, after);
    // SAFETY: the caller has the buffers with the job, and the GPU does not have it yet.
    unsafe { job.from(JOB_NUMBERS, 8).write(&numbers) };
}
