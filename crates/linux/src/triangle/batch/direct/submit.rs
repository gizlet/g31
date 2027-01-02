//! What belongs to a pass as a whole, and its way to the GPU.
use super::*;
use crate::submit::chain::{self, SharedHeap};
use std::sync::Arc;

/// A pass with so many draws can wait for others, to go to the kernel together with them.
const SMALL: usize = chain::JOBS / encode::JOBS;
const VERTEX: u8 = 1;
const FRAGMENT: u8 = 2;

/// The buffers of a pass. The kernel puts jobs that name the same buffer in order, so it gets
/// to know those that others can use as well. The rest only has to stay.
#[derive(Default)]
struct Uses(Vec<(u32, u8, Buffer)>);

impl Uses {
    /// `jobs` are those that name it.
    fn add(&mut self, buffer: Buffer, jobs: u8) {
        self.0.push((buffer.handle(), jobs, buffer));
    }

    fn all(&mut self, buffers: impl IntoIterator<Item = Buffer>, jobs: u8) {
        for buffer in buffers {
            self.add(buffer, jobs);
        }
    }

    /// The names for both jobs, and each buffer once.
    fn finish(mut self) -> ([Vec<u32>; 2], Vec<Buffer>) {
        self.0.sort_unstable_by_key(|&(handle, ..)| handle);
        let mut names = [VERTEX, FRAGMENT].map(|_| Vec::with_capacity(self.0.len()));
        let mut buffers = crate::submit::take_buffer_vec(self.0.len());
        for (handle, jobs, buffer) in self.0 {
            for (list, job) in names.iter_mut().zip([VERTEX, FRAGMENT]) {
                if jobs & job != 0 && list.last() != Some(&handle) {
                    list.push(handle);
                }
            }
            if buffers
                .last()
                .is_none_or(|last: &Buffer| last.handle() != handle)
            {
                buffers.push(buffer);
            }
        }
        (names, buffers)
    }
}

/// Memory for the lists of the tiler.
enum Heap {
    /// Nobody else uses it.
    Own(Buffer),
    /// The pass has the part that starts here, and of this length.
    Part(Arc<SharedHeap>, [u32; 2]),
}

impl Heap {
    fn buffer(&self) -> &Buffer {
        match self {
            Self::Own(buffer) => buffer,
            Self::Part(heap, _) => heap.buffer(),
        }
    }

    /// Jobs with this fence use it. Others can have it later.
    fn used_by(self, device: &Device, fence: &Fence) {
        match self {
            Self::Own(buffer) => pool::retire_heap(device, buffer, fence),
            Self::Part(heap, _) => heap.used_by(fence),
        }
    }
}

impl Pass<'_> {
    /// The heap for the draws of all parts, and the size that the context of the tiler is made
    /// for. A pass that waits for others `shares` theirs.
    fn heap<S>(&self, parts: &[Encoder<'_, '_, S>], shares: bool) -> io::Result<(Heap, u32)> {
        let device = self.device;
        // These are only addresses, but the GPU has to wait for each piece of
        // memory that it writes to in a new heap. Few sizes keep that rare.
        let all = parts.iter().map(|part| part.primitives).sum();
        let bytes = packed::heap_bytes(self.frame.size, std::iter::once((true, all)))?;
        let bytes = bytes.next_power_of_two();
        if !shares {
            return Ok((Heap::Own(pool::heap(device, bytes)?), bytes));
        }
        let mut load = packed::HeapLoad::new(self.frame.size);
        parts.iter().for_each(|part| load.add_all(&part.load));
        let part = load.bytes(device.info().shader_count());
        let heap = match device.part_of_heap(part) {
            Some((heap, start)) => Heap::Part(heap, [start, part]),
            None => {
                let buffer = pool::heap(device, bytes)?;
                match u64::from(part) <= buffer.size() {
                    true => Heap::Part(SharedHeap::new(device, buffer, part), [0, part]),
                    false => Heap::Own(buffer),
                }
            }
        };
        Ok((heap, bytes))
    }

    /// The memory that threads need, if some shader does.
    pub(super) fn scratch<S>(
        &self,
        parts: &[Encoder<'_, '_, S>],
    ) -> io::Result<Option<tls::Layout>> {
        let programs = parts.iter().flat_map(|part| &part.programs);
        let stack = programs.map(|f| f.program.fragment_config().tls_per_thread);
        stack
            .max()
            .filter(|&bytes| bytes != 0)
            .map(|bytes| tls::Layout::new(self.device.info(), bytes, 0, false))
            .transpose()
    }

    /// Write what belongs to the pass as a whole: the context of the tiler with
    /// its heap, and the memory of threads.
    pub(super) fn finish(
        &self,
        (heap, heap_bytes): (u64, u32),
        part: Option<[u32; 2]>,
        scratch: Option<[u8; 32]>,
    ) -> io::Result<()> {
        let tiler = g31_bifrost::Tiler {
            extent: self.frame.size,
            samples: self.frame.mode.samples(),
            features: self.device.info().tiler_features,
            heap_gpu: heap,
            heap_bytes,
        };
        let mut tiler = tiler
            .encode(self.start.tiler.gpu)
            .map_err(io::Error::other)?;
        if let Some([start, bytes]) = part {
            g31_bifrost::use_part_of_heap(&mut tiler, heap + u64::from(start), bytes)
                .map_err(io::Error::other)?;
        }
        let mut storage = [0u8; encode::STORAGE_BYTES];
        match scratch {
            Some(words) => storage[..32].copy_from_slice(&words),
            None => storage[4] = 31,
        }
        // SAFETY: the supply has all memory, and no job has been submitted.
        unsafe {
            self.start.tiler.write(&tiler);
            self.start.storage.write(&storage);
        }
        Ok(())
    }
}

/// Put the jobs of all parts of a pass in one chain, which can be empty.
pub(super) fn join<S>(parts: &[Encoder<'_, '_, S>]) -> memory::Jobs {
    let mut all = memory::Jobs::default();
    let mut last = 0;
    for part in parts {
        // SAFETY: the parts have all memory, and no job has been submitted.
        unsafe {
            all.append(&part.jobs);
            if let Some(before) = part.first.as_ref().filter(|_| last != 0) {
                before.write(last);
            }
        }
        // It counts only the jobs of this part, which can be none.
        last = match part.chain.last() {
            0 => last,
            own => own,
        };
    }
    all
}

impl Device {
    /// Write the pass and hand it to the GPU. The `preload` is what the only target has, for a
    /// program that brings it into the tiles.
    pub(super) fn submit_calls<'a, C: Calls + ?Sized>(
        &'a self,
        frame: Frame<'a>,
        preload: Option<(&'a Program, &'a SampledImage)>,
        calls: &'a C,
        checksums: Option<Checksums>,
        waits: PassWaits<'a>,
    ) -> io::Result<Tried<Fence>> {
        let count = calls.count();
        if count > MAX_DRAWS {
            return Ok(Tried::TooLarge);
        }
        let small =
            count <= SMALL && checksums.is_none() && waits.queries.is_empty() && frame.is_private();
        let number = match small && self.collects()? {
            true => Some(self.first_job()),
            false => {
                // The GPU has something to do meanwhile.
                self.submit_chain()?;
                None
            }
        };
        let queries = crate::triangle::occlusion::Batch::of(self, waits.queries)?;
        let mut supply = Shared::new(self);
        let mut memory = block(&mut supply, encode::FIXED)?;
        let mut pass = Pass::new(self, frame, queries, &mut memory);
        (pass.waits, pass.preload) = (number, preload);
        let parts = match self.1.helpers {
            true => crew::parts(count, SHARE),
            false => 1,
        };
        let (mut one, mut several);
        let (tried, parts) = if parts == 1 {
            one = Encoder::new(&pass, memory, supply, 0);
            (one.write(calls, 0..count)?, std::slice::from_mut(&mut one))
        } else {
            let first = (memory, supply);
            match encode(&pass, first, || Shared::new(self), calls, parts)? {
                Tried::Done(all) => {
                    several = all;
                    (Tried::Done(()), &mut several[..])
                }
                Tried::Refused => (Tried::Refused, &mut [][..]),
                Tried::TooLarge => (Tried::TooLarge, &mut [][..]),
            }
        };
        match tried {
            Tried::Done(()) => pass.submit(parts, checksums, waits).map(Tried::Done),
            Tried::Refused => Ok(Tried::Refused),
            Tried::TooLarge => Ok(Tried::TooLarge),
        }
    }
}

impl Device {
    /// Go on with the other frames of a pass whose first one has this fence. Each of them draws
    /// other tiles, and sees what the first one does.
    fn submit_frames(
        &self,
        first: Fence,
        frames: &[crate::memory::Later],
        names: &[u32],
        (buffers, leases): (Vec<Buffer>, crate::submit::SampleReads),
    ) -> io::Result<Fence> {
        let mut finish = first;
        let mut leases = Some(leases);
        for (at, place) in frames.iter().enumerate() {
            let last = at + 1 == frames.len();
            let next = self.submit_graphics_pair_waits_opt(
                0,
                &[],
                place.gpu,
                names,
                buffers.clone(),
                leases.take_if(|_| last).unwrap_or_default(),
                &[],
                &[&finish],
                false,
            );
            finish = match next {
                Ok(next) => next,
                Err(e) => {
                    // Who gets no fence takes the images for free.
                    finish.wait(std::time::Duration::from_secs(5))?;
                    return Err(e);
                }
            };
        }
        Ok(finish)
    }
}

impl Pass<'_> {
    fn submit(
        &self,
        parts: &mut [Encoder<'_, '_, Shared<'_>>],
        checksums: Option<Checksums>,
        waits: PassWaits<'_>,
    ) -> io::Result<Fence> {
        let device = self.device;
        let jobs = join(parts);
        let [_, top, _, bottom] = self.frame.tiles();
        let bands = bands::Rows::cut(parts.iter().map(|part| &part.long), [top, bottom]);
        let mut frames = Vec::new();
        for _ in bands.iter().flatten().skip(1) {
            let mut memory = block(&mut parts[0].supply, self.frame.bytes() + 64)?;
            frames.push(memory.leave(self.frame.bytes(), 64));
        }
        // All that looks at the whole pass at once is for those with a single job.
        let checksums = checksums.filter(|_| bands.is_none());
        let mut uses = Uses(Vec::with_capacity(16));
        let mut pieces = Vec::new();
        for part in &mut *parts {
            uses.all(part.vertices.drain(..), VERTEX);
            // What only passes of this driver have does not need a name.
            uses.all(part.supply.kept.drain(..), 0);
            pieces.append(&mut part.supply.pieces);
        }
        let written: Vec<&Buffer> = self.frame.images().collect();
        let programs = parts.iter().flat_map(|part| &part.programs);
        let samples = programs.clone().any(|f| f.program.samples_in_vertices());
        let tables = parts.iter().map(|part| &part.textures);
        let (sources, planes) = textures::buffers_of(tables, &written)?;
        // Who draws an image of several processes next has to know of this pass.
        let alone = bands.is_some() || !sources.iter().all(Buffer::private_image);
        let mut waiting = self.waits.filter(|_| !alone);
        let mut heap = None;
        if jobs.first != 0 {
            let scratch = self.scratch(parts)?;
            if scratch.is_some() {
                // There is memory for the threads of a few passes only.
                waiting = None;
            }
            let (own, bytes) = self.heap(parts, waiting.is_some())?;
            let scratch = match scratch {
                Some(layout) => {
                    let bytes = layout.tls_bytes();
                    let pool = device.1.pool.as_ref();
                    let (buffer, at) = match pool.and_then(|p| p.acquire_tls_slot(device, bytes)) {
                        Some(found) => found,
                        None => (device.allocate(bytes, MemoryKind::Data)?, 0),
                    };
                    let place = Some((buffer.mapping(), at));
                    let words = layout.encode_direct(buffer.mapping(), place)?;
                    uses.add(buffer, 0);
                    Some(words.1)
                }
                None => None,
            };
            let part = match &own {
                Heap::Own(_) => None,
                Heap::Part(_, part) => Some(*part),
            };
            self.finish((own.buffer().gpu_va(), bytes), part, scratch)?;
            uses.add(own.buffer().clone(), 0);
            heap = Some(own);
        }
        let mut frame = [0u8; frame::MAX_BYTES];
        let frame = &mut frame[..self.frame.bytes()];
        let preload = parts.iter().find_map(|part| part.preload);
        let encode = |job: u64, rows: Option<[u32; 2]>, frame: &mut [u8]| {
            self.frame.encode(job, self.start.tiler.gpu, rows, frame)?;
            if jobs.first == 0 {
                // It only gives its images the values that they are cleared to.
                g31_bifrost::leave_out_tiler(frame).map_err(io::Error::other)?;
            }
            if let Some(preload) = preload {
                g31_bifrost::apply_pre_frame_color(frame, preload).map_err(io::Error::other)?;
            }
            Ok::<_, io::Error>(())
        };
        let mut rows = bands.into_iter().flatten();
        let first = rows.next();
        for (place, rows) in frames.iter().zip(rows) {
            encode(place.gpu, Some(rows), frame)?;
            // SAFETY: as in `finish`.
            unsafe { place.write(frame) };
        }
        let job = self.start.frame.gpu;
        encode(job, first, frame)?;

        let claims = self.queries.begin()?;
        uses.all(sources, if samples { VERTEX | FRAGMENT } else { FRAGMENT });
        for read in waits.buffers {
            let jobs = u8::from(read.vertex) * VERTEX + u8::from(read.fragment) * FRAGMENT;
            uses.add(read.buffer.clone(), jobs);
        }
        uses.all(written.iter().map(|&b| b.clone()), FRAGMENT);
        uses.all(self.frame.unseen().cloned(), 0);
        uses.all(self.queries.buffers().cloned(), FRAGMENT);

        let deferred = match waits.deferred {
            Some(resolve) => resolve()?,
            None => Vec::new(),
        };
        // Look at the checksums only now. After the deferred waits, the passes
        // before this one have recorded what they wrote.
        if let Some(checksums) = &checksums {
            uses.add(checksums.bind(device, frame)?, FRAGMENT);
        } else {
            drop_checksums(written.iter().copied());
        }
        // SAFETY: as in `finish`.
        unsafe { self.start.frame.write(frame) };
        crate::memory::memory_barrier();
        uses.all(pieces.iter().cloned(), 0);
        let (names, buffers) = uses.finish();
        let guard = waits.reads;
        let guard = guard.map(|m| m.lock().unwrap_or_else(|e| e.into_inner()));
        let extra = guard.as_deref().map_or(&[][..], Vec::as_slice);
        let leases = device.sample_reads(&planes, waits.writes, extra)?;
        let mut inputs = waits.inputs.to_vec();
        // Samples are counted by the fragment job alone.
        let mut before: Vec<&Fence> = Vec::new();
        claims.dependencies(waits.fragment, &mut before)?;
        before.extend(&deferred);
        if samples {
            // What draws an image comes before the first shader that reads it.
            inputs.extend(&before);
        }
        // A new heap needs the GPU for itself once.
        let (shared, warm) = match &heap {
            None => (None, true),
            Some(Heap::Own(_)) => (None, false),
            Some(Heap::Part(heap, _)) => (Some(heap.clone()), heap.buffer().is_heap_warm()),
        };
        let chained = waiting.filter(|_| warm);
        let finish = if let Some(first) = chained {
            let place = chain::Place {
                link: jobs.end(),
                fragment: self.start.frame,
                flush: self.start.flush,
                end: self.start.end,
                first,
                written: &written,
                heap: shared,
                work: parts.iter().map(|part| part.work).sum(),
            };
            let [vertex, fragment] = names;
            let jobs = chain::Jobs {
                vertex: jobs.first,
                vertex_buffers: vertex,
                fragment: job,
                fragment_buffers: fragment,
                buffers,
                samples: leases,
            };
            device.join_chain(place, jobs, &inputs, &before)?
        } else {
            // Alone in its chain, the frame has the first number.
            // SAFETY: as in `finish`.
            let write = |end| unsafe { chain::write_end(self.start.frame, 1, end) };
            let end = self.start.end.filter(|_| frames.is_empty());
            let end = end.and_then(write);
            // The last frame has what nobody may change before all of them have ended.
            let (leases, others) = match frames.is_empty() {
                true => (leases, None),
                false => (Default::default(), Some((buffers.clone(), leases))),
            };
            let finish = device.submit_graphics_pair_waits_opt(
                jobs.first,
                &names[0],
                job,
                &names[1],
                buffers,
                leases,
                &inputs,
                &before,
                checksums.is_some(),
            )?;
            if let Some(end) = end {
                crate::OwnJobs::ends_with(&finish, end);
            }
            let finish = match others {
                Some(kept) => device.submit_frames(finish, &frames, &names[1], kept)?,
                None => finish,
            };
            if let Some(heap) = heap {
                heap.used_by(device, &finish);
            }
            finish
        };
        drop(guard);
        claims.publish(&finish);
        if let Some(checksums) = &checksums {
            checksums.submitted(&finish);
            crate::submit::run_submitted_hook(&finish);
        }
        device.retire_pieces(pieces, &finish);
        Ok(finish)
    }
}
