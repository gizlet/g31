//! All active uniform blocks of a draw share a single capture boundary.
//! Only CPU bytes and immutable producer identities survive the store locks.
//!
//! Programs bind buffers that are shorter than their block, because the size of a block is
//! rounded up, or no buffer at all if the shader does not need the block in the end. What is
//! not there is zero.
use super::*;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Default)]
pub(in crate::gl) struct UniformRead<'a> {
    pub binding: u32,
    pub size: usize,
    /// Byte offsets within this logical block.
    pub offsets: &'a [u32],
    /// Matching destinations in the linked program's block-only tail.
    pub lanes: &'a [usize],
}

pub(in crate::gl) fn gather_uniforms(
    c: &Binding,
    inputs: &[UniformRead<'_>],
    dst: &mut [f32],
) -> Result<()> {
    gather_with(c, inputs, dst, Snapshot::resolve)
}

fn gather_with(
    c: &Binding,
    inputs: &[UniformRead<'_>],
    dst: &mut [f32],
    mut resolve: impl FnMut(&mut Snapshot, Instant) -> Result<()>,
) -> Result<()> {
    let start = Instant::now();
    let failed = || {
        c.inputs.submission_failed
            || c.inputs.storage.failed.load(Ordering::Acquire)
            || c.frames.device.as_ref().is_some_and(Device::is_lost)
    };
    if failed() {
        return Err(CONTEXT_LOST);
    }
    if inputs.iter().any(|r| r.binding >= points(c.client)) {
        return Err(INVALID_VALUE);
    }
    // A CPU-only single block needs no route or producer tables. Small blocks
    // copy through stack storage; larger contiguous blocks copy directly into
    // `dst` after validating everything before writing.
    let mut local = [0.; 16];
    let mut direct_inline = false;
    let inline = if !c.general_ubo_gather
        && let [read] = inputs
        && !dst.is_empty()
    {
        if let Some(words) = local.get_mut(..dst.len()) {
            c.inputs.uniform.host_words(read, words)?
        } else if !cfg!(any(test, debug_assertions)) && c.inputs.uniform.host_words(read, dst)? {
            direct_inline = true;
            true
        } else {
            false
        }
    } else {
        false
    };
    let mut snapshots = if inline {
        Vec::new()
    } else {
        c.inputs.uniform.snapshots(inputs, dst.len())?
    };
    let result = snapshots.iter_mut().try_for_each(|s| resolve(s, start));
    if failed() || matches!(result, Err(CONTEXT_LOST)) || snapshots.iter().any(Snapshot::failed) {
        c.inputs.storage.failed.store(true, Ordering::Release);
        return Err(CONTEXT_LOST);
    }
    result?;
    // Publish no lane until every block has completed successfully.
    if inline && !direct_inline {
        dst.copy_from_slice(&local[..dst.len()]);
    }
    let used = |read: &&UniformRead<'_>| !inline && !read.lanes.is_empty();
    for read in inputs.iter().filter(used) {
        if c.inputs.uniform.source(read)?.is_none() {
            read.lanes.iter().for_each(|&lane| dst[lane] = 0.);
        }
    }
    for snapshot in snapshots {
        snapshot.publish(dst);
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn uniform_words(
    c: &Binding,
    binding: u32,
    block_size: usize,
    offsets: &[u32],
) -> Result<Vec<u32>> {
    let lanes: Vec<_> = (0..offsets.len()).collect();
    let mut words = vec![0.; lanes.len()];
    gather_uniforms(
        c,
        &[UniformRead {
            binding,
            size: block_size,
            offsets,
            lanes: &lanes,
        }],
        &mut words,
    )?;
    Ok(words.into_iter().map(f32::to_bits).collect())
}

struct Need<'a> {
    store: &'a Store,
    address: usize,
    lane: usize,
}

/// The address of all words behind the end of a bound range. No store has so many bytes.
const NOWHERE: usize = usize::MAX / 2;

fn same_store(a: &Need<'_>, b: &Need<'_>) -> bool {
    Arc::ptr_eq(a.store, b.store)
}

struct Snapshot {
    values: Vec<u32>,
    addresses: Vec<usize>,
    writes: Vec<Arc<Write>>,
    used: [bool; MAX_PENDING],
    routes: Vec<(usize, usize)>,
}

fn reserved<T>(count: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(count).map_err(|_| OUT_OF_MEMORY)?;
    Ok(v)
}

impl Bindings {
    fn source(&self, read: &UniformRead<'_>) -> Result<Option<&Indexed>> {
        if !(4..=BLOCK_SIZE).contains(&read.size) {
            return Err(INVALID_OPERATION);
        }
        Ok(self
            .slots
            .get(read.binding as usize)
            .and_then(Option::as_ref))
    }

    fn host_words(&self, read: &UniformRead<'_>, words: &mut [f32]) -> Result<bool> {
        if read.offsets.len() != words.len() || !read.lanes.iter().copied().eq(0..words.len()) {
            return Ok(false);
        }
        let wrong = |&offset: &u32| !offset.is_multiple_of(4) || offset as usize > read.size - 4;
        let Some(source) = self.source(read)? else {
            if read.offsets.iter().any(wrong) {
                return Err(INVALID_OPERATION);
            }
            words.fill(0.);
            return Ok(true);
        };
        let store = lock(&source.store);
        // Leave every pending writer to the general snapshot, which will
        // revalidate after reacquiring the store. No bytes have been read.
        if !store.writes.is_empty() {
            return Ok(false);
        }
        if store.mapping.is_some() {
            return Err(INVALID_OPERATION);
        }
        let block = source.part(store.data.len(), read.size);
        let data = store.data.get(block).unwrap_or_default();
        if read.offsets.len() * 4 == read.size
            && data.len() == read.size
            && read
                .offsets
                .iter()
                .enumerate()
                .all(|(i, &off)| off == (i as u32) * 4)
        {
            // Fast contiguous block copy (e.g. 4 KiB std140 UBO): 1 memcpy instead of 1024 loops.
            // SAFETY: `words` has as many bytes as `data`, on little-endian host.
            unsafe {
                let to = words.as_mut_ptr().cast::<u8>();
                std::ptr::copy_nonoverlapping(data.as_ptr(), to, data.len());
            }
            return Ok(true);
        }
        if read.offsets.iter().any(wrong) {
            return Err(INVALID_OPERATION);
        }
        for (&offset, word) in read.offsets.iter().zip(words) {
            let found = data.get(offset as usize..).and_then(<[u8]>::first_chunk);
            *word = f32::from_ne_bytes(found.copied().unwrap_or_default());
        }
        Ok(true)
    }

    fn snapshots(&self, inputs: &[UniformRead<'_>], lanes: usize) -> Result<Vec<Snapshot>> {
        let mut needs = reserved(lanes)?;
        for read in inputs {
            if read.offsets.len() != read.lanes.len() || read.offsets.len() > BLOCK_SIZE / 4 {
                return Err(INVALID_OPERATION);
            }
            if read.offsets.is_empty() {
                continue;
            }
            let binding = self.source(read)?;
            // Explicit ranges retain the bound size. Look at the current
            // allocation once every participating store is held.
            let block = binding.map_or(0..0, |source| source.part(usize::MAX, read.size));
            needs
                .try_reserve(read.offsets.len())
                .map_err(|_| OUT_OF_MEMORY)?;
            for (&offset, &lane) in read.offsets.iter().zip(read.lanes) {
                if !offset.is_multiple_of(4) || offset as usize > read.size - 4 || lane >= lanes {
                    return Err(INVALID_OPERATION);
                }
                let Some(Indexed { store, .. }) = binding else {
                    continue;
                };
                let address = block.start + offset as usize;
                let there = address.checked_add(4).is_some_and(|end| end <= block.end);
                needs.push(Need {
                    store,
                    address: if there { address } else { NOWHERE },
                    lane,
                });
            }
        }
        needs.sort_unstable_by_key(|r| r.lane);
        if needs.windows(2).any(|p| {
            p[0].lane == p[1].lane && (p[0].address != p[1].address || !same_store(&p[0], &p[1]))
        }) {
            return Err(INVALID_OPERATION);
        }
        // Identical to GL copy and feedback lock ordering. Aliases of a
        // store can bind distinct windows, or reuse the same physical word.
        needs.sort_unstable_by_key(|r| (Arc::as_ptr(r.store), r.address));
        let mut output = reserved(inputs.len())?;
        for group in needs.chunk_by(same_store) {
            output.push(Snapshot::plan(group)?);
        }
        // No allocation, waits or device operations while holding these locks.
        let mut guards = reserved(output.len())?;
        for group in needs.chunk_by(same_store) {
            guards.push(lock(group[0].store));
        }
        for (snapshot, store) in output.iter_mut().zip(&guards) {
            snapshot.capture(store)?;
        }
        Ok(output)
    }
}

impl Snapshot {
    fn plan(group: &[Need<'_>]) -> Result<Self> {
        let mut routes = reserved(group.len())?;
        let mut addresses = reserved(group.len())?;
        for word in group {
            if addresses.last() != Some(&word.address) {
                addresses.push(word.address);
            }
            routes.push((word.lane, addresses.len() - 1));
        }
        Ok(Self {
            values: reserved(addresses.len())?,
            routes,
            addresses,
            writes: reserved(MAX_PENDING)?,
            used: [false; MAX_PENDING],
        })
    }
    fn capture(&mut self, store: &Bytes) -> Result<()> {
        if store.mapping.is_some() || store.writes.len() > MAX_PENDING {
            return Err(INVALID_OPERATION);
        }
        for &at in &self.addresses {
            let found = store.data.get(at..).and_then(<[u8]>::first_chunk);
            self.values
                .push(u32::from_ne_bytes(found.copied().unwrap_or_default()));
        }
        for w in &store.writes {
            let first = self
                .addresses
                .partition_point(|&at| at + 4 <= w.target.start);
            if self
                .addresses
                .get(first)
                .is_some_and(|&at| at < w.target.end)
            {
                self.writes.push(w.clone());
            }
        }
        Ok(())
    }
    fn publish(self, dst: &mut [f32]) {
        for (lane, index) in self.routes {
            dst[lane] = f32::from_bits(self.values[index]);
        }
    }
    fn failed(&self) -> bool {
        self.writes
            .iter()
            .zip(self.used)
            .any(|(w, touched)| touched && w.failed.load(Ordering::Acquire))
    }
    fn resolve(&mut self, start: Instant) -> Result<()> {
        if !self.writes.is_empty() {
            self.used = overlay(
                start,
                &mut self.values,
                &self.addresses,
                &self.writes,
                |w| &w.target,
                |w, budget| w.wait(budget),
                |w, range, out| {
                    // A transform-feedback projection can cross several
                    // physical fields even in a contiguous logical request.
                    indirect::pieces(&range, &w.target, w.projection.as_ref(), |at, to, n| {
                        w.buffer.read(at as u64, &mut out[to..to + n]).map_err(|e| {
                            if e.kind() == std::io::ErrorKind::OutOfMemory {
                                OUT_OF_MEMORY
                            } else {
                                w.failed.store(true, Ordering::Release);
                                CONTEXT_LOST
                            }
                        })
                    })
                },
            )?;
        }
        Ok(())
    }
}
// Retain only requested words, even when far apart in a 16 KiB block.
// One byte owner is enough for each selected byte. Later writes replace
// earlier owners, so an obsolete producer never causes a wait or read.
fn overlay<W>(
    start: Instant,
    values: &mut [u32],
    addresses: &[usize],
    writes: &[W],
    target: impl Fn(&W) -> &Range<usize>,
    mut wait: impl FnMut(&W, Duration) -> Result<()>,
    mut read: impl FnMut(&W, Range<usize>, &mut [u8]) -> Result<()>,
) -> Result<[bool; MAX_PENDING]> {
    const HOST: u8 = u8::MAX;
    const _: () = assert!(MAX_PENDING < HOST as usize);
    if writes.len() > MAX_PENDING || values.len() != addresses.len() {
        return Err(INVALID_OPERATION);
    }
    // Plan already sorted and coalesced physical words before capture.
    debug_assert!(addresses.windows(2).all(|w| w[0] + 4 <= w[1]));
    let mut data = reserved(values.len())?;
    for &value in values.iter() {
        data.push(value.to_ne_bytes());
    }
    let mut owners = reserved(addresses.len() * 4)?;
    owners.resize(addresses.len() * 4, HOST);
    for (i, w) in writes.iter().enumerate() {
        let range = target(w);
        let first = addresses.partition_point(|&at| at + 4 <= range.start);
        let end = addresses.partition_point(|&at| at < range.end);
        if first < end && !range.is_empty() {
            // Gaps are absent from this packed byte-owner table. Split at
            // every physical gap when asking a producer for the live bytes.
            let lo = 4 * first + range.start.saturating_sub(addresses[first]);
            let hi = 4 * (end - 1) + (range.end - addresses[end - 1]).min(4);
            owners[lo..hi].fill(i as u8);
        }
    }
    let source = |i: usize| addresses[i / 4] + i % 4;
    let mut ready = [false; MAX_PENDING];
    let mut i = 0;
    while i < owners.len() {
        let owner = owners[i];
        if owner == HOST {
            i += 1;
            continue;
        }
        let writer = &writes[owner as usize];
        if !ready[owner as usize] {
            wait(writer, TIMEOUT.saturating_sub(start.elapsed()))?;
            ready[owner as usize] = true;
        }
        let at = source(i);
        let mut end = i + 1;
        while end < owners.len() && owners[end] == owner && source(end) == at + (end - i) {
            end += 1;
        }
        read(
            writer,
            at..at + (end - i),
            &mut data.as_flattened_mut()[i..end],
        )?;
        i = end;
    }
    for (bytes, dst) in data.into_iter().zip(values) {
        *dst = u32::from_ne_bytes(bytes);
    }
    Ok(ready)
}
