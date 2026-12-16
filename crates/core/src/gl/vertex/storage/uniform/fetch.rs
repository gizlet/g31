//! Sparse, statically selected uniform block members.
//! Hold shared store locks only to capture the original bytes and write identities.
use super::*;

#[cfg(test)]
mod tests;

/// Return raw words in the linker's order. Offsets are byte offsets
/// relative to the selected block, independent of its binding offset.
pub(in crate::gl) fn uniform_words(
    c: &Binding,
    binding: u32,
    block_size: usize,
    offsets: &[u32],
) -> Result<Vec<u32>> {
    if binding >= points(c.client) {
        return Err(INVALID_VALUE);
    }
    let failed = || {
        c.inputs.submission_failed
            || c.inputs.storage.failed.load(Ordering::Acquire)
            || c.frames.device.as_ref().is_some_and(Device::is_lost)
    };
    if failed() {
        return Err(CONTEXT_LOST);
    }
    let captured = c.inputs.uniform.capture(binding, block_size, offsets)?;
    let result = captured.resolve();
    if failed() || matches!(result, Err(CONTEXT_LOST)) {
        c.inputs.storage.failed.store(true, Ordering::Release);
        return Err(CONTEXT_LOST);
    }
    result
}

struct Snapshot {
    values: Vec<u32>,
    addresses: Vec<usize>,
    writes: Vec<Arc<Write>>,
}

impl Bindings {
    fn capture(&self, point: u32, block: usize, words: &[u32]) -> Result<Snapshot> {
        if !(4..=BLOCK_SIZE).contains(&block) || words.len() > BLOCK_SIZE / 4 {
            return Err(INVALID_OPERATION);
        }
        let binding = self
            .slots
            .get(point as usize)
            .and_then(Option::as_ref)
            .ok_or(INVALID_OPERATION)?;
        let mut values = Vec::new();
        let mut addresses = Vec::new();
        let mut writes = Vec::new();
        values
            .try_reserve_exact(words.len())
            .map_err(|_| OUT_OF_MEMORY)?;
        let store = lock(&binding.store);
        if store.mapping.is_some() {
            return Err(INVALID_OPERATION);
        }
        // Validate the whole linked block, including std140 tail padding.
        // An explicitly bound range does not grow with the backing store.
        let bound = binding.output(store.data.len(), block)?;
        if !store.writes.is_empty() {
            addresses
                .try_reserve_exact(words.len())
                .map_err(|_| OUT_OF_MEMORY)?;
        }
        for &offset in words {
            let offset = offset as usize;
            if !offset.is_multiple_of(4) || offset > block - 4 {
                return Err(INVALID_OPERATION);
            }
            let first = bound.start + offset;
            values.push(u32::from_ne_bytes(
                store.data[first..first + 4].try_into().unwrap(),
            ));
            if !store.writes.is_empty() {
                addresses.push(first);
            }
        }
        // No mapping or fence wait under the shared store lock. Each
        // retained producer owns its BO and its original memory charge.
        writes
            .try_reserve_exact(store.writes.len())
            .map_err(|_| OUT_OF_MEMORY)?;
        writes.extend(
            store
                .writes
                .iter()
                .filter(|w| {
                    addresses
                        .iter()
                        .any(|&first| first < w.target.end && first + 4 > w.target.start)
                })
                .cloned(),
        );
        Ok(Snapshot {
            values,
            addresses,
            writes,
        })
    }
}

impl Snapshot {
    fn resolve(mut self) -> Result<Vec<u32>> {
        if !self.writes.is_empty() {
            let used = overlay(
                &mut self.values,
                self.addresses,
                &self.writes,
                |w| &w.target,
                |w, left| w.wait(left),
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
            // A producer can belong to another context. Recheck its
            // shared failure latch after the last read, too.
            if self
                .writes
                .iter()
                .zip(used)
                .any(|(w, touched)| touched && w.failed.load(Ordering::Acquire))
            {
                return Err(CONTEXT_LOST);
            }
        }
        Ok(self.values)
    }
}

// Retain only requested words, even when far apart in a 16 KiB block.
// One byte owner is enough for each selected byte. Later writes replace
// earlier owners, so an obsolete producer never causes a wait or read.
fn overlay<W>(
    values: &mut [u32],
    addresses: Vec<usize>,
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
    let mut unique = Vec::new();
    unique
        .try_reserve_exact(addresses.len())
        .map_err(|_| OUT_OF_MEMORY)?;
    unique.extend_from_slice(&addresses);
    unique.sort_unstable();
    unique.dedup();
    let mut data = Vec::new();
    data.try_reserve_exact(unique.len())
        .map_err(|_| OUT_OF_MEMORY)?;
    data.resize(unique.len(), [0u8; 4]);
    let index = |at| unique.binary_search(&at).map_err(|_| INVALID_OPERATION);
    for (&addr, &value) in addresses.iter().zip(values.iter()) {
        data[index(addr)?] = value.to_ne_bytes();
    }
    let mut owners = Vec::new();
    owners
        .try_reserve_exact(unique.len())
        .map_err(|_| OUT_OF_MEMORY)?;
    owners.resize(unique.len(), [HOST; 4]);
    for (i, w) in writes.iter().enumerate() {
        let range = target(w);
        for (&first, bytes) in unique.iter().zip(&mut owners) {
            let lo = first.max(range.start);
            let hi = (first + 4).min(range.end);
            if lo < hi {
                bytes[lo - first..hi - first].fill(i as u8);
            }
        }
    }
    let source = |i: usize| unique[i / 4] + i % 4;
    let begin = Instant::now();
    let mut ready = [false; MAX_PENDING];
    let owners = owners.as_flattened();
    let mut i = 0;
    while i < owners.len() {
        let owner = owners[i];
        if owner == HOST {
            i += 1;
            continue;
        }
        let writer = &writes[owner as usize];
        if !ready[owner as usize] {
            wait(writer, TIMEOUT.saturating_sub(begin.elapsed()))?;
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
    for (addr, dst) in addresses.into_iter().zip(values) {
        *dst = u32::from_ne_bytes(data[index(addr)?]);
    }
    Ok(ready)
}
