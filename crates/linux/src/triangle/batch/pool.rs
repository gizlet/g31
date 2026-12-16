//! Context-owned cache for private geometry submissions. No Render owns
//! this pool, since every pooled buffer already keeps its render file alive.
use super::*;
use std::sync::{Arc, Mutex};

#[derive(Clone, Default)]
pub struct BatchPool(Arc<Mutex<[Option<Entry>; 2]>>);

impl BatchPool {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Device {
    /// Select this cache only for the returned view. Clones of the original
    /// device and clients of other render files do not inherit the policy.
    pub fn with_batch_pool(&self, pool: &BatchPool) -> Self {
        Self(self.0.clone(), self.1.clone(), Some(pool.clone()), self.3)
    }
}

use crate::Status;
use std::fmt;

// The pool owns at most two recently submitted sets. Charge page-rounded
// BOs (including the full heap) and the executable's CPU identity bytes.
const LIMIT: u64 = 8 << 20;

impl fmt::Debug for BatchPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BatchPool").finish_non_exhaustive()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Lengths {
    geometry: u32,
    fragment: u32,
    heap: u32,
}

struct Entry {
    geometry: Buffer,
    fragment: Buffer,
    code: Buffer,
    heap: Buffer,
    finish: Fence,
    sizes: Lengths,
    source: Vec<u8>,
}

impl Entry {
    fn bytes(&self) -> u64 {
        self.geometry.size()
            + self.fragment.size()
            + self.code.size()
            + self.heap.size()
            + self.source.capacity() as u64
    }

    fn available(&mut self, d: &Device) -> bool {
        // JS0 success includes all predecessors and postflight checks. A
        // failed or uncertain completion never gives these BOs a second use.
        self.finish.belongs_to(d)
            && self.finish.status() == Status::Success
            && self
                .geometry
                .private_batch_storage(d, self.sizes.geometry, MemoryKind::Data)
            && self
                .fragment
                .private_batch_storage(d, self.sizes.fragment, MemoryKind::Data)
            && self
                .code
                .private_batch_storage(d, self.source.len() as u32, MemoryKind::Code)
            && self
                .heap
                .private_batch_storage(d, self.sizes.heap, MemoryKind::TilerHeap)
            && !d.is_lost()
    }
}

impl BatchPool {
    fn take(&self, d: &Device, sizes: Lengths, code: &[u8]) -> Option<Entry> {
        // Snapshot only the fence references, so a newer active frame
        // cannot hide a ready older frame. Never hold this lock while
        // observing a fence, locking the GEM table or releasing a BO.
        let pending = {
            let slots = self.0.try_lock().ok()?;
            slots.each_ref().map(|slot| {
                let e = slot.as_ref()?;
                (e.geometry.file_id() == d.id() && e.sizes == sizes && e.source == code)
                    .then(|| e.finish.clone())
            })
        };
        for fence in pending.into_iter().rev().flatten() {
            if fence.status() == Status::Active {
                continue;
            }
            // Publication or eviction can move entries. A recycled set
            // always has a new submission ID, even with identical code.
            let mut candidate = {
                let mut slots = self.0.try_lock().ok()?;
                let Some(slot) = slots
                    .iter_mut()
                    .find(|slot| slot.as_ref().is_some_and(|e| e.finish.id() == fence.id()))
                else {
                    continue;
                };
                slot.take()?
            };
            if candidate.available(d) {
                return Some(candidate);
            }
        }
        None
    }

    fn insert(&self, entry: Entry) {
        let bytes = entry.bytes();
        if bytes > LIMIT {
            return;
        }
        let displaced = {
            let Ok(mut slots) = self.0.try_lock() else {
                return;
            };
            let mut retired = std::mem::take(&mut *slots);
            slots[0] = Some(entry);
            if let Some(other) = retired
                .iter_mut()
                .find(|e| e.as_ref().is_some_and(|e| e.bytes() <= LIMIT - bytes))
            {
                slots[1] = other.take();
            }
            retired
        };
        // Dropping a final reference can unmap or close a GEM handle.
        drop(displaced);
    }

    fn purge(&self) -> bool {
        let old = {
            let Ok(mut slots) = self.0.try_lock() else {
                return false;
            };
            std::mem::take(&mut *slots)
        };
        old.iter().any(Option::is_some)
    }
}

pub(super) struct Scratch<'a> {
    pub(super) geometry: Buffer,
    pub(super) fragment: Buffer,
    pub(super) code: Buffer,
    pub(super) heap: Buffer,
    pub(super) cache: Cache<'a>,
}

pub(super) struct Cache<'a> {
    pool: Option<&'a BatchPool>,
    sizes: Lengths,
    source: Vec<u8>,
    hit: bool,
}
impl Cache<'_> {
    pub(super) fn hit(&self) -> bool {
        self.hit
    }
    pub(super) fn upload(
        &self,
        dst: &mut [u8],
        headers: &[u8],
        lists: &packed::Lists,
        ranges: &packed::UploadRanges,
    ) {
        // A packed upload skips VS output and alignment gaps. Give a
        // reused arena the same zeroed tail as a new GEM allocation,
        // even when another layout happens to have the same total size.
        if self.hit {
            dst[headers.len()..].fill(0);
        }
        ranges.copy(dst, headers, &lists.data);
    }
    // Called only after JS0 acceptance. Until then dropping a checkout
    // cannot republish a partially initialized or partially submitted set.
    pub(super) fn publish(
        self,
        geometry: &Buffer,
        fragment: &Buffer,
        code: Buffer,
        heap: Buffer,
        finish: &Fence,
    ) {
        if let Some(pool) = self.pool
            && matches!(finish.status(), Status::Active | Status::Success)
        {
            pool.insert(Entry {
                geometry: geometry.clone(),
                fragment: fragment.clone(),
                code,
                heap,
                finish: finish.clone(),
                sizes: self.sizes,
                source: self.source,
            });
        }
    }
}

// Keep stream continuations, explicit predecessors, query reports and
// externally patched jobs on their original allocation path.
fn eligible(plan: &Plan<'_>, external: bool, inputs: &[&Fence]) -> bool {
    !external
        && plan.packed.is_some_and(|lists| !lists.trace)
        && inputs.is_empty()
        && plan.mode == SampleMode::Single
        && plan.mrt.is_none()
        && !plan.suballocated
        && plan.stream.is_none()
        && plan.queries.buffers().len() == 0
}

pub(super) fn acquire<'a>(
    device: &'a Device,
    plan: &Plan<'_>,
    geometry: u32,
    external: bool,
    inputs: &[&Fence],
    allocate: impl FnMut(u32, MemoryKind) -> io::Result<Buffer>,
) -> io::Result<Scratch<'a>> {
    let sizes = Lengths {
        geometry,
        fragment: plan.fragment_bytes() as u32,
        heap: plan.heap_bytes()?,
    };
    let eligible = eligible(plan, external, inputs);
    checkout(device, sizes, &plan.code, eligible, allocate)
}

fn checkout<'a>(
    device: &'a Device,
    sizes: Lengths,
    source: &[u8],
    eligible: bool,
    mut allocate: impl FnMut(u32, MemoryKind) -> io::Result<Buffer>,
) -> io::Result<Scratch<'a>> {
    let pool = device.2.as_ref().filter(|_| eligible);
    if let Some(pool) = pool
        && device.is_lost()
    {
        pool.purge();
        return Err(io::Error::from_raw_os_error(libc::ENODEV));
    }
    let mut cache = Cache {
        pool: None,
        sizes,
        source: Vec::new(),
        hit: false,
    };
    if let Some(pool) = pool
        && let Some(entry) = pool.take(device, sizes, source)
    {
        cache.pool = Some(pool);
        cache.hit = true;
        cache.source = entry.source;
        return Ok(Scratch {
            geometry: entry.geometry,
            fragment: entry.fragment,
            code: entry.code,
            heap: entry.heap,
            cache,
        });
    }
    let mut fresh = || {
        Ok::<_, io::Error>((
            allocate(sizes.geometry, MemoryKind::Data)?,
            allocate(sizes.fragment, MemoryKind::Data)?,
            allocate(source.len() as u32, MemoryKind::Code)?,
            allocate(sizes.heap, MemoryKind::TilerHeap)?,
        ))
    };
    let (geometry, fragment, code, heap) = match fresh() {
        // A retained batch must not turn temporary memory pressure into a
        // permanent failure. This retry is strictly before either SUBMIT.
        Err(e)
            if (e.kind() == io::ErrorKind::OutOfMemory
                || e.raw_os_error() == Some(libc::ENOSPC))
                && pool.is_some_and(BatchPool::purge)
                && !device.is_lost() =>
        {
            fresh()?
        }
        other => other?,
    };
    if pool.is_some()
        && geometry.size() + fragment.size() + code.size() + heap.size() + source.len() as u64
            <= LIMIT
        && cache.source.try_reserve_exact(source.len()).is_ok()
    {
        cache.source.extend_from_slice(source);
        cache.pool = pool;
    }
    Ok(Scratch {
        geometry,
        fragment,
        code,
        heap,
        cache,
    })
}

#[cfg(test)]
mod tests;
