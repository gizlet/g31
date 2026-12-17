//! Context-owned cache for private geometry submissions. No Render owns
//! this pool, since every pooled buffer already keeps its render file alive.
use super::*;
use std::sync::{Arc, Mutex};

#[derive(Default, Clone, Copy, PartialEq, Eq)]
enum MeshMode {
    #[default]
    Off,
    Transient,
    Retain,
}
#[derive(Clone, Default)]
pub struct BatchPool {
    slots: Arc<Mutex<[Option<Entry>; 2]>>,
    mesh: MeshMode,
    ordered: bool,
    sparse_upload: bool,
    mixed: bool,
}
mod ordered;

impl BatchPool {
    pub fn new() -> Self {
        Self::default()
    }

    /// On a retired private list, leave only the vertex shader's live
    /// output rows for the GPU to initialize. Never skip an input or gap.
    pub fn with_sparse_upload(mut self) -> Self {
        self.sparse_upload = true;
        self
    }
    /// Allow one slot to survive a short burst of the other layout.
    /// Only useful for contexts that pool both packed and ordered work.
    pub fn with_mixed_retention(mut self) -> Self {
        self.mixed = true;
        self
    }

    /// Keep the same two-slot limit and byte budget. Indexed passes with
    /// a heap too large to fit reserve a new full heap on every submission.
    pub fn with_transient_heaps() -> Self {
        Self {
            mesh: MeshMode::Transient,
            ..Self::default()
        }
    }
    /// Opt in to two complete reservations of up to 48 MiB each,
    /// charged separately even when the kernel has not faulted all pages.
    pub fn with_retained_heaps() -> Self {
        Self {
            mesh: MeshMode::Retain,
            ..Self::default()
        }
    }
}

impl Device {
    /// Select this cache only for the returned view. Clones of the original
    /// device and clients of other render files do not inherit the policy.
    pub fn with_batch_pool(&self, pool: &BatchPool) -> Self {
        let mut view = self.clone();
        view.1.pool = Some(pool.clone());
        view
    }
}

use crate::Status;
use std::fmt;

// Ordinary sets (including small heaps) keep the original budget. The
// optional separate heap allowance charges full VA and worst-case RSS.
const LIMIT: u64 = 8 << 20;
const LARGE_LIMIT: u64 = 96 << 20;
const PER_HEAP: u64 = LARGE_LIMIT / 2;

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
    // The heap does not share the ordinary command storage budget.
    separate_heap: bool,
    ordered: bool,
}

struct Entry {
    // A deferred eviction belongs to the preserved entry. Reusing its
    // competitor cannot renew this preference indefinitely.
    spared: bool,
    reused: bool,
    geometry: Buffer,
    fragment: Buffer,
    code: Buffer,
    heap: Option<Buffer>,
    finish: Fence,
    sizes: Lengths,
    source: Vec<u8>,
}

impl Entry {
    fn heap_charge(&self) -> u64 {
        if self.sizes.separate_heap {
            self.heap.as_ref().map_or(0, Buffer::size)
        } else {
            0
        }
    }
    fn bytes(&self) -> u64 {
        self.geometry.size()
            + self.fragment.size()
            + self.code.size()
            + self.source.capacity() as u64
            + if self.sizes.separate_heap {
                0
            } else {
                self.heap.as_ref().map_or(0, Buffer::size)
            }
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
            && match &mut self.heap {
                Some(heap) => {
                    (!self.sizes.separate_heap || (LIMIT..=PER_HEAP).contains(&heap.size()))
                        && heap.private_batch_storage(d, self.sizes.heap, MemoryKind::TilerHeap)
                }
                None => self.sizes.separate_heap && u64::from(self.sizes.heap) >= LIMIT,
            }
            && !d.is_lost()
    }
}

impl BatchPool {
    fn take(&self, d: &Device, sizes: Lengths, code: &[u8]) -> Option<Entry> {
        // Snapshot only the fence references, so a newer active frame
        // cannot hide a ready older frame. Never hold this lock while
        // observing a fence, locking the GEM table or releasing a BO.
        let pending = {
            let slots = self.slots.try_lock().ok()?;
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
                let mut slots = self.slots.try_lock().ok()?;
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

    fn insert(&self, mut entry: Entry) {
        let bytes = entry.bytes();
        let extra = entry.heap_charge();
        if bytes > LIMIT || extra > PER_HEAP || (extra != 0 && self.mesh != MeshMode::Retain) {
            return;
        }
        let displaced = {
            let Ok(mut slots) = self.slots.try_lock() else {
                return;
            };
            let mut retired = std::mem::take(&mut *slots);
            let fits =
                |e: &Entry| e.bytes() <= LIMIT - bytes && e.heap_charge() <= LARGE_LIMIT - extra;
            // When two matching submissions overlap, prefer the previous
            // other layout once. The next same-layout conflict returns to
            // ordinary MRU so long runs can reuse both slots. This choice
            // examines metadata only; take() still proves retirement.
            if self.mixed
                && let [Some(recent), Some(other)] = &mut retired
                && other.geometry.file_id() == entry.geometry.file_id()
                && recent.geometry.file_id() == entry.geometry.file_id()
            {
                if !other.spared
                    && recent.sizes.ordered == entry.sizes.ordered
                    && other.sizes.ordered != entry.sizes.ordered
                    && fits(other)
                {
                    other.spared = true;
                    retired.swap(0, 1);
                } else if !entry.reused
                    && recent.reused
                    && other.reused
                    && recent.sizes.ordered == other.sizes.ordered
                    && recent.sizes.ordered != entry.sizes.ordered
                {
                    // Don't let a single new layout displace both members
                    // of a hot pair when that pair resumes immediately.
                    entry.spared = true;
                }
            }
            slots[0] = Some(entry);
            if let Some(other) = retired.iter_mut().find(|e| e.as_ref().is_some_and(fits)) {
                slots[1] = other.take();
            }
            retired
        };
        // Dropping a final reference can unmap or close a GEM handle.
        drop(displaced);
    }

    fn purge(&self) -> bool {
        let old = {
            let Ok(mut slots) = self.slots.try_lock() else {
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
        // Every hit proved exclusive ownership after both GPU stages.
        // Use only this pass's validated layout, even when a different
        // previous layout happened to have the same total BO length.
        if self.hit {
            if self.pool.is_some_and(|p| p.sparse_upload && !p.ordered)
                && lists.prefer_sparse_upload(dst.len() - headers.len())
            {
                ranges.reset_padding(dst, lists);
            } else {
                dst[headers.len()..].fill(0);
            }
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
                spared: false,
                reused: self.hit,
                geometry: geometry.clone(),
                fragment: fragment.clone(),
                code,
                // Never shorten or replace either physical job's pin.
                // Over-limit heaps follow the original transient path.
                heap: (!self.sizes.separate_heap
                    || pool.mesh == MeshMode::Retain && (LIMIT..=PER_HEAP).contains(&heap.size()))
                .then_some(heap),
                finish: finish.clone(),
                sizes: self.sizes,
                source: self.source,
            });
        }
    }
}

// Keep stream continuations, explicit predecessors, query reports and
// externally patched jobs on their original allocation path.
fn eligible(plan: &Plan<'_>, external: bool, inputs: &[&Fence], ordered: bool) -> bool {
    !external
        && match plan.packed {
            Some(lists) => !ordered && !lists.trace,
            None => {
                ordered && plan.order == StoreOrder::Rgba && (4..=128).contains(&plan.draws.len())
            }
        }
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
    let heap = plan.heap_bytes()?;
    let ordered = device.1.pool.as_ref().is_some_and(|pool| pool.ordered);
    let eligible = eligible(plan, external, inputs, ordered);
    let sizes = Lengths {
        geometry,
        fragment: plan.fragment_bytes() as u32,
        heap,
        ordered,
        separate_heap: eligible
            && u64::from(heap) >= LIMIT
            && device
                .1
                .pool
                .as_ref()
                .is_some_and(|pool| pool.mesh != MeshMode::Off)
            && plan.packed.is_some_and(packed::Lists::has_indexed),
    };
    checkout(device, sizes, &plan.code, eligible, allocate)
}

pub(super) fn ordered_plan(plan: &Plan<'_>) -> bool {
    eligible(plan, false, &[], true)
}

// Tile bands always have at least two private fragment records. Their
// exact combined length distinguishes them from a single packed job.
pub(super) fn acquire_tiled<'a>(
    device: &'a Device,
    plan: &Plan<'_>,
    bands: u32,
    ordered: bool,
) -> io::Result<Scratch<'a>> {
    // The ordinary tiled path may always use its pool. Ordered passes
    // must have the explicit clear-batch view even on a banded checkout.
    let cacheable =
        !ordered || (ordered_plan(plan) && device.1.pool.as_ref().is_some_and(|pool| pool.ordered));
    let sizes = Lengths {
        geometry: (plan.draws.len() * GEOMETRY_BYTES) as u32,
        fragment: plan.fragment_bytes() as u32 * bands,
        heap: plan.heap_bytes()?,
        ordered,
        separate_heap: false,
    };
    checkout(device, sizes, &plan.code, cacheable, |n, kind| {
        device.allocate(n, kind)
    })
}

fn checkout<'a>(
    device: &'a Device,
    sizes: Lengths,
    source: &[u8],
    eligible: bool,
    mut allocate: impl FnMut(u32, MemoryKind) -> io::Result<Buffer>,
) -> io::Result<Scratch<'a>> {
    let pool = device.1.pool.as_ref().filter(|_| eligible);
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
    let pressure = |e: &io::Error| {
        e.kind() == io::ErrorKind::OutOfMemory || e.raw_os_error() == Some(libc::ENOSPC)
    };
    let mut retry = true;
    if let Some(pool) = pool
        && let Some(entry) = pool.take(device, sizes, source)
    {
        let heap = match entry.heap {
            Some(heap) => Ok(heap),
            None => allocate(sizes.heap, MemoryKind::TilerHeap),
        };
        match heap {
            Ok(heap) => {
                cache.pool = Some(pool);
                cache.hit = true;
                cache.source = entry.source;
                return Ok(Scratch {
                    geometry: entry.geometry,
                    fragment: entry.fragment,
                    code: entry.code,
                    heap,
                    cache,
                });
            }
            Err(e) if pressure(&e) && !device.is_lost() => {
                // Release both this checkout and other cached VA before
                // the sole cold retry. Nothing has been encoded or submitted.
                pool.purge();
                retry = false;
            }
            Err(e) => return Err(e),
        }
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
            if retry && pressure(&e) && pool.is_some_and(BatchPool::purge) && !device.is_lost() =>
        {
            fresh()?
        }
        other => other?,
    };
    let retained = geometry.size()
        + fragment.size()
        + code.size()
        + if sizes.separate_heap { 0 } else { heap.size() };
    if pool.is_some()
        && retained + source.len() as u64 <= LIMIT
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
