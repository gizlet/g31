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
    fast: Option<Arc<Mutex<FastCache>>>,
    mesh: MeshMode,
    ordered: bool,
    sparse_upload: bool,
    mixed: bool,
}
mod ordered;

const FAST_DATA_BUDGET: u64 = 32 << 20;
const FAST_CODE_BUDGET: u64 = 8 << 20;
const FAST_HEAP_BUDGET: u64 = 128 << 20;
const FAST_DATA_SLOTS: usize = 16;
const FAST_CODE_SLOTS: usize = 8;
const FAST_HEAP_SLOTS: usize = 4;

struct RetiredBo {
    bo: Buffer,
    finish: Fence,
}

struct RetiredCode {
    bo: Buffer,
    finish: Fence,
    hash: u64,
    source: Vec<u8>,
}

#[derive(Default)]
struct FastCache {
    data: Vec<RetiredBo>,
    code: Vec<RetiredCode>,
    heaps: Vec<RetiredBo>,
}

fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

impl FastCache {
    fn take_data(cache: &Mutex<Self>, d: &Device, needed: u32) -> Option<Buffer> {
        let max_bytes = needed.saturating_mul(2).max(65536);
        let mut guard = cache.try_lock().ok()?;
        let mut best: Option<(usize, u64)> = None;
        for (idx, item) in guard.data.iter().enumerate() {
            let sz = item.bo.size();
            if item.bo.file_id() == d.id()
                && sz >= u64::from(needed)
                && sz <= u64::from(max_bytes)
                && item.finish.status() == Status::Success
                && best.is_none_or(|(_, bsz)| sz < bsz)
            {
                best = Some((idx, sz));
            }
        }
        let (idx, _) = best?;
        let mut item = guard.data.swap_remove(idx);
        drop(guard);
        if item.finish.belongs_to(d)
            && !d.is_lost()
            && item
                .bo
                .private_batch_storage_at_least(d, needed, max_bytes, MemoryKind::Data)
        {
            item.bo.mark_retired();
            return Some(item.bo);
        }
        None
    }

    fn take_heap(cache: &Mutex<Self>, d: &Device, needed: u32) -> Option<Buffer> {
        let max_bytes = needed.saturating_mul(2);
        let mut guard = cache.try_lock().ok()?;
        let mut best: Option<(usize, u64)> = None;
        for (idx, item) in guard.heaps.iter().enumerate() {
            let sz = item.bo.size();
            if item.bo.file_id() == d.id()
                && sz >= u64::from(needed)
                && sz <= u64::from(max_bytes)
                && item.finish.status() == Status::Success
                && best.is_none_or(|(_, bsz)| sz < bsz)
            {
                best = Some((idx, sz));
            }
        }
        let (idx, _) = best?;
        let mut item = guard.heaps.swap_remove(idx);
        drop(guard);
        if item.finish.belongs_to(d)
            && !d.is_lost()
            && item
                .bo
                .private_batch_storage_at_least(d, needed, max_bytes, MemoryKind::TilerHeap)
        {
            item.bo.mark_retired();
            return Some(item.bo);
        }
        None
    }

    fn take_code(
        cache: &Mutex<Self>,
        d: &Device,
        source: &[u8],
        hash: u64,
    ) -> Option<(Buffer, bool)> {
        let needed = u32::try_from(source.len()).ok()?;
        let aligned = needed.max(d.info().page_size).checked_next_power_of_two()?;
        let mut guard = cache.try_lock().ok()?;
        // Prefer exact code match to skip code.write().
        let exact = guard.code.iter().position(|item| {
            item.bo.file_id() == d.id()
                && item.hash == hash
                && item.source == source
                && item.finish.status() == Status::Success
        });
        let idx = exact.or_else(|| {
            guard.code.iter().position(|item| {
                item.bo.file_id() == d.id()
                    && item.bo.size() == u64::from(aligned)
                    && item.finish.status() == Status::Success
            })
        })?;
        let is_exact = exact == Some(idx);
        let mut item = guard.code.swap_remove(idx);
        drop(guard);
        if item.finish.belongs_to(d)
            && !d.is_lost()
            && item.bo.private_batch_storage(d, needed, MemoryKind::Code)
        {
            item.bo.mark_retired();
            return Some((item.bo, is_exact));
        }
        None
    }

    fn push_data(
        list: &mut Vec<RetiredBo>,
        bo: Buffer,
        finish: Fence,
        max_slots: usize,
        budget: u64,
        dropped: &mut Vec<Buffer>,
    ) {
        if bo.size() > budget {
            return;
        }
        list.push(RetiredBo { bo, finish });
        let mut total: u64 = list.iter().map(|e| e.bo.size()).sum();
        while list.len() > max_slots || total > budget {
            let old = list.remove(0);
            total = total.saturating_sub(old.bo.size());
            dropped.push(old.bo);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn insert(
        cache: &Mutex<Self>,
        geometry: Buffer,
        fragment: Buffer,
        code: Buffer,
        heap: Buffer,
        source: Vec<u8>,
        hash: u64,
        finish: &Fence,
    ) {
        let mut dropped = Vec::new();
        {
            let Ok(mut guard) = cache.try_lock() else {
                return;
            };
            // Drop failed/unknown entries opportunistically.
            guard
                .data
                .retain(|e| matches!(e.finish.status(), Status::Active | Status::Success));
            guard
                .heaps
                .retain(|e| matches!(e.finish.status(), Status::Active | Status::Success));
            guard
                .code
                .retain(|e| matches!(e.finish.status(), Status::Active | Status::Success));
            Self::push_data(
                &mut guard.data,
                geometry,
                finish.clone(),
                FAST_DATA_SLOTS,
                FAST_DATA_BUDGET,
                &mut dropped,
            );
            Self::push_data(
                &mut guard.data,
                fragment,
                finish.clone(),
                FAST_DATA_SLOTS,
                FAST_DATA_BUDGET,
                &mut dropped,
            );
            Self::push_data(
                &mut guard.heaps,
                heap,
                finish.clone(),
                FAST_HEAP_SLOTS,
                FAST_HEAP_BUDGET,
                &mut dropped,
            );
            if code.size() <= FAST_CODE_BUDGET {
                guard.code.push(RetiredCode {
                    bo: code,
                    finish: finish.clone(),
                    hash,
                    source,
                });
                let mut total: u64 = guard.code.iter().map(|e| e.bo.size()).sum();
                while guard.code.len() > FAST_CODE_SLOTS || total > FAST_CODE_BUDGET {
                    let old = guard.code.remove(0);
                    total = total.saturating_sub(old.bo.size());
                    dropped.push(old.bo);
                }
            }
        }
        drop(dropped);
    }

    fn purge(cache: &Mutex<Self>) -> bool {
        let (d, c, h) = {
            let Ok(mut guard) = cache.try_lock() else {
                return false;
            };
            (
                std::mem::take(&mut guard.data),
                std::mem::take(&mut guard.code),
                std::mem::take(&mut guard.heaps),
            )
        };
        let had = !d.is_empty() || !c.is_empty() || !h.is_empty();
        drop((d, c, h));
        had
    }
}

impl BatchPool {
    pub fn new() -> Self {
        Self::default()
    }

    /// Enable the multi-slot bucketed BO and heap cache (used by release GL contexts).
    pub fn with_fast_cache(mut self) -> Self {
        self.fast = Some(Arc::new(Mutex::new(FastCache::default())));
        self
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
                candidate.geometry.mark_retired();
                candidate.fragment.mark_retired();
                candidate.code.mark_retired();
                if let Some(h) = &candidate.heap {
                    h.mark_retired();
                }
                return Some(candidate);
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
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
        let fast_purged = self.fast.as_deref().is_some_and(FastCache::purge);
        let old = {
            let Ok(mut slots) = self.slots.try_lock() else {
                return fast_purged;
            };
            std::mem::take(&mut *slots)
        };
        fast_purged || old.iter().any(Option::is_some)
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
    code_hash: u64,
    hit: bool,
    code_hit: bool,
}
impl Cache<'_> {
    #[allow(dead_code)]
    pub(super) fn hit(&self) -> bool {
        self.hit
    }
    pub(super) fn code_hit(&self) -> bool {
        self.code_hit
    }
    pub(super) fn upload(
        &self,
        dst: &mut [u8],
        headers: &[u8],
        lists: &packed::Lists,
        ranges: &packed::UploadRanges,
    ) {
        // Every hit proved exclusive ownership after both GPU stages.
        // In release fast-cache mode, ranges.copy overwrites all headers and
        // live vertex/index inputs; the VS initializes all live position and
        // varying rows before the tiler reads them, so zeroing up to 2 MiB of
        // WC memory on every draw is unnecessary outside strict audit builds.
        if self.hit {
            let fast_release =
                self.pool.is_some_and(|p| p.fast.is_some()) && !super::strict_audit();
            if !fast_release {
                if self.pool.is_some_and(|p| p.sparse_upload && !p.ordered)
                    && lists.prefer_sparse_upload(dst.len() - headers.len())
                {
                    ranges.reset_padding(dst, lists);
                } else {
                    dst[headers.len()..].fill(0);
                }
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
            if let Some(fast) = &pool.fast {
                FastCache::insert(
                    fast,
                    geometry.clone(),
                    fragment.clone(),
                    code,
                    heap,
                    self.source,
                    self.code_hash,
                    finish,
                );
                return;
            }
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

fn eligible_fast(plan: &Plan<'_>, external: bool, inputs: &[&Fence]) -> bool {
    !external
        && !plan.packed.is_some_and(|lists| lists.trace)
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
    let fast = device
        .1
        .pool
        .as_ref()
        .is_some_and(|pool| pool.fast.is_some());
    let eligible = if fast {
        eligible_fast(plan, external, inputs)
    } else {
        eligible(plan, external, inputs, ordered)
    };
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
    let fast = device
        .1
        .pool
        .as_ref()
        .is_some_and(|pool| pool.fast.is_some());
    let cacheable = fast
        || !ordered
        || (ordered_plan(plan) && device.1.pool.as_ref().is_some_and(|pool| pool.ordered));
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
    if let Some(pool) = pool
        && let Some(fast) = &pool.fast
    {
        let code_hash = hash_bytes(source);
        let (geometry, geom_hit) = match FastCache::take_data(fast, device, sizes.geometry) {
            Some(bo) => (bo, true),
            None => (allocate(sizes.geometry, MemoryKind::Data)?, false),
        };
        let fragment = match FastCache::take_data(fast, device, sizes.fragment) {
            Some(bo) => bo,
            None => allocate(sizes.fragment, MemoryKind::Data)?,
        };
        let (code, code_hit) = match FastCache::take_code(fast, device, source, code_hash) {
            Some(hit) => hit,
            None => (allocate(source.len() as u32, MemoryKind::Code)?, false),
        };
        let heap = match FastCache::take_heap(fast, device, sizes.heap) {
            Some(bo) => bo,
            None => allocate(sizes.heap, MemoryKind::TilerHeap)?,
        };
        let mut cache = Cache {
            pool: Some(pool),
            sizes,
            source: Vec::new(),
            code_hash,
            hit: geom_hit,
            code_hit,
        };
        if cache.source.try_reserve_exact(source.len()).is_ok() {
            cache.source.extend_from_slice(source);
        }
        return Ok(Scratch {
            geometry,
            fragment,
            code,
            heap,
            cache,
        });
    }
    let mut cache = Cache {
        pool: None,
        sizes,
        source: Vec::new(),
        code_hash: 0,
        hit: false,
        code_hit: false,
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
                cache.code_hit = true;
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
