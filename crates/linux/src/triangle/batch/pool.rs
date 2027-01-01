//! Context-owned cache for private geometry submissions. No Render owns
//! this pool, since every pooled buffer already keeps its render file alive.
use super::*;
use crate::ClearColor;
use std::sync::{Arc, Mutex};

/// One frame inside a coalesced static `IndexedMesh` batch (`clear` + per-frame uniforms).
#[derive(Clone, Copy, Debug)]
pub struct MeshFrame<'a> {
    pub clear: crate::RectClear,
    pub uniforms: &'a [f32],
}

/// One operation inside a coalesced release clear-separated 2D quad pass.
#[allow(clippy::large_enum_variant)]
pub enum PackedClearOp<'a> {
    /// Packed 2D position + UV (`Inputs::Quad`) draw with 1 or 2 sampled textures.
    Quad {
        program: &'a Program,
        uniforms: &'a [f32],
        texture: &'a super::super::raster::SampledImage,
        state: RasterState,
        points: &'a [[[f32; 2]; 3]],
        uv: &'a [[[f32; 2]; 3]],
    },
    /// Fullscreen un-scissored color/ZS clear emitted as a single fullscreen triangle.
    Clear(crate::RectClear),
}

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
    tls_ring: Arc<Mutex<Option<tls::Ring>>>,
    /// Shared across `fork_sibling()` worker lanes so warm `PANFROST_BO_HEAP`
    /// BOs are reused by any lane instead of triggering per-lane cold-heap
    /// `SlotGate::drain()` + GPU MMU fault storms.
    shared_heaps: Option<Arc<Mutex<SharedHeaps>>>,
    pieces: Option<Arc<pieces::Pieces>>,
    mesh: MeshMode,
    ordered: bool,
    sparse_upload: bool,
    mixed: bool,
}
mod ordered;
mod pieces;

const FAST_DATA_BUDGET: u64 = 64 << 20;
/// Passes with very many vertices need a lot of memory for each frame, and the
/// kernel takes tens of milliseconds to clear that much. What was in use such a
/// short time ago stays, up to twice the budget.
const RECENT: std::time::Duration = std::time::Duration::from_secs(1);
const FAST_CODE_BUDGET: u64 = 16 << 20;
const FAST_HEAP_BUDGET: u64 = 1024 << 20;
const FAST_DATA_SLOTS: usize = 96;
const FAST_CODE_SLOTS: usize = 48;
const FAST_HEAP_SLOTS: usize = 48;
const FAST_BAKED_SLOTS: usize = 6;
/// Once this many warm heaps of a matching size are already active in flight
/// across sibling lanes, wait briefly on the oldest warm heap instead of
/// allocating a cold heap (which forces a full `SlotGate::drain()` + MMU fault).
/// Sized above `MAX_CHAINED_INFLIGHT` (16) and multi-pass frames (30+ FBOs) so
/// deep FBO chains keep warm heaps cycling without stalling `g31-submit` workers
/// or triggering mid-batch cold-heap drains.
const MAX_SHARED_WARM_HEAPS: usize = 36;

#[derive(Default)]
struct SharedHeaps {
    heaps: Vec<RetiredBo>,
    bytes: u64,
}

struct RetiredBo {
    size: u64,
    file_id: u64,
    bo: Buffer,
    finish: Fence,
    /// When the last pass that uses it was submitted.
    since: std::time::Instant,
}

struct RetiredCode {
    size: u64,
    file_id: u64,
    handle: u32,
    bo: Buffer,
    finish: Fence,
    program_id: Option<u64>,
    program_ids: Vec<u64>,
    hash: u64,
    source: Vec<u8>,
}

#[derive(Clone, Copy, PartialEq)]
pub(super) struct BakedKey {
    pub(super) program_id: u64,
    pub(super) mesh_ptr: usize,
    pub(super) mesh_len: usize,
    pub(super) size: [u32; 2],
    pub(super) stride: u32,
    pub(super) target_format: crate::TargetFormat,
    pub(super) has_depth: bool,
    pub(super) fpk: bool,
    pub(super) idvs: bool,
    pub(super) state: RasterState,
}

pub(super) struct BakedSnapshot {
    pub(super) key: BakedKey,
    pub(super) mesh_keep: std::sync::Weak<[u8]>,
    pub(super) clean_hdr0: [u8; 32],
    pub(super) clean_hdr1: [u8; 32],
    pub(super) clean_ctx: [u8; 256],
    pub(super) vs_push_words: usize,
    pub(super) fs_push_words: usize,
    pub(super) fragment_bytes: usize,
    pub(super) geometry_min: u32,
    pub(super) vt_handles: [u32; 3],
    pub(super) vt_len: usize,
}

struct BakedIndexed {
    key: BakedKey,
    mesh_keep: std::sync::Weak<[u8]>,
    geometry: Buffer,
    fragment: Buffer,
    code: Buffer,
    heap: Buffer,
    finish: Fence,
    clean_hdr0: [u8; 32],
    clean_hdr1: [u8; 32],
    clean_ctx: [u8; 256],
    vs_push_words: usize,
    fs_push_words: usize,
    fragment_bytes: usize,
    geometry_min: u32,
    vt_handles: [u32; 3],
    vt_len: usize,
}

#[derive(Default)]
struct FastCache {
    data: Vec<RetiredBo>,
    data_bytes: u64,
    code: Vec<RetiredCode>,
    code_bytes: u64,
    last_code_handle: u32,
    heaps: Vec<RetiredBo>,
    heap_bytes: u64,
    baked: Vec<BakedIndexed>,
}

enum CodePick {
    Hit(Buffer),
    Recycle(RetiredCode, u32),
    Miss,
}

struct ScratchPick {
    geometry: Option<Buffer>,
    fragment: Option<Buffer>,
    code: Option<(Buffer, bool)>,
    heap: Option<Buffer>,
}

fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn hash_ids(ids: &[u64]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &id in ids {
        h ^= id;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

impl SharedHeaps {
    fn pop_or_wait(
        shared: &Mutex<Self>,
        d: &Device,
        needed: u32,
        max_bytes: u32,
        target: u32,
    ) -> Option<RetiredBo> {
        let wait_fence = {
            let mut guard = shared.lock().unwrap_or_else(|e| e.into_inner());
            let g = &mut *guard;
            if let Some(hit) =
                FastCache::pop_bo(&mut g.heaps, &mut g.bytes, d, needed, max_bytes, target)
            {
                return Some(hit);
            }
            let mut active_warm = 0usize;
            let mut oldest: Option<Fence> = None;
            let dev_id = d.id();
            let needed_u64 = u64::from(needed);
            let max_u64 = u64::from(max_bytes);
            for item in &g.heaps {
                if item.size >= needed_u64
                    && item.size <= max_u64
                    && item.file_id == dev_id
                    && item.bo.is_heap_warm()
                    && item.finish.status() == Status::Active
                {
                    active_warm += 1;
                    // `FastCache::pop_bo` uses `swap_remove`, which can move a newly
                    // submitted heap into index 0. Pick the minimum `Fence::id()` so
                    // we always wait on the true oldest in-flight pass rather than
                    // draining the entire GPU queue behind a recent pass.
                    if oldest.as_ref().is_none_or(|o| item.finish.id() < o.id()) {
                        oldest = Some(item.finish.clone());
                    }
                }
            }
            if active_warm >= MAX_SHARED_WARM_HEAPS {
                oldest
            } else {
                None
            }
        };
        if let Some(fence) = wait_fence
            && fence.wait(std::time::Duration::from_millis(50)).is_ok()
        {
            let mut guard = shared.lock().unwrap_or_else(|e| e.into_inner());
            let g = &mut *guard;
            return FastCache::pop_bo(&mut g.heaps, &mut g.bytes, d, needed, max_bytes, target);
        }
        None
    }

    fn insert(shared: &Mutex<Self>, heap: Buffer, finish: Fence) {
        let mut dropped = Vec::new();
        {
            let mut guard = shared.lock().unwrap_or_else(|e| e.into_inner());
            let g = &mut *guard;
            FastCache::push_data(
                &mut g.heaps,
                &mut g.bytes,
                heap,
                finish,
                FAST_HEAP_SLOTS,
                FAST_HEAP_BUDGET,
                &mut dropped,
            );
        }
        if let Some(first) = dropped.first() {
            let dev = first.owner_device();
            let _fault_guard = dev.0.pass_gate();
            drop(dropped);
        }
    }

    fn purge(shared: &Mutex<Self>) -> bool {
        let h = {
            let Ok(mut guard) = shared.try_lock() else {
                return false;
            };
            guard.bytes = 0;
            std::mem::take(&mut guard.heaps)
        };
        let had = !h.is_empty();
        drop(h);
        had
    }
}

impl FastCache {
    fn pop_bo(
        list: &mut Vec<RetiredBo>,
        total_bytes: &mut u64,
        d: &Device,
        needed: u32,
        max_bytes: u32,
        exact_bytes: u32,
    ) -> Option<RetiredBo> {
        let dev_id = d.id();
        let needed_u64 = u64::from(needed);
        let max_u64 = u64::from(max_bytes);
        let target = u64::from(exact_bytes.max(needed));
        let good_enough = target.saturating_add(4096);
        let mut best: Option<(usize, u64)> = None;
        for (idx, item) in list.iter().enumerate() {
            let sz = item.size;
            if sz < needed_u64 || sz > max_u64 || item.file_id != dev_id {
                continue;
            }
            if best.is_some_and(|(_, bsz)| sz >= bsz) {
                continue;
            }
            if item.finish.status() == Status::Success && item.bo.is_unshared() {
                if sz <= good_enough {
                    best = Some((idx, sz));
                    break;
                }
                best = Some((idx, sz));
            }
        }
        let (idx, _) = best?;
        let item = list.swap_remove(idx);
        *total_bytes = total_bytes.saturating_sub(item.size);
        Some(item)
    }

    fn take_code_locked(
        guard: &mut Self,
        d: &Device,
        code_len: usize,
        source: &[u8],
        program_id: Option<u64>,
        program_ids: Option<&[u64]>,
        hash: u64,
    ) -> CodePick {
        let Some(needed) = u32::try_from(code_len).ok() else {
            return CodePick::Miss;
        };
        let Some(aligned) = needed.max(d.info().page_size).checked_next_power_of_two() else {
            return CodePick::Miss;
        };
        // Avoid reusing the immediately preceding pass's in-flight code BO:
        // Linux `panfrost_job.c` attaches `DMA_RESV_USAGE_WRITE` to every handle
        // in `bo_handles`, so consecutive passes sharing one GEM handle serialize
        // `VT(i+1)` on JS1 behind `FS(i)` on JS0. Keeping 2 ping-pong copies
        // for consecutive same-shader passes breaks that stall while alternating
        // shaders (`Copy` <-> `Draw`) keep a single L1I/L2-hot code BO each.
        const MAX_PINGPONG_CODE_COPIES: usize = 2;
        let dev_id = d.id();
        let is_match = |item: &RetiredCode| -> bool {
            if item.file_id != dev_id {
                return false;
            }
            if program_id.is_some() {
                item.program_id == program_id
            } else if let Some(ids) = program_ids {
                item.program_id.is_none() && item.hash == hash && item.program_ids == ids
            } else {
                item.program_id.is_none()
                    && item.program_ids.is_empty()
                    && item.hash == hash
                    && item.source == source
            }
        };
        let prev = guard.last_code_handle;
        let mut distinct_idle = None;
        let mut distinct_active = None;
        let mut same_idx = None;
        let mut match_count = 0usize;
        for (idx, item) in guard.code.iter().enumerate() {
            if !is_match(item) {
                continue;
            }
            let status = item.finish.status();
            if !matches!(status, Status::Active | Status::Success) {
                continue;
            }
            match_count += 1;
            if item.handle != prev {
                if status == Status::Success && item.bo.is_unshared() {
                    if distinct_idle.is_none() {
                        distinct_idle = Some(idx);
                    }
                } else if distinct_active.is_none() {
                    distinct_active = Some(idx);
                }
            } else if same_idx.is_none() {
                same_idx = Some(idx);
            }
        }
        let can_grow = guard.code.len() < FAST_CODE_SLOTS
            && guard.code_bytes.saturating_add(u64::from(aligned)) <= FAST_CODE_BUDGET;
        let chosen = if let Some(idx) = distinct_idle.or(distinct_active) {
            Some(idx)
        } else if let Some(idx) = same_idx {
            let item = &guard.code[idx];
            let idle = item.finish.status() == Status::Success && item.bo.is_unshared();
            if idle || match_count >= MAX_PINGPONG_CODE_COPIES || !can_grow {
                Some(idx)
            } else {
                None
            }
        } else {
            None
        };
        if let Some(idx) = chosen
            && guard.code[idx].finish.belongs_to(d)
            && !d.is_lost()
        {
            let bo = guard.code[idx].bo.clone();
            guard.last_code_handle = bo.handle();
            return CodePick::Hit(bo);
        }
        // Only steal and overwrite a retired code BO when the cache has reached
        // its slot or byte cap; otherwise let the caller allocate a distinct BO
        // so alternating programs stay hot instead of thrashing one 4 KiB BO.
        if can_grow {
            guard.last_code_handle = 0;
            return CodePick::Miss;
        }
        let Some(idx) = guard.code.iter().position(|item| {
            item.size == u64::from(aligned)
                && item.file_id == dev_id
                && item.finish.status() == Status::Success
                && item.bo.is_unshared()
                && !item.bo.is_sealed()
        }) else {
            return CodePick::Miss;
        };
        let item = guard.code.swap_remove(idx);
        guard.code_bytes = guard.code_bytes.saturating_sub(item.size);
        CodePick::Recycle(item, needed)
    }

    #[allow(clippy::too_many_arguments)]
    fn take_scratch(
        cache: &Mutex<Self>,
        shared_heaps: Option<&Mutex<SharedHeaps>>,
        d: &Device,
        geom_needed: u32,
        geom_exact: u32,
        frag_needed: u32,
        heap_needed: u32,
        code_len: usize,
        source: &[u8],
        program_id: Option<u64>,
        program_ids: Option<&[u64]>,
        code_hash: u64,
    ) -> ScratchPick {
        let page = d.info().page_size;
        let geom_max = geom_needed.saturating_mul(4).max(65536);
        let frag_max = frag_needed.saturating_mul(4).max(65536);
        // Any larger heap will do. It is warm, and the smallest one goes first.
        let heap_max = u32::MAX;
        let geom_target = geom_exact.max(page).next_multiple_of(page);
        let frag_target = frag_needed.max(page).next_multiple_of(page);
        let heap_target = heap_needed.max(page).next_multiple_of(page);

        let (mut geom_cand, mut frag_cand, mut code_pick, mut heap_cand) = {
            let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            let g = &mut *guard;
            // Some passes have all of this already.
            let mut data = |needed, max, target| match needed {
                0 => None,
                _ => Self::pop_bo(&mut g.data, &mut g.data_bytes, d, needed, max, target),
            };
            let geom = data(geom_needed, geom_max, geom_target);
            let frag = data(frag_needed, frag_max, frag_target);
            let code =
                Self::take_code_locked(g, d, code_len, source, program_id, program_ids, code_hash);
            let heap = if shared_heaps.is_none() && heap_needed != 0 {
                Self::pop_bo(
                    &mut g.heaps,
                    &mut g.heap_bytes,
                    d,
                    heap_needed,
                    heap_max,
                    heap_target,
                )
            } else {
                None
            };
            (geom, frag, code, heap)
        };
        if let Some(sh) = shared_heaps
            && heap_needed != 0
        {
            heap_cand = SharedHeaps::pop_or_wait(sh, d, heap_needed, heap_max, heap_target);
        }

        let mut geometry = None;
        let mut fragment = None;
        let mut heap = None;
        let mut code = match code_pick {
            CodePick::Hit(bo) => {
                code_pick = CodePick::Miss;
                Some((bo, true))
            }
            _ => None,
        };
        let mut return_data: [Option<RetiredBo>; 2] = [None, None];
        let mut return_heap: Option<RetiredBo> = None;
        let mut return_code: Option<RetiredCode> = None;

        let needs_table = geom_cand.is_some()
            || frag_cand.is_some()
            || heap_cand.is_some()
            || matches!(code_pick, CodePick::Recycle(..));
        if needs_table && !d.is_lost() {
            d.with_buffer_table(|table| {
                if let Some(mut item) = geom_cand.take() {
                    if item.finish.belongs_to(d)
                        && item.bo.check_private_batch_in_table(
                            d,
                            table,
                            geom_needed,
                            geom_max,
                            MemoryKind::Data,
                        )
                    {
                        item.bo.mark_retired();
                        geometry = Some(item.bo);
                    } else if item.finish.belongs_to(d) && !item.bo.is_imported() {
                        return_data[0] = Some(item);
                    }
                }
                if let Some(mut item) = frag_cand.take() {
                    if item.finish.belongs_to(d)
                        && item.bo.check_private_batch_in_table(
                            d,
                            table,
                            frag_needed,
                            frag_max,
                            MemoryKind::Data,
                        )
                    {
                        item.bo.mark_retired();
                        fragment = Some(item.bo);
                    } else if item.finish.belongs_to(d) && !item.bo.is_imported() {
                        return_data[1] = Some(item);
                    }
                }
                if let Some(mut item) = heap_cand.take() {
                    if item.finish.belongs_to(d)
                        && item.bo.check_private_batch_in_table(
                            d,
                            table,
                            heap_needed,
                            heap_max,
                            MemoryKind::TilerHeap,
                        )
                    {
                        item.bo.mark_retired();
                        heap = Some(item.bo);
                    } else if item.finish.belongs_to(d) && !item.bo.is_imported() {
                        return_heap = Some(item);
                    }
                }
                if let CodePick::Recycle(mut item, needed) = code_pick {
                    let exact = needed
                        .max(page)
                        .checked_next_power_of_two()
                        .unwrap_or(needed);
                    if item.finish.belongs_to(d)
                        && item.bo.check_private_batch_in_table(
                            d,
                            table,
                            needed,
                            exact,
                            MemoryKind::Code,
                        )
                        && item.bo.size() == u64::from(exact)
                    {
                        item.bo.mark_retired();
                        code = Some((item.bo, false));
                    } else if item.finish.belongs_to(d) && !item.bo.is_imported() {
                        return_code = Some(item);
                    }
                }
            });
        }
        if return_data[0].is_some()
            || return_data[1].is_some()
            || return_heap.is_some()
            || return_code.is_some()
        {
            let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            for item in return_data.into_iter().flatten() {
                guard.data_bytes += item.bo.size();
                guard.data.push(item);
            }
            if let Some(item) = return_heap {
                if let Some(sh) = shared_heaps {
                    let mut shg = sh.lock().unwrap_or_else(|e| e.into_inner());
                    shg.bytes += item.bo.size();
                    shg.heaps.push(item);
                } else {
                    guard.heap_bytes += item.bo.size();
                    guard.heaps.push(item);
                }
            }
            if let Some(item) = return_code {
                guard.code_bytes += item.bo.size();
                guard.code.push(item);
            }
        }
        ScratchPick {
            geometry,
            fragment,
            code,
            heap,
        }
    }

    /// Memory of `needed` bytes at least, rather of `wanted`.
    fn take_data(cache: &Mutex<Self>, d: &Device, needed: u32, wanted: u32) -> Option<Buffer> {
        let max_bytes = needed.saturating_mul(4).max(65536);
        let page = d.info().page_size;
        let exact = wanted.max(page).next_multiple_of(page);
        let mut item = {
            let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            let g = &mut *guard;
            Self::pop_bo(&mut g.data, &mut g.data_bytes, d, needed, max_bytes, exact)?
        };
        if item.finish.belongs_to(d)
            && !d.is_lost()
            && item
                .bo
                .private_batch_storage_at_least(d, needed, max_bytes, MemoryKind::Data)
        {
            item.bo.mark_retired();
            return Some(item.bo);
        }
        if !d.is_lost() && item.finish.belongs_to(d) && !item.bo.is_imported() {
            let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            guard.data_bytes += item.bo.size();
            guard.data.push(item);
        }
        None
    }

    fn take_heap(
        cache: &Mutex<Self>,
        shared_heaps: Option<&Mutex<SharedHeaps>>,
        d: &Device,
        needed: u32,
    ) -> Option<Buffer> {
        let max_bytes = u32::MAX;
        let page = d.info().page_size;
        let exact = needed.max(page).next_multiple_of(page);
        let mut item = if let Some(sh) = shared_heaps {
            SharedHeaps::pop_or_wait(sh, d, needed, max_bytes, exact)?
        } else {
            let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            let g = &mut *guard;
            Self::pop_bo(&mut g.heaps, &mut g.heap_bytes, d, needed, max_bytes, exact)?
        };
        if item.finish.belongs_to(d)
            && !d.is_lost()
            && item
                .bo
                .private_batch_storage_at_least(d, needed, max_bytes, MemoryKind::TilerHeap)
        {
            item.bo.mark_retired();
            return Some(item.bo);
        }
        if !d.is_lost() && item.finish.belongs_to(d) && !item.bo.is_imported() {
            if let Some(sh) = shared_heaps {
                let mut guard = sh.lock().unwrap_or_else(|e| e.into_inner());
                guard.bytes += item.bo.size();
                guard.heaps.push(item);
            } else {
                let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
                guard.heap_bytes += item.bo.size();
                guard.heaps.push(item);
            }
        }
        None
    }

    fn take_code_by_id(
        cache: &Mutex<Self>,
        d: &Device,
        needed: u32,
        program_id: u64,
    ) -> Option<(Buffer, bool)> {
        let aligned = needed.max(d.info().page_size).checked_next_power_of_two()?;
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        let dev_id = d.id();
        let exact = guard.code.iter().position(|item| {
            item.program_id == Some(program_id)
                && item.file_id == dev_id
                && item.finish.status() == Status::Success
                && item.bo.is_unshared()
        });
        let idx = match exact {
            Some(i) => i,
            None => {
                if guard.code.len() < FAST_CODE_SLOTS
                    && guard.code_bytes.saturating_add(u64::from(aligned)) <= FAST_CODE_BUDGET
                {
                    return None;
                }
                guard.code.iter().position(|item| {
                    item.size == u64::from(aligned)
                        && item.file_id == dev_id
                        && item.finish.status() == Status::Success
                        && item.bo.is_unshared()
                })?
            }
        };
        let is_exact = exact == Some(idx);
        let mut item = guard.code.swap_remove(idx);
        guard.code_bytes = guard.code_bytes.saturating_sub(item.size);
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

    fn take_baked(cache: &Mutex<Self>, d: &Device, key: &BakedKey) -> Option<BakedIndexed> {
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        let idx = guard.baked.iter().position(|item| {
            item.key == *key
                && item.mesh_keep.strong_count() > 0
                && item.geometry.file_id() == d.id()
                && item.finish.status() == Status::Success
                && item.geometry.is_unshared()
                && item.fragment.is_unshared()
                && item.code.is_unshared()
                && item.heap.is_unshared()
        })?;
        let mut item = guard.baked.swap_remove(idx);
        drop(guard);
        if item.finish.belongs_to(d)
            && !d.is_lost()
            && item.geometry.private_batch_storage_at_least(
                d,
                item.geometry_min,
                u32::MAX,
                MemoryKind::Data,
            )
            && item.fragment.private_batch_storage_at_least(
                d,
                item.fragment_bytes as u32,
                u32::MAX,
                MemoryKind::Data,
            )
            && item
                .code
                .private_batch_storage_at_least(d, 16, u32::MAX, MemoryKind::Code)
            && item.heap.private_batch_storage_at_least(
                d,
                HEAP_BYTES,
                u32::MAX,
                MemoryKind::TilerHeap,
            )
        {
            item.geometry.mark_retired();
            item.fragment.mark_retired();
            item.code.mark_retired();
            item.heap.mark_retired();
            return Some(item);
        }
        None
    }

    fn insert_baked(cache: &Mutex<Self>, entry: BakedIndexed) {
        let mut dropped = Vec::new();
        {
            let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            guard.baked.retain(|e| {
                e.mesh_keep.strong_count() > 0
                    && matches!(e.finish.status(), Status::Active | Status::Success)
            });
            guard.baked.push(entry);
            while guard.baked.len() > FAST_BAKED_SLOTS {
                dropped.push(guard.baked.remove(0));
            }
        }
        if let Some(first) = dropped.first() {
            let dev = first.heap.owner_device();
            let _fault_guard = dev.0.pass_gate();
            drop(dropped);
        }
    }

    fn push_data(
        list: &mut Vec<RetiredBo>,
        total_bytes: &mut u64,
        bo: Buffer,
        finish: Fence,
        max_slots: usize,
        budget: u64,
        dropped: &mut Vec<Buffer>,
    ) {
        let sz = bo.size();
        if sz > budget {
            return;
        }
        let file_id = bo.file_id();
        let now = std::time::Instant::now();
        list.push(RetiredBo {
            size: sz,
            file_id,
            bo,
            finish,
            since: now,
        });
        *total_bytes += sz;
        if list.len() > max_slots || *total_bytes > budget {
            // Prune failed/unknown entries lazily before evicting healthy slots.
            list.retain(|e| {
                let keep = matches!(e.finish.status(), Status::Active | Status::Success);
                if !keep {
                    *total_bytes = total_bytes.saturating_sub(e.size);
                }
                keep
            });
            while list.len() > max_slots || *total_bytes > budget {
                // To let go of memory that a pass still uses would free
                // nothing now, and the next pass would need new memory.
                let slots = list.len() > max_slots;
                let much = *total_bytes > 2 * budget;
                let surplus = |e: &RetiredBo| {
                    e.finish.status() == Status::Success
                        && (much || now.duration_since(e.since) > RECENT)
                };
                let Some(at) = list.iter().position(|e| slots || surplus(e)) else {
                    break;
                };
                let old = list.remove(at);
                *total_bytes = total_bytes.saturating_sub(old.size);
                dropped.push(old.bo);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn insert(
        cache: &Mutex<Self>,
        shared_heaps: Option<&Mutex<SharedHeaps>>,
        data: impl IntoIterator<Item = Buffer>,
        code: Buffer,
        heap: impl Into<Option<Buffer>>,
        source: Vec<u8>,
        program_id: Option<u64>,
        program_ids: Vec<u64>,
        hash: u64,
        finish: &Fence,
    ) {
        let mut dropped = Vec::new();
        let mut shared_heap_to_push = None;
        {
            let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            let g = &mut *guard;
            for bo in data {
                Self::push_data(
                    &mut g.data,
                    &mut g.data_bytes,
                    bo,
                    finish.clone(),
                    FAST_DATA_SLOTS,
                    FAST_DATA_BUDGET,
                    &mut dropped,
                );
            }
            if shared_heaps.is_some() {
                shared_heap_to_push = heap.into();
            } else if let Some(heap) = heap.into() {
                Self::push_data(
                    &mut g.heaps,
                    &mut g.heap_bytes,
                    heap,
                    finish.clone(),
                    FAST_HEAP_SLOTS,
                    FAST_HEAP_BUDGET,
                    &mut dropped,
                );
            }
            let code_handle = code.handle();
            g.last_code_handle = code_handle;
            if let Some(existing) = g.code.iter_mut().find(|e| e.handle == code_handle) {
                existing.finish = finish.clone();
            } else if code.size() <= FAST_CODE_BUDGET
                && (program_id.is_some() || !program_ids.is_empty() || !source.is_empty())
            {
                let sz = code.size();
                let file_id = code.file_id();
                g.code.push(RetiredCode {
                    size: sz,
                    file_id,
                    handle: code_handle,
                    bo: code,
                    finish: finish.clone(),
                    program_id,
                    program_ids,
                    hash,
                    source,
                });
                g.code_bytes += sz;
                if g.code.len() > FAST_CODE_SLOTS || g.code_bytes > FAST_CODE_BUDGET {
                    g.code.retain(|e| {
                        let keep = matches!(e.finish.status(), Status::Active | Status::Success);
                        if !keep {
                            g.code_bytes = g.code_bytes.saturating_sub(e.size);
                        }
                        keep
                    });
                    while g.code.len() > FAST_CODE_SLOTS || g.code_bytes > FAST_CODE_BUDGET {
                        let old = g.code.remove(0);
                        g.code_bytes = g.code_bytes.saturating_sub(old.size);
                        dropped.push(old.bo);
                    }
                }
            }
        }
        if let Some(sh) = shared_heaps
            && let Some(heap) = shared_heap_to_push
        {
            SharedHeaps::insert(sh, heap, finish.clone());
        }
        if let Some(first) = dropped.first() {
            let dev = first.owner_device();
            let _fault_guard = dev.0.pass_gate();
            drop(dropped);
        }
    }

    fn purge(cache: &Mutex<Self>) -> bool {
        let (d, c, h, b) = {
            let Ok(mut guard) = cache.try_lock() else {
                return false;
            };
            guard.data_bytes = 0;
            guard.code_bytes = 0;
            guard.last_code_handle = 0;
            guard.heap_bytes = 0;
            (
                std::mem::take(&mut guard.data),
                std::mem::take(&mut guard.code),
                std::mem::take(&mut guard.heaps),
                std::mem::take(&mut guard.baked),
            )
        };
        let had = !d.is_empty() || !c.is_empty() || !h.is_empty() || !b.is_empty();
        drop((d, c, h, b));
        had
    }
}

impl BatchPool {
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a sibling pool sharing the bucketed fast cache, TLS ring and
    /// warm heap cache across offscreen submit worker lanes so large geometry
    /// BOs and compiled shader code BOs stay warm when passes rotate lanes.
    pub fn fork_sibling(&self) -> Self {
        Self {
            slots: Arc::default(),
            fast: self.fast.as_ref().map(|_| Arc::default()),
            tls_ring: Arc::clone(&self.tls_ring),
            shared_heaps: self.shared_heaps.clone(),
            pieces: self.pieces.clone(),
            mesh: self.mesh,
            ordered: self.ordered,
            sparse_upload: self.sparse_upload,
            mixed: self.mixed,
        }
    }

    /// Sibling pool sharing `FastCache` across dynamically load-balanced worker
    /// lanes so large geometry and compiled shader BOs stay warm when passes
    /// spill across lanes.
    pub fn fork_sibling_shared(&self) -> Self {
        Self {
            slots: Arc::default(),
            fast: self.fast.clone(),
            tls_ring: Arc::clone(&self.tls_ring),
            shared_heaps: self.shared_heaps.clone(),
            pieces: self.pieces.clone(),
            mesh: self.mesh,
            ordered: self.ordered,
            sparse_upload: self.sparse_upload,
            mixed: self.mixed,
        }
    }

    /// Memory for what the jobs of one submission read: some that is free
    /// again, or else new.
    pub fn data_buffer(&self, device: &Device, bytes: u32) -> io::Result<Buffer> {
        match self.take_data_buffer(device, bytes) {
            Some(bo) => Ok(bo),
            None => device.allocate(bytes, MemoryKind::Data),
        }
    }

    /// Give it back. Others get it once the jobs have ended.
    pub fn retire_data(&self, bo: Buffer, finish: &Fence) {
        self.retire_data_buffer(bo, finish);
    }

    pub(crate) fn take_data_buffer(&self, device: &Device, bytes: u32) -> Option<Buffer> {
        let cache = self.fast.as_deref()?;
        FastCache::take_data(cache, device, bytes, bytes)
    }

    pub(crate) fn retire_data_buffer(&self, bo: Buffer, finish: &Fence) {
        let Some(cache) = self.fast.as_deref() else {
            return;
        };
        let mut dropped = Vec::new();
        {
            let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            let g = &mut *guard;
            FastCache::push_data(
                &mut g.data,
                &mut g.data_bytes,
                bo,
                finish.clone(),
                FAST_DATA_SLOTS,
                FAST_DATA_BUDGET,
                &mut dropped,
            );
        }
        drop(dropped);
    }

    pub(crate) fn take_transfer_buffers(
        &self,
        device: &Device,
        job_bytes: u32,
        code_src: &[u8],
    ) -> (Option<Buffer>, Option<(Buffer, bool)>) {
        let Some(cache) = self.fast.as_deref() else {
            return (None, None);
        };
        let job = FastCache::take_data(cache, device, job_bytes, job_bytes);
        let code_hash = hash_bytes(code_src);
        let code_pick = {
            let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            FastCache::take_code_locked(
                &mut guard,
                device,
                code_src.len(),
                code_src,
                None,
                None,
                code_hash,
            )
        };
        let code = match code_pick {
            CodePick::Hit(bo) => Some((bo, true)),
            CodePick::Recycle(mut item, needed) => {
                if item.finish.belongs_to(device)
                    && !device.is_lost()
                    && item.bo.private_batch_storage_at_least(
                        device,
                        needed,
                        needed.saturating_mul(2),
                        MemoryKind::Code,
                    )
                {
                    item.bo.mark_retired();
                    Some((item.bo, false))
                } else {
                    None
                }
            }
            CodePick::Miss => None,
        };
        (job, code)
    }

    pub(crate) fn retire_transfer_buffers(
        &self,
        job: Buffer,
        code: Buffer,
        code_src: &[u8],
        finish: &Fence,
    ) {
        let Some(cache) = self.fast.as_deref() else {
            return;
        };
        let hash = hash_bytes(code_src);
        let mut dropped = Vec::new();
        {
            let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            let g = &mut *guard;
            FastCache::push_data(
                &mut g.data,
                &mut g.data_bytes,
                job,
                finish.clone(),
                FAST_DATA_SLOTS,
                FAST_DATA_BUDGET,
                &mut dropped,
            );
            let code_handle = code.handle();
            g.last_code_handle = code_handle;
            if let Some(existing) = g.code.iter_mut().find(|e| e.handle == code_handle) {
                existing.finish = finish.clone();
            } else if code.size() <= FAST_CODE_BUDGET {
                let sz = code.size();
                let file_id = code.file_id();
                g.code.push(RetiredCode {
                    size: sz,
                    file_id,
                    handle: code_handle,
                    bo: code,
                    finish: finish.clone(),
                    program_id: None,
                    program_ids: Vec::new(),
                    hash,
                    source: code_src.to_vec(),
                });
                g.code_bytes += sz;
                if g.code.len() > FAST_CODE_SLOTS || g.code_bytes > FAST_CODE_BUDGET {
                    g.code.retain(|e| {
                        let keep = matches!(e.finish.status(), Status::Active | Status::Success);
                        if !keep {
                            g.code_bytes = g.code_bytes.saturating_sub(e.size);
                        }
                        keep
                    });
                    while g.code.len() > FAST_CODE_SLOTS || g.code_bytes > FAST_CODE_BUDGET {
                        let old = g.code.remove(0);
                        g.code_bytes = g.code_bytes.saturating_sub(old.size);
                        dropped.push(old.bo);
                    }
                }
            }
        }
        drop(dropped);
    }

    pub(super) fn acquire_tls_slot(
        &self,
        device: &Device,
        tls_bytes: u32,
    ) -> Option<(Buffer, u32)> {
        tls::Ring::acquire(&self.tls_ring, device, tls_bytes)
    }

    #[cfg(test)]
    pub(super) fn acquire_tls_slot_with(
        &self,
        device: &Device,
        tls_bytes: u32,
        allocate: impl FnOnce(u32) -> io::Result<Buffer>,
    ) -> Option<(Buffer, u32)> {
        tls::Ring::acquire_with(&self.tls_ring, device, tls_bytes, allocate)
    }

    /// Enable the multi-slot bucketed BO and heap cache (used by release GL contexts).
    pub fn with_fast_cache(mut self) -> Self {
        self.fast = Some(Arc::new(Mutex::new(FastCache::default())));
        self.shared_heaps = Some(Arc::new(Mutex::new(SharedHeaps::default())));
        self.pieces = Some(Arc::default());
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

/// Give the frame of a pass that clears its color image tile checksums, and
/// return them with their table. Without checksums, drop those that the images
/// had.
fn bind_checksums(
    device: &Device,
    dst: crate::ColorAttachment<'_>,
    offset: u32,
    clear: ClearColor,
    depth: Option<DepthStencil<'_>>,
    frame: &mut [u8],
) -> io::Result<Option<(Checksums, Buffer)>> {
    let format = dst.buffer.target_format();
    if super::crc_enabled()
        && depth.is_some()
        && let Some(checksums) = Checksums::new(dst, format, offset, clear)
    {
        let table = checksums.bind(device, frame)?;
        return Ok(Some((checksums, table)));
    }
    drop_checksums(std::iter::once(dst.buffer).chain(depth.map(|d| d.buffer)));
    Ok(None)
}

/// Write the frame descriptor of a single-sample pass, in the format of its
/// color target.
fn encode_frame(
    dst: crate::ColorAttachment<'_>,
    depth: Option<DepthStencil<'_>>,
    clear: ClearColor,
    a: Addresses,
    out: &mut [u8],
) -> io::Result<()> {
    let frame = Triangle {
        size: dst.size,
        stride: dst.stride,
        points: [[0.0; 2]; 3],
        color: [0; 4],
        clear,
    };
    let order = if dst.bgra {
        StoreOrder::Bgra
    } else {
        StoreOrder::Rgba
    };
    let mode = SampleMode::Single;
    let layout = dst.buffer.storage_layout();
    let format = dst.buffer.target_format();
    if let Some(d) = depth {
        let d = DepthInfo::from(d);
        d.frame_with_store_format(frame, order, mode, layout, format, a, out, true)?;
    } else {
        crate::triangle::raster::encode_color_frame_format(
            frame, order, mode, layout, format, a, out,
        )?;
    }
    if dst.buffer.is_unseen() {
        g31_bifrost::leave_out_colors(out).map_err(io::Error::other)?;
    }
    Ok(())
}

/// Encode one draw record of a single-sample pass. The complete encoder also
/// builds an RGBA8 frame, and so refuses the row pitch of a narrower target.
fn encode_record(
    draw: &Triangle,
    a: Addresses,
    features: u64,
    stages: triangle::Stages<'_, '_>,
    heap_bytes: u32,
) -> io::Result<[u8; GEOMETRY_BYTES]> {
    let mut record = [0; GEOMETRY_BYTES];
    let mode = SampleMode::Single;
    draw.encode_linked_geometry_into(&mut record, a, features, stages, mode, heap_bytes, false)
        .map_err(io::Error::other)?;
    Ok(record)
}

impl Device {
    /// Select this cache only for the returned view. Clones of the original
    /// device and clients of other render files do not inherit the policy.
    pub fn with_batch_pool(&self, pool: &BatchPool) -> Self {
        let mut view = self.clone();
        view.1.pool = Some(pool.clone());
        view
    }

    /// Submit `frames` (`1..=24`) homogeneous static `IndexedMesh` draws on one
    /// local FBO in a single `JS1 + JS0` pass. Frame 0 uses the FBD initial
    /// clear; frames `1..` insert an intervening full-screen `clear_shader()`
    /// clear triangle (Color + Depth/Stencil) with FPK enabled. All draws share
    /// ONE copy of the mesh inputs in the geometry BO and write their VS
    /// `(positions, varyings)` to disjoint GPU-only output regions.
    #[allow(clippy::too_many_arguments)]
    pub fn submit_indexed_coalesced(
        &self,
        mesh: &IndexedMesh,
        program: &Program,
        state: RasterState,
        dst: crate::ColorAttachment<'_>,
        offset: u64,
        depth: Option<DepthStencil<'_>>,
        frames: &[MeshFrame<'_>],
        fs_wait: Option<&Fence>,
    ) -> io::Result<Fence> {
        if frames.is_empty()
            || frames.len() > 24
            || dst.bgra
            || program.four_attributes().is_none()
            || program.fragment_config().tls_per_thread != 0
            || program.output_mask() != 1
            || program.needs_sampled_image()
            || program.may_discard()
            || program.fragment_reads_instance_id()
            || (program.reads_instance_id() && !program.hw_instance_id())
            || program.reads_primitive_id()
            || program.clip_distance_mask() != 0
            || program.writes_point_size()
            || program.interpolator_count() != 1
            || frames
                .iter()
                .any(|f| f.uniforms.len() != program.uniform_words())
        {
            return Err(invalid("invalid coalesced indexed mesh batch"));
        }
        if self.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        let offset = u32::try_from(offset).map_err(|_| invalid("packed color offset overflow"))?;
        dst.validate(self, offset)?;
        if let Some(d) = depth
            && (d.format != crate::DepthFormat::D24S8
                || d.buffer.file_id() != self.id()
                || d.buffer.is_heap()
                || d.buffer.handle() == dst.buffer.handle()
                || d.buffer.shares_image(dst.buffer)
                || !(0.0..=1.0).contains(&d.clear_depth)
                || !d.fits(dst.size)?)
        {
            return Err(invalid("invalid packed D24S8 attachment"));
        }
        let fixed_state = packed::fixed(state);
        fixed_state
            .validate_raster(dst.size, depth.is_some())
            .map_err(io::Error::other)?;
        let k = frames.len();
        let clear_prog = if k > 1 {
            Some(super::super::pass::clear_shader()?)
        } else {
            None
        };
        let n_draws = 2 * k - 1;
        let layout = mesh.layout();
        let staged = mesh.staged_ref();
        let headers_bytes = n_draws * GEOMETRY_BYTES;
        let inputs_off = headers_bytes.next_multiple_of(64);
        let outputs_off = (inputs_off + staged.len()).next_multiple_of(64);
        let per_out = layout.output_bytes();
        let geom_bytes = outputs_off
            .checked_add(
                per_out
                    .checked_mul(k)
                    .ok_or_else(|| invalid("mesh output overflow"))?,
            )
            .ok_or_else(|| invalid("mesh geometry overflow"))?;
        let geom_u32 = u32::try_from(geom_bytes).map_err(|_| invalid("mesh geometry overflow"))?;
        let upload_u32 = u32::try_from(inputs_off + staged.len())
            .map_err(|_| invalid("mesh upload overflow"))?;
        let frag_bytes = CLEAR_BYTES + 64 * usize::from(depth.is_some());
        let heap_bytes = if k == 1 {
            packed::heap_bytes(dst.size, std::iter::once((true, mesh.triangles())))?
        } else if k <= 8 {
            (32u32 << 20).min(triangle::MAX_HEAP_BYTES)
        } else {
            triangle::MAX_HEAP_BYTES
        };

        // Build or match combined code BO ([program.code(), clear_prog.code()]).
        let clear_code_off = program.code().len().next_multiple_of(64);
        let code_len = if let Some(cp) = clear_prog {
            clear_code_off + cp.code().len()
        } else {
            program.code().len()
        };
        if code_len > blends::LIMIT {
            return Err(invalid("coalesced code exceeds executable limit"));
        }
        let code_id = if clear_prog.is_some() {
            program.id() | (1u64 << 63)
        } else {
            program.id()
        };
        let fast = self.1.pool.as_ref().and_then(|p| p.fast.as_ref());
        let mut geometry =
            match fast.and_then(|f| FastCache::take_data(f, self, geom_u32, geom_u32)) {
                Some(bo) => bo,
                None => self.allocate(geom_u32, MemoryKind::Data)?,
            };
        let fragment = match fast
            .and_then(|f| FastCache::take_data(f, self, frag_bytes as u32, frag_bytes as u32))
        {
            Some(bo) => bo,
            None => self.allocate(frag_bytes as u32, MemoryKind::Data)?,
        };
        let (code, code_hit) = match fast
            .and_then(|f| FastCache::take_code_by_id(f, self, code_len as u32, code_id))
        {
            Some((bo, exact)) => (bo, exact),
            None => (self.allocate(code_len as u32, MemoryKind::Code)?, false),
        };
        let shared_heaps = self.1.pool.as_ref().and_then(|p| p.shared_heaps.as_deref());
        let heap = match fast.and_then(|f| FastCache::take_heap(f, shared_heaps, self, heap_bytes))
        {
            Some(bo) => bo,
            None => self.allocate(heap_bytes, MemoryKind::TilerHeap)?,
        };
        if !code_hit {
            if let Some(cp) = clear_prog {
                let mut combined = vec![0u8; code_len];
                combined[..program.code().len()].copy_from_slice(program.code());
                combined[clear_code_off..clear_code_off + cp.code().len()]
                    .copy_from_slice(cp.code());
                code.write(0, &combined)?;
            } else {
                code.write(0, program.code())?;
            }
        }

        let target_va = dst
            .buffer
            .gpu_va()
            .checked_add(u64::from(offset))
            .ok_or_else(|| invalid("output address overflow"))?;
        let geom_va = geometry.gpu_va();
        let frag_va = fragment.gpu_va();
        let code_va = code.gpu_va();
        let heap_va = heap.gpu_va();
        let inputs_va = geom_va + inputs_off as u64;
        let features = self.info().tiler_features;
        let initial_clear = frames[0].clear.color;
        let (first_xy, first_z) = mesh.first_points();
        let first_extra = mesh.first_extra();
        let mesh_state = RasterState {
            position_z: Some(first_z),
            ..fixed_state
        };
        let mesh_fpk = if self.1.forward_pixels {
            g31_bifrost::raster::ForwardPixels::for_state(&mesh_state, false)
        } else {
            g31_bifrost::raster::ForwardPixels::Disabled
        };
        let mesh_links = g31_bifrost::blend::Links::default();

        let mut records: Vec<[u8; GEOMETRY_BYTES]> = Vec::with_capacity(n_draws);
        let mut vs_buf = [0u32; 64];
        let mut fs_buf = [0u32; 64];

        for (idx, frame) in frames.iter().enumerate() {
            if idx > 0 {
                let cp = clear_prog.unwrap();
                let clear_rec_idx = 2 * idx - 1;
                let draw_gpu = geom_va + (clear_rec_idx * GEOMETRY_BYTES) as u64;
                let clear_state = frame.clear.state(depth.is_some())?;
                let clear_rgba = frame.clear.color.to_floats();
                let vs_len = cp
                    .push_into(ShaderStage::Vertex, dst.size, &clear_rgba, &mut vs_buf)
                    .map_err(io::Error::other)?;
                let fs_len = cp
                    .push_into(ShaderStage::Fragment, dst.size, &clear_rgba, &mut fs_buf)
                    .map_err(io::Error::other)?;
                let clear_tri = Triangle {
                    size: dst.size,
                    stride: dst.stride,
                    points: [[-1.0, -1.0], [3.5, -1.0], [-1.0, 3.5]],
                    color: [0; 4],
                    clear: initial_clear,
                };
                let mut inst = encode_record(
                    &clear_tri,
                    Addresses {
                        geometry: draw_gpu,
                        fragment: frag_va,
                        code: code_va + clear_code_off as u64,
                        heap: heap_va,
                        target: target_va,
                    },
                    features,
                    triangle::Stages {
                        code: cp.code(),
                        fragment_entry: cp.fragment_entry(),
                        vertex_push: &vs_buf[..vs_len],
                        fragment_push: &fs_buf[..fs_len],
                        varying: false,
                    },
                    heap_bytes,
                )?;
                clear_state
                    .apply_linked_target_format(
                        &mut inst,
                        dst.size,
                        depth.is_some(),
                        &mesh_links,
                        dst.buffer.target_format(),
                    )
                    .map_err(io::Error::other)?;
                if self.1.forward_pixels {
                    if clear_state.stencil.is_none()
                        && clear_state.color_mask == 15
                        && clear_state.scissor.is_none()
                    {
                        // Match Bifrost v7 early-Z clear semantics: Early-Z runs
                        // before the FPK queue so later draws see the cleared Z
                        // while obsolete clear color shading is killed by FPK.
                        let p = u32::from_le_bytes(
                            inst[triangle::FS + 16..triangle::FS + 20]
                                .try_into()
                                .unwrap(),
                        );
                        let weak_early = (1 << 19) | (1 << 20) | (2 << 21) | (2 << 23);
                        inst[triangle::FS + 16..triangle::FS + 20]
                            .copy_from_slice(&((p & !(0x3f << 19)) | weak_early).to_le_bytes());
                    } else {
                        g31_bifrost::raster::ForwardPixels::for_state(&clear_state, true)
                            .apply_shader_target_format(
                                &clear_state,
                                &mut inst,
                                false,
                                dst.buffer.target_format(),
                            )
                            .map_err(io::Error::other)?;
                    }
                }
                // Set Overdraw alpha0/alpha1 on opaque clear draws.
                let ms = u32::from_le_bytes(
                    inst[triangle::FS + 32..triangle::FS + 36]
                        .try_into()
                        .unwrap(),
                );
                inst[triangle::FS + 32..triangle::FS + 36]
                    .copy_from_slice(&(ms | (3 << 22)).to_le_bytes());
                cp.fragment_config().apply(&mut inst);
                records.push(inst);
            }

            let mesh_rec_idx = 2 * idx;
            let draw_gpu = geom_va + (mesh_rec_idx * GEOMETRY_BYTES) as u64;
            let out_gpu = geom_va + (outputs_off + idx * per_out) as u64;
            let vs_len = program
                .push_into_for_instance(
                    ShaderStage::Vertex,
                    dst.size,
                    frame.uniforms,
                    0,
                    &mut vs_buf,
                )
                .map_err(io::Error::other)?;
            let fs_len = program
                .push_into(ShaderStage::Fragment, dst.size, frame.uniforms, &mut fs_buf)
                .map_err(io::Error::other)?;
            program.fragment_config().patch_fs_push(
                &mut fs_buf[..fs_len],
                dst.size[1],
                mesh_state.flip_y,
            );
            let mesh_tri = Triangle {
                size: dst.size,
                stride: dst.stride,
                points: first_xy,
                color: [0; 4],
                clear: initial_clear,
            };
            let mut inst = encode_record(
                &mesh_tri,
                Addresses {
                    geometry: draw_gpu,
                    fragment: frag_va,
                    code: code_va,
                    heap: heap_va,
                    target: target_va,
                },
                features,
                triangle::Stages {
                    code: program.code(),
                    fragment_entry: program.fragment_entry(),
                    vertex_push: &vs_buf[..vs_len],
                    fragment_push: &fs_buf[..fs_len],
                    varying: true,
                },
                heap_bytes,
            )?;
            mesh_state
                .apply_linked_target_format(
                    &mut inst,
                    dst.size,
                    depth.is_some(),
                    &mesh_links,
                    dst.buffer.target_format(),
                )
                .map_err(io::Error::other)?;
            triangle::bind_four_inputs(&mut inst, draw_gpu, first_extra)
                .map_err(io::Error::other)?;
            layout.bind_split_fast(&mut inst, draw_gpu, inputs_va, out_gpu);
            // Match Bifrost v7 64-vertex task split on the vertex job (6 << 26).
            inst[40..44].copy_from_slice(&(6u32 << 26).to_le_bytes());
            mesh_fpk
                .apply_shader_target_format(
                    &mesh_state,
                    &mut inst,
                    false,
                    dst.buffer.target_format(),
                )
                .map_err(io::Error::other)?;
            if fixed_state.blend == g31_bifrost::raster::BlendMode::Replace
                && !fixed_state.alpha_to_coverage
            {
                let ms = u32::from_le_bytes(
                    inst[triangle::FS + 32..triangle::FS + 36]
                        .try_into()
                        .unwrap(),
                );
                inst[triangle::FS + 32..triangle::FS + 36]
                    .copy_from_slice(&(ms | (3 << 22)).to_le_bytes());
            }
            program.fragment_config().apply(&mut inst);
            records.push(inst);
        }

        triangle::chain_draws(geom_va, &mut records).map_err(io::Error::other)?;
        geometry.initialize_data(upload_u32, |dst_slice| {
            let flat = records.as_flattened();
            dst_slice[..flat.len()].copy_from_slice(flat);
            dst_slice[inputs_off..inputs_off + staged.len()].copy_from_slice(staged);
        })?;

        let addrs = Addresses {
            geometry: geom_va,
            fragment: frag_va,
            code: code_va,
            heap: heap_va,
            target: target_va,
        };
        let mut frag = [0u8; g31_bifrost::MAX_CLEAR_BYTES];
        encode_frame(dst, depth, initial_clear, addrs, &mut frag[..frag_bytes])?;
        let frame = &mut frag[..frag_bytes];
        let crc = bind_checksums(self, dst, offset, initial_clear, depth, frame)?;
        fragment.write(0, &frag[..frag_bytes])?;

        let mut vt_handles = [geometry.handle(), code.handle(), heap.handle()];
        vt_handles.sort_unstable();
        let mut vt_len = 1usize;
        for idx in 1..3 {
            if vt_handles[idx] != vt_handles[vt_len - 1] {
                vt_handles[vt_len] = vt_handles[idx];
                vt_len += 1;
            }
        }
        let mut fs_buffers = Vec::with_capacity(7);
        fs_buffers.push(geometry.clone());
        fs_buffers.push(fragment.clone());
        fs_buffers.push(code.clone());
        fs_buffers.push(heap.clone());
        fs_buffers.push(dst.buffer.clone());
        if let Some(d) = depth {
            fs_buffers.push(d.buffer.clone());
        }
        if let Some((_, table)) = &crc {
            fs_buffers.push(table.clone());
        }
        fs_buffers.sort_unstable_by_key(Buffer::handle);
        fs_buffers.dedup_by_key(|b| b.handle());
        let mut fs_handles = [0u32; 8];
        let fs_len_h = fs_buffers.len();
        for (h, bo) in fs_handles.iter_mut().zip(&fs_buffers) {
            *h = bo.handle();
        }
        let finish = self.submit_graphics_pair(
            geom_va,
            &vt_handles[..vt_len],
            frag_va,
            &fs_handles[..fs_len_h],
            fs_buffers,
            SampleReads::default(),
            fs_wait,
        )?;
        if let Some((checksums, _)) = &crc {
            checksums.submitted(&finish);
        }
        if let Some(fast) = fast {
            FastCache::insert(
                fast,
                self.1.pool.as_ref().and_then(|p| p.shared_heaps.as_deref()),
                [geometry, fragment],
                code,
                heap,
                Vec::new(),
                Some(code_id),
                Vec::new(),
                0,
                &finish,
            );
        }
        Ok(finish)
    }

    /// Release fast path for clear-separated 2D textured quad passes (`Inputs::Quad`).
    /// Packs each multi-triangle quad draw into a single hardware `VS + Tiler` job
    /// (`Layout::new(n * 3, 1)`) and emits each intervening full-screen clear as a
    /// single fullscreen triangle with Bifrost v7 Weak-Early FPK + Overdraw flags.
    #[allow(clippy::too_many_arguments)]
    pub fn try_submit_packed_clear_batch<'a>(
        &self,
        dst: crate::ColorAttachment<'_>,
        offset: u64,
        initial: ClearColor,
        ops: &[PackedClearOp<'a>],
        depth: Option<DepthStencil<'_>>,
        fs_wait: Option<&Fence>,
    ) -> io::Result<Option<Fence>> {
        if super::strict_audit()
            || dst.bgra
            || ops.is_empty()
            || ops.len() > input::MAX_BATCH_DRAWS
            || self.1.trace.is_some()
        {
            return Ok(None);
        }
        let offset = u32::try_from(offset).map_err(|_| invalid("packed clear offset overflow"))?;
        dst.validate(self, offset)?;
        if let Some(d) = depth
            && (d.format != crate::DepthFormat::D24S8
                || d.buffer.file_id() != self.id()
                || d.buffer.is_heap()
                || d.buffer.handle() == dst.buffer.handle()
                || d.buffer.shares_image(dst.buffer)
                || !(0.0..=1.0).contains(&d.clear_depth)
                || !d.fits(dst.size)?)
        {
            return Err(invalid("invalid packed clear D24S8 attachment"));
        }

        // Collect unique programs (user programs borrowed for 'a + static clear shader).
        let mut prog_list: Vec<(*const Program, &'a [u8], u64, u64)> = Vec::new();
        let mut code_end = 0usize;
        let mut register_prog = |p: &'a Program| -> io::Result<u64> {
            let ptr = std::ptr::from_ref(p);
            if let Some(&(_, _, off, _)) = prog_list.iter().find(|(old, _, _, _)| *old == ptr) {
                return Ok(off);
            }
            super::super::interface::validate(p)?;
            let off = code_end.next_multiple_of(64);
            let next = off
                .checked_add(p.code().len())
                .ok_or_else(|| invalid("packed clear code overflow"))?;
            if next > blends::LIMIT {
                return Err(invalid("packed clear code exceeds executable limit"));
            }
            code_end = next;
            prog_list.push((ptr, p.code(), off as u64, p.id()));
            Ok(off as u64)
        };

        let mut has_clear = false;
        let mut total_tris = 0usize;
        let headers_bytes = ops.len() * GEOMETRY_BYTES;
        let mut arena_cursor = headers_bytes;
        let mut op_layouts: Vec<Option<(triangle::list::Layout, usize, u64)>> =
            Vec::with_capacity(ops.len());
        let mut textures: Vec<&Buffer> = Vec::new();
        let mut sampled_planes: Vec<&Buffer> = Vec::new();
        type PairDesc = ((u64, u64), [[u8; g31_bifrost::texture::TEXTURE_BYTES]; 2]);
        let mut pair_cache: Vec<PairDesc> = Vec::new();
        let tex_features = self.info().texture_features;

        for op in ops {
            match op {
                PackedClearOp::Quad {
                    program,
                    uniforms,
                    texture,
                    state,
                    points,
                    uv,
                } => {
                    let n = points.len();
                    if !(2..=MAX_PACKED_TRIANGLES).contains(&n)
                        || uv.len() != n
                        || uniforms.len() != program.uniform_words()
                        || program.fragment_config().tls_per_thread != 0
                        || program.position_components() != 2
                        || program.uv_attribute().is_none()
                        || program.color_attribute().is_some()
                        || program.interpolator_count() != 1
                        || !program.needs_sampled_image()
                        || program.buffer_sampler()
                        || program.output_mask() != 1
                        || program.dual_source()
                        || program.vertex_only()
                        || program.polygon_input()
                        || program.writes_point_size()
                        || program.reads_point_coord()
                        || program.clip_distance_mask() != 0
                        || (program.flat_mask() != 0 && !program.is_general())
                        || program.may_discard()
                        || program.restores_depth()
                        || program.writes_depth()
                        || program.reads_tile()
                        || program.fragment_reads_instance_id()
                        || (program.reads_instance_id() && !program.hw_instance_id())
                        || program.reads_primitive_id()
                        || program.flat_integer_attribute().is_some()
                        || program.draw_slots() != [None; 3]
                        || !super::super::raster::pair::matches(program, texture.second.is_some())
                        || texture.attachment_load
                        || texture.info.texels().is_some()
                        || texture.info.plane().is_some_and(|p| p.depth_pair)
                        || state.primitive != crate::Primitive::Triangles
                        || state.position_w.is_some()
                        || state.flat_integer.is_some()
                        || state.texel_extent.is_some()
                        || state.programmable_point_size
                        || blends::single(state)[0].is_some_and(|c| c.needs_shader())
                        || !points.iter().flatten().flatten().all(|v| v.is_finite())
                        || !uv.iter().flatten().flatten().all(|v| v.is_finite())
                    {
                        return Ok(None);
                    }
                    texture.validate(self)?;
                    state
                        .validate_raster(dst.size, depth.is_some())
                        .map_err(io::Error::other)?;
                    let code_off = register_prog(program)?;
                    let layout = triangle::list::Layout::new(n * 3, 1).map_err(io::Error::other)?;
                    let arena_off = arena_cursor;
                    arena_cursor = arena_cursor
                        .checked_add(layout.bytes())
                        .ok_or_else(|| invalid("packed clear geometry overflow"))?;
                    total_tris += n;
                    op_layouts.push(Some((layout, arena_off, code_off)));

                    for view in texture.views() {
                        for bo in std::iter::once(&view.buffer).chain(view.source.iter()) {
                            if !textures.iter().any(|old| old.handle() == bo.handle()) {
                                textures.push(bo);
                            }
                        }
                        // The write lease of the pass covers its own images.
                        if let Some(plane) = view.sampled_plane()
                            && !sampled_planes
                                .iter()
                                .copied()
                                .chain([dst.buffer])
                                .chain(depth.map(|z| z.buffer))
                                .any(|old| old.shares_image(plane))
                        {
                            sampled_planes.push(plane);
                        }
                    }
                    if let Some(second) = &texture.second {
                        let key = (texture.info.mapping.gpu_va, second.info.mapping.gpu_va);
                        if !pair_cache.iter().any(|(k, _)| *k == key) {
                            let views = super::super::raster::pair::descriptors(
                                texture.info,
                                second.info,
                                tex_features,
                            )?;
                            pair_cache.push((key, views));
                        }
                    }
                }
                PackedClearOp::Clear(c) => {
                    if c.scissor.is_some() || c.color_mask != 15 {
                        return Ok(None);
                    }
                    c.state(depth.is_some())?;
                    has_clear = true;
                    total_tris += 1;
                    op_layouts.push(None);
                }
            }
        }

        let clear_prog = if has_clear {
            Some(super::super::pass::clear_shader()?)
        } else {
            None
        };
        let clear_code_off = if let Some(cp) = clear_prog {
            register_prog(cp)?
        } else {
            0
        };

        let mut code_id: u64 = 0xcbf2_9ce4_8422_2325;
        for &(_, _, _, pid) in &prog_list {
            code_id ^= pid;
            code_id = code_id.wrapping_mul(0x0000_0100_0000_01b3);
        }
        code_id = (code_id & !(3u64 << 62)) | (1u64 << 62);

        let geom_u32 =
            u32::try_from(arena_cursor).map_err(|_| invalid("packed clear geometry overflow"))?;
        let frag_bytes = CLEAR_BYTES + 64 * usize::from(depth.is_some());
        let Ok(heap_bytes) = packed::heap_bytes(dst.size, std::iter::once((true, total_tris)))
        else {
            return Ok(None);
        };

        let fast = self.1.pool.as_ref().and_then(|p| p.fast.as_ref());
        let mut geometry =
            match fast.and_then(|f| FastCache::take_data(f, self, geom_u32, geom_u32)) {
                Some(bo) => bo,
                None => self.allocate(geom_u32, MemoryKind::Data)?,
            };
        let fragment = match fast
            .and_then(|f| FastCache::take_data(f, self, frag_bytes as u32, frag_bytes as u32))
        {
            Some(bo) => bo,
            None => self.allocate(frag_bytes as u32, MemoryKind::Data)?,
        };
        let (code, code_hit) = match fast
            .and_then(|f| FastCache::take_code_by_id(f, self, code_end as u32, code_id))
        {
            Some((bo, exact)) => (bo, exact),
            None => (self.allocate(code_end as u32, MemoryKind::Code)?, false),
        };
        let shared_heaps = self.1.pool.as_ref().and_then(|p| p.shared_heaps.as_deref());
        let heap = match fast.and_then(|f| FastCache::take_heap(f, shared_heaps, self, heap_bytes))
        {
            Some(bo) => bo,
            None => self.allocate(heap_bytes, MemoryKind::TilerHeap)?,
        };
        if !code_hit {
            let mut combined = vec![0u8; code_end];
            for &(_, bytes, off, _) in &prog_list {
                let off = off as usize;
                combined[off..off + bytes.len()].copy_from_slice(bytes);
            }
            code.write(0, &combined)?;
        }

        let target_va = dst
            .buffer
            .gpu_va()
            .checked_add(u64::from(offset))
            .ok_or_else(|| invalid("output address overflow"))?;
        let geom_va = geometry.gpu_va();
        let frag_va = fragment.gpu_va();
        let code_va = code.gpu_va();
        let heap_va = heap.gpu_va();
        let features = self.info().tiler_features;
        let empty_links = g31_bifrost::blend::Links::default();

        let mut records: Vec<[u8; GEOMETRY_BYTES]> = Vec::with_capacity(ops.len());
        let mut vs_buf = [0u32; 64];
        let mut fs_buf = [0u32; 64];
        let rebase_ptr =
            |buf: &mut [u8; GEOMETRY_BYTES], at: usize, delta: u64, skip_zero: bool| {
                let v = u64::from_le_bytes(buf[at..at + 8].try_into().unwrap());
                if !skip_zero || v != 0 {
                    buf[at..at + 8].copy_from_slice(&v.wrapping_add(delta).to_le_bytes());
                }
            };
        let write_push = |buf: &mut [u8; GEOMETRY_BYTES], at: usize, words: &[u32]| {
            for (k, &w) in words.iter().enumerate() {
                buf[at + k * 4..at + k * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
        };
        type QuadTplKey = (*const Program, RasterState, u64, u64, usize);
        let mut quad_tpl: Option<(QuadTplKey, u64, [u8; GEOMETRY_BYTES])> = None;
        let mut clear_tpl: Option<(RasterState, u64, [u8; GEOMETRY_BYTES])> = None;

        for (i, (op, meta)) in ops.iter().zip(&op_layouts).enumerate() {
            let draw_gpu = geom_va + (i * GEOMETRY_BYTES) as u64;
            match (op, *meta) {
                (
                    PackedClearOp::Quad {
                        program,
                        uniforms,
                        texture,
                        state,
                        points,
                        uv,
                    },
                    Some((layout, arena_off, code_off)),
                ) => {
                    let vs_len = program
                        .push_into_for_instance(
                            ShaderStage::Vertex,
                            dst.size,
                            uniforms,
                            0,
                            &mut vs_buf,
                        )
                        .map_err(io::Error::other)?;
                    let fs_len = program
                        .push_into(ShaderStage::Fragment, dst.size, uniforms, &mut fs_buf)
                        .map_err(io::Error::other)?;
                    state.patch_vs_push(&mut vs_buf[..vs_len], dst.size);
                    program.fragment_config().patch_fs_push(
                        &mut fs_buf[..fs_len],
                        dst.size[1],
                        state.flip_y,
                    );
                    let key: QuadTplKey = (
                        std::ptr::from_ref(*program),
                        *state,
                        texture.info.mapping.gpu_va,
                        texture
                            .second
                            .as_deref()
                            .map_or(0, |s| s.info.mapping.gpu_va),
                        points.len(),
                    );
                    if let Some((tpl_key, tpl_gpu, tpl_rec)) = &quad_tpl
                        && *tpl_key == key
                    {
                        let mut rec = *tpl_rec;
                        let delta = draw_gpu.wrapping_sub(*tpl_gpu);
                        for at in [
                            24,
                            112,
                            120,
                            128,
                            136,
                            144,
                            152,
                            176,
                            264,
                            376,
                            416,
                            432,
                            triangle::CONTEXT + 24,
                        ] {
                            rebase_ptr(&mut rec, at, delta, false);
                        }
                        for at in [368, 400, 408] {
                            rebase_ptr(&mut rec, at, delta, true);
                        }
                        if texture.second.is_some() {
                            rebase_ptr(&mut rec, 352, delta, false);
                            rebase_ptr(&mut rec, 360, delta, false);
                        }
                        layout.bind_fast(&mut rec, draw_gpu, geom_va + arena_off as u64);
                        write_push(&mut rec, triangle::VS_PUSH, &vs_buf[..vs_len]);
                        if fs_len != 0 {
                            write_push(&mut rec, triangle::FS_PUSH, &fs_buf[..fs_len]);
                        }
                        records.push(rec);
                        continue;
                    }
                    let tri = Triangle {
                        size: dst.size,
                        stride: dst.stride,
                        points: points[0],
                        color: [0; 4],
                        clear: initial,
                    };
                    let mut inst = encode_record(
                        &tri,
                        Addresses {
                            geometry: draw_gpu,
                            fragment: frag_va,
                            code: code_va + code_off,
                            heap: heap_va,
                            target: target_va,
                        },
                        features,
                        triangle::Stages {
                            code: program.code(),
                            fragment_entry: program.fragment_entry(),
                            vertex_push: &vs_buf[..vs_len],
                            fragment_push: &fs_buf[..fs_len],
                            varying: true,
                        },
                        heap_bytes,
                    )?;
                    let draw_state = RasterState {
                        uv: Some(uv[0]),
                        colors: None,
                        position_z: None,
                        primitive_id: 0,
                        instance_id: 0,
                        ..*state
                    };
                    draw_state
                        .apply_linked_target_format(
                            &mut inst,
                            dst.size,
                            depth.is_some(),
                            &empty_links,
                            dst.buffer.target_format(),
                        )
                        .map_err(io::Error::other)?;
                    if let Some(second) = &texture.second {
                        let key = (texture.info.mapping.gpu_va, second.info.mapping.gpu_va);
                        let (_, views) = pair_cache
                            .iter()
                            .find(|(k, _)| *k == key)
                            .ok_or_else(|| invalid("missing dual texture descriptors"))?;
                        g31_bifrost::texture::pair::bind(&mut inst, draw_gpu, views)
                            .map_err(io::Error::other)?;
                    } else {
                        let tex_va = texture.info.mapping.gpu_va;
                        let sampler_va = tex_va
                            .checked_add(32)
                            .ok_or_else(|| invalid("sampler pointer overflow"))?;
                        inst[352..360].copy_from_slice(&tex_va.to_le_bytes());
                        inst[360..368].copy_from_slice(&sampler_va.to_le_bytes());
                        inst[520..524].copy_from_slice(&0x10001u32.to_le_bytes());
                    }
                    layout.bind_fast(&mut inst, draw_gpu, geom_va + arena_off as u64);
                    inst[40..44].copy_from_slice(&(6u32 << 26).to_le_bytes());
                    if self.1.forward_pixels {
                        let fpk = g31_bifrost::raster::ForwardPixels::for_state(&draw_state, false);
                        fpk.apply_shader_target_format(
                            &draw_state,
                            &mut inst,
                            super::quad_helpers(program),
                            dst.buffer.target_format(),
                        )
                        .map_err(io::Error::other)?;
                        if fpk != g31_bifrost::raster::ForwardPixels::Disabled {
                            if matches!(
                                fpk,
                                g31_bifrost::raster::ForwardPixels::Replace
                                    | g31_bifrost::raster::ForwardPixels::BeKilled
                            ) && draw_state.depth.is_none()
                                && draw_state.stencil.is_none()
                            {
                                let p = u32::from_le_bytes(
                                    inst[triangle::FS + 16..triangle::FS + 20]
                                        .try_into()
                                        .unwrap(),
                                );
                                let weak = (p & !(0xf << 21)) | (2 << 21) | (2 << 23);
                                inst[triangle::FS + 16..triangle::FS + 20]
                                    .copy_from_slice(&weak.to_le_bytes());
                            }
                            if matches!(
                                draw_state.blend,
                                g31_bifrost::raster::BlendMode::Replace
                                    | g31_bifrost::raster::BlendMode::SrcAlpha
                            ) && !draw_state.alpha_to_coverage
                            {
                                let ms = u32::from_le_bytes(
                                    inst[triangle::FS + 32..triangle::FS + 36]
                                        .try_into()
                                        .unwrap(),
                                );
                                inst[triangle::FS + 32..triangle::FS + 36]
                                    .copy_from_slice(&(ms | (3 << 22)).to_le_bytes());
                            }
                        }
                    } else if super::quad_helpers(program) {
                        g31_bifrost::raster::ForwardPixels::Disabled
                            .apply_shader(&draw_state, &mut inst, true)
                            .map_err(io::Error::other)?;
                    }
                    program.fragment_config().apply(&mut inst);
                    if quad_tpl.is_none() {
                        quad_tpl = Some((key, draw_gpu, inst));
                    }
                    records.push(inst);
                }
                (PackedClearOp::Clear(c), None) => {
                    let cp = clear_prog.ok_or_else(|| invalid("missing clear shader"))?;
                    let clear_state = c.state(depth.is_some())?;
                    let clear_rgba = c.color.to_floats();
                    let vs_len = cp
                        .push_into(ShaderStage::Vertex, dst.size, &clear_rgba, &mut vs_buf)
                        .map_err(io::Error::other)?;
                    let fs_len = cp
                        .push_into(ShaderStage::Fragment, dst.size, &clear_rgba, &mut fs_buf)
                        .map_err(io::Error::other)?;
                    clear_state.patch_vs_push(&mut vs_buf[..vs_len], dst.size);
                    if let Some((tpl_state, tpl_gpu, tpl_rec)) = &clear_tpl
                        && *tpl_state == clear_state
                    {
                        let mut rec = *tpl_rec;
                        let delta = draw_gpu.wrapping_sub(*tpl_gpu);
                        for at in [
                            24,
                            112,
                            120,
                            128,
                            136,
                            144,
                            152,
                            176,
                            264,
                            336,
                            376,
                            416,
                            432,
                            triangle::CONTEXT + 24,
                        ] {
                            rebase_ptr(&mut rec, at, delta, false);
                        }
                        rebase_ptr(&mut rec, 368, delta, true);
                        for at in [768, 800] {
                            let v = u64::from_le_bytes(rec[at..at + 8].try_into().unwrap());
                            rec[at..at + 8].copy_from_slice(
                                &((v & !1).wrapping_add(delta) | (v & 1)).to_le_bytes(),
                            );
                        }
                        write_push(&mut rec, triangle::VS_PUSH, &vs_buf[..vs_len]);
                        if fs_len != 0 {
                            write_push(&mut rec, triangle::FS_PUSH, &fs_buf[..fs_len]);
                        }
                        records.push(rec);
                        continue;
                    }
                    let clear_tri = Triangle {
                        size: dst.size,
                        stride: dst.stride,
                        points: [[-1.0, -1.0], [3.5, -1.0], [-1.0, 3.5]],
                        color: [0; 4],
                        clear: initial,
                    };
                    let mut inst = encode_record(
                        &clear_tri,
                        Addresses {
                            geometry: draw_gpu,
                            fragment: frag_va,
                            code: code_va + clear_code_off,
                            heap: heap_va,
                            target: target_va,
                        },
                        features,
                        triangle::Stages {
                            code: cp.code(),
                            fragment_entry: cp.fragment_entry(),
                            vertex_push: &vs_buf[..vs_len],
                            fragment_push: &fs_buf[..fs_len],
                            varying: false,
                        },
                        heap_bytes,
                    )?;
                    clear_state
                        .apply_linked_target_format(
                            &mut inst,
                            dst.size,
                            depth.is_some(),
                            &empty_links,
                            dst.buffer.target_format(),
                        )
                        .map_err(io::Error::other)?;
                    if self.1.forward_pixels {
                        if clear_state.stencil.is_none()
                            && clear_state.color_mask == 15
                            && clear_state.scissor.is_none()
                        {
                            let p = u32::from_le_bytes(
                                inst[triangle::FS + 16..triangle::FS + 20]
                                    .try_into()
                                    .unwrap(),
                            );
                            let weak_early = (1 << 19) | (1 << 20) | (2 << 21) | (2 << 23);
                            inst[triangle::FS + 16..triangle::FS + 20]
                                .copy_from_slice(&((p & !(0x3f << 19)) | weak_early).to_le_bytes());
                        } else {
                            g31_bifrost::raster::ForwardPixels::for_state(&clear_state, true)
                                .apply_shader_target_format(
                                    &clear_state,
                                    &mut inst,
                                    false,
                                    dst.buffer.target_format(),
                                )
                                .map_err(io::Error::other)?;
                        }
                    }
                    let ms = u32::from_le_bytes(
                        inst[triangle::FS + 32..triangle::FS + 36]
                            .try_into()
                            .unwrap(),
                    );
                    inst[triangle::FS + 32..triangle::FS + 36]
                        .copy_from_slice(&(ms | (3 << 22)).to_le_bytes());
                    cp.fragment_config().apply(&mut inst);
                    if clear_tpl.is_none() {
                        clear_tpl = Some((clear_state, draw_gpu, inst));
                    }
                    records.push(inst);
                }
                _ => return Err(invalid("mismatched packed clear layout")),
            }
        }

        triangle::chain_draws(geom_va, &mut records).map_err(io::Error::other)?;
        geometry.initialize_data(geom_u32, |dst_slice| {
            let flat = records.as_flattened();
            dst_slice[..flat.len()].copy_from_slice(flat);
            let mut scratch = Vec::new();
            for (op, meta) in ops.iter().zip(&op_layouts) {
                if let (PackedClearOp::Quad { points, uv, .. }, Some((layout, arena_off, _))) =
                    (op, *meta)
                {
                    let input_bytes = points.len() * 3 * layout.stride();
                    if input_bytes == 96 {
                        let mut buf = [0u8; 96];
                        for (ti, (pts, uvs)) in points.iter().zip(uv.iter()).enumerate() {
                            for j in 0..3 {
                                let at = (ti * 3 + j) * 16;
                                buf[at..at + 4].copy_from_slice(&pts[j][0].to_bits().to_le_bytes());
                                buf[at + 4..at + 8]
                                    .copy_from_slice(&pts[j][1].to_bits().to_le_bytes());
                                buf[at + 8..at + 12]
                                    .copy_from_slice(&uvs[j][0].to_bits().to_le_bytes());
                                buf[at + 12..at + 16]
                                    .copy_from_slice(&uvs[j][1].to_bits().to_le_bytes());
                            }
                        }
                        dst_slice[arena_off..arena_off + 96].copy_from_slice(&buf);
                    } else {
                        scratch.resize(input_bytes, 0);
                        for (ti, (pts, uvs)) in points.iter().zip(uv.iter()).enumerate() {
                            for j in 0..3 {
                                let at = (ti * 3 + j) * 16;
                                scratch[at..at + 4]
                                    .copy_from_slice(&pts[j][0].to_bits().to_le_bytes());
                                scratch[at + 4..at + 8]
                                    .copy_from_slice(&pts[j][1].to_bits().to_le_bytes());
                                scratch[at + 8..at + 12]
                                    .copy_from_slice(&uvs[j][0].to_bits().to_le_bytes());
                                scratch[at + 12..at + 16]
                                    .copy_from_slice(&uvs[j][1].to_bits().to_le_bytes());
                            }
                        }
                        dst_slice[arena_off..arena_off + input_bytes].copy_from_slice(&scratch);
                    }
                }
            }
        })?;

        let addrs = Addresses {
            geometry: geom_va,
            fragment: frag_va,
            code: code_va,
            heap: heap_va,
            target: target_va,
        };
        let mut frag = [0u8; g31_bifrost::MAX_CLEAR_BYTES];
        encode_frame(dst, depth, initial, addrs, &mut frag[..frag_bytes])?;
        drop_checksums(std::iter::once(dst.buffer).chain(depth.map(|d| d.buffer)));
        fragment.write(0, &frag[..frag_bytes])?;

        let samples = self.sample_reads(&sampled_planes, &[], &[])?;
        let mut vt_handles = [geometry.handle(), code.handle(), heap.handle()];
        vt_handles.sort_unstable();
        let mut vt_len = 1usize;
        for idx in 1..3 {
            if vt_handles[idx] != vt_handles[vt_len - 1] {
                vt_handles[vt_len] = vt_handles[idx];
                vt_len += 1;
            }
        }
        let mut fs_buffers: Vec<Buffer> = Vec::with_capacity(7 + textures.len());
        fs_buffers.push(geometry.clone());
        fs_buffers.push(fragment.clone());
        fs_buffers.push(code.clone());
        fs_buffers.push(heap.clone());
        fs_buffers.push(dst.buffer.clone());
        if let Some(d) = depth {
            fs_buffers.push(d.buffer.clone());
        }
        for &t in &textures {
            fs_buffers.push(t.clone());
        }
        fs_buffers.sort_unstable_by_key(Buffer::handle);
        fs_buffers.dedup_by_key(|b| b.handle());
        let mut fs_stack = [0u32; 16];
        let fs_vec;
        let fs_handles: &[u32] = if fs_buffers.len() <= fs_stack.len() {
            for (slot, bo) in fs_stack.iter_mut().zip(&fs_buffers) {
                *slot = bo.handle();
            }
            &fs_stack[..fs_buffers.len()]
        } else {
            fs_vec = fs_buffers.iter().map(Buffer::handle).collect::<Vec<_>>();
            &fs_vec
        };
        let finish = self.submit_graphics_pair(
            geom_va,
            &vt_handles[..vt_len],
            frag_va,
            fs_handles,
            fs_buffers,
            samples,
            fs_wait,
        )?;
        if let Some(fast) = fast {
            FastCache::insert(
                fast,
                self.1.pool.as_ref().and_then(|p| p.shared_heaps.as_deref()),
                [geometry, fragment],
                code,
                heap,
                Vec::new(),
                Some(code_id),
                Vec::new(),
                0,
                &finish,
            );
        }
        Ok(Some(finish))
    }

    /// Ultra-fast release submission path for repeated single-draw static
    /// `IndexedMesh` passes (such as 3D instanced geometry). Reuses a retired
    /// baked `(geometry, fragment, code, heap)` descriptor slot from the
    /// context's `FastCache`, patching only hardware-mutated headers/tiler
    /// context, per-frame push uniforms, and the fragment FBD before issuing
    /// the paired `JS1 + JS0` ioctls directly.
    #[allow(clippy::too_many_arguments)]
    pub fn try_submit_indexed_fast(
        &self,
        mesh: &IndexedMesh,
        program: &Program,
        uniforms: &[f32],
        state: RasterState,
        dst: crate::ColorAttachment<'_>,
        offset: u64,
        clear: ClearColor,
        depth: Option<DepthStencil<'_>>,
        fs_wait: Option<&Fence>,
    ) -> io::Result<Option<Fence>> {
        if super::strict_audit()
            || self.1.trace.is_some()
            || program.fragment_config().tls_per_thread != 0
            || uniforms.len() != program.uniform_words()
        {
            return Ok(None);
        }
        let Some(fast) = self.1.pool.as_ref().and_then(|p| p.fast.as_ref()) else {
            return Ok(None);
        };
        if self.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        let offset = u32::try_from(offset).map_err(|_| invalid("packed color offset overflow"))?;
        dst.validate(self, offset)?;
        if let Some(d) = depth
            && (d.format != crate::DepthFormat::D24S8
                || d.buffer.file_id() != self.id()
                || d.buffer.is_heap()
                || d.buffer.handle() == dst.buffer.handle()
                || d.buffer.shares_image(dst.buffer)
                || !(0.0..=1.0).contains(&d.clear_depth)
                || !d.fits(dst.size)?)
        {
            return Err(invalid("invalid packed D24S8 attachment"));
        }
        let staged = mesh.staged_ref();
        let key = BakedKey {
            program_id: program.id(),
            mesh_ptr: Arc::as_ptr(staged) as *const u8 as usize,
            mesh_len: staged.len(),
            size: dst.size,
            stride: dst.stride,
            target_format: dst.buffer.target_format(),
            has_depth: depth.is_some(),
            fpk: self.1.forward_pixels,
            idvs: super::use_idvs(program, state.cull_front || state.cull_back)
                && mesh.layout().idvs_aligned(),
            state: packed::fixed(state),
        };
        let Some(mut slot) = FastCache::take_baked(fast, self, &key) else {
            return Ok(None);
        };
        let mut vs_buf = [0u32; 64];
        let mut fs_buf = [0u32; 64];
        let (Ok(vs_len), Ok(fs_len)) = (
            program.push_into(ShaderStage::Vertex, dst.size, uniforms, &mut vs_buf),
            program.push_into(ShaderStage::Fragment, dst.size, uniforms, &mut fs_buf),
        ) else {
            FastCache::insert_baked(fast, slot);
            return Ok(None);
        };
        state.patch_vs_push(&mut vs_buf[..vs_len], dst.size);
        program
            .fragment_config()
            .patch_fs_push(&mut fs_buf[..fs_len], dst.size[1], state.flip_y);
        if vs_len != slot.vs_push_words || fs_len != slot.fs_push_words {
            FastCache::insert_baked(fast, slot);
            return Ok(None);
        }
        let patch_len = (triangle::FS_PUSH + fs_len * 4).max(triangle::CONTEXT + 256) as u32;
        slot.geometry.initialize_data(patch_len, |dst_slice| {
            dst_slice[0..32].copy_from_slice(&slot.clean_hdr0);
            if !slot.key.idvs {
                dst_slice[triangle::TILER_JOB..triangle::TILER_JOB + 32]
                    .copy_from_slice(&slot.clean_hdr1);
            }
            dst_slice[triangle::CONTEXT..triangle::CONTEXT + 256].copy_from_slice(&slot.clean_ctx);
            let vs_dst = &mut dst_slice[triangle::VS_PUSH..triangle::VS_PUSH + vs_len * 4];
            for (chunk, &w) in vs_dst
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(&vs_buf[..vs_len])
            {
                *chunk = w.to_le_bytes();
            }
            let fs_dst = &mut dst_slice[triangle::FS_PUSH..triangle::FS_PUSH + fs_len * 4];
            for (chunk, &w) in fs_dst
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(&fs_buf[..fs_len])
            {
                *chunk = w.to_le_bytes();
            }
        })?;
        let target_va = dst
            .buffer
            .gpu_va()
            .checked_add(u64::from(offset))
            .ok_or_else(|| invalid("output address overflow"))?;
        let addrs = Addresses {
            geometry: slot.geometry.gpu_va(),
            fragment: slot.fragment.gpu_va(),
            code: slot.code.gpu_va(),
            heap: slot.heap.gpu_va(),
            target: target_va,
        };
        let mut frag = [0u8; g31_bifrost::MAX_CLEAR_BYTES];
        encode_frame(dst, depth, clear, addrs, &mut frag[..slot.fragment_bytes])?;
        let frame = &mut frag[..slot.fragment_bytes];
        let crc = bind_checksums(self, dst, offset, clear, depth, frame)?;
        slot.fragment.write(0, &frag[..slot.fragment_bytes])?;
        let mut fs_buffers = Vec::with_capacity(7);
        fs_buffers.push(slot.geometry.clone());
        fs_buffers.push(slot.fragment.clone());
        fs_buffers.push(slot.code.clone());
        fs_buffers.push(slot.heap.clone());
        fs_buffers.push(dst.buffer.clone());
        if let Some(d) = depth {
            fs_buffers.push(d.buffer.clone());
        }
        if let Some((_, table)) = &crc {
            fs_buffers.push(table.clone());
        }
        fs_buffers.sort_unstable_by_key(Buffer::handle);
        fs_buffers.dedup_by_key(|b| b.handle());
        let mut fs_handles = [0u32; 8];
        let fs_len_h = fs_buffers.len();
        for (h, bo) in fs_handles.iter_mut().zip(&fs_buffers) {
            *h = bo.handle();
        }
        let finish = self.submit_graphics_pair(
            slot.geometry.gpu_va(),
            &slot.vt_handles[..slot.vt_len],
            slot.fragment.gpu_va(),
            &fs_handles[..fs_len_h],
            fs_buffers,
            SampleReads::default(),
            fs_wait,
        )?;
        if let Some((checksums, _)) = &crc {
            checksums.submitted(&finish);
        }
        slot.finish = finish.clone();
        FastCache::insert_baked(fast, slot);
        Ok(Some(finish))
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

    /// Give back the storage of finished passes.
    pub fn purge(&self) -> bool {
        let fast_purged = self.fast.as_deref().is_some_and(FastCache::purge);
        let heaps_purged = self.shared_heaps.as_deref().is_some_and(SharedHeaps::purge);
        let pieces_purged = self.pieces.as_deref().is_some_and(pieces::Pieces::purge);
        let purged = fast_purged || heaps_purged || pieces_purged;
        let old = {
            let Ok(mut slots) = self.slots.try_lock() else {
                return purged;
            };
            std::mem::take(&mut *slots)
        };
        purged || old.iter().any(Option::is_some)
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
    program_id: Option<u64>,
    program_ids: Vec<u64>,
    code_hash: u64,
    hit: bool,
    code_hit: bool,
}
impl Cache<'_> {
    #[cfg(test)]
    pub(super) fn hit(&self) -> bool {
        self.hit
    }
    pub(super) fn code_hit(&self) -> bool {
        self.code_hit
    }
    pub(super) fn has_fast(&self) -> bool {
        self.pool.is_some_and(|p| p.fast.is_some())
    }
    pub(super) fn publish_baked(
        self,
        geometry: Buffer,
        fragment: Buffer,
        code: Buffer,
        heap: Buffer,
        finish: &Fence,
        snap: BakedSnapshot,
    ) {
        if let Some(pool) = self.pool
            && let Some(fast) = &pool.fast
            && matches!(finish.status(), Status::Active | Status::Success)
        {
            FastCache::insert_baked(
                fast,
                BakedIndexed {
                    key: snap.key,
                    mesh_keep: snap.mesh_keep,
                    geometry,
                    fragment,
                    code,
                    heap,
                    finish: finish.clone(),
                    clean_hdr0: snap.clean_hdr0,
                    clean_hdr1: snap.clean_hdr1,
                    clean_ctx: snap.clean_ctx,
                    vs_push_words: snap.vs_push_words,
                    fs_push_words: snap.fs_push_words,
                    fragment_bytes: snap.fragment_bytes,
                    geometry_min: snap.geometry_min,
                    vt_handles: snap.vt_handles,
                    vt_len: snap.vt_len,
                },
            );
        }
    }
    pub(super) fn upload(
        &self,
        dst: &mut [u8],
        headers: &[u8],
        lists: &packed::Lists<'_>,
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
        ranges.copy_lists(dst, headers, lists);
    }
    pub(super) fn into_owned(self) -> OwnedCache {
        OwnedCache {
            pool: self.pool.cloned(),
            sizes: self.sizes,
            source: self.source,
            program_id: self.program_id,
            program_ids: self.program_ids,
            code_hash: self.code_hash,
            hit: self.hit,
            code_hit: self.code_hit,
        }
    }
    // Called only after JS0 acceptance. Until then dropping a checkout
    // cannot republish a partially initialized or partially submitted set.
    pub(super) fn publish(
        self,
        geometry: &Buffer,
        fragment: &Buffer,
        code: Buffer,
        heap: impl Into<Option<Buffer>>,
        finish: &Fence,
    ) {
        if let Some(pool) = self.pool
            && matches!(finish.status(), Status::Active | Status::Success)
        {
            if let Some(fast) = &pool.fast {
                FastCache::insert(
                    fast,
                    pool.shared_heaps.as_deref(),
                    [geometry, fragment].map(Buffer::clone),
                    code,
                    heap,
                    self.source,
                    self.program_id,
                    self.program_ids,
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
                heap: heap.into().filter(|heap| {
                    !self.sizes.separate_heap
                        || pool.mesh == MeshMode::Retain
                            && (LIMIT..=PER_HEAP).contains(&heap.size())
                }),
                finish: finish.clone(),
                sizes: self.sizes,
                source: self.source,
            });
        }
    }
}

/// Owned, `Send + 'static` counterpart of [`Cache`] used by [`PreparedFastSubmit`]
/// when descriptor encoding runs on a parallel worker and submission runs on a
/// dedicated ordered submitter thread.
pub(super) struct OwnedCache {
    pool: Option<BatchPool>,
    sizes: Lengths,
    source: Vec<u8>,
    program_id: Option<u64>,
    program_ids: Vec<u64>,
    code_hash: u64,
    hit: bool,
    code_hit: bool,
}

impl OwnedCache {
    pub(super) fn code_hit(&self) -> bool {
        self.code_hit
    }

    pub(super) fn publish(
        self,
        geometry: &Buffer,
        fragment: &Buffer,
        code: Buffer,
        heap: impl Into<Option<Buffer>>,
        finish: &Fence,
    ) {
        let Some(pool) = self.pool else {
            return;
        };
        let borrowed = Cache {
            pool: Some(&pool),
            sizes: self.sizes,
            source: self.source,
            program_id: self.program_id,
            program_ids: self.program_ids,
            code_hash: self.code_hash,
            hit: self.hit,
            code_hit: self.code_hit,
        };
        borrowed.publish(geometry, fragment, code, heap, finish);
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
        && plan.mrt.is_none_or(|m| m.polygons.sources.is_empty())
        && !plan.suballocated
        && plan.stream.is_none()
        && plan.queries.buffers().len() == 0
}

fn eligible_fast(plan: &Plan<'_>, external: bool, inputs: &[&Fence]) -> bool {
    !external
        && !plan.packed.is_some_and(|lists| lists.trace)
        && inputs.len() <= 4
        // The fast pool reuses retired raw allocations only. All writeback,
        // tile layout and sample-mask descriptors are rebuilt on every pass.
        // Baked descriptor reuse is separately restricted to single sampling.
        && (plan.mode == SampleMode::Single || plan.mrt.is_none())
        && plan.mrt.is_none_or(|m| m.polygons.sources.is_empty())
        && !plan.suballocated
        && plan.stream.is_none()
        && plan.queries.buffers().len() == 0
}

/// The size of the heap that a pass needs, or the one that it has already.
pub(super) enum Heap {
    Needed(u32),
    Given(Buffer),
}

/// Keep a heap for later passes. Those that use it have `finish`.
pub(crate) fn retire_heap(device: &Device, heap: Buffer, finish: &Fence) {
    let pool = device.1.pool.as_ref();
    let Some((pool, fast)) = pool.and_then(|pool| Some((pool, pool.fast.as_ref()?))) else {
        return;
    };
    match pool.shared_heaps.as_deref() {
        Some(shared) => SharedHeaps::insert(shared, heap, finish.clone()),
        None => {
            let mut dropped = Vec::new();
            let mut cache = fast.lock().unwrap_or_else(|e| e.into_inner());
            let cache = &mut *cache;
            FastCache::push_data(
                &mut cache.heaps,
                &mut cache.heap_bytes,
                heap,
                finish.clone(),
                FAST_HEAP_SLOTS,
                FAST_HEAP_BUDGET,
                &mut dropped,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn acquire_fast<'a>(
    device: &'a Device,
    geometry: u32,
    fragment: u32,
    heap: Heap,
    code_len: usize,
    program_id: Option<u64>,
    program_ids: Option<&[u64]>,
    allocate: impl FnMut(u32, MemoryKind) -> io::Result<Buffer>,
) -> io::Result<Scratch<'a>> {
    let (heap, given) = match heap {
        Heap::Needed(bytes) => (bytes, None),
        Heap::Given(heap) => (0, Some(heap)),
    };
    let sizes = Lengths {
        geometry,
        fragment,
        heap,
        ordered: false,
        separate_heap: false,
    };
    checkout_with(
        device,
        sizes,
        given,
        code_len,
        &[],
        program_id,
        program_ids,
        true,
        allocate,
    )
}

/// Memory for the descriptors of a pass, `bytes` of it at least.
pub(super) fn block(device: &Device, bytes: u32) -> io::Result<Buffer> {
    let pool = device.1.pool.as_ref();
    let wanted = match bytes {
        0..4096 => bytes,
        _ => size_class(bytes),
    };
    let fast = pool.and_then(|pool| pool.fast.as_deref());
    if let Some(found) = fast.and_then(|fast| FastCache::take_data(fast, device, bytes, wanted)) {
        return Ok(found);
    }
    allocate_with(device, pool, wanted, MemoryKind::Data)
}

/// The storage of earlier passes may be all that is in the way.
fn allocate_with(
    device: &Device,
    pool: Option<&BatchPool>,
    bytes: u32,
    kind: MemoryKind,
) -> io::Result<Buffer> {
    match device.allocate(bytes, kind) {
        Err(e)
            if crate::out_of_memory(&e)
                && !device.is_lost()
                && pool.is_some_and(BatchPool::purge) =>
        {
            device.allocate(bytes, kind)
        }
        other => other,
    }
}

/// The code and the heap of a pass that has the rest of its memory already.
pub(super) struct Rest<'a> {
    pub(super) code: Buffer,
    pub(super) heap: Buffer,
    /// Whether the code is there.
    pub(super) code_hit: bool,
    pool: Option<&'a BatchPool>,
    hash: u64,
}

/// `ids` stand for the code, of which there are so many bytes.
pub(super) fn acquire_rest<'a>(
    device: &'a Device,
    heap_bytes: u32,
    code_bytes: usize,
    ids: &[u64],
) -> io::Result<Rest<'a>> {
    let pool = device.1.pool.as_ref();
    if device.is_lost() {
        pool.map(BatchPool::purge);
        return Err(io::Error::from_raw_os_error(libc::ENODEV));
    }
    let (single, ids) = by_id(ids);
    let hash = ids.map_or(0, hash_ids);
    let (mut code, mut heap) = (None, None);
    if let Some((pool, fast)) = pool.and_then(|pool| Some((pool, pool.fast.as_deref()?))) {
        let pick = FastCache::take_scratch(
            fast,
            pool.shared_heaps.as_deref(),
            device,
            0,
            0,
            0,
            heap_bytes,
            code_bytes,
            &[],
            single,
            ids,
            hash,
        );
        (code, heap) = (pick.code, pick.heap);
    }
    let (code, code_hit) = match code {
        Some(found) => found,
        None => {
            let new = allocate_with(device, pool, code_bytes as u32, MemoryKind::Code)?;
            (new, false)
        }
    };
    let heap = match heap {
        Some(heap) => heap,
        None => allocate_with(device, pool, heap_bytes, MemoryKind::TilerHeap)?,
    };
    Ok(Rest {
        code,
        heap,
        code_hit,
        pool,
        hash,
    })
}

/// Passes with a single program find its code by this alone.
fn by_id(ids: &[u64]) -> (Option<u64>, Option<&[u64]>) {
    match ids {
        &[id] => (Some(id), None),
        ids => (None, Some(ids)),
    }
}

impl Rest<'_> {
    /// Give all memory to the passes that follow, once the GPU is done with it.
    pub(super) fn publish(self, ids: &[u64], blocks: Vec<Buffer>, finish: &Fence) {
        let pool = self.pool.and_then(|pool| Some((pool, pool.fast.as_ref()?)));
        let Some((pool, fast)) = pool else {
            return;
        };
        if !matches!(finish.status(), Status::Active | Status::Success) {
            return;
        }
        let (single, ids) = by_id(ids);
        let ids = ids.filter(|_| !self.code_hit);
        FastCache::insert(
            fast,
            pool.shared_heaps.as_deref(),
            blocks,
            self.code,
            self.heap,
            Vec::new(),
            single,
            ids.map_or_else(Vec::new, <[u64]>::to_vec),
            self.hash,
            finish,
        );
    }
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
    checkout_with(
        device,
        sizes,
        None,
        plan.code_len(),
        &plan.code,
        plan.single_program_id(),
        plan.code_program_ids(),
        eligible,
        allocate,
    )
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
    let base = plan.draws.len() * GEOMETRY_BYTES;
    let used = base
        .checked_add(plan.aux_bytes(base))
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| invalid("partition geometry allocation overflow"))?;
    let sizes = Lengths {
        geometry: plan.tls.map_or(used, super::tls::Layout::allocation),
        fragment: plan.fragment_bytes() as u32 * bands,
        heap: plan.heap_bytes()?,
        ordered,
        separate_heap: false,
    };
    checkout_with(
        device,
        sizes,
        None,
        plan.code_len(),
        &plan.code,
        plan.single_program_id(),
        plan.code_program_ids(),
        cacheable,
        |n, kind| device.allocate(n, kind),
    )
}

#[cfg(test)]
fn checkout<'a>(
    device: &'a Device,
    sizes: Lengths,
    source: &[u8],
    eligible: bool,
    allocate: impl FnMut(u32, MemoryKind) -> io::Result<Buffer>,
) -> io::Result<Scratch<'a>> {
    checkout_with(
        device,
        sizes,
        None,
        source.len(),
        source,
        None,
        None,
        eligible,
        allocate,
    )
}

/// What to allocate for a pass, so that others of about the same size can use
/// it again: a power of two, with three steps in between where it is large.
fn size_class(bytes: u32) -> u32 {
    let Some(above) = bytes.checked_next_power_of_two() else {
        return bytes;
    };
    let step = if above > 1 << 20 { above / 8 } else { above };
    bytes.next_multiple_of(step)
}

#[allow(clippy::too_many_arguments)]
fn checkout_with<'a>(
    device: &'a Device,
    sizes: Lengths,
    given_heap: Option<Buffer>,
    code_len: usize,
    source: &[u8],
    program_id: Option<u64>,
    program_ids: Option<&[u64]>,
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
        let code_hash = if program_id.is_some() {
            0
        } else if let Some(ids) = program_ids {
            hash_ids(ids)
        } else {
            hash_bytes(source)
        };
        let geom_alloc = if !strict_audit() && sizes.geometry >= 4096 {
            size_class(sizes.geometry)
        } else {
            sizes.geometry
        };
        let pick = FastCache::take_scratch(
            fast,
            pool.shared_heaps.as_deref(),
            device,
            sizes.geometry,
            geom_alloc,
            sizes.fragment,
            sizes.heap,
            code_len,
            source,
            program_id,
            program_ids,
            code_hash,
        );
        // The storage of earlier passes may be all that is in the way.
        let mut allocate = |bytes, kind| match allocate(bytes, kind) {
            Err(e) if crate::out_of_memory(&e) && !device.is_lost() && pool.purge() => {
                allocate(bytes, kind)
            }
            other => other,
        };
        let (geometry, geom_hit) = match pick.geometry {
            Some(bo) => (bo, true),
            None => (allocate(geom_alloc, MemoryKind::Data)?, false),
        };
        let fragment = match pick.fragment {
            Some(bo) => bo,
            None => allocate(sizes.fragment, MemoryKind::Data)?,
        };
        let (code, code_hit) = match pick.code {
            Some(hit) => hit,
            None => (allocate(code_len as u32, MemoryKind::Code)?, false),
        };
        let heap = match given_heap.or(pick.heap) {
            Some(bo) => bo,
            None => allocate(sizes.heap, MemoryKind::TilerHeap)?,
        };
        let owned_ids = if program_id.is_some() || code_hit {
            Vec::new()
        } else {
            program_ids.map_or_else(Vec::new, |ids| ids.to_vec())
        };
        let owned_source = if program_id.is_some() || code_hit || program_ids.is_some() {
            Vec::new()
        } else {
            let mut v = Vec::new();
            if v.try_reserve_exact(source.len()).is_ok() {
                v.extend_from_slice(source);
            }
            v
        };
        let cache = Cache {
            pool: Some(pool),
            sizes,
            source: owned_source,
            program_id,
            program_ids: owned_ids,
            code_hash,
            hit: geom_hit,
            code_hit,
        };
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
        program_id: None,
        program_ids: Vec::new(),
        code_hash: 0,
        hit: false,
        code_hit: false,
    };
    let mut retry = true;
    if !source.is_empty()
        && let Some(pool) = pool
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
            Err(e) if crate::out_of_memory(&e) && !device.is_lost() => {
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
            allocate(code_len as u32, MemoryKind::Code)?,
            allocate(sizes.heap, MemoryKind::TilerHeap)?,
        ))
    };
    let (geometry, fragment, code, heap) = match fresh() {
        // A retained batch must not turn temporary memory pressure into a
        // permanent failure. This retry is strictly before either SUBMIT.
        Err(e)
            if retry
                && crate::out_of_memory(&e)
                && pool.is_some_and(BatchPool::purge)
                && !device.is_lost() =>
        {
            fresh()?
        }
        other => other?,
    };
    let retained = geometry.size()
        + fragment.size()
        + code.size()
        + if sizes.separate_heap { 0 } else { heap.size() };
    if !source.is_empty()
        && pool.is_some()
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
