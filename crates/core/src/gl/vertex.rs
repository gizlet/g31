//! Snapshot the linked vertex inputs at draw time. Buffer writes, name
//! deletion and reuse of client memory cannot alter a pending packet.
#[cfg(test)]
#[path = "framebuffer/application.rs"]
mod application;
mod budget;
mod buffer;
#[cfg(test)]
mod capture;
#[cfg(test)]
#[path = "framebuffer/clear/tests.rs"]
mod clears;
mod feedback;
mod geometry;
mod gpu_draw;
pub(super) mod handoff;
mod indexed;
pub(super) fn strict_audit() -> bool {
    indexed::strict_audit()
}
/// Whether this is not what a release build does.
pub(super) fn audited() -> bool {
    cfg!(any(test, debug_assertions)) || indexed::strict_audit()
}
mod multi;
mod parts;
mod polygon;
pub(super) mod query;
mod recent;
mod storage;
mod stream;
mod vao;
use super::{
    Locations, MAX_ATTRIBS, MAX_INPUTS, VERTEX_NUMBER,
    dispatch::{current, within},
    objects::*,
};
use crate::preload::two_tris_cover_unit_square;
use g31_abi::Handle;
use std::{
    collections::{HashMap, VecDeque},
    ffi::c_void,
    ptr::null,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};
pub(in crate::gl) use storage::uniform::{
    UniformRead, gather_uniforms, points as uniform_binding_limit,
};
pub(super) use storage::{
    dispatch, dispatch_atomic, dispatch_image, dispatch_indirect, dispatch_vector, dispatch_word,
    finish, indirect, retire_images,
};
pub(super) use vao::{CurrentAttribute, CurrentValues};

const INVALID_ENUM: u32 = 0x500;
const TRIANGLES: u32 = 4;
const PATCHES: u32 = 0x000e;
const ARRAY: u32 = 0x8892;
const ELEMENT: u32 = 0x8893;
const LIMIT: usize = 64 << 20;
// Four full 8192-quad desktop batches. The byte budget below usually
// binds first for workloads with many small draws and uniform snapshots.
pub(super) const MAX_TRIANGLES: usize = 65_536;

fn command<T: Default>(f: impl FnOnce(&mut Binding) -> Result<T>) -> T {
    current(|c| checked(c, f))
}
/// The same for draws, and for what gives them vertices.
fn vertices<T: Default>(f: impl FnOnce(&mut Binding) -> Result<T>) -> T {
    within(|c| checked(c, f))
}
#[inline]
fn checked<T>(c: &mut Binding, f: impl FnOnce(&mut Binding) -> Result<T>) -> Result<T> {
    if c.legacy.in_begin() {
        return Err(INVALID_OPERATION);
    }
    let result = f(c);
    if matches!(result, Err(0x0507)) {
        lose(c);
    }
    result
}
const OVERLAY_MIN_BYTES: usize = 2048;
const GPU_OVERLAY_MIN_BYTES: usize = 256;
const OVERLAY_MAX_BYTES: usize = 4 << 20;
const MAX_OVERLAYS: usize = 64;
const MAX_OVERLAY_BYTES: usize = 8 << 20;

type GpuOverlayHit = (
    g31_linux::Buffer,
    u64,
    Option<(g31_linux::SharedBuf, usize)>,
);

enum OverlayData {
    Cpu(g31_linux::SharedBuf),
    Gpu {
        bo: g31_linux::Buffer,
        offset: u64,
        len: usize,
        cpu: Option<g31_linux::SharedBuf>,
    },
}

impl OverlayData {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Cpu(sb) => sb.len(),
            Self::Gpu { len, .. } => *len,
        }
    }

    #[inline]
    fn cpu_buf(&self) -> Option<&g31_linux::SharedBuf> {
        match self {
            Self::Cpu(sb) => Some(sb),
            Self::Gpu { cpu, .. } => cpu.as_ref(),
        }
    }

    fn copy_subrange_into(&self, rel: usize, dst: &mut [u8]) {
        match self {
            Self::Cpu(sb) => dst.copy_from_slice(&sb.as_slice()[rel..rel + dst.len()]),
            Self::Gpu {
                bo, offset, cpu, ..
            } => {
                if let Some(sb) = cpu {
                    dst.copy_from_slice(&sb.as_slice()[rel..rel + dst.len()]);
                } else {
                    let _ = bo.read(*offset + rel as u64, dst);
                }
            }
        }
    }
}

struct Bytes {
    texels: super::texture::TexelCache,
    mapping: Option<buffer::Mapping>,
    writes: VecDeque<Arc<storage::Write>>,
    // The newest fully superseded private compute output. Its bytes are
    // never observable again; a later full overwrite may reuse it once
    // its last reader retired, instead of allocating a fresh BO.
    vector_spare: Option<Arc<storage::Write>>,
    gpu_budget: Arc<AtomicUsize>,
    name: u32,
    usage: u32,
    version: u64,
    data: Vec<u8>,
    overlays: Vec<(usize, OverlayData)>,
    overlay_bytes: usize,
    direct_gpu_hits: std::sync::atomic::AtomicU32,
    wc_gpu_readbacks: u32,
    avoid_gpu_overlay: bool,
    gpu_cache: Option<(u64, u64, g31_linux::Buffer)>,
    /// The smallest and the largest index of ranges that were drawn, for this
    /// version of the data.
    index_ranges: Vec<vao::IndexSpan>,
    cached_staging: Vec<u8>,
    budget: Arc<AtomicUsize>,
}
impl Bytes {
    #[inline]
    fn bump(&mut self) {
        self.version = self.version.wrapping_add(1);
        self.gpu_cache = None;
        self.index_ranges.clear();
    }
    #[inline]
    fn clear_overlays(&mut self) {
        if !self.overlays.is_empty() {
            self.overlays.clear();
            self.overlay_bytes = 0;
        }
    }
    #[inline]
    fn flush_overlays(&mut self) {
        if !self.overlays.is_empty() {
            self.flush_overlays_slow();
        }
    }
    #[inline]
    fn record_direct_gpu_hit(&self) {
        let cur = self.direct_gpu_hits.load(Ordering::Relaxed);
        self.direct_gpu_hits
            .store(cur.saturating_add(1), Ordering::Relaxed);
    }
    #[inline]
    fn record_wc_gpu_readback(&mut self) {
        self.wc_gpu_readbacks = self.wc_gpu_readbacks.saturating_add(1);
        let direct = self.direct_gpu_hits.load(Ordering::Relaxed);
        if self.wc_gpu_readbacks >= 16 && self.wc_gpu_readbacks > direct.saturating_mul(3) {
            self.avoid_gpu_overlay = true;
        }
    }
    #[cold]
    fn flush_overlays_slow(&mut self) {
        let mut wc_flushes = 0u32;
        for (start, ov) in self.overlays.drain(..) {
            if matches!(ov, OverlayData::Gpu { cpu: None, .. }) {
                wc_flushes = wc_flushes.saturating_add(1);
            }
            let end = start + ov.len();
            if end <= self.data.len() {
                ov.copy_subrange_into(0, &mut self.data[start..end]);
            }
        }
        self.overlay_bytes = 0;
        for _ in 0..wc_flushes {
            self.record_wc_gpu_readback();
        }
    }
    /// Lazily upload a static/read-only GL buffer into a persistent
    /// client-ordered GPU BO for zero-copy multi-BO `GeneralMesh::new_direct_multi`.
    fn static_gpu_buffer(&mut self, device: &g31_linux::Device) -> Option<g31_linux::Buffer> {
        const MAX_STATIC_GPU_BYTES: usize = 8 << 20;
        if device.is_lost() || self.data.is_empty() || self.data.len() > MAX_STATIC_GPU_BYTES {
            return None;
        }
        let dev_id = device.id();
        if let Some((cached_dev, cached_ver, bo)) = &self.gpu_cache
            && *cached_dev == dev_id
            && *cached_ver == self.version
        {
            return Some(bo.clone());
        }
        let bo = device
            .allocate(self.data.len() as u32, g31_linux::MemoryKind::Data)
            .ok()?;
        let uploaded = if self.overlays.len() == 1
            && self.overlays[0].0 == 0
            && self.overlays[0].1.len() == self.data.len()
            && let Some(sb) = self.overlays[0].1.cpu_buf()
        {
            bo.write(0, sb.as_slice()).is_ok()
        } else {
            self.flush_overlays();
            bo.write(0, &self.data).is_ok()
        };
        if !uploaded {
            return None;
        }
        bo.seal();
        self.gpu_cache = Some((dev_id, self.version, bo.clone()));
        Some(bo)
    }
    #[inline]
    fn find_overlay(&self, lo: usize, hi: usize) -> Option<(g31_linux::SharedBuf, usize)> {
        for (start, ov) in self.overlays.iter().rev() {
            let end = *start + ov.len();
            if lo >= *start && hi <= end {
                return ov.cpu_buf().map(|sb| (sb.clone(), lo - *start));
            }
        }
        None
    }
    #[inline]
    fn find_gpu_overlay(&self, lo: usize, hi: usize) -> Option<GpuOverlayHit> {
        for (start, ov) in self.overlays.iter().rev() {
            let end = *start + ov.len();
            if lo >= *start && hi <= end {
                if let OverlayData::Gpu {
                    bo, offset, cpu, ..
                } = ov
                {
                    let rel = lo - *start;
                    return Some((
                        bo.clone(),
                        *offset + rel as u64,
                        cpu.as_ref().map(|sb| (sb.clone(), rel)),
                    ));
                }
                return None;
            }
        }
        None
    }
    #[inline]
    fn find_gpu_overlay_ref(
        &self,
        lo: usize,
        hi: usize,
    ) -> Option<(&g31_linux::Buffer, u64, Option<&[u8]>)> {
        for (start, ov) in self.overlays.iter().rev() {
            let end = *start + ov.len();
            if lo >= *start && hi <= end {
                if let OverlayData::Gpu {
                    bo, offset, cpu, ..
                } = ov
                {
                    let rel = lo - *start;
                    let len = hi - lo;
                    return Some((
                        bo,
                        *offset + rel as u64,
                        cpu.as_ref().map(|sb| &sb.as_slice()[rel..rel + len]),
                    ));
                }
                return None;
            }
        }
        None
    }
    /// Copy `[lo..hi]` out of a GPU-only overlay without flushing the whole
    /// overlay into `self.data`, preserving zero-copy GPU overlays for sibling
    /// draws in the same streaming VBO.
    fn read_gpu_range(&mut self, lo: usize, hi: usize, dst: &mut Vec<u8>) -> bool {
        let Some((bo, gpu_off, cpu)) = self.find_gpu_overlay(lo, hi) else {
            return false;
        };
        let len = hi - lo;
        dst.clear();
        if dst.try_reserve(len).is_err() {
            return false;
        }
        dst.resize(len, 0);
        if let Some((sb, rel)) = cpu {
            dst.copy_from_slice(&sb.as_slice()[rel..rel + len]);
            true
        } else {
            self.record_wc_gpu_readback();
            bo.read(gpu_off, dst).is_ok()
        }
    }
    /// Return `Some((ov_idx, base_offset))` covering `[lo..hi]` without
    /// flushing overlays when `[lo..hi]` lies completely inside a single
    /// CPU-backed overlay or is completely disjoint from all overlays. Returns
    /// `None` when `[lo..hi]` straddles an overlay boundary or lies in a
    /// GPU-only overlay.
    #[inline]
    fn resolve_range(&self, lo: usize, hi: usize) -> Option<(Option<usize>, usize)> {
        if self.overlays.is_empty() {
            return Some((None, 0));
        }
        let mut overlaps = false;
        for (idx, (start, ov)) in self.overlays.iter().enumerate().rev() {
            let end = *start + ov.len();
            if lo >= *start && hi <= end {
                return ov.cpu_buf().map(|_| (Some(idx), *start));
            }
            if *start < hi && end > lo {
                overlaps = true;
            }
        }
        if !overlaps { Some((None, 0)) } else { None }
    }
    #[inline]
    fn slice_for(&self, ov_idx: Option<usize>) -> &[u8] {
        match ov_idx {
            Some(idx) => self.overlays[idx]
                .1
                .cpu_buf()
                .map_or(&[], g31_linux::SharedBuf::as_slice),
            None => self.data.as_slice(),
        }
    }
    fn push_fresh_overlay(&mut self, from: usize, v: Vec<u8>) {
        let n = v.len();
        self.overlays
            .push((from, OverlayData::Cpu(g31_linux::SharedBuf::from_vec(v))));
        self.overlay_bytes += n;
    }
    fn push_fresh_gpu_overlay(
        &mut self,
        from: usize,
        bo: g31_linux::Buffer,
        offset: u64,
        len: usize,
        cpu: Option<g31_linux::SharedBuf>,
    ) {
        self.overlays.push((
            from,
            OverlayData::Gpu {
                bo,
                offset,
                len,
                cpu,
            },
        ));
        self.overlay_bytes += len;
    }
    /// Write `n` bytes from `src` at `[from..from + n]` (caller verified bounds
    /// and non-null `src`), maintaining disjoint overlays so large dynamic
    /// uploads can be shared zero-copy into deferred `RawMesh` / `Direct` draws.
    unsafe fn write_subdata(&mut self, from: usize, src: *const c_void, n: usize) {
        // SAFETY: caller upholds `src` readability and `[from..from + n]` bounds.
        unsafe { self.write_subdata_gpu(from, src, n, None) }
    }
    unsafe fn write_subdata_gpu(
        &mut self,
        from: usize,
        src: *const c_void,
        n: usize,
        gpu: Option<(&g31_linux::Device, &mut g31_linux::UploadRing, bool)>,
    ) {
        let end = from + n;
        if !self.overlays.is_empty() {
            let mut i = 0;
            while i < self.overlays.len() {
                let ov_start = self.overlays[i].0;
                let ov_len = self.overlays[i].1.len();
                let ov_end = ov_start + ov_len;
                if ov_end <= from || ov_start >= end {
                    i += 1;
                } else if ov_start >= from && ov_end <= end {
                    // Fully covered by the new write; drop without copying.
                    self.overlays.remove(i);
                    self.overlay_bytes -= ov_len;
                } else {
                    // Partial overlap: materialize only the non-overwritten
                    // prefix/suffix of the old overlay into `data`.
                    let (st, ov) = self.overlays.remove(i);
                    if from > st {
                        ov.copy_subrange_into(0, &mut self.data[st..from]);
                    }
                    if end < ov_end {
                        let off = end - st;
                        ov.copy_subrange_into(off, &mut self.data[end..ov_end]);
                    }
                    self.overlay_bytes -= ov_len;
                }
            }
        }
        if (GPU_OVERLAY_MIN_BYTES..=OVERLAY_MAX_BYTES).contains(&n)
            && let Some((device, ring, keep_cpu)) = gpu
        {
            // SAFETY: caller verified `src` has `n` readable bytes.
            let src_slice = unsafe { std::slice::from_raw_parts(src.cast::<u8>(), n) };
            if let Some((bo, gpu_off)) = ring.alloc_write(device, src_slice) {
                let cpu = if keep_cpu && let Ok(mut v) = g31_linux::GeneralMesh::take_staged_buf(n)
                {
                    v.extend_from_slice(src_slice);
                    Some(g31_linux::SharedBuf::from_vec(v))
                } else {
                    None
                };
                while !self.overlays.is_empty()
                    && (self.overlays.len() >= MAX_OVERLAYS
                        || self.overlay_bytes.saturating_add(n) > MAX_OVERLAY_BYTES)
                {
                    let (st, ov) = self.overlays.remove(0);
                    let len = ov.len();
                    ov.copy_subrange_into(0, &mut self.data[st..st + len]);
                    self.overlay_bytes -= len;
                }
                self.push_fresh_gpu_overlay(from, bo, gpu_off, n, cpu);
                return;
            }
        }
        if (OVERLAY_MIN_BYTES..=OVERLAY_MAX_BYTES).contains(&n)
            && let Ok(mut v) = g31_linux::GeneralMesh::take_staged_buf(n)
        {
            while !self.overlays.is_empty()
                && (self.overlays.len() >= MAX_OVERLAYS
                    || self.overlay_bytes.saturating_add(n) > MAX_OVERLAY_BYTES)
            {
                let (st, ov) = self.overlays.remove(0);
                let len = ov.len();
                ov.copy_subrange_into(0, &mut self.data[st..st + len]);
                self.overlay_bytes -= len;
            }
            // SAFETY: caller verified `src` has `n` readable bytes and `v` has cap >= `n`.
            unsafe {
                std::ptr::copy_nonoverlapping(src.cast::<u8>(), v.as_mut_ptr(), n);
                v.set_len(n);
            }
            self.push_fresh_overlay(from, v);
            return;
        }
        let dst = &mut self.data[from..end];
        // SAFETY: both ranges have `n` bytes and no mapped pointers are exposed.
        unsafe { std::ptr::copy_nonoverlapping(src.cast(), dst.as_mut_ptr(), n) }
    }
    fn resize(&mut self, n: usize) -> Result<()> {
        let old = self.data.len();
        let growing = n.saturating_sub(old);
        if growing > 0 {
            self.budget
                .try_update(Ordering::AcqRel, Ordering::Acquire, |live| {
                    live.checked_add(growing).filter(|v| *v <= LIMIT)
                })
                .map_err(|_| OUT_OF_MEMORY)?;
            if self.data.try_reserve_exact(growing).is_err() {
                self.budget.fetch_sub(growing, Ordering::AcqRel);
                return Err(OUT_OF_MEMORY);
            }
        }
        self.clear_overlays();
        self.gpu_cache = None;
        self.data.resize(n, 0);
        if old > n {
            self.data.shrink_to_fit();
            self.budget.fetch_sub(old - n, Ordering::AcqRel);
        }
        if n != old {
            self.direct_gpu_hits.store(0, Ordering::Relaxed);
            self.wc_gpu_readbacks = 0;
            self.avoid_gpu_overlay = false;
        }
        if n == 0 && !self.cached_staging.is_empty() {
            self.cached_staging = Vec::new();
        }
        Ok(())
    }
}
impl Drop for Bytes {
    fn drop(&mut self) {
        self.budget.fetch_sub(self.data.len(), Ordering::AcqRel);
    }
}
struct StoreCell {
    name: u32,
    deleted: std::sync::atomic::AtomicBool,
    version: std::sync::atomic::AtomicU64,
    dirty: std::sync::atomic::AtomicBool,
    is_static: std::sync::atomic::AtomicBool,
    has_gpu_overlay: std::sync::atomic::AtomicBool,
    inner: Mutex<Bytes>,
}
#[cfg(test)]
impl StoreCell {
    fn try_lock(&self) -> std::sync::TryLockResult<StoreGuard<'_>> {
        self.inner
            .try_lock()
            .map(|mut guard| {
                guard.flush_overlays();
                StoreGuard {
                    cell: self,
                    guard,
                    mutated: false,
                }
            })
            .map_err(|e| match e {
                std::sync::TryLockError::WouldBlock => std::sync::TryLockError::WouldBlock,
                std::sync::TryLockError::Poisoned(p) => {
                    let mut guard = p.into_inner();
                    guard.flush_overlays();
                    std::sync::TryLockError::Poisoned(std::sync::PoisonError::new(StoreGuard {
                        cell: self,
                        guard,
                        mutated: false,
                    }))
                }
            })
    }
}
struct StoreGuard<'a> {
    cell: &'a StoreCell,
    guard: std::sync::MutexGuard<'a, Bytes>,
    mutated: bool,
}
impl std::ops::Deref for StoreGuard<'_> {
    type Target = Bytes;
    #[inline]
    fn deref(&self) -> &Bytes {
        &self.guard
    }
}
impl std::ops::DerefMut for StoreGuard<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Bytes {
        self.mutated = true;
        &mut self.guard
    }
}
impl Drop for StoreGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        if !self.mutated {
            return;
        }
        self.cell
            .version
            .store(self.guard.version, Ordering::Release);
        self.cell.dirty.store(
            self.guard.mapping.is_some() || !self.guard.writes.is_empty(),
            Ordering::Release,
        );
        self.cell
            .is_static
            .store(self.guard.usage == 0x88e4, Ordering::Release);
        self.cell.has_gpu_overlay.store(
            self.guard
                .overlays
                .iter()
                .any(|(_, ov)| matches!(ov, OverlayData::Gpu { .. })),
            Ordering::Release,
        );
    }
}
impl super::objects::LockTarget for StoreCell {
    type Guard<'a> = StoreGuard<'a>;
    #[inline]
    fn acquire(&self) -> StoreGuard<'_> {
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let had_overlays = !guard.overlays.is_empty();
        if had_overlays {
            guard.flush_overlays();
        }
        StoreGuard {
            cell: self,
            guard,
            mutated: had_overlays,
        }
    }
}
/// Acquire a buffer store without materializing pending zero-copy overlays.
/// Callers MUST either read via `find_overlay` or call `flush_overlays` before
/// reading `data`.
#[inline]
fn lock_raw(cell: &StoreCell) -> StoreGuard<'_> {
    StoreGuard {
        cell,
        guard: cell.inner.lock().unwrap_or_else(|p| p.into_inner()),
        mutated: false,
    }
}
type Store = Arc<StoreCell>;

/// A buffer texture retains an object, never a borrowed client pointer or a
/// lookup by reusable name. Keep the byte store private to vertex code.
#[derive(Clone)]
pub(super) struct TextureStore(Store);
impl TextureStore {
    pub(super) fn info(&self) -> (u32, usize) {
        let store = lock(&self.0);
        (store.name, store.data.len())
    }
}
impl Names {
    pub(super) fn texture_store(&self, name: u32) -> Result<TextureStore> {
        self.buffers
            .get(&name)
            .and_then(Clone::clone)
            .map(TextureStore)
            .ok_or(INVALID_OPERATION)
    }
}

#[derive(Default)]
pub(super) struct Names {
    buffers: super::FastMap<Option<Store>>,
    last: u32,
    budget: Arc<AtomicUsize>,
    gpu_budget: Arc<AtomicUsize>,
}
fn reserve_names<T, S: std::hash::BuildHasher>(
    map: &mut HashMap<u32, Option<T>, S>,
    cursor: &mut u32,
    n: usize,
) -> Result<u32> {
    if n == 0 {
        return Ok(0);
    }
    if map.len().saturating_add(n) > 65536 {
        return Err(OUT_OF_MEMORY);
    }
    // ES/compatibility can implicitly create names, including values ahead
    // of our cursor. Find a free interval without replacing those objects.
    let mut next = *cursor;
    let mut free = 0usize;
    while free < n {
        next = next.checked_add(1).ok_or(OUT_OF_MEMORY)?;
        free = if map.contains_key(&next) { 0 } else { free + 1 };
    }
    map.try_reserve(n).map_err(|_| OUT_OF_MEMORY)?;
    let start = next - (n as u32 - 1);
    for key in start..=next {
        map.insert(key, None);
    }
    *cursor = next;
    Ok(start)
}
/// # Safety
/// The output span has room for n generated GLuint names.
unsafe fn generate_local<T, S: std::hash::BuildHasher>(
    map: &mut HashMap<u32, Option<T>, S>,
    last: &mut u32,
    n: i32,
    out: *mut u32,
) -> Result<()> {
    if n < 0 || n > 0 && out.is_null() {
        return Err(INVALID_VALUE);
    }
    let start = reserve_names(map, last, n as usize)?;
    for i in 0..n as usize {
        // SAFETY: the caller provides n slots, possibly unaligned.
        unsafe { out.add(i).write_unaligned(start + i as u32) }
    }
    Ok(())
}
impl Names {
    fn gen_names(&mut self, n: usize) -> Result<u32> {
        reserve_names(&mut self.buffers, &mut self.last, n)
    }
    fn bind(&mut self, k: u32, implicit: bool) -> Result<Option<Store>> {
        if k == 0 {
            return Ok(None);
        }
        if !self.buffers.contains_key(&k) {
            if !implicit {
                return Err(INVALID_OPERATION);
            }
            if self.buffers.len() >= 65536 {
                return Err(OUT_OF_MEMORY);
            }
            self.buffers.try_reserve(1).map_err(|_| OUT_OF_MEMORY)?;
            self.buffers.insert(k, None);
        }
        let slot = self.buffers.get_mut(&k).ok_or(INVALID_OPERATION)?;
        Ok(Some(
            slot.get_or_insert_with(|| {
                Arc::new(StoreCell {
                    name: k,
                    deleted: std::sync::atomic::AtomicBool::new(false),
                    version: std::sync::atomic::AtomicU64::new(0),
                    dirty: std::sync::atomic::AtomicBool::new(false),
                    is_static: std::sync::atomic::AtomicBool::new(true),
                    has_gpu_overlay: std::sync::atomic::AtomicBool::new(false),
                    inner: Mutex::new(Bytes {
                        texels: Default::default(),
                        mapping: None,
                        writes: VecDeque::new(),
                        vector_spare: None,
                        gpu_budget: self.gpu_budget.clone(),
                        name: k,
                        usage: 0x88e4,
                        version: 0,
                        data: Vec::new(),
                        overlays: Vec::new(),
                        overlay_bytes: 0,
                        direct_gpu_hits: std::sync::atomic::AtomicU32::new(0),
                        wc_gpu_readbacks: 0,
                        avoid_gpu_overlay: false,
                        gpu_cache: None,
                        index_ranges: Vec::new(),
                        cached_staging: Vec::new(),
                        budget: self.budget.clone(),
                    }),
                })
            })
            .clone(),
        ))
    }
}
#[derive(Default)]
pub(super) struct Inputs {
    budget: budget::Usage,
    storage: storage::Bindings,
    uniform: storage::uniform::Bindings,
    feedback: feedback::Bindings,
    queries: query::Queries,
    submission_failed: bool,
    flight: Option<stream::Flight>,
    detached: handoff::Queue,
    open_batches: handoff::OpenBatches,
    pending_gl_mips: handoff::PendingMips,
    server_waits: Vec<g31_linux::Fence>,
    had_server_wait: bool,
    recent_fbo_outputs: [u64; 32],
    recent_fbo_cursor: u8,
    client_unit: u32,
    recent: recent::Recent,
    vaos: vao::Arrays,
    array: Option<Store>,
    copy_read: Option<Store>,
    copy_write: Option<Store>,
    pixel_pack: Option<Store>,
    pixel_unpack: Option<Store>,
    texture_buffer: Option<Store>,
    clear: Option<u32>,
    load_dirty: bool,
    reset_zs: bool,
    pub(super) discard_zs: bool,
    clears: Vec<(usize, super::raster::State, u32, [u8; 4])>,
    depth: f32,
    stencil: u8,
    pending: Vec<Packet>,
    has_wide_general: bool,
    pending_written_slots: u8,
    has_logic_or_advanced_blend: bool,
    has_occlusion: bool,
    has_mesh: bool,
    pipeline_splits: u8,
    pipeline_split_fbo: u32,
    // A GPU argument stream can only own a complete, isolated color pass.
    gpu_draw: Option<Box<gpu_draw::Packet>>,
    #[cfg(test)]
    inspect_indirect: bool,
    barriers: Vec<usize>,
    /// Optional off-FBO `glCopyImageSubData` destination coalescing into `pending`.
    pub(super) copy_target: Option<(super::texture::Slot, i32)>,
    /// What was recorded for the bound framebuffer when draws into
    /// `copy_target` began that have to come before it.
    aside: Option<Box<Recording>>,
    /// Small cache of verified fullscreen coverage results for static `GeneralMesh`
    /// grids (e.g. tessellated Producer/Ring quads) under `direct_clip_xy`.
    fullscreen_grid_cache: Vec<FullscreenGridEntry>,
    /// Context-local pool of write-combined GPU slabs for zero-copy streaming
    /// VBO/EBO uploads (`GeneralMesh::new_direct`).
    upload_ring: g31_linux::UploadRing,
    /// Per-lane shared-`FastCache` sibling pools used when multi-threaded apps
    /// spill offscreen passes across dynamically balanced worker lanes `[0, 2, 3]`.
    fbo_mt_pools: [Option<g31_linux::BatchPool>; 4],
}
/// The draws and clears of a pass that has not been submitted.
#[derive(Default)]
struct Recording {
    budget: budget::Usage,
    clear: Option<u32>,
    load_dirty: bool,
    reset_zs: bool,
    discard_zs: bool,
    clears: Vec<(usize, super::raster::State, u32, [u8; 4])>,
    depth: f32,
    stencil: u8,
    pending: Vec<Packet>,
    has_wide_general: bool,
    pending_written_slots: u8,
    has_logic_or_advanced_blend: bool,
    has_occlusion: bool,
    has_mesh: bool,
    pipeline_splits: u8,
    pipeline_split_fbo: u32,
}
impl Inputs {
    /// Exchange what is recorded. Indirect draws and barriers cannot wait, see
    /// `can_defer_blit`.
    fn swap_recording(&mut self, r: &mut Recording) {
        use std::mem::swap;
        debug_assert!(self.gpu_draw.is_none() && self.barriers.is_empty());
        swap(&mut self.budget, &mut r.budget);
        swap(&mut self.clear, &mut r.clear);
        swap(&mut self.load_dirty, &mut r.load_dirty);
        swap(&mut self.reset_zs, &mut r.reset_zs);
        swap(&mut self.discard_zs, &mut r.discard_zs);
        swap(&mut self.clears, &mut r.clears);
        swap(&mut self.depth, &mut r.depth);
        swap(&mut self.stencil, &mut r.stencil);
        swap(&mut self.pending, &mut r.pending);
        swap(&mut self.has_wide_general, &mut r.has_wide_general);
        swap(
            &mut self.pending_written_slots,
            &mut r.pending_written_slots,
        );
        swap(
            &mut self.has_logic_or_advanced_blend,
            &mut r.has_logic_or_advanced_blend,
        );
        swap(&mut self.has_occlusion, &mut r.has_occlusion);
        swap(&mut self.has_mesh, &mut r.has_mesh);
        swap(&mut self.pipeline_splits, &mut r.pipeline_splits);
        swap(&mut self.pipeline_split_fbo, &mut r.pipeline_split_fbo);
    }
}
struct FullscreenGridEntry {
    mesh: std::sync::Weak<g31_linux::GeneralMesh>,
    slot: u8,
    keeps_ccw: bool,
    keeps_cw: bool,
    covers: bool,
}
type FlatWords = Vec<[[u32; 1]; 3]>;
type ExtraStreams = Vec<[[[f32; 4]; 3]; 3]>;
/// One draw. A pass can have thousands, so that most of them are only this
/// and share all state that has not changed since the draw before.
struct Packet {
    state: Recorded,
    raster: Arc<super::raster::Captured>,
    // Primitive restart does not reset the ID. Each new instance does.
    per_instance: usize,
    general_mesh: Option<indexed::GeneralCapture>,
    rare: Option<Box<Rare>>,
}
/// What only some draws have. Packets hand out references to it, or to
/// `Rare::NONE`.
struct Rare {
    // Half-open bounds of an internal, opaque replacement. Ordinary draws
    // and all user-supplied shaders leave this unset.
    copy_rect: Option<[i32; 4]>,
    // Bind once to this Begin/End generation. A reusable query name
    // must never redirect packets recorded before a restart or deletion.
    occlusion: Option<query::Occlusion>,
    generated: Option<Box<geometry::Generated>>,
    edges: polygon::Edges,
    uv: Option<Vec<[[f32; 2]; 3]>>,
    vertices: Vec<[[f32; 2]; 3]>,
    position_z: Option<Vec<[f32; 3]>>,
    position_w: Option<Vec<[f32; 3]>>,
    colors: Option<Vec<[[f32; 4]; 3]>>,
    flat_integer: Option<FlatWords>,
    extra: Option<ExtraStreams>,
    indexed: Option<Box<indexed::Capture>>,
}
impl Rare {
    const NONE: Self = Self {
        copy_rect: None,
        occlusion: None,
        generated: None,
        edges: polygon::Edges::Uniform(7),
        uv: None,
        vertices: Vec::new(),
        position_z: None,
        position_w: None,
        colors: None,
        flat_integer: None,
        extra: None,
        indexed: None,
    };
    /// Of a mesh that is drawn now.
    fn for_query(inputs: &Inputs) -> Option<Box<Self>> {
        let occlusion = inputs.queries.occlusion()?;
        Some(Box::new(Self {
            occlusion: Some(occlusion),
            ..Self::NONE
        }))
    }
}
impl std::ops::Deref for Packet {
    type Target = Rare;
    #[inline]
    fn deref(&self) -> &Rare {
        static NONE: Rare = Rare::NONE;
        self.rare.as_deref().unwrap_or(&NONE)
    }
}
impl std::ops::DerefMut for Packet {
    fn deref_mut(&mut self) -> &mut Rare {
        self.rare.get_or_insert_with(|| Box::new(Rare::NONE))
    }
}
impl Packet {
    fn with(
        state: Recorded,
        raster: Arc<super::raster::Captured>,
        per_instance: usize,
        rare: Rare,
    ) -> Self {
        Self {
            state,
            raster,
            per_instance,
            general_mesh: None,
            rare: Some(Box::new(rare)),
        }
    }
    #[inline]
    pub(super) fn blend0(&self) -> g31_linux::BlendMode {
        self.raster.slot0_blend()
    }
    pub(super) fn blends(&self) -> &[g31_linux::BlendMode; 8] {
        self.raster.all_blends()
    }
    fn mesh(&self) -> bool {
        self.general_mesh.is_some() || self.extra.is_some() || self.indexed.is_some()
    }
    fn primitives(&self) -> usize {
        if let Some(gm) = &self.general_mesh {
            return gm.mesh.triangles();
        }
        if let Some(indexed) = &self.indexed {
            return indexed.mesh.triangles();
        }
        self.generated
            .as_ref()
            .map_or(self.vertices.len(), |g| g.capacity)
    }
    fn triangle_state(
        &self,
        index: usize,
        mut state: g31_linux::RasterState,
    ) -> g31_linux::RasterState {
        state.uv = self.uv.as_ref().map(|uv| uv[index]);
        state.position_z = self.position_z.as_ref().map(|z| z[index]);
        state.position_w = self.position_w.as_ref().map(|w| w[index]);
        state.colors = self.colors.as_ref().map(|colors| colors[index]);
        state
    }
}
impl Inputs {
    pub(super) fn record_fbo_output(&mut self, id: u64) {
        if id == 0 || self.recent_fbo_outputs.contains(&id) {
            return;
        }
        let idx = usize::from(self.recent_fbo_cursor) & 31;
        self.recent_fbo_outputs[idx] = id;
        self.recent_fbo_cursor = self.recent_fbo_cursor.wrapping_add(1);
    }
    pub(super) fn is_recent_fbo(&self, id: u64) -> bool {
        id != 0 && self.recent_fbo_outputs.contains(&id)
    }
    #[cfg(test)]
    pub(in crate::gl) fn pending_edges(&self) -> Vec<u8> {
        self.pending
            .iter()
            .flat_map(|packet| (0..packet.primitives()).map(|i| packet.edges.at(i)))
            .collect()
    }
    pub(in crate::gl) fn record_generated(&mut self, n: usize) {
        self.queries.record(n, 0)
    }
    fn target(&mut self, target: u32, client: Client) -> Result<&mut Option<Store>> {
        match target {
            ARRAY => Ok(&mut self.array),
            feedback::BUFFER => Ok(&mut self.feedback.generic),
            ELEMENT => Ok(&mut self.vaos.active_mut()?.element),
            0x8f36 => Ok(&mut self.copy_read),
            0x8f37 => Ok(&mut self.copy_write),
            0x88eb => Ok(&mut self.pixel_pack),
            0x88ec => Ok(&mut self.pixel_unpack),
            0x8c2a => Ok(&mut self.texture_buffer),
            storage::uniform::TARGET => Ok(&mut self.uniform.generic),
            storage::SHADER if client == Client::Es => Ok(&mut self.storage.generic),
            storage::INDIRECT if client == Client::Es => Ok(&mut self.storage.indirect),
            storage::DRAW if client == Client::Es => Ok(&mut self.storage.draw),
            _ => Err(INVALID_ENUM),
        }
    }
    fn forget(&mut self, store: &Store) {
        let forget = |slot: &mut Option<Store>| {
            if slot.as_ref().is_some_and(|s| Arc::ptr_eq(s, store)) {
                *slot = None;
            }
        };
        forget(&mut self.array);
        forget(&mut self.copy_read);
        forget(&mut self.copy_write);
        forget(&mut self.pixel_pack);
        forget(&mut self.pixel_unpack);
        forget(&mut self.texture_buffer);
        self.storage.forget(store);
        self.uniform.forget(store);
        self.feedback.forget(store);
        if let Ok(array) = self.vaos.active_mut() {
            forget(&mut array.element);
            for attribute in array
                .attrs
                .iter_mut()
                .chain(array.conventional.values_mut())
            {
                forget(&mut attribute.buffer)
            }
        }
    }
    #[cfg(test)]
    fn capture(
        &self,
        first: usize,
        count: usize,
        index: Option<(usize, usize)>,
    ) -> Result<Vec<[[f32; 2]; 3]>> {
        // SAFETY: these unit fixtures use only buffer-backed data.
        unsafe {
            let order = vao::VertexOrder::new(&self.vaos, first, count, index, 1, 0)?;
            self.vaos.gather(0, &order)
        }
    }
}
fn number(slot: &Option<Store>) -> i32 {
    slot.as_ref().map_or(0, |store| lock(store).name as i32)
}
pub(super) fn integer(c: &Binding, name: u32) -> Result<i32> {
    match name {
        0x8c8f | 0x8c89 | 0x8f9d | 0x8f9e | 0x8d69 | 0x8c80 | 0x8c8a | 0x8c8b | 0x8e23..=0x8e25 => {
            c.inputs.feedback.integer(c.client, name)
        }
        0x85b5 => Ok(c.inputs.vaos.bound as i32),
        0x8869 => Ok(MAX_ATTRIBS as i32),
        0x8894 => Ok(number(&c.inputs.array)),
        0x8895 => Ok(number(&c.inputs.vaos.active()?.element)),
        0x8f36 => Ok(number(&c.inputs.copy_read)),
        0x8f37 => Ok(number(&c.inputs.copy_write)),
        0x88ed => Ok(number(&c.inputs.pixel_pack)),
        0x88ef => Ok(number(&c.inputs.pixel_unpack)),
        0x8c2a => Ok(number(&c.inputs.texture_buffer)),
        0x8a28 | 0x8a2f | 0x8a30 | 0x8a34 => storage::uniform::integer(c, name),
        _ if c.client == Client::Es => storage::integer(c, name),
        _ if c.compatibility => vao::conventional::integer(c, name),
        _ => Err(INVALID_ENUM),
    }
}

fn pixel_range<T>(
    store: &Store,
    offset: usize,
    bytes: usize,
    f: impl FnOnce(&mut [u8]) -> Result<T>,
) -> Result<T> {
    let mut storage = lock(store);
    if storage.mapping.is_some() {
        return Err(INVALID_OPERATION);
    }
    let end = offset
        .checked_add(bytes)
        .filter(|v| *v <= storage.data.len())
        .ok_or(INVALID_OPERATION)?;
    storage.sync_range(offset..end)?;
    f(&mut storage.data[offset..end])
}

#[inline]
pub(super) fn has_pack_buffer(c: &Binding) -> bool {
    c.inputs.pixel_pack.is_some()
}

pub(super) fn with_pack<T>(
    c: &Binding,
    f: impl FnOnce(Option<&mut [u8]>) -> Result<T>,
) -> Result<T> {
    let Some(store) = &c.inputs.pixel_pack else {
        return f(None);
    };
    let mut bytes = storage::readable(store)?;
    bytes.bump();
    f(Some(&mut bytes.data))
}

pub(super) fn has_unpack(c: &Binding) -> bool {
    c.inputs.pixel_unpack.is_some()
}

/// Borrow a GL upload span through the texture copy. With no PBO the GL
/// caller supplies the storage, including null for uninitialized images.
pub(super) fn unpack<T>(
    c: &Binding,
    offset: usize,
    bytes: usize,
    f: impl FnOnce(*const c_void) -> Result<T>,
) -> Result<T> {
    match &c.inputs.pixel_unpack {
        Some(store) => pixel_range(store, offset, bytes, |span| f(span.as_ptr().cast())),
        None => f(std::ptr::with_exposed_provenance(offset)),
    }
}

unsafe extern "C" fn generate(n: i32, out: *mut u32) {
    command(|c| {
        if n < 0 || (n > 0 && out.is_null()) {
            return Err(INVALID_VALUE);
        }
        let start = lock(&c.objects).buffers.gen_names(n as usize)?;
        // SAFETY: caller supplies a writable array of n buffer names.
        for i in 0..n {
            unsafe { out.add(i as usize).write(start + i as u32) }
        }
        Ok(())
    })
}
extern "C" fn is_buffer(k: u32) -> u8 {
    command(|c| {
        Ok(lock(&c.objects)
            .buffers
            .buffers
            .get(&k)
            .is_some_and(Option::is_some) as u8)
    })
}
extern "C" fn bind_buffer(target: u32, name: u32) {
    vertices(|c| {
        if target == ELEMENT {
            vao::require(c)?
        }
        let implicit = c.client == Client::Es || c.compatibility;
        let slot = c.inputs.target(target, c.client)?;
        if name == 0 {
            *slot = None;
            return Ok(());
        }
        if slot
            .as_ref()
            .is_some_and(|s| s.name == name && !s.deleted.load(Ordering::Acquire))
        {
            return Ok(());
        }
        *slot = lock(&c.objects).buffers.bind(name, implicit)?;
        Ok(())
    })
}
unsafe extern "C" fn delete(n: i32, keys: *const u32) {
    command(|c| {
        if n < 0 || (n > 0 && keys.is_null()) {
            return Err(INVALID_VALUE);
        }
        let mut group = lock(&c.objects);
        // The supplied array can itself be a mapping of any deleted buffer.
        // Hold unique stores until the last name has been read. Duplicate
        // and unknown names cannot allocate beyond the live name table.
        let mut removed = Vec::new();
        removed
            .try_reserve_exact((n as usize).min(group.buffers.buffers.len()))
            .map_err(|_| OUT_OF_MEMORY)?;
        for i in 0..n as usize {
            // SAFETY: caller supplied n readable names.
            let key = unsafe { keys.add(i).read() };
            if let Some(store) = group.buffers.buffers.remove(&key) {
                group.buffers.last = group.buffers.last.min(key - 1);
                if let Some(store) = store {
                    store.deleted.store(true, Ordering::Release);
                    removed.push(store);
                }
            }
        }
        for store in removed {
            // Inactive VAOs retain the automatic unmap's resulting bytes.
            {
                let mut b = lock_raw(&store);
                if b.mapping.is_some() {
                    let _ = b.unmap();
                }
                b.gpu_cache = None;
            }
            c.inputs.forget(&store);
        }
        Ok(())
    })
}
unsafe extern "C" fn data(target: u32, size: isize, src: *const c_void, usage: u32) {
    vertices(|c| {
        if !matches!(usage,0x88e0..=0x88e2|0x88e4..=0x88e6|0x88e8..=0x88ea) {
            return Err(INVALID_ENUM);
        }
        let n = usize::try_from(size).map_err(|_| INVALID_VALUE)?;
        let store = c
            .inputs
            .target(target, c.client)?
            .clone()
            .ok_or(INVALID_OPERATION)?;
        let mut b = lock_raw(&store);
        b.resize(n)?;
        // BufferData replaces all bytes. The dispatching context still
        // retains any old output until glFinish or normal retirement.
        b.writes.clear();
        // A superseded compute output of the old size is never reused.
        b.vector_spare = None;
        b.usage = usage;
        if src.is_null() {
            // GL leaves `data(NULL)` contents undefined; `resize` already
            // zero-extended any growth. Skip re-zeroing dynamic/stream buffers
            // to avoid multi-megabyte memset on per-frame orphaning (bytes are
            // strictly this buffer's own prior data).
            if usage == 0x88e4 {
                b.data.fill(0);
            }
        } else if n > 0 {
            let mut written_gpu = false;
            if !cfg!(any(test, debug_assertions))
                && !indexed::strict_audit()
                && !b.avoid_gpu_overlay
                && usage != 0x88e4
                && matches!(target, ARRAY | ELEMENT)
                && (GPU_OVERLAY_MIN_BYTES..=OVERLAY_MAX_BYTES).contains(&n)
                && let Some(device) = c.frames.device.as_ref()
            {
                // SAFETY: caller supplied a readable byte span of length `n`.
                let src_slice = unsafe { std::slice::from_raw_parts(src.cast::<u8>(), n) };
                if let Some((bo, gpu_off)) = c.inputs.upload_ring.alloc_write(device, src_slice) {
                    let keep_cpu = (target == ARRAY && n <= 4096)
                        || (!handoff::mt_app_heavy() && target == ELEMENT && n <= 131_072);
                    let cpu =
                        if keep_cpu && let Ok(mut v) = g31_linux::GeneralMesh::take_staged_buf(n) {
                            v.extend_from_slice(src_slice);
                            Some(g31_linux::SharedBuf::from_vec(v))
                        } else {
                            None
                        };
                    b.push_fresh_gpu_overlay(0, bo, gpu_off, n, cpu);
                    written_gpu = true;
                }
            }
            if !written_gpu {
                if usage != 0x88e4
                    && (OVERLAY_MIN_BYTES..=OVERLAY_MAX_BYTES).contains(&n)
                    && let Ok(mut v) = g31_linux::GeneralMesh::take_staged_buf(n)
                {
                    // SAFETY: the source is a caller-owned byte span. Retain the
                    // previous mapping through this copy in case src aliases it.
                    unsafe {
                        std::ptr::copy_nonoverlapping(src.cast::<u8>(), v.as_mut_ptr(), n);
                        v.set_len(n);
                    }
                    b.push_fresh_overlay(0, v);
                } else {
                    // SAFETY: the source is a caller-owned byte span. Retain the
                    // previous mapping through this copy in case src aliases it.
                    unsafe { std::ptr::copy_nonoverlapping(src.cast(), b.data.as_mut_ptr(), n) }
                }
            }
        }
        b.mapping = None;
        b.bump();
        Ok(())
    });
}
unsafe extern "C" fn subdata(target: u32, offset: isize, size: isize, src: *const c_void) {
    vertices(|c| {
        let n = usize::try_from(size).map_err(|_| INVALID_VALUE)?;
        let from = usize::try_from(offset).map_err(|_| INVALID_VALUE)?;
        let store = c
            .inputs
            .target(target, c.client)?
            .clone()
            .ok_or(INVALID_OPERATION)?;
        let mut b = lock_raw(&store);
        if b.mapping.is_some() {
            return Err(INVALID_OPERATION);
        }
        let end = from
            .checked_add(n)
            .filter(|end| *end <= b.data.len())
            .ok_or(INVALID_VALUE)?;
        if n > 0 {
            if src.is_null() {
                return Err(INVALID_VALUE);
            }
            b.sync_range(from..end)?;
            let gpu = if !cfg!(any(test, debug_assertions))
                && !indexed::strict_audit()
                && !b.avoid_gpu_overlay
                && b.usage != 0x88e4
                && matches!(target, ARRAY | ELEMENT)
            {
                let keep_cpu = (target == ARRAY && n <= 4096)
                    || (!handoff::mt_app_heavy() && target == ELEMENT && n <= 131_072);
                c.frames
                    .device
                    .as_ref()
                    .map(|dev| (dev, &mut c.inputs.upload_ring, keep_cpu))
            } else {
                None
            };
            // SAFETY: both ranges have n bytes and no mapped pointers are exposed.
            unsafe { b.write_subdata_gpu(from, src, n, gpu) };
            b.bump();
        }
        Ok(())
    });
}
unsafe extern "C" fn attribute(
    index: u32,
    size: i32,
    ty: u32,
    normalized: u8,
    stride: i32,
    pointer: *const c_void,
) {
    vao::set(
        index,
        vao::Format {
            size,
            ty,
            normalized: normalized != 0,
            integer: false,
        },
        stride,
        pointer as usize,
    )
}
extern "C" fn enabled(index: u32) {
    vao::enable(index, true)
}
extern "C" fn disabled(index: u32) {
    vao::enable(index, false)
}
fn admit_blit(c: &Binding, n: usize) -> Result<()> {
    if c.inputs.submission_failed || pending_indirect(c) {
        return Err(INVALID_OPERATION);
    }
    if c.inputs.copy_target.is_none() {
        c.frames.require_draw()?;
    }
    c.inputs.budget.check_count(n)
}
/// Record draws into `level` of a texture. What is recorded already goes on
/// afterwards, and must not depend on the order.
pub(super) fn begin_copy_target(c: &mut Binding, slot: super::texture::Slot, level: i32) {
    debug_assert!(c.inputs.copy_target.is_none() && c.inputs.aside.is_none());
    if c.inputs.has_work() {
        let mut aside = Box::<Recording>::default();
        c.inputs.swap_recording(&mut aside);
        c.inputs.aside = Some(aside);
    }
    c.inputs.copy_target = Some((slot, level));
}
pub(super) fn flush_copy_target(c: &mut Binding, async_ok: bool) -> Result<()> {
    let Some((slot, level)) = c.inputs.copy_target.take() else {
        return Ok(());
    };
    let result = submit_copy_target(c, slot, level, async_ok);
    if let Some(mut aside) = c.inputs.aside.take() {
        // Whatever became of the draws into the texture, they are gone.
        c.inputs.discard_packets();
        c.inputs.swap_recording(&mut aside);
    }
    result
}
fn submit_copy_target(
    c: &mut Binding,
    slot: super::texture::Slot,
    level: i32,
    async_ok: bool,
) -> Result<()> {
    if !c.inputs.has_work() {
        return Ok(());
    }
    if lost(c) {
        return Err(0x507);
    }
    let device = c.frames.device.as_ref().ok_or(INVALID_OPERATION)?.clone();
    let plane = super::texture::render_target(&slot, level, &device)?;
    let mut colors: super::framebuffer::Colors = Default::default();
    colors[0] = Some(plane);
    if async_ok
        && !cfg!(any(test, debug_assertions))
        && c.fbo_handoff != handoff::Mode::Off
        && handoff::eligible(c)
    {
        handoff::prior_fbo(c)?;
        match handoff::submit(c, &device, &colors, None) {
            0 => return Ok(()),
            -1 => return Err(0x507),
            g31_abi::NO_MEMORY => return Err(OUT_OF_MEMORY),
            g31_abi::FRAME_DECLINED => {}
            _ => return Err(INVALID_OPERATION),
        }
    }
    match flush_bound(c, &device, &colors, None, false) {
        0 => Ok(()),
        -1 => Err(0x507),
        g31_abi::NO_MEMORY => Err(OUT_OF_MEMORY),
        _ => Err(INVALID_OPERATION),
    }
}
#[inline]
fn admit_draw_slots(c: &mut Binding, n: usize) -> Result<u8> {
    if c.inputs.copy_target.is_some() {
        flush_copy_target(c, true)?;
    }
    c.inputs.discard_zs = false;
    c.raster.ensure_blend_cache();
    if c.inputs.submission_failed || pending_indirect(c) {
        return Err(INVALID_OPERATION);
    }
    let (selected, draw_slots) = c.frames.require_draw_slots()?;
    if c.raster.dual_blend() && selected & !1 != 0 {
        return Err(INVALID_OPERATION);
    }
    c.inputs.budget.check_count(n)?;
    Ok(draw_slots)
}
fn admit(c: &mut Binding, n: usize) -> Result<()> {
    admit_draw_slots(c, n).map(|_| ())
}

/// Append one immutable capture. Programmable and compatibility draws
/// consume the same attachment checks and per-pass triangle budget.
#[allow(
    clippy::too_many_arguments,
    reason = "All streams must be captured with the same primitive and program"
)]
fn append(
    c: &mut Binding,
    class: u32,
    edges: polygon::Edges,
    state: Recorded,
    vertices: Vec<[[f32; 2]; 3]>,
    uv: Option<Vec<[[f32; 2]; 3]>>,
    position_z: Option<Vec<[f32; 3]>>,
    position_w: Option<Vec<[f32; 3]>>,
    colors: Option<Vec<[[f32; 4]; 3]>>,
    flat_integer: Option<FlatWords>,
    extra: Option<ExtraStreams>,
) -> Result<()> {
    let expects_extra = state.program.four_attributes().is_some()
        || (state.program.is_general() && state.program.general_attributes().len() > 1);
    if extra.is_some() != expects_extra
        || extra.as_ref().is_some_and(|arrays| {
            arrays.len() != vertices.len()
                || arrays
                    .iter()
                    .flatten()
                    .flatten()
                    .flatten()
                    .any(|x| !x.is_finite())
        })
    {
        return Err(INVALID_OPERATION);
    }
    if uv
        .as_ref()
        .is_some_and(|coords| coords.len() != vertices.len())
        || uv.is_some() != state.program.uv_attribute().is_some()
        || position_z
            .as_ref()
            .is_some_and(|v| v.len() != vertices.len())
        || position_z.is_some() != (state.program.position_components() >= 3)
        || position_w
            .as_ref()
            .is_some_and(|v| v.len() != vertices.len())
        || position_w.is_some() != (state.program.position_components() == 4)
        || colors.as_ref().is_some_and(|v| v.len() != vertices.len())
        || colors.is_some() != state.program.color_attribute().is_some()
        || flat_integer
            .as_ref()
            .is_some_and(|v| v.len() != vertices.len())
        || flat_integer.is_some() != state.program.flat_integer_attribute().is_some()
    {
        return Err(INVALID_OPERATION);
    }
    if vertices.is_empty() {
        return Ok(());
    }
    admit(c, vertices.len())?;
    if vertices
        .iter()
        .chain(uv.iter().flatten())
        .flatten()
        .flatten()
        .chain(position_z.iter().flatten().flatten())
        .chain(position_w.iter().flatten().flatten())
        .chain(colors.iter().flatten().flatten().flatten())
        .any(|v| !v.is_finite())
    {
        return Err(INVALID_OPERATION);
    }
    let active = c.frames.draw_slots() & state.program.written_colors();
    let raster = c
        .raster
        .for_primitive(c.client, class, state.program.writes_point_size())?
        .with_secondary(state.program.dual_source())
        .routed(active);
    let count = vertices.len();
    let rare = Rare {
        occlusion: c.inputs.queries.occlusion(),
        edges,
        vertices,
        uv,
        position_z,
        position_w,
        colors,
        flat_integer,
        extra,
        ..Rare::NONE
    };
    let raster = c.inputs.share_raster(raster);
    enqueue(c, Packet::with(state, raster, count, rare))
}

fn enqueue(c: &mut Binding, packet: Packet) -> Result<()> {
    let page = c
        .frames
        .device
        .as_ref()
        .map_or(4096, |d| d.info().page_size as usize);
    if packet.raster.uses_stencil() {
        c.frames.set_stencil_dirty(true);
    }
    c.inputs.push_packet(packet, page)
}

/// Resolve server waits and drain storage/compute producers, as a terminal
/// framebuffer flush would, before a synchronous transfer job reads memory.
pub(super) fn settle_producers(c: &mut Binding) -> Result<()> {
    storage::progress(c, true)
}

pub(super) fn can_defer_blit(c: &Binding) -> bool {
    !c.inputs.submission_failed
        && c.inputs.flight.is_none()
        && !c.inputs.feedback_running()
        && c.inputs.queries.can_detach()
        && c.inputs.gpu_draw.is_none()
        && !c.inputs.observed()
        && c.inputs.barriers.is_empty()
}

pub(super) fn can_record_resolve(c: &Binding) -> bool {
    // A detached producer of the layers is chained or drained by the
    // destination pass, exactly like any other sampled FBO output.
    let chained = !cfg!(any(test, debug_assertions)) && c.fbo_handoff == handoff::Mode::Pair;
    !has_work(c)
        && (chained || !handoff::pending(c))
        && c.inputs.server_waits.is_empty()
        && !c.trace_lists
        && !c.force_tile_rows
        && c.packed_triangles
        && !indexed::strict_audit()
}

/// A full resolve is a color draw on a single-sampled target. Leave the
/// original MSAA samples intact, just as in the standalone four-fetch path.
pub(super) fn enqueue_resolve(
    c: &mut Binding,
    program: Arc<g31_compiler::graphics::Program>,
    [layer0, layer1, layer2, layer3]: [super::texture::Sample; 4],
    [w, h]: [u32; 2],
) -> Result<()> {
    admit_blit(c, 1)?;
    let area = [0, 0, w as i32, h as i32];
    let raster = super::raster::State::for_blit(area, true).routed(1);
    let source = super::objects::Source {
        program,
        locations: [0; 4],
        all_locations: [0; MAX_INPUTS],
        texture: Some(layer0),
        second_texture: Some(Box::new(layer1)),
        extra_textures: vec![layer2, layer3],
        texel_extent: None,
    };
    let state = Recorded::new(source, super::objects::SmallValues::new());
    let rare = Rare {
        copy_rect: Some(area),
        vertices: vec![[[-1., -1.], [3., -1.], [-1., 3.]]],
        ..Rare::NONE
    };
    enqueue(c, Packet::with(state, raster.captured(), 1, rare))?;
    c.inputs.clear = Some(0);
    c.inputs.load_dirty = true;
    Ok(())
}

pub(super) fn enqueue_blit_quad(
    c: &mut Binding,
    program: Arc<g31_compiler::graphics::Program>,
    sample: super::texture::Sample,
    area: [i32; 4],
    uv: [[f32; 2]; 4],
    full: bool,
) -> Result<()> {
    admit_blit(c, 2)?;
    if full && c.inputs.pending.is_empty() && c.inputs.clears.is_empty() {
        c.inputs.clear = Some(0);
        c.inputs.load_dirty = true;
    }
    let raster = super::raster::State::for_blit_single(area, full);
    let source = super::objects::Source {
        program,
        locations: [0, 1, 0, 0],
        all_locations: super::locations([0, 1]),
        texture: Some(sample),
        second_texture: None,
        extra_textures: Vec::new(),
        texel_extent: None,
    };
    let state = Recorded::new(source, super::objects::SmallValues::new());
    let single_tri = !cfg!(any(test, debug_assertions))
        && (uv[0][0] + uv[3][0] - uv[1][0] - uv[2][0]).abs() <= 1e-6
        && (uv[0][1] + uv[3][1] - uv[1][1] - uv[2][1]).abs() <= 1e-6;
    let (per_instance, uv_tris, vertices) = if single_tri {
        let u1 = [
            uv[0][0] + 2.0 * (uv[1][0] - uv[0][0]),
            uv[0][1] + 2.0 * (uv[1][1] - uv[0][1]),
        ];
        let u2 = [
            uv[0][0] + 2.0 * (uv[2][0] - uv[0][0]),
            uv[0][1] + 2.0 * (uv[2][1] - uv[0][1]),
        ];
        (
            1,
            vec![[uv[0], u1, u2]],
            vec![[[-1.0, -1.0], [3.0, -1.0], [-1.0, 3.0]]],
        )
    } else {
        (
            2,
            vec![[uv[0], uv[1], uv[2]], [uv[1], uv[3], uv[2]]],
            vec![
                [[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0]],
                [[1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
            ],
        )
    };
    let [x, y, w, h] = area;
    let rare = Rare {
        copy_rect: Some([
            x,
            y,
            x.checked_add(w).ok_or(INVALID_VALUE)?,
            y.checked_add(h).ok_or(INVALID_VALUE)?,
        ]),
        uv: Some(uv_tris),
        vertices,
        ..Rare::NONE
    };
    enqueue(
        c,
        Packet::with(state, raster.captured(), per_instance, rare),
    )
}

/// Promote leading inline clears (`at == 0`) whose scissor covers the full
/// attachment extent into hardware FBD load-op clears (`clear` / `reset_zs`).
/// `clear_bound` conservatively defers any scissored clear because the bound
/// target size is finalized at submission time.
pub(super) fn try_promote_leading_clear(
    c: &mut Binding,
    colors: &super::framebuffer::Colors,
    flip_y: bool,
    depth: Option<&super::framebuffer::Plane>,
) {
    if cfg!(any(test, debug_assertions))
        || c.inputs.clears.is_empty()
        || c.inputs.observed()
        || !c.inputs.barriers.is_empty()
        || c.inputs.gpu_draw.is_some()
    {
        return;
    }
    let Some(dst) = colors.iter().flatten().next() else {
        return;
    };
    if dst.samples != 0 || !colors.iter().flatten().all(|p| p.size == dst.size) {
        return;
    }
    let slots = colors
        .iter()
        .enumerate()
        .fold(0u8, |mask, (i, p)| mask | (u8::from(p.is_some()) << i));
    let zs_attached = if flip_y {
        c.frames.default_zs
    } else {
        depth.is_some()
    };
    let (has_depth, has_stencil) = c.frames.aspects();
    let full_zs_view = c.frames.full_zs_view();
    while let Some(&(at, ref state, mask, rgba)) = c.inputs.clears.first() {
        if at != 0 || !state.covers_full_scissor(dst.size) {
            break;
        }
        let mut rem = mask;
        if rem & 0x4000 != 0 && state.full_color_mask(slots) {
            c.inputs.clear = Some(u32::from_le_bytes(rgba));
            c.inputs.load_dirty = true;
            rem &= !0x4000;
        }
        if !zs_attached {
            rem &= !0x500;
        } else if rem & 0x500 != 0 {
            if rem & 0x100 != 0 && !state.depth_write() {
                rem &= !0x100;
            }
            if rem & 0x400 != 0 && state.stencil_write_mask() == 0 {
                rem &= !0x400;
            }
            let zs_mask = rem & 0x500;
            let whole_bytes = zs_mask & 0x400 == 0 || state.stencil_write_mask() == 0xff;
            if zs_mask != 0 && full_zs_view && whole_bytes {
                // The pass can start with one value everywhere if that is
                // also known for the aspect that this clear leaves alone.
                let before = if c.inputs.reset_zs {
                    Some((c.inputs.depth, c.inputs.stencil))
                } else {
                    uniform_zs(c, depth, flip_y)
                };
                let (d_val, s_val) = state.ds_clear();
                let new_depth = if zs_mask & 0x100 != 0 || !has_depth {
                    Some(d_val)
                } else {
                    before.map(|(d, _)| d)
                };
                let new_stencil = if zs_mask & 0x400 != 0 || !has_stencil {
                    Some(s_val)
                } else {
                    let clean = || c.frames.stencil_clean().then_some(0);
                    before.map(|(_, s)| s).or_else(clean)
                };
                if let (Some(d), Some(s)) = (new_depth, new_stencil) {
                    c.inputs.reset_zs = true;
                    c.inputs.depth = d;
                    c.inputs.stencil = s;
                    rem &= !0x500;
                }
            }
        }
        if rem == 0 {
            c.inputs.remove_leading_clear();
        } else if rem != mask {
            c.inputs.clears[0].2 = rem;
            break;
        } else {
            break;
        }
    }
}

/// TBDR load-op elimination: when a `ColorLoad::Keep` pass begins with an
/// opaque, unclipped, full-viewport draw that covers `[-1, 1]^2` and writes all
/// channels of every active color attachment without `discard`, prior color
/// pixels are completely overwritten and tile preload can be skipped.
pub(super) fn try_promote_fullscreen_clear(c: &mut Binding, colors: &super::framebuffer::Colors) {
    if cfg!(any(test, debug_assertions))
        || c.inputs.clear.is_some()
        || !c.inputs.clears.is_empty()
        || c.inputs.pending.is_empty()
        || c.inputs.observed()
        || c.inputs.gpu_draw.is_some()
    {
        return;
    }
    let Some(dst) = colors.iter().flatten().next() else {
        return;
    };
    let slots = colors
        .iter()
        .enumerate()
        .fold(0u8, |mask, (i, p)| mask | (u8::from(p.is_some()) << i));
    if slots == 0 || dst.samples != 0 {
        return;
    }
    let first = &c.inputs.pending[0];
    let prog = &first.state.program;
    let prims = first.primitives();
    if first.raster.primitive_vertices() != 3
        || !(2..=1024).contains(&prims)
        || !prims.is_multiple_of(2)
        || first.per_instance != prims
        || prog.may_discard()
        || prog.restores_depth()
        || prog.writes_depth()
        || prog.reads_tile()
        || (prog.output_mask() & slots) != slots
        || !first.raster.covers_full_target_geometry(dst.size, slots)
    {
        return;
    }
    if prims > 2 {
        let keeps_ccw = first.raster.keeps_ndc_tri(1.0);
        let keeps_cw = first.raster.keeps_ndc_tri(-1.0);
        if !keeps_ccw && !keeps_cw {
            return;
        }
        let keeps = |area: f32| first.raster.keeps_ndc_tri(area);
        let covered = if prog.direct_clip_xy() {
            if let Some(gm) = &first.general_mesh {
                let mesh_ptr = Arc::as_ptr(&gm.mesh);
                if let Some(hit) = c.inputs.fullscreen_grid_cache.iter().find(|e| {
                    e.mesh.as_ptr() == mesh_ptr
                        && e.slot == 0
                        && e.keeps_ccw == keeps_ccw
                        && e.keeps_cw == keeps_cw
                }) {
                    hit.covers
                } else {
                    let covers = gm.covers_unit_square_grid(0, Some, keeps);
                    c.inputs
                        .fullscreen_grid_cache
                        .retain(|e| e.mesh.strong_count() > 0);
                    if c.inputs.fullscreen_grid_cache.len() >= 8 {
                        c.inputs.fullscreen_grid_cache.remove(0);
                    }
                    c.inputs.fullscreen_grid_cache.push(FullscreenGridEntry {
                        mesh: Arc::downgrade(&gm.mesh),
                        slot: 0,
                        keeps_ccw,
                        keeps_cw,
                        covers,
                    });
                    covers
                }
            } else if first.vertices.len() == prims {
                first.vertices.iter().all(|&t| {
                    let area = (t[1][0] - t[0][0]) * (t[2][1] - t[0][1])
                        - (t[2][0] - t[0][0]) * (t[1][1] - t[0][1]);
                    keeps(area)
                }) && crate::preload::quad_grid_covers_unit_square(&first.vertices)
            } else {
                false
            }
        } else if let Some(aff) = prog.affine_pos2d()
            && aff.z_in_clip(&first.state.values)
        {
            if let Some(gm) = &first.general_mesh {
                gm.covers_unit_square_grid(
                    usize::from(aff.attr),
                    |xy| aff.eval(xy, &first.state.values),
                    keeps,
                )
            } else {
                false
            }
        } else {
            false
        };
        if covered {
            c.inputs.clear = Some(0);
            c.inputs.load_dirty = true;
        }
        return;
    }
    let clip_tris = if prog.direct_clip_xy() {
        if let Some(gm) = &first.general_mesh {
            gm.attr_xy_pair(0)
        } else if first.vertices.len() == 2 {
            Some([first.vertices[0], first.vertices[1]])
        } else {
            None
        }
    } else if let Some(aff) = prog.affine_pos2d()
        && aff.z_in_clip(&first.state.values)
    {
        let raw = if let Some(gm) = &first.general_mesh {
            gm.attr_xy_pair(usize::from(aff.attr))
        } else if aff.attr == 0 && first.vertices.len() == 2 {
            Some([first.vertices[0], first.vertices[1]])
        } else {
            None
        };
        raw.and_then(|tris| {
            let mut out = [[[0.0f32; 2]; 3]; 2];
            for ti in 0..2 {
                for vi in 0..3 {
                    out[ti][vi] = aff.eval(tris[ti][vi], &first.state.values)?;
                }
            }
            Some(out)
        })
    } else if let Some(lin) = prog.linear_pos3d() {
        let raw = if let Some(gm) = &first.general_mesh {
            gm.attr_xyz_pair(usize::from(lin.attr))
        } else if lin.attr == 0 && first.vertices.len() == 2 {
            let mut xyz = [[[0.0f32; 3]; 3]; 2];
            for ti in 0..2 {
                for vi in 0..3 {
                    let z = first
                        .position_z
                        .as_ref()
                        .and_then(|zs| zs.get(ti))
                        .map_or(0.0, |tz| tz[vi]);
                    xyz[ti][vi] = [first.vertices[ti][vi][0], first.vertices[ti][vi][1], z];
                }
            }
            Some(xyz)
        } else {
            None
        };
        raw.and_then(|tris| {
            let mut out = [[[0.0f32; 2]; 3]; 2];
            for ti in 0..2 {
                for vi in 0..3 {
                    let ndc = lin.eval_ndc(tris[ti][vi], &first.state.values)?;
                    if ndc[2].abs() > 1.0 {
                        return None;
                    }
                    out[ti][vi] = [ndc[0], ndc[1]];
                }
            }
            Some(out)
        })
    } else {
        None
    };
    let signed_area = |t: [[f32; 2]; 3]| -> f32 {
        (t[1][0] - t[0][0]) * (t[2][1] - t[0][1]) - (t[2][0] - t[0][0]) * (t[1][1] - t[0][1])
    };
    if let Some(tris) = clip_tris
        && two_tris_cover_unit_square(tris)
        && first.raster.keeps_ndc_tri(signed_area(tris[0]))
        && first.raster.keeps_ndc_tri(signed_area(tris[1]))
    {
        c.inputs.clear = Some(0);
        c.inputs.load_dirty = true;
    }
}

pub(super) type LegacyDraw = (
    u8,
    Recorded,
    [[f32; 2]; 3],
    Option<[[f32; 2]; 3]>,
    Option<[[f32; 4]; 3]>,
);

/// One immutable texture and matrix snapshot for a completed legacy batch.
/// The caller has already assembled winding, current attributes and UVs.
pub(super) fn append_legacy_texture(
    c: &mut Binding,
    state: Recorded,
    vertices: &[super::legacy::Vertex],
) -> Result<()> {
    let (rows, tail) = vertices.as_chunks::<3>();
    if !tail.is_empty() {
        return Err(INVALID_OPERATION);
    }
    let count = rows.len();
    admit(c, count)?;
    c.inputs.check_draw(&state, count, 0)?;
    fn column<T>(len: usize) -> Result<Vec<T>> {
        let mut result = Vec::new();
        result.try_reserve_exact(len).map_err(|_| OUT_OF_MEMORY)?;
        Ok(result)
    }
    let mut points = column(count)?;
    let mut z = column(count)?;
    let mut uv = column(count)?;
    let mut colors = column(count)?;
    let mut masks = column(count)?;
    for tri in rows {
        points.push(tri.map(|v| [v.position[0], v.position[1]]));
        z.push(tri.map(|v| v.position[2]));
        uv.push(tri.map(|v| [v.texcoord[0], v.texcoord[1]]));
        colors.push(tri.map(|v| v.color));
        masks.push(
            tri.iter()
                .enumerate()
                .fold(0, |m, (i, v)| m | (u8::from(v.edge) << i)),
        );
    }
    append(
        c,
        TRIANGLES,
        polygon::Edges::PerPrimitive(masks),
        state,
        points,
        Some(uv),
        Some(z),
        None,
        Some(colors),
        None,
        None,
    )
}

/// Publish all triangles from one compatibility primitive as a unit. A
/// rejected triangle leaves every previously accepted packet untouched.
pub(super) fn append_legacy(c: &mut Binding, class: u32, draws: Vec<LegacyDraw>) -> Result<()> {
    if draws.is_empty() {
        return Ok(());
    }
    admit(c, draws.len())?;
    let previous = c.inputs.pending.len();
    let usage = c.inputs.budget;
    fn single<T>(points: T) -> Result<Vec<T>> {
        let mut data = Vec::new();
        data.try_reserve_exact(1).map_err(|_| OUT_OF_MEMORY)?;
        data.push(points);
        Ok(data)
    }
    let result = draws
        .into_iter()
        .try_for_each(|(edges, state, vertices, uv, colors)| {
            let z = colors.as_ref().map(|_| single([0.; 3])).transpose()?;
            append(
                c,
                class,
                polygon::Edges::Uniform(edges),
                state,
                single(vertices)?,
                uv.map(single).transpose()?,
                z,
                None,
                colors.map(single).transpose()?,
                None,
                None,
            )
        });
    if result.is_err() {
        c.inputs.pending.truncate(previous);
        c.inputs.budget = usage;
        c.inputs.recompute_pending_flags();
    }
    result
}

/// Bounds describe the raw indices before base-vertex addition. They are
/// a hint, never authorization to read outside an index or vertex buffer.
struct IndexRange {
    start: u32,
    end: u32,
    with_base: bool,
}

struct Draw {
    first: i32,
    count: i32,
    index: Option<(usize, usize)>,
    instances: i32,
    base: i32,
    range_hint: Option<(u32, u32)>,
}

/// # Safety
/// Client indices and enabled client arrays, where allowed by the active
/// profile, are readable through return for the requested vertices.
unsafe fn draw(
    mode: u32,
    first: i32,
    count: i32,
    index: Option<(usize, usize)>,
    instances: Option<i32>,
    base: i32,
    range: Option<IndexRange>,
) {
    vertices(|c| {
        // Compatibility display lists forbid the instanced commands,
        // even when the supplied instance count is one.
        if instances.is_some() && c.legacy.compiling() {
            return Err(INVALID_OPERATION);
        }
        if let Some(ref bounds) = range {
            // The 3.1 compatibility profile has DrawRangeElements but
            // does not advertise ARB_draw_elements_base_vertex.
            if bounds.with_base && c.compatibility {
                return Err(INVALID_OPERATION);
            }
            if bounds.end < bounds.start {
                return Err(INVALID_VALUE);
            }
        }
        let draw = Draw {
            first,
            count,
            index,
            instances: instances.unwrap_or(1),
            base,
            range_hint: range.filter(|r| !r.with_base).map(|r| (r.start, r.end)),
        };
        // SAFETY: the call retains all client storage during capture.
        unsafe { draw.record(c, mode) }
    })
}

// A single packed mesh pass is limited by the tiler heap. Crossing that
// boundary with another whole draw would expand the entire queue into
// individual triangles. Reserve the same two triangles per possible LOAD
// as the offscreen worker, without changing the single-draw limits.
fn crosses_mesh_limit(queued: usize, next: usize, keep_color: bool, keep_zs: bool) -> bool {
    let limit = g31_linux::MAX_MESH_PASS_TRIANGLES;
    let capacity = limit - 2 * (usize::from(keep_color) + usize::from(keep_zs));
    queued > 0 && queued <= capacity && next <= limit && next > capacity - queued
}

fn split_mesh_prefix(
    c: &mut Binding,
    next: usize,
    program: &g31_compiler::graphics::Program,
) -> Result<()> {
    let i = &c.inputs;
    let queued = i.operation_count();
    let near_limit = queued.saturating_add(next) > g31_linux::MAX_MESH_PASS_TRIANGLES - 4;
    // A single ordinary-only program would expand all earlier meshes, and a
    // >4-attribute GeneralMesh cannot fall back to unpacked inline storage.
    let incompatible = (queued > g31_linux::MAX_PACKED_PASS_TRIANGLES || i.has_wide_general)
        && !g31_linux::is_packable_program(program);
    if !near_limit && !incompatible && i.pending.len() < 124 {
        return Ok(());
    }
    let fbo_pixels = c
        .frames
        .draw_color_size()
        .map_or(0u64, |[w, h]| u64::from(w) * u64::from(h));
    // Small FBOs (e.g. PSP 480x272 = 130K px, ~1 MiB reload) keep the compact
    // 124-draw split so passes never spill past STACK_DRAWS=128 and overlap
    // worker encoding early. Large FBOs (e.g. 1024x768 = 786K px, ~12 MiB
    // reload) use decaying 260/180/140 splits (max 3) to minimize LPDDR3
    // color+depth reload bandwidth.
    let small_fbo = fbo_pixels > 0 && fbo_pixels <= 262_144;
    let near_draws = if small_fbo {
        i.pending.len() >= 124
    } else {
        i.pending.len() >= g31_linux::MAX_PACKED_DRAWS - 4
    };
    let fbo_name = c.frames.draw_name();
    let split_threshold = if small_fbo {
        None
    } else if i.clear.is_some() {
        Some(260)
    } else if i.pipeline_split_fbo == fbo_name {
        match i.pipeline_splits {
            1 => Some(180),
            2 => Some(140),
            _ => None,
        }
    } else {
        None
    };
    let pipeline_split = !indexed::strict_audit()
        && handoff::mt_app_heavy()
        && split_threshold.is_some_and(|t| i.pending.len() >= t)
        && queued >= 4_500;
    if !(near_limit || near_draws || incompatible || pipeline_split)
        || c.frames.draw_name() == 0
        || c.frames.draw_slots() != 1
        || !matches!(c.fbo_handoff, handoff::Mode::Pair | handoff::Mode::Batch)
        || !c.mesh_lists
        || !c.packed_triangles
        || c.force_tile_rows
        || c.trace_lists
        || indexed::strict_audit()
        || i.copy_target.is_some()
        || i.discard_zs
        || !i.clears.is_empty()
        || !i.server_waits.is_empty()
        || !i.has_mesh
        || !handoff::eligible(c)
    {
        return Ok(());
    }
    let (depth, stencil) = c.frames.aspects();
    if incompatible
        || near_draws
        || pipeline_split
        || crosses_mesh_limit(
            queued,
            next,
            i.clear.is_none(),
            (depth || stencil) && !i.reset_zs,
        )
    {
        let next_splits = if pipeline_split {
            if c.inputs.clear.is_some() {
                1
            } else {
                c.inputs.pipeline_splits.saturating_add(1)
            }
        } else {
            0
        };
        super::framebuffer::finish_mesh_prefix(c)?;
        if pipeline_split && c.inputs.pending.is_empty() {
            c.inputs.pipeline_splits = next_splits;
            c.inputs.pipeline_split_fbo = fbo_name;
        }
    }
    Ok(())
}

#[test]
fn mesh_limit_accounts_for_both_reloads_without_splitting_a_draw() {
    let max = g31_linux::MAX_MESH_PASS_TRIANGLES;
    for (color, zs, extra) in [
        (false, false, 0),
        (true, false, 2),
        (false, true, 2),
        (true, true, 4),
    ] {
        let n = max - extra - 64;
        assert!(!crosses_mesh_limit(n, 64, color, zs));
        assert!(crosses_mesh_limit(n, 65, color, zs));
        assert!(crosses_mesh_limit(max - extra, 1, color, zs));
        assert!(!crosses_mesh_limit(max - extra, 0, color, zs));
        assert!(!crosses_mesh_limit(0, max, color, zs));
        assert!(!crosses_mesh_limit(max, usize::MAX, color, zs));
        assert!(!crosses_mesh_limit(max + 1, 1, color, zs));
    }
}

impl Draw {
    /// # Safety
    /// Every client stream selected by this draw stays readable until return.
    unsafe fn record(self, c: &mut Binding, mode: u32) -> Result<()> {
        if c.repeat.is_some() && self.record_again(c, mode)? {
            return Ok(());
        }
        let Self {
            first,
            count,
            index,
            instances,
            base,
            range_hint,
        } = self;
        if pending_indirect(c) {
            return Err(INVALID_OPERATION);
        }
        if c.inputs.copy_target.is_some() {
            flush_copy_target(c, true)?;
        }
        c.inputs.discard_zs = false;
        if first < 0 || count < 0 || instances < 0 {
            return Err(INVALID_VALUE);
        }
        // Feedback and geometry can submit before a deferred color pass.
        // Neither may overtake the preceding desktop timer marker.
        c.inputs.queries.finish_timers()?;
        if c.compatibility && c.current() == 0 {
            // SAFETY: same client array lifetime as the programmable draw.
            return unsafe {
                vao::conventional::draw(
                    c,
                    mode,
                    first as usize,
                    count as usize,
                    index,
                    instances as usize,
                    base,
                )
            };
        }
        let count = count as usize;
        let instances = instances as usize;
        let restart =
            index.is_some_and(|(_, width)| c.inputs.feedback.restart(c.client, width).is_some());
        let (class, width, primitives) = match mode {
            0 => (0, 1, count),
            1 => (1, 2, count / 2),
            2 => (1, 2, if count >= 2 { count } else { 0 }),
            3 => (1, 2, count.saturating_sub(1)),
            TRIANGLES => (TRIANGLES, 3, count / 3),
            PATCHES if c.client == Client::Es => (
                PATCHES,
                c.patch_vertices as usize,
                count / c.patch_vertices as usize,
            ),
            5 | 6 => (TRIANGLES, 3, count.saturating_sub(2)),
            7 if c.compatibility => (TRIANGLES, 3, count / 4 * 2),
            8 if c.compatibility => (TRIANGLES, 3, (count / 2).saturating_sub(1) * 2),
            9 if c.compatibility => (TRIANGLES, 3, count.saturating_sub(2)),
            _ => return Err(INVALID_ENUM),
        };
        let discard = c.inputs.discard();
        vao::require(c)?;
        c.raster.ensure_blend_cache();
        c.validate_blend()?;
        let geometry = if c.has_geometry() { c.geometry() } else { None };
        if geometry.as_ref().is_some_and(|g| g.patches.is_some()) != (mode == PATCHES)
            || mode != PATCHES
                && geometry
                    .as_ref()
                    .and_then(|g| g.shader.as_ref())
                    .is_some_and(|s| s.input_vertices as usize != width)
        {
            return Err(INVALID_OPERATION);
        }
        c.inputs
            .feedback
            .validate_mode(geometry.as_ref().map_or(class, |g| g.output_class()))?;
        if primitives == 0 || instances == 0 {
            return c.inputs.vaos.validate_empty_draw(index.is_some());
        }
        let count = if !restart && matches!(mode, 1 | TRIANGLES | PATCHES) {
            primitives * width
        } else {
            count
        };
        let maximum = primitives.checked_mul(instances).ok_or(OUT_OF_MEMORY)?;
        if maximum > budget::limit() {
            return Err(OUT_OF_MEMORY);
        }
        let large = count.max(maximum.saturating_mul(width)) > g31_linux::MAX_FEEDBACK_VERTICES;
        if large && (restart || geometry.is_some()) {
            return Err(OUT_OF_MEMORY);
        }
        let draw_slots = if !discard {
            admit_draw_slots(c, if restart { 0 } else { maximum })?
        } else if lost(c) {
            return Err(0x507);
        } else {
            0
        };
        let state = if discard {
            c.record_discard()?
        } else {
            c.record()?
        };
        if !discard && state.program.vertex_only() {
            return Err(INVALID_OPERATION);
        }
        let dense = state.program.four_attributes().is_some();
        let general = state.program.is_general();
        let mesh_attrs: Option<u8> = if general {
            let n = state.program.general_attributes().len();
            (1..=MAX_INPUTS).contains(&n).then_some(n as u8)
        } else if indexed::is_color3(&state.program) {
            Some(3)
        } else if c.mesh_lists
            && !cfg!(any(test, debug_assertions))
            && !indexed::strict_audit()
            && mode == TRIANGLES
            && index.is_some()
            && instances == 1
            && !restart
            && !c.raster.polygon_mode()
            && !c.inputs.feedback_running()
            && state.texture.is_some()
            && state.program.direct_clip_xy()
            && c.inputs.vaos.static_xyuv(state.all_locations, count)
            && g31_linux::GeneralMesh::supports_xyuv(&state.program)
        {
            Some(2)
        } else {
            None
        };
        if dense
            && (mode != TRIANGLES
                || geometry.is_some()
                || c.raster.polygon_mode()
                || c.inputs.feedback_running())
        {
            return Err(INVALID_OPERATION);
        }
        if general
            && (class != TRIANGLES && state.program.general_attributes().len() > 4
                || geometry.is_some()
                || c.raster.polygon_mode()
                || c.inputs.feedback_running())
        {
            return Err(INVALID_OPERATION);
        }
        let flat = state.program.flat_integer_attribute().is_some();
        if flat
            && (!matches!(mode, TRIANGLES | 5 | 6)
                || geometry.is_some()
                || discard
                || c.raster.polygon_mode()
                || c.inputs.feedback_running()
                || !state.program.buffer_sampler()
                || state.program.position_components() != 2)
        {
            return Err(INVALID_OPERATION);
        }
        let restart_key = index.and_then(|(_, width)| c.inputs.feedback.restart(c.client, width));
        let rotations = if matches!(mode, 5 | 6) && c.raster.first_provoking() && !discard {
            primitives.div_ceil(size_of::<usize>())
        } else {
            0
        };
        let scratch = count
            + rotations
            + if mode != TRIANGLES || restart {
                primitives * width
            } else {
                0
            };
        if let Some(attr_count) = mesh_attrs
            && matches!(mode, TRIANGLES | 5 | 6)
            && !discard
            && geometry.is_none()
            && !c.inputs.feedback_running()
            && c.mesh_lists
            && let Some((capture, _static_hit, next_usage)) = indexed::try_cached_general(
                c,
                &state,
                attr_count,
                index,
                first as usize,
                count,
                instances,
                mode,
                restart_key,
                base,
                maximum,
                range_hint,
            )?
        {
            let actual_tris = capture.mesh.triangles();
            let pending_before = c.inputs.pending.len();
            if !cfg!(any(test, debug_assertions))
                && pending_before > 0
                && c.client == Client::Es
                && !restart
            {
                split_mesh_prefix(c, actual_tris, &state.program)?;
            }
            if restart {
                c.inputs.check_draw(&state, actual_tris, scratch)?;
                capture.enqueue(c, state, false)?;
            } else if c.inputs.pending.len() != pending_before {
                capture.enqueue(c, state, true)?;
            } else {
                capture.enqueue_prechecked(c, state, draw_slots, next_usage)?;
            }
            if (general || attr_count == 3)
                && let Some(p) = c.inputs.pending.last()
            {
                let (source, raster) = (p.state.source.clone(), p.raster.clone());
                c.remember(&source, &raster, attr_count);
            }
            return Ok(());
        }
        // Only vertices that stay in their buffers can be more than that.
        if large {
            if instances != 1 || state.program.reads_primitive_id() {
                return Err(OUT_OF_MEMORY);
            }
            // SAFETY: every part reads some of what this draw does.
            return unsafe { self.record_in_parts(c, mode, count) };
        }
        // A packed list charges one entry per assembled primitive, including
        // points and lines. Restart markers make maximum only an upper bound.
        // Capture the program before testing eligibility, and finish the
        // prefix before creating rollback state for this draw.
        if !cfg!(any(test, debug_assertions))
            && !c.inputs.pending.is_empty()
            && c.client == Client::Es
            && !discard
            && !restart
            && geometry.is_none()
        {
            split_mesh_prefix(c, maximum, &state.program)?;
        }
        if !discard && !restart && mode != PATCHES {
            c.inputs.check_draw(&state, maximum, scratch)?
        }
        if mode == 5
            && count == 4
            && index.is_none()
            && instances == 1
            && !discard
            && !restart
            && geometry.is_none()
            && !c.inputs.feedback_running()
            && c.inputs.queries.can_detach()
            && !c.raster.first_provoking()
            && !c.raster.polygon_mode()
            && !general
            && !dense
            && !flat
            && state.program.position_components() == 2
            && state.program.active_attribute().is_some()
            && state.program.active_attribute() != Some(g31_compiler::graphics::COMPAT_VERTEX)
            && state.program.uv_attribute().is_some()
            && state.program.color_attribute().is_none()
        {
            let [position, texture, _, _] = state.locations.map(usize::from);
            // SAFETY: GL draw retains client arrays through capture.
            if let Some((vertices, uv)) = unsafe {
                c.inputs
                    .vaos
                    .gather_strip4_xyuv(position, texture, first as usize)?
            } {
                append(
                    c,
                    TRIANGLES,
                    polygon::Edges::Uniform(7),
                    state,
                    vertices,
                    Some(uv),
                    None,
                    None,
                    None,
                    None,
                    None,
                )?;
                return Ok(());
            }
        }
        if dense
            && mode == TRIANGLES
            && !discard
            && !restart
            && geometry.is_none()
            && !c.inputs.feedback_running()
            && c.indexed_lists
            && let Some(idx_spec) = index
            && instances >= 2
            && let Some(capture) =
                indexed::try_cached(c, &state, idx_spec, count, instances, base, maximum)?
        {
            capture.enqueue(c, state)?;
            return Ok(());
        }
        let arrays = &c.inputs.vaos;
        // SAFETY: the GL client retains the indices and arrays through draw.
        let mut order = unsafe {
            vao::VertexOrder::primitives(c, mode, first as usize, count, index, instances, base)?
        };
        let total = order.indices.len() * order.instances;
        if total == 0 {
            return Ok(());
        }
        if let Some(gs) = geometry {
            c.inputs
                .check_capture(total, order.indices.len(), scratch)?;
            // SAFETY: each enabled attribute remains readable through Draw.
            let vertices = unsafe { arrays.vertices(&order, &state)? };
            return geometry::draw(c, gs, state, &vertices, instances, discard);
        }
        let plan = c.inputs.feedback.plan(class, total, &state.program)?;
        if discard {
            c.inputs
                .check_capture(total, order.indices.len(), scratch)?;
            // SAFETY: the same borrow covers point, line and triangle streams.
            let vertices = unsafe { arrays.vertices(&order, &state)? };
            return c
                .inputs
                .captured(c.frames.device.as_ref(), plan, Some((&state, &vertices)));
        }
        let n = total / width;
        let work = order.indices.len()
            + rotations
            + plan.vertices * size_of::<g31_linux::Vertex>() / size_of::<usize>();
        c.inputs.check_draw(&state, n, scratch.max(work))?;
        if let Some(attr_count) = mesh_attrs
            && matches!(mode, TRIANGLES | 5 | 6)
            && c.mesh_lists
            && let Some((capture, _next)) = indexed::capture_general(
                c,
                &state,
                attr_count,
                &order,
                index,
                first as usize,
                count,
                mode,
                restart_key,
                base,
                n,
            )?
        {
            let per_instance = capture.mesh.triangles() / order.instances;
            let old = c.inputs.budget;
            capture.enqueue(c, state, !restart)?;
            return Self::complete(c, old, plan, &order, per_instance);
        }
        if general
            && let Some(attr_count) = mesh_attrs
            && (attr_count > 4
                || (!cfg!(any(test, debug_assertions))
                    && !indexed::strict_audit()
                    && indexed::eligible_general(c, &state, n)))
            && width == 3
            && c.mesh_lists
            // SAFETY: caller pins all client vertex streams through Draw::record.
            && let Some(mesh) = unsafe {
                c.inputs
                    .vaos
                    .general_mesh_from_gather(attr_count, state.all_locations, &mut order)?
            }
            && let Some((capture, _next)) = indexed::GeneralCapture::checked(c, &state, mesh)
        {
            let per_instance = capture.mesh.triangles() / order.instances;
            let old = c.inputs.budget;
            capture.enqueue(c, state, !restart)?;
            return Self::complete(c, old, plan, &order, per_instance);
        }
        if dense
            && index.is_some()
            && !restart
            && c.indexed_lists
            && let Some(capture) =
                indexed::capture(c, &state, &order, index.unwrap(), count, base, n)?
        {
            let old = c.inputs.budget;
            capture.enqueue(c, state)?;
            return Self::complete(c, old, plan, &order, n / instances);
        }
        let [position, texture, color, integer] = state.locations.map(usize::from);
        let has_position = state.program.active_attribute().is_some();
        let mut flat_integer = None;
        let (vertices, position_z, position_w) = match state.program.position_components() {
            2 if flat && has_position => {
                // SAFETY: the draw retains the source arrays until capture completes.
                let (xy, words) = unsafe { arrays.gather_flat(position, integer, &order)? };
                flat_integer = Some(words);
                (xy, None, None)
            }
            2 if flat => {
                // SAFETY: only the active integer attribute is read.
                flat_integer = Some(unsafe { arrays.gather_integer::<1>(integer, &order, true)? });
                (zeros(n)?, None, None)
            }
            1 | 2 if has_position => (unsafe { arrays.gather(position, &order)? }, None, None),
            1 | 2 => (zeros(n)?, None, None),
            width @ (3 | 4) if has_position => {
                // Keep XY packed for the existing triangle encoding. Capture
                // XYZW in one read so VBO updates cannot split a position.
                let mut z = Vec::new();
                z.try_reserve_exact(n).map_err(|_| OUT_OF_MEMORY)?;
                let mut w = (width == 4).then(Vec::new);
                if let Some(w) = &mut w {
                    w.try_reserve_exact(n).map_err(|_| OUT_OF_MEMORY)?;
                }
                let xy = unsafe {
                    arrays.gather_with(
                        position,
                        state.program.active_attribute()
                            == Some(g31_compiler::graphics::COMPAT_VERTEX),
                        &order,
                        |triangle| {
                            z.push(triangle.map(|[_, _, z, _]| z));
                            if let Some(w) = &mut w {
                                w.push(triangle.map(|[_, _, _, w]| w));
                            }
                            triangle.map(|[x, y, _, _]| [x, y])
                        },
                    )?
                };
                (xy, Some(z), w)
            }
            3 => (zeros(n)?, Some(zeros(n)?), None),
            4 => {
                let mut w = zeros(n)?;
                w.fill([1.; 3]);
                (zeros(n)?, Some(zeros(n)?), Some(w))
            }
            _ => return Err(INVALID_OPERATION),
        };
        let uv = state
            .program
            .uv_attribute()
            .map(|_| unsafe { arrays.gather(texture, &order) })
            .transpose()?;
        let colors = state
            .program
            .color_attribute()
            .map(|_| unsafe { arrays.gather(color, &order) })
            .transpose()?;
        let extra = if dense {
            // One allocation per packet. Each triangle can then borrow all
            // three arrays with one pointer, even in the deferred MRT path.
            // SAFETY: the VAO is pinned through the draw. Reusing the same
            // element order gives each attribute exactly one row per triangle.
            let mut data = unsafe {
                arrays.gather_with(texture, false, &order, |rows| {
                    [
                        rows.map(|[x, y, z, _]| [x, y, z, 1.]),
                        [[0.; 4]; 3],
                        [[0.; 4]; 3],
                    ]
                })?
            };
            for (slot, location) in [(1, color), (2, integer)] {
                let mut dst = data.iter_mut();
                // SAFETY: same VAO and order. A unit result avoids a second
                // allocation while accessing the buffers one at a time.
                unsafe {
                    arrays.gather_with(location, false, &order, |rows| {
                        dst.next().expect("identical vertex order")[slot] = rows;
                    })?
                };
            }
            Some(data)
        } else if general && state.program.general_attributes().len() > 1 {
            let attr_count = state.program.general_attributes().len();
            let mut data = zeros::<[[[f32; 4]; 3]; 3]>(n)?;
            for slot in 0..(attr_count - 1).min(3) {
                let loc = usize::from(state.all_locations[slot + 1]);
                let mut dst = data.iter_mut();
                // SAFETY: the VAO is pinned through the draw.
                unsafe {
                    arrays.gather_with(loc, false, &order, |rows| {
                        dst.next().expect("identical vertex order")[slot] = rows;
                    })?
                };
            }
            Some(data)
        } else {
            None
        };
        let old = c.inputs.budget;
        let edges = if order.boundary.is_empty() {
            polygon::Edges::Uniform(7)
        } else {
            polygon::Edges::PerPrimitive(std::mem::take(&mut order.boundary))
        };
        append(
            c,
            class,
            edges,
            state,
            vertices,
            uv,
            position_z,
            position_w,
            colors,
            flat_integer,
            extra,
        )?;
        Self::complete(c, old, plan, &order, n / instances)
    }

    /// Record a draw that differs from the last one only in its vertices and
    /// uniforms. False if it has to be recorded in the ordinary way.
    fn record_again(&self, c: &mut Binding, mode: u32) -> Result<bool> {
        let Some(last) = c.repeat.take() else {
            return Ok(false);
        };
        let done = self.record_like(c, mode, &last);
        if !matches!(done, Ok(false)) {
            c.repeat.keep(last);
        }
        done
    }

    fn record_like(&self, c: &mut Binding, mode: u32, last: &repeat::Last) -> Result<bool> {
        let [first, count, instances] = [self.first, self.count, self.instances];
        if first < 0
            || count < 3
            || instances < 1
            || lost(c)
            || pending_indirect(c)
            || c.inputs.copy_target.is_some()
            || c.inputs.feedback.restarts() && self.index.is_some()
        {
            return Ok(false);
        }
        let [count, instances] = [count as usize, instances as usize];
        let (count, primitives) = match mode {
            TRIANGLES => (count / 3 * 3, count / 3),
            5 | 6 => (count, count - 2),
            _ => return Ok(false),
        };
        let triangles = primitives.saturating_mul(instances);
        if count.max(triangles.saturating_mul(3)) > g31_linux::MAX_FEEDBACK_VERTICES {
            return Ok(false);
        }
        vao::require(c)?;
        let Some(values) = c.repeat_uniforms(last)? else {
            return Ok(false);
        };
        let state = Recorded {
            source: last.source.clone(),
            values,
        };
        let found = indexed::cached_general(
            c,
            &state,
            last.attributes,
            self.index,
            first as usize,
            count,
            instances,
            mode,
            None,
            self.base,
            triangles,
            self.range_hint,
        )?;
        let Some((capture, _, next)) = found else {
            return Ok(false);
        };
        c.inputs.discard_zs = false;
        let before = c.inputs.pending.len();
        if before > 0 && c.client == Client::Es {
            split_mesh_prefix(c, capture.mesh.triangles(), &state.program)?;
        }
        if c.inputs.pending.len() != before {
            capture.enqueue(c, state, true)?;
        } else {
            capture.enqueue_captured(c, state, last.raster.clone(), next)?;
        }
        Ok(true)
    }

    /// Record a draw with more vertices than one capture can have. Strips go
    /// on with the last vertices of the part before.
    ///
    /// # Safety
    /// The same as for `record`.
    unsafe fn record_in_parts(self, c: &mut Binding, mode: u32, count: usize) -> Result<()> {
        let shared = match mode {
            0 | 1 | TRIANGLES => 0,
            3 => 1,
            5 => 2,
            _ => return Err(OUT_OF_MEMORY),
        };
        // Whole primitives, and an even number of them in a strip.
        const LIST: usize = g31_linux::MAX_FEEDBACK_VERTICES;
        const _: () = assert!(LIST.is_multiple_of(6));
        let size = if shared == 0 { LIST } else { LIST / 3 };
        let mut at = 0;
        while at + shared < count {
            let part = Self {
                first: self.first + at as i32,
                count: size.min(count - at) as i32,
                index: self
                    .index
                    .map(|(offset, width)| (offset + at * width, width)),
                ..self
            };
            // SAFETY: the caller keeps all streams readable.
            unsafe { part.record(c, mode)? };
            at += size - shared;
        }
        Ok(())
    }

    fn complete(
        c: &mut Binding,
        old: budget::Usage,
        plan: feedback::Capture,
        order: &vao::VertexOrder,
        per_instance: usize,
    ) -> Result<()> {
        let outcome = c.inputs.captured(c.frames.device.as_ref(), plan, None);
        if outcome.is_err() {
            c.inputs.pending.pop();
            c.inputs.budget = old;
            c.inputs.recompute_pending_flags();
        } else if let Some(packet) = c.inputs.pending.last_mut() {
            packet.per_instance = per_instance;
            order.prepare_raster(packet)
        }
        outcome
    }
}

fn zeros<T: Default>(n: usize) -> Result<Vec<T>> {
    let mut data = Vec::new();
    data.try_reserve_exact(n).map_err(|_| OUT_OF_MEMORY)?;
    data.resize_with(n, T::default);
    Ok(data)
}

unsafe extern "C" fn arrays(mode: u32, first: i32, count: i32) {
    // SAFETY: GL draw entry points require readable client arrays.
    unsafe { draw(mode, first, count, None, None, 0, None) }
}
unsafe extern "C" fn instanced_arrays(mode: u32, first: i32, count: i32, instances: i32) {
    unsafe { draw(mode, first, count, None, Some(instances), 0, None) }
}
fn index_width(ty: u32) -> Result<usize> {
    match ty {
        0x1401 => Ok(1),
        0x1403 => Ok(2),
        0x1405 => Ok(4),
        _ => Err(INVALID_ENUM),
    }
}
unsafe fn indexed(
    mode: u32,
    count: i32,
    ty: u32,
    offset: *const c_void,
    instances: Option<i32>,
    base: i32,
    range: Option<IndexRange>,
) {
    let bytes = match index_width(ty) {
        Ok(width) => width,
        Err(e) => return super::dispatch::record_error(e),
    };
    // SAFETY: the GL caller supplies valid client indices and attributes
    // when the active VAO does not supply corresponding buffer bindings.
    unsafe {
        draw(
            mode,
            0,
            count,
            Some((offset as usize, bytes)),
            instances,
            base,
            range,
        )
    }
}
unsafe extern "C" fn elements(mode: u32, count: i32, ty: u32, offset: *const c_void) {
    unsafe { indexed(mode, count, ty, offset, None, 0, None) }
}
unsafe extern "C" fn base_elements(
    mode: u32,
    count: i32,
    ty: u32,
    offset: *const c_void,
    base: i32,
) {
    unsafe { indexed(mode, count, ty, offset, None, base, None) }
}

unsafe extern "C" fn range_elements(
    mode: u32,
    start: u32,
    end: u32,
    count: i32,
    ty: u32,
    offset: *const c_void,
) {
    let range = IndexRange {
        start,
        end,
        with_base: false,
    };
    // SAFETY: the same client storage contract applies as to DrawElements.
    unsafe { indexed(mode, count, ty, offset, None, 0, Some(range)) }
}

unsafe extern "C" fn range_base_elements(
    mode: u32,
    start: u32,
    end: u32,
    count: i32,
    ty: u32,
    offset: *const c_void,
    base: i32,
) {
    let range = IndexRange {
        start,
        end,
        with_base: true,
    };
    // SAFETY: the original index stream is borrowed only through this call.
    unsafe { indexed(mode, count, ty, offset, None, base, Some(range)) }
}
unsafe extern "C" fn instanced_elements(
    mode: u32,
    count: i32,
    ty: u32,
    offset: *const c_void,
    instances: i32,
) {
    unsafe { indexed(mode, count, ty, offset, Some(instances), 0, None) }
}
unsafe extern "C" fn instanced_base_elements(
    mode: u32,
    count: i32,
    ty: u32,
    offset: *const c_void,
    instances: i32,
    base: i32,
) {
    unsafe { indexed(mode, count, ty, offset, Some(instances), base, None) }
}

/// Hardware-coherent tilebuffer fetch (`LD_TILE` waits on `BIFROST_SLOT_ELDEST_COLOUR`),
/// so non-coherent framebuffer fetch barriers require no pass split.
extern "C" fn framebuffer_fetch_barrier() {
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        Ok(())
    })
}

/// A pass boundary is part of the deferred stream. Both window surfaces
/// and user FBOs can keep recording without forcing a CPU wait here.
extern "C" fn blend_barrier() {
    current(|c| {
        if c.client != Client::Es || c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        if lost(c) {
            return Err(0x507);
        }
        if pending_indirect(c) {
            return Err(INVALID_OPERATION);
        }
        if c.inputs.copy_target.is_some() {
            flush_copy_target(c, true)?;
        }
        if has_work(c) {
            c.inputs.push_barrier()?
        }
        Ok(())
    })
}

pub(super) extern "C" fn begin(color: u32) {
    current(|c| {
        if c.inputs.copy_target.is_some() {
            flush_copy_target(c, true)?;
        }
        if c.inputs.submission_failed || pending_indirect(c) {
            return Err(INVALID_OPERATION);
        }
        if c.inputs.observed() {
            return Err(INVALID_OPERATION);
        }
        c.inputs.discard_packets();
        c.inputs.clear = Some(color);
        c.inputs.load_dirty = false;
        Ok(())
    })
}
pub(super) extern "C" fn configure(w: u32, h: u32, depth_stencil: bool) {
    current(|c| {
        if c.inputs.has_work() {
            return Err(INVALID_OPERATION);
        }
        c.frames.default_zs = depth_stencil;
        c.frames.default_stencil_dirty = false;
        c.frames.default_zs_clear = None;
        c.raster.initialize(w, h);
        c.inputs.depth = 1.;
        c.inputs.stencil = 0;
        Ok(())
    })
}
pub(super) extern "C" fn clear_mask(mask: u32, color: u32) -> u32 {
    current(|c| {
        Ok(clear_bound(c, mask, color, c.raster.clone())
            .err()
            .unwrap_or(0))
    })
}

/// Record a clear while holding the binding. Per-command overrides are
/// stored in the packet without changing the context's glClear values.
pub(super) fn clear_bound(
    c: &mut Binding,
    mask: u32,
    color: u32,
    state: super::raster::State,
) -> Result<()> {
    if c.legacy.in_begin() || c.inputs.submission_failed || pending_indirect(c) {
        return Err(INVALID_OPERATION);
    }
    if c.inputs.copy_target.is_some() {
        flush_copy_target(c, true)?;
    }
    if mask & 0x500 != 0 {
        c.inputs.discard_zs = false;
    }
    if mask & !0x4500 != 0 {
        return Err(INVALID_VALUE);
    }
    c.frames.require_draw()?;
    if c.inputs.discard() {
        return Ok(());
    }
    let (depth, stencil) = c.frames.aspects();
    let slots = c.frames.draw_slots();
    let state = state.routed(if mask & 0x4000 != 0 { slots } else { 0 });
    let aspects = if slots != 0 { 0x4000 } else { 0 }
        | if depth { 0x100 } else { 0 }
        | if stencil { 0x400 } else { 0 };
    let zs = depth || stencil;
    let mask = mask & aspects;
    if mask == 0 || state.scissor_box().is_some_and(|r| r[2] == 0 || r[3] == 0) {
        return Ok(());
    }
    // When a D24S8 stencil plane has never been dirtied (default or offscreen
    // FBO), clearing COLOR | DEPTH is bit-identical to resetting D24S8 with
    // stencil = 0. And clearing COLOR alone at the start of a pass can always
    // use hardware FBD ColorLoad::Clear while preserving Z/S state.
    let clean_stencil = depth
        && mask == (0x4000 | 0x100)
        && state.valid_zs_clear(mask)
        && if stencil {
            c.frames.stencil_clean() && c.frames.full_zs_view()
        } else {
            c.frames.hidden_msaa_stencil_clean()
        };
    let color_only_fresh =
        zs && mask == 0x4000 && c.inputs.pending.is_empty() && c.inputs.clears.is_empty();
    if mask & 0x4000 != 0
        && state.full_clear(c.frames.all_slots())
        && !c.inputs.observed()
        && color_only_fresh
    {
        c.inputs.clear = Some(color);
        c.inputs.load_dirty = true;
        return Ok(());
    }
    if mask & 0x4000 != 0
        && state.full_clear(c.frames.all_slots())
        && !c.inputs.observed()
        && (!zs
            || clean_stencil
            || mask == aspects && state.valid_zs_clear(mask) && c.frames.full_zs_view())
    {
        c.inputs.clear = Some(color);
        c.inputs.load_dirty = true;
        c.inputs.reset_zs = zs;
        c.inputs.discard_packets();
        let (depth_val, stencil_val) = state.ds_clear();
        (c.inputs.depth, c.inputs.stencil) = if clean_stencil {
            (depth_val, 0)
        } else {
            (depth_val, stencil_val)
        };
        if mask & 0x400 != 0 {
            c.frames.set_stencil_dirty(stencil_val != 0);
        }
        return Ok(());
    }
    let rgba = color.to_le_bytes();
    // Exclude fully masked clears before charging two triangles. Actual
    // storage orientation and height are applied when the packet submits.
    let patch = state.rect_clear(0, false, zs, mask, rgba)?;
    if state.written() == 0 && patch.depth.is_none() && patch.stencil.is_none() {
        return Ok(());
    }
    if patch.stencil.is_some() {
        c.frames.set_stencil_dirty(true);
    }
    c.inputs.push_clear(state, mask, rgba)
}
impl Inputs {
    /// Whether the recorded pass can do without its depth plane, because
    /// nothing in it tests, writes or partly clears depth or stencil. With
    /// `cleared`, the plane has the same value everywhere.
    fn leaves_out_zs(
        &self,
        samples: u32,
        depth: Option<&super::framebuffer::Plane>,
        cleared: bool,
    ) -> bool {
        // A four-sample pass always stores its planes.
        samples == 0
            && depth.is_some_and(|z| z.can_be_left_out(cleared))
            && !self.clears.iter().any(|cl| cl.2 & 0x500 != 0)
            && self.pending.iter().all(|p| !p.raster.uses_zs())
    }

    /// Whether the recorded pass can leave stencil values other than zero.
    fn dirties_stencil(&self) -> bool {
        self.reset_zs && self.stencil != 0
            || self.clears.iter().any(|cl| cl.2 & 0x400 != 0)
            || self.pending.iter().any(|p| p.raster.uses_stencil())
    }

    pub(super) fn pending_draws(&self) -> usize {
        self.pending.len()
    }
    /// Whether the pass of the framebuffer waits behind `copy_target`.
    pub(super) fn has_aside(&self) -> bool {
        self.aside.is_some()
    }
    fn has_work(&self) -> bool {
        // EGL, GLX and FBO flushes use !pending() as a success shortcut.
        // A failed prefix must keep blocking that shortcut until teardown.
        self.submission_failed
            || self.flight.is_some()
            || self.load_dirty
            || self.gpu_draw.is_some()
            || !self.pending.is_empty()
            || !self.clears.is_empty()
    }

    fn prepare_arrays(&self, ops: usize, mesh: bool, trace: bool, arrays: bool) -> bool {
        // The original packet already has one program, uniform bank,
        // texture binding and raster state for all its primitives.
        let release = !cfg!(any(test, debug_assertions));
        if release && !self.pending.is_empty() {
            return self
                .triangle_runs_inner(
                    ops,
                    &mut [0; g31_linux::MAX_PACKED_DRAWS],
                    mesh,
                    !indexed::strict_audit(),
                )
                .is_some();
        }
        let scissored = release
            && !self.pending.is_empty()
            && self
                .pending
                .iter()
                .all(|p| p.raster.scissor_box().is_some());
        let pass_cap = if scissored {
            g31_linux::MAX_PACKED_DRAWS * g31_linux::MAX_PACKED_TRIANGLES
        } else {
            g31_linux::MAX_PACKED_PASS_TRIANGLES
        };
        let textured = || {
            arrays
                && (g31_linux::MAX_PACKED_TRIANGLES..=pass_cap).contains(&ops)
                && self
                    .pending
                    .iter()
                    .all(|p| p.state.texture.is_some() && p.state.program.uv_attribute().is_some())
        };
        (mesh && (trace || self.pending.iter().any(Packet::mesh)) || textured())
            && self
                .triangle_runs(ops, &mut [0; g31_linux::MAX_PACKED_DRAWS], mesh)
                .is_some()
    }

    // Preserve API draw boundaries. Two commands that look identical
    // can still name different generations of uniforms or texture data.
    // Only one ordinary triangle pass can use the list encoder.
    fn triangle_runs<'a>(
        &self,
        ops: usize,
        sizes: &'a mut [usize],
        enable_mesh: bool,
    ) -> Option<&'a [usize]> {
        self.triangle_runs_inner(ops, sizes, enable_mesh, false)
    }

    fn triangle_runs_inner<'a>(
        &self,
        ops: usize,
        sizes: &'a mut [usize],
        enable_mesh: bool,
        allow_clears: bool,
    ) -> Option<&'a [usize]> {
        use g31_linux::{
            MAX_MESH_PASS_TRIANGLES, MAX_PACKED_DRAWS, MAX_PACKED_PASS_TRIANGLES,
            MAX_PACKED_TRIANGLES,
        };
        let release = !cfg!(any(test, debug_assertions));
        let mesh = enable_mesh && self.pending.iter().any(Packet::mesh);
        let scissored = !mesh
            && release
            && !self.pending.is_empty()
            && self
                .pending
                .iter()
                .all(|p| p.raster.scissor_box().is_some());
        let (pass_limit, packet_limit) = if mesh || release {
            (MAX_MESH_PASS_TRIANGLES, MAX_MESH_PASS_TRIANGLES)
        } else if scissored {
            (
                MAX_PACKED_DRAWS * MAX_PACKED_TRIANGLES,
                MAX_PACKED_TRIANGLES,
            )
        } else {
            (MAX_PACKED_PASS_TRIANGLES, MAX_PACKED_TRIANGLES)
        };
        let min_tris = if release { 1 } else { 2 };
        if (self.clear.is_none() && (!release || indexed::strict_audit()))
            || self.pending.is_empty()
            || (!self.clears.is_empty() && !allow_clears)
            || !self.barriers.is_empty()
            || self.gpu_draw.is_some()
            || ops > pass_limit
        {
            return None;
        }
        let sizes = sizes.get_mut(..self.pending.len())?;
        let mut total = 0usize;
        for (slot, packet) in sizes.iter_mut().zip(&self.pending) {
            let n = packet.primitives();
            if !(min_tris..=packet_limit).contains(&n)
                || packet.per_instance == 0
                || !n.is_multiple_of(packet.per_instance)
                || packet.mesh() && !mesh
                || !packet.mesh() && packet.per_instance != n
                || packet.occlusion.is_some()
                || packet.generated.is_some()
                || packet.flat_integer.is_some()
                || packet.position_w.is_some()
                || packet.raster.expands()
                || packet.raster.passes() != 1
            {
                return None;
            }
            total = total.checked_add(n)?;
            *slot = n;
        }
        let expected = if allow_clears {
            total + self.clears.len()
        } else {
            total
        };
        (expected == ops).then_some(sizes)
    }

    #[inline]
    fn observed(&self) -> bool {
        self.has_occlusion
    }

    /// The counters of all queries that draws of the pass belong to.
    fn queries_in_pass(&self) -> Result<Vec<&g31_linux::Occlusion>> {
        let mut all = Vec::new();
        if self.has_occlusion {
            let mut last: Option<&query::Occlusion> = None;
            for query in self.pending.iter().filter_map(|p| p.occlusion.as_ref()) {
                if !last.is_some_and(|last| last.ptr_eq(query)) {
                    all.push(query.allocated()?);
                }
                last = Some(query);
            }
        }
        Ok(all)
    }

    #[track_caller]
    fn lose(&mut self) {
        give_up(&mut self.submission_failed);
    }

    /// Go on without the recorded pass, which cannot be submitted. Its images
    /// keep what they show. Without a device nothing can go on.
    #[track_caller]
    fn leave_out(
        &mut self,
        device: &g31_linux::Device,
        error: &std::io::Error,
        write: Vec<g31_linux::ImageWrite>,
        chained: Option<ChainedWrite>,
    ) -> Flush {
        let settled = chained.is_none_or(|earlier| earlier.finish_sync().is_ok());
        if device.is_lost() || !settled {
            g31_linux::report(format_args!("a pass failed: {error}"));
            self.submitted(false);
            return Flush::Rejected(-1);
        }
        g31_linux::report(format_args!("a pass is left out: {error}"));
        for lease in write {
            lease.complete();
        }
        self.gpu_draw = None;
        self.submitted(true);
        Flush::Rejected(0)
    }

    #[track_caller]
    fn submitted(&mut self, success: bool) {
        if !success {
            for q in self.pending.iter().filter_map(|p| p.occlusion.as_ref()) {
                q.mark_failed();
            }
            self.lose();
        }
        self.discard_packets();
        self.clear = None;
        self.pipeline_splits = 0;
        self.pipeline_split_fbo = 0;
        self.copy_target = None;
        self.load_dirty = false;
        self.reset_zs = false;
        self.discard_zs = false;
    }
}
/// Inactive images can be sampled or busy in another context. Do not
/// convert or acquire them just because they are attached to the FBO.
pub(super) fn written_slots(c: &Binding) -> u8 {
    if let Some(packet) = &c.inputs.gpu_draw {
        // A preceding full clear still writes the single attachment.
        return if c.inputs.clear.is_some() {
            1
        } else {
            packet.written_slots()
        };
    }
    if c.inputs.clear.is_some() {
        return c.frames.all_slots();
    }
    c.inputs
        .clears
        .iter()
        .fold(c.inputs.pending_written_slots, |bits, (_, s, _, _)| {
            bits | s.written()
        })
}
pub(super) fn pending_indirect(c: &Binding) -> bool {
    c.inputs.gpu_draw.is_some()
}
pub(super) fn has_work(c: &Binding) -> bool {
    c.inputs.has_work()
}
pub(super) fn has_flight_or_server_waits(c: &Binding) -> bool {
    c.inputs.flight.is_some() || !c.inputs.server_waits.is_empty()
}
/// Give up a context through its `submission_failed`: nothing that it draws
/// from now on is shown. OpenGL cannot say why, so name the place that
/// decided it.
#[track_caller]
fn give_up(failed: &mut bool) {
    if !std::mem::replace(failed, true) {
        let at = std::panic::Location::caller();
        g31_linux::report(format_args!(
            "OpenGL context lost at {}:{}",
            at.file(),
            at.line()
        ));
    }
}
#[track_caller]
pub(super) fn lose(c: &mut Binding) {
    c.inputs.lose();
}
pub(super) fn lost(c: &Binding) -> bool {
    c.inputs.submission_failed
}
pub(super) extern "C" fn pending() -> bool {
    current(|c| Ok(has_work(c) || handoff::pending(c)))
}
pub(super) unsafe extern "C" fn flush(
    render: Handle,
    storage: Handle,
    width: u32,
    height: u32,
    stride: u32,
    format: u32,
) -> i32 {
    // SAFETY: the caller borrows both handles for this synchronous flush.
    unsafe {
        flush_depth(
            render,
            storage,
            width,
            height,
            stride,
            format,
            std::ptr::null_mut(),
            false,
        )
    }
}
pub(super) unsafe extern "C" fn flush_depth(
    render: Handle,
    storage: Handle,
    width: u32,
    height: u32,
    stride: u32,
    format: u32,
    aux: Handle,
    preserve: bool,
) -> i32 {
    // SAFETY: the current surface lends these handles through this call.
    unsafe {
        surface(
            render, storage, width, height, stride, format, aux, preserve, true,
        )
    }
}

pub(super) unsafe extern "C" fn poll_occlusion(
    render: Handle,
    storage: Handle,
    width: u32,
    height: u32,
    stride: u32,
    format: u32,
    aux: Handle,
    preserve: bool,
) -> i32 {
    if super::framebuffer::bound(false) {
        return super::framebuffer::flush_with(false);
    }
    // SAFETY: snapshot handle contents before starting a deferred pass.
    unsafe {
        surface(
            render, storage, width, height, stride, format, aux, preserve, false,
        )
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "shared implementation of the surface ABI callbacks"
)]
unsafe fn surface(
    render: Handle,
    storage: Handle,
    width: u32,
    height: u32,
    stride: u32,
    format: u32,
    aux: Handle,
    preserve: bool,
    wait: bool,
) -> i32 {
    if wait && !render.is_null() && !storage.is_null() {
        // SAFETY: the caller pins the destination and its render file through return.
        if let (Some(device), Some(dst)) = (
            unsafe { render.cast::<g31_linux::Device>().as_ref() },
            unsafe { storage.cast::<g31_linux::Buffer>().as_ref() },
        ) && matches!(&format.to_le_bytes(), b"AB24" | b"XB24" | b"AR24" | b"XR24")
            && width <= 16384
            && height <= 16384
        {
            let target = super::framebuffer::Plane {
                samples: 0,
                buffer: dst.clone(),
                size: [width, height],
                stride,
                format,
                offset: 0,
                initialized: Arc::default(),
            };
            // SAFETY: optional D24S8 token is kept alive by the same surface.
            let depth = unsafe { aux.cast::<g31_linux::Buffer>().as_ref() }.map(|b| {
                super::framebuffer::Plane {
                    samples: 0,
                    buffer: b.clone(),
                    stride: (width * 4).next_multiple_of(64),
                    offset: 0,
                    size: [width, height],
                    format: 0x88f0,
                    initialized: Arc::new(super::framebuffer::DepthState::new(preserve)),
                }
            });
            let mut colors: super::framebuffer::Colors = Default::default();
            colors[0] = Some(target);
            let device = &device.with_leased_samples();
            if let Some(Some(rc)) = current(|c| {
                if c.inputs.copy_target.is_some()
                    && let Err(e) = flush_copy_target(c, false)
                {
                    if e == 0x507 {
                        lose(c);
                        return Ok(Some(Some(-1)));
                    }
                    super::dispatch::record_error(e);
                    return Ok(Some(Some(if e == OUT_OF_MEMORY {
                        g31_abi::NO_MEMORY
                    } else {
                        g31_abi::INVALID_LAYOUT
                    })));
                }
                Ok(Some(handoff::submit_default_async(
                    c,
                    device,
                    &colors,
                    depth.as_ref(),
                )))
            }) {
                return rc;
            }
        }
    }
    if let Some(code) = stream::before_flush(wait) {
        return code;
    }
    // SAFETY: the caller pins the destination and its render file through return.
    let (Some(device), Some(dst)) = (
        unsafe { render.cast::<g31_linux::Device>().as_ref() },
        unsafe { storage.cast::<g31_linux::Buffer>().as_ref() },
    ) else {
        return -1;
    };
    if !matches!(&format.to_le_bytes(), b"AB24" | b"XB24" | b"AR24" | b"XR24") {
        return g31_abi::INVALID_LAYOUT;
    }
    let target = super::framebuffer::Plane {
        samples: 0,
        buffer: dst.clone(),
        size: [width, height],
        stride,
        format,
        offset: 0,
        initialized: Arc::default(),
    };
    if width > 16384 || height > 16384 {
        return g31_abi::INVALID_LAYOUT;
    }
    // SAFETY: optional D24S8 token is kept alive by the same surface.
    let depth =
        unsafe { aux.cast::<g31_linux::Buffer>().as_ref() }.map(|b| super::framebuffer::Plane {
            samples: 0,
            buffer: b.clone(),
            stride: (width * 4).next_multiple_of(64),
            offset: 0,
            size: [width, height],
            format: 0x88f0,
            initialized: Arc::new(super::framebuffer::DepthState::new(preserve)),
        });
    let mut colors: super::framebuffer::Colors = Default::default();
    colors[0] = Some(target);
    let device = &device.with_leased_samples();
    flush_target_mode(device, &colors, depth.as_ref(), true, wait)
}
enum Flush {
    Rejected(i32),
    Streaming(gpu_draw::Running),
    Indirect(Box<gpu_draw::Submission>),
    Active {
        fence: g31_linux::Fence,
        write: Vec<g31_linux::ImageWrite>,
        held: Vec<g31_linux::ImageWrite>,
        _reads: Vec<Option<super::texture::Prepared>>,
    },
}

impl Flush {
    // Keep both destination and sampled leases live through the last fence.
    // The retirement worker only needs the Linux device and its BOs.
    fn wait(self, lost: impl FnOnce()) -> i32 {
        match self {
            Self::Rejected(code) => code,
            Self::Streaming(stream) => {
                if stream.wait(std::time::Duration::from_secs(5)).is_err() {
                    lost();
                    -1
                } else {
                    0
                }
            }
            Self::Indirect(draw) => {
                if draw.execute().is_err() {
                    lost();
                    -1
                } else {
                    0
                }
            }
            Self::Active {
                fence,
                write,
                held,
                _reads,
            } => {
                if fence.wait(std::time::Duration::from_secs(5)).is_err() {
                    lost();
                    return -1;
                }
                for lease in write {
                    lease.complete()
                }
                for lease in held {
                    lease.complete()
                }
                0
            }
        }
    }
}

fn valid_target(device: &g31_linux::Device, dst: &super::framebuffer::Plane) -> bool {
    let [width, height] = dst.size;
    (1..=16384).contains(&width)
        && (1..=16384).contains(&height)
        && dst.stride >= width * (dst.bpp() as u32)
        && dst.stride.is_multiple_of(64)
        && dst.offset.is_multiple_of(64)
        && matches!(dst.samples, 0 | 4)
        && u64::from(dst.offset)
            + u64::from(height) * u64::from(dst.stride) * u64::from(dst.samples.max(1))
            <= dst.buffer.size()
        && dst.buffer.file_id() == device.id()
        && !dst.buffer.is_heap()
}

pub(super) use stream::before_flush;
pub(super) fn flush_target_mode(
    device: &g31_linux::Device,
    colors: &super::framebuffer::Colors,
    depth: Option<&super::framebuffer::Plane>,
    flip_y: bool,
    wait: bool,
) -> i32 {
    if colors
        .iter()
        .flatten()
        .any(|dst| !valid_target(device, dst))
    {
        return g31_abi::INVALID_LAYOUT;
    }
    // Others come apart into many jobs, so that asking for a query is no
    // reason to put them off.
    if !wait && current(|c| Ok(audited() || c.inputs.draws_whole())) {
        return stream::launch(device, colors, depth, flip_y);
    }
    let job = match current(|c| Ok(Some(submit_bound(c, device, colors, depth, flip_y, false)))) {
        Some(Ok(job)) => job,
        Some(Err(error)) => {
            super::dispatch::record_error(error);
            return if error == OUT_OF_MEMORY {
                g31_abi::NO_MEMORY
            } else {
                g31_abi::INVALID_LAYOUT
            };
        }
        None => return g31_abi::INVALID_LAYOUT,
    };
    // The public API releases the binding lock before the terminal wait.
    job.wait(|| {
        current(|c| {
            lose(c);
            Ok(())
        })
    })
}

/// Flush from inside a current-binding operation. Do not retain shared
/// object or texture locks while preparing a pass. No path reenters current.
pub(super) fn flush_bound(
    c: &mut Binding,
    device: &g31_linux::Device,
    colors: &super::framebuffer::Colors,
    depth: Option<&super::framebuffer::Plane>,
    flip_y: bool,
) -> i32 {
    if let Some(code) = stream::before_bound(c, true) {
        return code;
    }
    if colors
        .iter()
        .flatten()
        .any(|dst| !valid_target(device, dst))
    {
        return g31_abi::INVALID_LAYOUT;
    }
    match submit_bound(c, device, colors, depth, flip_y, false) {
        Ok(job) => job.wait(|| lose(c)),
        Err(OUT_OF_MEMORY) => g31_abi::NO_MEMORY,
        Err(_) => g31_abi::INVALID_LAYOUT,
    }
}

#[derive(Clone)]
pub(crate) enum WaitSource {
    Ready(g31_linux::Fence),
    Pending(Arc<handoff::WorkerSlot>),
}
impl WaitSource {
    pub(crate) fn resolve(&self) -> std::io::Result<g31_linux::Fence> {
        match self {
            Self::Ready(f) => Ok(f.clone()),
            Self::Pending(slot) => slot
                .wait_submitted()
                .ok_or_else(|| std::io::Error::other("offscreen worker failed")),
        }
    }
    pub(crate) fn as_ready(&self) -> Option<&g31_linux::Fence> {
        match self {
            Self::Ready(f) => Some(f),
            Self::Pending(_) => None,
        }
    }
    pub(crate) fn poll_status(&self) -> i32 {
        match self {
            Self::Ready(f) => match f.status() {
                g31_linux::Status::Success => 1,
                g31_linux::Status::Active => 0,
                _ => -1,
            },
            Self::Pending(slot) => match slot.poll_submitted() {
                None => 0,
                Some(None) => -1,
                Some(Some(f)) => match f.status() {
                    g31_linux::Status::Success => 1,
                    g31_linux::Status::Active => 0,
                    _ => -1,
                },
            },
        }
    }
    pub(crate) fn wait_status(&self, timeout: std::time::Duration) -> i32 {
        let start = std::time::Instant::now();
        let fence = match self {
            Self::Ready(f) => f.clone(),
            Self::Pending(slot) => {
                if timeout.is_zero() {
                    return self.poll_status();
                }
                match slot.wait_submitted_timeout(timeout) {
                    None => return 0,
                    Some(None) => return -1,
                    Some(Some(f)) => f,
                }
            }
        };
        if !timeout.is_zero() && fence.status() == g31_linux::Status::Active {
            let rem = timeout.saturating_sub(start.elapsed());
            if !rem.is_zero() {
                let _ = fence.wait(rem);
            }
        }
        match fence.status() {
            g31_linux::Status::Success => 1,
            g31_linux::Status::Active => 0,
            _ => -1,
        }
    }
}

pub(crate) fn snapshot_current_fences(device: &g31_linux::Device) -> Option<Vec<WaitSource>> {
    current(|c| Ok(handoff::snapshot_fences(c, device.id())))
}

pub(crate) fn push_server_wait(fence: g31_linux::Fence) -> bool {
    current(|c| {
        if lost(c) {
            return Ok(false);
        }
        c.inputs
            .server_waits
            .retain(|f| f.status() != g31_linux::Status::Success);
        if c.inputs
            .server_waits
            .iter()
            .any(|f| f.status() != g31_linux::Status::Active)
        {
            lose(c);
            return Ok(false);
        }
        if c.inputs.server_waits.iter().any(|f| f.id() == fence.id()) {
            return Ok(true);
        }
        if c.inputs.server_waits.len() >= 4 {
            return Ok(false);
        }
        c.inputs.had_server_wait = true;
        c.inputs.server_waits.push(fence);
        Ok(true)
    })
}

pub(super) fn active_server_waits(
    c: &mut Binding,
    device_id: u64,
) -> Result<Vec<g31_linux::Fence>> {
    if c.inputs.server_waits.is_empty() {
        return Ok(Vec::new());
    }
    let mut keep = Vec::new();
    let mut foreign = Vec::new();
    let existing = std::mem::take(&mut c.inputs.server_waits);
    for f in existing {
        match f.status() {
            g31_linux::Status::Success => (),
            g31_linux::Status::Active if f.file_id() == device_id => keep.push(f),
            g31_linux::Status::Active => foreign.push(f),
            _ => {
                lose(c);
                return Err(0x507);
            }
        }
    }
    for f in foreign {
        if f.wait(std::time::Duration::from_secs(5)).is_err() {
            lose(c);
            return Err(0x507);
        }
    }
    let out = keep.clone();
    c.inputs.server_waits = keep;
    Ok(out)
}

pub(super) fn drain_server_waits(c: &mut Binding) -> Result<()> {
    if c.inputs.server_waits.is_empty() {
        return Ok(());
    }
    let existing = std::mem::take(&mut c.inputs.server_waits);
    for f in existing {
        if f.status() != g31_linux::Status::Success
            && f.wait(std::time::Duration::from_secs(5)).is_err()
        {
            lose(c);
            return Err(0x507);
        }
    }
    Ok(())
}

struct DeferredRead {
    slot: handoff::WriteSlot,
    ids: Vec<u64>,
}
struct ChainedWrite {
    target_leases: Option<Vec<g31_linux::ImageWrite>>,
    deferred_war: Mutex<Option<(handoff::WriteSlot, Vec<g31_linux::Buffer>)>>,
    deferred_target_leases: Mutex<Vec<g31_linux::ImageWrite>>,
    read_leases: Option<Vec<g31_linux::ImageWrite>>,
    fs_waits: Vec<WaitSource>,
    deferred_reads: Mutex<Vec<DeferredRead>>,
    deferred_skip_ids: Vec<u64>,
    deferred_owned: Mutex<Vec<g31_linux::ImageWrite>>,
    deferred_resolved_ids: Option<Arc<Mutex<Vec<u64>>>>,
}
impl ChainedWrite {
    fn new(leases: Vec<g31_linux::ImageWrite>, fs_wait: WaitSource) -> Self {
        Self {
            target_leases: Some(leases),
            deferred_war: Mutex::new(None),
            deferred_target_leases: Mutex::new(Vec::new()),
            read_leases: None,
            fs_waits: vec![fs_wait],
            deferred_reads: Mutex::new(Vec::new()),
            deferred_skip_ids: Vec::new(),
            deferred_owned: Mutex::new(Vec::new()),
            deferred_resolved_ids: None,
        }
    }
    fn new_war_deferred(
        slot: handoff::WriteSlot,
        targets: Vec<g31_linux::Buffer>,
        fs_wait: WaitSource,
    ) -> Self {
        Self {
            target_leases: None,
            deferred_war: Mutex::new(Some((slot, targets))),
            deferred_target_leases: Mutex::new(Vec::new()),
            read_leases: None,
            fs_waits: vec![fs_wait],
            deferred_reads: Mutex::new(Vec::new()),
            deferred_skip_ids: Vec::new(),
            deferred_owned: Mutex::new(Vec::new()),
            deferred_resolved_ids: None,
        }
    }
    fn new_read(leases: Vec<g31_linux::ImageWrite>, fs_wait: WaitSource) -> Self {
        Self {
            target_leases: None,
            deferred_war: Mutex::new(None),
            deferred_target_leases: Mutex::new(Vec::new()),
            read_leases: Some(leases),
            fs_waits: vec![fs_wait],
            deferred_reads: Mutex::new(Vec::new()),
            deferred_skip_ids: Vec::new(),
            deferred_owned: Mutex::new(Vec::new()),
            deferred_resolved_ids: None,
        }
    }
    fn new_read_only(leases: Vec<g31_linux::ImageWrite>) -> Self {
        Self {
            target_leases: None,
            deferred_war: Mutex::new(None),
            deferred_target_leases: Mutex::new(Vec::new()),
            read_leases: Some(leases),
            fs_waits: Vec::new(),
            deferred_reads: Mutex::new(Vec::new()),
            deferred_skip_ids: Vec::new(),
            deferred_owned: Mutex::new(Vec::new()),
            deferred_resolved_ids: None,
        }
    }
    fn new_read_deferred(
        leases: Vec<g31_linux::ImageWrite>,
        fs_waits: Vec<WaitSource>,
        deferred: Vec<(handoff::WriteSlot, Vec<u64>)>,
    ) -> Self {
        let mut skip_ids = Vec::new();
        let mut reads = Vec::with_capacity(deferred.len());
        for (slot, ids) in deferred {
            skip_ids.extend_from_slice(&ids);
            reads.push(DeferredRead { slot, ids });
        }
        Self {
            target_leases: None,
            deferred_war: Mutex::new(None),
            deferred_target_leases: Mutex::new(Vec::new()),
            read_leases: (!leases.is_empty()).then_some(leases),
            fs_waits,
            deferred_reads: Mutex::new(reads),
            deferred_skip_ids: skip_ids,
            deferred_owned: Mutex::new(Vec::new()),
            deferred_resolved_ids: Some(Arc::new(Mutex::new(Vec::new()))),
        }
    }
    fn deferred_skip_ids(&self) -> &[u64] {
        &self.deferred_skip_ids
    }
    fn has_deferred_war(&self) -> bool {
        self.deferred_war
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }
    fn resolve_deferred_war(&self) -> std::io::Result<()> {
        let Some((src_slot, targets)) = self
            .deferred_war
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        else {
            return Ok(());
        };
        let mut acquired = Vec::with_capacity(targets.len());
        {
            let mut guard = src_slot.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(leases) = guard.leases.as_mut() {
                let mut keep = Vec::with_capacity(leases.len());
                for w in leases.drain(..) {
                    if targets.iter().any(|b| w.owns(b)) {
                        acquired.push(w);
                    } else {
                        keep.push(w);
                    }
                }
                *leases = keep;
            }
        }
        for b in &targets {
            if !acquired.iter().any(|w| w.owns(b)) {
                match b.begin_image_write(None) {
                    Ok(lease) => acquired.push(lease),
                    Err(e) => {
                        handoff::restore_write_slot(&src_slot, acquired);
                        return Err(e);
                    }
                }
            }
        }
        *self
            .deferred_target_leases
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = acquired;
        Ok(())
    }
    fn merge_deferred_war(&mut self) {
        let extra = std::mem::take(
            &mut *self
                .deferred_target_leases
                .lock()
                .unwrap_or_else(|e| e.into_inner()),
        );
        if !extra.is_empty() {
            match &mut self.target_leases {
                Some(existing) => existing.extend(extra),
                None => self.target_leases = Some(extra),
            }
        }
    }
    fn has_deferred_reads(&self) -> bool {
        !self
            .deferred_reads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty()
    }
    fn resolved_ids_handle(&self) -> Option<Arc<Mutex<Vec<u64>>>> {
        self.deferred_resolved_ids.clone()
    }
    fn resolve_deferred_reads(&self) -> std::io::Result<()> {
        let pending = {
            let mut g = self
                .deferred_reads
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *g)
        };
        if pending.is_empty() {
            return Ok(());
        }
        let mut owned = self
            .deferred_owned
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut ids_guard = self
            .deferred_resolved_ids
            .as_ref()
            .map(|a| a.lock().unwrap_or_else(|e| e.into_inner()));
        for dr in pending {
            let (taken, retired_ok) = handoff::take_write_slot_ids(&dr.slot, &dr.ids);
            if let Some(leases) = taken {
                owned.extend(leases);
                if let Some(ids_out) = ids_guard.as_mut() {
                    ids_out.extend(dr.ids);
                }
            } else if retired_ok == Some(true) {
                continue;
            } else {
                return Err(std::io::Error::other("deferred read lease unavailable"));
            }
        }
        Ok(())
    }
    fn merge_deferred_reads(&mut self) {
        let extra = {
            let mut g = self
                .deferred_owned
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *g)
        };
        if !extra.is_empty() {
            match &mut self.read_leases {
                Some(existing) => existing.extend(extra),
                None => self.read_leases = Some(extra),
            }
        }
    }
    fn add_read_owned(&mut self, lease: g31_linux::ImageWrite) {
        match &mut self.read_leases {
            Some(existing) => existing.push(lease),
            None => self.read_leases = Some(vec![lease]),
        }
    }
    fn set_target(&mut self, leases: Vec<g31_linux::ImageWrite>, fs_wait: WaitSource) {
        self.target_leases = Some(leases);
        self.fs_waits.push(fs_wait);
    }
    fn add_read(&mut self, leases: Vec<g31_linux::ImageWrite>, fs_wait: WaitSource) {
        match &mut self.read_leases {
            Some(existing) => existing.extend(leases),
            None => self.read_leases = Some(leases),
        }
        self.fs_waits.push(fs_wait);
    }
    fn owned_writes(&self) -> &[g31_linux::ImageWrite] {
        self.read_leases.as_deref().unwrap_or(&[])
    }
    fn has_target_leases(&self) -> bool {
        self.target_leases.is_some()
            || self.has_deferred_war()
            || !self
                .deferred_target_leases
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_empty()
    }
    fn take_target_leases(&mut self) -> Vec<g31_linux::ImageWrite> {
        self.merge_deferred_war();
        self.target_leases.take().unwrap_or_default()
    }
    fn take_read_leases(&mut self) -> Vec<g31_linux::ImageWrite> {
        self.merge_deferred_reads();
        self.read_leases.take().unwrap_or_default()
    }
    fn finish_sync(mut self) -> Result<()> {
        let mut resolved = Vec::with_capacity(self.fs_waits.len());
        if self.target_leases.is_some()
            || self.read_leases.is_some()
            || self.has_deferred_war()
            || self.has_deferred_reads()
            || !self
                .deferred_target_leases
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_empty()
            || !self
                .deferred_owned
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_empty()
        {
            for w in &self.fs_waits {
                let Ok(fence) = w.resolve() else {
                    return Err(0x507);
                };
                resolved.push(fence);
            }
        }
        let _ = self.resolve_deferred_war();
        let _ = self.resolve_deferred_reads();
        self.merge_deferred_war();
        self.merge_deferred_reads();
        let target = self.target_leases.take();
        let read = self.read_leases.take();
        if target.is_some() || read.is_some() {
            for fence in &resolved {
                if fence.wait(std::time::Duration::from_secs(5)).is_err() {
                    drop(target);
                    drop(read);
                    return Err(0x507);
                }
            }
            for lease in target
                .into_iter()
                .flatten()
                .chain(read.into_iter().flatten())
            {
                lease.complete();
            }
        }
        Ok(())
    }
}
/// What a pass has to wait for because of the ones before it.
struct Earlier<'a> {
    chained: Option<&'a ChainedWrite>,
    ready: Vec<&'a g31_linux::Fence>,
    pending: bool,
}
impl<'a> Earlier<'a> {
    fn new(chained: Option<&'a ChainedWrite>) -> Self {
        let waits = chained.map_or(&[][..], |c| &c.fs_waits);
        let ready: Vec<_> = waits.iter().filter_map(WaitSource::as_ready).collect();
        Self {
            pending: ready.len() != waits.len(),
            ready,
            chained,
        }
    }
    fn deferred(&self) -> Option<&'a ChainedWrite> {
        self.chained
            .filter(|c| c.has_deferred_reads() || c.has_deferred_war())
    }
    fn unresolved(&self) -> bool {
        self.pending || self.deferred().is_some()
    }
    /// Fences of passes that were on their way to the kernel before.
    fn resolve(&self) -> std::io::Result<Vec<g31_linux::Fence>> {
        let mut out = Vec::new();
        if let Some(chained) = self.chained {
            for w in chained.fs_waits.iter().filter(|w| w.as_ready().is_none()) {
                out.push(w.resolve()?);
            }
            chained.resolve_deferred_war()?;
            chained.resolve_deferred_reads()?;
        }
        Ok(out)
    }
}
impl Drop for ChainedWrite {
    fn drop(&mut self) {
        self.merge_deferred_war();
        self.merge_deferred_reads();
        let mut all = self.target_leases.take().unwrap_or_default();
        if let Some(reads) = self.read_leases.take() {
            all.extend(reads);
        }
        if all.is_empty() {
            return;
        }
        let mut resolved = Vec::with_capacity(self.fs_waits.len());
        for w in &self.fs_waits {
            match w.resolve() {
                Ok(f) => resolved.push(f),
                Err(_) => {
                    drop(all);
                    return;
                }
            }
        }
        if resolved.len() == 1 {
            resolved[0].on_complete(move |ok| {
                if ok {
                    for lease in all {
                        lease.complete();
                    }
                } else {
                    drop(all);
                }
            });
        } else {
            let mut ok = true;
            for f in &resolved {
                if f.wait(std::time::Duration::from_secs(5)).is_err() {
                    ok = false;
                }
            }
            if ok {
                for lease in all {
                    lease.complete();
                }
            } else {
                drop(all);
            }
        }
    }
}

fn submit_bound(
    c: &mut Binding,
    device: &g31_linux::Device,
    colors: &super::framebuffer::Colors,
    depth: Option<&super::framebuffer::Plane>,
    flip_y: bool,
    deferred: bool,
) -> Result<Flush> {
    let mut none = None;
    submit_bound_with(c, device, colors, depth, None, flip_y, deferred, &mut none)
}

/// The depth and stencil that the plane has everywhere before the next pass,
/// or any value if it is still undefined.
fn uniform_zs(
    c: &Binding,
    depth: Option<&super::framebuffer::Plane>,
    window: bool,
) -> Option<(f32, u8)> {
    if window && c.frames.default_zs_clear.is_some() {
        return c.frames.default_zs_clear;
    }
    let state = &depth?.initialized;
    state
        .uniform_clear()
        .or_else(|| state.is_undefined().then_some((1.0, 0)))
}

/// `leave_out_zs` is the caller's decision on `Inputs::leaves_out_zs`, if it
/// had to make one before.
#[allow(clippy::too_many_arguments)]
fn submit_bound_with(
    c: &mut Binding,
    device: &g31_linux::Device,
    colors: &super::framebuffer::Colors,
    depth: Option<&super::framebuffer::Plane>,
    leave_out_zs: Option<bool>,
    flip_y: bool,
    deferred: bool,
    chained: &mut Option<ChainedWrite>,
) -> Result<Flush> {
    if !deferred && c.inputs.is_oversized() {
        return parts::submit(c, device, colors, depth, leave_out_zs, flip_y, chained);
    }
    submit_part(
        c,
        device,
        colors,
        depth,
        leave_out_zs,
        flip_y,
        deferred,
        chained,
    )
}

#[allow(clippy::too_many_arguments)]
fn submit_part(
    c: &mut Binding,
    device: &g31_linux::Device,
    colors: &super::framebuffer::Colors,
    depth: Option<&super::framebuffer::Plane>,
    leave_out_zs: Option<bool>,
    flip_y: bool,
    deferred: bool,
    chained: &mut Option<ChainedWrite>,
) -> Result<Flush> {
    let attempt = |c: &mut Binding, chained: &mut Option<ChainedWrite>| {
        try_submit_bound(
            c,
            device,
            colors,
            depth,
            leave_out_zs,
            flip_y,
            deferred,
            chained,
        )
    };
    // The caller waits for the passes of this context and tries again, unless
    // there are none.
    let alone = c.inputs.detached.is_empty();
    let refusal = |result: &Result<Flush>| match *result {
        Ok(Flush::Rejected(g31_abi::BUSY)) => {
            alone.then(|| std::io::Error::other("another context uses one of its images"))
        }
        Err(0x507) | Ok(Flush::Rejected(0 | -1)) => None,
        Err(code) => Some(handoff::refused(code)),
        Ok(Flush::Rejected(g31_abi::NO_MEMORY)) => Some(handoff::refused(OUT_OF_MEMORY)),
        Ok(Flush::Rejected(_)) => Some(handoff::refused(INVALID_OPERATION)),
        Ok(_) => None,
    };
    let mut result = attempt(c, chained);
    // Storage that finished passes keep for later ones can be in the way.
    if refusal(&result).is_some_and(|e| g31_linux::out_of_memory(&e))
        && c.batch_pool
            .as_ref()
            .is_some_and(g31_linux::BatchPool::purge)
    {
        result = attempt(c, chained);
    }
    match refusal(&result) {
        // The commands are still recorded. They would fail in the same way
        // the next time, and with them everything that follows.
        Some(error) if !deferred => {
            Ok(c.inputs
                .leave_out(device, &error, Vec::new(), chained.take()))
        }
        _ => result,
    }
}

#[allow(clippy::too_many_arguments)]
fn try_submit_bound(
    c: &mut Binding,
    device: &g31_linux::Device,
    colors: &super::framebuffer::Colors,
    depth: Option<&super::framebuffer::Plane>,
    leave_out_zs: Option<bool>,
    flip_y: bool,
    deferred: bool,
    chained: &mut Option<ChainedWrite>,
) -> Result<Flush> {
    use g31_linux::{ColorLoad, MrtColor};
    try_promote_leading_clear(c, colors, flip_y, depth);
    try_promote_fullscreen_clear(c, colors);
    let dst = colors.iter().flatten().next().ok_or(INVALID_OPERATION)?;
    let count = colors
        .iter()
        .rposition(Option::is_some)
        .ok_or(INVALID_OPERATION)?
        + 1;
    if pending_indirect(c) {
        drain_server_waits(c)?;
        // The Linux group, including its Keep snapshots, owns the write
        // lease. Acquiring a second one below would conflict with itself.
        return gpu_draw::take(c, device, colors, flip_y);
    }
    // The indexed pass keeps an implicit destination alpha of one for X
    // formats even when no other draw buffer is selected. In release mode,
    // fixed-function blends never read destination alpha and scanout ignores X.
    let opaque_needs_mrt = dst.opaque()
        && (cfg!(any(test, debug_assertions))
            || c.inputs.pending.iter().any(|p| {
                matches!(
                    p.blend0(),
                    g31_linux::BlendMode::Logic(_) | g31_linux::BlendMode::Advanced(_)
                )
            }));
    let multi = count > 1
        || opaque_needs_mrt
        || !c.inputs.barriers.is_empty()
        || c.inputs.pending.iter().any(|p| {
            p.generated.is_some() || p.raster.expands() || p.state.program.output_mask() & !1 != 0
        });
    let clear_rgba = |v: u32| -> [u8; 4] {
        let mut bytes = v.to_le_bytes();
        if dst.opaque() {
            bytes[3] = 255;
        }
        bytes
    };
    let server_waits = if deferred {
        drain_server_waits(c)?;
        Vec::new()
    } else {
        active_server_waits(c, device.id())?
    };
    let server_refs: Vec<&g31_linux::Fence> = server_waits.iter().collect();
    let target = stream::color(dst);
    let (has_depth, has_stencil) = c.frames.aspects();
    let i = &mut c.inputs;
    if i.submission_failed {
        return Ok(Flush::Rejected(-1));
    }
    let needs_bands = g31_linux::Device::needs_scissored_fragment_bands(
        dst.size,
        flip_y,
        i.pending.iter().map(|p| {
            (
                &*p.state.program,
                p.primitives() * p.raster.passes(),
                p.raster.scissor_box(),
            )
        }),
    );
    if (needs_bands || c.force_tile_rows) && (deferred || multi || dst.samples == 4) {
        return Err(INVALID_OPERATION);
    }
    let attached = if flip_y {
        c.frames.default_zs
    } else {
        depth.is_some()
    };
    let mut images: Vec<Option<super::texture::Prepared>> = Vec::new();
    if images.try_reserve_exact(i.pending.len()).is_err() {
        return Ok(Flush::Rejected(g31_abi::NO_MEMORY));
    }
    let local;
    let plane = if attached {
        let p = if let Some(p) = depth {
            p
        } else {
            let Ok(p) = super::framebuffer::Plane::allocate(device, dst.size) else {
                return Ok(Flush::Rejected(g31_abi::NO_MEMORY));
            };
            local = p;
            &local
        };
        Some(p)
    } else {
        None
    };
    let (effective_reset_zs, clear_depth, clear_stencil, prior_materialized) = if i.reset_zs {
        (true, i.depth, i.stencil, false)
    } else if flip_y
        && !cfg!(any(test, debug_assertions))
        && let Some((d, s)) = c.frames.default_zs_clear
    {
        (true, d, s, false)
    } else if !flip_y && let Some(p) = depth {
        if let Some((d, s)) = p.initialized.uniform_clear() {
            (true, d, s, false)
        } else {
            (false, i.depth, i.stencil, p.initialized.is_materialized())
        }
    } else {
        (
            false,
            i.depth,
            i.stencil,
            depth.is_some_and(|p| p.initialized.is_materialized()),
        )
    };
    let clears_touch_zs = i.clears.iter().any(|cl| cl.2 & 0x500 != 0);
    let no_zs_use =
        leave_out_zs.unwrap_or_else(|| i.leaves_out_zs(dst.samples, depth, effective_reset_zs));
    let elide_reset_zs =
        (!flip_y || !cfg!(any(test, debug_assertions))) && effective_reset_zs && no_zs_use;
    let elide_untouched_zs = !cfg!(any(test, debug_assertions)) && !effective_reset_zs && no_zs_use;
    let elide_zs = elide_reset_zs || elide_untouched_zs;
    let ds = if elide_zs {
        None
    } else {
        plane.map(|p| g31_linux::DepthStencil {
            format: g31_linux::DepthFormat::D24S8,
            offset: 0,
            buffer: &p.buffer,
            stride: p.stride,
            clear_depth,
            clear_stencil,
        })
    };
    let depth_publish = if elide_reset_zs {
        super::framebuffer::DepthPublish::UniformClear(clear_depth, clear_stencil)
    } else if elide_untouched_zs {
        super::framebuffer::DepthPublish::Keep
    } else {
        super::framebuffer::DepthPublish::Materialized
    };
    let dirties_stencil = i.dirties_stencil();
    let mut last_host: Option<(&super::texture::Sample, usize)> = None;
    // Without a pass of this context in flight, what is in the way belongs to
    // another one.
    let alone = !deferred && i.detached.is_empty();
    let others = if alone {
        super::texture::Others::Join
    } else {
        super::texture::Others::Report
    };
    // A pass can sample an image that it also writes, such as another level
    // of the same texture. The write lease that it takes covers that read.
    let mut covered = handoff::SmallIds::new();
    for &id in chained
        .as_ref()
        .map_or(&[][..], ChainedWrite::deferred_skip_ids)
    {
        covered.push(id);
    }
    for p in colors
        .iter()
        .flatten()
        .chain((!elide_zs).then_some(plane).flatten())
    {
        covered.push(p.buffer.mapping().reservation);
    }
    if handoff::others::listed() {
        let reads: Vec<u64> = i
            .pending
            .iter()
            .flat_map(|p| {
                let state = &p.state;
                let first = state.texture.iter();
                first
                    .chain(state.second_texture.as_deref())
                    .chain(&state.extra_textures)
            })
            .filter_map(super::texture::Sample::gpu_reservation)
            .collect();
        handoff::others::settle(Some(c.owner), &reads, &covered);
    }
    for packet in &i.pending {
        if let Some(generation) = packet.occlusion.as_ref()
            && let Err(code) = generation.report(device)
        {
            if code == 0x507 {
                i.lose();
                return Ok(Flush::Rejected(-1));
            }
            return Err(code);
        }
        let owned_writes = chained.as_ref().map_or(&[][..], ChainedWrite::owned_writes);
        if packet.state.second_texture.is_none()
            && packet.state.extra_textures.is_empty()
            && let Some(s) = packet.state.texture.as_ref()
            && let Some((prev_s, prev_idx)) = last_host
            && s.same_host_key(prev_s)
            && let Some(cloned) = images[prev_idx]
                .as_ref()
                .and_then(super::texture::Prepared::clone_host)
        {
            images.push(Some(cloned));
            continue;
        }
        match packet
            .state
            .texture
            .as_ref()
            .map(|s| {
                s.prepare_draw_all(
                    device,
                    packet.state.second_texture.as_deref(),
                    &packet.state.extra_textures,
                    owned_writes,
                    &covered,
                    others,
                )
            })
            .transpose()
        {
            Ok(t) => {
                if packet.state.second_texture.is_none()
                    && packet.state.extra_textures.is_empty()
                    && let Some(s) = packet.state.texture.as_ref()
                    && t.is_some()
                    && s.host_snapshot()
                {
                    last_host = Some((s, images.len()));
                }
                images.push(t);
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                // A sampled shared image may still have a writer. No
                // command has escaped and the exact packet can retry.
                return Ok(Flush::Rejected(g31_abi::BUSY));
            }
            Err(e) => {
                return Ok(Flush::Rejected(
                    if e.kind() == std::io::ErrorKind::OutOfMemory {
                        g31_abi::NO_MEMORY
                    } else {
                        g31_abi::INVALID_LAYOUT
                    },
                ));
            }
        }
    }
    let acquire = || {
        let buffers = colors
            .iter()
            .flatten()
            .map(|p| &p.buffer)
            .chain((!elide_zs).then_some(plane).flatten().map(|z| &z.buffer));
        if alone {
            super::framebuffer::acquire_writes_waiting(buffers)
        } else {
            super::framebuffer::acquire_writes(buffers)
        }
    };
    let permit = if deferred {
        match device.reserve_stream() {
            Ok(value) => Some(if multi { value } else { value.single_target() }),
            Err(_) if device.is_lost() => {
                i.lose();
                return Ok(Flush::Rejected(-1));
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                return Ok(Flush::Rejected(g31_abi::BUSY));
            }
            Err(_) => return Err(OUT_OF_MEMORY),
        }
    } else {
        None
    };
    let prepared = if deferred {
        polygon::Prepared::plan(i, dst.size, has_depth)
    } else {
        polygon::Prepared::new(device, i, dst.size, has_depth)
    };
    let expanded = match prepared {
        Ok(sources) => sources,
        Err(0x507) => {
            i.lose();
            return Ok(Flush::Rejected(-1));
        }
        Err(e) => return Err(e),
    };
    let layout = stream::Layout {
        multi,
        opaque: dst.lacks_alpha(),
        flip_y,
        attached: attached && !elide_zs,
        has_depth: has_depth && !elide_zs,
        has_stencil: has_stencil && !elide_zs,
        operations: i.operation_count(),
    };
    /// What the commands of the pass became.
    enum Direct<'a> {
        /// Whole draws, with one target and one sample.
        Draws(Vec<g31_linux::ListDraw<'a>>),
        /// Whole draws and clears, with several targets or samples.
        Ops(Vec<g31_linux::PassOp<'a>>),
        Lists(g31_linux::PreparedLists<'a>),
        /// Single primitives.
        Ordered(stream::Commands<'a>),
    }
    // Ultra-fast baked single-draw IndexedMesh path: bypasses PreparedLists,
    // Plan, and full descriptor re-encoding whenever a retired baked slot
    // already holds the static hardware descriptors and staged mesh inputs.
    if !deferred
        && !multi
        && dst.samples == 0
        && (!dst.bgra() || !cfg!(any(test, debug_assertions)))
        && !needs_bands
        && !c.force_tile_rows
        && !c.trace_lists
        && c.mesh_lists
        && c.packed_triangles
        && c.batch_pool.is_some()
        && c.batch_encoder.is_none()
        && !i.observed()
        && server_refs.is_empty()
        && (ds.is_none() || effective_reset_zs)
        && chained.as_ref().is_none_or(|ch| {
            ch.has_target_leases()
                && !ch.has_deferred_war()
                && ch.read_leases.is_none()
                && ch.fs_waits.len() == 1
                && ch.fs_waits[0].as_ready().is_some()
        })
        && let Some(clear_color) = i.clear
        && i.pending.len() == 1
        && images[0].is_none()
        && i.pending[0].raster.passes() == 1
        && let Some(indexed) = &i.pending[0].indexed
    {
        let packet = &i.pending[0];
        let state = layout.raster(packet, dst.size[1], 0)?;
        let (mut state, external) =
            polygon::state_for(packet, state, 0, 0, dst.size, layout.has_depth)?;
        if !external {
            state.uv = None;
            state.colors = None;
            state.position_z = None;
            let write = if chained.is_some() {
                Vec::new()
            } else {
                match acquire() {
                    Ok(write) => write,
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        return Ok(Flush::Rejected(g31_abi::BUSY));
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::OutOfMemory => {
                        return Ok(Flush::Rejected(g31_abi::NO_MEMORY));
                    }
                    Err(_) => return Ok(Flush::Rejected(g31_abi::INVALID_LAYOUT)),
                }
            };
            let forward = c.forward_pixels.then(|| device.with_forward_pixel_kill());
            let dev = forward.as_ref().unwrap_or(device);
            let pooled = c.batch_pool.as_ref().map(|pool| dev.with_batch_pool(pool));
            let packed_device = pooled.as_ref().unwrap_or(dev);
            match packed_device.try_submit_indexed_fast(
                &indexed.mesh,
                &packet.state.program,
                &packet.state.values,
                state,
                target,
                u64::from(dst.offset),
                clear_rgba(clear_color),
                ds,
                chained
                    .as_ref()
                    .and_then(|prev| prev.fs_waits.first().and_then(WaitSource::as_ready)),
            ) {
                Ok(Some(fence)) => {
                    drop(expanded);
                    i.submitted(true);
                    if let Some(z) = plane {
                        z.initialized.publish(depth_publish, dirties_stencil);
                    }
                    let write = chained
                        .as_mut()
                        .filter(|ch| ch.has_target_leases())
                        .map_or(write, ChainedWrite::take_target_leases);
                    let held = chained
                        .as_mut()
                        .map_or_else(Vec::new, ChainedWrite::take_read_leases);
                    return Ok(Flush::Active {
                        fence,
                        write,
                        held,
                        _reads: images,
                    });
                }
                Ok(None) => {
                    // Cold slot miss before any GPU submission: restore the
                    // untouched leases so the standard path can acquire cleanly.
                    for lease in write {
                        lease.complete();
                    }
                }
                Err(e) => {
                    drop(expanded);
                    return Ok(i.leave_out(device, &e, write, chained.take()));
                }
            }
        }
    }
    let keep_color = i.clear.is_none();
    let color_rgba = i.clear.map_or([0; 4], clear_rgba);
    let can_preload = !cfg!(any(test, debug_assertions)) && !indexed::strict_audit();
    let restore_zs = can_preload && ds.is_some() && !effective_reset_zs && prior_materialized;
    let depth_only_restore = restore_zs
        && !clears_touch_zs
        && i.pending
            .iter()
            .all(|p| !p.raster.writes_zs() && !p.raster.uses_stencil());
    let full_zs_restore = restore_zs && !depth_only_restore;
    let preload_extra = usize::from(keep_color) + usize::from(restore_zs) + i.clears.len();
    let mut preload_color: Option<g31_linux::SampledImage> = None;
    let mut preload_depth: Option<g31_linux::SampledImage> = None;
    let mut tile_bounds_opt: Option<[u32; 4]> = None;
    let prepared_clears: Vec<stream::PreparedClear>;
    // A cleared MSAA target needs no per-sample preload. Keep existing
    // color or depth, observations and mid-pass clears on the ordered path.
    let layered_clear = dst.samples == 4
        && !keep_color
        && (ds.is_none() || effective_reset_zs)
        && !i.observed()
        && i.clears.is_empty()
        && !c.trace_lists
        && !indexed::strict_audit();
    let load = i
        .clear
        .map_or(ColorLoad::Keep, |v| ColorLoad::Clear(clear_rgba(v)));
    let restore = ds.is_some() && !effective_reset_zs && prior_materialized;
    let targets = colors.each_ref().map(|p| {
        p.as_ref().map(|plane| MrtColor {
            opaque: plane.opaque(),
            rg16f: plane.rg16f(),
            target: stream::color(plane),
            offset: u64::from(plane.offset),
            load,
        })
    });
    let targets = g31_linux::DrawTargets {
        colors: &targets[..count],
        depth: ds,
        restore,
        samples: dst.samples,
    };
    // Whether the pass can go to the GPU as a whole, without any other job.
    let whole = !deferred
        && can_preload
        && !c.trace_lists
        && !needs_bands
        && !c.force_tile_rows
        && i.barriers.is_empty()
        && i.gpu_draw.is_none();
    let one = !multi && dst.samples == 0;
    let rasters = if deferred {
        stream::Rasters::default()
    } else {
        stream::Rasters::new(&layout, &i.pending, dst.size[1], dst.samples)?
    };
    let commands = if deferred {
        None
    } else {
        let list = stream::ImageList::Slice(&images);
        let ops = if whole && !one {
            let ops = layout.ops(dst, &i.pending, &i.clears, list, &rasters)?;
            ops.filter(|ops| device.accepts_ops(&targets, ops))
        } else {
            None
        };
        let listed = (c.mesh_lists || c.packed_arrays)
            && c.packed_triangles
            && !multi
            && (dst.samples == 0 || layered_clear)
            && (!dst.bgra() || can_preload)
            && !needs_bands
            && !c.force_tile_rows
            && i.pending.len() + preload_extra <= g31_linux::MAX_PACKED_DRAWS
            && (ds.is_none() || effective_reset_zs || !prior_materialized || restore_zs)
            && (!keep_color || can_preload);
        let lists = || {
            i.prepare_arrays(
                layout.operations,
                c.mesh_lists,
                c.trace_lists,
                c.packed_arrays,
            )
        };
        let mut found = ops.map(Direct::Ops);
        if found.is_none() && listed && (whole && one || lists()) {
            let mut preload_ok = true;
            if keep_color {
                match stream::color(dst).load_view(device, dst.offset) {
                    Ok(v) => preload_color = Some(v),
                    Err(_) => preload_ok = false,
                }
            }
            if preload_ok
                && restore_zs
                && let Some(d) = ds
            {
                match device.depth_restore_view(&d, dst.size) {
                    Ok(v) => preload_depth = Some(v),
                    Err(_) => preload_ok = false,
                }
            }
            if preload_ok {
                prepared_clears = layout.prepare_clears(dst.size[1], &i.clears)?;
                let tile_clip = if keep_color
                    && (ds.is_none() || depth_only_restore || full_zs_restore)
                    && i.clears.is_empty()
                {
                    stream::pass_tile_bounds(dst.size, &i.pending, &rasters)
                } else {
                    None
                };
                let bounds = tile_clip.map(|(_, tb)| tb);
                let draws = layout.list_draws(
                    dst.size,
                    &i.pending,
                    &prepared_clears,
                    list,
                    &rasters,
                    stream::Preload {
                        color_geometry: None,
                        color: preload_color.as_ref(),
                        color_scissor: None,
                        depth_only: preload_depth.as_ref(),
                        depth_full: full_zs_restore,
                    },
                )?;
                if let Some(draws) = draws {
                    if whole && one && device.accepts_draws(ds, &draws) {
                        tile_bounds_opt = bounds;
                        found = Some(Direct::Draws(draws));
                    } else if lists()
                        && let Some(batch) =
                            layout.lists_of(dst.size, dst.stride, color_rgba, &draws)?
                    {
                        tile_bounds_opt = bounds;
                        found = Some(Direct::Lists(batch));
                    }
                }
            }
        }
        Some(match found {
            Some(found) => found,
            None => Direct::Ordered(layout.commands(dst, &i.pending, &i.clears, list, &expanded)?),
        })
    };
    // Acquire only after preparing the sampled inputs. A busy alias
    // fails without waiting under the context lock or changing storage.
    // Reuse stolen output target leases and chain JS0 on producer/prior fences
    // across Direct::Lists, single-RT Ordered, and MRT Ordered passes.
    // Only the packed layered submission accepts chained fences for a
    // four-sample target. The streamed fallback finishes them first.
    let layered_lists = matches!(&commands, Some(Direct::Ops(_)))
        || layered_clear && matches!(&commands, Some(Direct::Lists(_)));
    let use_chained = chained.is_some()
        && !deferred
        && (dst.samples == 0 || layered_lists)
        && !needs_bands
        && !c.force_tile_rows;
    let same_target_chain = use_chained
        && chained
            .as_ref()
            .is_some_and(ChainedWrite::has_target_leases);
    if !use_chained
        && let Some(prev) = chained.take()
        && prev.finish_sync().is_err()
    {
        i.lose();
        return Err(0x507);
    }
    let write = if same_target_chain {
        Vec::new()
    } else {
        match acquire() {
            Ok(write) => write,
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                return Ok(Flush::Rejected(g31_abi::BUSY));
            }
            Err(e) if e.kind() == std::io::ErrorKind::OutOfMemory => {
                return Ok(Flush::Rejected(g31_abi::NO_MEMORY));
            }
            Err(_) => return Ok(Flush::Rejected(g31_abi::INVALID_LAYOUT)),
        }
    };
    // Use a local view. Context ownership serializes successive passes,
    // and submissions through other views of the same file stay independent.
    let threaded = c
        .batch_encoder
        .as_ref()
        .filter(|_| !deferred)
        .map(|e| device.with_batch_encoder(e));
    let device = threaded.as_ref().unwrap_or(device);
    let Some(commands) = commands else {
        let submission = stream::Submission {
            permit: permit.ok_or(INVALID_OPERATION)?,
            images,
            expanded,
            write,
            colors: colors.clone(),
            depth: if elide_zs { None } else { plane.cloned() },
            depth_state: plane.map(|p| (p.initialized.clone(), depth_publish, dirties_stencil)),
            zs: (clear_depth, clear_stencil),
            count,
            layout,
            restore,
        };
        return Ok(submission.start(device, i));
    };
    // The pool belongs to this context, not its share group. Only pass
    // the view to an entire packed submission. Ordered fallback and
    // deferred continuations still use the original device.
    let forward = (c.forward_pixels && !multi && dst.samples == 0 && !i.observed())
        .then(|| device.with_forward_pixel_kill());
    let device = forward.as_ref().unwrap_or(device);
    let pooled = c
        .batch_pool
        .as_ref()
        .filter(|_| !i.observed())
        .map(|pool| device.with_batch_pool(pool));
    let packed_device = pooled.as_ref().unwrap_or(device);
    let list_ds = if restore_zs {
        ds.map(|d| g31_linux::DepthStencil {
            format: g31_linux::DepthFormat::D24S8,
            clear_depth: 1.0,
            clear_stencil: 0,
            ..d
        })
    } else {
        ds
    };
    let opts = g31_linux::ListSubmitOpts {
        store_zs: !depth_only_restore && !i.discard_zs,
        allow_crc: !keep_color && !full_zs_restore && i.clears.is_empty(),
        tile_bounds: tile_bounds_opt,
    };
    let earlier = Earlier::new(chained.as_ref());
    let resolve = || earlier.resolve();
    let queries = i.queries_in_pass()?;
    let waits = g31_linux::PassWaits {
        inputs: &server_refs,
        fragment: &earlier.ready,
        deferred: earlier.unresolved().then_some(&resolve as _),
        writes: chained.as_ref().map_or(&[], ChainedWrite::owned_writes),
        reads: earlier.deferred().map(|prev| &prev.deferred_owned),
        queries: &queries,
    };
    let submitted = match commands {
        Direct::Lists(batch) if layered_clear => {
            // Resolve every chained producer and WAR reader, including one
            // still on a worker, before anything of this pass is submitted.
            // They gate its fragment job, the only writer of the planes.
            let mut resolved: Vec<g31_linux::Fence> = Vec::new();
            if use_chained && let Some(prev) = chained.as_mut() {
                let mut ok = true;
                for w in &prev.fs_waits {
                    match w.resolve() {
                        Ok(f) => resolved.push(f),
                        Err(_) => {
                            ok = false;
                            break;
                        }
                    }
                }
                ok = ok
                    && prev.resolve_deferred_war().is_ok()
                    && prev.resolve_deferred_reads().is_ok();
                if !ok {
                    drop(batch);
                    drop(expanded);
                    i.submitted(false);
                    return Ok(Flush::Rejected(-1));
                }
                prev.merge_deferred_war();
                prev.merge_deferred_reads();
            }
            let fs_waits: Vec<&g31_linux::Fence> = resolved.iter().collect();
            let owned_writes = if use_chained {
                chained.as_ref().map_or(&[][..], ChainedWrite::owned_writes)
            } else {
                &[]
            };
            packed_device.submit_lists_msaa4_waits(
                batch,
                target,
                u64::from(dst.offset),
                ds,
                &server_refs,
                &fs_waits,
                owned_writes,
            )
        }
        Direct::Draws(draws) => {
            let target = g31_linux::DrawTarget {
                color: target,
                offset: u64::from(dst.offset),
                clear: color_rgba,
                depth: list_ds,
                opts,
            };
            handoff::submit_list(packed_device, &layout, &target, &draws, waits)
        }
        Direct::Ops(ops) => packed_device.submit_ops(&targets, &ops, waits),
        Direct::Lists(mut batch) => {
            if c.trace_lists {
                batch.trace_timestamps();
            }
            packed_device.submit_lists_deferred_waits_opts(
                batch,
                target,
                u64::from(dst.offset),
                list_ds,
                waits.inputs,
                waits.fragment,
                waits.deferred,
                waits.writes,
                waits.reads,
                opts,
            )
        }
        Direct::Ordered(stream::Commands { ops, mrt }) => {
            if multi {
                packed_device.render_pass_streamed_mrt_ordered_chained_deferred(
                    targets.colors,
                    &mrt,
                    ds,
                    restore,
                    dst.samples,
                    waits.inputs,
                    &i.barriers,
                    waits.fragment,
                    waits.deferred,
                    waits.writes,
                    waits.reads,
                )
            } else {
                let mut resolved_waits: Vec<g31_linux::Fence> = Vec::new();
                if use_chained && let Some(prev) = chained.as_mut() {
                    for w in &prev.fs_waits {
                        match w.resolve() {
                            Ok(f) => resolved_waits.push(f),
                            Err(_) => {
                                drop(expanded);
                                i.submitted(false);
                                return Ok(Flush::Rejected(-1));
                            }
                        }
                    }
                    if prev.resolve_deferred_war().is_err()
                        || prev.resolve_deferred_reads().is_err()
                    {
                        drop(expanded);
                        i.submitted(false);
                        return Ok(Flush::Rejected(-1));
                    }
                    prev.merge_deferred_war();
                    prev.merge_deferred_reads();
                }
                let wait_refs: Vec<&g31_linux::Fence> = resolved_waits.iter().collect();
                let owned_writes = if use_chained {
                    chained.as_ref().map_or(&[][..], ChainedWrite::owned_writes)
                } else {
                    &[]
                };
                if dst.samples == 4 {
                    packed_device.render_pass_streamed_msaa4(
                        target,
                        u64::from(dst.offset),
                        load,
                        &ops,
                        ds,
                        restore,
                        &server_refs,
                    )
                } else {
                    let offset = u64::from(dst.offset);
                    let mut sizes = [0; g31_linux::MAX_PACKED_DRAWS];
                    let tiled = if needs_bands || c.force_tile_rows {
                        packed_device.try_render_tiled_with_limit(
                            target,
                            offset,
                            load,
                            &ops,
                            ds,
                            restore,
                            &server_refs,
                            c.force_tile_rows,
                            c.tile_row_limit,
                        )
                    } else {
                        Ok(None)
                    };
                    let candidate = match tiled {
                        Ok(None) if needs_bands || c.force_tile_rows => {
                            return Err(INVALID_OPERATION);
                        }
                        Ok(None)
                            if !use_chained
                                && c.packed_triangles
                                && !restore
                                && i.clear.is_some()
                                && (!dst.bgra()
                                    || (!cfg!(any(test, debug_assertions))
                                        && !indexed::strict_audit()))
                                && let Some(runs) =
                                    i.triangle_runs(ops.len(), &mut sizes, c.mesh_lists) =>
                        {
                            packed_device.try_render_packed(
                                target,
                                offset,
                                load,
                                &ops,
                                runs,
                                ds,
                                restore,
                                &server_refs,
                            )
                        }
                        other => other,
                    };
                    // Only a preflight decline may replay through the per-triangle
                    // path. A submit error could already have written the attachment.
                    match candidate {
                        Ok(Some(fence)) => Ok(fence),
                        Ok(None) => packed_device.render_pass_streamed_chained(
                            target,
                            offset,
                            load,
                            &ops,
                            ds,
                            restore,
                            &server_refs,
                            &wait_refs,
                            owned_writes,
                        ),
                        Err(e) => Err(e),
                    }
                }
            }
        }
    };
    drop(expanded);
    // A submitted or uncertain batch must never be replayed. Earlier
    // allocation/validation errors leave the recorded commands intact.
    let fence = match submitted {
        Ok(fence) => fence,
        Err(e) => return Ok(i.leave_out(device, &e, write, chained.take())),
    };
    // Who asks for a query expects that no recorded draw has it anymore.
    let free = !i.observed() && !i.pending.is_empty();
    if !cfg!(any(test, debug_assertions)) && flip_y && !deferred && free {
        let old = std::mem::take(&mut i.pending);
        handoff::offload_drop(old);
    }
    i.submitted(true);
    if !flip_y {
        c.inputs.record_fbo_output(dst.buffer.mapping().reservation);
        if let Some(d) = depth {
            c.inputs.record_fbo_output(d.buffer.mapping().reservation);
        }
    }
    if let Some(z) = plane {
        z.initialized.publish(depth_publish, dirties_stencil);
    }
    if flip_y {
        if elide_reset_zs {
            c.frames.default_zs_clear = Some((clear_depth, clear_stencil));
        } else if ds.is_some() {
            c.frames.default_zs_clear = None;
        }
    }
    let mut write = write;
    let mut held = Vec::new();
    if let Some(mut ch) = chained.take() {
        write.extend(ch.take_target_leases());
        held.extend(ch.take_read_leases());
    }
    Ok(Flush::Active {
        fence,
        write,
        held,
        _reads: images,
    })
}
pub(super) fn lookup(name: &[u8]) -> *const c_void {
    for entry in [feedback::lookup(name), query::lookup(name)] {
        if !entry.is_null() {
            return entry;
        }
    }
    let storage = storage::lookup(name);
    if !storage.is_null() {
        return storage;
    }
    let conventional = vao::conventional::lookup(name);
    if !conventional.is_null() {
        return conventional;
    }
    let mapped = buffer::lookup(name);
    if !mapped.is_null() {
        return mapped;
    }
    match name {
        b"glBlendBarrier" => blend_barrier as _,
        b"glFramebufferFetchBarrierEXT" => framebuffer_fetch_barrier as _,
        b"glGenBuffers" | b"glGenBuffersARB" => generate as _,
        b"glBindBuffer" | b"glBindBufferARB" => bind_buffer as _,
        b"glDeleteBuffers" | b"glDeleteBuffersARB" => delete as _,
        b"glIsBuffer" | b"glIsBufferARB" => is_buffer as _,
        b"glBufferData" | b"glBufferDataARB" => data as _,
        b"glBufferSubData" | b"glBufferSubDataARB" => subdata as _,
        b"glVertexAttribPointer" => attribute as _,
        b"glEnableVertexAttribArray" => enabled as _,
        b"glDisableVertexAttribArray" => disabled as _,
        b"glDrawArrays" => arrays as _,
        b"glDrawArraysIndirect" => gpu_draw::arrays as _,
        b"glDrawElementsIndirect" => gpu_draw::elements as _,
        b"glDrawElements" => elements as _,
        b"glDrawElementsBaseVertex"
        | b"glDrawElementsBaseVertexEXT"
        | b"glDrawElementsBaseVertexOES" => base_elements as _,
        b"glDrawRangeElements" => range_elements as _,
        b"glDrawRangeElementsBaseVertex"
        | b"glDrawRangeElementsBaseVertexEXT"
        | b"glDrawRangeElementsBaseVertexOES" => range_base_elements as _,
        b"glMultiDrawArrays" => multi::arrays as _,
        b"glMultiDrawElements" => multi::elements as _,
        b"glMultiDrawElementsBaseVertex" => multi::base_elements as _,
        b"glDrawArraysInstanced" | b"glDrawArraysInstancedARB" | b"glDrawArraysInstancedEXT" => {
            instanced_arrays as _
        }
        b"glDrawElementsInstanced"
        | b"glDrawElementsInstancedARB"
        | b"glDrawElementsInstancedEXT" => instanced_elements as _,
        b"glDrawElementsInstancedBaseVertex"
        | b"glDrawElementsInstancedBaseVertexEXT"
        | b"glDrawElementsInstancedBaseVertexOES" => instanced_base_elements as _,
        _ => vao::lookup(name),
    }
}

#[cfg(test)]
mod tests {
    use super::super::dispatch::table;
    use super::*;
    use std::ptr::null_mut;

    #[test]
    fn fullscreen_triangles_require_a_diagonal_in_either_winding() {
        let corners = [[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]];
        let [a, b, c, d] = corners;
        // Both triangles have half the area and the pair contains all four
        // corners, but their common bottom edge leaves a hole at the top.
        assert!(!two_tris_cover_unit_square([[a, b, c], [a, b, d]]));
        // Exhaust all six corner choices, including independent reversed
        // windings, swapped triangles, duplicates and every shared side.
        for mut code in 0..4usize.pow(6) {
            let mut ids: [[usize; 3]; 2] = std::array::from_fn(|_| {
                std::array::from_fn(|_| {
                    let id = code % 4;
                    code /= 4;
                    id
                })
            });
            let tris = ids.map(|t| t.map(|i| corners[i]));
            for tri in &mut ids {
                tri.sort_unstable();
            }
            ids.sort_unstable();
            let expected = matches!(ids, [[0, 1, 2], [0, 2, 3]] | [[0, 1, 3], [1, 2, 3]]);
            assert_eq!(two_tris_cover_unit_square(tris), expected, "{tris:?}");
        }
    }

    #[test]
    fn fullscreen_triangles_reject_even_one_inexact_corner_coordinate() {
        let [a, b, c, d] = [[-1f32, -1.], [1., -1.], [1., 1.], [-1., 1.]];
        let pair = [[a, b, c], [c, d, a]];
        for i in 0..2 {
            for j in 0..3 {
                for axis in 0..2 {
                    let x = pair[i][j][axis];
                    for bad in [
                        x.next_down(),
                        x.next_up(),
                        0.,
                        f32::INFINITY,
                        f32::NEG_INFINITY,
                        f32::NAN,
                    ] {
                        let mut changed = pair;
                        changed[i][j][axis] = bad;
                        assert!(!two_tris_cover_unit_square(changed), "{changed:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn captures_interleaved_vertices_shared_with_element_indices() {
        let mut names = Names::default();
        let name = names.gen_names(1).unwrap();
        let buf = names.bind(name, false).unwrap().unwrap();
        let mut inputs = Inputs::default();
        let array = inputs.vaos.active_mut().unwrap();
        array.element = Some(buf.clone());
        let v = &mut array.attrs[0];
        v.offset = 4;
        v.stride = 12;
        v.enabled = true;
        v.buffer = Some(buf.clone());
        v.set_vec2();
        let points = [[0.0f32, 0.5], [-1.0, 0.0], [0.25, 1.0]];
        {
            let mut b = lock(&buf);
            b.resize(36).unwrap();
            b.data[..3].copy_from_slice(&[2, 1, 0]);
            for (ix, p) in points.iter().enumerate() {
                let at = 4 + ix * 12;
                b.data[at..at + 4].copy_from_slice(&p[0].to_le_bytes());
                b.data[at + 4..at + 8].copy_from_slice(&p[1].to_le_bytes());
            }
            assert_eq!(b.resize(LIMIT + 1), Err(OUT_OF_MEMORY));
            assert_eq!(b.data.len(), 36);
        }
        let captured = inputs.capture(0, 3, Some((0, 1))).unwrap();
        assert_eq!(inputs.capture(0, 3, None).unwrap(), [points]);
        assert!(inputs.capture(0, 3, Some((usize::MAX, 4))).is_err());
        lock(&buf).data.fill(0);
        inputs.forget(&buf);
        assert_eq!(captured, [[points[2], points[1], points[0]]]);
        assert!(inputs.capture(0, 3, None).is_err());
        names.buffers.remove(&name);
        drop(buf);
        assert_eq!(names.budget.load(Ordering::Acquire), 0);
    }
    #[test]
    fn rejected_bound_flush_preserves_work_without_reentering_current() {
        // SAFETY: the bound context owns only recorded, CPU-side state.
        unsafe {
            let api = &*table();
            let ctx = (api.create)(0x30a0, null_mut());
            assert!(!ctx.is_null() && (api.bind)(ctx));
            (api.configure)(8, 8, false);
            assert!(!pending());
            assert_eq!(clear_mask(0x4000, 0x0102_0304), 0);
            assert!(current(|c| {
                assert!(has_work(c));
                let code = Flush::Rejected(g31_abi::BUSY).wait(|| {
                    c.inputs.submission_failed = true;
                });
                assert_eq!(code, g31_abi::BUSY);
                assert!(!c.inputs.submission_failed);
                assert_eq!(c.inputs.clear, Some(0x0102_0304));
                Ok(has_work(c))
            }));
            assert!(pending());
            assert!((api.unbind)(ctx));
            (api.destroy)(ctx);
        }
    }

    #[test]
    fn attachment_preservation_and_clear_order_are_immutable() {
        // SAFETY: no device is created, this only observes the sealed operations.
        unsafe {
            let t = &*table();
            let context = (t.create)(0x30a0, null_mut());
            assert!((t.bind)(context));
            (t.configure)(64, 48, true);
            assert_eq!(clear_mask(0x4500, 0xff11_2233), 0);
            assert!(pending());
            assert!(current(|c| Ok(c.inputs.reset_zs)));
            assert!(!current(|c| Ok(c.inputs.dirties_stencil())));
            let enable: extern "C" fn(u32) =
                std::mem::transmute((t.get_proc)(c"glEnable".as_ptr()));
            let scissor: extern "C" fn(i32, i32, i32, i32) =
                std::mem::transmute((t.get_proc)(c"glScissor".as_ptr()));
            enable(0x0c11);
            scissor(2, 3, 7, 5);
            assert_eq!(clear_mask(0x4000, 0x1122_3344), 0);
            scissor(4, 8, 1, 2);
            assert_eq!(clear_mask(0x500, 0), 0);
            current(|c| {
                assert!(c.inputs.dirties_stencil());
                assert!(!c.inputs.leaves_out_zs(0, None, true));
                assert_eq!(c.inputs.clears.len(), 2);
                let (_, ref state, mask, color) = c.inputs.clears[0];
                let first = state.rect_clear(48, true, true, mask, color)?;
                assert_eq!(first.scissor, Some([2, 40, 7, 5]));
                assert_eq!(first.color, [0x44, 0x33, 0x22, 0x11]);
                assert_eq!(first.color_mask, 15);
                assert!(first.depth.is_none() && first.stencil.is_none());
                let (_, ref state, mask, color) = c.inputs.clears[1];
                let second = state.rect_clear(48, false, true, mask, color)?;
                assert_eq!(second.scissor, Some([4, 8, 1, 2]));
                assert_eq!(second.depth, Some(1.));
                assert_eq!(second.stencil, Some((0, 255)));
                assert_eq!(second.color_mask, 0);
                Ok(())
            });
            assert!((t.unbind)(context));
            (t.destroy)(context);
        }
    }

    #[test]
    fn capture_survives_deletion_and_bad_flush_does_not_eat_work() {
        // SAFETY: use the private table for the lifetime of this context.
        unsafe {
            let api = &*table();
            let ctx = (api.create)(0x30a0, null_mut());
            assert!(!ctx.is_null() && (api.bind)(ctx));
            current(|c| {
                let p;
                {
                    let mut t = lock(&c.objects);
                    p = t.new_program()?;
                    for (stage, src) in [
                        (
                            g31_compiler::graphics::Stage::Vertex,
                            include_str!("../../../compiler/tests/shaders/gradient.vert"),
                        ),
                        (
                            g31_compiler::graphics::Stage::Fragment,
                            include_str!("../../../compiler/tests/shaders/gradient.frag"),
                        ),
                    ] {
                        let s = t.new_shader(stage)?;
                        let shader = t.shader_mut(s)?;
                        shader.source = Arc::from(src);
                        shader.compile(c.client);
                        assert!(shader.compiled());
                        t.attach(p, s, c.client)?;
                    }
                }
                c.link(p)?;
                c.use_program(p)
            });
            let mut names = [0; 2];
            generate(2, names.as_mut_ptr());
            assert_eq!(is_buffer(names[0]), 0);
            let raw = [0.5f32, 0.5, -0.5, -0.5, 0.5, -0.5];
            bind_buffer(ARRAY, names[0]);
            data(ARRAY, 24, raw.as_ptr().cast(), 0x88e4);
            enabled(0);
            attribute(0, 2, 0x1406, 0, 0, null());
            bind_buffer(ELEMENT, names[1]);
            data(ELEMENT, 3, [2u8, 0, 1].as_ptr().cast(), 0x88e4);
            begin(0x12345678);
            arrays(TRIANGLES, 0, 4);
            elements(TRIANGLES, 3, 0x1401, null());
            subdata(ARRAY, 0, 24, [0u8; 24].as_ptr().cast());
            delete(2, names.as_ptr());
            assert_eq!(is_buffer(names[0]), 0);
            assert!(pending());
            assert_eq!(flush(null_mut(), null_mut(), 32, 32, 128, 0), -1);
            current(|c| {
                assert_eq!(c.inputs.pending.len(), 2);
                assert_eq!(c.inputs.pending[0].vertices[0][0], [0.5, 0.5]);
                assert_eq!(c.inputs.pending[1].vertices[0][0], [0.5, -0.5]);
                Ok(())
            });
            begin(0);
            assert!(!pending());
            assert!((api.unbind)(ctx));
            (api.destroy)(ctx);
        }
    }

    #[test]
    fn subdata_overlays_preserve_coherence_across_overlaps_eviction_and_flush() {
        let cell = Arc::new(StoreCell {
            name: 1,
            deleted: std::sync::atomic::AtomicBool::new(false),
            version: std::sync::atomic::AtomicU64::new(0),
            dirty: std::sync::atomic::AtomicBool::new(false),
            is_static: std::sync::atomic::AtomicBool::new(false),
            has_gpu_overlay: std::sync::atomic::AtomicBool::new(false),
            inner: Mutex::new(Bytes {
                texels: Default::default(),
                mapping: None,
                writes: VecDeque::new(),
                vector_spare: None,
                gpu_budget: Arc::default(),
                name: 1,
                usage: 0x88e8,
                version: 0,
                data: Vec::new(),
                overlays: Vec::new(),
                overlay_bytes: 0,
                direct_gpu_hits: std::sync::atomic::AtomicU32::new(0),
                wc_gpu_readbacks: 0,
                avoid_gpu_overlay: false,
                gpu_cache: None,
                index_ranges: Vec::new(),
                cached_staging: Vec::new(),
                budget: Arc::default(),
            }),
        });
        let total = 100_000usize;
        let mut expected = vec![0u8; total];
        lock_raw(&cell).resize(total).unwrap();

        // 1. Disjoint large overlays stay zero-copy without touching `data`.
        let a = vec![0x11u8; 4096];
        let b = vec![0x22u8; 4096];
        unsafe {
            let mut g = lock_raw(&cell);
            g.write_subdata(1024, a.as_ptr().cast(), a.len());
            g.write_subdata(10_000, b.as_ptr().cast(), b.len());
            assert_eq!(g.overlays.len(), 2);
            let (sb, rel) = g.find_overlay(1500, 3000).unwrap();
            assert_eq!(rel, 476);
            assert!(sb.as_slice()[rel..rel + 1500].iter().all(|&x| x == 0x11));
        }
        expected[1024..1024 + 4096].fill(0x11);
        expected[10_000..10_000 + 4096].fill(0x22);

        // 2. Partial overlap preserves untouched edges of the old overlay.
        let c = vec![0x33u8; 3000];
        unsafe {
            let mut g = lock_raw(&cell);
            g.write_subdata(3000, c.as_ptr().cast(), c.len());
            assert_eq!(g.overlays.len(), 2); // `b` + `c` (`a` was flushed before partial overwrite)
            assert!(g.find_overlay(3000, 6000).is_some());
            assert!(g.find_overlay(1024, 3000).is_none());
        }
        expected[3000..6000].fill(0x33);

        // 3. Small sub-write (< OVERLAY_MIN_BYTES) overlapping `b` flushes `b`
        //    and leaves disjoint `c` intact.
        let small = [0x44u8; 128];
        unsafe {
            let mut g = lock_raw(&cell);
            g.write_subdata(10_500, small.as_ptr().cast(), small.len());
            assert_eq!(g.overlays.len(), 1);
            assert!(g.find_overlay(3000, 6000).is_some());
        }
        expected[10_500..10_628].fill(0x44);

        // 4. Full overwrite drops an existing overlay without copying.
        let d = vec![0x55u8; 4096];
        unsafe {
            let mut g = lock_raw(&cell);
            g.write_subdata(2500, d.as_ptr().cast(), d.len());
            assert_eq!(g.overlays.len(), 1);
        }
        expected[2500..2500 + 4096].fill(0x55);

        // 5. Eviction beyond MAX_OVERLAYS materializes oldest overlays safely.
        for i in 0..20usize {
            let off = 20_000 + i * 3000;
            let fill = (0x60 + i) as u8;
            let chunk = vec![fill; 2500];
            unsafe {
                lock_raw(&cell).write_subdata(off, chunk.as_ptr().cast(), chunk.len());
            }
            expected[off..off + 2500].fill(fill);
        }
        assert!(lock_raw(&cell).overlays.len() <= MAX_OVERLAYS);

        // 6. Standard `lock(&cell)` auto-flushes every pending overlay identically.
        let flushed = lock(&cell);
        assert!(flushed.overlays.is_empty());
        assert_eq!(flushed.overlay_bytes, 0);
        assert_eq!(flushed.data, expected);
    }

    #[test]
    fn ratio_gated_avoid_gpu_overlay_preserves_direct_ring_and_avoids_wc_churn() {
        let mut ring = Bytes {
            texels: Default::default(),
            mapping: None,
            writes: VecDeque::new(),
            vector_spare: None,
            gpu_budget: Arc::default(),
            name: 1,
            usage: 0x88e0,
            version: 0,
            data: Vec::new(),
            overlays: Vec::new(),
            overlay_bytes: 0,
            direct_gpu_hits: std::sync::atomic::AtomicU32::new(0),
            wc_gpu_readbacks: 0,
            avoid_gpu_overlay: false,
            gpu_cache: None,
            index_ranges: Vec::new(),
            cached_staging: Vec::new(),
            budget: Arc::default(),
        };
        // A streaming ring with dominant direct GPU draws tolerates occasional
        // fallback readbacks without disabling zero-copy GPU overlays.
        for _ in 0..40 {
            ring.record_direct_gpu_hit();
        }
        for _ in 0..20 {
            ring.record_wc_gpu_readback();
        }
        assert!(!ring.avoid_gpu_overlay);

        // A buffer that mostly falls back to uncached WC readbacks (e.g. 2
        // direct draws vs 30 fallback draws) switches off GPU overlays.
        ring.resize(4096).unwrap();
        assert_eq!(ring.direct_gpu_hits.load(Ordering::Relaxed), 0);
        assert_eq!(ring.wc_gpu_readbacks, 0);
        assert!(!ring.avoid_gpu_overlay);
        ring.record_direct_gpu_hit();
        ring.record_direct_gpu_hit();
        for _ in 0..15 {
            ring.record_wc_gpu_readback();
            assert!(!ring.avoid_gpu_overlay);
        }
        ring.record_wc_gpu_readback();
        assert!(ring.avoid_gpu_overlay);

        // Resizing to a different byte size resets the heuristic.
        ring.resize(8192).unwrap();
        assert!(!ring.avoid_gpu_overlay);

        // Recording a direct GPU hit through `StoreGuard` must not mark the
        // guard mutated (preserving zero-overhead Drop on read-only draws).
        let cell = Arc::new(StoreCell {
            name: 2,
            deleted: std::sync::atomic::AtomicBool::new(false),
            version: std::sync::atomic::AtomicU64::new(0),
            dirty: std::sync::atomic::AtomicBool::new(false),
            is_static: std::sync::atomic::AtomicBool::new(false),
            has_gpu_overlay: std::sync::atomic::AtomicBool::new(true),
            inner: Mutex::new(ring),
        });
        let guard = lock_raw(&cell);
        guard.record_direct_gpu_hit();
        assert!(!guard.mutated);
        assert_eq!(guard.direct_gpu_hits.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn bind_buffer_fast_path_respects_shared_delete_and_rebind() {
        unsafe {
            let api = &*table();
            let a = (api.create)(0x30a0, null_mut());
            let b = (api.create)(0x30a0, a);
            assert!((api.bind)(a));
            let mut id = 0u32;
            generate(1, &mut id);
            bind_buffer(ARRAY, id);
            let data1 = [1u8, 2, 3, 4];
            data(ARRAY, 4, data1.as_ptr().cast(), 0x88e4);
            // Redundant rebind of the same live name hits the fast path.
            bind_buffer(ARRAY, id);
            assert!(current(|c| Ok(c
                .inputs
                .array
                .as_ref()
                .is_some_and(|s| s.name == id))));
            // Deleting `id` from a shared context marks the old StoreCell deleted,
            // so rebinding `id` in context `a` allocates a fresh buffer object.
            assert!((api.bind)(b));
            delete(1, &id);
            assert!((api.bind)(a));
            bind_buffer(ARRAY, id);
            assert!(current(|c| {
                let s = c.inputs.array.as_ref().unwrap();
                Ok(!s.deleted.load(Ordering::Acquire) && lock(s).data.is_empty())
            }));
            bind_buffer(ARRAY, 0);
            assert!(current(|c| Ok(c.inputs.array.is_none())));
            assert!((api.unbind)(a));
            (api.destroy)(b);
            (api.destroy)(a);
        }
    }

    #[test]
    fn packet_blends_lazy_and_compact() {
        assert!(
            std::mem::size_of::<Packet>() <= 1024,
            "Packet regressed in size: {}",
            std::mem::size_of::<Packet>()
        );
    }
}
