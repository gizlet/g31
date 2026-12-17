//! Context-owned cache for private geometry submissions. No Render owns
//! this pool, since every pooled buffer already keeps its render file alive.
use super::*;
use std::sync::{Arc, Mutex};

/// One frame inside a coalesced static `IndexedMesh` batch (`clear` + per-frame uniforms).
#[derive(Clone, Copy, Debug)]
pub struct MeshFrame<'a> {
    pub clear: crate::RectClear,
    pub uniforms: &'a [f32],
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
    mesh: MeshMode,
    ordered: bool,
    sparse_upload: bool,
    mixed: bool,
}
mod ordered;

const FAST_DATA_BUDGET: u64 = 64 << 20;
const FAST_CODE_BUDGET: u64 = 16 << 20;
const FAST_HEAP_BUDGET: u64 = 512 << 20;
const FAST_DATA_SLOTS: usize = 24;
const FAST_CODE_SLOTS: usize = 12;
const FAST_HEAP_SLOTS: usize = 8;
const FAST_BAKED_SLOTS: usize = 6;

struct RetiredBo {
    bo: Buffer,
    finish: Fence,
}

struct RetiredCode {
    bo: Buffer,
    finish: Fence,
    program_id: Option<u64>,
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
    code: Vec<RetiredCode>,
    heaps: Vec<RetiredBo>,
    baked: Vec<BakedIndexed>,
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
        program_id: Option<u64>,
        hash: u64,
    ) -> Option<(Buffer, bool, Option<Vec<u8>>)> {
        let needed = u32::try_from(source.len()).ok()?;
        let aligned = needed.max(d.info().page_size).checked_next_power_of_two()?;
        let mut guard = cache.try_lock().ok()?;
        // Prefer exact code match to skip code.write() and avoid cloning source.
        let exact = if program_id.is_some() {
            guard.code.iter().position(|item| {
                item.bo.file_id() == d.id()
                    && item.program_id == program_id
                    && item.finish.status() == Status::Success
            })
        } else {
            guard.code.iter().position(|item| {
                item.bo.file_id() == d.id()
                    && item.program_id.is_none()
                    && item.hash == hash
                    && item.source == source
                    && item.finish.status() == Status::Success
            })
        };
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
            return Some((item.bo, is_exact, is_exact.then_some(item.source)));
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
        let mut guard = cache.try_lock().ok()?;
        let exact = guard.code.iter().position(|item| {
            item.bo.file_id() == d.id()
                && item.program_id == Some(program_id)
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

    fn take_baked(cache: &Mutex<Self>, d: &Device, key: &BakedKey) -> Option<BakedIndexed> {
        let mut guard = cache.try_lock().ok()?;
        let idx = guard.baked.iter().position(|item| {
            item.key == *key
                && item.mesh_keep.strong_count() > 0
                && item.geometry.file_id() == d.id()
                && item.finish.status() == Status::Success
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
            let Ok(mut guard) = cache.try_lock() else {
                return;
            };
            guard.baked.retain(|e| {
                e.mesh_keep.strong_count() > 0
                    && matches!(e.finish.status(), Status::Active | Status::Success)
            });
            guard.baked.push(entry);
            while guard.baked.len() > FAST_BAKED_SLOTS {
                dropped.push(guard.baked.remove(0));
            }
        }
        drop(dropped);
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
        program_id: Option<u64>,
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
                    program_id,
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
        let (d, c, h, b) = {
            let Ok(mut guard) = cache.try_lock() else {
                return false;
            };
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
            || program.output_mask() != 1
            || program.needs_sampled_image()
            || program.may_discard()
            || program.reads_instance_id()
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
            && (d.buffer.file_id() != self.id()
                || d.buffer.is_heap()
                || d.buffer.handle() == dst.buffer.handle()
                || d.buffer.shares_image(dst.buffer)
                || !(0.0..=1.0).contains(&d.clear_depth)
                || d.buffer.size() < u64::from(super::super::pass::footprint(dst.size, d.stride)?))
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
                    .ok_or(invalid("mesh output overflow"))?,
            )
            .ok_or(invalid("mesh geometry overflow"))?;
        let geom_u32 = u32::try_from(geom_bytes).map_err(|_| invalid("mesh geometry overflow"))?;
        let upload_u32 = u32::try_from(inputs_off + staged.len())
            .map_err(|_| invalid("mesh upload overflow"))?;
        let frag_bytes = CLEAR_BYTES + 64 * usize::from(depth.is_some());
        let heap_bytes = if k == 1 {
            packed::heap_bytes(std::iter::once((true, mesh.triangles())))?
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
        let mut geometry = match fast.and_then(|f| FastCache::take_data(f, self, geom_u32)) {
            Some(bo) => bo,
            None => self.allocate(geom_u32, MemoryKind::Data)?,
        };
        let fragment = match fast.and_then(|f| FastCache::take_data(f, self, frag_bytes as u32)) {
            Some(bo) => bo,
            None => self.allocate(frag_bytes as u32, MemoryKind::Data)?,
        };
        let (code, code_hit) = match fast
            .and_then(|f| FastCache::take_code_by_id(f, self, code_len as u32, code_id))
        {
            Some((bo, exact)) => (bo, exact),
            None => (self.allocate(code_len as u32, MemoryKind::Code)?, false),
        };
        let heap = match fast.and_then(|f| FastCache::take_heap(f, self, heap_bytes)) {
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
            .ok_or(invalid("output address overflow"))?;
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
                let clear_rgba = frame.clear.color.map(|c| f32::from(c) / 255.0);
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
                let mut inst = clear_tri
                    .encode_linked_with_heap(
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
                        StoreOrder::Rgba,
                        SampleMode::Single,
                        heap_bytes,
                    )
                    .map_err(io::Error::other)?;
                clear_state
                    .apply_linked(&mut inst.geometry, dst.size, depth.is_some(), &mesh_links)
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
                            inst.geometry[triangle::FS + 16..triangle::FS + 20]
                                .try_into()
                                .unwrap(),
                        );
                        let weak_early = (1 << 19) | (1 << 20) | (2 << 21) | (2 << 23);
                        inst.geometry[triangle::FS + 16..triangle::FS + 20]
                            .copy_from_slice(&((p & !(0x3f << 19)) | weak_early).to_le_bytes());
                    } else {
                        g31_bifrost::raster::ForwardPixels::for_state(&clear_state, true)
                            .apply_shader(&clear_state, &mut inst.geometry, false)
                            .map_err(io::Error::other)?;
                    }
                }
                // Set Overdraw alpha0/alpha1 on opaque clear draws.
                let ms = u32::from_le_bytes(
                    inst.geometry[triangle::FS + 32..triangle::FS + 36]
                        .try_into()
                        .unwrap(),
                );
                inst.geometry[triangle::FS + 32..triangle::FS + 36]
                    .copy_from_slice(&(ms | (3 << 22)).to_le_bytes());
                cp.fragment_config().apply(&mut inst.geometry);
                records.push(inst.geometry);
            }

            let mesh_rec_idx = 2 * idx;
            let draw_gpu = geom_va + (mesh_rec_idx * GEOMETRY_BYTES) as u64;
            let out_gpu = geom_va + (outputs_off + idx * per_out) as u64;
            let vs_len = program
                .push_into(ShaderStage::Vertex, dst.size, frame.uniforms, &mut vs_buf)
                .map_err(io::Error::other)?;
            let fs_len = program
                .push_into(ShaderStage::Fragment, dst.size, frame.uniforms, &mut fs_buf)
                .map_err(io::Error::other)?;
            let mesh_tri = Triangle {
                size: dst.size,
                stride: dst.stride,
                points: first_xy,
                color: [0; 4],
                clear: initial_clear,
            };
            let mut inst = mesh_tri
                .encode_linked_with_heap(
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
                    StoreOrder::Rgba,
                    SampleMode::Single,
                    heap_bytes,
                )
                .map_err(io::Error::other)?;
            mesh_state
                .apply_linked(&mut inst.geometry, dst.size, depth.is_some(), &mesh_links)
                .map_err(io::Error::other)?;
            triangle::bind_four_inputs(&mut inst.geometry, draw_gpu, first_extra)
                .map_err(io::Error::other)?;
            layout.bind_split_fast(&mut inst.geometry, draw_gpu, inputs_va, out_gpu);
            // Match Bifrost v7 64-vertex task split on the vertex job (6 << 26).
            inst.geometry[40..44].copy_from_slice(&(6u32 << 26).to_le_bytes());
            mesh_fpk
                .apply_shader(&mesh_state, &mut inst.geometry, false)
                .map_err(io::Error::other)?;
            if fixed_state.blend == g31_bifrost::raster::BlendMode::Replace
                && !fixed_state.alpha_to_coverage
            {
                let ms = u32::from_le_bytes(
                    inst.geometry[triangle::FS + 32..triangle::FS + 36]
                        .try_into()
                        .unwrap(),
                );
                inst.geometry[triangle::FS + 32..triangle::FS + 36]
                    .copy_from_slice(&(ms | (3 << 22)).to_le_bytes());
            }
            program.fragment_config().apply(&mut inst.geometry);
            records.push(inst.geometry);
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
        if let Some(d) = depth {
            let tri = Triangle {
                size: dst.size,
                stride: dst.stride,
                points: [[0.0; 2]; 3],
                color: [0; 4],
                clear: initial_clear,
            };
            DepthInfo::from(d).frame(
                tri,
                StoreOrder::Rgba,
                SampleMode::Single,
                addrs,
                &mut frag[..frag_bytes],
            )?;
        } else {
            let color = g31_bifrost::Target {
                surface: g31_bifrost::Surface {
                    gpu: target_va,
                    bytes: u64::from(dst.stride) * u64::from(dst.size[1]),
                    layout: g31_bifrost::Layout::Linear { pitch: dst.stride },
                },
                clear: g31_bifrost::Color::Rgba8(initial_clear),
                resolve: false,
            };
            let n = g31_bifrost::ClearPass {
                extent: dst.size,
                samples: g31_bifrost::Samples::One,
                colors: &[color],
                depth: None,
            }
            .encode_for_tiler(
                frag_va,
                geom_va + triangle::CONTEXT as u64,
                &mut frag[..frag_bytes],
            )
            .map_err(io::Error::other)?;
            if n != frag_bytes {
                return Err(invalid("bad coalesced frame length"));
            }
        }
        let last_clear = frames[k - 1].clear;
        let crc_binding = if let Some(d) = depth
            && super::crc_enabled()
            && offset == 0
            && dst.buffer.crc_eligible()
        {
            let depth_key = (
                d.buffer.reservation_id(),
                last_clear.depth.unwrap_or(d.clear_depth).to_bits(),
                last_clear.stencil.map_or(d.clear_stencil, |(v, _)| v),
            );
            let (bo, row_stride, read) =
                dst.buffer
                    .acquire_crc(self, dst.size, dst.stride, Some(depth_key))?;
            g31_bifrost::apply_crc(
                &mut frag[..frag_bytes],
                dst.size,
                g31_bifrost::Color::Rgba8(last_clear.color),
                g31_bifrost::Crc {
                    gpu: bo.gpu_va(),
                    row_stride,
                    bytes: bo.size(),
                    read,
                },
            )
            .map_err(io::Error::other)?;
            Some((bo, depth_key))
        } else {
            dst.buffer.invalidate_crc();
            None
        };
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
        if let Some((crc_bo, _)) = &crc_binding {
            fs_buffers.push(crc_bo.clone());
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
        if let Some((_, depth_key)) = &crc_binding {
            dst.buffer.mark_crc_submitted(Some(*depth_key), &finish);
        }
        if let Some(fast) = fast {
            FastCache::insert(
                fast,
                geometry,
                fragment,
                code,
                heap,
                Vec::new(),
                Some(code_id),
                0,
                &finish,
            );
        }
        Ok(finish)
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
        clear: [u8; 4],
        depth: Option<DepthStencil<'_>>,
        fs_wait: Option<&Fence>,
    ) -> io::Result<Option<Fence>> {
        if super::strict_audit()
            || self.1.trace.is_some()
            || dst.bgra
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
            && (d.buffer.file_id() != self.id()
                || d.buffer.is_heap()
                || d.buffer.handle() == dst.buffer.handle()
                || d.buffer.shares_image(dst.buffer)
                || !(0.0..=1.0).contains(&d.clear_depth)
                || d.buffer.size() < u64::from(super::super::pass::footprint(dst.size, d.stride)?))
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
            has_depth: depth.is_some(),
            fpk: self.1.forward_pixels,
            idvs: super::use_idvs(program) && mesh.layout().idvs_aligned(),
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
            .ok_or(invalid("output address overflow"))?;
        let addrs = Addresses {
            geometry: slot.geometry.gpu_va(),
            fragment: slot.fragment.gpu_va(),
            code: slot.code.gpu_va(),
            heap: slot.heap.gpu_va(),
            target: target_va,
        };
        let mut frag = [0u8; g31_bifrost::MAX_CLEAR_BYTES];
        if let Some(d) = depth {
            let tri = Triangle {
                size: dst.size,
                stride: dst.stride,
                points: [[0.0; 2]; 3],
                color: [0; 4],
                clear,
            };
            DepthInfo::from(d).frame(
                tri,
                StoreOrder::Rgba,
                SampleMode::Single,
                addrs,
                &mut frag[..slot.fragment_bytes],
            )?;
        } else {
            let color = g31_bifrost::Target {
                surface: g31_bifrost::Surface {
                    gpu: target_va,
                    bytes: u64::from(dst.stride) * u64::from(dst.size[1]),
                    layout: g31_bifrost::Layout::Linear { pitch: dst.stride },
                },
                clear: g31_bifrost::Color::Rgba8(clear),
                resolve: false,
            };
            let n = g31_bifrost::ClearPass {
                extent: dst.size,
                samples: g31_bifrost::Samples::One,
                colors: &[color],
                depth: None,
            }
            .encode_for_tiler(
                addrs.fragment,
                addrs.geometry + triangle::CONTEXT as u64,
                &mut frag[..slot.fragment_bytes],
            )
            .map_err(io::Error::other)?;
            if n != slot.fragment_bytes {
                return Err(invalid("bad baked frame length"));
            }
        }
        let crc_binding = if let Some(d) = depth
            && super::crc_enabled()
            && offset == 0
            && dst.buffer.crc_eligible()
        {
            let depth_key = (
                d.buffer.reservation_id(),
                d.clear_depth.to_bits(),
                d.clear_stencil,
            );
            let (bo, row_stride, read) =
                dst.buffer
                    .acquire_crc(self, dst.size, dst.stride, Some(depth_key))?;
            g31_bifrost::apply_crc(
                &mut frag[..slot.fragment_bytes],
                dst.size,
                g31_bifrost::Color::Rgba8(clear),
                g31_bifrost::Crc {
                    gpu: bo.gpu_va(),
                    row_stride,
                    bytes: bo.size(),
                    read,
                },
            )
            .map_err(io::Error::other)?;
            Some((bo, depth_key))
        } else {
            dst.buffer.invalidate_crc();
            None
        };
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
        if let Some((crc_bo, _)) = &crc_binding {
            fs_buffers.push(crc_bo.clone());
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
        if let Some((_, depth_key)) = &crc_binding {
            dst.buffer.mark_crc_submitted(Some(*depth_key), &finish);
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
    program_id: Option<u64>,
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
        ranges.copy(dst, headers, lists.staged_bytes());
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
                    self.program_id,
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
    checkout_with(
        device,
        sizes,
        &plan.code,
        plan.single_program_id(),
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
    let sizes = Lengths {
        geometry: (plan.draws.len() * GEOMETRY_BYTES) as u32,
        fragment: plan.fragment_bytes() as u32 * bands,
        heap: plan.heap_bytes()?,
        ordered,
        separate_heap: false,
    };
    checkout_with(
        device,
        sizes,
        &plan.code,
        plan.single_program_id(),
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
    checkout_with(device, sizes, source, None, eligible, allocate)
}

fn checkout_with<'a>(
    device: &'a Device,
    sizes: Lengths,
    source: &[u8],
    program_id: Option<u64>,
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
        } else {
            hash_bytes(source)
        };
        let (geometry, geom_hit) = match FastCache::take_data(fast, device, sizes.geometry) {
            Some(bo) => (bo, true),
            None => (allocate(sizes.geometry, MemoryKind::Data)?, false),
        };
        let fragment = match FastCache::take_data(fast, device, sizes.fragment) {
            Some(bo) => bo,
            None => allocate(sizes.fragment, MemoryKind::Data)?,
        };
        let (code, code_hit, saved_source) =
            match FastCache::take_code(fast, device, source, program_id, code_hash) {
                Some(hit) => hit,
                None => (
                    allocate(source.len() as u32, MemoryKind::Code)?,
                    false,
                    None,
                ),
            };
        let heap = match FastCache::take_heap(fast, device, sizes.heap) {
            Some(bo) => bo,
            None => allocate(sizes.heap, MemoryKind::TilerHeap)?,
        };
        let owned_source = if program_id.is_some() {
            Vec::new()
        } else {
            match saved_source {
                Some(v) => v,
                None => {
                    let mut v = Vec::new();
                    if v.try_reserve_exact(source.len()).is_ok() {
                        v.extend_from_slice(source);
                    }
                    v
                }
            }
        };
        let cache = Cache {
            pool: Some(pool),
            sizes,
            source: owned_source,
            program_id,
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
