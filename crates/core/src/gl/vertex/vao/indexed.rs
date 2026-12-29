//! Snapshot the referenced VBO elements while each backing is locked.
//! Index assembly and primitive restart validation precede this step.
use super::*;
use g31_linux::IndexedMesh;
use std::sync::Weak;
#[cfg(test)]
mod xyuv;
type Row = [[f32; 4]; 2];
const MIN_RAW_VERTICES: usize = 16;

// try_reserve counts additional elements from the current length. After
// clear the entire next draw must fit, even when an earlier draw was smaller.
fn prepare_indices<T>(scratch: &mut Vec<T>, count: usize) -> Option<()> {
    scratch.clear();
    scratch.try_reserve(count).ok()
}

fn remap_sparse(
    words: &[[u8; 2]],
    min_id: usize,
    distinct: usize,
    remap: &mut [u16],
    unique: &mut Vec<usize>,
    indices: &mut Vec<u16>,
) -> Option<()> {
    prepare_indices(unique, distinct)?;
    prepare_indices(indices, words.len())?;
    // The preceding pass counted the distinct IDs and checked their span.
    // Preserve first-use order and reset only the entries we touched.
    for &word in words {
        let id = usize::from(u16::from_le_bytes(word));
        let slot = &mut remap[id - min_id];
        if *slot == u16::MAX {
            *slot = unique.len() as u16;
            unique.push(id);
        }
        indices.push(*slot);
    }
    for &id in unique.iter() {
        remap[id - min_id] = u16::MAX;
    }
    debug_assert_eq!(unique.len(), distinct);
    Some(())
}

#[test]
fn growing_index_draws_keep_first_use_order_and_reuse_clean_scratch() {
    let mut raw = Vec::with_capacity(24);
    let mut unique = Vec::with_capacity(8);
    let mut indices = Vec::with_capacity(12);
    let mut remap = vec![u16::MAX; 256];
    for count in [12usize, 15, 18, 12, 30, 48, 24, 63] {
        let n = count * 2 / 3;
        let ids: Vec<_> = (0..count).map(|i| (300 + 3 * (i % n)) as u16).collect();
        prepare_indices(&mut raw, 2 * count).unwrap();
        assert!(raw.is_empty() && raw.capacity() >= 2 * count);
        raw.extend(ids.iter().flat_map(|x| x.to_le_bytes()));
        remap_sparse(
            raw.as_chunks().0,
            300,
            n,
            &mut remap,
            &mut unique,
            &mut indices,
        )
        .unwrap();
        assert!(
            unique
                .iter()
                .copied()
                .eq(ids[..n].iter().copied().map(usize::from))
        );
        assert!(
            indices
                .iter()
                .copied()
                .map(usize::from)
                .eq((0..count).map(|i| i % n))
        );
        assert!(remap.iter().all(|&slot| slot == u16::MAX));
    }
    assert!(prepare_indices(&mut indices, usize::MAX).is_none());
    assert!(indices.is_empty());
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct CompactAttrMeta {
    offset: u32,
    divisor: u32,
    stride: u16,
    ty: u16,
    /// Bits 0..3: size (`1..=4`, `5` = `BGRA`); bit 3: normalized; bit 4: enabled.
    flags: u8,
}

impl CompactAttrMeta {
    const DISABLED: Self = Self {
        offset: 0,
        divisor: 0,
        stride: 0,
        ty: 0,
        flags: 0,
    };

    #[inline]
    fn from_attr(a: &Attribute) -> Option<Self> {
        if !a.enabled {
            return Some(Self::DISABLED);
        }
        let offset = u32::try_from(a.offset).ok()?;
        let stride = u16::try_from(a.stride).ok()?;
        let ty = u16::try_from(a.ty).ok()?;
        let size_code: u8 = match a.size {
            1..=4 => a.size as u8,
            BGRA => 5,
            _ => return None,
        };
        let flags = size_code | (u8::from(a.normalized) << 3) | 0x10;
        Some(Self {
            offset,
            divisor: a.divisor,
            stride,
            ty,
            flags,
        })
    }

    #[inline]
    fn from_meta(enabled: bool, m: &AttrMeta) -> Option<Self> {
        if !enabled {
            return Some(Self::DISABLED);
        }
        let offset = u32::try_from(m.offset).ok()?;
        let stride = u16::try_from(m.stride).ok()?;
        let ty = u16::try_from(m.ty).ok()?;
        let size_code: u8 = match m.size {
            1..=4 => m.size as u8,
            BGRA => 5,
            _ => return None,
        };
        let flags = size_code | (u8::from(m.normalized) << 3) | 0x10;
        Some(Self {
            offset,
            divisor: m.divisor,
            stride,
            ty,
            flags,
        })
    }

    #[inline]
    fn enabled(self) -> bool {
        (self.flags & 0x10) != 0
    }
}

type MultiVboSlots = ([Option<Weak<StoreCell>>; 8], [u64; 8]);

enum CachedVbos {
    Single(Weak<StoreCell>, u64),
    Multi(Box<MultiVboSlots>),
}

impl CachedVbos {
    fn from_slots(
        n_attrs: usize,
        enabled: &[bool; 8],
        mut buffers: [Option<Weak<StoreCell>>; 8],
        versions: [u64; 8],
    ) -> Self {
        let mut first: Option<(usize, *const StoreCell, u64)> = None;
        let mut all_same = true;
        for s in 0..n_attrs {
            if !enabled[s] {
                continue;
            }
            let Some(w) = buffers[s].as_ref() else {
                all_same = false;
                break;
            };
            let ptr = Weak::as_ptr(w);
            match first {
                None => first = Some((s, ptr, versions[s])),
                Some((_, p0, v0)) => {
                    if ptr != p0 || versions[s] != v0 {
                        all_same = false;
                        break;
                    }
                }
            }
        }
        if all_same
            && let Some((slot0, _, ver0)) = first
            && let Some(w0) = buffers[slot0].take()
        {
            return Self::Single(w0, ver0);
        }
        Self::Multi(Box::new((buffers, versions)))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct AttrMeta {
    offset: usize,
    stride: usize,
    size: i32,
    ty: u32,
    normalized: bool,
    divisor: u32,
}

impl AttrMeta {
    fn from(a: &Attribute) -> Self {
        Self {
            offset: a.offset,
            stride: a.stride,
            size: a.size,
            ty: a.ty,
            normalized: a.normalized,
            divisor: a.divisor,
        }
    }
}

pub(super) struct CachedMesh {
    loc: [u8; 4],
    index: (usize, usize),
    count: usize,
    instances: usize,
    base_vertex: i32,
    element: Weak<StoreCell>,
    element_version: u64,
    attrs: [AttrMeta; 4],
    buffers: [Weak<StoreCell>; 4],
    versions: [u64; 4],
    mesh: Arc<IndexedMesh>,
}

/// A shader that reads the number of the vertex needs it for each vertex.
/// The meshes that keep the application's vertices do not have it.
fn reads_number(locations: &[u8]) -> bool {
    locations.contains(&(VERTEX_NUMBER as u8))
}

fn rows(count: usize) -> Result<Vec<Row>> {
    let mut rows = Vec::new();
    rows.try_reserve_exact(count).map_err(|_| OUT_OF_MEMORY)?;
    rows.resize(count, [[0.; 4]; 2]);
    Ok(rows)
}

impl Arrays {
    /// Fast-path VAO cache check before reading or unpacking the element buffer.
    pub(in crate::gl::vertex) fn cached_indexed_mesh(
        &self,
        loc: [u8; 4],
        index: (usize, usize),
        count: usize,
        instances: usize,
        base_vertex: i32,
    ) -> Result<Option<Arc<IndexedMesh>>> {
        let array = self.unmapped_attributes()?;
        let Some(element) = array.element.as_ref() else {
            return Ok(None);
        };
        let guard = array.mesh_cache.borrow();
        let Some(entry) = guard.as_ref() else {
            return Ok(None);
        };
        if entry.loc != loc
            || entry.index != index
            || entry.count != count
            || entry.instances != instances
            || entry.base_vertex != base_vertex
            || entry.element.as_ptr() != Arc::as_ptr(element)
        {
            return Ok(None);
        }
        let mut bufs: [Option<&Store>; 4] = [None; 4];
        for (slot, idx) in loc.into_iter().enumerate() {
            let attr = array.attrs.get(usize::from(idx)).ok_or(INVALID_VALUE)?;
            let Some(buffer) = attr.buffer.as_ref() else {
                return Ok(None);
            };
            if !attr.enabled
                || attr.client
                || attr.integer
                || (slot < 2) != (attr.divisor == 0)
                || AttrMeta::from(attr) != entry.attrs[slot]
                || entry.buffers[slot].as_ptr() != Arc::as_ptr(buffer)
            {
                return Ok(None);
            }
            bufs[slot] = Some(buffer);
        }
        // Check element buffer and each distinct attribute VBO version without double-locking.
        let check = |store: &Store, expected: u64| -> Result<bool> {
            let b = lock(store);
            if b.mapping.is_some() {
                return Err(INVALID_OPERATION);
            }
            Ok(b.writes.is_empty() && b.version == expected)
        };
        if !check(element, entry.element_version)? {
            return Ok(None);
        }
        for slot in 0..4 {
            let store = bufs[slot].unwrap();
            if Arc::ptr_eq(store, element)
                || bufs[..slot]
                    .iter()
                    .any(|prev| Arc::ptr_eq(prev.unwrap(), store))
            {
                // Still verify expected version matches if aliased!
                let ver = if Arc::ptr_eq(store, element) {
                    entry.element_version
                } else {
                    let prev_slot = bufs[..slot]
                        .iter()
                        .position(|prev| Arc::ptr_eq(prev.unwrap(), store))
                        .unwrap();
                    entry.versions[prev_slot]
                };
                if entry.versions[slot] != ver {
                    return Ok(None);
                }
                continue;
            }
            if !check(store, entry.versions[slot])? {
                return Ok(None);
            }
        }
        Ok(Some(entry.mesh.clone()))
    }

    pub(in crate::gl::vertex) fn indexed_mesh(
        &self,
        loc: [u8; 4],
        order: &VertexOrder,
        index: (usize, usize),
        count: usize,
        base_vertex: i32,
    ) -> Result<Option<Arc<IndexedMesh>>> {
        let array = self.active()?;
        let Some(element_store) = array.element.as_ref() else {
            return Ok(None);
        };
        if order.width != 3
            || !order.rotate.is_empty()
            || !order.boundary.is_empty()
            || order.instances < 2
        {
            return Ok(None);
        }
        let mut inputs = Vec::new();
        inputs.try_reserve_exact(4).map_err(|_| OUT_OF_MEMORY)?;
        let mut attr_meta = [AttrMeta::from(&array.attrs[0]); 4];
        for (slot, idx) in loc.into_iter().enumerate() {
            let attr = array.attrs.get(usize::from(idx)).ok_or(INVALID_VALUE)?;
            let Some(buffer) = attr.buffer.as_ref() else {
                return Ok(None);
            };
            if !attr.enabled || attr.client || attr.integer || (slot < 2) != (attr.divisor == 0) {
                return Ok(None);
            }
            attr_meta[slot] = AttrMeta::from(attr);
            inputs.push((attr, buffer));
        }

        // Bound scratch by the assembled count, never by max(index).
        // Preserve the exact winding and order with a separate u16 stream.
        let mut unique = Vec::new();
        unique
            .try_reserve_exact(order.indices.len())
            .map_err(|_| OUT_OF_MEMORY)?;
        unique.extend_from_slice(&order.indices);
        unique.sort_unstable();
        unique.dedup();
        if !(3..=usize::from(u16::MAX)).contains(&unique.len()) {
            return Ok(None);
        }
        let mut indices = Vec::new();
        indices
            .try_reserve_exact(order.indices.len())
            .map_err(|_| OUT_OF_MEMORY)?;
        for id in &order.indices {
            let n = unique.binary_search(id).map_err(|_| INVALID_OPERATION)?;
            indices.push(n as u16);
        }
        let element_version = lock(element_store).version;
        let mut versions = [0u64; 4];
        let mut vertices = rows(unique.len())?;
        let mut instances = rows(order.instances)?;
        for (slot, (_, buffer)) in inputs.iter().enumerate() {
            if inputs[..slot]
                .iter()
                .any(|(_, old)| Arc::ptr_eq(old, buffer))
            {
                continue;
            }
            // Never take a second store lock. Interleaved bindings of the
            // same object see the same bytes and retain no user pointer.
            let source = storage::readable(buffer)?;
            let ver = source.version;
            for (idx, &(attr, other)) in inputs.iter().enumerate().skip(slot) {
                if !Arc::ptr_eq(buffer, other) {
                    continue;
                }
                versions[idx] = ver;
                let read = |element| {
                    // SAFETY: only offsets into the pinned slice are accepted.
                    unsafe { attr.read_source(Some(&source.data), element) }
                };
                if idx < 2 {
                    for (&id, v) in unique.iter().zip(&mut vertices) {
                        let [x, y, z, _] = read(id)?;
                        v[idx] = [x, y, z, 1.];
                    }
                } else {
                    for (i, block) in instances.chunks_mut(attr.divisor as usize).enumerate() {
                        let value = read(i)?;
                        for instance in block {
                            instance[idx - 2] = value;
                        }
                    }
                }
            }
        }
        match IndexedMesh::new(vertices, instances, indices) {
            Ok(mesh) => {
                let mesh = Arc::new(mesh);
                let buffers = std::array::from_fn(|s| Arc::downgrade(inputs[s].1));
                *array.mesh_cache.borrow_mut() = Some(CachedMesh {
                    loc,
                    index,
                    count,
                    instances: order.instances,
                    base_vertex,
                    element: Arc::downgrade(element_store),
                    element_version,
                    attrs: attr_meta,
                    buffers,
                    versions,
                    mesh: mesh.clone(),
                });
                Ok(Some(mesh))
            }
            Err(e) if e.kind() == std::io::ErrorKind::OutOfMemory => Err(OUT_OF_MEMORY),
            Err(_) => Ok(None),
        }
    }

    /// The legacy XYUV shader reads adjacent vec2s. Reject client memory,
    /// constants, instancing and conversions before attempting any new capture.
    /// Normal cache lookup still checks mappings, versions and byte ranges.
    pub(in crate::gl::vertex) fn static_xyuv(&self, loc: [u8; 8], count: usize) -> bool {
        if count < MIN_RAW_VERTICES {
            return false;
        }
        let ready =
            |s: &Store| s.is_static.load(Ordering::Acquire) && !s.dirty.load(Ordering::Acquire);
        self.active().is_ok_and(|array| {
            array.element.as_ref().is_some_and(ready)
                && loc[0] != loc[1]
                && loc[..2].iter().all(|&slot| {
                    array.attrs.get(usize::from(slot)).is_some_and(|a| {
                        a.enabled
                            && !a.client
                            && !a.integer
                            && a.divisor == 0
                            && a.size == 2
                            && a.ty == FLOAT
                            && a.buffer.as_ref().is_some_and(ready)
                    })
                })
        })
    }

    /// Fast-path VAO cache check for static single-instance general shaders
    /// (and dynamic indexed meshes whose EBO remap is cached or whose VBO/EBO
    /// overlays live in one GPU upload slab) before assembling `VertexOrder` or
    /// touching vertex/index bytes.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::gl::vertex) fn cached_general_mesh(
        &self,
        attr_count: u8,
        loc: [u8; 8],
        index: Option<(usize, usize)>,
        first: usize,
        count: usize,
        instances: usize,
        mode: u32,
        restart: Option<u32>,
        base_vertex: i32,
        device: Option<&g31_linux::Device>,
        strip4_ebo: Option<g31_linux::Buffer>,
        allow_direct_quad: bool,
        first_provoking: bool,
        range_hint: Option<(u32, u32)>,
    ) -> Result<Option<CachedGeneralHit>> {
        let n_attrs = usize::from(attr_count);
        if !(1..=8).contains(&n_attrs) || instances == 0 || reads_number(&loc[..n_attrs]) {
            return Ok(None);
        }
        let array = self.unmapped_attributes()?;
        if index.is_some() && array.element.is_none() {
            return Ok(None);
        }
        let elem_ptr = array.element.as_ref().map(Arc::as_ptr);
        let skip_static = index.is_some()
            && array.element.as_ref().is_some_and(|el| {
                !el.is_static.load(Ordering::Acquire) && el.version.load(Ordering::Acquire) > 2
            });
        if !skip_static {
            let guard = array.general_mesh_cache.borrow();
            let len = guard.entries.len();
            if len != 0 {
                let loc_mask = if n_attrs == 8 {
                    u64::MAX
                } else {
                    (1u64 << (n_attrs * 8)) - 1
                };
                let want_loc = u64::from_le_bytes(loc) & loc_mask;
                let (vbo0_ptr, off0) = array
                    .attrs
                    .get(usize::from(loc[0]))
                    .filter(|a| a.enabled)
                    .map_or((0usize, 0usize), |a| {
                        (
                            a.buffer
                                .as_ref()
                                .map_or(0usize, |b| Arc::as_ptr(b) as usize),
                            a.offset,
                        )
                    });
                let key_hash = general_cache_hash(
                    elem_ptr.map_or(0, |p| p as usize),
                    index,
                    first,
                    count,
                    mode,
                    attr_count,
                    want_loc,
                    base_vertex,
                    vbo0_ptr,
                    off0,
                );
                let want_index = match index {
                    None => Some(None),
                    Some((off, w)) => u32::try_from(off)
                        .ok()
                        .and_then(|o| u8::try_from(w).ok().map(|w| Some((o, w)))),
                };
                let want_first = u32::try_from(first).ok();
                let want_count = u32::try_from(count).ok();
                let want_inst = u32::try_from(instances).ok();
                let check_entry = |entry: &CachedGeneralMesh| -> Result<Option<CachedGeneralHit>> {
                    if Some(entry.index) != want_index
                        || Some(entry.count) != want_count
                        || Some(entry.first) != want_first
                        || entry.attr_count != attr_count
                        || (u64::from_le_bytes(entry.loc) & loc_mask) != want_loc
                        || Some(entry.instances) != want_inst
                        || entry.mode != mode
                        || entry.restart != restart
                        || entry.base_vertex != base_vertex
                        || entry.element.as_ref().map(Weak::as_ptr) != elem_ptr
                    {
                        return Ok(None);
                    }
                    let check = |store: &Store, expected: u64| -> Result<bool> {
                        if !store.dirty.load(Ordering::Acquire) {
                            return Ok(store.version.load(Ordering::Acquire) == expected);
                        }
                        let b = lock(store);
                        if b.mapping.is_some() {
                            return Err(INVALID_OPERATION);
                        }
                        Ok(b.writes.is_empty() && b.version == expected)
                    };
                    match &entry.vbos {
                        CachedVbos::Single(vbo_weak, vbo_ver) => {
                            let vbo_ptr = Weak::as_ptr(vbo_weak);
                            let mut vbo_store: Option<&Store> = None;
                            for slot in 0..n_attrs {
                                let idx = usize::from(loc[slot]);
                                let attr = array.attrs.get(idx).ok_or(INVALID_VALUE)?;
                                let want_meta = entry.attrs[slot];
                                if attr.enabled != want_meta.enabled() {
                                    return Ok(None);
                                }
                                if !attr.enabled {
                                    let Some(consts) = entry.constants.as_deref() else {
                                        return Ok(None);
                                    };
                                    let cur = self.values[idx].floats();
                                    if cur.map(f32::to_bits) != consts[slot].map(f32::to_bits) {
                                        return Ok(None);
                                    }
                                    continue;
                                }
                                let Some(buffer) = attr.buffer.as_ref() else {
                                    return Ok(None);
                                };
                                if attr.client
                                    || (instances == 1 && attr.divisor != 0)
                                    || Arc::as_ptr(buffer) != vbo_ptr
                                    || CompactAttrMeta::from_attr(attr) != Some(want_meta)
                                {
                                    return Ok(None);
                                }
                                vbo_store = Some(buffer);
                            }
                            if let Some(element) = array.element.as_ref()
                                && !check(element, entry.element_version)?
                            {
                                return Ok(None);
                            }
                            if let Some(store) = vbo_store {
                                if let Some(element) = array.element.as_ref()
                                    && Arc::ptr_eq(store, element)
                                {
                                    if *vbo_ver != entry.element_version {
                                        return Ok(None);
                                    }
                                } else if !check(store, *vbo_ver)? {
                                    return Ok(None);
                                }
                            }
                        }
                        CachedVbos::Multi(multi) => {
                            let (buffers, versions) = multi.as_ref();
                            let mut bufs: [Option<&Store>; 8] = [None; 8];
                            for slot in 0..n_attrs {
                                let idx = usize::from(loc[slot]);
                                let attr = array.attrs.get(idx).ok_or(INVALID_VALUE)?;
                                let want_meta = entry.attrs[slot];
                                if attr.enabled != want_meta.enabled() {
                                    return Ok(None);
                                }
                                if !attr.enabled {
                                    let Some(consts) = entry.constants.as_deref() else {
                                        return Ok(None);
                                    };
                                    let cur = self.values[idx].floats();
                                    if cur.map(f32::to_bits) != consts[slot].map(f32::to_bits) {
                                        return Ok(None);
                                    }
                                    continue;
                                }
                                let Some(buffer) = attr.buffer.as_ref() else {
                                    return Ok(None);
                                };
                                if attr.client
                                    || (instances == 1 && attr.divisor != 0)
                                    || buffers[slot].as_ref().map(Weak::as_ptr)
                                        != Some(Arc::as_ptr(buffer))
                                    || CompactAttrMeta::from_attr(attr) != Some(want_meta)
                                {
                                    return Ok(None);
                                }
                                bufs[slot] = Some(buffer);
                            }
                            if let Some(element) = array.element.as_ref()
                                && !check(element, entry.element_version)?
                            {
                                return Ok(None);
                            }
                            for slot in 0..n_attrs {
                                let Some(store) = bufs[slot] else {
                                    continue;
                                };
                                if let Some(element) = array.element.as_ref()
                                    && Arc::ptr_eq(store, element)
                                {
                                    if versions[slot] != entry.element_version {
                                        return Ok(None);
                                    }
                                    continue;
                                }
                                if let Some(prev_slot) = bufs[..slot]
                                    .iter()
                                    .position(|prev| prev.is_some_and(|p| Arc::ptr_eq(p, store)))
                                {
                                    if versions[slot] != versions[prev_slot] {
                                        return Ok(None);
                                    }
                                    continue;
                                }
                                if !check(store, versions[slot])? {
                                    return Ok(None);
                                }
                            }
                        }
                    }
                    Ok(Some((
                        entry.mesh.clone(),
                        true,
                        entry.xy_pair0.clone(),
                        entry.xyuv_ok,
                    )))
                };
                // Probe cyclic next entry first (hits on probe 1 for fixed-order
                // multi-draw loops like `fbo_feedback_atlas`), then last hit
                // (hits on probe 2 for repeated single-draw loops like `batch_2d`),
                // then O(1) open-addressed hash table lookup. Check compact
                // `guard.hashes` first so hash misses never fault `entries[]`.
                let last = array.last_general_hit.get();
                let p0 = if last + 1 < len { last + 1 } else { 0 };
                if guard.hashes[p0] == key_hash
                    && let Some(hit) = check_entry(&guard.entries[p0])?
                {
                    array.last_general_hit.set(p0);
                    return Ok(Some(hit));
                }
                let p1 = if last < len { last } else { p0 };
                if p1 != p0
                    && guard.hashes[p1] == key_hash
                    && let Some(hit) = check_entry(&guard.entries[p1])?
                {
                    array.last_general_hit.set(p1);
                    return Ok(Some(hit));
                }
                if !guard.buckets.is_empty() {
                    let mut pos = (key_hash as usize) & GENERAL_BUCKET_MASK;
                    while guard.buckets[pos] != u16::MAX {
                        let i = usize::from(guard.buckets[pos]);
                        if i != p0
                            && i != p1
                            && guard.hashes[i] == key_hash
                            && let Some(hit) = check_entry(&guard.entries[i])?
                        {
                            array.last_general_hit.set(i);
                            return Ok(Some(hit));
                        }
                        pos = (pos + 1) & GENERAL_BUCKET_MASK;
                    }
                }
            }
        }
        type DynHit = (Arc<g31_linux::GeneralMesh>, bool, Option<Arc<XyPair>>);
        let dyn_hit: Result<Option<DynHit>> = (|| {
            // Dynamic indexed fast path:
            // (1) Check quad EBO fast path for sequential u16 quad index buffers
            //     (offset 0, width 2, base_vertex 0, count = 6*q) so varying-count
            //     2D/particle/HUD batches pack directly with zero remap overhead.
            // (2) Otherwise check the multi-entry EBO remap cache so dynamic
            //     skinned meshes repack unique vertices without rebuilding VertexOrder.
            if restart.is_some() {
                return Ok(None);
            }
            if instances > 1 {
                if !cfg!(any(test, debug_assertions))
                    && !super::super::indexed::strict_audit()
                    && mode == 4
                    && let Some(dev) = device
                {
                    if let Some((offset, width)) = index
                        && let Some(el) = array.element.as_ref()
                        && !el.dirty.load(Ordering::Acquire)
                        && matches!(width, 1 | 2 | 4)
                        && base_vertex == 0
                        && count >= 3
                        && count.is_multiple_of(3)
                        && (count / 3).saturating_mul(instances)
                            <= g31_linux::MAX_MESH_PASS_TRIANGLES
                        && let Some((mesh, xy_pair0)) = try_build_direct_mesh(
                            dev, array, el, n_attrs, loc, offset, width, count, instances,
                            range_hint,
                        )?
                    {
                        return Ok(Some((mesh, false, xy_pair0.map(Arc::new))));
                    }
                    if index.is_none()
                        && count >= 3
                        && count.is_multiple_of(3)
                        && (count / 3).saturating_mul(instances)
                            <= g31_linux::MAX_MESH_PASS_TRIANGLES
                        && let Some((mesh, xy_pair0)) = try_build_direct_arrays(
                            dev, array, n_attrs, loc, first, count, instances,
                        )?
                    {
                        return Ok(Some((mesh, false, xy_pair0.map(Arc::new))));
                    }
                }
                return Ok(None);
            }
            if mode == 5 {
                if index.is_none() && count == 4 && !first_provoking {
                    if !cfg!(any(test, debug_assertions))
                        && !super::super::indexed::strict_audit()
                        && let Some(dev) = device
                        && let Some(bo) = strip4_ebo
                        && let Some((mesh, xy_pair0)) = build_direct_mesh_common(
                            dev,
                            array,
                            n_attrs,
                            loc,
                            first,
                            4,
                            1,
                            Some((bo, 0, 6, g31_linux::IndexType::U16)),
                            (!allow_direct_quad).then_some(([0, 1, 2, 2, 1, 3], true)),
                        )?
                    {
                        return Ok(Some((mesh, false, xy_pair0.map(Arc::new))));
                    }
                    const STRIP4_INDICES: [u16; 6] = [0, 1, 2, 2, 1, 3];
                    const STRIP4_BYTES: [u8; 12] = [0, 0, 1, 0, 2, 0, 2, 0, 1, 0, 3, 0];
                    return Ok(self
                        .pack_general_mesh_fast(
                            array,
                            attr_count,
                            loc,
                            None,
                            first,
                            4,
                            1,
                            5,
                            None,
                            base_vertex,
                            None,
                            SourceVerts::Contiguous {
                                base: first,
                                count: 4,
                            },
                            IndexSource::PreEncoded {
                                bytes: &STRIP4_BYTES,
                                indices: &STRIP4_INDICES,
                            },
                        )?
                        .map(|m| (m, false, None)));
                }
                return Ok(None);
            }
            if mode != 4 {
                return Ok(None);
            }
            if let Some((offset, width)) = index
                && let Some(el) = array.element.as_ref()
            {
                if el.dirty.load(Ordering::Acquire) {
                    return Ok(None);
                }
                let el_ver = el.version.load(Ordering::Acquire);
                let el_static = el.is_static.load(Ordering::Acquire);
                let any_gpu_overlay = el.has_gpu_overlay.load(Ordering::Acquire)
                    || (0..n_attrs).any(|s| {
                        array.attrs.get(usize::from(loc[s])).is_some_and(|a| {
                            a.enabled
                                && a.buffer
                                    .as_ref()
                                    .is_some_and(|st| st.has_gpu_overlay.load(Ordering::Acquire))
                        })
                    });
                if !cfg!(any(test, debug_assertions))
                    && (!el_static || !super::handoff::mt_app_heavy() || width != 2)
                    && (any_gpu_overlay || width == 4 || width == 1)
                    && matches!(width, 1 | 2 | 4)
                    && base_vertex == 0
                    && count >= 3
                    && count.is_multiple_of(3)
                    && count / 3 <= g31_linux::MAX_MESH_PASS_TRIANGLES
                    && !super::super::indexed::strict_audit()
                    && let Some(dev) = device
                    && let Some((mesh, xy_pair0)) = try_build_direct_mesh(
                        dev, array, el, n_attrs, loc, offset, width, count, 1, range_hint,
                    )?
                {
                    return Ok(Some((mesh, false, xy_pair0.map(Arc::new))));
                }
                if !el_static
                    && width == 2
                    && base_vertex == 0
                    && count >= 6
                    && count.is_multiple_of(6)
                    && count <= if el_ver > 4 { 24 } else { 384 }
                {
                    let n_quads = count / 6;
                    let nbytes = count * 2;
                    let matched = {
                        let mut b = lock_raw(el);
                        if offset
                            .checked_add(nbytes)
                            .is_some_and(|e| e <= b.data.len())
                        {
                            let ov = b.find_overlay(offset, offset + nbytes);
                            let slice: &[u8] = match &ov {
                                Some((sb, rel)) => &sb.as_slice()[*rel..*rel + nbytes],
                                None => {
                                    if b.resolve_range(offset, offset + nbytes) != Some((None, 0)) {
                                        b.flush_overlays();
                                    }
                                    &b.data[offset..offset + nbytes]
                                }
                            };
                            let mut first6 = [0u16; 6];
                            let mut base = u16::MAX;
                            for (k, slot) in first6.iter_mut().enumerate() {
                                let v = u16::from_le_bytes([slice[k * 2], slice[k * 2 + 1]]);
                                *slot = v;
                                base = base.min(v);
                            }
                            let mut pat = [0u16; 6];
                            let mut mask = 0u8;
                            let mut ok = true;
                            for k in 0..6 {
                                let d = first6[k] - base;
                                if d >= 4 {
                                    ok = false;
                                    break;
                                }
                                pat[k] = d;
                                mask |= 1u8 << d;
                            }
                            ok &= mask == 0b1111;
                            if ok {
                                for q in 1..n_quads {
                                    let Some(qb) = base.checked_add((q * 4) as u16) else {
                                        ok = false;
                                        break;
                                    };
                                    let qo = q * 12;
                                    for (k, &p) in pat.iter().enumerate() {
                                        let v = u16::from_le_bytes([
                                            slice[qo + k * 2],
                                            slice[qo + k * 2 + 1],
                                        ]);
                                        if qb.checked_add(p) != Some(v) {
                                            ok = false;
                                            break;
                                        }
                                    }
                                    if !ok {
                                        break;
                                    }
                                }
                            }
                            ok.then_some((usize::from(base), pat))
                        } else {
                            None
                        }
                    };
                    if let Some((base, pat)) = matched {
                        let mut idx_arr = [0u16; 384];
                        let mut byte_arr = [0u8; 768];
                        for q in 0..n_quads {
                            let qb = (q * 4) as u16;
                            for (k, &p) in pat.iter().enumerate() {
                                let v = qb + p;
                                idx_arr[q * 6 + k] = v;
                                let le = v.to_le_bytes();
                                byte_arr[(q * 6 + k) * 2] = le[0];
                                byte_arr[(q * 6 + k) * 2 + 1] = le[1];
                            }
                        }
                        return Ok(self
                            .pack_general_mesh_fast(
                                array,
                                attr_count,
                                loc,
                                index,
                                first,
                                count,
                                1,
                                4,
                                None,
                                base_vertex,
                                Some((el, el_ver, el_static)),
                                SourceVerts::Contiguous {
                                    base,
                                    count: n_quads * 4,
                                },
                                IndexSource::PreEncoded {
                                    bytes: &byte_arr[..count * 2],
                                    indices: &idx_arr[..count],
                                },
                            )?
                            .map(|m| (m, false, None)));
                    }
                }
                if (el_static || el_ver <= 4)
                    && offset.is_multiple_of(12)
                    && width == 2
                    && base_vertex == 0
                    && count >= 6
                    && count.is_multiple_of(6)
                    && count / 3 <= g31_linux::MAX_MESH_PASS_TRIANGLES
                {
                    let start_quad = offset / 12;
                    let n_quads = count / 6;
                    let n_verts = n_quads * 4;
                    if n_verts <= usize::from(u16::MAX) {
                        let cached_limit = {
                            let guard = array.quad_ebo_cache.borrow();
                            guard
                                .as_ref()
                                .filter(|q| {
                                    q.element.as_ptr() == Arc::as_ptr(el)
                                        && q.element_version == el_ver
                                })
                                .map(|q| q.quad_limit)
                        };
                        let quad_limit = match cached_limit {
                            Some(lim) => lim,
                            None => {
                                let (lim, prefix_bytes, prefix_indices) = {
                                    let b = lock(el);
                                    let lim = scan_quad_ebo_limit(&b.data);
                                    let cap_quads = lim.min(512);
                                    let cap_bytes = cap_quads * 12;
                                    let bytes = b.data[..cap_bytes].to_vec();
                                    let indices: Vec<u16> = bytes
                                        .as_chunks::<2>()
                                        .0
                                        .iter()
                                        .map(|c| u16::from_le_bytes(*c))
                                        .collect();
                                    (lim, bytes, indices)
                                };
                                *array.quad_ebo_cache.borrow_mut() = Some(CachedQuadEbo {
                                    element: Arc::downgrade(el),
                                    element_version: el_ver,
                                    quad_limit: lim,
                                    prefix_bytes,
                                    prefix_indices,
                                });
                                lim
                            }
                        };
                        if start_quad + n_quads <= quad_limit {
                            let qguard = array.quad_ebo_cache.borrow();
                            let idx_src = if let Some(q) = qguard.as_ref()
                                && count * 2 <= q.prefix_bytes.len()
                            {
                                IndexSource::PreEncoded {
                                    bytes: &q.prefix_bytes[..count * 2],
                                    indices: &q.prefix_indices[..count],
                                }
                            } else {
                                IndexSource::EboPrefix { store: el, count }
                            };
                            return Ok(self
                                .pack_general_mesh_fast(
                                    array,
                                    attr_count,
                                    loc,
                                    index,
                                    first,
                                    count,
                                    1,
                                    4,
                                    None,
                                    base_vertex,
                                    Some((el, el_ver, el_static)),
                                    SourceVerts::Contiguous {
                                        base: start_quad * 4,
                                        count: n_verts,
                                    },
                                    idx_src,
                                )?
                                .map(|m| (m, false, None)));
                        }
                    }
                }
                let remap_idx = {
                    let guard = array.index_remap_cache.borrow();
                    // Streamed VBOs commonly repeat the same sequence of EBO
                    // ranges. A hint avoids a reverse scan on each draw, but
                    // never substitutes for checking the full cache key.
                    let matches = |r: &CachedIndexRemap| {
                        r.index == (offset, width)
                            && r.count == count
                            && r.base_vertex == base_vertex
                            && r.element.as_ptr() == Arc::as_ptr(el)
                            && r.element_version == el_ver
                    };
                    let hint = array.next_remap.get();
                    if guard.get(hint).is_some_and(matches) {
                        Some(hint)
                    } else {
                        guard.iter().rposition(matches)
                    }
                };
                if let Some(ri) = remap_idx {
                    let guard = array.index_remap_cache.borrow();
                    let r = &guard[ri];
                    array
                        .next_remap
                        .set(if ri + 1 == guard.len() { 0 } else { ri + 1 });
                    let verts = match r.contiguous_base {
                        Some(base) => SourceVerts::Contiguous {
                            base,
                            count: r.unique.len(),
                        },
                        None => SourceVerts::Indexed(&r.unique, r.max_id),
                    };
                    return Ok(self
                        .pack_general_mesh_fast(
                            array,
                            attr_count,
                            loc,
                            index,
                            first,
                            count,
                            1,
                            4,
                            None,
                            base_vertex,
                            Some((el, el_ver, el_static)),
                            verts,
                            IndexSource::PreEncoded {
                                bytes: &r.index_bytes,
                                indices: &r.indices,
                            },
                        )?
                        .map(|m| (m, false, None)));
                }
                if !el_static
                    && el_ver > 4
                    && width == 2
                    && base_vertex == 0
                    && count >= 3
                    && count.is_multiple_of(3)
                    && count / 3 <= g31_linux::MAX_MESH_PASS_TRIANGLES
                {
                    thread_local! {
                        static DYN_SEEN: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
                        static DYN_RAW_IDX: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
                        static DYN_REMAP: std::cell::RefCell<Vec<u16>> = const { std::cell::RefCell::new(Vec::new()) };
                        static DYN_UNIQUE: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
                        static DYN_INDICES: std::cell::RefCell<Vec<u16>> = const { std::cell::RefCell::new(Vec::new()) };
                    }
                    enum DynRemapOut {
                        Dense {
                            min_id: u16,
                            count_verts: usize,
                        },
                        DenseShared {
                            min_id: u16,
                            count_verts: usize,
                            data: g31_linux::SharedBuf,
                            start: usize,
                        },
                        Sparse {
                            max_id: usize,
                            contig: Option<usize>,
                        },
                    }
                    let nbytes = count * 2;
                    let remapped: Option<DynRemapOut> = {
                        let mut b = lock_raw(el);
                        if b.mapping.is_none()
                            && b.writes.is_empty()
                            && offset
                                .checked_add(nbytes)
                                .is_some_and(|e| e <= b.data.len())
                        {
                            let shared_ov = b.find_overlay(offset, offset + nbytes);
                            let slice: &[u8] = match &shared_ov {
                                Some((sb, rel)) => &sb.as_slice()[*rel..*rel + nbytes],
                                None => {
                                    if b.resolve_range(offset, offset + nbytes) != Some((None, 0)) {
                                        b.flush_overlays();
                                    }
                                    &b.data[offset..offset + nbytes]
                                }
                            };
                            let (min_id, max_id) = min_max_u16_le(slice);
                            let span = usize::from(max_id - min_id);
                            let min_u = usize::from(min_id);
                            if span + 1 < 3 || span >= usize::from(u16::MAX) {
                                None
                            } else if span < count {
                                if let Some((data, start)) = shared_ov {
                                    Some(DynRemapOut::DenseShared {
                                        min_id,
                                        count_verts: span + 1,
                                        data,
                                        start,
                                    })
                                } else {
                                    DYN_RAW_IDX.with_borrow_mut(|raw| {
                                        prepare_indices(raw, nbytes)?;
                                        raw.extend_from_slice(slice);
                                        Some(DynRemapOut::Dense {
                                            min_id,
                                            count_verts: span + 1,
                                        })
                                    })
                                }
                            } else {
                                let unique_cnt =
                                    DYN_SEEN.with_borrow_mut(|seen| -> Option<usize> {
                                        if seen.len() <= span {
                                            if seen.try_reserve(span + 1 - seen.len()).is_err() {
                                                return None;
                                            }
                                            seen.resize(span + 1, 0);
                                        }
                                        let mut cnt = 0usize;
                                        for ch in slice.as_chunks::<2>().0 {
                                            let k = usize::from(u16::from_le_bytes(*ch)) - min_u;
                                            // SAFETY: `min_id <= v <= max_id`, so `k <= span < seen.len()`.
                                            let s = unsafe { seen.get_unchecked_mut(k) };
                                            cnt += usize::from(*s == 0);
                                            *s = 1;
                                        }
                                        seen[..=span].fill(0);
                                        Some(cnt)
                                    });
                                match unique_cnt {
                                    Some(uc) if uc < 3 || uc >= usize::from(u16::MAX) => None,
                                    Some(uc) if uc == span + 1 => {
                                        if let Some((data, start)) = shared_ov {
                                            Some(DynRemapOut::DenseShared {
                                                min_id,
                                                count_verts: uc,
                                                data,
                                                start,
                                            })
                                        } else {
                                            DYN_RAW_IDX.with_borrow_mut(|raw| {
                                                prepare_indices(raw, nbytes)?;
                                                raw.extend_from_slice(slice);
                                                Some(DynRemapOut::Dense {
                                                    min_id,
                                                    count_verts: uc,
                                                })
                                            })
                                        }
                                    }
                                    Some(uc) => DYN_REMAP.with_borrow_mut(|remap| {
                                        DYN_UNIQUE.with_borrow_mut(|unique| {
                                            DYN_INDICES.with_borrow_mut(|indices| {
                                                if remap.len() <= span {
                                                    if remap
                                                        .try_reserve(span + 1 - remap.len())
                                                        .is_err()
                                                    {
                                                        return None;
                                                    }
                                                    remap.resize(span + 1, u16::MAX);
                                                }
                                                remap_sparse(
                                                    slice.as_chunks::<2>().0,
                                                    min_u,
                                                    uc,
                                                    remap,
                                                    unique,
                                                    indices,
                                                )?;
                                                Some(DynRemapOut::Sparse {
                                                    max_id: usize::from(max_id),
                                                    contig: None,
                                                })
                                            })
                                        })
                                    }),
                                    None => None,
                                }
                            }
                        } else {
                            None
                        }
                    };
                    match remapped {
                        Some(DynRemapOut::DenseShared {
                            min_id,
                            count_verts,
                            data,
                            start,
                        }) => {
                            return Ok(self
                                .pack_general_mesh_fast(
                                    array,
                                    attr_count,
                                    loc,
                                    index,
                                    first,
                                    count,
                                    1,
                                    4,
                                    None,
                                    base_vertex,
                                    Some((el, el_ver, el_static)),
                                    SourceVerts::Contiguous {
                                        base: usize::from(min_id),
                                        count: count_verts,
                                    },
                                    IndexSource::RawU16ShiftShared {
                                        data,
                                        start,
                                        min_id,
                                        count,
                                    },
                                )?
                                .map(|m| (m, false, None)));
                        }
                        Some(DynRemapOut::Dense {
                            min_id,
                            count_verts,
                        }) => {
                            return DYN_RAW_IDX.with_borrow(|raw| {
                                Ok(self
                                    .pack_general_mesh_fast(
                                        array,
                                        attr_count,
                                        loc,
                                        index,
                                        first,
                                        count,
                                        1,
                                        4,
                                        None,
                                        base_vertex,
                                        Some((el, el_ver, el_static)),
                                        SourceVerts::Contiguous {
                                            base: usize::from(min_id),
                                            count: count_verts,
                                        },
                                        IndexSource::RawU16Shift {
                                            bytes: raw.as_slice(),
                                            min_id,
                                            count,
                                        },
                                    )?
                                    .map(|m| (m, false, None)))
                            });
                        }
                        Some(DynRemapOut::Sparse { max_id, contig }) => {
                            return DYN_UNIQUE.with_borrow(|unique| {
                                DYN_INDICES.with_borrow(|indices| {
                                    let verts = match contig {
                                        Some(base) => SourceVerts::Contiguous {
                                            base,
                                            count: unique.len(),
                                        },
                                        None => SourceVerts::Indexed(unique.as_slice(), max_id),
                                    };
                                    Ok(self
                                        .pack_general_mesh_fast(
                                            array,
                                            attr_count,
                                            loc,
                                            index,
                                            first,
                                            count,
                                            1,
                                            4,
                                            None,
                                            base_vertex,
                                            Some((el, el_ver, el_static)),
                                            verts,
                                            IndexSource::Indices(indices.as_slice()),
                                        )?
                                        .map(|m| (m, false, None)))
                                })
                            });
                        }
                        None => {}
                    }
                }
            } else if index.is_none()
                && count >= 3
                && count.is_multiple_of(3)
                && count / 3 <= g31_linux::MAX_MESH_PASS_TRIANGLES
            {
                if !cfg!(any(test, debug_assertions))
                    && (count > 6 || allow_direct_quad)
                    && !super::super::indexed::strict_audit()
                    && let Some(dev) = device
                    && let Some((mesh, xy_pair0)) =
                        try_build_direct_arrays(dev, array, n_attrs, loc, first, count, 1)?
                {
                    return Ok(Some((mesh, false, xy_pair0.map(Arc::new))));
                }
                // Direct non-indexed general draw (both static and dynamic VBOs):
                // pack contiguous `first..first+count` directly into a GeneralMesh
                // without allocating VertexOrder or intermediate triangle arrays.
                return Ok(self
                    .pack_general_mesh_fast(
                        array,
                        attr_count,
                        loc,
                        None,
                        first,
                        count,
                        1,
                        4,
                        None,
                        base_vertex,
                        None,
                        SourceVerts::Contiguous { base: first, count },
                        IndexSource::None,
                    )?
                    .map(|m| (m, false, None)));
            }
            Ok(None)
        })();
        Ok(dyn_hit?.map(|(m, s, xy)| (m, s, xy, None)))
    }

    /// Pack and cache a static or dynamic (single- or multi-instance) mesh for
    /// general shaders (`1..=8` vec4 attributes).
    #[allow(clippy::too_many_arguments)]
    pub(in crate::gl::vertex) fn general_mesh(
        &self,
        attr_count: u8,
        loc: [u8; 8],
        order: &VertexOrder,
        index: Option<(usize, usize)>,
        first: usize,
        count: usize,
        mode: u32,
        restart: Option<u32>,
        base_vertex: i32,
    ) -> Result<Option<Arc<g31_linux::GeneralMesh>>> {
        const STATIC_DRAW: u32 = 0x88e4;
        let n_attrs = usize::from(attr_count);
        if !(1..=8).contains(&n_attrs)
            || reads_number(&loc[..n_attrs])
            || order.width != 3
            || order.instances == 0
            || !order.boundary.is_empty()
            || order.indices.len() < 3
            || !order.indices.len().is_multiple_of(3)
            || (order.indices.len() / 3)
                .checked_mul(order.instances)
                .is_none_or(|t| t > g31_linux::MAX_MESH_PASS_TRIANGLES)
        {
            return Ok(None);
        }
        let array = self.active()?;
        // Reject client-pointer or missing-VBO attributes before allocating
        // remapped index buffers so `general_mesh_from_gather` runs immediately.
        for &slot_idx in &loc[..n_attrs] {
            let attr = array
                .attrs
                .get(usize::from(slot_idx))
                .ok_or(INVALID_VALUE)?;
            if attr.enabled
                && (attr.client
                    || attr.buffer.is_none()
                    || (order.instances == 1 && attr.divisor != 0))
            {
                return Ok(None);
            }
        }
        let element_info = if index.is_some() {
            if let Some(el) = array.element.as_ref() {
                let b = lock_raw(el);
                if b.mapping.is_some() || !b.writes.is_empty() {
                    return Ok(None);
                }
                Some((el, b.version, b.usage == STATIC_DRAW || b.version <= 2))
            } else {
                // Client-side index array: `order.indices` already decoded it.
                None
            }
        } else {
            None
        };

        // Build compact vertex list and optional u16 index stream in O(N).
        // For indexed triangle strips (`mode == 5`), discard zero-area
        // degenerate stitching triangles (`a == b || b == c || a == c`).
        let mut stripped_indices: Vec<usize> = Vec::new();
        let src_indices: &[usize] = if mode == 5 && index.is_some() {
            let mut has_degen = false;
            for tri in order.indices.as_chunks::<3>().0 {
                if tri[0] == tri[1] || tri[1] == tri[2] || tri[0] == tri[2] {
                    has_degen = true;
                    break;
                }
            }
            if has_degen {
                stripped_indices
                    .try_reserve(order.indices.len())
                    .map_err(|_| OUT_OF_MEMORY)?;
                for tri in order.indices.as_chunks::<3>().0 {
                    if tri[0] != tri[1] && tri[1] != tri[2] && tri[0] != tri[2] {
                        stripped_indices.extend_from_slice(tri);
                    }
                }
                if stripped_indices.is_empty() {
                    return Ok(None);
                }
                &stripped_indices
            } else {
                &order.indices
            }
        } else {
            &order.indices
        };
        let (unique, indices): (Vec<usize>, Vec<u16>) = if let Some(idx_spec) = index {
            let mut min_id = usize::MAX;
            let mut max_id = 0usize;
            for &id in src_indices {
                min_id = min_id.min(id);
                max_id = max_id.max(id);
            }
            let span = max_id.saturating_sub(min_id);
            let mut unique = Vec::new();
            let mut indices = Vec::new();
            indices
                .try_reserve_exact(src_indices.len())
                .map_err(|_| OUT_OF_MEMORY)?;
            if src_indices.len() <= 64 && span > src_indices.len() * 8 {
                for &id in src_indices {
                    let slot = if let Some(pos) = unique.iter().position(|&u| u == id) {
                        pos as u16
                    } else {
                        let next = unique.len() as u16;
                        unique.push(id);
                        next
                    };
                    indices.push(slot);
                }
            } else if span < 65536 {
                thread_local! {
                    static REMAP: std::cell::RefCell<Vec<u16>> = const { std::cell::RefCell::new(Vec::new()) };
                }
                let ok = REMAP.with_borrow_mut(|remap| -> Result<bool> {
                    if remap.len() <= span {
                        remap
                            .try_reserve(span + 1 - remap.len())
                            .map_err(|_| OUT_OF_MEMORY)?;
                        remap.resize(span + 1, u16::MAX);
                    }
                    for &id in src_indices {
                        let slot = &mut remap[id - min_id];
                        if *slot == u16::MAX {
                            let next = unique.len();
                            if next >= usize::from(u16::MAX) {
                                for &u in &unique {
                                    remap[u - min_id] = u16::MAX;
                                }
                                return Ok(false);
                            }
                            *slot = next as u16;
                            unique.push(id);
                        }
                        indices.push(*slot);
                    }
                    for &u in &unique {
                        remap[u - min_id] = u16::MAX;
                    }
                    Ok(true)
                })?;
                if !ok {
                    return Ok(None);
                }
            } else {
                let mut map: HashMap<usize, u16> = HashMap::new();
                for &id in src_indices {
                    let idx = match map.get(&id) {
                        Some(&v) => v,
                        None => {
                            let next = unique.len();
                            if next >= usize::from(u16::MAX) {
                                return Ok(None);
                            }
                            let v = next as u16;
                            map.insert(id, v);
                            unique.push(id);
                            v
                        }
                    };
                    indices.push(idx);
                }
            }
            if unique.len() < 3 {
                let mut unindexed = Vec::new();
                unindexed
                    .try_reserve_exact(src_indices.len())
                    .map_err(|_| OUT_OF_MEMORY)?;
                unindexed.extend_from_slice(src_indices);
                (unindexed, Vec::new())
            } else {
                if mode == 4
                    && restart.is_none()
                    && order.instances == 1
                    && let Some((el, el_ver, el_static)) = element_info
                    && (el_static || {
                        let key = (
                            Arc::as_ptr(el) as usize,
                            el_ver,
                            idx_spec.0,
                            idx_spec.1,
                            count,
                            base_vertex,
                        );
                        array.last_dyn_remap.replace(key) == key
                    })
                {
                    let mut index_bytes = Vec::new();
                    index_bytes
                        .try_reserve_exact(indices.len() * 2)
                        .map_err(|_| OUT_OF_MEMORY)?;
                    for &id in &indices {
                        index_bytes.extend_from_slice(&id.to_le_bytes());
                    }
                    let max_id = unique.iter().copied().max().unwrap_or(0);
                    let contiguous_base = unique
                        .first()
                        .copied()
                        .filter(|&base| unique.iter().enumerate().all(|(i, &id)| id == base + i));
                    let mut cache = array.index_remap_cache.borrow_mut();
                    let entry = CachedIndexRemap {
                        element: Arc::downgrade(el),
                        element_version: el_ver,
                        index: idx_spec,
                        count,
                        base_vertex,
                        unique: unique.clone(),
                        indices: indices.clone(),
                        index_bytes,
                        max_id,
                        contiguous_base,
                    };
                    if let Some(existing) = cache.iter_mut().find(|r| {
                        r.index == idx_spec && r.count == count && r.base_vertex == base_vertex
                    }) {
                        *existing = entry;
                    } else {
                        if cache.len() >= 128 {
                            cache.remove(0);
                        }
                        cache.push(entry);
                    }
                }
                (unique, indices)
            }
        } else {
            let mut unique = Vec::new();
            unique
                .try_reserve_exact(order.indices.len())
                .map_err(|_| OUT_OF_MEMORY)?;
            unique.extend_from_slice(&order.indices);
            (unique, Vec::new())
        };

        let max_id = unique.iter().copied().max().unwrap_or(0);
        let contiguous_base = unique
            .first()
            .copied()
            .filter(|&base| unique.iter().enumerate().all(|(i, &id)| id == base + i));
        let verts = match contiguous_base {
            Some(base) => SourceVerts::Contiguous {
                base,
                count: unique.len(),
            },
            None => SourceVerts::Indexed(&unique, max_id),
        };
        let idx_src = if indices.is_empty() {
            IndexSource::None
        } else {
            IndexSource::Indices(&indices)
        };
        self.pack_general_mesh_fast(
            array,
            attr_count,
            loc,
            index,
            first,
            count,
            order.instances,
            mode,
            restart,
            base_vertex,
            element_info,
            verts,
            idx_src,
        )
    }

    /// Universal unindexed `GeneralMesh` fallback built via `gather_with` /
    /// `gather_integer` so `5..=8`-attribute triangle draws with client-side
    /// pointers, mapped VBOs, or non-standard divisors never fall through to
    /// the 4-attribute unpacked inline path.
    ///
    /// # Safety
    /// Every client stream referenced by `order` stays readable until return.
    pub(in crate::gl::vertex) unsafe fn general_mesh_from_gather(
        &self,
        attr_count: u8,
        loc: [u8; 8],
        order: &mut VertexOrder,
    ) -> Result<Option<Arc<g31_linux::GeneralMesh>>> {
        let instances = std::mem::replace(&mut order.instances, 1);
        // SAFETY: the caller's promise, for the vertices of one instance.
        let mesh = unsafe { self.gather_mesh(attr_count, loc, order, instances) };
        order.instances = instances;
        mesh
    }

    /// `order` lists the vertices of one instance. The mesh keeps instances
    /// apart, because the shader may read their number.
    unsafe fn gather_mesh(
        &self,
        attr_count: u8,
        loc: [u8; 8],
        order: &VertexOrder,
        instances: usize,
    ) -> Result<Option<Arc<g31_linux::GeneralMesh>>> {
        let n_attrs = usize::from(attr_count);
        let n_verts = order.indices.len();
        if !(1..=8).contains(&n_attrs)
            || order.width != 3
            || n_verts == 0
            || (n_verts / 3)
                .checked_mul(instances)
                .is_none_or(|n| n > g31_linux::MAX_MESH_PASS_TRIANGLES)
        {
            return Ok(None);
        }
        let array = self.active()?;
        let mut inst_mask = 0u8;
        if instances > 1 {
            for (slot, &location) in loc[..n_attrs].iter().enumerate() {
                let attr = array.attrs.get(usize::from(location));
                if attr.is_some_and(|a| a.enabled && a.divisor != 0) {
                    inst_mask |= 1 << slot;
                }
            }
        }
        let Ok((v_stride, i_stride, i_off, _, input_bytes)) =
            g31_linux::GeneralMesh::staged_layout_instanced(
                n_verts, 0, instances, attr_count, inst_mask,
            )
        else {
            return Ok(None);
        };
        let mut staged =
            g31_linux::GeneralMesh::take_staged_buf(input_bytes).map_err(|_| OUT_OF_MEMORY)?;
        staged.resize(input_bytes, 0);
        // One record per instance, for the attributes that advance with it.
        let per_instance = VertexOrder {
            width: 3,
            rotate: Vec::new(),
            boundary: Vec::new(),
            indices: vec![0; 3],
            instances,
        };
        let mut first_tri = [[[0.0f32; 4]; 3]; 8];
        let mut slots = [0usize; 2];
        for slot in 0..n_attrs {
            let location = usize::from(loc[slot]);
            let instanced = inst_mask & (1 << slot) != 0;
            let lane = slots[usize::from(instanced)] * 16;
            slots[usize::from(instanced)] += 1;
            let rows = if instanced { &per_instance } else { order };
            let mut put = |row: usize, corner: usize, words: [u32; 4]| {
                let at = if !instanced {
                    (row * 3 + corner) * v_stride
                } else if corner == 0 {
                    i_off + row * i_stride
                } else {
                    return;
                } + lane;
                for (dst, w) in staged[at..at + 16]
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(words)
                {
                    *dst = w.to_le_bytes();
                }
            };
            let attr = array.attrs.get(location);
            if attr.is_some_and(|a| a.enabled && a.integer) {
                // SAFETY: caller pins client streams for the duration of this draw.
                let rows = unsafe { self.gather_integer::<4>(location, rows, false)? };
                for (row, tri) in rows.iter().enumerate() {
                    for (corner, &words) in tri.iter().enumerate() {
                        put(row, corner, words);
                    }
                }
            } else {
                let mut row = 0usize;
                // SAFETY: caller pins client streams for the duration of this draw.
                unsafe {
                    self.gather_with(location, false, rows, |tri| {
                        if row == 0 {
                            first_tri[slot] = tri;
                        }
                        for (corner, vec4) in tri.iter().enumerate() {
                            put(row, corner, vec4.map(f32::to_bits));
                        }
                        row += 1;
                    })?;
                }
            }
        }
        match g31_linux::GeneralMesh::new_instanced(
            n_verts, instances, attr_count, inst_mask, 0, staged, first_tri, true,
        ) {
            Ok(mesh) => Ok(Some(Arc::new(mesh))),
            Err(_) => Ok(None),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn pack_general_mesh_fast(
        &self,
        array: &Array,
        attr_count: u8,
        loc: [u8; 8],
        index: Option<(usize, usize)>,
        first: usize,
        count: usize,
        instances: usize,
        mode: u32,
        restart: Option<u32>,
        base_vertex: i32,
        element_info: Option<(&Store, u64, bool)>,
        verts: SourceVerts<'_>,
        idx_src: IndexSource<'_>,
    ) -> Result<Option<Arc<g31_linux::GeneralMesh>>> {
        use std::mem::MaybeUninit;
        const STATIC_DRAW: u32 = 0x88e4;
        let n_attrs = usize::from(attr_count);
        let n_verts = verts.len();
        let indices_len = idx_src.len();
        let mut all_static = index.is_none() || element_info.is_some_and(|(_, _, s)| s);
        let mut enabled = [false; 8];
        let mut constants = [[0.0f32; 4]; 8];
        let mut attr_meta = [AttrMeta::from(&array.attrs[0]); 8];
        let mut inputs: [Option<(&Attribute, &Store)>; 8] = [None; 8];
        let mut inst_mask = 0u8;
        for slot in 0..n_attrs {
            let idx = usize::from(loc[slot]);
            let attr = array.attrs.get(idx).ok_or(INVALID_VALUE)?;
            if !attr.enabled {
                let c = self.values[idx].floats();
                if c.iter().any(|v| !v.is_finite()) {
                    return Ok(None);
                }
                constants[slot] = c;
                continue;
            }
            let Some(buffer) = attr.buffer.as_ref() else {
                return Ok(None);
            };
            if attr.client || (instances == 1 && attr.divisor != 0) {
                return Ok(None);
            }
            if instances > 1 && attr.divisor != 0 {
                inst_mask |= 1u8 << slot;
            }
            enabled[slot] = true;
            attr_meta[slot] = AttrMeta::from(attr);
            inputs[slot] = Some((attr, buffer));
        }
        if (0..n_attrs).all(|s| (inst_mask & (1 << s)) != 0) {
            return Ok(None);
        }

        // Lock each distinct backing VBO exactly once in ascending pointer order
        // (deadlock-free across share groups) to inspect usage/writes and obtain
        // simultaneous read slices for fused sequential vertex packing.
        let mut unique_stores: [Option<&Store>; 8] = [None; 8];
        let mut n_unique = 0usize;
        let mut slot_store: [usize; 8] = [0; 8];
        for (slot, entry) in inputs.iter().enumerate().take(n_attrs) {
            let Some((_, store)) = *entry else {
                continue;
            };
            if let Some(pos) = unique_stores[..n_unique]
                .iter()
                .position(|u| u.is_some_and(|s| Arc::ptr_eq(s, store)))
            {
                slot_store[slot] = pos;
            } else {
                slot_store[slot] = n_unique;
                unique_stores[n_unique] = Some(store);
                n_unique += 1;
            }
        }
        let mut lock_order: [usize; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
        lock_order[..n_unique]
            .sort_unstable_by_key(|&i| Arc::as_ptr(unique_stores[i].unwrap()) as usize);
        let mut guards: [Option<StoreGuard<'_>>; 8] =
            [None, None, None, None, None, None, None, None];
        for &ui in &lock_order[..n_unique] {
            let g = lock_raw(unique_stores[ui].unwrap());
            if g.mapping.is_some() || !g.writes.is_empty() {
                return Ok(None);
            }
            if g.usage != STATIC_DRAW && g.version > 2 {
                all_static = false;
            }
            guards[ui] = Some(g);
        }

        let Ok((stride, inst_stride, instance_offset, index_offset, input_bytes)) =
            g31_linux::GeneralMesh::staged_layout_instanced(
                n_verts,
                indices_len,
                instances,
                attr_count,
                inst_mask,
            )
        else {
            return Ok(None);
        };
        if !cfg!(any(test, debug_assertions))
            && instances == 1
            && n_verts >= MIN_RAW_VERTICES
            && (all_static || input_bytes >= 2048)
            && !super::super::indexed::strict_audit()
            && (0..n_attrs).all(|s| !inputs[s].is_some_and(|(a, _)| a.integer))
            && let Some(raw_mesh) = try_build_raw_mesh(
                n_attrs,
                n_unique,
                &enabled,
                &constants,
                &inputs,
                &slot_store,
                &mut guards,
                verts,
                &idx_src,
                index_offset,
                input_bytes,
                !all_static,
            )?
        {
            let mut versions = [0u64; 8];
            if all_static {
                for slot in 0..n_attrs {
                    if enabled[slot] {
                        versions[slot] = guards[slot_store[slot]].as_ref().unwrap().version;
                    }
                }
            }
            drop(guards);
            if all_static {
                let buffers = std::array::from_fn(|s| inputs[s].map(|(_, b)| Arc::downgrade(b)));
                let loc_mask = if n_attrs == 8 {
                    u64::MAX
                } else {
                    (1u64 << (n_attrs * 8)) - 1
                };
                let hash = general_cache_hash(
                    element_info.map_or(0, |(el, _, _)| Arc::as_ptr(el) as usize),
                    index,
                    first,
                    count,
                    mode,
                    attr_count,
                    u64::from_le_bytes(loc) & loc_mask,
                    base_vertex,
                    inputs[0].map_or(0, |(_, b)| Arc::as_ptr(b) as usize),
                    if enabled[0] { attr_meta[0].offset } else { 0 },
                );
                if let Some(entry) = CachedGeneralMesh::new(
                    hash,
                    attr_count,
                    loc,
                    index,
                    first,
                    count,
                    instances,
                    mode,
                    restart,
                    base_vertex,
                    element_info.map(|(el, _, _)| Arc::downgrade(el)),
                    element_info.map_or(0, |(_, v, _)| v),
                    enabled,
                    constants,
                    &attr_meta,
                    buffers,
                    versions,
                    compute_xy_pair0(&raw_mesh),
                    (attr_count == 2).then(|| raw_mesh.xyuv_bounds().is_some()),
                    raw_mesh.clone(),
                ) {
                    array.general_mesh_cache.borrow_mut().insert(entry);
                }
            }
            return Ok(Some(raw_mesh));
        }
        // Preserve zero-copy VBO overlays for small inline draws (`< 16` verts
        // or `< 2048 B`) so tiny sprites/quads sharing a dynamic ring buffer
        // never materialize and destroy overlays needed by subsequent large
        // `RawMesh` / `Direct` draws.
        let mut ov_idxs = [None::<usize>; 8];
        let mut ov_bases = [0usize; 8];
        let mut gpu_scratches: [Vec<u8>; 8] = Default::default();
        let mut use_scratch = [false; 8];
        let mut eff_strides = [0usize; 8];
        let mut min_v_shift = 0usize;
        let mut need_rebase = false;
        if guards.iter().flatten().any(|g| !g.overlays.is_empty()) {
            let mut lo = [usize::MAX; 8];
            let mut hi = [0usize; 8];
            let mut has_inst = [false; 8];
            let mut all_vert_ok = true;
            let (min_v, max_v) = match verts {
                SourceVerts::Contiguous { base, count } => (base, base + count.saturating_sub(1)),
                SourceVerts::Indexed(unique, max_id) => {
                    (unique.iter().copied().min().unwrap_or(0), max_id)
                }
            };
            for slot in 0..n_attrs {
                let Some((attr, _)) = inputs[slot] else {
                    continue;
                };
                let ui = slot_store[slot];
                if instances > 1 && (inst_mask & (1 << slot)) != 0 {
                    has_inst[ui] = true;
                    continue;
                }
                let elem_bytes = match attr.ty {
                    0x1400 | 0x1401 => attr.size as usize,
                    0x1402 | 0x1403 | HALF => attr.size as usize * 2,
                    FLOAT | 0x1404 | 0x1405 | FIXED => attr.size as usize * 4,
                    SIGNED_PACKED | UNSIGNED_PACKED => 4,
                    DOUBLE => attr.size as usize * 8,
                    _ => {
                        has_inst[ui] = true;
                        all_vert_ok = false;
                        continue;
                    }
                };
                let stride = if attr.stride == 0 {
                    elem_bytes
                } else {
                    attr.stride
                };
                eff_strides[slot] = stride;
                if let Some(s) = min_v
                    .checked_mul(stride)
                    .and_then(|v| attr.offset.checked_add(v))
                    && let Some(e) = max_v
                        .checked_mul(stride)
                        .and_then(|v| attr.offset.checked_add(v))
                        .and_then(|v| v.checked_add(elem_bytes))
                {
                    lo[ui] = lo[ui].min(s);
                    hi[ui] = hi[ui].max(e);
                } else {
                    has_inst[ui] = true;
                    all_vert_ok = false;
                }
            }
            for ui in 0..n_unique {
                let g = guards[ui].as_mut().unwrap();
                if g.overlays.is_empty() {
                    continue;
                }
                if !has_inst[ui] && hi[ui] > lo[ui] && hi[ui] <= g.data.len() {
                    if let Some((oi, base)) = g.resolve_range(lo[ui], hi[ui]) {
                        let fits_unshifted = (0..n_attrs)
                            .filter(|&s| enabled[s] && slot_store[s] == ui)
                            .all(|s| inputs[s].unwrap().0.offset >= base);
                        if fits_unshifted || all_vert_ok {
                            ov_idxs[ui] = oi;
                            ov_bases[ui] = base;
                            if !fits_unshifted {
                                need_rebase = true;
                            }
                            continue;
                        }
                    }
                    if all_vert_ok && g.read_gpu_range(lo[ui], hi[ui], &mut gpu_scratches[ui]) {
                        ov_bases[ui] = lo[ui];
                        use_scratch[ui] = true;
                        if (0..n_attrs)
                            .filter(|&s| enabled[s] && slot_store[s] == ui)
                            .any(|s| inputs[s].unwrap().0.offset < lo[ui])
                        {
                            need_rebase = true;
                        }
                        continue;
                    }
                }
                g.flush_overlays();
            }
            if need_rebase {
                min_v_shift = min_v;
            }
        }
        let rebased_unique: Vec<usize> = if need_rebase && let SourceVerts::Indexed(u, _) = verts {
            u.iter().map(|&id| id - min_v_shift).collect()
        } else {
            Vec::new()
        };
        let verts_use = if need_rebase {
            match verts {
                SourceVerts::Contiguous { count, .. } => SourceVerts::Contiguous { base: 0, count },
                SourceVerts::Indexed(_, max_id) => {
                    SourceVerts::Indexed(&rebased_unique, max_id - min_v_shift)
                }
            }
        } else {
            verts
        };
        let adj_attrs: [Attribute; 8] = std::array::from_fn(|slot| {
            if slot < n_attrs
                && let Some((attr, _)) = inputs[slot]
            {
                let is_inst = instances > 1 && (inst_mask & (1 << slot)) != 0;
                let base_shift = if need_rebase && !is_inst {
                    attr.offset + min_v_shift * eff_strides[slot]
                } else {
                    attr.offset
                };
                attr.with_offset(base_shift - ov_bases[slot_store[slot]])
            } else {
                Attribute::default()
            }
        });
        let slices: [&[u8]; 8] = std::array::from_fn(|ui| {
            if use_scratch[ui] {
                gpu_scratches[ui].as_slice()
            } else {
                guards[ui]
                    .as_ref()
                    .map_or(&[][..], |g| g.slice_for(ov_idxs[ui]))
            }
        });
        let mut staged: Vec<u8> = if !all_static {
            g31_linux::GeneralMesh::take_staged_buf(input_bytes).map_err(|_| OUT_OF_MEMORY)?
        } else {
            let mut v = Vec::new();
            v.try_reserve_exact(input_bytes)
                .map_err(|_| OUT_OF_MEMORY)?;
            v
        };
        let out = &mut staged.spare_capacity_mut()[..input_bytes];
        let mut versions = [0u64; 8];
        for slot in 0..n_attrs {
            if enabled[slot] {
                versions[slot] = guards[slot_store[slot]].as_ref().unwrap().version;
            }
        }

        let fused_done =
            if instances == 1 && (0..n_attrs).all(|s| !inputs[s].is_some_and(|(a, _)| a.integer)) {
                let specialized =
                    if n_attrs == 4 && enabled[0] && enabled[1] && enabled[2] && enabled[3] {
                        try_pack_fused_4(
                            &adj_attrs[0],
                            slices[slot_store[0]],
                            &adj_attrs[1],
                            slices[slot_store[1]],
                            &adj_attrs[2],
                            slices[slot_store[2]],
                            &adj_attrs[3],
                            slices[slot_store[3]],
                            verts_use,
                            out,
                        )?
                    } else if n_attrs == 3 && enabled[0] && enabled[1] && enabled[2] {
                        try_pack_fused_3(
                            &adj_attrs[0],
                            slices[slot_store[0]],
                            &adj_attrs[1],
                            slices[slot_store[1]],
                            &adj_attrs[2],
                            slices[slot_store[2]],
                            verts_use,
                            out,
                        )?
                    } else if n_attrs == 2 && enabled[0] && enabled[1] {
                        try_pack_fused_2(
                            &adj_attrs[0],
                            slices[slot_store[0]],
                            &adj_attrs[1],
                            slices[slot_store[1]],
                            verts_use,
                            out,
                        )?
                    } else {
                        false
                    };
                if specialized {
                    true
                } else if n_attrs >= 2 {
                    try_pack_fused_any(
                        n_attrs,
                        &enabled,
                        &constants,
                        &adj_attrs,
                        &slot_store,
                        &slices,
                        verts_use,
                        out,
                    )?
                } else {
                    false
                }
            } else {
                false
            };

        if !fused_done {
            let mut v_slot = 0usize;
            let mut i_slot = 0usize;
            for slot in 0..n_attrs {
                let is_inst = instances > 1 && (inst_mask & (1 << slot)) != 0;
                if is_inst {
                    let attr = &adj_attrs[slot];
                    let data = slices[slot_store[slot]];
                    let div = attr.divisor as usize;
                    for inst in 0..instances {
                        let mut bytes = [0u8; 16];
                        if attr.integer {
                            // SAFETY: only offsets into the locked backing slice are read.
                            let raw = unsafe { attr.read_raw_words(Some(data), inst / div)? };
                            for (lane, w) in raw.into_iter().enumerate() {
                                bytes[lane * 4..lane * 4 + 4].copy_from_slice(&w.to_le_bytes());
                            }
                        } else {
                            // SAFETY: only offsets into the locked backing slice are read.
                            let val = unsafe { attr.read_source(Some(data), inst / div)? };
                            if val.iter().any(|f| !f.is_finite()) {
                                return Ok(None);
                            }
                            for (lane, f) in val.into_iter().enumerate() {
                                bytes[lane * 4..lane * 4 + 4].copy_from_slice(&f.to_le_bytes());
                            }
                        }
                        let src = bytes.map(MaybeUninit::new);
                        let at = instance_offset + inst * inst_stride + i_slot * 16;
                        out[at..at + 16].copy_from_slice(&src);
                    }
                    i_slot += 1;
                } else {
                    if !enabled[slot] {
                        let c = constants[slot];
                        let mut bytes = [0u8; 16];
                        for (lane, f) in c.into_iter().enumerate() {
                            bytes[lane * 4..lane * 4 + 4].copy_from_slice(&f.to_le_bytes());
                        }
                        let src = bytes.map(MaybeUninit::new);
                        for v in 0..n_verts {
                            let at = v * stride + v_slot * 16;
                            out[at..at + 16].copy_from_slice(&src);
                        }
                    } else {
                        let attr = &adj_attrs[slot];
                        let data = slices[slot_store[slot]];
                        pack_attr_fast(attr, data, verts_use, out, stride, v_slot * 16)?;
                    }
                    v_slot += 1;
                }
            }
        }
        drop(guards);

        let vertex_bytes = n_verts * stride;
        let instance_bytes = if instances > 1 && inst_stride > 0 {
            instances * inst_stride
        } else {
            0
        };
        if instance_bytes > 0 {
            if instance_offset > vertex_bytes {
                out[vertex_bytes..instance_offset].fill(MaybeUninit::new(0));
            }
            let inst_end = instance_offset + instance_bytes;
            if indices_len > 0 && index_offset > inst_end {
                out[inst_end..index_offset].fill(MaybeUninit::new(0));
            }
        } else if indices_len > 0 && index_offset > vertex_bytes {
            out[vertex_bytes..index_offset].fill(MaybeUninit::new(0));
        }

        // Write index bytes (and zero any trailing alignment slack).
        let data_end = if instance_bytes > 0 {
            instance_offset + instance_bytes
        } else {
            vertex_bytes
        };
        let idx_end = match idx_src {
            IndexSource::None => data_end,
            IndexSource::PreEncoded { bytes, .. } => {
                // SAFETY: `&[u8]` and `&[MaybeUninit<u8>]` have identical layout.
                let src = unsafe {
                    std::slice::from_raw_parts(
                        bytes.as_ptr().cast::<MaybeUninit<u8>>(),
                        bytes.len(),
                    )
                };
                out[index_offset..index_offset + bytes.len()].copy_from_slice(src);
                index_offset + bytes.len()
            }
            IndexSource::EboPrefix { store, count } => {
                let nbytes = count * 2;
                let b = lock(store);
                if b.data.len() < nbytes {
                    return Err(INVALID_OPERATION);
                }
                // SAFETY: `&[u8]` and `&[MaybeUninit<u8>]` have identical layout.
                let src = unsafe {
                    std::slice::from_raw_parts(b.data.as_ptr().cast::<MaybeUninit<u8>>(), nbytes)
                };
                out[index_offset..index_offset + nbytes].copy_from_slice(src);
                index_offset + nbytes
            }
            IndexSource::Indices(indices) => {
                let nbytes = indices.len() * 2;
                #[cfg(target_endian = "little")]
                // SAFETY: `u16` is little-endian and `out[index_offset..]` holds `nbytes`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        indices.as_ptr().cast::<MaybeUninit<u8>>(),
                        out.as_mut_ptr().add(index_offset),
                        nbytes,
                    );
                }
                #[cfg(not(target_endian = "little"))]
                for (i, &id) in indices.iter().enumerate() {
                    let off = index_offset + i * 2;
                    let le = id.to_le_bytes();
                    out[off] = MaybeUninit::new(le[0]);
                    out[off + 1] = MaybeUninit::new(le[1]);
                }
                index_offset + nbytes
            }
            IndexSource::RawU16Shift {
                bytes,
                min_id,
                count: cnt,
            } => {
                let nbytes = cnt * 2;
                if min_id == 0 {
                    // SAFETY: `&[u8]` and `&[MaybeUninit<u8>]` have identical layout.
                    let src = unsafe {
                        std::slice::from_raw_parts(bytes.as_ptr().cast::<MaybeUninit<u8>>(), nbytes)
                    };
                    out[index_offset..index_offset + nbytes].copy_from_slice(src);
                } else {
                    for (i, ch) in bytes[..nbytes].as_chunks::<2>().0.iter().enumerate() {
                        let v = u16::from_le_bytes(*ch).wrapping_sub(min_id);
                        let le = v.to_le_bytes();
                        out[index_offset + i * 2] = MaybeUninit::new(le[0]);
                        out[index_offset + i * 2 + 1] = MaybeUninit::new(le[1]);
                    }
                }
                index_offset + nbytes
            }
            IndexSource::RawU16ShiftShared {
                ref data,
                start,
                min_id,
                count: cnt,
            } => {
                let nbytes = cnt * 2;
                let bytes = &data.as_slice()[start..start + nbytes];
                if min_id == 0 {
                    // SAFETY: `&[u8]` and `&[MaybeUninit<u8>]` have identical layout.
                    let src = unsafe {
                        std::slice::from_raw_parts(bytes.as_ptr().cast::<MaybeUninit<u8>>(), nbytes)
                    };
                    out[index_offset..index_offset + nbytes].copy_from_slice(src);
                } else {
                    for (i, ch) in bytes.as_chunks::<2>().0.iter().enumerate() {
                        let v = u16::from_le_bytes(*ch).wrapping_sub(min_id);
                        let le = v.to_le_bytes();
                        out[index_offset + i * 2] = MaybeUninit::new(le[0]);
                        out[index_offset + i * 2 + 1] = MaybeUninit::new(le[1]);
                    }
                }
                index_offset + nbytes
            }
        };
        if input_bytes > idx_end {
            out[idx_end..input_bytes].fill(MaybeUninit::new(0));
        }
        // SAFETY: Every byte in `0..input_bytes` was initialized above.
        unsafe {
            staged.set_len(input_bytes);
        }

        let mut first_tri = [[[0.0f32; 4]; 3]; 8];
        for v in 0..3 {
            let vi = match idx_src {
                IndexSource::None => v,
                IndexSource::PreEncoded { indices, .. } | IndexSource::Indices(indices) => {
                    usize::from(indices[v])
                }
                IndexSource::RawU16Shift { bytes, min_id, .. } => {
                    let off = v * 2;
                    usize::from(
                        u16::from_le_bytes([bytes[off], bytes[off + 1]]).wrapping_sub(min_id),
                    )
                }
                IndexSource::RawU16ShiftShared {
                    ref data,
                    start,
                    min_id,
                    ..
                } => {
                    let bytes = &data.as_slice()[start..];
                    let off = v * 2;
                    usize::from(
                        u16::from_le_bytes([bytes[off], bytes[off + 1]]).wrapping_sub(min_id),
                    )
                }
                IndexSource::EboPrefix { .. } => {
                    let off = index_offset + v * 2;
                    usize::from(u16::from_le_bytes([staged[off], staged[off + 1]]))
                }
            };
            let mut v_slot = 0usize;
            let mut i_slot = 0usize;
            for (slot, dst_slot) in first_tri.iter_mut().enumerate().take(n_attrs) {
                let at = if instances > 1 && (inst_mask & (1 << slot)) != 0 {
                    let a = instance_offset + i_slot * 16;
                    i_slot += 1;
                    a
                } else {
                    let a = vi * stride + v_slot * 16;
                    v_slot += 1;
                    a
                };
                if inputs[slot].is_some_and(|(a, _)| a.integer) {
                    dst_slot[v] = [0.0; 4];
                } else {
                    for (lane, dst_lane) in dst_slot[v].iter_mut().enumerate() {
                        *dst_lane = f32::from_le_bytes(
                            staged[at + lane * 4..at + lane * 4 + 4].try_into().unwrap(),
                        );
                    }
                }
            }
        }

        let inline_staged = !all_static;
        match g31_linux::GeneralMesh::new_instanced(
            n_verts,
            instances,
            attr_count,
            inst_mask,
            indices_len,
            staged,
            first_tri,
            inline_staged,
        ) {
            Ok(mesh) => {
                let mesh = Arc::new(mesh);
                if all_static {
                    let buffers =
                        std::array::from_fn(|s| inputs[s].map(|(_, b)| Arc::downgrade(b)));
                    let loc_mask = if n_attrs == 8 {
                        u64::MAX
                    } else {
                        (1u64 << (n_attrs * 8)) - 1
                    };
                    let hash = general_cache_hash(
                        element_info.map_or(0, |(el, _, _)| Arc::as_ptr(el) as usize),
                        index,
                        first,
                        count,
                        mode,
                        attr_count,
                        u64::from_le_bytes(loc) & loc_mask,
                        base_vertex,
                        inputs[0].map_or(0, |(_, b)| Arc::as_ptr(b) as usize),
                        if enabled[0] { attr_meta[0].offset } else { 0 },
                    );
                    if let Some(entry) = CachedGeneralMesh::new(
                        hash,
                        attr_count,
                        loc,
                        index,
                        first,
                        count,
                        instances,
                        mode,
                        restart,
                        base_vertex,
                        element_info.map(|(el, _, _)| Arc::downgrade(el)),
                        element_info.map_or(0, |(_, v, _)| v),
                        enabled,
                        constants,
                        &attr_meta,
                        buffers,
                        versions,
                        compute_xy_pair0(&mesh),
                        (attr_count == 2).then(|| mesh.xyuv_bounds().is_some()),
                        mesh.clone(),
                    ) {
                        array.general_mesh_cache.borrow_mut().insert(entry);
                    }
                }
                Ok(Some(mesh))
            }
            Err(e) if e.kind() == std::io::ErrorKind::OutOfMemory => Err(OUT_OF_MEMORY),
            Err(_) => Ok(None),
        }
    }
}

#[derive(Clone, Copy)]
enum SourceVerts<'a> {
    Contiguous { base: usize, count: usize },
    Indexed(&'a [usize], usize),
}

impl SourceVerts<'_> {
    #[inline]
    fn len(&self) -> usize {
        match *self {
            Self::Contiguous { count, .. } => count,
            Self::Indexed(u, _) => u.len(),
        }
    }
    #[inline]
    fn max_id(&self) -> usize {
        match *self {
            Self::Contiguous { base, count } => base + count.saturating_sub(1),
            Self::Indexed(_, max_id) => max_id,
        }
    }
}

enum IndexSource<'a> {
    None,
    PreEncoded {
        bytes: &'a [u8],
        indices: &'a [u16],
    },
    EboPrefix {
        store: &'a Store,
        count: usize,
    },
    Indices(&'a [u16]),
    RawU16Shift {
        bytes: &'a [u8],
        min_id: u16,
        count: usize,
    },
    RawU16ShiftShared {
        data: g31_linux::SharedBuf,
        start: usize,
        min_id: u16,
        count: usize,
    },
}

impl IndexSource<'_> {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::None => 0,
            Self::PreEncoded { indices, .. } | Self::Indices(indices) => indices.len(),
            Self::EboPrefix { count, .. }
            | Self::RawU16Shift { count, .. }
            | Self::RawU16ShiftShared { count, .. } => *count,
        }
    }
}

/// Single authoritative GL vertex attribute format mapper covering all
/// Bifrost v7 native hardware attribute types (`F32`, `F16`, `U8`/`I8`/`U16`/`I16`
/// normalized & unnormalized/scaled, `2_10_10_10_REV`, and integer `UINT`/`SINT`).
pub(super) fn gl_attr_to_raw_fmt(
    ty: u32,
    size: i32,
    normalized: bool,
    integer: bool,
) -> Option<(g31_linux::RawAttrFmt, usize)> {
    use g31_linux::RawAttrFmt as F;
    const I8: u32 = 0x1400;
    const U8: u32 = 0x1401;
    const I16: u32 = 0x1402;
    const U16: u32 = 0x1403;
    const I32: u32 = 0x1404;
    const U32: u32 = 0x1405;
    if integer {
        return Some(match (ty, size) {
            (U8, 1) => (F::U8I1, 1),
            (U8, 2) => (F::U8I2, 2),
            (U8, 3) => (F::U8I3, 3),
            (U8, 4) => (F::U8I4, 4),
            (I8, 1) => (F::I8I1, 1),
            (I8, 2) => (F::I8I2, 2),
            (I8, 3) => (F::I8I3, 3),
            (I8, 4) => (F::I8I4, 4),
            (U16, 1) => (F::U16I1, 2),
            (U16, 2) => (F::U16I2, 4),
            (U16, 3) => (F::U16I3, 6),
            (U16, 4) => (F::U16I4, 8),
            (I16, 1) => (F::I16I1, 2),
            (I16, 2) => (F::I16I2, 4),
            (I16, 3) => (F::I16I3, 6),
            (I16, 4) => (F::I16I4, 8),
            (U32, 1) => (F::U32I1, 4),
            (U32, 2) => (F::U32I2, 8),
            (U32, 3) => (F::U32I3, 12),
            (U32, 4) => (F::U32I4, 16),
            (I32, 1) => (F::I32I1, 4),
            (I32, 2) => (F::I32I2, 8),
            (I32, 3) => (F::I32I3, 12),
            (I32, 4) => (F::I32I4, 16),
            _ => return None,
        });
    }
    Some(match (ty, size, normalized) {
        (FLOAT, 1, _) => (F::F32_1, 4),
        (FLOAT, 2, _) => (F::F32_2, 8),
        (FLOAT, 3, _) => (F::F32_3, 12),
        (FLOAT, 4, _) => (F::F32_4, 16),
        (HALF, 1, _) => (F::F16_1, 2),
        (HALF, 2, _) => (F::F16_2, 4),
        (HALF, 3, _) => (F::F16_3, 6),
        (HALF, 4, _) => (F::F16_4, 8),
        (U8, 1, true) => (F::U8N1, 1),
        (U8, 2, true) => (F::U8N2, 2),
        (U8, 3, true) => (F::U8N3, 3),
        (U8, 4, true) => (F::U8N4, 4),
        (U8, 1, false) => (F::U8S1, 1),
        (U8, 2, false) => (F::U8S2, 2),
        (U8, 3, false) => (F::U8S3, 3),
        (U8, 4, false) => (F::U8S4, 4),
        (I8, 1, true) => (F::I8N1, 1),
        (I8, 2, true) => (F::I8N2, 2),
        (I8, 3, true) => (F::I8N3, 3),
        (I8, 4, true) => (F::I8N4, 4),
        (I8, 1, false) => (F::I8S1, 1),
        (I8, 2, false) => (F::I8S2, 2),
        (I8, 3, false) => (F::I8S3, 3),
        (I8, 4, false) => (F::I8S4, 4),
        (U16, 1, true) => (F::U16N1, 2),
        (U16, 2, true) => (F::U16N2, 4),
        (U16, 3, true) => (F::U16N3, 6),
        (U16, 4, true) => (F::U16N4, 8),
        (U16, 1, false) => (F::U16S1, 2),
        (U16, 2, false) => (F::U16S2, 4),
        (U16, 3, false) => (F::U16S3, 6),
        (U16, 4, false) => (F::U16S4, 8),
        (I16, 1, true) => (F::I16N1, 2),
        (I16, 2, true) => (F::I16N2, 4),
        (I16, 3, true) => (F::I16N3, 6),
        (I16, 4, true) => (F::I16N4, 8),
        (I16, 1, false) => (F::I16S1, 2),
        (I16, 2, false) => (F::I16S2, 4),
        (I16, 3, false) => (F::I16S3, 6),
        (I16, 4, false) => (F::I16S4, 8),
        (UNSIGNED_PACKED, 4, true) => (F::Rgb10A2Unorm, 4),
        (UNSIGNED_PACKED, 4, false) => (F::Rgb10A2Uscaled, 4),
        (SIGNED_PACKED, 4, true) => (F::Rgb10A2Snorm, 4),
        (SIGNED_PACKED, 4, false) => (F::Rgb10A2Sscaled, 4),
        _ => return None,
    })
}

/// Resolve `1..=6` direct GPU-resident vertex buffer groups (allowing multiple
/// distinct strides, divisors, or SoA windows within the same GL buffer) and
/// construct a zero-copy `GeneralMesh::new_direct_dedup_ext`.
#[allow(clippy::too_many_arguments)]
fn build_direct_mesh_common(
    device: &g31_linux::Device,
    array: &Array,
    n_attrs: usize,
    loc: [u8; 8],
    first_vertex: usize,
    vertices: usize,
    instances: usize,
    ebo: Option<(g31_linux::Buffer, u64, usize, g31_linux::IndexType)>,
    want_xy: Option<([usize; 6], bool)>,
) -> Result<Option<(Arc<g31_linux::GeneralMesh>, Option<XyPair>)>> {
    use g31_linux::{DirectBuf, GeneralMesh, MAX_DIRECT_BUFFERS, RawAttrFmt, RawAttrSpec};
    const STATIC_DRAW: u32 = 0x88e4;
    const DYNAMIC_DRAW: u32 = 0x88e8;
    const STREAM_DRAW: u32 = 0x88e0;
    let mut grp_stores: [Option<&Store>; MAX_DIRECT_BUFFERS] = [None; MAX_DIRECT_BUFFERS];
    let mut n_groups = 0usize;
    let mut strides = [0usize; MAX_DIRECT_BUFFERS];
    let mut divisors = [0u32; MAX_DIRECT_BUFFERS];
    let mut base_off = [usize::MAX; MAX_DIRECT_BUFFERS];
    let mut max_abs_end = [0usize; MAX_DIRECT_BUFFERS];
    let mut slot_grp = [0usize; 8];
    let mut fmts = [RawAttrFmt::F32_4; 8];
    let mut raw_offsets = [0usize; 8];
    for s in 0..n_attrs {
        let attr = array.attrs.get(usize::from(loc[s])).ok_or(INVALID_VALUE)?;
        if !attr.enabled || attr.client || attr.integer || (instances == 1 && attr.divisor != 0) {
            return Ok(None);
        }
        let Some(store) = attr.buffer.as_ref() else {
            return Ok(None);
        };
        let Some((fmt, elem_bytes)) =
            gl_attr_to_raw_fmt(attr.ty, attr.size, attr.normalized, attr.integer)
        else {
            return Ok(None);
        };
        let stride = if attr.stride == 0 {
            elem_bytes
        } else {
            attr.stride
        };
        if stride == 0 || stride > usize::from(u16::MAX) || elem_bytes > stride {
            return Ok(None);
        }
        let Some(attr_end) = attr.offset.checked_add(elem_bytes) else {
            return Ok(None);
        };
        let mut found = None;
        for g in 0..n_groups {
            if grp_stores[g].is_some_and(|st| Arc::ptr_eq(st, store))
                && strides[g] == stride
                && divisors[g] == attr.divisor
            {
                let cand_min = base_off[g].min(attr.offset);
                let cand_end = max_abs_end[g].max(attr_end);
                if cand_end - cand_min <= stride
                    && cand_end - cand_min <= usize::from(u16::MAX) - 64
                {
                    base_off[g] = cand_min;
                    max_abs_end[g] = cand_end;
                    found = Some(g);
                    break;
                }
            }
        }
        let gi = match found {
            Some(g) => g,
            None => {
                if n_groups >= MAX_DIRECT_BUFFERS {
                    return Ok(None);
                }
                let g = n_groups;
                grp_stores[g] = Some(store);
                strides[g] = stride;
                divisors[g] = attr.divisor;
                base_off[g] = attr.offset;
                max_abs_end[g] = attr_end;
                n_groups += 1;
                g
            }
        };
        slot_grp[s] = gi;
        fmts[s] = fmt;
        raw_offsets[s] = attr.offset;
    }
    if n_groups == 0 {
        return Ok(None);
    }
    let mut specs = [RawAttrSpec {
        fmt: RawAttrFmt::F32_4,
        buf_idx: 0,
        offset: 0,
        stride: 0,
    }; 8];
    for s in 0..n_attrs {
        let gi = slot_grp[s];
        let rel = raw_offsets[s] - base_off[gi];
        if rel > usize::from(u16::MAX) - 64 {
            return Ok(None);
        }
        specs[s] = RawAttrSpec {
            fmt: fmts[s],
            buf_idx: gi as u8,
            offset: rel,
            stride: strides[gi],
        };
    }
    // Deduplicate GL buffer locks across groups in ascending pointer order.
    let mut unique_stores: [Option<&Store>; MAX_DIRECT_BUFFERS] = [None; MAX_DIRECT_BUFFERS];
    let mut n_locks = 0usize;
    for st in grp_stores.iter().take(n_groups).flatten().copied() {
        if !unique_stores[..n_locks]
            .iter()
            .any(|u| u.is_some_and(|prev| Arc::ptr_eq(prev, st)))
        {
            unique_stores[n_locks] = Some(st);
            n_locks += 1;
        }
    }
    unique_stores[..n_locks].sort_unstable_by_key(|u| Arc::as_ptr(u.unwrap()) as usize);
    let mut bos: [Option<g31_linux::Buffer>; 8] = Default::default();
    let mut bos_handles = [0u32; 8];
    let mut n_bos = 0usize;
    let index_spec = ebo.map(|(ibo, off, cnt, ity)| {
        let h = ibo.handle();
        bos[0] = Some(ibo);
        bos_handles[0] = h;
        n_bos = 1;
        (0u8, off, cnt, ity)
    });
    let mut buf_slots = [(
        0u8,
        DirectBuf {
            offset: 0,
            stride: 0,
            bytes: 0,
        },
    ); MAX_DIRECT_BUFFERS];
    let mut xy_pair0: Option<[[[f32; 2]; 3]; 2]> = None;
    for st in unique_stores[..n_locks].iter().flatten() {
        let mut guard = lock_raw(st);
        if guard.mapping.is_some() || !guard.writes.is_empty() {
            return Ok(None);
        }
        for gi in 0..n_groups {
            if !Arc::ptr_eq(grp_stores[gi].unwrap(), st) {
                continue;
            }
            let max_end = max_abs_end[gi] - base_off[gi];
            let div = divisors[gi];
            let (elem_first, elem_count) = if div == 0 {
                (first_vertex, vertices)
            } else {
                (0, (instances - 1) / div as usize + 1)
            };
            let Some(start) = elem_first
                .checked_mul(strides[gi])
                .and_then(|v| base_off[gi].checked_add(v))
            else {
                return Ok(None);
            };
            let Some(need) = (elem_count - 1)
                .checked_mul(strides[gi])
                .and_then(|v| v.checked_add(max_end))
            else {
                return Ok(None);
            };
            if need > (u32::MAX - 64) as usize {
                return Ok(None);
            }
            let Some(hi) = start.checked_add(need) else {
                return Ok(None);
            };
            if hi > guard.data.len() {
                return Ok(None);
            }
            let mut read_buf = [0u8; 256];
            let mut hit_gpu_overlay = false;
            let (bo_slot, vb_gpu_off, xy_slice) = if let Some((bo, gpu_off, cpu)) =
                guard.find_gpu_overlay_ref(start, hi)
            {
                if bo.file_id() != device.id() {
                    return Ok(None);
                }
                hit_gpu_overlay = true;
                let h = bo.handle();
                let slot = if let Some(pos) = bos_handles[..n_bos].iter().position(|&bh| bh == h) {
                    pos as u8
                } else {
                    if n_bos >= 8 {
                        return Ok(None);
                    }
                    let pos = n_bos;
                    bos[pos] = Some(bo.clone());
                    bos_handles[pos] = h;
                    n_bos += 1;
                    pos as u8
                };
                let xy = if let Some((_, required)) = want_xy
                    && gi == slot_grp[0]
                    && div == 0
                {
                    if let Some(s) = cpu {
                        Some(s)
                    } else if need <= read_buf.len()
                        && bo.read(gpu_off, &mut read_buf[..need]).is_ok()
                    {
                        Some(&read_buf[..need])
                    } else if required {
                        return Ok(None);
                    } else {
                        None
                    }
                } else {
                    None
                };
                (slot, gpu_off, xy)
            } else if matches!(guard.usage, STATIC_DRAW | DYNAMIC_DRAW | STREAM_DRAW)
                && let Some(bo) = guard.static_gpu_buffer(device)
            {
                if bo.file_id() != device.id() {
                    return Ok(None);
                }
                let h = bo.handle();
                let slot = if let Some(pos) = bos_handles[..n_bos].iter().position(|&bh| bh == h) {
                    pos as u8
                } else {
                    if n_bos >= 8 {
                        return Ok(None);
                    }
                    let pos = n_bos;
                    bos[pos] = Some(bo);
                    bos_handles[pos] = h;
                    n_bos += 1;
                    pos as u8
                };
                let xy = (want_xy.is_some() && gi == slot_grp[0] && div == 0)
                    .then_some(&guard.data[start..hi]);
                (slot, start as u64, xy)
            } else {
                return Ok(None);
            };
            if let Some((tri_idx, required)) = want_xy
                && gi == slot_grp[0]
                && div == 0
            {
                let fmt_ok = matches!(
                    fmts[0],
                    RawAttrFmt::F32_2 | RawAttrFmt::F32_3 | RawAttrFmt::F32_4
                );
                let idx_ok = tri_idx.iter().all(|&i| i < elem_count);
                if fmt_ok
                    && idx_ok
                    && let Some(slice) = xy_slice
                {
                    let stride = strides[gi];
                    let off0 = specs[0].offset;
                    if tri_idx
                        .iter()
                        .all(|&i| off0 + i * stride + 8 <= slice.len())
                    {
                        let pts: [[f32; 2]; 6] = std::array::from_fn(|k| {
                            let o = off0 + tri_idx[k] * stride;
                            [
                                f32::from_le_bytes(slice[o..o + 4].try_into().unwrap()),
                                f32::from_le_bytes(slice[o + 4..o + 8].try_into().unwrap()),
                            ]
                        });
                        xy_pair0 = Some([[pts[0], pts[1], pts[2]], [pts[3], pts[4], pts[5]]]);
                    } else if required {
                        return Ok(None);
                    }
                } else if required {
                    return Ok(None);
                }
            }
            buf_slots[gi] = (
                bo_slot,
                DirectBuf {
                    offset: vb_gpu_off,
                    stride: strides[gi] as u32,
                    bytes: need as u32,
                },
            );
            if hit_gpu_overlay {
                guard.record_direct_gpu_hit();
            }
        }
    }
    match GeneralMesh::new_direct_dedup_ext(
        device,
        bos,
        n_bos,
        index_spec,
        buf_slots,
        divisors,
        n_groups,
        &specs[..n_attrs],
        vertices,
        instances,
        None,
    ) {
        Ok(mesh) => Ok(Some((Arc::new(mesh), xy_pair0))),
        Err(_) => Ok(None),
    }
}

#[inline]
fn min_max_u8(slice: &[u8]) -> (u8, u8) {
    let mut lo = u8::MAX;
    let mut hi = 0u8;
    for &v in slice {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    (lo, hi)
}

#[inline]
fn min_max_u32_le(slice: &[u8]) -> (u32, u32) {
    let mut lo = u32::MAX;
    let mut hi = 0u32;
    for ch in slice.as_chunks::<4>().0 {
        let v = u32::from_le_bytes(*ch);
        lo = lo.min(v);
        hi = hi.max(v);
    }
    (lo, hi)
}

fn read_idx6(ity: g31_linux::IndexType, slice: &[u8]) -> Option<[usize; 6]> {
    match ity {
        g31_linux::IndexType::U8 if slice.len() >= 6 => {
            Some(std::array::from_fn(|i| usize::from(slice[i])))
        }
        g31_linux::IndexType::U16 if slice.len() >= 12 => Some(std::array::from_fn(|i| {
            usize::from(u16::from_le_bytes([slice[i * 2], slice[i * 2 + 1]]))
        })),
        g31_linux::IndexType::U32 if slice.len() >= 24 => Some(std::array::from_fn(|i| {
            u32::from_le_bytes([
                slice[i * 4],
                slice[i * 4 + 1],
                slice[i * 4 + 2],
                slice[i * 4 + 3],
            ]) as usize
        })),
        _ => None,
    }
}

/// Zero-copy `GeneralMesh::new_direct_dedup_ext` path for `u8`/`u16`/`u32`
/// indexed draws (single- or multi-instance) whose EBO and `1..=6` VBO slices
/// live in GPU BOs (upload slab or immutable generation-versioned buffer).
#[allow(clippy::too_many_arguments)]
fn try_build_direct_mesh(
    device: &g31_linux::Device,
    array: &Array,
    el: &Store,
    n_attrs: usize,
    loc: [u8; 8],
    offset: usize,
    width: usize,
    count: usize,
    instances: usize,
    range_hint: Option<(u32, u32)>,
) -> Result<Option<(Arc<g31_linux::GeneralMesh>, Option<XyPair>)>> {
    const STATIC_DRAW: u32 = 0x88e4;
    const DYNAMIC_DRAW: u32 = 0x88e8;
    const STREAM_DRAW: u32 = 0x88e0;
    let Some(ity) = g31_linux::IndexType::from_byte_width(width) else {
        return Ok(None);
    };
    if width == 0 {
        return Ok(None);
    }
    let Some(nbytes) = count.checked_mul(width) else {
        return Ok(None);
    };
    let max_v = match ity {
        g31_linux::IndexType::U8 => usize::from(u8::MAX) + 1,
        g31_linux::IndexType::U16 => usize::from(u16::MAX),
        g31_linux::IndexType::U32 => 6 * g31_linux::MAX_MESH_PASS_TRIANGLES,
        g31_linux::IndexType::None => return Ok(None),
    };
    let hint_verts = range_hint.and_then(|(start, end)| {
        if end < start {
            return None;
        }
        let vertices = (end as usize).saturating_add(1).max(3);
        (vertices <= max_v && (start as usize) * 2 <= vertices).then_some(vertices)
    });
    if let Some(vertices) = hint_verts {
        let (ebo, idx6) = {
            let mut b = lock_raw(el);
            if b.mapping.is_some()
                || !b.writes.is_empty()
                || offset.checked_add(nbytes).is_none_or(|e| e > b.data.len())
            {
                return Ok(None);
            }
            let mut hit_gpu = false;
            let (ebo_res, idx6) =
                if let Some((bo, gpu_off, cpu)) = b.find_gpu_overlay_ref(offset, offset + nbytes) {
                    if bo.file_id() != device.id() || !gpu_off.is_multiple_of(width as u64) {
                        return Ok(None);
                    }
                    hit_gpu = true;
                    let q = if count == 6 && instances == 1 {
                        cpu.and_then(|s| read_idx6(ity, s))
                    } else {
                        None
                    };
                    ((bo.clone(), gpu_off), q)
                } else if matches!(b.usage, STATIC_DRAW | DYNAMIC_DRAW | STREAM_DRAW)
                    && offset.is_multiple_of(width)
                    && let Some(bo) = b.static_gpu_buffer(device)
                {
                    let q = if count == 6 && instances == 1 {
                        read_idx6(ity, &b.data[offset..offset + nbytes])
                    } else {
                        None
                    };
                    ((bo, offset as u64), q)
                } else {
                    return Ok(None);
                };
            if hit_gpu {
                b.record_direct_gpu_hit();
            }
            (ebo_res, idx6)
        };
        if let Some(res) = build_direct_mesh_common(
            device,
            array,
            n_attrs,
            loc,
            0,
            vertices,
            instances,
            Some((ebo.0, ebo.1, count, ity)),
            idx6.map(|i| (i, false)),
        )? {
            return Ok(Some(res));
        }
    }
    let (ebo_bo, ebo_gpu_off, vertices, idx6) = {
        let mut b = lock_raw(el);
        if b.mapping.is_some()
            || !b.writes.is_empty()
            || offset.checked_add(nbytes).is_none_or(|e| e > b.data.len())
        {
            return Ok(None);
        }
        let scan = |slice: &[u8]| -> (usize, usize) {
            match ity {
                g31_linux::IndexType::U8 => {
                    let (lo, hi) = min_max_u8(slice);
                    (usize::from(lo), usize::from(hi))
                }
                g31_linux::IndexType::U16 => {
                    let (lo, hi) = min_max_u16_le(slice);
                    (usize::from(lo), usize::from(hi))
                }
                g31_linux::IndexType::U32 => {
                    let (lo, hi) = min_max_u32_le(slice);
                    (lo as usize, hi as usize)
                }
                g31_linux::IndexType::None => (0, 0),
            }
        };
        let mut hit_gpu = false;
        let (bo, gpu_off, min_id, max_id, idx6) = if let Some((bo, gpu_off, Some(idx_slice))) =
            b.find_gpu_overlay_ref(offset, offset + nbytes)
        {
            if bo.file_id() != device.id() || !gpu_off.is_multiple_of(width as u64) {
                return Ok(None);
            }
            hit_gpu = true;
            let (lo, hi) = scan(idx_slice);
            let q = (count == 6 && instances == 1)
                .then(|| read_idx6(ity, idx_slice))
                .flatten();
            (bo.clone(), gpu_off, lo, hi, q)
        } else if matches!(b.usage, STATIC_DRAW | DYNAMIC_DRAW | STREAM_DRAW)
            && offset.is_multiple_of(width)
            && let Some(bo) = b.static_gpu_buffer(device)
        {
            let slice = &b.data[offset..offset + nbytes];
            let (lo, hi) = scan(slice);
            let q = (count == 6 && instances == 1)
                .then(|| read_idx6(ity, slice))
                .flatten();
            (bo, offset as u64, lo, hi, q)
        } else {
            return Ok(None);
        };
        let vertices = max_id.saturating_add(1).max(3);
        if vertices > max_v || min_id.saturating_mul(2) > vertices {
            return Ok(None);
        }
        if hit_gpu {
            b.record_direct_gpu_hit();
        }
        (bo, gpu_off, vertices, idx6)
    };
    build_direct_mesh_common(
        device,
        array,
        n_attrs,
        loc,
        0,
        vertices,
        instances,
        Some((ebo_bo, ebo_gpu_off, count, ity)),
        idx6.map(|i| (i, false)),
    )
}

/// Zero-copy `GeneralMesh::new_direct_dedup_ext` path for non-indexed triangle
/// draws (`glDrawArrays` / `glDrawArraysInstanced`) whose `1..=6` VBO slices
/// live in GPU BOs.
fn try_build_direct_arrays(
    device: &g31_linux::Device,
    array: &Array,
    n_attrs: usize,
    loc: [u8; 8],
    first: usize,
    count: usize,
    instances: usize,
) -> Result<Option<(Arc<g31_linux::GeneralMesh>, Option<XyPair>)>> {
    let want_xy = (count == 6 && instances == 1).then_some(([0, 1, 2, 3, 4, 5], false));
    build_direct_mesh_common(
        device, array, n_attrs, loc, first, count, instances, None, want_xy,
    )
}

/// Capture compact raw VBO + index slices on the main thread so the submission
/// worker unpacks vertices directly into the GPU geometry BO in a single pass.
#[allow(clippy::too_many_arguments)]
fn try_build_raw_mesh(
    n_attrs: usize,
    n_unique: usize,
    enabled: &[bool; 8],
    constants: &[[f32; 4]; 8],
    inputs: &[Option<(&Attribute, &Store)>; 8],
    slot_store: &[usize; 8],
    guards: &mut [Option<StoreGuard<'_>>; 8],
    verts: SourceVerts<'_>,
    idx_src: &IndexSource<'_>,
    index_offset: usize,
    input_bytes: usize,
    inline_staged: bool,
) -> Result<Option<Arc<g31_linux::GeneralMesh>>> {
    use g31_linux::{RawAttrFmt, RawAttrSpec, RawBuf, RawMesh};
    if matches!(idx_src, IndexSource::EboPrefix { .. }) {
        return Ok(None);
    }
    let (min_v, max_v) = match verts {
        SourceVerts::Contiguous { base, count } => (base, base + count.saturating_sub(1)),
        SourceVerts::Indexed(unique, max_id) => {
            let min_id = unique.iter().copied().min().unwrap_or(0);
            if max_id.saturating_sub(min_id) > usize::from(u16::MAX) {
                return Ok(None);
            }
            (min_id, max_id)
        }
    };
    let mut attrs = [RawAttrSpec {
        fmt: RawAttrFmt::Const([0; 4]),
        buf_idx: 0,
        offset: 0,
        stride: 0,
    }; 8];
    let mut lo = [usize::MAX; 8];
    let mut hi = [0usize; 8];
    for s in 0..n_attrs {
        if !enabled[s] {
            attrs[s].fmt = RawAttrFmt::Const(constants[s].map(|f| f.to_bits().to_le()));
            continue;
        }
        let (attr, _) = inputs[s].unwrap();
        let Some((fmt, elem_bytes)) =
            gl_attr_to_raw_fmt(attr.ty, attr.size, attr.normalized, attr.integer)
        else {
            return Ok(None);
        };
        let ui = slot_store[s];
        let data = guards[ui].as_ref().unwrap().data.as_slice();
        let stride = attr_stride_and_bounds(attr, elem_bytes, max_v, data.len())?;
        let start = attr
            .offset
            .checked_add(min_v.checked_mul(stride).ok_or(INVALID_OPERATION)?)
            .ok_or(INVALID_OPERATION)?;
        let end = attr
            .offset
            .checked_add(max_v.checked_mul(stride).ok_or(INVALID_OPERATION)?)
            .and_then(|v| v.checked_add(elem_bytes))
            .ok_or(INVALID_OPERATION)?;
        lo[ui] = lo[ui].min(start);
        hi[ui] = hi[ui].max(end);
        attrs[s] = RawAttrSpec {
            fmt,
            buf_idx: ui as u8,
            offset: start,
            stride,
        };
    }
    let mut total_raw = 0usize;
    let mut all_shared = true;
    for ui in 0..n_unique {
        if hi[ui] > lo[ui] {
            total_raw = total_raw.saturating_add(hi[ui] - lo[ui]);
            if guards[ui]
                .as_ref()
                .unwrap()
                .find_overlay(lo[ui], hi[ui])
                .is_none()
            {
                all_shared = false;
            }
        }
    }
    // Only defer unpack when raw slices are smaller than expanded output
    // (skip non-interleaved huge-gap SoA layouts sharing one VBO). When all
    // raw slices hit zero-copy overlays, allow equality (e.g. F32_4) too.
    if total_raw > input_bytes || (!all_shared && total_raw == input_bytes) {
        return Ok(None);
    }
    let mut bufs: Vec<RawBuf> = Vec::with_capacity(n_unique);
    for ui in 0..n_unique {
        if hi[ui] > lo[ui] {
            let len = hi[ui] - lo[ui];
            let g = guards[ui].as_mut().unwrap();
            if let Some((data, start)) = g.find_overlay(lo[ui], hi[ui]) {
                bufs.push(RawBuf::Shared { data, start, len });
            } else if let Some((bo, gpu_off, _)) = g.find_gpu_overlay(lo[ui], hi[ui]) {
                g.record_wc_gpu_readback();
                let mut v =
                    g31_linux::GeneralMesh::take_staged_buf(len).map_err(|_| OUT_OF_MEMORY)?;
                v.resize(len, 0);
                if bo.read(gpu_off, &mut v).is_err() {
                    return Ok(None);
                }
                bufs.push(RawBuf::Owned(v));
            } else {
                if g.resolve_range(lo[ui], hi[ui]) != Some((None, 0)) {
                    g.flush_overlays();
                }
                let mut v =
                    g31_linux::GeneralMesh::take_staged_buf(len).map_err(|_| OUT_OF_MEMORY)?;
                v.extend_from_slice(&g.data[lo[ui]..hi[ui]]);
                bufs.push(RawBuf::Owned(v));
            }
        } else {
            bufs.push(RawBuf::Owned(Vec::new()));
        }
    }
    for s in 0..n_attrs {
        if !matches!(attrs[s].fmt, RawAttrFmt::Const(_)) {
            attrs[s].offset -= lo[usize::from(attrs[s].buf_idx)];
        }
    }
    let (raw_indices, min_id) = match idx_src {
        IndexSource::None => (RawBuf::Owned(Vec::new()), 0u16),
        IndexSource::PreEncoded { bytes, .. } => {
            let mut v =
                g31_linux::GeneralMesh::take_staged_buf(bytes.len()).map_err(|_| OUT_OF_MEMORY)?;
            v.extend_from_slice(bytes);
            (RawBuf::Owned(v), 0u16)
        }
        IndexSource::EboPrefix { store, count } => {
            let nbytes = count * 2;
            let b = lock(store);
            if b.data.len() < nbytes {
                return Err(INVALID_OPERATION);
            }
            let mut v =
                g31_linux::GeneralMesh::take_staged_buf(nbytes).map_err(|_| OUT_OF_MEMORY)?;
            v.extend_from_slice(&b.data[..nbytes]);
            (RawBuf::Owned(v), 0u16)
        }
        IndexSource::Indices(indices) => {
            let nbytes = indices.len() * 2;
            let mut v =
                g31_linux::GeneralMesh::take_staged_buf(nbytes).map_err(|_| OUT_OF_MEMORY)?;
            #[cfg(target_endian = "little")]
            // SAFETY: `u16` is little-endian and `v` has capacity >= `nbytes`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    indices.as_ptr().cast::<u8>(),
                    v.as_mut_ptr(),
                    nbytes,
                );
                v.set_len(nbytes);
            }
            #[cfg(not(target_endian = "little"))]
            for &id in *indices {
                v.extend_from_slice(&id.to_le_bytes());
            }
            (RawBuf::Owned(v), 0u16)
        }
        IndexSource::RawU16Shift {
            bytes,
            min_id,
            count,
        } => {
            let nbytes = count * 2;
            let mut v =
                g31_linux::GeneralMesh::take_staged_buf(nbytes).map_err(|_| OUT_OF_MEMORY)?;
            v.extend_from_slice(&bytes[..nbytes]);
            (RawBuf::Owned(v), *min_id)
        }
        IndexSource::RawU16ShiftShared {
            data,
            start,
            min_id,
            count,
        } => (
            RawBuf::Shared {
                data: data.clone(),
                start: *start,
                len: count * 2,
            },
            *min_id,
        ),
    };
    let unique = match verts {
        SourceVerts::Contiguous { .. } => Vec::new(),
        SourceVerts::Indexed(u, _) => {
            let mut out = Vec::new();
            out.try_reserve_exact(u.len()).map_err(|_| OUT_OF_MEMORY)?;
            for &id in u {
                out.push((id - min_v) as u16);
            }
            out
        }
    };
    // Decode just the first 3 vertices for template head metadata.
    let mut first_tri = [[[0.0f32; 4]; 3]; 8];
    for v in 0..3 {
        let local_vi = if idx_src.len() == 0 {
            v
        } else {
            let raw_i = u16::from_le_bytes([raw_indices[v * 2], raw_indices[v * 2 + 1]]);
            usize::from(if unique.is_empty() {
                raw_i.wrapping_sub(min_id)
            } else {
                raw_i
            })
        };
        let src_vi = if unique.is_empty() {
            local_vi
        } else {
            usize::from(unique[local_vi])
        };
        for s in 0..n_attrs {
            let spec = attrs[s];
            first_tri[s][v] = match spec.fmt {
                RawAttrFmt::Const(c) => c.map(|b| f32::from_bits(u32::from_le(b))),
                fmt => {
                    let buf = &bufs[usize::from(spec.buf_idx)];
                    let at = spec.offset + src_vi * spec.stride;
                    let elem = fmt.hw().1;
                    g31_linux::decode_raw_attr_bits(fmt, &buf[at..at + elem])
                        .map(|b| f32::from_bits(u32::from_le(b)))
                }
            };
        }
    }
    let mut raw = RawMesh {
        bufs,
        raw_indices,
        min_id,
        unique,
        attrs,
        n_attrs: n_attrs as u8,
        n_verts: verts.len(),
        indices_len: idx_src.len(),
        index_offset,
        input_bytes,
        compact: None,
    };
    raw.enable_compact();
    if !inline_staged
        && raw
            .compact
            .is_none_or(|c| usize::from(c.stride) >= n_attrs * 16)
    {
        return Ok(None);
    }
    match g31_linux::GeneralMesh::new_raw_with_mode(raw, first_tri, inline_staged) {
        Ok(mesh) => Ok(Some(Arc::new(mesh))),
        Err(e) if e.kind() == std::io::ErrorKind::OutOfMemory => Err(OUT_OF_MEMORY),
        Err(_) => Ok(None),
    }
}

/// Scan how many leading 6-index sequential quads exist in a `GL_UNSIGNED_SHORT`
/// EBO starting at byte 0 where every quad `q` uses the exact same local pattern
/// `pat[k] + 4*q` hitting all 4 vertices `{4q, 4q+1, 4q+2, 4q+3}`. Because every
/// quad has identical relative indices, any sub-range `start_quad..start_quad+n`
/// remaps to 0-based indices identical to `&ebo[0..n*12]`.
#[inline]
fn min_max_u16_le(slice: &[u8]) -> (u16, u16) {
    let mut min_id = u16::MAX;
    let mut max_id = 0u16;
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    if slice.len() >= 16 && (slice.as_ptr() as usize).is_multiple_of(2) {
        // SAFETY: `slice.as_ptr()` is 2-byte aligned and every 16-byte load is within `slice`.
        unsafe {
            use std::arch::aarch64::*;
            let mut vmin = vdupq_n_u16(u16::MAX);
            let mut vmax = vdupq_n_u16(0);
            while i + 16 <= slice.len() {
                let v = vld1q_u16(slice.as_ptr().add(i).cast::<u16>());
                vmin = vminq_u16(vmin, v);
                vmax = vmaxq_u16(vmax, v);
                i += 16;
            }
            min_id = vminvq_u16(vmin);
            max_id = vmaxvq_u16(vmax);
        }
    }
    for ch in slice[i..].as_chunks::<2>().0 {
        let v = u16::from_le_bytes(*ch);
        min_id = min_id.min(v);
        max_id = max_id.max(v);
    }
    (min_id, max_id)
}

fn scan_quad_ebo_limit(data: &[u8]) -> usize {
    let max_quads = (data.len() / 12).min(usize::from(u16::MAX) / 4);
    if max_quads == 0 {
        return 0;
    }
    let mut pat = [0u16; 6];
    let mut mask = 0u8;
    for k in 0..6 {
        let idx = u16::from_le_bytes([data[k * 2], data[k * 2 + 1]]);
        if idx >= 4 {
            return 0;
        }
        pat[k] = idx;
        mask |= 1u8 << idx;
    }
    if mask != 0b1111 {
        return 0;
    }
    let mut q = 1usize;
    while q < max_quads {
        let base = (q * 4) as u16;
        let off = q * 12;
        let mut ok = true;
        for (k, &p) in pat.iter().enumerate() {
            let idx = u16::from_le_bytes([data[off + k * 2], data[off + k * 2 + 1]]);
            if idx != base + p {
                ok = false;
                break;
            }
        }
        if !ok {
            break;
        }
        q += 1;
    }
    q
}

const U8_NORM_BITS: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        table[i] = (i as f32 / 255.0).to_bits();
        i += 1;
    }
    table
};

const I8_NORM_BITS: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let v = (i as u8 as i8 as f64) / 127.0;
        let clamped = if v < -1.0 { -1.0 } else { v };
        table[i] = (clamped as f32).to_bits();
        i += 1;
    }
    table
};

#[inline]
fn attr_stride_and_bounds(
    attr: &Attribute,
    elem_bytes: usize,
    max_id: usize,
    data_len: usize,
) -> Result<usize> {
    let stride = if attr.stride == 0 {
        elem_bytes
    } else {
        attr.stride
    };
    let end = attr
        .offset
        .checked_add(max_id.checked_mul(stride).ok_or(INVALID_OPERATION)?)
        .and_then(|v| v.checked_add(elem_bytes))
        .ok_or(INVALID_OPERATION)?;
    if end > data_len {
        return Err(INVALID_OPERATION);
    }
    Ok(stride)
}

use g31_linux::RawAttrFmt as FusedFmt;

#[derive(Clone, Copy)]
struct FusedSpec {
    fmt: FusedFmt,
    ptr: *const u8,
    stride: usize,
}

/// Single-pass sequential fused vertex packer for arbitrary `2..=8` attributes
/// mapped via [`gl_attr_to_raw_fmt`] so large dynamic meshes stream once
/// through L1/L2 instead of striding across `staged` `n_attrs` times.
#[allow(clippy::too_many_arguments)]
fn try_pack_fused_any(
    n_attrs: usize,
    enabled: &[bool; 8],
    constants: &[[f32; 4]; 8],
    attrs: &[Attribute; 8],
    slot_store: &[usize; 8],
    slices: &[&[u8]; 8],
    verts: SourceVerts<'_>,
    staged: &mut [std::mem::MaybeUninit<u8>],
) -> Result<bool> {
    const EXP_MASK: u32 = 0x7f80_0000;
    let max_id = verts.max_id();
    let mut specs = [FusedSpec {
        fmt: FusedFmt::Const([0; 4]),
        ptr: std::ptr::null(),
        stride: 0,
    }; 8];
    for s in 0..n_attrs {
        if !enabled[s] {
            specs[s].fmt = FusedFmt::Const(constants[s].map(|f| f.to_bits().to_le()));
            continue;
        }
        let attr = &attrs[s];
        let Some((fmt, elem_bytes)) =
            gl_attr_to_raw_fmt(attr.ty, attr.size, attr.normalized, attr.integer)
        else {
            return Ok(false);
        };
        let data = slices[slot_store[s]];
        let stride = attr_stride_and_bounds(attr, elem_bytes, max_id, data.len())?;
        specs[s] = FusedSpec {
            fmt,
            ptr: data.as_ptr().wrapping_add(attr.offset),
            stride,
        };
    }
    let one_bits = 1.0f32.to_bits().to_le();
    let mut dst = staged.as_mut_ptr().cast::<u32>();
    let mut ok = true;
    #[inline(always)]
    unsafe fn write_attr(spec: FusedSpec, q: *const u8, dst: *mut u32, one_bits: u32) -> bool {
        // SAFETY: caller verified bounds for `q` and 16 bytes at `dst`.
        unsafe {
            match spec.fmt {
                FusedFmt::F32_1 => {
                    let x = u32::from_le(q.cast::<u32>().read_unaligned());
                    dst.write_unaligned(x.to_le());
                    dst.add(1).write_unaligned(0);
                    dst.add(2).write_unaligned(0);
                    dst.add(3).write_unaligned(one_bits);
                    (x & EXP_MASK) != EXP_MASK
                }
                FusedFmt::F32_2 => {
                    let x = u32::from_le(q.cast::<u32>().read_unaligned());
                    let y = u32::from_le(q.add(4).cast::<u32>().read_unaligned());
                    dst.write_unaligned(x.to_le());
                    dst.add(1).write_unaligned(y.to_le());
                    dst.add(2).write_unaligned(0);
                    dst.add(3).write_unaligned(one_bits);
                    ((x & EXP_MASK) != EXP_MASK) & ((y & EXP_MASK) != EXP_MASK)
                }
                FusedFmt::F32_3 => {
                    let x = u32::from_le(q.cast::<u32>().read_unaligned());
                    let y = u32::from_le(q.add(4).cast::<u32>().read_unaligned());
                    let z = u32::from_le(q.add(8).cast::<u32>().read_unaligned());
                    dst.write_unaligned(x.to_le());
                    dst.add(1).write_unaligned(y.to_le());
                    dst.add(2).write_unaligned(z.to_le());
                    dst.add(3).write_unaligned(one_bits);
                    ((x & EXP_MASK) != EXP_MASK)
                        & ((y & EXP_MASK) != EXP_MASK)
                        & ((z & EXP_MASK) != EXP_MASK)
                }
                FusedFmt::F32_4 => {
                    let x = u32::from_le(q.cast::<u32>().read_unaligned());
                    let y = u32::from_le(q.add(4).cast::<u32>().read_unaligned());
                    let z = u32::from_le(q.add(8).cast::<u32>().read_unaligned());
                    let w = u32::from_le(q.add(12).cast::<u32>().read_unaligned());
                    dst.write_unaligned(x.to_le());
                    dst.add(1).write_unaligned(y.to_le());
                    dst.add(2).write_unaligned(z.to_le());
                    dst.add(3).write_unaligned(w.to_le());
                    ((x & EXP_MASK) != EXP_MASK)
                        & ((y & EXP_MASK) != EXP_MASK)
                        & ((z & EXP_MASK) != EXP_MASK)
                        & ((w & EXP_MASK) != EXP_MASK)
                }
                FusedFmt::U8N3 => {
                    dst.write_unaligned(U8_NORM_BITS[*q as usize].to_le());
                    dst.add(1)
                        .write_unaligned(U8_NORM_BITS[*q.add(1) as usize].to_le());
                    dst.add(2)
                        .write_unaligned(U8_NORM_BITS[*q.add(2) as usize].to_le());
                    dst.add(3).write_unaligned(one_bits);
                    true
                }
                FusedFmt::U8N4 => {
                    dst.write_unaligned(U8_NORM_BITS[*q as usize].to_le());
                    dst.add(1)
                        .write_unaligned(U8_NORM_BITS[*q.add(1) as usize].to_le());
                    dst.add(2)
                        .write_unaligned(U8_NORM_BITS[*q.add(2) as usize].to_le());
                    dst.add(3)
                        .write_unaligned(U8_NORM_BITS[*q.add(3) as usize].to_le());
                    true
                }
                FusedFmt::I8N3 => {
                    dst.write_unaligned(I8_NORM_BITS[*q as usize].to_le());
                    dst.add(1)
                        .write_unaligned(I8_NORM_BITS[*q.add(1) as usize].to_le());
                    dst.add(2)
                        .write_unaligned(I8_NORM_BITS[*q.add(2) as usize].to_le());
                    dst.add(3).write_unaligned(one_bits);
                    true
                }
                FusedFmt::I8N4 => {
                    dst.write_unaligned(I8_NORM_BITS[*q as usize].to_le());
                    dst.add(1)
                        .write_unaligned(I8_NORM_BITS[*q.add(1) as usize].to_le());
                    dst.add(2)
                        .write_unaligned(I8_NORM_BITS[*q.add(2) as usize].to_le());
                    dst.add(3)
                        .write_unaligned(I8_NORM_BITS[*q.add(3) as usize].to_le());
                    true
                }
                FusedFmt::Const(c) => {
                    dst.write_unaligned(c[0]);
                    dst.add(1).write_unaligned(c[1]);
                    dst.add(2).write_unaligned(c[2]);
                    dst.add(3).write_unaligned(c[3]);
                    true
                }
                other => {
                    let slice = std::slice::from_raw_parts(q, other.hw().1);
                    let w = g31_linux::decode_raw_attr_bits(other, slice);
                    dst.write_unaligned(w[0]);
                    dst.add(1).write_unaligned(w[1]);
                    dst.add(2).write_unaligned(w[2]);
                    dst.add(3).write_unaligned(w[3]);
                    if other.is_integer() {
                        true
                    } else {
                        ((u32::from_le(w[0]) & EXP_MASK) != EXP_MASK)
                            & ((u32::from_le(w[1]) & EXP_MASK) != EXP_MASK)
                            & ((u32::from_le(w[2]) & EXP_MASK) != EXP_MASK)
                            & ((u32::from_le(w[3]) & EXP_MASK) != EXP_MASK)
                    }
                }
            }
        }
    }
    // Branchless fast paths for common 6-attribute skinned layouts:
    //  - (F32×3, F32×3, F32×2, U8N×4, U8N×4, U8N×4)
    //  - (F32×3, I8N×4, F32×2, U8N×4, U8N×4, U8N×4)
    if n_attrs == 6
        && matches!(
            [
                specs[0].fmt,
                specs[2].fmt,
                specs[3].fmt,
                specs[4].fmt,
                specs[5].fmt,
            ],
            [
                FusedFmt::F32_3,
                FusedFmt::F32_2,
                FusedFmt::U8N4,
                FusedFmt::U8N4,
                FusedFmt::U8N4,
            ]
        )
        && matches!(specs[1].fmt, FusedFmt::F32_3 | FusedFmt::I8N4)
    {
        let i8_nrm = matches!(specs[1].fmt, FusedFmt::I8N4);
        let (s0, s1, s2, s3, s4, s5) = (
            specs[0].stride,
            specs[1].stride,
            specs[2].stride,
            specs[3].stride,
            specs[4].stride,
            specs[5].stride,
        );
        #[inline(always)]
        unsafe fn pack_skin6_f32(
            p0: *const u8,
            p1: *const u8,
            p2: *const u8,
            p3: *const u8,
            p4: *const u8,
            p5: *const u8,
            dst: *mut u32,
            one_bits: u32,
        ) -> bool {
            const EXP_MASK: u32 = 0x7f80_0000;
            // SAFETY: caller verified bounds for all 6 attribute pointers and 96B at `dst`.
            unsafe {
                let x0 = p0.cast::<u32>().read_unaligned();
                let y0 = p0.add(4).cast::<u32>().read_unaligned();
                let z0 = p0.add(8).cast::<u32>().read_unaligned();
                let x1 = p1.cast::<u32>().read_unaligned();
                let y1 = p1.add(4).cast::<u32>().read_unaligned();
                let z1 = p1.add(8).cast::<u32>().read_unaligned();
                let x2 = p2.cast::<u32>().read_unaligned();
                let y2 = p2.add(4).cast::<u32>().read_unaligned();
                let ok = ((u32::from_le(x0) & EXP_MASK) != EXP_MASK)
                    & ((u32::from_le(y0) & EXP_MASK) != EXP_MASK)
                    & ((u32::from_le(z0) & EXP_MASK) != EXP_MASK)
                    & ((u32::from_le(x1) & EXP_MASK) != EXP_MASK)
                    & ((u32::from_le(y1) & EXP_MASK) != EXP_MASK)
                    & ((u32::from_le(z1) & EXP_MASK) != EXP_MASK)
                    & ((u32::from_le(x2) & EXP_MASK) != EXP_MASK)
                    & ((u32::from_le(y2) & EXP_MASK) != EXP_MASK);
                dst.write_unaligned(x0);
                dst.add(1).write_unaligned(y0);
                dst.add(2).write_unaligned(z0);
                dst.add(3).write_unaligned(one_bits);
                dst.add(4).write_unaligned(x1);
                dst.add(5).write_unaligned(y1);
                dst.add(6).write_unaligned(z1);
                dst.add(7).write_unaligned(one_bits);
                dst.add(8).write_unaligned(x2);
                dst.add(9).write_unaligned(y2);
                dst.add(10).write_unaligned(0);
                dst.add(11).write_unaligned(one_bits);
                dst.add(12)
                    .write_unaligned(U8_NORM_BITS[*p3 as usize].to_le());
                dst.add(13)
                    .write_unaligned(U8_NORM_BITS[*p3.add(1) as usize].to_le());
                dst.add(14)
                    .write_unaligned(U8_NORM_BITS[*p3.add(2) as usize].to_le());
                dst.add(15)
                    .write_unaligned(U8_NORM_BITS[*p3.add(3) as usize].to_le());
                dst.add(16)
                    .write_unaligned(U8_NORM_BITS[*p4 as usize].to_le());
                dst.add(17)
                    .write_unaligned(U8_NORM_BITS[*p4.add(1) as usize].to_le());
                dst.add(18)
                    .write_unaligned(U8_NORM_BITS[*p4.add(2) as usize].to_le());
                dst.add(19)
                    .write_unaligned(U8_NORM_BITS[*p4.add(3) as usize].to_le());
                dst.add(20)
                    .write_unaligned(U8_NORM_BITS[*p5 as usize].to_le());
                dst.add(21)
                    .write_unaligned(U8_NORM_BITS[*p5.add(1) as usize].to_le());
                dst.add(22)
                    .write_unaligned(U8_NORM_BITS[*p5.add(2) as usize].to_le());
                dst.add(23)
                    .write_unaligned(U8_NORM_BITS[*p5.add(3) as usize].to_le());
                ok
            }
        }
        #[inline(always)]
        unsafe fn pack_skin6_i8(
            p0: *const u8,
            p1: *const u8,
            p2: *const u8,
            p3: *const u8,
            p4: *const u8,
            p5: *const u8,
            dst: *mut u32,
            one_bits: u32,
        ) -> bool {
            const EXP_MASK: u32 = 0x7f80_0000;
            // SAFETY: caller verified bounds for all 6 attribute pointers and 96B at `dst`.
            unsafe {
                let x0 = p0.cast::<u32>().read_unaligned();
                let y0 = p0.add(4).cast::<u32>().read_unaligned();
                let z0 = p0.add(8).cast::<u32>().read_unaligned();
                let x2 = p2.cast::<u32>().read_unaligned();
                let y2 = p2.add(4).cast::<u32>().read_unaligned();
                let ok = ((u32::from_le(x0) & EXP_MASK) != EXP_MASK)
                    & ((u32::from_le(y0) & EXP_MASK) != EXP_MASK)
                    & ((u32::from_le(z0) & EXP_MASK) != EXP_MASK)
                    & ((u32::from_le(x2) & EXP_MASK) != EXP_MASK)
                    & ((u32::from_le(y2) & EXP_MASK) != EXP_MASK);
                dst.write_unaligned(x0);
                dst.add(1).write_unaligned(y0);
                dst.add(2).write_unaligned(z0);
                dst.add(3).write_unaligned(one_bits);
                dst.add(4)
                    .write_unaligned(I8_NORM_BITS[*p1 as usize].to_le());
                dst.add(5)
                    .write_unaligned(I8_NORM_BITS[*p1.add(1) as usize].to_le());
                dst.add(6)
                    .write_unaligned(I8_NORM_BITS[*p1.add(2) as usize].to_le());
                dst.add(7)
                    .write_unaligned(I8_NORM_BITS[*p1.add(3) as usize].to_le());
                dst.add(8).write_unaligned(x2);
                dst.add(9).write_unaligned(y2);
                dst.add(10).write_unaligned(0);
                dst.add(11).write_unaligned(one_bits);
                dst.add(12)
                    .write_unaligned(U8_NORM_BITS[*p3 as usize].to_le());
                dst.add(13)
                    .write_unaligned(U8_NORM_BITS[*p3.add(1) as usize].to_le());
                dst.add(14)
                    .write_unaligned(U8_NORM_BITS[*p3.add(2) as usize].to_le());
                dst.add(15)
                    .write_unaligned(U8_NORM_BITS[*p3.add(3) as usize].to_le());
                dst.add(16)
                    .write_unaligned(U8_NORM_BITS[*p4 as usize].to_le());
                dst.add(17)
                    .write_unaligned(U8_NORM_BITS[*p4.add(1) as usize].to_le());
                dst.add(18)
                    .write_unaligned(U8_NORM_BITS[*p4.add(2) as usize].to_le());
                dst.add(19)
                    .write_unaligned(U8_NORM_BITS[*p4.add(3) as usize].to_le());
                dst.add(20)
                    .write_unaligned(U8_NORM_BITS[*p5 as usize].to_le());
                dst.add(21)
                    .write_unaligned(U8_NORM_BITS[*p5.add(1) as usize].to_le());
                dst.add(22)
                    .write_unaligned(U8_NORM_BITS[*p5.add(2) as usize].to_le());
                dst.add(23)
                    .write_unaligned(U8_NORM_BITS[*p5.add(3) as usize].to_le());
                ok
            }
        }
        // SAFETY: bounds verified above for all ids <= max_id.
        unsafe {
            match (i8_nrm, verts) {
                (false, SourceVerts::Contiguous { base, count }) => {
                    let mut p0 = specs[0].ptr.add(base * s0);
                    let mut p1 = specs[1].ptr.add(base * s1);
                    let mut p2 = specs[2].ptr.add(base * s2);
                    let mut p3 = specs[3].ptr.add(base * s3);
                    let mut p4 = specs[4].ptr.add(base * s4);
                    let mut p5 = specs[5].ptr.add(base * s5);
                    for _ in 0..count {
                        ok &= pack_skin6_f32(p0, p1, p2, p3, p4, p5, dst, one_bits);
                        p0 = p0.wrapping_add(s0);
                        p1 = p1.wrapping_add(s1);
                        p2 = p2.wrapping_add(s2);
                        p3 = p3.wrapping_add(s3);
                        p4 = p4.wrapping_add(s4);
                        p5 = p5.wrapping_add(s5);
                        dst = dst.add(24);
                    }
                }
                (false, SourceVerts::Indexed(unique, _)) => {
                    let (b0, b1, b2, b3, b4, b5) = (
                        specs[0].ptr,
                        specs[1].ptr,
                        specs[2].ptr,
                        specs[3].ptr,
                        specs[4].ptr,
                        specs[5].ptr,
                    );
                    for &id in unique {
                        ok &= pack_skin6_f32(
                            b0.wrapping_add(id * s0),
                            b1.wrapping_add(id * s1),
                            b2.wrapping_add(id * s2),
                            b3.wrapping_add(id * s3),
                            b4.wrapping_add(id * s4),
                            b5.wrapping_add(id * s5),
                            dst,
                            one_bits,
                        );
                        dst = dst.add(24);
                    }
                }
                (true, SourceVerts::Contiguous { base, count }) => {
                    let mut p0 = specs[0].ptr.add(base * s0);
                    let mut p1 = specs[1].ptr.add(base * s1);
                    let mut p2 = specs[2].ptr.add(base * s2);
                    let mut p3 = specs[3].ptr.add(base * s3);
                    let mut p4 = specs[4].ptr.add(base * s4);
                    let mut p5 = specs[5].ptr.add(base * s5);
                    for _ in 0..count {
                        ok &= pack_skin6_i8(p0, p1, p2, p3, p4, p5, dst, one_bits);
                        p0 = p0.wrapping_add(s0);
                        p1 = p1.wrapping_add(s1);
                        p2 = p2.wrapping_add(s2);
                        p3 = p3.wrapping_add(s3);
                        p4 = p4.wrapping_add(s4);
                        p5 = p5.wrapping_add(s5);
                        dst = dst.add(24);
                    }
                }
                (true, SourceVerts::Indexed(unique, _)) => {
                    let (b0, b1, b2, b3, b4, b5) = (
                        specs[0].ptr,
                        specs[1].ptr,
                        specs[2].ptr,
                        specs[3].ptr,
                        specs[4].ptr,
                        specs[5].ptr,
                    );
                    for &id in unique {
                        ok &= pack_skin6_i8(
                            b0.wrapping_add(id * s0),
                            b1.wrapping_add(id * s1),
                            b2.wrapping_add(id * s2),
                            b3.wrapping_add(id * s3),
                            b4.wrapping_add(id * s4),
                            b5.wrapping_add(id * s5),
                            dst,
                            one_bits,
                        );
                        dst = dst.add(24);
                    }
                }
            }
        }
        return if ok { Ok(true) } else { Err(INVALID_OPERATION) };
    }
    let active = &mut specs[..n_attrs];
    // SAFETY: bounds verified above for all ids <= max_id; staged holds `n_verts * n_attrs * 16`.
    unsafe {
        match verts {
            SourceVerts::Contiguous { base, count } => {
                for spec in active.iter_mut() {
                    if !matches!(spec.fmt, FusedFmt::Const(_)) {
                        spec.ptr = spec.ptr.add(base * spec.stride);
                    }
                }
                for _ in 0..count {
                    for spec in active.iter_mut() {
                        ok &= write_attr(*spec, spec.ptr, dst, one_bits);
                        spec.ptr = spec.ptr.wrapping_add(spec.stride);
                        dst = dst.add(4);
                    }
                }
            }
            SourceVerts::Indexed(unique, _) => {
                for &id in unique {
                    for &spec in active.iter() {
                        let q = spec.ptr.wrapping_add(id * spec.stride);
                        ok &= write_attr(spec, q, dst, one_bits);
                        dst = dst.add(4);
                    }
                }
            }
        }
    }
    if !ok {
        return Err(INVALID_OPERATION);
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn try_pack_fused_4(
    a0: &Attribute,
    d0: &[u8],
    a1: &Attribute,
    d1: &[u8],
    a2: &Attribute,
    d2: &[u8],
    a3: &Attribute,
    d3: &[u8],
    verts: SourceVerts<'_>,
    staged: &mut [std::mem::MaybeUninit<u8>],
) -> Result<bool> {
    const EXP_MASK: u32 = 0x7f80_0000;
    let one_bits = 1.0f32.to_bits().to_le();
    let is_pos_uv_nrm_col = a0.ty == FLOAT
        && a0.size == 3
        && a1.ty == FLOAT
        && a1.size == 2
        && a2.ty == FLOAT
        && a2.size == 3
        && a3.ty == 0x1401
        && a3.size == 4
        && a3.normalized;
    if !is_pos_uv_nrm_col {
        return Ok(false);
    }
    let max_id = verts.max_id();
    let s0 = attr_stride_and_bounds(a0, 12, max_id, d0.len())?;
    let s1 = attr_stride_and_bounds(a1, 8, max_id, d1.len())?;
    let s2 = attr_stride_and_bounds(a2, 12, max_id, d2.len())?;
    let s3 = attr_stride_and_bounds(a3, 4, max_id, d3.len())?;
    let p0 = d0.as_ptr().wrapping_add(a0.offset);
    let p1 = d1.as_ptr().wrapping_add(a1.offset);
    let p2 = d2.as_ptr().wrapping_add(a2.offset);
    let p3 = d3.as_ptr().wrapping_add(a3.offset);
    let mut dst = staged.as_mut_ptr().cast::<u32>();
    let mut ok = true;
    // SAFETY: bounds verified above for all ids <= max_id; staged has >= n_verts * 64 bytes.
    unsafe {
        match verts {
            SourceVerts::Contiguous { base, count } => {
                let mut q0 = p0.add(base * s0);
                let mut q1 = p1.add(base * s1);
                let mut q2 = p2.add(base * s2);
                let mut q3 = p3.add(base * s3);
                for _ in 0..count {
                    let x = u32::from_le(q0.cast::<u32>().read_unaligned());
                    let y = u32::from_le(q0.add(4).cast::<u32>().read_unaligned());
                    let z = u32::from_le(q0.add(8).cast::<u32>().read_unaligned());
                    let u = u32::from_le(q1.cast::<u32>().read_unaligned());
                    let v = u32::from_le(q1.add(4).cast::<u32>().read_unaligned());
                    let nx = u32::from_le(q2.cast::<u32>().read_unaligned());
                    let ny = u32::from_le(q2.add(4).cast::<u32>().read_unaligned());
                    let nz = u32::from_le(q2.add(8).cast::<u32>().read_unaligned());
                    let px = q3.cast::<[u8; 4]>().read();
                    ok &= (x & EXP_MASK) != EXP_MASK
                        && (y & EXP_MASK) != EXP_MASK
                        && (z & EXP_MASK) != EXP_MASK
                        && (u & EXP_MASK) != EXP_MASK
                        && (v & EXP_MASK) != EXP_MASK
                        && (nx & EXP_MASK) != EXP_MASK
                        && (ny & EXP_MASK) != EXP_MASK
                        && (nz & EXP_MASK) != EXP_MASK;
                    dst.write_unaligned(x.to_le());
                    dst.add(1).write_unaligned(y.to_le());
                    dst.add(2).write_unaligned(z.to_le());
                    dst.add(3).write_unaligned(one_bits);
                    dst.add(4).write_unaligned(u.to_le());
                    dst.add(5).write_unaligned(v.to_le());
                    dst.add(6).write_unaligned(0);
                    dst.add(7).write_unaligned(one_bits);
                    dst.add(8).write_unaligned(nx.to_le());
                    dst.add(9).write_unaligned(ny.to_le());
                    dst.add(10).write_unaligned(nz.to_le());
                    dst.add(11).write_unaligned(one_bits);
                    dst.add(12)
                        .write_unaligned(U8_NORM_BITS[px[0] as usize].to_le());
                    dst.add(13)
                        .write_unaligned(U8_NORM_BITS[px[1] as usize].to_le());
                    dst.add(14)
                        .write_unaligned(U8_NORM_BITS[px[2] as usize].to_le());
                    dst.add(15)
                        .write_unaligned(U8_NORM_BITS[px[3] as usize].to_le());
                    q0 = q0.add(s0);
                    q1 = q1.add(s1);
                    q2 = q2.add(s2);
                    q3 = q3.add(s3);
                    dst = dst.add(16);
                }
            }
            SourceVerts::Indexed(unique, _) => {
                for &id in unique {
                    let q0 = p0.add(id * s0);
                    let q1 = p1.add(id * s1);
                    let q2 = p2.add(id * s2);
                    let q3 = p3.add(id * s3);
                    let x = u32::from_le(q0.cast::<u32>().read_unaligned());
                    let y = u32::from_le(q0.add(4).cast::<u32>().read_unaligned());
                    let z = u32::from_le(q0.add(8).cast::<u32>().read_unaligned());
                    let u = u32::from_le(q1.cast::<u32>().read_unaligned());
                    let v = u32::from_le(q1.add(4).cast::<u32>().read_unaligned());
                    let nx = u32::from_le(q2.cast::<u32>().read_unaligned());
                    let ny = u32::from_le(q2.add(4).cast::<u32>().read_unaligned());
                    let nz = u32::from_le(q2.add(8).cast::<u32>().read_unaligned());
                    let px = q3.cast::<[u8; 4]>().read();
                    ok &= (x & EXP_MASK) != EXP_MASK
                        && (y & EXP_MASK) != EXP_MASK
                        && (z & EXP_MASK) != EXP_MASK
                        && (u & EXP_MASK) != EXP_MASK
                        && (v & EXP_MASK) != EXP_MASK
                        && (nx & EXP_MASK) != EXP_MASK
                        && (ny & EXP_MASK) != EXP_MASK
                        && (nz & EXP_MASK) != EXP_MASK;
                    dst.write_unaligned(x.to_le());
                    dst.add(1).write_unaligned(y.to_le());
                    dst.add(2).write_unaligned(z.to_le());
                    dst.add(3).write_unaligned(one_bits);
                    dst.add(4).write_unaligned(u.to_le());
                    dst.add(5).write_unaligned(v.to_le());
                    dst.add(6).write_unaligned(0);
                    dst.add(7).write_unaligned(one_bits);
                    dst.add(8).write_unaligned(nx.to_le());
                    dst.add(9).write_unaligned(ny.to_le());
                    dst.add(10).write_unaligned(nz.to_le());
                    dst.add(11).write_unaligned(one_bits);
                    dst.add(12)
                        .write_unaligned(U8_NORM_BITS[px[0] as usize].to_le());
                    dst.add(13)
                        .write_unaligned(U8_NORM_BITS[px[1] as usize].to_le());
                    dst.add(14)
                        .write_unaligned(U8_NORM_BITS[px[2] as usize].to_le());
                    dst.add(15)
                        .write_unaligned(U8_NORM_BITS[px[3] as usize].to_le());
                    dst = dst.add(16);
                }
            }
        }
    }
    if !ok {
        return Err(INVALID_OPERATION);
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn try_pack_fused_3(
    a0: &Attribute,
    d0: &[u8],
    a1: &Attribute,
    d1: &[u8],
    a2: &Attribute,
    d2: &[u8],
    verts: SourceVerts<'_>,
    staged: &mut [std::mem::MaybeUninit<u8>],
) -> Result<bool> {
    const EXP_MASK: u32 = 0x7f80_0000;
    let one_bits = 1.0f32.to_bits().to_le();
    let max_id = verts.max_id();
    let is_pos_uv_col = a0.ty == FLOAT
        && (a0.size == 3 || a0.size == 4)
        && a1.ty == FLOAT
        && (a1.size == 2 || a1.size == 3)
        && a2.ty == 0x1401
        && a2.size == 4
        && a2.normalized;
    let is_pos_nrm_uv = a0.ty == FLOAT
        && a0.size == 3
        && a1.ty == FLOAT
        && a1.size == 3
        && a2.ty == FLOAT
        && a2.size == 2;
    if !is_pos_uv_col && !is_pos_nrm_uv {
        return Ok(false);
    }
    let s0 = attr_stride_and_bounds(a0, (a0.size as usize) * 4, max_id, d0.len())?;
    let s1 = attr_stride_and_bounds(a1, (a1.size as usize) * 4, max_id, d1.len())?;
    let s2 = attr_stride_and_bounds(a2, if is_pos_uv_col { 4 } else { 8 }, max_id, d2.len())?;
    let p0 = d0.as_ptr().wrapping_add(a0.offset);
    let p1 = d1.as_ptr().wrapping_add(a1.offset);
    let p2 = d2.as_ptr().wrapping_add(a2.offset);
    let mut dst = staged.as_mut_ptr().cast::<u32>();
    let mut ok = true;
    // SAFETY: bounds verified above for all ids <= max_id; staged has >= n_verts * 48 bytes.
    unsafe {
        if is_pos_uv_col {
            let a0_is4 = a0.size == 4;
            let a1_is3 = a1.size == 3;
            match verts {
                SourceVerts::Contiguous { base, count } => {
                    let mut q0 = p0.add(base * s0);
                    let mut q1 = p1.add(base * s1);
                    let mut q2 = p2.add(base * s2);
                    for _ in 0..count {
                        let x = u32::from_le(q0.cast::<u32>().read_unaligned());
                        let y = u32::from_le(q0.add(4).cast::<u32>().read_unaligned());
                        let z = u32::from_le(q0.add(8).cast::<u32>().read_unaligned());
                        let w = if a0_is4 {
                            u32::from_le(q0.add(12).cast::<u32>().read_unaligned())
                        } else {
                            0x3f80_0000
                        };
                        let u = u32::from_le(q1.cast::<u32>().read_unaligned());
                        let v = u32::from_le(q1.add(4).cast::<u32>().read_unaligned());
                        let t = if a1_is3 {
                            u32::from_le(q1.add(8).cast::<u32>().read_unaligned())
                        } else {
                            0
                        };
                        let px = q2.cast::<[u8; 4]>().read();
                        ok &= (x & EXP_MASK) != EXP_MASK
                            && (y & EXP_MASK) != EXP_MASK
                            && (z & EXP_MASK) != EXP_MASK
                            && (w & EXP_MASK) != EXP_MASK
                            && (u & EXP_MASK) != EXP_MASK
                            && (v & EXP_MASK) != EXP_MASK
                            && (t & EXP_MASK) != EXP_MASK;
                        dst.write_unaligned(x.to_le());
                        dst.add(1).write_unaligned(y.to_le());
                        dst.add(2).write_unaligned(z.to_le());
                        dst.add(3).write_unaligned(w.to_le());
                        dst.add(4).write_unaligned(u.to_le());
                        dst.add(5).write_unaligned(v.to_le());
                        dst.add(6).write_unaligned(t.to_le());
                        dst.add(7).write_unaligned(one_bits);
                        dst.add(8)
                            .write_unaligned(U8_NORM_BITS[px[0] as usize].to_le());
                        dst.add(9)
                            .write_unaligned(U8_NORM_BITS[px[1] as usize].to_le());
                        dst.add(10)
                            .write_unaligned(U8_NORM_BITS[px[2] as usize].to_le());
                        dst.add(11)
                            .write_unaligned(U8_NORM_BITS[px[3] as usize].to_le());
                        q0 = q0.add(s0);
                        q1 = q1.add(s1);
                        q2 = q2.add(s2);
                        dst = dst.add(12);
                    }
                }
                SourceVerts::Indexed(unique, _) => {
                    for &id in unique {
                        let q0 = p0.add(id * s0);
                        let q1 = p1.add(id * s1);
                        let q2 = p2.add(id * s2);
                        let x = u32::from_le(q0.cast::<u32>().read_unaligned());
                        let y = u32::from_le(q0.add(4).cast::<u32>().read_unaligned());
                        let z = u32::from_le(q0.add(8).cast::<u32>().read_unaligned());
                        let w = if a0_is4 {
                            u32::from_le(q0.add(12).cast::<u32>().read_unaligned())
                        } else {
                            0x3f80_0000
                        };
                        let u = u32::from_le(q1.cast::<u32>().read_unaligned());
                        let v = u32::from_le(q1.add(4).cast::<u32>().read_unaligned());
                        let t = if a1_is3 {
                            u32::from_le(q1.add(8).cast::<u32>().read_unaligned())
                        } else {
                            0
                        };
                        let px = q2.cast::<[u8; 4]>().read();
                        ok &= (x & EXP_MASK) != EXP_MASK
                            && (y & EXP_MASK) != EXP_MASK
                            && (z & EXP_MASK) != EXP_MASK
                            && (w & EXP_MASK) != EXP_MASK
                            && (u & EXP_MASK) != EXP_MASK
                            && (v & EXP_MASK) != EXP_MASK
                            && (t & EXP_MASK) != EXP_MASK;
                        dst.write_unaligned(x.to_le());
                        dst.add(1).write_unaligned(y.to_le());
                        dst.add(2).write_unaligned(z.to_le());
                        dst.add(3).write_unaligned(w.to_le());
                        dst.add(4).write_unaligned(u.to_le());
                        dst.add(5).write_unaligned(v.to_le());
                        dst.add(6).write_unaligned(t.to_le());
                        dst.add(7).write_unaligned(one_bits);
                        dst.add(8)
                            .write_unaligned(U8_NORM_BITS[px[0] as usize].to_le());
                        dst.add(9)
                            .write_unaligned(U8_NORM_BITS[px[1] as usize].to_le());
                        dst.add(10)
                            .write_unaligned(U8_NORM_BITS[px[2] as usize].to_le());
                        dst.add(11)
                            .write_unaligned(U8_NORM_BITS[px[3] as usize].to_le());
                        dst = dst.add(12);
                    }
                }
            }
        } else {
            match verts {
                SourceVerts::Contiguous { base, count } => {
                    let mut q0 = p0.add(base * s0);
                    let mut q1 = p1.add(base * s1);
                    let mut q2 = p2.add(base * s2);
                    for _ in 0..count {
                        let x = u32::from_le(q0.cast::<u32>().read_unaligned());
                        let y = u32::from_le(q0.add(4).cast::<u32>().read_unaligned());
                        let z = u32::from_le(q0.add(8).cast::<u32>().read_unaligned());
                        let nx = u32::from_le(q1.cast::<u32>().read_unaligned());
                        let ny = u32::from_le(q1.add(4).cast::<u32>().read_unaligned());
                        let nz = u32::from_le(q1.add(8).cast::<u32>().read_unaligned());
                        let u = u32::from_le(q2.cast::<u32>().read_unaligned());
                        let v = u32::from_le(q2.add(4).cast::<u32>().read_unaligned());
                        ok &= (x & EXP_MASK) != EXP_MASK
                            && (y & EXP_MASK) != EXP_MASK
                            && (z & EXP_MASK) != EXP_MASK
                            && (nx & EXP_MASK) != EXP_MASK
                            && (ny & EXP_MASK) != EXP_MASK
                            && (nz & EXP_MASK) != EXP_MASK
                            && (u & EXP_MASK) != EXP_MASK
                            && (v & EXP_MASK) != EXP_MASK;
                        dst.write_unaligned(x.to_le());
                        dst.add(1).write_unaligned(y.to_le());
                        dst.add(2).write_unaligned(z.to_le());
                        dst.add(3).write_unaligned(one_bits);
                        dst.add(4).write_unaligned(nx.to_le());
                        dst.add(5).write_unaligned(ny.to_le());
                        dst.add(6).write_unaligned(nz.to_le());
                        dst.add(7).write_unaligned(one_bits);
                        dst.add(8).write_unaligned(u.to_le());
                        dst.add(9).write_unaligned(v.to_le());
                        dst.add(10).write_unaligned(0);
                        dst.add(11).write_unaligned(one_bits);
                        q0 = q0.add(s0);
                        q1 = q1.add(s1);
                        q2 = q2.add(s2);
                        dst = dst.add(12);
                    }
                }
                SourceVerts::Indexed(unique, _) => {
                    for &id in unique {
                        let q0 = p0.add(id * s0);
                        let q1 = p1.add(id * s1);
                        let q2 = p2.add(id * s2);
                        let x = u32::from_le(q0.cast::<u32>().read_unaligned());
                        let y = u32::from_le(q0.add(4).cast::<u32>().read_unaligned());
                        let z = u32::from_le(q0.add(8).cast::<u32>().read_unaligned());
                        let nx = u32::from_le(q1.cast::<u32>().read_unaligned());
                        let ny = u32::from_le(q1.add(4).cast::<u32>().read_unaligned());
                        let nz = u32::from_le(q1.add(8).cast::<u32>().read_unaligned());
                        let u = u32::from_le(q2.cast::<u32>().read_unaligned());
                        let v = u32::from_le(q2.add(4).cast::<u32>().read_unaligned());
                        ok &= (x & EXP_MASK) != EXP_MASK
                            && (y & EXP_MASK) != EXP_MASK
                            && (z & EXP_MASK) != EXP_MASK
                            && (nx & EXP_MASK) != EXP_MASK
                            && (ny & EXP_MASK) != EXP_MASK
                            && (nz & EXP_MASK) != EXP_MASK
                            && (u & EXP_MASK) != EXP_MASK
                            && (v & EXP_MASK) != EXP_MASK;
                        dst.write_unaligned(x.to_le());
                        dst.add(1).write_unaligned(y.to_le());
                        dst.add(2).write_unaligned(z.to_le());
                        dst.add(3).write_unaligned(one_bits);
                        dst.add(4).write_unaligned(nx.to_le());
                        dst.add(5).write_unaligned(ny.to_le());
                        dst.add(6).write_unaligned(nz.to_le());
                        dst.add(7).write_unaligned(one_bits);
                        dst.add(8).write_unaligned(u.to_le());
                        dst.add(9).write_unaligned(v.to_le());
                        dst.add(10).write_unaligned(0);
                        dst.add(11).write_unaligned(one_bits);
                        dst = dst.add(12);
                    }
                }
            }
        }
    }
    if !ok {
        return Err(INVALID_OPERATION);
    }
    Ok(true)
}

fn try_pack_fused_2(
    a0: &Attribute,
    d0: &[u8],
    a1: &Attribute,
    d1: &[u8],
    verts: SourceVerts<'_>,
    staged: &mut [std::mem::MaybeUninit<u8>],
) -> Result<bool> {
    const EXP_MASK: u32 = 0x7f80_0000;
    let one_bits = 1.0f32.to_bits().to_le();
    let is_pos_col = a0.ty == FLOAT
        && (a0.size == 3 || a0.size == 4)
        && a1.ty == 0x1401
        && a1.size == 4
        && a1.normalized;
    let is_float_pair = a0.ty == FLOAT
        && (2..=4).contains(&a0.size)
        && a1.ty == FLOAT
        && (2..=4).contains(&a1.size);
    if !is_pos_col && !is_float_pair {
        return Ok(false);
    }
    let max_id = verts.max_id();
    let b0 = (a0.size as usize) * 4;
    let b1 = if is_pos_col {
        4
    } else {
        (a1.size as usize) * 4
    };
    let s0 = attr_stride_and_bounds(a0, b0, max_id, d0.len())?;
    let s1 = attr_stride_and_bounds(a1, b1, max_id, d1.len())?;
    let p0 = d0.as_ptr().wrapping_add(a0.offset);
    let p1 = d1.as_ptr().wrapping_add(a1.offset);
    let mut dst = staged.as_mut_ptr().cast::<u32>();
    let mut ok = true;
    // SAFETY: bounds verified above for all ids <= max_id; staged has >= n_verts * 32 bytes.
    unsafe {
        if is_pos_col {
            let a0_is4 = a0.size == 4;
            match verts {
                SourceVerts::Contiguous { base, count } => {
                    let mut q0 = p0.add(base * s0);
                    let mut q1 = p1.add(base * s1);
                    for _ in 0..count {
                        let x = u32::from_le(q0.cast::<u32>().read_unaligned());
                        let y = u32::from_le(q0.add(4).cast::<u32>().read_unaligned());
                        let z = u32::from_le(q0.add(8).cast::<u32>().read_unaligned());
                        let w = if a0_is4 {
                            u32::from_le(q0.add(12).cast::<u32>().read_unaligned())
                        } else {
                            0x3f80_0000
                        };
                        let px = q1.cast::<[u8; 4]>().read();
                        ok &= (x & EXP_MASK) != EXP_MASK
                            && (y & EXP_MASK) != EXP_MASK
                            && (z & EXP_MASK) != EXP_MASK
                            && (w & EXP_MASK) != EXP_MASK;
                        dst.write_unaligned(x.to_le());
                        dst.add(1).write_unaligned(y.to_le());
                        dst.add(2).write_unaligned(z.to_le());
                        dst.add(3).write_unaligned(w.to_le());
                        dst.add(4)
                            .write_unaligned(U8_NORM_BITS[px[0] as usize].to_le());
                        dst.add(5)
                            .write_unaligned(U8_NORM_BITS[px[1] as usize].to_le());
                        dst.add(6)
                            .write_unaligned(U8_NORM_BITS[px[2] as usize].to_le());
                        dst.add(7)
                            .write_unaligned(U8_NORM_BITS[px[3] as usize].to_le());
                        q0 = q0.add(s0);
                        q1 = q1.add(s1);
                        dst = dst.add(8);
                    }
                }
                SourceVerts::Indexed(unique, _) => {
                    for &id in unique {
                        let q0 = p0.add(id * s0);
                        let q1 = p1.add(id * s1);
                        let x = u32::from_le(q0.cast::<u32>().read_unaligned());
                        let y = u32::from_le(q0.add(4).cast::<u32>().read_unaligned());
                        let z = u32::from_le(q0.add(8).cast::<u32>().read_unaligned());
                        let w = if a0_is4 {
                            u32::from_le(q0.add(12).cast::<u32>().read_unaligned())
                        } else {
                            0x3f80_0000
                        };
                        let px = q1.cast::<[u8; 4]>().read();
                        ok &= (x & EXP_MASK) != EXP_MASK
                            && (y & EXP_MASK) != EXP_MASK
                            && (z & EXP_MASK) != EXP_MASK
                            && (w & EXP_MASK) != EXP_MASK;
                        dst.write_unaligned(x.to_le());
                        dst.add(1).write_unaligned(y.to_le());
                        dst.add(2).write_unaligned(z.to_le());
                        dst.add(3).write_unaligned(w.to_le());
                        dst.add(4)
                            .write_unaligned(U8_NORM_BITS[px[0] as usize].to_le());
                        dst.add(5)
                            .write_unaligned(U8_NORM_BITS[px[1] as usize].to_le());
                        dst.add(6)
                            .write_unaligned(U8_NORM_BITS[px[2] as usize].to_le());
                        dst.add(7)
                            .write_unaligned(U8_NORM_BITS[px[3] as usize].to_le());
                        dst = dst.add(8);
                    }
                }
            }
        } else {
            #[inline(always)]
            unsafe fn read_f32_vec(q: *const u8, n: i32, one_bits: u32, ok: &mut bool) -> [u32; 4] {
                const EXP_MASK: u32 = 0x7f80_0000;
                unsafe {
                    let x = u32::from_le(q.cast::<u32>().read_unaligned());
                    let y = u32::from_le(q.add(4).cast::<u32>().read_unaligned());
                    let z = if n >= 3 {
                        u32::from_le(q.add(8).cast::<u32>().read_unaligned())
                    } else {
                        0
                    };
                    let w = if n == 4 {
                        u32::from_le(q.add(12).cast::<u32>().read_unaligned())
                    } else {
                        one_bits
                    };
                    *ok &= (x & EXP_MASK) != EXP_MASK
                        && (y & EXP_MASK) != EXP_MASK
                        && (z & EXP_MASK) != EXP_MASK
                        && (w & EXP_MASK) != EXP_MASK;
                    [x.to_le(), y.to_le(), z.to_le(), w.to_le()]
                }
            }
            let n0 = a0.size;
            let n1 = a1.size;
            match verts {
                SourceVerts::Contiguous { base, count } if n0 == 3 && n1 == 4 => {
                    const EXP_MASK: u32 = 0x7f80_0000;
                    let mut q0 = p0.add(base * s0);
                    let mut q1 = p1.add(base * s1);
                    let one_le = one_bits.to_le();
                    let mut bad = false;
                    for _ in 0..count {
                        let x0 = q0.cast::<u32>().read_unaligned();
                        let y0 = q0.add(4).cast::<u32>().read_unaligned();
                        let z0 = q0.add(8).cast::<u32>().read_unaligned();
                        let x1 = q1.cast::<u32>().read_unaligned();
                        let y1 = q1.add(4).cast::<u32>().read_unaligned();
                        let z1 = q1.add(8).cast::<u32>().read_unaligned();
                        let w1 = q1.add(12).cast::<u32>().read_unaligned();
                        bad |= (u32::from_le(x0) & EXP_MASK) == EXP_MASK
                            || (u32::from_le(y0) & EXP_MASK) == EXP_MASK
                            || (u32::from_le(z0) & EXP_MASK) == EXP_MASK
                            || (u32::from_le(x1) & EXP_MASK) == EXP_MASK
                            || (u32::from_le(y1) & EXP_MASK) == EXP_MASK
                            || (u32::from_le(z1) & EXP_MASK) == EXP_MASK
                            || (u32::from_le(w1) & EXP_MASK) == EXP_MASK;
                        dst.write_unaligned(x0);
                        dst.add(1).write_unaligned(y0);
                        dst.add(2).write_unaligned(z0);
                        dst.add(3).write_unaligned(one_le);
                        dst.add(4).write_unaligned(x1);
                        dst.add(5).write_unaligned(y1);
                        dst.add(6).write_unaligned(z1);
                        dst.add(7).write_unaligned(w1);
                        q0 = q0.add(s0);
                        q1 = q1.add(s1);
                        dst = dst.add(8);
                    }
                    ok &= !bad;
                }
                SourceVerts::Contiguous { base, count } => {
                    let mut q0 = p0.add(base * s0);
                    let mut q1 = p1.add(base * s1);
                    for _ in 0..count {
                        let v0 = read_f32_vec(q0, n0, one_bits, &mut ok);
                        let v1 = read_f32_vec(q1, n1, one_bits, &mut ok);
                        dst.write_unaligned(v0[0]);
                        dst.add(1).write_unaligned(v0[1]);
                        dst.add(2).write_unaligned(v0[2]);
                        dst.add(3).write_unaligned(v0[3]);
                        dst.add(4).write_unaligned(v1[0]);
                        dst.add(5).write_unaligned(v1[1]);
                        dst.add(6).write_unaligned(v1[2]);
                        dst.add(7).write_unaligned(v1[3]);
                        q0 = q0.add(s0);
                        q1 = q1.add(s1);
                        dst = dst.add(8);
                    }
                }
                SourceVerts::Indexed(unique, _) => {
                    for &id in unique {
                        let q0 = p0.add(id * s0);
                        let q1 = p1.add(id * s1);
                        let v0 = read_f32_vec(q0, n0, one_bits, &mut ok);
                        let v1 = read_f32_vec(q1, n1, one_bits, &mut ok);
                        dst.write_unaligned(v0[0]);
                        dst.add(1).write_unaligned(v0[1]);
                        dst.add(2).write_unaligned(v0[2]);
                        dst.add(3).write_unaligned(v0[3]);
                        dst.add(4).write_unaligned(v1[0]);
                        dst.add(5).write_unaligned(v1[1]);
                        dst.add(6).write_unaligned(v1[2]);
                        dst.add(7).write_unaligned(v1[3]);
                        dst = dst.add(8);
                    }
                }
            }
        }
    }
    if !ok {
        return Err(INVALID_OPERATION);
    }
    Ok(true)
}

fn pack_attr_fast(
    attr: &Attribute,
    data: &[u8],
    verts: SourceVerts<'_>,
    staged: &mut [std::mem::MaybeUninit<u8>],
    dst_stride: usize,
    dst_offset: usize,
) -> Result<()> {
    let n = verts.len();
    if attr.integer {
        for v in 0..n {
            let id = match verts {
                SourceVerts::Contiguous { base, .. } => base + v,
                SourceVerts::Indexed(u, _) => u[v],
            };
            // SAFETY: offsets validated against `data`.
            let raw = unsafe { attr.read_raw_words(Some(data), id)? };
            let at = v * dst_stride + dst_offset;
            for (lane, w) in raw.into_iter().enumerate() {
                let le = w.to_le_bytes();
                for k in 0..4 {
                    staged[at + lane * 4 + k] = std::mem::MaybeUninit::new(le[k]);
                }
            }
        }
        return Ok(());
    }
    let mapped = gl_attr_to_raw_fmt(attr.ty, attr.size, attr.normalized, attr.integer);
    let fast_float = matches!(
        mapped,
        Some((
            g31_linux::RawAttrFmt::F32_2
                | g31_linux::RawAttrFmt::F32_3
                | g31_linux::RawAttrFmt::F32_4,
            _
        ))
    );
    let fast_u8n = matches!(mapped, Some((g31_linux::RawAttrFmt::U8N4, _)));
    let fast_i8n = matches!(mapped, Some((g31_linux::RawAttrFmt::I8N4, _)));
    if fast_float || fast_u8n || fast_i8n {
        let elem_bytes = if fast_float {
            attr.size as usize * 4
        } else {
            4
        };
        let src_stride = if attr.stride == 0 {
            elem_bytes
        } else {
            attr.stride
        };
        let max_id = verts.max_id();
        let end = attr
            .offset
            .checked_add(max_id.checked_mul(src_stride).ok_or(INVALID_OPERATION)?)
            .and_then(|v| v.checked_add(elem_bytes))
            .ok_or(INVALID_OPERATION)?;
        if end > data.len() {
            return Err(INVALID_OPERATION);
        }
        let base_ptr = data.as_ptr().wrapping_add(attr.offset);
        let dst_base = staged.as_mut_ptr().cast::<u8>().wrapping_add(dst_offset);
        let one_bits = 1.0f32.to_bits();
        const EXP_MASK: u32 = 0x7f80_0000;

        // SAFETY: `end <= data.len()` guarantees `base_ptr + id * src_stride + elem_bytes`
        // is in bounds for every `id <= max_id`; `staged.len() >= n * dst_stride` and
        // `dst_offset + 16 <= dst_stride` guarantees every 16-byte write is in bounds.
        unsafe {
            if fast_float {
                match (verts, attr.size) {
                    (SourceVerts::Contiguous { base, count }, 2) => {
                        let mut src = base_ptr.add(base * src_stride);
                        let mut dst = dst_base;
                        for _ in 0..count {
                            let a = u32::from_le(src.cast::<u32>().read_unaligned());
                            let b = u32::from_le(src.add(4).cast::<u32>().read_unaligned());
                            if (a & EXP_MASK) == EXP_MASK || (b & EXP_MASK) == EXP_MASK {
                                return Err(INVALID_OPERATION);
                            }
                            dst.cast::<u32>().write_unaligned(a.to_le());
                            dst.add(4).cast::<u32>().write_unaligned(b.to_le());
                            dst.add(8).cast::<u32>().write_unaligned(0);
                            dst.add(12).cast::<u32>().write_unaligned(one_bits.to_le());
                            src = src.add(src_stride);
                            dst = dst.add(dst_stride);
                        }
                    }
                    (SourceVerts::Contiguous { base, count }, 3) => {
                        let mut src = base_ptr.add(base * src_stride);
                        let mut dst = dst_base;
                        for _ in 0..count {
                            let a = u32::from_le(src.cast::<u32>().read_unaligned());
                            let b = u32::from_le(src.add(4).cast::<u32>().read_unaligned());
                            let c = u32::from_le(src.add(8).cast::<u32>().read_unaligned());
                            if (a & EXP_MASK) == EXP_MASK
                                || (b & EXP_MASK) == EXP_MASK
                                || (c & EXP_MASK) == EXP_MASK
                            {
                                return Err(INVALID_OPERATION);
                            }
                            dst.cast::<u32>().write_unaligned(a.to_le());
                            dst.add(4).cast::<u32>().write_unaligned(b.to_le());
                            dst.add(8).cast::<u32>().write_unaligned(c.to_le());
                            dst.add(12).cast::<u32>().write_unaligned(one_bits.to_le());
                            src = src.add(src_stride);
                            dst = dst.add(dst_stride);
                        }
                    }
                    (SourceVerts::Contiguous { base, count }, _) => {
                        let mut src = base_ptr.add(base * src_stride);
                        let mut dst = dst_base;
                        for _ in 0..count {
                            let a = u32::from_le(src.cast::<u32>().read_unaligned());
                            let b = u32::from_le(src.add(4).cast::<u32>().read_unaligned());
                            let c = u32::from_le(src.add(8).cast::<u32>().read_unaligned());
                            let d = u32::from_le(src.add(12).cast::<u32>().read_unaligned());
                            if (a & EXP_MASK) == EXP_MASK
                                || (b & EXP_MASK) == EXP_MASK
                                || (c & EXP_MASK) == EXP_MASK
                                || (d & EXP_MASK) == EXP_MASK
                            {
                                return Err(INVALID_OPERATION);
                            }
                            dst.cast::<u32>().write_unaligned(a.to_le());
                            dst.add(4).cast::<u32>().write_unaligned(b.to_le());
                            dst.add(8).cast::<u32>().write_unaligned(c.to_le());
                            dst.add(12).cast::<u32>().write_unaligned(d.to_le());
                            src = src.add(src_stride);
                            dst = dst.add(dst_stride);
                        }
                    }
                    (SourceVerts::Indexed(unique, _), 2) => {
                        let mut dst = dst_base;
                        for &id in unique {
                            let src = base_ptr.add(id * src_stride);
                            let a = u32::from_le(src.cast::<u32>().read_unaligned());
                            let b = u32::from_le(src.add(4).cast::<u32>().read_unaligned());
                            if (a & EXP_MASK) == EXP_MASK || (b & EXP_MASK) == EXP_MASK {
                                return Err(INVALID_OPERATION);
                            }
                            dst.cast::<u32>().write_unaligned(a.to_le());
                            dst.add(4).cast::<u32>().write_unaligned(b.to_le());
                            dst.add(8).cast::<u32>().write_unaligned(0);
                            dst.add(12).cast::<u32>().write_unaligned(one_bits.to_le());
                            dst = dst.add(dst_stride);
                        }
                    }
                    (SourceVerts::Indexed(unique, _), 3) => {
                        let mut dst = dst_base;
                        for &id in unique {
                            let src = base_ptr.add(id * src_stride);
                            let a = u32::from_le(src.cast::<u32>().read_unaligned());
                            let b = u32::from_le(src.add(4).cast::<u32>().read_unaligned());
                            let c = u32::from_le(src.add(8).cast::<u32>().read_unaligned());
                            if (a & EXP_MASK) == EXP_MASK
                                || (b & EXP_MASK) == EXP_MASK
                                || (c & EXP_MASK) == EXP_MASK
                            {
                                return Err(INVALID_OPERATION);
                            }
                            dst.cast::<u32>().write_unaligned(a.to_le());
                            dst.add(4).cast::<u32>().write_unaligned(b.to_le());
                            dst.add(8).cast::<u32>().write_unaligned(c.to_le());
                            dst.add(12).cast::<u32>().write_unaligned(one_bits.to_le());
                            dst = dst.add(dst_stride);
                        }
                    }
                    (SourceVerts::Indexed(unique, _), _) => {
                        let mut dst = dst_base;
                        for &id in unique {
                            let src = base_ptr.add(id * src_stride);
                            let a = u32::from_le(src.cast::<u32>().read_unaligned());
                            let b = u32::from_le(src.add(4).cast::<u32>().read_unaligned());
                            let c = u32::from_le(src.add(8).cast::<u32>().read_unaligned());
                            let d = u32::from_le(src.add(12).cast::<u32>().read_unaligned());
                            if (a & EXP_MASK) == EXP_MASK
                                || (b & EXP_MASK) == EXP_MASK
                                || (c & EXP_MASK) == EXP_MASK
                                || (d & EXP_MASK) == EXP_MASK
                            {
                                return Err(INVALID_OPERATION);
                            }
                            dst.cast::<u32>().write_unaligned(a.to_le());
                            dst.add(4).cast::<u32>().write_unaligned(b.to_le());
                            dst.add(8).cast::<u32>().write_unaligned(c.to_le());
                            dst.add(12).cast::<u32>().write_unaligned(d.to_le());
                            dst = dst.add(dst_stride);
                        }
                    }
                }
                return Ok(());
            } else {
                let lut = if fast_u8n {
                    &U8_NORM_BITS
                } else {
                    &I8_NORM_BITS
                };
                match verts {
                    SourceVerts::Contiguous { base, count } => {
                        let mut src = base_ptr.add(base * src_stride);
                        let mut dst = dst_base;
                        for _ in 0..count {
                            let px = src.cast::<[u8; 4]>().read();
                            dst.cast::<u32>()
                                .write_unaligned(lut[px[0] as usize].to_le());
                            dst.add(4)
                                .cast::<u32>()
                                .write_unaligned(lut[px[1] as usize].to_le());
                            dst.add(8)
                                .cast::<u32>()
                                .write_unaligned(lut[px[2] as usize].to_le());
                            dst.add(12)
                                .cast::<u32>()
                                .write_unaligned(lut[px[3] as usize].to_le());
                            src = src.add(src_stride);
                            dst = dst.add(dst_stride);
                        }
                    }
                    SourceVerts::Indexed(unique, _) => {
                        let mut dst = dst_base;
                        for &id in unique {
                            let px = base_ptr.add(id * src_stride).cast::<[u8; 4]>().read();
                            dst.cast::<u32>()
                                .write_unaligned(lut[px[0] as usize].to_le());
                            dst.add(4)
                                .cast::<u32>()
                                .write_unaligned(lut[px[1] as usize].to_le());
                            dst.add(8)
                                .cast::<u32>()
                                .write_unaligned(lut[px[2] as usize].to_le());
                            dst.add(12)
                                .cast::<u32>()
                                .write_unaligned(lut[px[3] as usize].to_le());
                            dst = dst.add(dst_stride);
                        }
                    }
                }
                return Ok(());
            }
        }
    }
    for v in 0..n {
        let id = match verts {
            SourceVerts::Contiguous { base, .. } => base + v,
            SourceVerts::Indexed(u, _) => u[v],
        };
        // SAFETY: offsets validated against `data`.
        let val = unsafe { attr.read_source(Some(data), id)? };
        if val.iter().any(|x| !x.is_finite()) {
            return Err(INVALID_OPERATION);
        }
        let at = v * dst_stride + dst_offset;
        for (lane, f) in val.into_iter().enumerate() {
            let le = f.to_le_bytes();
            for k in 0..4 {
                staged[at + lane * 4 + k] = std::mem::MaybeUninit::new(le[k]);
            }
        }
    }
    Ok(())
}

pub(super) struct CachedQuadEbo {
    element: Weak<StoreCell>,
    element_version: u64,
    quad_limit: usize,
    prefix_bytes: Vec<u8>,
    prefix_indices: Vec<u16>,
}

pub(super) struct CachedIndexRemap {
    element: Weak<StoreCell>,
    element_version: u64,
    index: (usize, usize),
    count: usize,
    base_vertex: i32,
    unique: Vec<usize>,
    indices: Vec<u16>,
    index_bytes: Vec<u8>,
    max_id: usize,
    contiguous_base: Option<usize>,
}

type XyPair = [[[f32; 2]; 3]; 2];

pub(in crate::gl::vertex) type CachedGeneralHit = (
    Arc<g31_linux::GeneralMesh>,
    bool,
    Option<Arc<XyPair>>,
    Option<bool>,
);

fn compute_xy_pair0(mesh: &g31_linux::GeneralMesh) -> Option<Arc<[[[f32; 2]; 3]; 2]>> {
    if mesh.triangles() != 2 || mesh.instances() > 1 || mesh.attrs() == 0 {
        return None;
    }
    let staged = mesh.staged();
    let idx_base = (mesh.indices_len() > 0).then(|| {
        mesh.layout(0)
            .expect("validated general mesh layout")
            .index_offset()
    });
    let mut tris = [[[0.0f32; 2]; 3]; 2];
    for (ti, tri) in tris.iter_mut().enumerate() {
        let verts = if let Some(base) = idx_base {
            std::array::from_fn(|k| {
                let off = base + (ti * 3 + k) * 2;
                usize::from(u16::from_le_bytes([staged[off], staged[off + 1]]))
            })
        } else {
            [ti * 3, ti * 3 + 1, ti * 3 + 2]
        };
        for (k, &v) in verts.iter().enumerate() {
            let p = mesh.read_vec4(v, 0, 0);
            tri[k] = [p[0], p[1]];
        }
    }
    Some(Arc::new(tris))
}

const MAX_GENERAL_CACHE: usize = 2048;
const GENERAL_BUCKETS: usize = 4096;
const GENERAL_BUCKET_MASK: usize = GENERAL_BUCKETS - 1;

#[allow(clippy::too_many_arguments)]
#[inline]
fn general_cache_hash(
    elem_ptr: usize,
    index: Option<(usize, usize)>,
    first: usize,
    count: usize,
    mode: u32,
    attr_count: u8,
    want_loc: u64,
    base_vertex: i32,
    vbo0_ptr: usize,
    off0: usize,
) -> u64 {
    const K: u64 = 0x517cc1b727220a95;
    let mut h = (elem_ptr as u64).wrapping_mul(K);
    h = (h ^ (vbo0_ptr as u64)).wrapping_mul(K);
    h = (h ^ (off0 as u64)).wrapping_mul(K);
    let (idx_off, idx_w) = index.unwrap_or((usize::MAX, 0));
    h = (h ^ (idx_off as u64)).wrapping_mul(K);
    h = (h
        ^ (((count as u64) << 16)
            ^ ((first as u64) << 3)
            ^ u64::from(mode)
            ^ ((idx_w as u64) << 56)))
        .wrapping_mul(K);
    h = (h ^ want_loc ^ (u64::from(attr_count) << 48) ^ (base_vertex as u32 as u64))
        .wrapping_mul(K);
    h ^ (h >> 32)
}

#[derive(Default)]
pub(super) struct GeneralMeshCache {
    hashes: Vec<u64>,
    entries: Vec<CachedGeneralMesh>,
    buckets: Vec<u16>,
    evict_cursor: usize,
}

impl GeneralMeshCache {
    fn same_key(a: &CachedGeneralMesh, b: &CachedGeneralMesh) -> bool {
        let n = usize::from(a.attr_count);
        a.hash == b.hash
            && a.attr_count == b.attr_count
            && a.loc[..n] == b.loc[..n]
            && a.index == b.index
            && a.first == b.first
            && a.count == b.count
            && a.instances == b.instances
            && a.mode == b.mode
            && a.restart == b.restart
            && a.base_vertex == b.base_vertex
            && a.element.as_ref().map(Weak::as_ptr) == b.element.as_ref().map(Weak::as_ptr)
            && (0..n).all(|s| {
                a.attrs[s] == b.attrs[s]
                    && if a.attrs[s].enabled() {
                        a.vbo_ptr(s) == b.vbo_ptr(s)
                    } else {
                        a.const_bits(s) == b.const_bits(s)
                    }
            })
    }

    fn is_dead(e: &CachedGeneralMesh) -> bool {
        if e.element.as_ref().is_some_and(|w| w.strong_count() == 0) {
            return true;
        }
        match &e.vbos {
            CachedVbos::Single(w, _) => w.strong_count() == 0,
            CachedVbos::Multi(m) => m.0[..usize::from(e.attr_count)]
                .iter()
                .flatten()
                .any(|w| w.strong_count() == 0),
        }
    }

    fn remove_bucket(&mut self, slot: u16, hash: u64) {
        let mut pos = (hash as usize) & GENERAL_BUCKET_MASK;
        while self.buckets[pos] != u16::MAX {
            if self.buckets[pos] == slot {
                let mut hole = pos;
                let mut cur = (hole + 1) & GENERAL_BUCKET_MASK;
                while self.buckets[cur] != u16::MAX {
                    let entry_idx = usize::from(self.buckets[cur]);
                    let home = (self.hashes[entry_idx] as usize) & GENERAL_BUCKET_MASK;
                    let dist_cur = cur.wrapping_sub(home) & GENERAL_BUCKET_MASK;
                    let dist_hole = hole.wrapping_sub(home) & GENERAL_BUCKET_MASK;
                    if dist_hole < dist_cur {
                        self.buckets[hole] = self.buckets[cur];
                        hole = cur;
                    }
                    cur = (cur + 1) & GENERAL_BUCKET_MASK;
                }
                self.buckets[hole] = u16::MAX;
                return;
            }
            pos = (pos + 1) & GENERAL_BUCKET_MASK;
        }
    }

    fn insert_bucket(&mut self, slot: u16, hash: u64) {
        let mut pos = (hash as usize) & GENERAL_BUCKET_MASK;
        while self.buckets[pos] != u16::MAX {
            pos = (pos + 1) & GENERAL_BUCKET_MASK;
        }
        self.buckets[pos] = slot;
    }

    fn insert(&mut self, entry: CachedGeneralMesh) {
        if self.buckets.is_empty() {
            self.buckets = vec![u16::MAX; GENERAL_BUCKETS];
        }
        let mut pos = (entry.hash as usize) & GENERAL_BUCKET_MASK;
        while self.buckets[pos] != u16::MAX {
            let idx = usize::from(self.buckets[pos]);
            if self.hashes[idx] == entry.hash && Self::same_key(&self.entries[idx], &entry) {
                self.entries[idx] = entry;
                return;
            }
            pos = (pos + 1) & GENERAL_BUCKET_MASK;
        }
        if self.entries.len() < MAX_GENERAL_CACHE {
            let slot = self.entries.len() as u16;
            self.hashes.push(entry.hash);
            self.entries.push(entry);
            self.buckets[pos] = slot;
            return;
        }
        let mut victim = self.evict_cursor;
        for step in 0..16 {
            let cand = (self.evict_cursor + step) % MAX_GENERAL_CACHE;
            if Self::is_dead(&self.entries[cand]) {
                victim = cand;
                break;
            }
        }
        self.evict_cursor = (victim + 1) % MAX_GENERAL_CACHE;
        let old_hash = self.hashes[victim];
        self.remove_bucket(victim as u16, old_hash);
        let new_hash = entry.hash;
        self.hashes[victim] = new_hash;
        self.entries[victim] = entry;
        self.insert_bucket(victim as u16, new_hash);
    }
}

pub(super) struct CachedGeneralMesh {
    hash: u64,
    element_version: u64,
    element: Option<Weak<StoreCell>>,
    vbos: CachedVbos,
    attrs: [CompactAttrMeta; 8],
    constants: Option<Box<[[f32; 4]; 8]>>,
    index: Option<(u32, u8)>,
    first: u32,
    count: u32,
    instances: u32,
    mode: u32,
    restart: Option<u32>,
    base_vertex: i32,
    loc: [u8; 8],
    attr_count: u8,
    xyuv_ok: Option<bool>,
    xy_pair0: Option<Arc<[[[f32; 2]; 3]; 2]>>,
    mesh: Arc<g31_linux::GeneralMesh>,
}

impl CachedGeneralMesh {
    #[allow(clippy::too_many_arguments)]
    fn new(
        hash: u64,
        attr_count: u8,
        loc: [u8; 8],
        index: Option<(usize, usize)>,
        first: usize,
        count: usize,
        instances: usize,
        mode: u32,
        restart: Option<u32>,
        base_vertex: i32,
        element: Option<Weak<StoreCell>>,
        element_version: u64,
        enabled: [bool; 8],
        constants: [[f32; 4]; 8],
        attr_meta: &[AttrMeta; 8],
        buffers: [Option<Weak<StoreCell>>; 8],
        versions: [u64; 8],
        xy_pair0: Option<Arc<[[[f32; 2]; 3]; 2]>>,
        xyuv_ok: Option<bool>,
        mesh: Arc<g31_linux::GeneralMesh>,
    ) -> Option<Self> {
        let index = match index {
            None => None,
            Some((off, w)) => Some((u32::try_from(off).ok()?, u8::try_from(w).ok()?)),
        };
        let first = u32::try_from(first).ok()?;
        let count = u32::try_from(count).ok()?;
        let instances = u32::try_from(instances).ok()?;
        let n = usize::from(attr_count);
        let mut compact = [CompactAttrMeta::DISABLED; 8];
        let mut any_disabled = false;
        for s in 0..n {
            if !enabled[s] {
                any_disabled = true;
            }
            compact[s] = CompactAttrMeta::from_meta(enabled[s], &attr_meta[s])?;
        }
        let vbos = CachedVbos::from_slots(n, &enabled, buffers, versions);
        Some(Self {
            hash,
            element_version,
            element,
            vbos,
            attrs: compact,
            constants: any_disabled.then(|| Box::new(constants)),
            index,
            first,
            count,
            instances,
            mode,
            restart,
            base_vertex,
            loc,
            attr_count,
            xyuv_ok,
            xy_pair0,
            mesh,
        })
    }

    #[inline]
    fn vbo_ptr(&self, slot: usize) -> Option<*const StoreCell> {
        match &self.vbos {
            CachedVbos::Single(w, _) => Some(Weak::as_ptr(w)),
            CachedVbos::Multi(m) => m.0[slot].as_ref().map(Weak::as_ptr),
        }
    }

    #[inline]
    fn const_bits(&self, slot: usize) -> Option<[u32; 4]> {
        self.constants.as_deref().map(|c| c[slot].map(f32::to_bits))
    }
}

#[cfg(test)]
mod format_matrix_tests {
    use super::*;
    use g31_linux::RawAttrFmt as F;

    #[test]
    fn gl_attr_to_raw_fmt_covers_full_v7_matrix_and_rustcraft_layout() {
        let cases: &[(u32, i32, bool, bool, F, usize)] = &[
            (FLOAT, 1, false, false, F::F32_1, 4),
            (FLOAT, 2, false, false, F::F32_2, 8),
            (FLOAT, 3, false, false, F::F32_3, 12),
            (FLOAT, 4, false, false, F::F32_4, 16),
            (HALF, 1, false, false, F::F16_1, 2),
            (HALF, 2, false, false, F::F16_2, 4),
            (HALF, 3, false, false, F::F16_3, 6),
            (HALF, 4, false, false, F::F16_4, 8),
            (0x1401, 1, true, false, F::U8N1, 1),
            (0x1401, 2, true, false, F::U8N2, 2),
            (0x1401, 3, true, false, F::U8N3, 3),
            (0x1401, 4, true, false, F::U8N4, 4),
            (0x1401, 1, false, false, F::U8S1, 1),
            (0x1401, 2, false, false, F::U8S2, 2),
            (0x1401, 3, false, false, F::U8S3, 3),
            (0x1401, 4, false, false, F::U8S4, 4),
            (0x1400, 1, true, false, F::I8N1, 1),
            (0x1400, 2, true, false, F::I8N2, 2),
            (0x1400, 3, true, false, F::I8N3, 3),
            (0x1400, 4, true, false, F::I8N4, 4),
            (0x1400, 1, false, false, F::I8S1, 1),
            (0x1400, 2, false, false, F::I8S2, 2),
            (0x1400, 3, false, false, F::I8S3, 3),
            (0x1400, 4, false, false, F::I8S4, 4),
            (0x1403, 1, true, false, F::U16N1, 2),
            (0x1403, 2, true, false, F::U16N2, 4),
            (0x1403, 3, true, false, F::U16N3, 6),
            (0x1403, 4, true, false, F::U16N4, 8),
            (0x1403, 1, false, false, F::U16S1, 2),
            (0x1403, 2, false, false, F::U16S2, 4),
            (0x1403, 3, false, false, F::U16S3, 6),
            (0x1403, 4, false, false, F::U16S4, 8),
            (0x1402, 1, true, false, F::I16N1, 2),
            (0x1402, 2, true, false, F::I16N2, 4),
            (0x1402, 3, true, false, F::I16N3, 6),
            (0x1402, 4, true, false, F::I16N4, 8),
            (0x1402, 1, false, false, F::I16S1, 2),
            (0x1402, 2, false, false, F::I16S2, 4),
            (0x1402, 3, false, false, F::I16S3, 6),
            (0x1402, 4, false, false, F::I16S4, 8),
            (UNSIGNED_PACKED, 4, true, false, F::Rgb10A2Unorm, 4),
            (UNSIGNED_PACKED, 4, false, false, F::Rgb10A2Uscaled, 4),
            (SIGNED_PACKED, 4, true, false, F::Rgb10A2Snorm, 4),
            (SIGNED_PACKED, 4, false, false, F::Rgb10A2Sscaled, 4),
            (0x1401, 2, false, true, F::U8I2, 2),
            (0x1400, 3, false, true, F::I8I3, 3),
            (0x1403, 4, false, true, F::U16I4, 8),
            (0x1402, 1, false, true, F::I16I1, 2),
            (0x1405, 4, false, true, F::U32I4, 16),
            (0x1404, 3, false, true, F::I32I3, 12),
        ];
        for &(ty, size, norm, integer, want_fmt, want_bytes) in cases {
            assert_eq!(
                gl_attr_to_raw_fmt(ty, size, norm, integer),
                Some((want_fmt, want_bytes)),
                "ty=0x{ty:x} size={size} norm={norm} int={integer}"
            );
        }
        // Verify Rustcraft's exact 12-byte vertex layout hits try_build_raw_mesh & try_pack_fused_any.
        let mut vbo = Vec::new();
        for i in 0..4i16 {
            vbo.extend_from_slice(&(i * 10 - 5).to_le_bytes());
            vbo.extend_from_slice(&(i * 3).to_le_bytes());
            vbo.extend_from_slice(&(-i * 2).to_le_bytes());
            vbo.extend_from_slice(&[(i as u8) * 10, (i as u8) * 20]);
            vbo.extend_from_slice(&[255, (i as u8) * 40, 128, 200]);
        }
        let store = Arc::new(StoreCell {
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
                data: vbo.clone(),
                overlays: Vec::new(),
                overlay_bytes: 0,
                direct_gpu_hits: std::sync::atomic::AtomicU32::new(0),
                wc_gpu_readbacks: 0,
                avoid_gpu_overlay: false,
                gpu_cache: None,
                cached_staging: Vec::new(),
                budget: Arc::new(std::sync::atomic::AtomicUsize::new(vbo.len())),
            }),
        });
        let mk_attr = |size: i32, ty: u32, offset: usize| Attribute {
            enabled: true,
            client: false,
            integer: false,
            normalized: false,
            size,
            ty,
            offset,
            stride: 12,
            divisor: 0,
            buffer: Some(store.clone()),
        };
        let attrs = [
            mk_attr(3, 0x1402, 0),
            mk_attr(2, 0x1401, 6),
            mk_attr(4, 0x1401, 8),
            Attribute::default(),
            Attribute::default(),
            Attribute::default(),
            Attribute::default(),
            Attribute::default(),
        ];
        let mut staged = vec![std::mem::MaybeUninit::uninit(); 4 * 48];
        let slices: [&[u8]; 8] = [&vbo, &[], &[], &[], &[], &[], &[], &[]];
        let packed = try_pack_fused_any(
            3,
            &[true, true, true, false, false, false, false, false],
            &[[0.0; 4]; 8],
            &attrs,
            &[0; 8],
            &slices,
            SourceVerts::Contiguous { base: 0, count: 4 },
            &mut staged,
        )
        .unwrap();
        assert!(packed);
        // SAFETY: `try_pack_fused_any` initialized all 4 * 48 bytes.
        let out: Vec<u8> = staged
            .into_iter()
            .map(|b| unsafe { b.assume_init() })
            .collect();
        let f = |at: usize| f32::from_le_bytes(out[at..at + 4].try_into().unwrap());
        assert_eq!([f(48), f(52), f(56), f(60)], [5.0, 3.0, -2.0, 1.0]);
        assert_eq!([f(64), f(68), f(72), f(76)], [10.0, 20.0, 0.0, 1.0]);
        assert_eq!([f(80), f(84), f(88), f(92)], [255.0, 40.0, 128.0, 200.0]);
        let g0 = lock_raw(&store);
        let inputs = [
            Some((&attrs[0], &store)),
            Some((&attrs[1], &store)),
            Some((&attrs[2], &store)),
            None,
            None,
            None,
            None,
            None,
        ];
        let mut guards = [Some(g0), None, None, None, None, None, None, None];
        let indices = [0u16, 1, 2, 2, 1, 3];
        let mesh = try_build_raw_mesh(
            3,
            1,
            &[true, true, true, false, false, false, false, false],
            &[[0.0; 4]; 8],
            &inputs,
            &[0; 8],
            &mut guards,
            SourceVerts::Contiguous { base: 0, count: 4 },
            &IndexSource::Indices(&indices),
            64,
            76,
            false,
        )
        .unwrap()
        .expect("Rustcraft 12B layout must hit try_build_raw_mesh");
        assert_eq!(mesh.layout(0).unwrap().stride(), 12);
        assert_eq!(mesh.read_vec4(1, 0, 0), [5.0, 3.0, -2.0, 1.0]);
        assert_eq!(mesh.read_vec4(1, 0, 1), [10.0, 20.0, 0.0, 1.0]);
        assert_eq!(mesh.read_vec4(1, 0, 2), [255.0, 40.0, 128.0, 200.0]);
    }
}
