//! Snapshot the referenced VBO elements while each backing is locked.
//! Index assembly and primitive restart validation precede this step.
use super::*;
use g31_linux::IndexedMesh;
use std::sync::Weak;
type Row = [[f32; 4]; 2];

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

    /// Fast-path VAO cache check for static single-instance general shaders
    /// (and dynamic indexed meshes whose EBO remap is cached) before
    /// assembling `VertexOrder` or touching vertex/index bytes.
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
    ) -> Result<Option<(Arc<g31_linux::GeneralMesh>, bool)>> {
        let n_attrs = usize::from(attr_count);
        if !(1..=8).contains(&n_attrs) || instances == 0 {
            return Ok(None);
        }
        let array = self.unmapped_attributes()?;
        if index.is_some() && array.element.is_none() {
            return Ok(None);
        }
        let elem_ptr = array.element.as_ref().map(Arc::as_ptr);
        {
            let guard = array.general_mesh_cache.borrow();
            for entry in guard.iter().rev() {
                if entry.attr_count != attr_count
                    || entry.loc[..n_attrs] != loc[..n_attrs]
                    || entry.index != index
                    || entry.first != first
                    || entry.count != count
                    || entry.instances != instances
                    || entry.mode != mode
                    || entry.restart != restart
                    || entry.base_vertex != base_vertex
                    || entry.element.as_ref().map(Weak::as_ptr) != elem_ptr
                {
                    continue;
                }
                let mut matched = true;
                let mut bufs: [Option<&Store>; 8] = [None; 8];
                for slot in 0..n_attrs {
                    let idx = usize::from(loc[slot]);
                    let attr = array.attrs.get(idx).ok_or(INVALID_VALUE)?;
                    if attr.enabled != entry.enabled[slot] {
                        matched = false;
                        break;
                    }
                    if !attr.enabled {
                        let cur = self.values[idx].floats();
                        if cur.map(f32::to_bits) != entry.constants[slot].map(f32::to_bits) {
                            matched = false;
                            break;
                        }
                        continue;
                    }
                    let Some(buffer) = attr.buffer.as_ref() else {
                        matched = false;
                        break;
                    };
                    if attr.client
                        || (instances == 1 && attr.divisor != 0)
                        || AttrMeta::from(attr) != entry.attrs[slot]
                        || entry.buffers[slot].as_ref().map(Weak::as_ptr)
                            != Some(Arc::as_ptr(buffer))
                    {
                        matched = false;
                        break;
                    }
                    bufs[slot] = Some(buffer);
                }
                if !matched {
                    continue;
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
                if let Some(element) = array.element.as_ref()
                    && !check(element, entry.element_version)?
                {
                    continue;
                }
                let mut versions_ok = true;
                for slot in 0..n_attrs {
                    let Some(store) = bufs[slot] else {
                        continue;
                    };
                    if let Some(element) = array.element.as_ref()
                        && Arc::ptr_eq(store, element)
                    {
                        if entry.versions[slot] != entry.element_version {
                            versions_ok = false;
                            break;
                        }
                        continue;
                    }
                    if let Some(prev_slot) = bufs[..slot]
                        .iter()
                        .position(|prev| prev.is_some_and(|p| Arc::ptr_eq(p, store)))
                    {
                        if entry.versions[slot] != entry.versions[prev_slot] {
                            versions_ok = false;
                            break;
                        }
                        continue;
                    }
                    if !check(store, entry.versions[slot])? {
                        versions_ok = false;
                        break;
                    }
                }
                if versions_ok {
                    return Ok(Some((entry.mesh.clone(), true)));
                }
            }
        }
        // Dynamic indexed fast path:
        // (1) Check quad EBO fast path for sequential u16 quad index buffers
        //     (offset 0, width 2, base_vertex 0, count = 6*q) so varying-count
        //     2D/particle/HUD batches pack directly with zero remap overhead.
        // (2) Otherwise check the multi-entry EBO remap cache so dynamic
        //     skinned meshes repack unique vertices without rebuilding VertexOrder.
        if instances != 1 || mode != 4 || restart.is_some() {
            return Ok(None);
        }
        if let Some((offset, width)) = index
            && let Some(el) = array.element.as_ref()
        {
            let (el_ver, el_static) = {
                let b = lock(el);
                if b.mapping.is_some() || !b.writes.is_empty() {
                    return Ok(None);
                }
                (b.version, b.usage == 0x88e4)
            };
            if offset.is_multiple_of(12)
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
                                q.element.as_ptr() == Arc::as_ptr(el) && q.element_version == el_ver
                            })
                            .map(|q| q.quad_limit)
                    };
                    let quad_limit = match cached_limit {
                        Some(lim) => lim,
                        None => {
                            let lim = {
                                let b = lock(el);
                                scan_quad_ebo_limit(&b.data)
                            };
                            *array.quad_ebo_cache.borrow_mut() = Some(CachedQuadEbo {
                                element: Arc::downgrade(el),
                                element_version: el_ver,
                                quad_limit: lim,
                            });
                            lim
                        }
                    };
                    if start_quad + n_quads <= quad_limit {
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
                                IndexSource::EboPrefix { store: el, count },
                            )?
                            .map(|m| (m, false)));
                    }
                }
            }
            let remap_idx = {
                let guard = array.index_remap_cache.borrow();
                guard.iter().rposition(|r| {
                    r.index == (offset, width)
                        && r.count == count
                        && r.base_vertex == base_vertex
                        && r.element.as_ptr() == Arc::as_ptr(el)
                        && r.element_version == el_ver
                })
            };
            if let Some(ri) = remap_idx {
                let guard = array.index_remap_cache.borrow();
                let r = &guard[ri];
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
                    .map(|m| (m, false)));
            }
        } else if index.is_none()
            && count >= 3
            && count.is_multiple_of(3)
            && count / 3 <= g31_linux::MAX_MESH_PASS_TRIANGLES
        {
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
                .map(|m| (m, false)));
        }
        Ok(None)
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
        let element_info = if index.is_some() {
            let Some(el) = array.element.as_ref() else {
                return Ok(None);
            };
            let b = lock(el);
            if b.mapping.is_some() || !b.writes.is_empty() {
                return Ok(None);
            }
            Some((el, b.version, b.usage == STATIC_DRAW))
        } else {
            None
        };

        // Build compact vertex list and optional u16 index stream in O(N).
        let (unique, indices): (Vec<usize>, Vec<u16>) = if let Some(idx_spec) = index {
            let mut min_id = usize::MAX;
            let mut max_id = 0usize;
            for &id in &order.indices {
                min_id = min_id.min(id);
                max_id = max_id.max(id);
            }
            let span = max_id.saturating_sub(min_id);
            let mut unique = Vec::new();
            let mut indices = Vec::new();
            indices
                .try_reserve_exact(order.indices.len())
                .map_err(|_| OUT_OF_MEMORY)?;
            if span < 65536 {
                let mut remap = Vec::new();
                remap
                    .try_reserve_exact(span + 1)
                    .map_err(|_| OUT_OF_MEMORY)?;
                remap.resize(span + 1, u16::MAX);
                for &id in &order.indices {
                    let slot = &mut remap[id - min_id];
                    if *slot == u16::MAX {
                        let next = unique.len();
                        if next >= usize::from(u16::MAX) {
                            return Ok(None);
                        }
                        *slot = next as u16;
                        unique.push(id);
                    }
                    indices.push(*slot);
                }
            } else {
                let mut map: HashMap<usize, u16> = HashMap::new();
                for &id in &order.indices {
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
                return Ok(None);
            }
            if mode == 4
                && restart.is_none()
                && order.instances == 1
                && let Some((el, el_ver, _)) = element_info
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
                    if cache.len() >= 8 {
                        cache.remove(0);
                    }
                    cache.push(entry);
                }
            }
            (unique, indices)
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
        let mut all_static = element_info.is_none_or(|(_, _, s)| s);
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
            let g = lock(unique_stores[ui].unwrap());
            if g.mapping.is_some() || !g.writes.is_empty() {
                return Ok(None);
            }
            if g.usage != STATIC_DRAW {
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
                if n_attrs == 4 && enabled[0] && enabled[1] && enabled[2] && enabled[3] {
                    let (a0, _) = inputs[0].unwrap();
                    let (a1, _) = inputs[1].unwrap();
                    let (a2, _) = inputs[2].unwrap();
                    let (a3, _) = inputs[3].unwrap();
                    let d0 = guards[slot_store[0]].as_ref().unwrap().data.as_slice();
                    let d1 = guards[slot_store[1]].as_ref().unwrap().data.as_slice();
                    let d2 = guards[slot_store[2]].as_ref().unwrap().data.as_slice();
                    let d3 = guards[slot_store[3]].as_ref().unwrap().data.as_slice();
                    try_pack_fused_4(a0, d0, a1, d1, a2, d2, a3, d3, verts, out)?
                } else if n_attrs == 3 && enabled[0] && enabled[1] && enabled[2] {
                    let (a0, _) = inputs[0].unwrap();
                    let (a1, _) = inputs[1].unwrap();
                    let (a2, _) = inputs[2].unwrap();
                    let d0 = guards[slot_store[0]].as_ref().unwrap().data.as_slice();
                    let d1 = guards[slot_store[1]].as_ref().unwrap().data.as_slice();
                    let d2 = guards[slot_store[2]].as_ref().unwrap().data.as_slice();
                    try_pack_fused_3(a0, d0, a1, d1, a2, d2, verts, out)?
                } else if n_attrs == 2 && enabled[0] && enabled[1] {
                    let (a0, _) = inputs[0].unwrap();
                    let (a1, _) = inputs[1].unwrap();
                    let d0 = guards[slot_store[0]].as_ref().unwrap().data.as_slice();
                    let d1 = guards[slot_store[1]].as_ref().unwrap().data.as_slice();
                    try_pack_fused_2(a0, d0, a1, d1, verts, out)?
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
                    let (attr, _) = inputs[slot].unwrap();
                    let data = guards[slot_store[slot]].as_ref().unwrap().data.as_slice();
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
                        let (attr, _) = inputs[slot].unwrap();
                        let data = guards[slot_store[slot]].as_ref().unwrap().data.as_slice();
                        pack_attr_fast(attr, data, verts, out, stride, v_slot * 16)?;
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
                for (i, &id) in indices.iter().enumerate() {
                    let off = index_offset + i * 2;
                    let le = id.to_le_bytes();
                    out[off] = MaybeUninit::new(le[0]);
                    out[off + 1] = MaybeUninit::new(le[1]);
                }
                index_offset + indices.len() * 2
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
                    let mut cache = array.general_mesh_cache.borrow_mut();
                    let entry = CachedGeneralMesh {
                        attr_count,
                        loc,
                        index,
                        first,
                        count,
                        instances,
                        mode,
                        restart,
                        base_vertex,
                        element: element_info.map(|(el, _, _)| Arc::downgrade(el)),
                        element_version: element_info.map_or(0, |(_, v, _)| v),
                        enabled,
                        constants,
                        attrs: attr_meta,
                        buffers,
                        versions,
                        mesh: mesh.clone(),
                    };
                    if let Some(existing) = cache.iter_mut().find(|e| {
                        e.attr_count == attr_count
                            && e.loc == loc
                            && e.index == index
                            && e.first == first
                            && e.count == count
                            && e.instances == instances
                            && e.mode == mode
                            && e.restart == restart
                            && e.base_vertex == base_vertex
                    }) {
                        *existing = entry;
                    } else {
                        if cache.len() >= 256 {
                            cache.remove(0);
                        }
                        cache.push(entry);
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

#[derive(Clone, Copy)]
enum IndexSource<'a> {
    None,
    PreEncoded { bytes: &'a [u8], indices: &'a [u16] },
    EboPrefix { store: &'a Store, count: usize },
    Indices(&'a [u16]),
}

impl IndexSource<'_> {
    #[inline]
    fn len(&self) -> usize {
        match *self {
            Self::None => 0,
            Self::PreEncoded { indices, .. } | Self::Indices(indices) => indices.len(),
            Self::EboPrefix { count, .. } => count,
        }
    }
}

/// Scan how many leading 6-index sequential quads exist in a `GL_UNSIGNED_SHORT`
/// EBO starting at byte 0 where every quad `q` uses the exact same local pattern
/// `pat[k] + 4*q` hitting all 4 vertices `{4q, 4q+1, 4q+2, 4q+3}`. Because every
/// quad has identical relative indices, any sub-range `start_quad..start_quad+n`
/// remaps to 0-based indices identical to `&ebo[0..n*12]`.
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
        && a0.size == 3
        && a1.ty == FLOAT
        && a1.size == 2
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
    let s0 = attr_stride_and_bounds(a0, 12, max_id, d0.len())?;
    let s1 = attr_stride_and_bounds(a1, if is_pos_uv_col { 8 } else { 12 }, max_id, d1.len())?;
    let s2 = attr_stride_and_bounds(a2, if is_pos_uv_col { 4 } else { 8 }, max_id, d2.len())?;
    let p0 = d0.as_ptr().wrapping_add(a0.offset);
    let p1 = d1.as_ptr().wrapping_add(a1.offset);
    let p2 = d2.as_ptr().wrapping_add(a2.offset);
    let mut dst = staged.as_mut_ptr().cast::<u32>();
    let mut ok = true;
    // SAFETY: bounds verified above for all ids <= max_id; staged has >= n_verts * 48 bytes.
    unsafe {
        if is_pos_uv_col {
            match verts {
                SourceVerts::Contiguous { base, count } => {
                    let mut q0 = p0.add(base * s0);
                    let mut q1 = p1.add(base * s1);
                    let mut q2 = p2.add(base * s2);
                    for _ in 0..count {
                        let x = u32::from_le(q0.cast::<u32>().read_unaligned());
                        let y = u32::from_le(q0.add(4).cast::<u32>().read_unaligned());
                        let z = u32::from_le(q0.add(8).cast::<u32>().read_unaligned());
                        let u = u32::from_le(q1.cast::<u32>().read_unaligned());
                        let v = u32::from_le(q1.add(4).cast::<u32>().read_unaligned());
                        let px = q2.cast::<[u8; 4]>().read();
                        ok &= (x & EXP_MASK) != EXP_MASK
                            && (y & EXP_MASK) != EXP_MASK
                            && (z & EXP_MASK) != EXP_MASK
                            && (u & EXP_MASK) != EXP_MASK
                            && (v & EXP_MASK) != EXP_MASK;
                        dst.write_unaligned(x.to_le());
                        dst.add(1).write_unaligned(y.to_le());
                        dst.add(2).write_unaligned(z.to_le());
                        dst.add(3).write_unaligned(one_bits);
                        dst.add(4).write_unaligned(u.to_le());
                        dst.add(5).write_unaligned(v.to_le());
                        dst.add(6).write_unaligned(0);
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
                        let u = u32::from_le(q1.cast::<u32>().read_unaligned());
                        let v = u32::from_le(q1.add(4).cast::<u32>().read_unaligned());
                        let px = q2.cast::<[u8; 4]>().read();
                        ok &= (x & EXP_MASK) != EXP_MASK
                            && (y & EXP_MASK) != EXP_MASK
                            && (z & EXP_MASK) != EXP_MASK
                            && (u & EXP_MASK) != EXP_MASK
                            && (v & EXP_MASK) != EXP_MASK;
                        dst.write_unaligned(x.to_le());
                        dst.add(1).write_unaligned(y.to_le());
                        dst.add(2).write_unaligned(z.to_le());
                        dst.add(3).write_unaligned(one_bits);
                        dst.add(4).write_unaligned(u.to_le());
                        dst.add(5).write_unaligned(v.to_le());
                        dst.add(6).write_unaligned(0);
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
    let is_pos_col =
        a0.ty == FLOAT && a0.size == 3 && a1.ty == 0x1401 && a1.size == 4 && a1.normalized;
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
            match verts {
                SourceVerts::Contiguous { base, count } => {
                    let mut q0 = p0.add(base * s0);
                    let mut q1 = p1.add(base * s1);
                    for _ in 0..count {
                        let x = u32::from_le(q0.cast::<u32>().read_unaligned());
                        let y = u32::from_le(q0.add(4).cast::<u32>().read_unaligned());
                        let z = u32::from_le(q0.add(8).cast::<u32>().read_unaligned());
                        let px = q1.cast::<[u8; 4]>().read();
                        ok &= (x & EXP_MASK) != EXP_MASK
                            && (y & EXP_MASK) != EXP_MASK
                            && (z & EXP_MASK) != EXP_MASK;
                        dst.write_unaligned(x.to_le());
                        dst.add(1).write_unaligned(y.to_le());
                        dst.add(2).write_unaligned(z.to_le());
                        dst.add(3).write_unaligned(one_bits);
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
                        let px = q1.cast::<[u8; 4]>().read();
                        ok &= (x & EXP_MASK) != EXP_MASK
                            && (y & EXP_MASK) != EXP_MASK
                            && (z & EXP_MASK) != EXP_MASK;
                        dst.write_unaligned(x.to_le());
                        dst.add(1).write_unaligned(y.to_le());
                        dst.add(2).write_unaligned(z.to_le());
                        dst.add(3).write_unaligned(one_bits);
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
    let fast_float = attr.ty == FLOAT && matches!(attr.size, 2..=4);
    let fast_u8n = attr.ty == 0x1401 && attr.size == 4 && attr.normalized;
    if fast_float || fast_u8n {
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
                match verts {
                    SourceVerts::Contiguous { base, count } => {
                        let mut src = base_ptr.add(base * src_stride);
                        let mut dst = dst_base;
                        for _ in 0..count {
                            let px = src.cast::<[u8; 4]>().read();
                            dst.cast::<u32>()
                                .write_unaligned(U8_NORM_BITS[px[0] as usize].to_le());
                            dst.add(4)
                                .cast::<u32>()
                                .write_unaligned(U8_NORM_BITS[px[1] as usize].to_le());
                            dst.add(8)
                                .cast::<u32>()
                                .write_unaligned(U8_NORM_BITS[px[2] as usize].to_le());
                            dst.add(12)
                                .cast::<u32>()
                                .write_unaligned(U8_NORM_BITS[px[3] as usize].to_le());
                            src = src.add(src_stride);
                            dst = dst.add(dst_stride);
                        }
                    }
                    SourceVerts::Indexed(unique, _) => {
                        let mut dst = dst_base;
                        for &id in unique {
                            let px = base_ptr.add(id * src_stride).cast::<[u8; 4]>().read();
                            dst.cast::<u32>()
                                .write_unaligned(U8_NORM_BITS[px[0] as usize].to_le());
                            dst.add(4)
                                .cast::<u32>()
                                .write_unaligned(U8_NORM_BITS[px[1] as usize].to_le());
                            dst.add(8)
                                .cast::<u32>()
                                .write_unaligned(U8_NORM_BITS[px[2] as usize].to_le());
                            dst.add(12)
                                .cast::<u32>()
                                .write_unaligned(U8_NORM_BITS[px[3] as usize].to_le());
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

pub(super) struct CachedGeneralMesh {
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
    attrs: [AttrMeta; 8],
    buffers: [Option<Weak<StoreCell>>; 8],
    versions: [u64; 8],
    mesh: Arc<g31_linux::GeneralMesh>,
}
