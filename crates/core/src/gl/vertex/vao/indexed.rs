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
    element: Weak<Mutex<Bytes>>,
    element_version: u64,
    attrs: [AttrMeta; 4],
    buffers: [Weak<Mutex<Bytes>>; 4],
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
}
