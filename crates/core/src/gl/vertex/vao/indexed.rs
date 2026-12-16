//! Snapshot the referenced VBO elements while each backing is locked.
//! Index assembly and primitive restart validation precede this step.
use super::*;
use g31_linux::IndexedMesh;
type Row = [[f32; 4]; 2];

fn rows(count: usize) -> Result<Vec<Row>> {
    let mut rows = Vec::new();
    rows.try_reserve_exact(count).map_err(|_| OUT_OF_MEMORY)?;
    rows.resize(count, [[0.; 4]; 2]);
    Ok(rows)
}

impl Arrays {
    pub(in crate::gl::vertex) fn indexed_mesh(
        &self,
        loc: [u8; 4],
        order: &VertexOrder,
    ) -> Result<Option<IndexedMesh>> {
        let array = self.active()?;
        if array.element.is_none()
            || order.width != 3
            || !order.rotate.is_empty()
            || !order.boundary.is_empty()
            || order.instances < 2
        {
            return Ok(None);
        }
        let mut inputs = Vec::new();
        inputs.try_reserve_exact(4).map_err(|_| OUT_OF_MEMORY)?;
        for (slot, index) in loc.into_iter().enumerate() {
            let attr = array.attrs.get(usize::from(index)).ok_or(INVALID_VALUE)?;
            let Some(buffer) = attr.buffer.as_ref() else {
                return Ok(None);
            };
            if !attr.enabled || attr.client || attr.integer || (slot < 2) != (attr.divisor == 0) {
                return Ok(None);
            }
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
            for (index, &(attr, other)) in inputs.iter().enumerate().skip(slot) {
                if !Arc::ptr_eq(buffer, other) {
                    continue;
                }
                let read = |element| {
                    // SAFETY: only offsets into the pinned slice are accepted.
                    unsafe { attr.read_source(Some(&source.data), element) }
                };
                if index < 2 {
                    for (&id, v) in unique.iter().zip(&mut vertices) {
                        let [x, y, z, _] = read(id)?;
                        v[index] = [x, y, z, 1.];
                    }
                } else {
                    for (i, block) in instances.chunks_mut(attr.divisor as usize).enumerate() {
                        let value = read(i)?;
                        for instance in block {
                            instance[index - 2] = value;
                        }
                    }
                }
            }
        }
        match IndexedMesh::new(vertices, instances, indices) {
            Ok(mesh) => Ok(Some(mesh)),
            Err(e) if e.kind() == std::io::ErrorKind::OutOfMemory => Err(OUT_OF_MEMORY),
            Err(_) => Ok(None),
        }
    }
}
