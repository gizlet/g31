//! Capture dense, instanced triangles into immutable data at GL draw time.
//! Any unsupported later pass may expand this same snapshot before submit.
use super::*;
use g31_linux::IndexedMesh;
use std::sync::OnceLock;

pub(super) struct Capture {
    pub mesh: Arc<IndexedMesh>,
    fallback: OnceLock<ExtraStreams>,
}

fn eligible_program(c: &Binding, state: &Recorded, triangles: usize) -> bool {
    let p = &state.program;
    (2..=g31_linux::MAX_MESH_PASS_TRIANGLES).contains(&triangles)
        && !p.reads_primitive_id()
        && !p.reads_instance_id()
        && p.clip_distance_mask() == 0
        && p.flat_mask() == 0
        && p.flat_integer_attribute().is_none()
        && p.draw_slots() == [None; 3]
        && !p.may_discard()
        && !p.writes_point_size()
        && !p.reads_point_coord()
        && p.feedback().is_none()
        && !p.dual_source()
        && p.output_mask() == 1
        && p.sampler().is_none()
        && c.inputs.queries.can_detach()
}

pub(super) fn try_cached(
    c: &Binding,
    state: &Recorded,
    index: (usize, usize),
    count: usize,
    instances: usize,
    base_vertex: i32,
    triangles: usize,
) -> Result<Option<Capture>> {
    if !eligible_program(c, state, triangles) {
        return Ok(None);
    }
    let Some(mesh) = c.inputs.vaos.cached_indexed_mesh(
        state.locations,
        index,
        count,
        instances,
        base_vertex,
    )?
    else {
        return Ok(None);
    };
    if mesh.triangles() != triangles {
        return Ok(None);
    }
    let capture = Capture {
        mesh,
        fallback: OnceLock::new(),
    };
    Ok(c.inputs.indexed_fits(state, &capture).then_some(capture))
}

pub(super) fn capture(
    c: &Binding,
    state: &Recorded,
    order: &vao::VertexOrder,
    index: (usize, usize),
    count: usize,
    base_vertex: i32,
    triangles: usize,
) -> Result<Option<Capture>> {
    if !eligible_program(c, state, triangles) {
        return Ok(None);
    }
    let Some(mesh) =
        c.inputs
            .vaos
            .indexed_mesh(state.locations, order, index, count, base_vertex)?
    else {
        return Ok(None);
    };
    if mesh.triangles() != triangles {
        return Err(INVALID_OPERATION);
    }
    let capture = Capture {
        mesh,
        fallback: OnceLock::new(),
    };
    // Preflight the expanded representation too. If retaining both would
    // exceed the budget, capture through the original path immediately.
    Ok(c.inputs.indexed_fits(state, &capture).then_some(capture))
}

impl Capture {
    pub(super) fn reserved_bytes(&self) -> usize {
        size_of::<Self>()
            + self.mesh.bytes()
            + self.mesh.triangles() * size_of::<[[[f32; 4]; 3]; 3]>()
    }
    pub(super) fn enqueue(self, c: &mut Binding, state: Recorded) -> Result<()> {
        admit(c, self.mesh.triangles())?;
        let active = c.frames.draw_slots() & state.program.output_mask();
        let raster = c
            .raster
            .for_primitive(c.client, TRIANGLES, false)?
            .routed(active);
        if raster.expands() || raster.passes() != 1 {
            return Err(INVALID_OPERATION);
        }
        let packet = Packet {
            occlusion: None,
            generated: None,
            per_instance: self.mesh.indices().len() / 3,
            edges: polygon::Edges::Uniform(7),
            blends: raster.blends(),
            state,
            raster,
            uv: None,
            vertices: Vec::new(),
            position_z: None,
            position_w: None,
            colors: None,
            flat_integer: None,
            extra: None,
            indexed: Some(Box::new(self)),
        };
        enqueue(c, packet)
    }
    fn indices(&self, v: usize) -> [usize; 3] {
        let ids = self.mesh.indices();
        ids.as_chunks::<3>().0[v % (ids.len() / 3)].map(usize::from)
    }

    // Keep borrowed rows stable when a deferred pass rebuilds its command
    // list more than once. The native path never creates this array.
    fn extra(&self) -> Result<&ExtraStreams> {
        if self.fallback.get().is_none() {
            let mut out = Vec::new();
            out.try_reserve_exact(self.mesh.triangles())
                .map_err(|_| OUT_OF_MEMORY)?;
            for &[offset, color] in self.mesh.instances() {
                for tri in self.mesh.indices().as_chunks::<3>().0 {
                    let normals = tri.map(|i| self.mesh.vertices()[usize::from(i)][1]);
                    out.push([normals, [offset; 3], [color; 3]]);
                }
            }
            let _ = self.fallback.set(out);
        }
        self.fallback.get().ok_or(INVALID_OPERATION)
    }
}

impl Packet {
    pub(super) fn fallback_extra(&self) -> Result<Option<&ExtraStreams>> {
        match &self.indexed {
            Some(c) => c.extra().map(Some),
            None => Ok(self.extra.as_ref()),
        }
    }
    pub(super) fn fallback_points(&self, v: usize) -> ([[f32; 2]; 3], Option<[f32; 3]>) {
        if let Some(capture) = &self.indexed {
            let p = capture.indices(v).map(|i| capture.mesh.vertices()[i][0]);
            (p.map(|[x, y, _, _]| [x, y]), Some(p.map(|v| v[2])))
        } else if self.generated.is_some() {
            ([[0.; 2]; 3], None)
        } else {
            (self.vertices[v], None)
        }
    }
}

#[cfg(test)]
mod tests;
