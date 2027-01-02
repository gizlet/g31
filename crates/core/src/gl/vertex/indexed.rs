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
        && !p.fragment_reads_instance_id()
        && (!p.reads_instance_id() || p.hw_instance_id())
        && p.clip_distance_mask() == 0
        && p.flat_mask() == 0
        && p.flat_integer_attribute().is_none()
        && p.draw_slots() == [None; 3]
        && !p.may_discard()
        && !p.writes_point_size()
        && !p.reads_point_coord()
        && p.draws_apart()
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
    let Some(mesh) =
        c.inputs
            .vaos
            .cached_indexed_mesh(state.locations, index, count, instances, base_vertex)?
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
        let active = c.frames.draw_slots() & state.program.written_colors();
        let raster = c
            .raster
            .capture_triangles(state.program.dual_source(), active);
        if raster.expands() || raster.passes() != 1 {
            return Err(INVALID_OPERATION);
        }
        let per_instance = self.mesh.indices().len() / 3;
        let rare = Rare {
            indexed: Some(Box::new(self)),
            ..Rare::NONE
        };
        let raster = c.inputs.share_raster(raster);
        let mut packet = Packet::with(state, raster, per_instance, rare);
        packet.occlusion = c.inputs.queries.occlusion();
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
        if let Some(c) = &self.general_mesh {
            if self.state.program.is_general() {
                return c.extra();
            }
            return Ok(None);
        }
        match &self.indexed {
            Some(c) => c.extra().map(Some),
            None => Ok(self.extra.as_ref()),
        }
    }
    pub(super) fn fallback_uv(&self, v: usize) -> Option<[[f32; 2]; 3]> {
        if let Some(capture) = &self.general_mesh
            && !self.state.program.is_general()
            && self.state.program.uv_attribute().is_some()
        {
            return Some(capture.uv(v));
        }
        None
    }
    pub(super) fn fallback_colors(&self, v: usize) -> Option<[[f32; 4]; 3]> {
        if let Some(capture) = &self.general_mesh
            && !self.state.program.is_general()
            && self.state.program.color_attribute().is_some()
        {
            return Some(capture.colors(v));
        }
        None
    }
    pub(super) fn fallback_points(&self, v: usize) -> ([[f32; 2]; 3], Option<[f32; 3]>) {
        if let Some(capture) = &self.general_mesh {
            return capture.points(v, self.state.program.position_components());
        }
        if let Some(capture) = &self.indexed {
            let p = capture.indices(v).map(|i| capture.mesh.vertices()[i][0]);
            (p.map(|[x, y, _, _]| [x, y]), Some(p.map(|v| v[2])))
        } else if self.generated.is_some() {
            ([[0.; 2]; 3], None)
        } else {
            (self.vertices[v], None)
        }
    }
    pub(super) fn fallback_position_w(&self, v: usize) -> Option<[f32; 3]> {
        if let Some(capture) = &self.general_mesh
            && self.state.program.position_components() == 4
        {
            return Some(capture.w(v));
        }
        None
    }
}

pub(super) struct GeneralCapture {
    pub mesh: Mesh,
    xy_pair0: Option<Arc<[[[f32; 2]; 3]; 2]>>,
    fallback: OnceLock<Box<ExtraStreams>>,
}

#[cold]
#[inline(never)]
fn init_strict_audit(cell: &std::sync::atomic::AtomicU8) -> bool {
    let strict = std::env::var_os("G31_STRICT_AUDIT").as_deref() == Some(std::ffi::OsStr::new("1"));
    cell.store(
        if strict { 2 } else { 1 },
        std::sync::atomic::Ordering::Relaxed,
    );
    strict
}

#[inline(always)]
pub(super) fn strict_audit() -> bool {
    static STRICT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match STRICT.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_strict_audit(&STRICT),
    }
}

pub(super) fn is_color3(p: &g31_compiler::graphics::Program) -> bool {
    !p.is_general()
        && p.four_attributes().is_none()
        && p.position_components() == 3
        && p.uv_attribute().is_some()
        && p.color_attribute().is_some()
        && p.interpolator_count() == 2
        && p.needs_sampled_image()
        && !p.buffer_sampler()
        && p.sampler_count() == 1
        && !p.vertex_only()
        && !p.polygon_input()
}

pub(super) fn eligible_general(c: &Binding, state: &Recorded, primitives: usize) -> bool {
    let p = &state.program;
    !cfg!(any(test, debug_assertions))
        && !strict_audit()
        && (1..=g31_linux::MAX_MESH_PASS_TRIANGLES).contains(&primitives)
        && g31_linux::is_packable_program(p)
        && p.output_mask() != 0
        && c.inputs.queries.only_samples()
}

/// The mesh of a draw, unless its vertices have to be captured one by one.
///
/// # Safety
/// Arrays and indices that are not in buffers have to be readable for all
/// vertices of the draw.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) unsafe fn try_cached_general(
    c: &mut Binding,
    state: &Recorded,
    attr_count: u8,
    index: Option<(usize, usize)>,
    first: usize,
    count: usize,
    instances: usize,
    mode: u32,
    restart: Option<u32>,
    base_vertex: i32,
    primitives: usize,
    range_hint: Option<(u32, u32)>,
) -> Result<Option<(GeneralCapture, bool, budget::Usage)>> {
    if !eligible_general(c, state, primitives) {
        return Ok(None);
    }
    // SAFETY: the caller has made the same promise.
    unsafe {
        cached_general(
            c,
            state,
            attr_count,
            index,
            first,
            count,
            instances,
            mode,
            restart,
            base_vertex,
            primitives,
            range_hint,
        )
    }
}

/// The mesh of a draw whose program and state are eligible.
///
/// # Safety
/// The same as for `try_cached_general`.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn cached_general(
    c: &mut Binding,
    state: &Recorded,
    attr_count: u8,
    index: Option<(usize, usize)>,
    first: usize,
    count: usize,
    instances: usize,
    mode: u32,
    restart: Option<u32>,
    base_vertex: i32,
    primitives: usize,
    range_hint: Option<(u32, u32)>,
) -> Result<Option<(GeneralCapture, bool, budget::Usage)>> {
    let allow_direct_quad = c.inputs.clear.is_some() || !c.inputs.pending.is_empty();
    let first_provoking = c.raster.first_provoking();
    let direct_dev = (state.program.is_general() || attr_count != 2)
        .then_some(c.frames.device.as_ref())
        .flatten();
    if let Some(device) = direct_dev
        && instances == 1
        && restart.is_none()
        && !cfg!(any(test, debug_assertions))
        && !strict_audit()
        // The CPU has to look at some triangles.
        && (allow_direct_quad || mode != TRIANGLES || count != 6)
        && let Some(primitive) = vao::list_of(mode)
    {
        let locations = &state.all_locations[..usize::from(attr_count)];
        let span = (first, count, base_vertex);
        let arrays = &c.inputs.vaos;
        let part = arrays.part(device, locations, primitive, index, span, range_hint);
        if let Some(mesh) = part.filter(|mesh| mesh.primitives() == primitives) {
            let mesh = Mesh::Part(mesh);
            return Ok(GeneralCapture::checked_with_xy(c, state, mesh, None, None)
                .map(|(capture, next)| (capture, false, next)));
        }
    }
    let uploads = direct_dev.map(|device| vao::Uploads {
        device,
        ring: &mut c.inputs.upload_ring,
        integers: state.program.integer_inputs(),
    });
    // SAFETY: the caller has made the same promise.
    let found = unsafe {
        c.inputs.vaos.cached_general_mesh(
            attr_count,
            state.all_locations,
            index,
            first,
            count,
            instances,
            mode,
            restart,
            base_vertex,
            uploads,
            allow_direct_quad,
            first_provoking,
            range_hint,
        )?
    };
    let Some((mesh, static_hit, xy_pair0, xyuv_ok)) = found else {
        return Ok(None);
    };
    let fits = if restart.is_some() || mode == 5 {
        mesh.primitives() <= primitives
    } else {
        mesh.primitives() == primitives
    };
    if !fits {
        return Ok(None);
    }
    let mesh = Mesh::Shared(mesh);
    Ok(
        GeneralCapture::checked_with_xy(c, state, mesh, xy_pair0, xyuv_ok)
            .map(|(capture, next)| (capture, static_hit, next)),
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn capture_general(
    c: &Binding,
    state: &Recorded,
    attr_count: u8,
    order: &vao::VertexOrder,
    index: Option<(usize, usize)>,
    first: usize,
    count: usize,
    mode: u32,
    restart: Option<u32>,
    base_vertex: i32,
    triangles: usize,
) -> Result<Option<(GeneralCapture, budget::Usage)>> {
    if !eligible_general(c, state, triangles) {
        return Ok(None);
    }
    let Some(mesh) = c.inputs.vaos.general_mesh(
        attr_count,
        state.all_locations,
        order,
        index,
        first,
        count,
        mode,
        restart,
        base_vertex,
    )?
    else {
        return Ok(None);
    };
    let tris_ok = if mode == 5 {
        mesh.primitives() <= triangles
    } else {
        mesh.primitives() == triangles
    };
    if !tris_ok {
        return Ok(None);
    }
    Ok(GeneralCapture::checked(c, state, mesh))
}

/// The vertices of a draw.
pub(super) enum Mesh {
    /// Other draws can have them as well.
    Shared(Arc<g31_linux::GeneralMesh>),
    /// They are part of a mesh, and for this draw alone. Programs draw many of
    /// those in a row, and memory for each of them would take most of the time.
    Part(g31_linux::GeneralMesh),
}

impl std::ops::Deref for Mesh {
    type Target = g31_linux::GeneralMesh;
    #[inline]
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Shared(mesh) => mesh,
            Self::Part(mesh) => mesh,
        }
    }
}

impl GeneralCapture {
    pub(super) fn checked(
        c: &Binding,
        state: &Recorded,
        mesh: Arc<g31_linux::GeneralMesh>,
    ) -> Option<(Self, budget::Usage)> {
        Self::checked_with_xy(c, state, Mesh::Shared(mesh), None, None)
    }

    fn checked_with_xy(
        c: &Binding,
        state: &Recorded,
        mesh: Mesh,
        xy_pair0: Option<Arc<[[[f32; 2]; 3]; 2]>>,
        cached_xyuv_ok: Option<bool>,
    ) -> Option<(Self, budget::Usage)> {
        // Both fresh and cached XY and UV slots must form one checked
        // hardware attribute. Otherwise retain the original array gather.
        if mesh.attrs() == 2 && !state.program.is_general() {
            let ok = cached_xyuv_ok.unwrap_or_else(|| mesh.xyuv_bounds().is_some());
            if !ok {
                return None;
            }
        }
        let capture = Self {
            mesh,
            xy_pair0,
            fallback: OnceLock::new(),
        };
        let next = c.inputs.general_mesh_fits(state, &capture)?;
        Some((capture, next))
    }

    /// A mesh that nobody has to look at.
    pub(super) fn part_of_room(
        c: &Binding,
        state: &Recorded,
        mesh: g31_linux::GeneralMesh,
    ) -> Option<(Self, budget::Usage)> {
        Self::checked_with_xy(c, state, Mesh::Part(mesh), None, None)
    }

    /// The mesh if it is for this draw alone.
    pub(super) fn part(&mut self) -> Option<&mut g31_linux::GeneralMesh> {
        match &mut self.mesh {
            Mesh::Part(mesh) => Some(mesh),
            Mesh::Shared(_) => None,
        }
    }

    #[cfg(test)]
    pub(super) fn new(mesh: Arc<g31_linux::GeneralMesh>) -> Self {
        Self {
            mesh: Mesh::Shared(mesh),
            xy_pair0: None,
            fallback: OnceLock::new(),
        }
    }

    pub(super) fn reserved_bytes(&self) -> usize {
        size_of::<Self>() + self.mesh.bytes()
    }

    pub(super) fn attr_xy_pair(&self, slot: usize) -> Option<[[[f32; 2]; 3]; 2]> {
        if slot == 0
            && let Some(tris) = self.xy_pair0.as_deref()
        {
            return Some(*tris);
        }
        if self.mesh.is_direct()
            || self.mesh.primitives() != 2
            || self.mesh.instances() > 1
            || slot >= usize::from(self.mesh.attrs())
        {
            return None;
        }
        let mut tris = [[[0.0f32; 2]; 3]; 2];
        for (ti, tri) in tris.iter_mut().enumerate() {
            let (inst, verts) = self.instance_and_vertices(ti);
            for (k, &v) in verts.iter().enumerate() {
                let p = self.read_vec4(v, inst, slot);
                tri[k] = [p[0], p[1]];
            }
        }
        Some(tris)
    }

    /// Check whether a single-instance tessellated quad-grid mesh (`2..=1024`
    /// even triangles) covers `[-1, 1]^2` without holes after `eval` and with
    /// every triangle passing face culling `keeps(signed_area)`.
    pub(super) fn covers_unit_square_grid(
        &self,
        slot: usize,
        eval: impl Fn([f32; 2]) -> Option<[f32; 2]>,
        keeps: impl Fn(f32) -> bool,
    ) -> bool {
        let count = self.mesh.primitives();
        if self.mesh.is_direct()
            || !(2..=1024).contains(&count)
            || !count.is_multiple_of(2)
            || self.mesh.instances() > 1
            || slot >= usize::from(self.mesh.attrs())
        {
            return false;
        }
        let mut tris = Vec::with_capacity(count);
        for ti in 0..count {
            let (inst, verts) = self.instance_and_vertices(ti);
            let mut tri = [[0.0f32; 2]; 3];
            for (k, &v) in verts.iter().enumerate() {
                let p = self.read_vec4(v, inst, slot);
                let Some(ndc) = eval([p[0], p[1]]) else {
                    return false;
                };
                tri[k] = ndc;
            }
            let area = (tri[1][0] - tri[0][0]) * (tri[2][1] - tri[0][1])
                - (tri[2][0] - tri[0][0]) * (tri[1][1] - tri[0][1]);
            if !keeps(area) {
                return false;
            }
            tris.push(tri);
        }
        crate::preload::quad_grid_covers_unit_square(&tris)
    }

    pub(super) fn attr_xyz_pair(&self, slot: usize) -> Option<[[[f32; 3]; 3]; 2]> {
        if self.mesh.is_direct()
            || self.mesh.primitives() != 2
            || self.mesh.instances() > 1
            || slot >= usize::from(self.mesh.attrs())
        {
            return None;
        }
        let mut tris = [[[0.0f32; 3]; 3]; 2];
        for (ti, tri) in tris.iter_mut().enumerate() {
            let (inst, verts) = self.instance_and_vertices(ti);
            for (k, &v) in verts.iter().enumerate() {
                let p = self.read_vec4(v, inst, slot);
                tri[k] = [p[0], p[1], p[2]];
            }
        }
        Some(tris)
    }

    pub(super) fn for_each_xyz(
        &self,
        slot: usize,
        max_tris: usize,
        mut f: impl FnMut([f32; 3]) -> bool,
    ) -> bool {
        let tris = self.mesh.primitives();
        if self.mesh.is_direct()
            || tris == 0
            || tris > max_tris
            || self.mesh.instances() > 1
            || slot >= usize::from(self.mesh.attrs())
        {
            return false;
        }
        for ti in 0..tris {
            let (inst, verts) = self.instance_and_vertices(ti);
            for &v in &verts {
                let p = self.read_vec4(v, inst, slot);
                if !f([p[0], p[1], p[2]]) {
                    return false;
                }
            }
        }
        true
    }

    pub(super) fn enqueue_prechecked(
        self,
        c: &mut Binding,
        state: Recorded,
        draw_slots: u8,
        next: budget::Usage,
    ) -> Result<()> {
        let active = draw_slots & state.program.written_colors();
        let raster = self.raster(c, &state, active)?;
        self.enqueue_captured(c, state, raster, next)
    }

    pub(super) fn enqueue_captured(
        self,
        c: &mut Binding,
        state: Recorded,
        raster: Arc<crate::gl::raster::Captured>,
        next: budget::Usage,
    ) -> Result<()> {
        let per_instance = self.mesh.primitives() / self.mesh.instances().max(1);
        if raster.uses_stencil() {
            c.frames.set_stencil_dirty(true);
        }
        let packet = Packet {
            state,
            raster,
            per_instance,
            occlusion: c.inputs.queries.occlusion(),
            general_mesh: Some(self),
            rare: None,
        };
        c.inputs.push_general_packet(packet, next)
    }

    /// The state for its primitives.
    fn raster(
        &self,
        c: &mut Binding,
        state: &Recorded,
        active: u8,
    ) -> Result<Arc<crate::gl::raster::Captured>> {
        let raster = c
            .raster
            .for_mesh(c.client, self.mesh.primitive(), &state.program, active);
        if raster.expands() || raster.passes() != 1 {
            return Err(INVALID_OPERATION);
        }
        Ok(c.inputs.share_raster(raster))
    }

    pub(super) fn enqueue(self, c: &mut Binding, state: Recorded, admitted: bool) -> Result<()> {
        let primitives = self.mesh.primitives();
        let per_instance = primitives / self.mesh.instances().max(1);
        if !admitted {
            admit(c, primitives)?;
        }
        let active = c.frames.draw_slots() & state.program.written_colors();
        let packet = Packet {
            raster: self.raster(c, &state, active)?,
            state,
            per_instance,
            occlusion: c.inputs.queries.occlusion(),
            general_mesh: Some(self),
            rare: None,
        };
        enqueue(c, packet)
    }

    /// The instance and the vertices of a primitive. One with fewer than three
    /// has the last one several times.
    fn instance_and_vertices(&self, primitive: usize) -> (usize, [usize; 3]) {
        let instances = self.mesh.instances().max(1);
        let per = self.mesh.primitives() / instances;
        let corners = self.mesh.primitive().vertices();
        let first = primitive % per * corners;
        let vertices = std::array::from_fn(|k| {
            let at = first + k.min(corners - 1);
            if self.mesh.indices_len() > 0 {
                self.mesh.read_index_u32(at) as usize
            } else {
                at
            }
        });
        (primitive / per, vertices)
    }

    fn read_vec4(&self, vertex: usize, inst: usize, slot: usize) -> [f32; 4] {
        self.mesh.read_vec4(vertex, inst, slot)
    }

    fn points(&self, tri: usize, pos_comps: u8) -> ([[f32; 2]; 3], Option<[f32; 3]>) {
        let (inst, verts) = self.instance_and_vertices(tri);
        let p = verts.map(|vi| self.read_vec4(vi, inst, 0));
        let xy = p.map(|v| [v[0], v[1]]);
        let z = (pos_comps >= 3).then(|| p.map(|v| v[2]));
        (xy, z)
    }

    fn w(&self, tri: usize) -> [f32; 3] {
        let (inst, verts) = self.instance_and_vertices(tri);
        verts.map(|vi| self.read_vec4(vi, inst, 0)[3])
    }

    fn uv(&self, tri: usize) -> [[f32; 2]; 3] {
        let (inst, verts) = self.instance_and_vertices(tri);
        verts.map(|vi| {
            let v = self.read_vec4(vi, inst, 1);
            [v[0], v[1]]
        })
    }

    fn colors(&self, tri: usize) -> [[f32; 4]; 3] {
        let (inst, verts) = self.instance_and_vertices(tri);
        verts.map(|vi| self.read_vec4(vi, inst, 2))
    }

    fn extra(&self) -> Result<Option<&ExtraStreams>> {
        let attrs = usize::from(self.mesh.attrs());
        if attrs <= 1 {
            return Ok(None);
        }
        if self.fallback.get().is_none() {
            let tris = self.mesh.primitives();
            let mut out = Vec::new();
            out.try_reserve_exact(tris).map_err(|_| OUT_OF_MEMORY)?;
            for t in 0..tris {
                let (inst, verts) = self.instance_and_vertices(t);
                let mut rows = [[[0.0f32; 4]; 3]; 3];
                for slot in 1..attrs.min(4) {
                    for (k, &vi) in verts.iter().enumerate() {
                        rows[slot - 1][k] = self.read_vec4(vi, inst, slot);
                    }
                }
                out.push(rows);
            }
            let _ = self.fallback.set(Box::new(out));
        }
        Ok(Some(self.fallback.get().ok_or(INVALID_OPERATION)?.as_ref()))
    }
}

#[cfg(test)]
mod tests;
