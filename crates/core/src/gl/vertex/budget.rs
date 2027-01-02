//! Bound each context's queued CPU data, including the temporary arrays used
//! to flush it. Shared buffer and texture storage have separate group budgets.
use super::super::texture::Prepared;
use super::*;
use g31_linux::ClearColor;
use g31_linux::RenderOp;

const MAX_BYTES: usize = 35 << 20;

/// Primitives that can be recorded. More than one pass can do of them are
/// submitted in parts.
pub(super) fn limit() -> usize {
    if audited() {
        g31_linux::MAX_MESH_PASS_TRIANGLES
    } else {
        64 << 20
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(super) struct Usage {
    triangles: usize,
    /// Those of them in draws that a pass does as a whole.
    whole: usize,
    streams: usize,
    /// Bytes that the vertex shaders write.
    pub(super) outputs: usize,
    pub(super) expansion: polygon::Budget,
}

impl Usage {
    pub(super) fn triangles(&self) -> usize {
        self.triangles
    }
    pub fn check_count(self, n: usize) -> Result<()> {
        if n > limit().saturating_sub(self.triangles) {
            return Err(OUT_OF_MEMORY);
        }
        Ok(())
    }
}

fn allocation<T>(v: &Vec<T>) -> usize {
    v.capacity() * size_of::<T>()
}

// Keep admission O(1) for many small draws. Account for geometric growth
// before allocating, including any capacity retained from an earlier pass.
fn queue_space<T>(queue: &Vec<T>, push: bool) -> usize {
    let growth = if push && queue.len() == queue.capacity() {
        queue.capacity().max(4)
    } else {
        0
    };
    (queue.capacity() + growth) * size_of::<T>()
}

fn push<T>(queue: &mut Vec<T>, value: T) -> Result<()> {
    if queue.len() == queue.capacity() {
        queue
            .try_reserve_exact(queue.capacity().max(4))
            .map_err(|_| OUT_OF_MEMORY)?;
    }
    queue.push(value);
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Entry {
    /// Primitives that can need a command each.
    Single,
    /// A draw that stays whole.
    Whole,
    Clear,
    Barrier,
}

/// Whether a pass draws such vertices at once. `Layout::commands` refuses too
/// many of them if something else in the pass makes it take them apart.
fn stays_whole(state: &Recorded) -> bool {
    !cfg!(any(test, debug_assertions))
        && !indexed::strict_audit()
        && g31_linux::is_packable_program(&state.program)
}

impl Packet {
    fn stays_whole(&self) -> bool {
        self.mesh() || stays_whole(&self.state) && self.generated.is_none()
    }

    /// Bytes that the draw keeps in lists of its own.
    fn host_bytes(&self) -> usize {
        let generated = self.generated.as_ref();
        generated.map_or(0, |g| {
            size_of::<geometry::Generated>() + allocation(&g.outputs)
        }) + self.edges.bytes()
            + self.state.values.heap_bytes()
            + self
                .state
                .second_texture
                .as_deref()
                .map_or(0, std::mem::size_of_val)
            + allocation(&self.state.extra_textures)
            + allocation(&self.vertices)
            + self.position_z.as_ref().map_or(0, allocation)
            + self.position_w.as_ref().map_or(0, allocation)
            + self.uv.as_ref().map_or(0, allocation)
            + self.colors.as_ref().map_or(0, allocation)
            + self.flat_integer.as_ref().map_or(0, allocation)
            + self.extra.as_ref().map_or(0, allocation)
            + self
                .indexed
                .as_ref()
                .map_or(0, |mesh| mesh.reserved_bytes())
            + self
                .general_mesh
                .as_ref()
                .map_or(0, |mesh| mesh.reserved_bytes())
    }
}

impl Inputs {
    pub(super) fn packet_bytes(&self) -> usize {
        self.budget.streams + self.pending.len() * size_of::<Packet>()
    }

    pub(super) fn operation_count(&self) -> usize {
        // A clear occupies one RenderOp but generates two GPU triangles.
        self.budget.triangles - self.clears.len()
    }

    fn projected(
        &self,
        n: usize,
        streams: usize,
        entry: Entry,
        scratch: usize,
        expansion: polygon::Budget,
    ) -> Result<Usage> {
        self.budget.check_count(n)?;
        let whole = entry == Entry::Whole;
        let draw = whole || entry == Entry::Single;
        let clear = entry == Entry::Clear;
        let next = Usage {
            outputs: self.budget.outputs,
            expansion,
            triangles: self.budget.triangles + n,
            whole: self.budget.whole + if whole { n } else { 0 },
            streams: self
                .budget
                .streams
                .checked_add(streams)
                .ok_or(OUT_OF_MEMORY)?,
        };
        let ops = next.triangles - next.whole - self.clears.len() - usize::from(clear);
        if ops > MAX_TRIANGLES && audited() {
            return Err(OUT_OF_MEMORY);
        }
        let ops = ops.min(MAX_TRIANGLES);
        let deferred = expansion.host_bytes()
            + ops * size_of::<RenderOp>().max(size_of::<g31_linux::MrtOp>())
            + (self.pending.len() + usize::from(draw))
                * (size_of::<Option<Prepared>>() + size_of::<query::Occlusion>());
        let arrays = queue_space(&self.pending, draw)
            + queue_space(&self.clears, clear)
            + queue_space(&self.barriers, entry == Entry::Barrier);
        // The index scratch space has gone away by the time flush builds
        // its RenderOps. Neither can coexist with another GL call here.
        let overhead = arrays + deferred.max(scratch);
        if overhead > MAX_BYTES || next.streams > MAX_BYTES - overhead {
            return Err(OUT_OF_MEMORY);
        }
        Ok(next)
    }

    pub(super) fn check_draw(&self, state: &Recorded, n: usize, count: usize) -> Result<()> {
        // Reject an oversized draw before reading even the first client
        // index. The per-vertex streams have tight, independent allocations.
        self.budget.check_count(n)?;
        let extra_lanes = if state.program.four_attributes().is_some()
            || (state.program.is_general() && state.program.general_attributes().len() > 1)
        {
            12
        } else {
            0
        };
        let lanes = usize::from(state.program.position_components())
            + 2 * usize::from(state.program.uv_attribute().is_some())
            + 4 * usize::from(state.program.color_attribute().is_some())
            + usize::from(state.program.flat_integer_attribute().is_some())
            + extra_lanes;
        let streams = state.values.heap_bytes()
            + n * 3 * lanes * size_of::<f32>()
            + state
                .second_texture
                .as_deref()
                .map_or(0, std::mem::size_of_val)
            + allocation(&state.extra_textures);
        let scratch = count.checked_mul(size_of::<usize>()).ok_or(OUT_OF_MEMORY)?;
        let entry = if stays_whole(state) {
            Entry::Whole
        } else {
            Entry::Single
        };
        self.projected(n, streams, entry, scratch, self.budget.expansion)
            .map(|_| ())
    }

    pub(super) fn check_capture(&self, n: usize, indices: usize, assembly: usize) -> Result<()> {
        let scratch = (n * size_of::<g31_linux::Vertex>() + indices * size_of::<usize>())
            .max(assembly * size_of::<usize>());
        let overhead =
            allocation(&self.pending) + allocation(&self.clears) + allocation(&self.barriers);
        if self.budget.streams + overhead + scratch > MAX_BYTES {
            return Err(OUT_OF_MEMORY);
        }
        Ok(())
    }
    pub(super) fn indexed_fits(&self, state: &Recorded, capture: &indexed::Capture) -> bool {
        self.projected(
            capture.mesh.triangles(),
            state.values.heap_bytes() + capture.reserved_bytes(),
            Entry::Whole,
            0,
            self.budget.expansion,
        )
        .is_ok()
    }
    pub(super) fn general_mesh_fits(
        &self,
        state: &Recorded,
        capture: &indexed::GeneralCapture,
    ) -> Option<Usage> {
        let streams = state.values.heap_bytes()
            + state
                .second_texture
                .as_deref()
                .map_or(0, std::mem::size_of_val)
            + allocation(&state.extra_textures)
            + capture.reserved_bytes();
        self.projected(
            capture.mesh.primitives(),
            streams,
            Entry::Whole,
            0,
            self.budget.expansion,
        )
        .ok()
    }
    #[inline]
    pub(super) fn push_general_packet(&mut self, packet: Packet, next: Usage) -> Result<()> {
        let facts = self.facts.and(packet.facts());
        let outputs = next.outputs + packet.output_bytes();
        push(&mut self.pending, packet)?;
        self.facts = facts;
        self.budget = Usage { outputs, ..next };
        Ok(())
    }
    /// Whether a draw with `primitives` can be the end of the last one: nothing
    /// but its vertices is different, and nothing has come between them.
    pub(super) fn goes_on(
        &self,
        state: &Recorded,
        raster: &Arc<crate::gl::raster::Captured>,
        primitives: usize,
    ) -> bool {
        let Some(last) = self.pending.last() else {
            return false;
        };
        let counted = match (&last.occlusion, self.queries.occlusion()) {
            (None, None) => true,
            (Some(a), Some(b)) => a.ptr_eq(&b),
            _ => false,
        };
        counted
            && last.rare.is_none()
            && Arc::ptr_eq(&last.raster, raster)
            && Arc::ptr_eq(&last.state.source, &state.source)
            && last.state.values.same(&state.values)
            && !state.program.reads_primitive_id()
            && self.clears.last().is_none_or(|c| c.0 < self.pending.len())
            && self
                .barriers
                .last()
                .is_none_or(|&at| at < self.operation_count())
            && self.budget.triangles + primitives < g31_linux::MAX_MESH_PASS_TRIANGLES
    }

    /// The last draw has got more primitives and vertices.
    pub(super) fn grow_last(&mut self, primitives: usize, vertices: usize) {
        let Some(last) = self.pending.last_mut() else {
            return;
        };
        last.per_instance += primitives;
        self.budget.triangles += primitives;
        self.budget.whole += primitives;
        self.budget.outputs += vertices * last.vertex_bytes();
    }

    pub(super) fn push_packet(&mut self, packet: Packet, page: usize) -> Result<()> {
        let mut next = self.projected(
            packet.primitives() * packet.raster.passes(),
            packet.host_bytes(),
            if packet.stays_whole() {
                Entry::Whole
            } else {
                Entry::Single
            },
            0,
            self.budget.expansion.with_packet(&packet, page)?,
        )?;
        next.outputs += packet.output_bytes();
        let facts = self.facts.and(packet.facts());
        push(&mut self.pending, packet)?;
        self.facts = facts;
        self.budget = next;
        Ok(())
    }

    /// Work out again what the recorded draws and clears need.
    pub(super) fn recount(&mut self) {
        let mut sum = Usage {
            triangles: 2 * self.clears.len(),
            ..Usage::default()
        };
        for packet in &self.pending {
            let triangles = packet.primitives() * packet.raster.passes();
            sum.triangles += triangles;
            sum.whole += if packet.stays_whole() { triangles } else { 0 };
            sum.streams += packet.host_bytes();
            sum.outputs += packet.output_bytes();
        }
        self.budget = Usage {
            expansion: self.budget.expansion,
            ..sum
        };
    }

    pub(super) fn push_clear(
        &mut self,
        state: super::super::raster::State,
        mask: u32,
        color: ClearColor,
    ) -> Result<()> {
        let next = self.projected(2, 0, Entry::Clear, 0, self.budget.expansion)?;
        push(&mut self.clears, (self.pending.len(), state, mask, color))?;
        self.budget = next;
        Ok(())
    }

    pub(super) fn remove_leading_clear(&mut self) {
        self.clears.remove(0);
        self.budget.triangles = self.budget.triangles.saturating_sub(2);
    }

    pub(super) fn push_barrier(&mut self) -> Result<()> {
        // The load clear is op zero. A masked clear occupies one position
        // even though the Linux pass may expand it to several triangles.
        let position = self.operation_count();
        if self.barriers.last() == Some(&position) {
            return Ok(());
        }
        self.projected(0, 0, Entry::Barrier, 0, self.budget.expansion)?;
        push(&mut self.barriers, position)
    }

    pub(super) fn discard_packets(&mut self) {
        // The next pass probably needs as much. Growing step by step takes
        // longer than all else that happens here.
        fn discard<T>(queue: &mut Vec<T>) {
            if allocation(queue) > 256 << 10 {
                *queue = Vec::new();
            } else {
                queue.clear();
            }
        }
        discard(&mut self.pending);
        discard(&mut self.clears);
        discard(&mut self.barriers);
        self.facts = Facts::default();
        self.budget = Usage::default();
    }
}
