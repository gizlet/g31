//! A single-sample GL list keeps each draw's ordering and frozen state.
use super::*;
use crate::{ColorAttachment, ColorLoad, RenderOp};

impl Device {
    /// Try an entire pass before its first submit. Only `Ok(None)` allows
    /// the caller to retry this pass with the ordinary per-triangle path.
    #[allow(
        clippy::too_many_arguments,
        reason = "Matches the streamed pass with one triangle count per application draw"
    )]
    pub fn try_render_packed(
        &self,
        dst: ColorAttachment<'_>,
        offset: u64,
        load: ColorLoad<'_>,
        ops: &[RenderOp<'_>],
        packet_sizes: &[usize],
        depth: Option<DepthStencil<'_>>,
        restore: bool,
        inputs: &[&Fence],
    ) -> io::Result<Option<Fence>> {
        let ColorLoad::Clear(color) = load else {
            return Ok(None);
        };
        if (dst.bgra && super::strict_audit()) || restore {
            return Ok(None);
        }
        let Some((draws, lists)) = capture(
            dst.size,
            dst.stride,
            color,
            ops,
            packet_sizes,
            depth.is_some(),
        )?
        else {
            return Ok(None);
        };
        self.submit_lists(
            PreparedLists {
                draws,
                lists,
                size: dst.size,
                stride: dst.stride,
                depth: depth.is_some(),
            },
            dst,
            offset,
            depth,
            inputs,
        )
        .map(Some)
    }

    /// Submit one prepared clear pass exactly once. Validate the target again
    /// before constructing either chain. Errors may follow a partial submit.
    pub fn submit_lists(
        &self,
        batch: PreparedLists<'_>,
        dst: ColorAttachment<'_>,
        offset: u64,
        depth: Option<DepthStencil<'_>>,
        inputs: &[&Fence],
    ) -> io::Result<Fence> {
        self.submit_lists_after(batch, dst, offset, depth, inputs, None)
    }

    /// Submit one prepared clear pass, optionally serializing only its fragment
    /// stage (`JS0`) behind an earlier fence on the same target while letting
    /// vertex/tiler (`JS1`) run immediately.
    pub fn submit_lists_after(
        &self,
        batch: PreparedLists<'_>,
        dst: ColorAttachment<'_>,
        offset: u64,
        depth: Option<DepthStencil<'_>>,
        inputs: &[&Fence],
        fs_wait: Option<&Fence>,
    ) -> io::Result<Fence> {
        if (dst.bgra && super::strict_audit())
            || dst.size != batch.size
            || dst.stride != batch.stride
            || depth.is_some() != batch.depth
        {
            return Err(invalid("packed list attachment changed"));
        }
        let PreparedLists { draws, lists, .. } = batch;
        let offset = u32::try_from(offset).map_err(|_| invalid("packed color offset overflow"))?;
        dst.validate(self, offset)?;
        if let Some(d) = depth
            && (d.buffer.file_id() != self.id()
                || d.buffer.is_heap()
                || d.buffer.handle() == dst.buffer.handle()
                || d.buffer.shares_image(dst.buffer)
                || !(0.0..=1.0).contains(&d.clear_depth)
                || d.buffer.size() < u64::from(pass::footprint(dst.size, d.stride)?))
        {
            return Err(invalid("invalid packed D24S8 attachment"));
        }
        let mut commands = Vec::new();
        commands
            .try_reserve_exact(draws.len())
            .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
        commands.extend(draws.iter().map(|d| d.draw));
        let mut plan = Plan::new(&commands)?;
        if dst.bgra {
            plan.order = StoreOrder::Bgra;
        }
        plan.forward = forward::Policy::new(self.1.forward_pixels);
        plan.packed = Some(&lists);
        plan.fs_wait = fs_wait;
        plan.output_offset = offset;
        plan.depth = depth.map(DepthInfo::from);
        self.submit_plan(plan, &draws, dst.buffer, depth, inputs, None)
            .map(|s| s.finish)
    }
}

use crate::triangle::pass;
use triangle::list::{Layout, Vertex};
mod addresses;
mod arrays;
use arrays::Group;
pub use arrays::{PreparedLists, TriangleArrays};
mod heap;
mod indexed;
pub(super) mod trace;
pub(in crate::triangle) use heap::heap_bytes;
pub use indexed::{IndexedMesh, ListDraw};
#[cfg(test)]
mod tests;

/// Maximum triangle count represented by one packed VS/Tiler pair.
pub const MAX_PACKED_TRIANGLES: usize = 64;
/// Maximum application draws in one packed pass.
pub const MAX_PACKED_DRAWS: usize = 64;
/// A tighter per-pass limit applies when the scissor does not restrict coverage.
pub const MAX_PACKED_PASS_TRIANGLES: usize = 2 * input::MAX_BATCH_DRAWS;

/// Large passes retain their original draw boundaries. Each packet is
/// lowered into bounded lists after checking the whole pass, including
/// the last instance, before any GPU submission.
pub const MAX_MESH_PASS_TRIANGLES: usize = 32 * input::MAX_BATCH_DRAWS;
const LIST_LIMIT: usize = triangle::list::MAX_TRIANGLES;
const _: () = assert!(MAX_PACKED_TRIANGLES <= LIST_LIMIT && LIST_LIMIT <= input::MAX_BATCH_DRAWS);

// Even the four-input path uses at most 96 bytes per vertex, including
// the writable position and varying. Each span has <= 48 bytes padding.
const LIMIT: usize =
    MAX_MESH_PASS_TRIANGLES * 3 * 96 + MAX_PACKED_DRAWS * (GEOMETRY_BYTES + 4 * 48);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Inputs {
    Quad,
    Color,
    Four,
    Position,
}

impl Inputs {
    fn for_program(p: &Program) -> Option<Self> {
        if p.four_attributes().is_some() {
            return (p.interpolator_count() == 1
                && !p.needs_sampled_image()
                && p.position_components() == 3
                && p.uv_attribute().is_none()
                && p.color_attribute().is_none())
            .then_some(Self::Four);
        }
        match (
            p.position_components(),
            p.uv_attribute().is_some(),
            p.color_attribute().is_some(),
            p.interpolator_count(),
            p.needs_sampled_image(),
        ) {
            (2, true, false, 1, true) => Some(Self::Quad),
            (3, true, true, 2, true) => Some(Self::Color),
            (3, false, false, 1, false) => Some(Self::Position),
            _ => None,
        }
    }

    fn streams(self) -> usize {
        if self == Self::Color { 2 } else { 1 }
    }

    fn layout(self, vertices: usize) -> io::Result<Layout> {
        match self {
            Self::Four => Layout::four_attributes(vertices),
            Self::Position => Layout::position(vertices, 3, false),
            Self::Quad | Self::Color => Layout::new(vertices, self.streams()),
        }
        .map_err(io::Error::other)
    }
}

#[derive(Debug, Clone, Copy)]
pub(in crate::triangle) struct Block {
    // GPU byte offset including the headers, and the independent offset
    // in the CPU staging vector, which omits indexed output streams.
    start: usize,
    source: usize,
    inputs: Inputs,
    // Always count the complete application work for tile and heap bounds.
    // For an indexed draw this is index_count * instance_count.
    pub(in crate::triangle) vertices: usize,
    native: Option<triangle::native::Layout>,
}

impl Block {
    fn staged_bytes(self) -> io::Result<usize> {
        match self.native {
            Some(layout) => Ok(layout.input_bytes()),
            None => self.bytes(),
        }
    }

    fn bytes(self) -> io::Result<usize> {
        if let Some(layout) = self.native {
            if self.inputs != Inputs::Four
                || self.vertices != layout.indices() * layout.instances()
                || self.vertices < 6
            {
                return Err(invalid("inconsistent indexed layout"));
            }
            Ok(layout.bytes())
        } else {
            Ok(self.layout()?.bytes())
        }
    }
    fn layout(self) -> io::Result<Layout> {
        let min_verts = if super::strict_audit() { 6 } else { 3 };
        if self.native.is_some()
            || !(min_verts..=LIST_LIMIT * 3).contains(&self.vertices)
            || !self.vertices.is_multiple_of(3)
        {
            return Err(invalid("invalid packed draw dimensions"));
        }
        self.inputs.layout(self.vertices)
    }
    fn arena(self, base: u64) -> io::Result<u64> {
        base.checked_add(self.start as u64)
            .ok_or(invalid("packed storage address overflow"))
    }
    pub(super) fn bind(
        self,
        b: &mut [u8; GEOMETRY_BYTES],
        geometry: u64,
        base: u64,
        lists: &Lists,
        idvs: Option<(u64, u64)>,
    ) -> io::Result<()> {
        if let Some(layout) = self.native {
            if !super::strict_audit() {
                if let Some((pos_va, var_va)) = idvs
                    && layout.idvs_aligned()
                {
                    layout.bind_idvs_fast(b, geometry, self.arena(base)?, pos_va, var_va);
                } else {
                    layout.bind_staged_fast(b, geometry, self.arena(base)?);
                }
                return Ok(());
            }
            return layout
                .bind_staged(b, geometry, self.arena(base)?, lists.staged(self)?)
                .map_err(io::Error::other);
        }
        let layout = self.layout()?;
        if !super::strict_audit() {
            layout.bind_fast(b, geometry, self.arena(base)?);
            return Ok(());
        }
        layout
            .bind(b, geometry, self.arena(base)?, layout.bytes())
            .map_err(io::Error::other)
    }
    pub(super) fn validate(
        self,
        index: usize,
        state: &RasterState,
        b: &[u8; GEOMETRY_BYTES],
        size: [u32; 2],
        base: u64,
        lists: &Lists,
    ) -> io::Result<()> {
        let geometry = base
            .checked_add((index * GEOMETRY_BYTES) as u64)
            .ok_or(invalid("packed job address overflow"))?;
        if let Some(layout) = self.native {
            return layout
                .validate_staged(
                    state,
                    b,
                    size,
                    geometry,
                    self.arena(base)?,
                    lists.staged(self)?,
                )
                .map_err(io::Error::other);
        }
        let layout = self.layout()?;
        layout
            .validate(state, b, size, geometry, self.arena(base)?, layout.bytes())
            .map_err(io::Error::other)
    }
}

pub(super) struct Lists {
    pub(super) trace: bool,
    pub(super) scissored: bool,
    pub(super) blocks: Vec<Block>,
    pub(super) data: Vec<u8>,
    pub(super) shared: Option<std::sync::Arc<[u8]>>,
}

pub(super) struct UploadRanges {
    count: usize,
    spans: [(usize, usize, usize); MAX_PACKED_DRAWS],
}
impl UploadRanges {
    /// Reinitialize the gaps between complete VS outputs. The closed
    /// packed pipeline writes a full 16-byte position and each 16-byte
    /// varying before the dependent tiler reads them. An instanced list
    /// strides over padded vertices which do not run the VS.
    pub(super) fn reset_padding(&self, dst: &mut [u8], lists: &Lists) {
        for (block, &(at, _, bytes)) in lists.blocks.iter().zip(&self.spans[..self.count]) {
            let input_end = at + bytes;
            let start = input_end.next_multiple_of(64);
            dst[input_end..start].fill(0);
            let (live, stride, rows) = match block.native {
                Some(l) => (l.vertices() * 16, l.padded_vertices() * 16, l.instances()),
                None => (block.vertices * 16, block.vertices * 16, 1),
            };
            let len = stride * rows;
            let span = len.next_multiple_of(64);
            for stream in 0..=block.inputs.streams() {
                let off = start + stream * span;
                if live != stride {
                    for row in dst[off..off + len].chunks_exact_mut(stride) {
                        row[live..].fill(0);
                    }
                }
                dst[off + len..off + span].fill(0);
            }
        }
    }

    pub(super) fn copy(&self, dst: &mut [u8], headers: &[u8], data: &[u8]) {
        dst[..headers.len()].copy_from_slice(headers);
        for &(at, from, length) in &self.spans[..self.count] {
            dst[at..at + length].copy_from_slice(&data[from..from + length]);
        }
    }
}

impl Lists {
    pub(super) fn single_indexed_layout(
        &self,
    ) -> Option<(&std::sync::Arc<[u8]>, triangle::native::Layout)> {
        if self.blocks.len() == 1
            && let Some(shared) = &self.shared
            && let Some(layout) = self.blocks[0].native
        {
            return Some((shared, layout));
        }
        None
    }
    // Favor a contiguous clear for small records and for short padded
    // rows which otherwise require a tiny memset for every instance.
    pub(super) fn prefer_sparse_upload(&self, payload: usize) -> bool {
        payload >= self.blocks.len() * 1024
            && !self.blocks.iter().any(|b| {
                b.native
                    .is_some_and(|l| l.vertices() < 32 && l.vertices() != l.padded_vertices())
            })
    }

    /// Only the immutable prefixes are inputs. The vertex shader writes
    /// positions and varyings, including the per-instance separation in
    /// the private BO. No previous output data is uploaded.
    pub(super) fn upload_ranges(&self) -> io::Result<UploadRanges> {
        let mut ranges = UploadRanges {
            count: 0,
            spans: [(0, 0, 0); MAX_PACKED_DRAWS],
        };
        self.validate(self.blocks.len())?;
        for block in &self.blocks {
            let length = if let Some(layout) = block.native {
                layout.index_offset() + layout.indices() * size_of::<u16>()
            } else {
                block.vertices * block.layout()?.stride()
            };
            if length > block.bytes()? || length > block.staged_bytes()? {
                return Err(invalid("vertex upload exceeds its arena"));
            }
            ranges.spans[ranges.count] = (block.start, block.source, length);
            ranges.count += 1;
        }
        Ok(ranges)
    }
    pub(super) fn staged_bytes(&self) -> &[u8] {
        self.shared.as_deref().unwrap_or(&self.data)
    }
    fn payload(&self, block: Block) -> io::Result<&[u8]> {
        let bytes = block.staged_bytes()?;
        self.staged_bytes()
            .get(block.source..)
            .and_then(|tail| tail.get(..bytes))
            .ok_or_else(|| invalid("truncated private mesh"))
    }
    fn staged(&self, block: Block) -> io::Result<triangle::native::Staged<'_>> {
        Ok(triangle::native::Staged {
            inputs: self.payload(block)?,
            arena_bytes: block.bytes()?,
        })
    }
    /// Verify both layouts and return the full geometry BO size with headers.
    pub(super) fn validate(&self, draws: usize) -> io::Result<usize> {
        if draws == 0 || draws > MAX_PACKED_DRAWS || self.blocks.len() != draws {
            return Err(invalid("packed draw count mismatch"));
        }
        let mut next = draws * GEOMETRY_BYTES;
        let mut staged = 0;
        let mut total = 0;
        for &block in &self.blocks {
            if next != block.start || staged != block.source {
                return Err(invalid("overlapping or missing packed arrays"));
            }
            next += block.bytes()?;
            staged += block.staged_bytes()?;
            total += block.vertices / 3;
        }
        let limit =
            if !super::strict_audit() || self.blocks.iter().any(|b| b.inputs == Inputs::Four) {
                MAX_MESH_PASS_TRIANGLES
            } else if self.scissored && !super::strict_audit() {
                MAX_PACKED_DRAWS * MAX_PACKED_TRIANGLES
            } else {
                MAX_PACKED_PASS_TRIANGLES
            };
        if total > limit || next > LIMIT || self.staged_bytes().len() != staged {
            return Err(invalid("truncated packed vertex data"));
        }
        Ok(next)
    }

    pub(super) fn block(&self, i: usize) -> io::Result<Block> {
        self.blocks
            .get(i)
            .copied()
            .ok_or(invalid("missing packed draw"))
    }
}

fn tiles([w, h]: [u32; 2], scissor: Option<[i32; 4]>) -> u64 {
    let full = u64::from(w.div_ceil(16)) * u64::from(h.div_ceil(16));
    let Some([x, y, s, t]) = scissor else {
        return full;
    };
    if s < 0 || t < 0 {
        return full;
    }
    let span = |p: i32, n: i32, d: u32| {
        let lo = i64::from(p).clamp(0, i64::from(d)) as u64;
        let hi = (i64::from(p) + i64::from(n)).clamp(0, i64::from(d)) as u64;
        if hi <= lo {
            0
        } else {
            hi.div_ceil(16) - lo / 16
        }
    };
    span(x, s, w) * span(y, t, h)
}

fn compatible(p: &Program) -> bool {
    Inputs::for_program(p).is_some()
        && !p.buffer_sampler()
        && p.output_mask() == 1
        && !p.dual_source()
        && !p.vertex_only()
        && !p.polygon_input()
        && !p.writes_point_size()
        && !p.reads_point_coord()
        && p.clip_distance_mask() == 0
        && p.flat_mask() == 0
        && !p.may_discard()
        && !p.restores_depth()
        && !p.reads_instance_id()
        && !p.reads_primitive_id()
        && p.flat_integer_attribute().is_none()
        && p.draw_slots() == [None; 3]
}

// Only these vertex attributes vary between consecutive triangle records.
// Primitive IDs have been proven inactive for both shader stages.
pub(super) fn fixed(state: RasterState) -> RasterState {
    RasterState {
        uv: None,
        colors: None,
        position_z: None,
        primitive_id: 0,
        instance_id: 0,
        ..state
    }
}
fn matches(
    first: &RasterDraw<'_>,
    item: &RasterDraw<'_>,
    index: usize,
    per_instance: usize,
) -> bool {
    std::ptr::eq(first.draw.program, item.draw.program)
        && std::ptr::eq(first.draw.uniforms, item.draw.uniforms)
        && match (first.texture, item.texture) {
            (Some(a), Some(b)) => std::ptr::eq(a, b),
            (None, None) => true,
            _ => false,
        }
        && item.occlusion.is_none()
        && item.state.primitive_id == (index % per_instance) as u32
        && item.state.instance_id == (index / per_instance) as u32
        && fixed(first.state) == fixed(item.state)
        && item.draw.triangle.clear == first.draw.triangle.clear
        && item.draw.triangle.color == first.draw.triangle.color
}

fn capture<'a>(
    size: [u32; 2],
    stride: u32,
    color: [u8; 4],
    mut ops: &[RenderOp<'a>],
    sizes: &[usize],
    depth: bool,
) -> io::Result<Option<(Vec<RasterDraw<'a>>, Lists)>> {
    if sizes.is_empty() || sizes.len() > MAX_PACKED_DRAWS || ops.len() > MAX_MESH_PASS_TRIANGLES {
        return Ok(None);
    }
    let mut groups = Vec::new();
    groups
        .try_reserve_exact(sizes.len())
        .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
    for &n in sizes {
        let Some((draw, tail)) = ops.split_at_checked(n) else {
            return Ok(None);
        };
        groups.push(Group::Rows(draw));
        ops = tail;
    }
    if !ops.is_empty() {
        return Ok(None);
    }
    pack(size, stride, color, &groups, sizes, depth)
}

fn pack<'a>(
    size: [u32; 2],
    stride: u32,
    color: [u8; 4],
    groups: &[Group<'_, 'a>],
    sizes: &[usize],
    depth: bool,
) -> io::Result<Option<(Vec<RasterDraw<'a>>, Lists)>> {
    let min_tris = if super::strict_audit() { 2 } else { 1 };
    if sizes.len() != groups.len()
        || sizes
            .iter()
            .any(|n| !(min_tris..=MAX_MESH_PASS_TRIANGLES).contains(n))
    {
        return Ok(None);
    }
    let total = sizes.iter().sum::<usize>();
    if total > MAX_MESH_PASS_TRIANGLES {
        return Ok(None);
    }
    let mesh = groups.iter().any(|g| {
        g.head(0, size, stride)
            .is_some_and(|d| d.draw.program.four_attributes().is_some())
    });
    let jobs = groups
        .iter()
        .zip(sizes)
        .map(|(g, n)| g.jobs(*n))
        .sum::<usize>();
    let scissored = !mesh
        && !super::strict_audit()
        && total > MAX_PACKED_PASS_TRIANGLES
        && total <= MAX_PACKED_DRAWS * MAX_PACKED_TRIANGLES
        && groups.iter().all(|g| {
            g.head(0, size, stride)
                .is_some_and(|d| d.state.scissor.is_some())
        });
    if jobs > MAX_PACKED_DRAWS
        || !mesh
            && super::strict_audit()
            && ((total > MAX_PACKED_PASS_TRIANGLES && !scissored)
                || sizes.iter().any(|n| *n > MAX_PACKED_TRIANGLES))
    {
        return Ok(None);
    }
    pass::footprint(size, stride)?;
    // Large four-input passes reserve one heap page per original
    // primitive budget. Ordinary lists keep the single page and may use
    // the existing scissor allowance.
    let pages = if mesh || !super::strict_audit() {
        total.div_ceil(input::MAX_BATCH_DRAWS)
    } else {
        1
    };
    let mut remaining = tiles(size, None) * (pages * input::MAX_BATCH_DRAWS) as u64;
    let mut budget = blends::CodeBudget::default();
    let mut reps = Vec::new();
    let mut blocks = Vec::new();
    reps.try_reserve_exact(jobs)
        .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
    blocks
        .try_reserve_exact(jobs)
        .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
    let job_bytes = GEOMETRY_BYTES * jobs;
    let mut end = job_bytes;
    let mut staged = 0;
    for (&group, &n) in groups.iter().zip(sizes) {
        let Some(first) = group.head(0, size, stride) else {
            return Ok(None);
        };
        let p = first.draw.program;
        let state = first.state;
        let colors = blends::single(&state);
        if !compatible(p)
            || first.texture.is_some() != p.needs_sampled_image()
            || first
                .texture
                .is_some_and(|s| s.attachment_load || s.info.texels().is_some())
            || state.primitive != crate::Primitive::Triangles
            || state.position_w.is_some()
            || state.flat_integer.is_some()
            || state.texel_extent.is_some()
            || state.programmable_point_size
            || colors[0].is_some_and(|c| c.needs_shader())
            || !budget.admit(&first, colors, SampleMode::Single)?
        {
            return Ok(None);
        }
        let Some(left) = remaining.checked_sub(tiles(size, state.scissor) * n as u64) else {
            return Ok(None);
        };
        remaining = left;
        state
            .validate_raster(size, depth)
            .map_err(io::Error::other)?;
        blends::validate(p, &colors, 1)?;
        let Some(inputs) = Inputs::for_program(p) else {
            return Ok(None);
        };
        if !mesh && super::strict_audit() && inputs == Inputs::Position {
            return Ok(None);
        }
        if !group.check(&first, size, stride, inputs)? {
            return Ok(None);
        }
        // Balance a long draw so e.g. 1025 primitives do not leave a
        // single trailing primitive. No block ever crosses an API draw.
        let parts = group.jobs(n);
        let mut offset = 0;
        for k in 0..parts {
            let count = n / parts + usize::from(k < n % parts);
            let Some(mut rep) = group.head(offset, size, stride) else {
                return Err(invalid("missing packed list head"));
            };
            let block = Block {
                start: end,
                source: staged,
                inputs,
                vertices: count * 3,
                native: group.indexed().map(IndexedMesh::layout),
            };
            end = end
                .checked_add(block.bytes()?)
                .ok_or_else(|| invalid("packed geometry size overflow"))?;
            if end > LIMIT {
                return Ok(None);
            }
            staged += block.staged_bytes()?;
            blocks.push(block);
            // List headers start at offset zero. All source IDs were
            // checked above and cannot be observed by either shader.
            rep.state.primitive_id = 0;
            rep.state.instance_id = 0;
            rep.draw.triangle.clear = color;
            reps.push(rep);
            offset += count;
        }
    }
    if !super::strict_audit()
        && groups.len() == 1
        && blocks.len() == 1
        && let Some(mesh) = groups[0].indexed()
    {
        return Ok(Some((
            reps,
            Lists {
                blocks,
                data: Vec::new(),
                shared: Some(mesh.staged_arc()),
                trace: false,
                scissored: false,
            },
        )));
    }
    let mut data = Vec::new();
    data.try_reserve_exact(staged)
        .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
    data.resize(staged, 0);
    let mut remaining = blocks.iter();
    for (&group, &n) in groups.iter().zip(sizes) {
        let mut index = 0;
        while index < n {
            let block = remaining.next().ok_or(invalid("missing packed block"))?;
            let start = block.source;
            let dst = &mut data[start..start + block.staged_bytes()?];
            if let Some(mesh) = group.indexed() {
                mesh.write(dst)?;
                break;
            }
            let layout = block.layout()?;
            for i in 0..block.vertices / 3 {
                group.write(index, layout, dst, i)?;
                index += 1;
            }
        }
    }
    Ok(Some((
        reps,
        Lists {
            blocks,
            data,
            shared: None,
            trace: false,
            scissored,
        },
    )))
}
