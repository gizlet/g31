//! A packed list keeps each draw's ordering and frozen state.
use super::*;
use crate::ClearColor;
use crate::triangle::pass::depths::DepthLoad;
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
        self.submit_lists_chained(batch, dst, offset, depth, inputs, fs_wait, &[])
    }

    /// Submit one prepared clear pass whose fragment stage waits on `fs_wait`
    /// and may sample planes whose exclusive `ImageWrite` leases are already
    /// held by `owned_writes` (released only after this pass completes).
    #[allow(clippy::too_many_arguments)]
    pub fn submit_lists_chained(
        &self,
        batch: PreparedLists<'_>,
        dst: ColorAttachment<'_>,
        offset: u64,
        depth: Option<DepthStencil<'_>>,
        inputs: &[&Fence],
        fs_wait: Option<&Fence>,
        owned_writes: &[crate::ImageWrite],
    ) -> io::Result<Fence> {
        self.submit_lists_deferred_wait(
            batch,
            dst,
            offset,
            depth,
            inputs,
            fs_wait,
            None,
            owned_writes,
        )
    }

    /// Submit one prepared clear pass whose fragment dependency can be
    /// resolved lazily right before the kernel submission ioctl, allowing
    /// CPU descriptor encoding and buffer uploads to overlap a producer worker.
    #[allow(clippy::too_many_arguments)]
    pub fn submit_lists_deferred_wait(
        &self,
        batch: PreparedLists<'_>,
        dst: ColorAttachment<'_>,
        offset: u64,
        depth: Option<DepthStencil<'_>>,
        inputs: &[&Fence],
        fs_wait: Option<&Fence>,
        fs_wait_fn: Option<&dyn Fn() -> io::Result<Fence>>,
        owned_writes: &[crate::ImageWrite],
    ) -> io::Result<Fence> {
        let one;
        let waits: &[&Fence] = match fs_wait {
            Some(f) => {
                one = [f];
                &one
            }
            None => &[],
        };
        let resolve = || -> io::Result<Vec<Fence>> {
            match fs_wait_fn {
                Some(f) => Ok(vec![f()?]),
                None => Ok(Vec::new()),
            }
        };
        let fn_opt: Option<&dyn Fn() -> io::Result<Vec<Fence>>> =
            fs_wait_fn.map(|_| &resolve as &dyn Fn() -> io::Result<Vec<Fence>>);
        self.submit_lists_deferred_waits(
            batch,
            dst,
            offset,
            depth,
            inputs,
            waits,
            fn_opt,
            owned_writes,
            None,
        )
    }
}

/// Cached fullscreen `Inputs::Quad` program that copies an attachment load view.
pub fn color_preload_program() -> io::Result<&'static Program> {
    pass::copy_uv_shader()
}

/// Cached fullscreen `Inputs::Quad` program that writes a solid clear color.
pub fn clear_quad_program() -> io::Result<&'static Program> {
    pass::clear_uv_shader()
}

/// Cached fullscreen `Inputs::Quad` program that restores depth-only D24S8.
pub fn depth_only_restore_program() -> io::Result<&'static Program> {
    pass::depth_only_restore_uv_shader()
}

/// Cached fullscreen `Inputs::Quad` program that restores full depth+stencil D24S8.
pub fn depth_restore_program() -> io::Result<&'static Program> {
    pass::restore_uv_shader()
}

/// Submission toggles for packed list batches.
#[derive(Clone, Copy, Debug)]
pub struct ListSubmitOpts {
    pub store_zs: bool,
    pub allow_crc: bool,
    /// Optional inclusive 16×16 tile range `[min_tx, min_ty, max_tx, max_ty]`
    /// restricting fragment-job execution for `ColorLoad::Keep` passes whose
    /// draws are strictly bounded within the sub-rectangle.
    pub tile_bounds: Option<[u32; 4]>,
}

impl Default for ListSubmitOpts {
    fn default() -> Self {
        Self {
            store_zs: true,
            allow_crc: true,
            tile_bounds: None,
        }
    }
}

impl Device {
    /// Depth and stencil as textures for `depth_restore_program`.
    pub fn depth_restore_view(
        &self,
        depth: &DepthStencil<'_>,
        size: [u32; 2],
    ) -> io::Result<crate::SampledImage> {
        if depth.format != crate::DepthFormat::D24S8 {
            return Err(invalid("packed depth-pair load requires D24S8"));
        }
        self.depth_pair(depth.buffer, depth.offset, size, depth.stride)
    }

    /// Triangles that bring the depth of an image into the tiles, and its `stencil`
    /// if it has one. That is a second lookup.
    pub fn depth_loads(
        &self,
        depth: &DepthStencil<'_>,
        size: [u32; 2],
        stencil: bool,
    ) -> io::Result<Vec<DepthLoad>> {
        if depth.format != crate::DepthFormat::D24S8 {
            return pass::depths::plane(self, depth, size);
        }
        let (program, state) = if stencil {
            (depth_restore_program()?, RasterState::depth_restore())
        } else {
            let state = RasterState::depth_only_restore();
            (depth_only_restore_program()?, state)
        };
        Ok(vec![DepthLoad {
            program,
            image: self.depth_restore_view(depth, size)?,
            state,
        }])
    }

    #[allow(clippy::too_many_arguments)]
    pub fn submit_lists_deferred_waits(
        &self,
        batch: PreparedLists<'_>,
        dst: ColorAttachment<'_>,
        offset: u64,
        depth: Option<DepthStencil<'_>>,
        inputs: &[&Fence],
        fs_waits: &[&Fence],
        fs_wait_fn: Option<&dyn Fn() -> io::Result<Vec<Fence>>>,
        owned_writes: &[crate::ImageWrite],
        deferred_owned: Option<&std::sync::Mutex<Vec<crate::ImageWrite>>>,
    ) -> io::Result<Fence> {
        self.submit_lists_deferred_waits_opts(
            batch,
            dst,
            offset,
            depth,
            inputs,
            fs_waits,
            fs_wait_fn,
            owned_writes,
            deferred_owned,
            ListSubmitOpts::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn submit_lists_deferred_waits_opts(
        &self,
        batch: PreparedLists<'_>,
        dst: ColorAttachment<'_>,
        offset: u64,
        depth: Option<DepthStencil<'_>>,
        inputs: &[&Fence],
        fs_waits: &[&Fence],
        fs_wait_fn: Option<&dyn Fn() -> io::Result<Vec<Fence>>>,
        owned_writes: &[crate::ImageWrite],
        deferred_owned: Option<&std::sync::Mutex<Vec<crate::ImageWrite>>>,
        opts: ListSubmitOpts,
    ) -> io::Result<Fence> {
        self.submit_lists_mode(
            batch,
            dst,
            offset,
            depth,
            inputs,
            fs_waits,
            fs_wait_fn,
            owned_writes,
            deferred_owned,
            opts,
            SampleMode::Single,
        )
    }

    /// Submit a cleared four-plane color pass with optional four-plane D24S8.
    /// LOAD needs per-sample snapshots and stays on the streamed path.
    pub fn submit_lists_msaa4(
        &self,
        batch: PreparedLists<'_>,
        dst: ColorAttachment<'_>,
        offset: u64,
        depth: Option<DepthStencil<'_>>,
        inputs: &[&Fence],
        owned_writes: &[crate::ImageWrite],
    ) -> io::Result<Fence> {
        self.submit_lists_msaa4_waits(batch, dst, offset, depth, inputs, &[], owned_writes)
    }

    /// As `submit_lists_msaa4`, with additional fences which gate only the
    /// fragment job. They must already be signalled or submitted fences; the
    /// geometry job cannot touch the four-sample planes they protect.
    #[allow(clippy::too_many_arguments)]
    pub fn submit_lists_msaa4_waits(
        &self,
        batch: PreparedLists<'_>,
        dst: ColorAttachment<'_>,
        offset: u64,
        depth: Option<DepthStencil<'_>>,
        inputs: &[&Fence],
        fs_waits: &[&Fence],
        owned_writes: &[crate::ImageWrite],
    ) -> io::Result<Fence> {
        self.submit_lists_mode(
            batch,
            dst,
            offset,
            depth,
            inputs,
            fs_waits,
            None,
            owned_writes,
            None,
            ListSubmitOpts {
                allow_crc: false,
                ..Default::default()
            },
            SampleMode::Layered4,
        )
    }

    /// Full clear, four tile samples and one resolved writeback. The caller
    /// has proved that both multisample attachments can be discarded. Keep
    /// their leases and check their entire ranges even though no sample
    /// planes will be materialized in memory.
    #[allow(clippy::too_many_arguments)]
    pub fn submit_lists_tile_resolve4(
        &self,
        batch: PreparedLists<'_>,
        src: ColorAttachment<'_>,
        src_offset: u64,
        dst: ColorAttachment<'_>,
        dst_offset: u64,
        depth: Option<DepthStencil<'_>>,
        inputs: &[&Fence],
        owned_writes: &[crate::ImageWrite],
    ) -> io::Result<Fence> {
        let owns = |bo: &Buffer| owned_writes.iter().any(|w| w.owns(bo));
        if src.size != dst.size
            || src.bgra != dst.bgra
            || src.buffer.shares_image(dst.buffer)
            || src.buffer.storage_layout() != crate::StorageLayout::Linear
            || !matches!(
                dst.buffer.storage_layout(),
                crate::StorageLayout::Linear | crate::StorageLayout::AfbcColor
            )
            || !dst.buffer.transfer_data()
            || (dst.buffer.is_afbc() && dst_offset != 0)
            || !owns(src.buffer)
            || !owns(dst.buffer)
            || depth.is_some_and(|z| {
                !owns(z.buffer)
                    || z.buffer.shares_image(src.buffer)
                    || z.buffer.storage_layout() != crate::StorageLayout::Linear
            })
        {
            return Err(invalid("invalid transient resolve attachment or lease"));
        }
        let from = u32::try_from(src_offset).map_err(|_| invalid("MSAA source offset overflow"))?;
        pass::msaa::validate(
            self,
            src,
            from,
            ColorLoad::Clear(ClearColor::default()),
            &[],
            depth,
        )?;
        for draw in &batch.draws {
            if draw.draw.program.restores_depth() || draw.occlusion.is_some() {
                return Err(invalid("cannot discard restored depth or query results"));
            }
            for view in draw.texture.into_iter().flat_map(|t| t.views()) {
                for bo in std::iter::once(&view.buffer).chain(view.source.iter()) {
                    if bo.shares_image(src.buffer)
                        || bo.shares_image(dst.buffer)
                        || depth.is_some_and(|z| bo.shares_image(z.buffer))
                    {
                        return Err(invalid("transient resolve feedback"));
                    }
                }
            }
        }
        self.submit_lists_mode(
            batch,
            dst,
            dst_offset,
            depth,
            inputs,
            &[],
            None,
            owned_writes,
            None,
            ListSubmitOpts {
                store_zs: false,
                allow_crc: false,
                tile_bounds: None,
            },
            SampleMode::Resolve4,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_lists_mode(
        &self,
        batch: PreparedLists<'_>,
        dst: ColorAttachment<'_>,
        offset: u64,
        depth: Option<DepthStencil<'_>>,
        inputs: &[&Fence],
        fs_waits: &[&Fence],
        fs_wait_fn: Option<&dyn Fn() -> io::Result<Vec<Fence>>>,
        owned_writes: &[crate::ImageWrite],
        deferred_owned: Option<&std::sync::Mutex<Vec<crate::ImageWrite>>>,
        opts: ListSubmitOpts,
        mode: SampleMode,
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
                || !(0.0..=1.0).contains(&d.clear_depth)
                || !d.fits(dst.size)?
                || (mode == SampleMode::Layered4
                    && (d.buffer.handle() == dst.buffer.handle()
                        || d.buffer.shares_image(dst.buffer)))
                || !d.disjoint_from_color(dst, offset)?)
        {
            return Err(invalid("invalid packed depth attachment"));
        }
        if mode == SampleMode::Layered4 {
            // Prove all four planes, including the last Z/S layer, before
            // uploading geometry or admitting any work to either job slot.
            if dst.buffer.storage_layout() != crate::StorageLayout::Linear
                || depth.is_some_and(|z| z.buffer.storage_layout() != crate::StorageLayout::Linear)
                || draws
                    .iter()
                    .any(|d| d.draw.program.restores_depth() || d.occlusion.is_some())
            {
                return Err(invalid("invalid layered list attachments or operations"));
            }
            pass::msaa::validate(
                self,
                dst,
                offset,
                ColorLoad::Clear(ClearColor::default()),
                &[],
                depth,
            )?;
            for view in draws
                .iter()
                .filter_map(|d| d.texture)
                .flat_map(|t| t.views())
            {
                for bo in std::iter::once(&view.buffer).chain(view.source.iter()) {
                    if bo.shares_image(dst.buffer)
                        || depth.is_some_and(|z| bo.shares_image(z.buffer))
                    {
                        return Err(invalid("layered list attachment feedback"));
                    }
                }
            }
        }
        const STACK_DRAWS: usize = 128;
        let mut commands_stack = [std::mem::MaybeUninit::<BatchDraw<'_>>::uninit(); STACK_DRAWS];
        let mut commands_vec: Vec<BatchDraw<'_>> = Vec::new();
        let commands: &[BatchDraw<'_>] = if draws.len() <= STACK_DRAWS {
            for (slot, d) in commands_stack.iter_mut().zip(&draws) {
                slot.write(d.draw);
            }
            // SAFETY: BatchDraw is Copy and the first `draws.len()` slots are initialized above.
            unsafe {
                std::slice::from_raw_parts(
                    commands_stack.as_ptr().cast::<BatchDraw<'_>>(),
                    draws.len(),
                )
            }
        } else {
            commands_vec
                .try_reserve_exact(draws.len())
                .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
            commands_vec.extend(draws.iter().map(|d| d.draw));
            &commands_vec
        };
        let mut plan = Plan::new_for_rasters(commands, &draws)?;
        plan.mode = mode;
        if dst.bgra {
            plan.order = StoreOrder::Bgra;
        }
        plan.forward = forward::Policy::new(self.1.forward_pixels);
        plan.packed = Some(&lists);
        plan.fs_waits = fs_waits;
        plan.fs_wait_fn = fs_wait_fn;
        plan.owned_writes = owned_writes;
        plan.deferred_owned = deferred_owned;
        plan.output_offset = offset;
        plan.depth = depth.map(DepthInfo::from);
        plan.store_zs = opts.store_zs;
        plan.allow_crc = opts.allow_crc && opts.tile_bounds.is_none();
        plan.tile_bounds = opts.tile_bounds;
        self.submit_plan(plan, &draws, dst.buffer, depth, inputs, None)
            .map(|s| s.finish)
    }
}

use crate::triangle::pass;
use triangle::list::{Layout, Vertex};
mod addresses;
mod arrays;
use arrays::Group;
pub use arrays::{DrawPlace, DrawState, PreparedLists, TriangleArrays};
mod general;
pub(in crate::triangle::batch) use general::InBuffers;
pub use general::{
    Corners, DirectBuf, GeneralMesh, MeshPart, PartIndices, RawAttrFmt, RawAttrSpec, RawBuf,
    RawMesh, SharedBuf, decode_raw_attr_bits, f16_to_f32,
};
pub use triangle::list::{IndexType, Integers, MAX_ATTRIBUTES, MAX_DIRECT_BUFFERS};
mod heap;
mod indexed;
pub(super) mod trace;
pub(in crate::triangle) use heap::heap_bytes;
pub(in crate::triangle::batch) use heap::part_bytes;
pub use indexed::{IndexedMesh, ListDraw};
#[cfg(test)]
mod tests;

fn max_packed_draws() -> usize {
    if super::strict_audit() {
        64
    } else {
        MAX_PACKED_DRAWS
    }
}

/// Maximum triangle count represented by one packed VS/Tiler pair.
pub const MAX_PACKED_TRIANGLES: usize = 64;
/// Maximum application draws in one packed pass (release builds; strict audit caps at 64).
pub const MAX_PACKED_DRAWS: usize = 1024;
/// A tighter per-pass limit applies when the scissor does not restrict coverage.
pub const MAX_PACKED_PASS_TRIANGLES: usize = 2 * input::MAX_BATCH_DRAWS;

/// Large passes retain their original draw boundaries. Each packet is
/// lowered into bounded lists after checking the whole pass, including
/// the last instance, before any GPU submission. A G31 needs up to 50 bytes
/// of the tiler heap for a small triangle, and most often less than 20.
pub const MAX_MESH_PASS_TRIANGLES: usize = 1024 * input::MAX_BATCH_DRAWS;
const LIST_LIMIT: usize = triangle::list::MAX_TRIANGLES;
const _: () = assert!(MAX_PACKED_TRIANGLES <= LIST_LIMIT && LIST_LIMIT <= input::MAX_BATCH_DRAWS);

// Up to 8 vec4 attrs + 1 pos + 3 vec4 varyings = 192 bytes per vertex.
const LIMIT: usize =
    MAX_MESH_PASS_TRIANGLES * 3 * 192 + MAX_PACKED_DRAWS * (GEOMETRY_BYTES + 4 * 48);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::triangle::batch) enum Inputs {
    Quad,
    Color,
    Four,
    Position,
    General {
        attrs: u8,
        streams: u8,
        integers: Integers,
    },
}

impl Inputs {
    /// What the vertices of a program are, if the older encoders have room for
    /// them. None of them has textures for vertex shaders.
    pub(in crate::triangle::batch) fn for_program(p: &Program) -> Option<Self> {
        let inputs = Self::of(p).filter(|_| !p.samples_in_vertices());
        inputs.filter(|inputs| match *inputs {
            Self::General { attrs, streams, .. } => attrs <= 8 && streams <= 6,
            _ => true,
        })
    }

    /// What the vertices of a program are.
    pub(in crate::triangle::batch) fn of(p: &Program) -> Option<Self> {
        if p.is_general() {
            let attrs = p.general_attributes().len();
            let streams = p.general_streams();
            let fits = (1..=triangle::list::MAX_ATTRIBUTES).contains(&attrs)
                && usize::from(streams) <= triangle::list::MAX_STREAMS;
            return fits.then_some(Self::General {
                attrs: attrs as u8,
                streams,
                integers: p.integer_inputs(),
            });
        }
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
            (2, true, false, 1, _) => Some(Self::Quad),
            (3, true, true, 2, true) => Some(Self::Color),
            (3, false, false, 1, false) => Some(Self::Position),
            _ => None,
        }
    }

    /// Vectors that the vertex shader reads.
    pub(in crate::triangle::batch) fn count(self) -> usize {
        match self {
            Self::Quad | Self::Position => 1,
            Self::Color => 3,
            Self::Four => 4,
            Self::General { attrs, .. } => usize::from(attrs),
        }
    }

    fn streams(self) -> usize {
        match self {
            Self::Color => 2,
            Self::General { streams, .. } => usize::from(streams),
            _ => 1,
        }
    }

    /// Those that the vertex shader reads as integers.
    pub(in crate::triangle::batch) fn integers(self) -> Integers {
        match self {
            Self::General { integers, .. } => integers,
            _ => Integers::default(),
        }
    }

    fn layout_prim(self, vertices: usize, vpp: usize) -> io::Result<Layout> {
        let inputs = match self {
            Self::Four => triangle::list::Inputs::Four,
            Self::Position => triangle::list::Inputs::Xyz,
            Self::Quad => triangle::list::Inputs::XyUv,
            Self::Color => triangle::list::Inputs::PositionUvColor,
            Self::General {
                attrs,
                streams,
                integers,
            } => triangle::list::Inputs::General {
                attrs,
                streams,
                integers,
            },
        };
        Layout::with_primitive(vertices, inputs, vpp).map_err(io::Error::other)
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
    verts_per_prim: u8,
    native: Option<triangle::native::Layout>,
    pub(in crate::triangle) general_mesh: Option<triangle::list::GeneralMeshLayout>,
    general_inline: bool,
}

impl Block {
    // Linear list entries use one, two or three vertices per primitive.
    // Indexed and general mesh layouts always describe triangles.
    fn primitive_count(self) -> io::Result<usize> {
        let width = usize::from(self.verts_per_prim);
        if !(1..=3).contains(&width)
            || self.vertices == 0
            || !self.vertices.is_multiple_of(width)
            || (width != 3 && (self.native.is_some() || self.general_mesh.is_some()))
        {
            return Err(invalid("incomplete packed primitive"));
        }
        Ok(self.vertices / width)
    }

    fn staged_bytes(self) -> io::Result<usize> {
        if self.general_mesh.is_some() {
            return Ok(0);
        }
        match self.native {
            Some(layout) => Ok(layout.input_bytes()),
            None if !super::strict_audit() => Ok(self.layout()?.input_bytes()),
            None => self.bytes(),
        }
    }

    fn bytes(self) -> io::Result<usize> {
        if let Some(layout) = self.general_mesh {
            return Ok(if self.general_inline {
                layout.input_bytes().next_multiple_of(64) + layout.output_bytes()
            } else {
                layout.output_bytes()
            });
        }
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
        let vpp = usize::from(self.verts_per_prim);
        let min_verts = if super::strict_audit() { 6 } else { vpp };
        if self.native.is_some()
            || self.general_mesh.is_some()
            || !matches!(vpp, 1..=3)
            || !(min_verts..=LIST_LIMIT * 3).contains(&self.vertices)
            || !self.vertices.is_multiple_of(vpp)
        {
            return Err(invalid("invalid packed draw dimensions"));
        }
        self.inputs.layout_prim(self.vertices, vpp)
    }
    fn arena(self, base: u64) -> io::Result<u64> {
        base.checked_add(self.start as u64)
            .ok_or_else(|| invalid("packed storage address overflow"))
    }
    pub(super) fn bind(
        self,
        b: &mut [u8; GEOMETRY_BYTES],
        geometry: u64,
        base: u64,
        lists: &Lists,
        idvs: Option<(u64, u64, bool, bool)>,
        external_va: Option<u64>,
    ) -> io::Result<()> {
        if let Some(layout) = self.general_mesh {
            let (inputs_va, outputs_va) = if self.general_inline {
                let inputs_va = self.arena(base)?;
                let outputs_va = inputs_va + layout.input_bytes().next_multiple_of(64) as u64;
                (inputs_va, outputs_va)
            } else {
                let inputs_va =
                    external_va.ok_or_else(|| invalid("missing general mesh GPU buffer"))?;
                (inputs_va, self.arena(base)?)
            };
            if !super::strict_audit()
                && let Some((pos_va, var_va, pos_wide, var_wide)) = idvs
                && layout.indices > 0
                && layout.idvs_aligned()
            {
                layout.bind_idvs_fast(
                    b, geometry, inputs_va, outputs_va, pos_va, var_va, pos_wide, var_wide,
                );
            } else {
                layout.bind_split_fast(b, geometry, inputs_va, outputs_va);
            }
            return Ok(());
        }
        if let Some(layout) = self.native {
            if !super::strict_audit() {
                if let Some((pos_va, var_va, _, _)) = idvs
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

    /// Relocate vertex/index storage for a template-cloned record whose shared
    /// RSD/TLS/attribute-table pointers intentionally reference an earlier draw.
    pub(super) fn bind_cloned(
        self,
        b: &mut [u8; GEOMETRY_BYTES],
        geometry: u64,
        base: u64,
        idvs: Option<(u64, u64, bool, bool)>,
        external_va: Option<u64>,
    ) -> io::Result<()> {
        if let Some(layout) = self.general_mesh {
            let (inputs_va, outputs_va) = if self.general_inline {
                let inputs_va = self.arena(base)?;
                let outputs_va = inputs_va + layout.input_bytes().next_multiple_of(64) as u64;
                (inputs_va, outputs_va)
            } else {
                let inputs_va =
                    external_va.ok_or_else(|| invalid("missing general mesh GPU buffer"))?;
                (inputs_va, self.arena(base)?)
            };
            if let Some((pos_va, var_va, pos_wide, var_wide)) = idvs
                && layout.indices > 0
                && layout.idvs_aligned()
            {
                layout.bind_idvs_fast(
                    b, geometry, inputs_va, outputs_va, pos_va, var_va, pos_wide, var_wide,
                );
            } else {
                layout.bind_split_fast(b, geometry, inputs_va, outputs_va);
            }
            return Ok(());
        }
        if let Some(layout) = self.native {
            if let Some((pos_va, var_va, _, _)) = idvs
                && layout.idvs_aligned()
            {
                layout.bind_idvs_fast(b, geometry, self.arena(base)?, pos_va, var_va);
            } else {
                layout.bind_staged_fast(b, geometry, self.arena(base)?);
            }
            return Ok(());
        }
        let layout = self.layout()?;
        layout.bind_fast(b, geometry, self.arena(base)?);
        Ok(())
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
            .ok_or_else(|| invalid("packed job address overflow"))?;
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

pub(super) struct Lists<'a> {
    pub(super) trace: bool,
    pub(super) scissored: bool,
    pub(super) blocks: Vec<Block>,
    pub(super) data: Vec<u8>,
    pub(super) shared: Option<std::sync::Arc<[u8]>>,
    pub(super) external_meshes: Vec<Option<&'a GeneralMesh>>,
    pub(super) inline_meshes: Vec<Option<&'a GeneralMesh>>,
}

#[allow(
    clippy::large_enum_variant,
    reason = "inline spans avoid per-pass heap allocation on <=16-draw batches"
)]
enum SmallSpans {
    Inline {
        buf: [(usize, usize, usize); 16],
        len: usize,
    },
    Heap(Vec<(usize, usize, usize)>),
}
impl SmallSpans {
    #[inline]
    fn new() -> Self {
        Self::Inline {
            buf: [(0, 0, 0); 16],
            len: 0,
        }
    }
    #[inline]
    fn as_slice(&self) -> &[(usize, usize, usize)] {
        match self {
            Self::Inline { buf, len } => &buf[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }
    #[inline]
    fn push(&mut self, item: (usize, usize, usize)) -> io::Result<()> {
        match self {
            Self::Inline { buf, len } => {
                if *len < buf.len() {
                    buf[*len] = item;
                    *len += 1;
                    return Ok(());
                }
                let mut v = Vec::new();
                v.try_reserve(buf.len() * 2)
                    .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
                v.extend_from_slice(buf);
                v.push(item);
                *self = Self::Heap(v);
                Ok(())
            }
            Self::Heap(v) => {
                v.try_reserve(1)
                    .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
                v.push(item);
                Ok(())
            }
        }
    }
}

impl std::ops::Deref for SmallSpans {
    type Target = [(usize, usize, usize)];
    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

pub(super) struct UploadRanges {
    spans: SmallSpans,
    inline_spans: SmallSpans,
}
impl UploadRanges {
    /// Reinitialize the gaps between complete VS outputs. The closed
    /// packed pipeline writes a full 16-byte position and each 16-byte
    /// varying before the dependent tiler reads them. An instanced list
    /// strides over padded vertices which do not run the VS.
    pub(super) fn reset_padding(&self, dst: &mut [u8], lists: &Lists) {
        for (block, &(at, _, bytes)) in lists
            .blocks
            .iter()
            .filter(|b| b.general_mesh.is_none())
            .zip(self.spans.as_slice())
        {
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

    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn copy(&self, dst: &mut [u8], headers: &[u8], data: &[u8]) {
        dst[..headers.len()].copy_from_slice(headers);
        for &(at, from, length) in self.spans.as_slice() {
            dst[at..at + length].copy_from_slice(&data[from..from + length]);
        }
    }

    pub(super) fn copy_lists(&self, dst: &mut [u8], headers: &[u8], lists: &Lists) {
        self.copy(dst, headers, lists.staged_bytes());
        for &(at, block_idx, length) in self.inline_spans.as_slice() {
            if let Some(mesh) = lists.inline_meshes.get(block_idx).and_then(|o| o.as_ref()) {
                let _ = mesh.write_payload_into(&mut dst[at..at + length]);
            }
        }
    }
}

impl Lists<'_> {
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
            spans: SmallSpans::new(),
            inline_spans: SmallSpans::new(),
        };
        self.validate(self.blocks.len())?;
        for (block_idx, block) in self.blocks.iter().enumerate() {
            if let Some(layout) = block.general_mesh {
                if !block.general_inline {
                    continue;
                }
                let length = layout.input_bytes();
                let staged_len = self
                    .inline_meshes
                    .get(block_idx)
                    .and_then(|o| o.as_ref())
                    .map_or(0, |m| m.bytes());
                if length > block.bytes()? || length > staged_len {
                    return Err(invalid("general vertex upload exceeds its arena"));
                }
                ranges.inline_spans.push((block.start, block_idx, length))?;
                continue;
            }
            let length = if let Some(layout) = block.native {
                layout.index_offset() + layout.indices() * size_of::<u16>()
            } else {
                block.vertices * block.layout()?.stride()
            };
            if length > block.bytes()? || length > block.staged_bytes()? {
                return Err(invalid("vertex upload exceeds its arena"));
            }
            ranges.spans.push((block.start, block.source, length))?;
        }
        Ok(ranges)
    }
    pub(super) fn staged_bytes(&self) -> &[u8] {
        self.shared.as_deref().unwrap_or(&self.data)
    }

    /// Copy all inline/staged vertex/index payloads directly into a pre-validated
    /// geometry BO slice without allocating/zeroing a 6 KB `UploadRanges` table.
    pub(super) fn copy_payload_direct(&self, dst: &mut [u8]) -> io::Result<()> {
        let data = self.staged_bytes();
        for (block_idx, block) in self.blocks.iter().enumerate() {
            if let Some(layout) = block.general_mesh {
                if !block.general_inline {
                    continue;
                }
                let length = layout.input_bytes();
                let Some(mesh) = self.inline_meshes.get(block_idx).and_then(|o| o.as_ref()) else {
                    return Err(invalid("missing inline general mesh"));
                };
                if length > block.bytes()? || length > mesh.bytes() {
                    return Err(invalid("general vertex upload exceeds its arena"));
                }
                mesh.write_payload_into(&mut dst[block.start..block.start + length])?;
                continue;
            }
            let length = if let Some(layout) = block.native {
                layout.index_offset() + layout.indices() * size_of::<u16>()
            } else {
                block.vertices * block.layout()?.stride()
            };
            if length > block.bytes()? || length > block.staged_bytes()? {
                return Err(invalid("vertex upload exceeds its arena"));
            }
            dst[block.start..block.start + length]
                .copy_from_slice(&data[block.source..block.source + length]);
        }
        Ok(())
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
        if draws == 0 || draws > max_packed_draws() || self.blocks.len() != draws {
            return Err(invalid("packed draw count mismatch"));
        }
        let mut next = draws * GEOMETRY_BYTES;
        let mut staged = 0;
        let mut total = 0usize;
        for &block in &self.blocks {
            if next != block.start || staged != block.source {
                return Err(invalid("overlapping or missing packed arrays"));
            }
            next += block.bytes()?;
            staged += block.staged_bytes()?;
            total = total
                .checked_add(block.primitive_count()?)
                .ok_or_else(|| invalid("packed primitive count overflow"))?;
        }
        let limit = if !super::strict_audit()
            || self
                .blocks
                .iter()
                .any(|b| matches!(b.inputs, Inputs::Four | Inputs::General { .. }))
        {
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
            .ok_or_else(|| invalid("missing packed draw"))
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

/// Returns true if `(p, state)` can enter the packed-lists fast path.
pub fn is_packable_draw(p: &Program, state: &RasterState) -> bool {
    is_packable_program(p) && is_packable_draw_state(p, state)
}

/// State-only packed-lists check when `compatible(p)` has already been verified
/// for `p` (e.g., consecutive draws sharing the same `Arc<Program>`).
#[inline]
pub fn is_packable_draw_state(p: &Program, state: &RasterState) -> bool {
    let colors = blends::single(state);
    let blend_ok = !colors[0].is_some_and(|c| c.needs_shader())
        || (!super::strict_audit() && blends::validate(p, &colors, 1).is_ok());
    let prim_ok = state.primitive == crate::Primitive::Triangles
        || (!super::strict_audit()
            && matches!(
                state.primitive,
                crate::Primitive::Lines | crate::Primitive::Points
            ));
    let sizes = !state.programmable_point_size
        || !super::strict_audit() && super::direct::supports(p) && p.writes_point_size();
    prim_ok
        && !(state.position_w.is_some() && !p.is_general())
        && state.flat_integer.is_none()
        && state.texel_extent.is_none()
        && sizes
        && blend_ok
}

/// Whether a pass can have draws with this program as a whole. Others are
/// drawn one primitive after the other.
pub fn is_packable_program(p: &Program) -> bool {
    if super::strict_audit() {
        compatible(p)
    } else {
        super::direct::supports(p)
    }
}

/// Program-only eligibility for a packed list. A positive answer still
/// requires the draw's raster, image and resource checks at submission.
pub fn compatible(p: &Program) -> bool {
    Inputs::for_program(p).is_some()
        && !p.buffer_sampler()
        && ((p.output_mask() == 1 && !p.restores_depth())
            || (!super::strict_audit() && p.output_mask() == 0 && p.restores_depth()))
        && (!p.dual_source() || !super::strict_audit())
        && !p.vertex_only()
        && !p.polygon_input()
        && !p.writes_point_size()
        && !p.reads_point_coord()
        && p.clip_distance_mask() == 0
        && (p.flat_mask() == 0 || (p.is_general() && !super::strict_audit()))
        && (!p.may_discard() || (p.is_general() && !super::strict_audit()))
        && !p.fragment_reads_instance_id()
        && (!p.reads_instance_id() || p.hw_instance_id())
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

/// Like `is_fixed`, for a mesh. A general shader adds `instance_id` to the
/// instance numbers of the hardware, which start at zero.
#[inline]
pub(in crate::triangle::batch) fn is_fixed_mesh(state: &RasterState, program: &Program) -> bool {
    let counted = RasterState {
        instance_id: 0,
        ..*state
    };
    is_fixed(if program.is_general() {
        &counted
    } else {
        state
    })
}

#[inline]
pub(in crate::triangle::batch) fn is_fixed(state: &RasterState) -> bool {
    state.uv.is_none()
        && state.colors.is_none()
        && state.position_z.is_none()
        && state.primitive_id == 0
        && state.instance_id == 0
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
    color: ClearColor,
    mut ops: &[RenderOp<'a>],
    sizes: &[usize],
    depth: bool,
) -> io::Result<Option<(Vec<RasterDraw<'a>>, Lists<'a>)>> {
    if sizes.is_empty() || sizes.len() > max_packed_draws() || ops.len() > MAX_MESH_PASS_TRIANGLES {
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
    color: ClearColor,
    groups: &[Group<'_, 'a>],
    sizes: &[usize],
    depth: bool,
) -> io::Result<Option<(Vec<RasterDraw<'a>>, Lists<'a>)>> {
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
        g.general_mesh().is_some()
            || g.head(0, size, stride).is_some_and(|d| {
                d.draw.program.four_attributes().is_some() || d.draw.program.is_general()
            })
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
    if jobs > max_packed_draws()
        || !mesh
            && super::strict_audit()
            && ((total > MAX_PACKED_PASS_TRIANGLES && !scissored)
                || sizes.iter().any(|n| *n > MAX_PACKED_TRIANGLES))
    {
        return Ok(None);
    }
    pass::plane_bytes(size, stride, 1)?;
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
    let mut external_meshes: Vec<Option<&GeneralMesh>> = Vec::new();
    let mut inline_meshes: Vec<Option<&GeneralMesh>> = Vec::new();
    let has_external_mesh = groups
        .iter()
        .any(|g| g.general_mesh().is_some_and(|m| !m.is_inline()));
    let has_inline_mesh = groups
        .iter()
        .any(|g| g.general_mesh().is_some_and(|m| m.is_inline()));
    if has_external_mesh {
        external_meshes
            .try_reserve_exact(jobs)
            .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
    }
    if has_inline_mesh {
        inline_meshes
            .try_reserve_exact(jobs)
            .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
    }
    reps.try_reserve_exact(jobs)
        .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
    blocks
        .try_reserve_exact(jobs)
        .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
    let job_bytes = GEOMETRY_BYTES * jobs;
    let mut end = job_bytes;
    let mut staged = 0;
    let mut seen_progs: [Option<(*const Program, Inputs)>; 16] = [None; 16];
    let mut seen_progs_len = 0usize;
    for (&group, &n) in groups.iter().zip(sizes) {
        let Some(first) = group.head(0, size, stride) else {
            return Ok(None);
        };
        let p = first.draw.program;
        let p_ptr = std::ptr::from_ref(p);
        let state = first.state;
        let color0 = g31_bifrost::raster::ColorState {
            blend: state.blend,
            mask: state.color_mask,
        };
        let needs_blend_shader = color0.needs_shader();
        let prim_ok = state.primitive == crate::Primitive::Triangles
            || (!super::strict_audit()
                && matches!(
                    state.primitive,
                    crate::Primitive::Lines | crate::Primitive::Points
                )
                && group.indexed().is_none()
                && group.general_mesh().is_none());
        let cached_inputs = seen_progs[..seen_progs_len]
            .iter()
            .flatten()
            .find_map(|&(lp, inp)| (lp == p_ptr).then_some(inp));
        if (cached_inputs.is_none() && !compatible(p))
            || (p.reads_instance_id() && group.general_mesh().is_none() && state.instance_id != 0)
            || first.texture.is_some() != p.needs_sampled_image()
            || first.texture.is_some_and(|s| {
                (s.attachment_load && super::strict_audit()) || s.info.texels().is_some()
            })
            || !prim_ok
            || (state.position_w.is_some() && !p.is_general())
            || state.flat_integer.is_some()
            || state.texel_extent.is_some()
            || state.programmable_point_size
            || (super::strict_audit() && needs_blend_shader)
        {
            return Ok(None);
        }
        let admitted = if needs_blend_shader {
            let colors = blends::single(&state);
            budget.admit(&first, colors, SampleMode::Single)?
        } else if cached_inputs.is_some() {
            true
        } else {
            budget.admit_program(p)?
        };
        if !admitted {
            return Ok(None);
        }
        let Some(left) = remaining.checked_sub(tiles(size, state.scissor) * n as u64) else {
            return Ok(None);
        };
        remaining = left;
        let inputs = match cached_inputs {
            Some(inp) => inp,
            None => {
                let Some(inp) = Inputs::for_program(p) else {
                    return Ok(None);
                };
                if seen_progs_len < seen_progs.len() {
                    seen_progs[seen_progs_len] = Some((p_ptr, inp));
                    seen_progs_len += 1;
                }
                inp
            }
        };
        // Keep all raster, blend and binding checks for legacy packed XYUV.
        let fast_gm =
            !super::strict_audit() && group.general_mesh().is_some() && inputs != Inputs::Quad;
        if !fast_gm {
            state
                .validate_raster(size, depth)
                .map_err(io::Error::other)?;
            if needs_blend_shader {
                let colors = blends::single(&state);
                blends::validate(p, &colors, 1)?;
            } else if state.color_mask > 15 {
                return Err(invalid("invalid blend write mask"));
            }
        } else if needs_blend_shader {
            let colors = blends::single(&state);
            blends::validate(p, &colors, 1)?;
        }
        if matches!(inputs, Inputs::General { attrs, .. } if attrs > 4)
            && group.general_mesh().is_none()
        {
            return Ok(None);
        }
        if !mesh && super::strict_audit() && inputs == Inputs::Position {
            return Ok(None);
        }
        if !fast_gm && !group.check(&first, size, stride, inputs)? {
            return Ok(None);
        }
        // Balance a long draw so e.g. 1025 primitives do not leave a
        // single trailing primitive. No block ever crosses an API draw.
        let parts = group.jobs(n);
        let mut first_opt = Some(first);
        let mut offset = 0;
        for k in 0..parts {
            let count = n / parts + usize::from(k < n % parts);
            let mut rep = if k == 0 && parts == 1 {
                first_opt.take().unwrap()
            } else {
                group
                    .head(offset, size, stride)
                    .ok_or_else(|| invalid("missing packed list head"))?
            };
            let general_mesh = group
                .general_mesh()
                .map(|m| m.draw_layout(inputs))
                .transpose()?;
            let general_inline = group.general_mesh().is_some_and(|m| m.is_inline());
            let vpp = state.primitive.vertices();
            let block = Block {
                start: end,
                source: staged,
                inputs,
                vertices: count * vpp,
                verts_per_prim: vpp as u8,
                native: group.indexed().map(IndexedMesh::layout),
                general_mesh,
                general_inline,
            };
            end = end
                .checked_add(block.bytes()?)
                .ok_or_else(|| invalid("packed geometry size overflow"))?;
            if end > LIMIT {
                return Ok(None);
            }
            staged += block.staged_bytes()?;
            blocks.push(block);
            if has_external_mesh {
                external_meshes.push(group.general_mesh().filter(|m| !m.is_inline()));
            }
            if has_inline_mesh {
                inline_meshes.push(group.general_mesh().filter(|m| m.is_inline()));
            }
            // List headers start at offset zero. All source IDs were
            // checked above and cannot be observed by either shader.
            rep.state.primitive_id = 0;
            if general_mesh.is_none() {
                rep.state.instance_id = 0;
            }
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
                external_meshes: Vec::new(),
                inline_meshes: Vec::new(),
                trace: false,
                scissored: false,
            },
        )));
    }
    let mut data = Vec::new();
    if staged > 0 {
        data.try_reserve_exact(staged)
            .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
        data.resize(staged, 0);
        let mut remaining = blocks.iter();
        for (&group, &n) in groups.iter().zip(sizes) {
            let mut index = 0;
            while index < n {
                let block = remaining
                    .next()
                    .ok_or_else(|| invalid("missing packed block"))?;
                if block.general_mesh.is_some() {
                    break;
                }
                let start = block.source;
                let dst = &mut data[start..start + block.staged_bytes()?];
                if let Some(mesh) = group.indexed() {
                    mesh.write(dst)?;
                    break;
                }
                let layout = block.layout()?;
                let vpp = usize::from(block.verts_per_prim);
                if !super::strict_audit()
                    && block.inputs == Inputs::Quad
                    && vpp == 3
                    && let Group::Arrays(a) = group
                    && let Some(uvs) = a.uv
                {
                    let count = block.vertices / 3;
                    for i in 0..count {
                        let pts = a.points[index];
                        let uv = uvs[index];
                        let base = i * 48;
                        for j in 0..3 {
                            let off = base + j * 16;
                            dst[off..off + 4].copy_from_slice(&pts[j][0].to_le_bytes());
                            dst[off + 4..off + 8].copy_from_slice(&pts[j][1].to_le_bytes());
                            dst[off + 8..off + 12].copy_from_slice(&uv[j][0].to_le_bytes());
                            dst[off + 12..off + 16].copy_from_slice(&uv[j][1].to_le_bytes());
                        }
                        index += 1;
                    }
                    continue;
                }
                for i in 0..block.vertices / vpp {
                    group.write(index, layout, block.inputs, vpp, dst, i)?;
                    index += 1;
                }
            }
        }
    }
    Ok(Some((
        reps,
        Lists {
            blocks,
            data,
            shared: None,
            external_meshes,
            inline_meshes,
            trace: false,
            scissored,
        },
    )))
}
