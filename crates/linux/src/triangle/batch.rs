//! Several immutable program and uniform snapshots share one render pass.
//! All allocation, validation and relocation finishes before the first ioctl
//! that can execute work. Only tilers serialize on the shared polygon list.
pub(super) mod blends;
mod draw;
pub use draw::IndirectBatch;
pub(super) mod forward;
mod host;
pub use host::HostBatch;
mod indirect;
pub(super) mod packed;
pub use packed::{
    IndexedMesh, ListDraw, MAX_MESH_PASS_TRIANGLES, MAX_PACKED_DRAWS, MAX_PACKED_PASS_TRIANGLES,
    MAX_PACKED_TRIANGLES, PreparedLists, TriangleArrays,
};
mod pool;
pub use pool::{BatchPool, MeshFrame, PackedClearOp};
mod tiles;
pub(super) use tiles::OpaqueBands;

/// The tiler builds a single polygon list before any JS0 band runs.
/// Bound the whole list, including both triangles per clear. The full
/// tile rectangle per triangle deliberately ignores diagonal, scissor
/// and hidden-pixel discounts. This is a VA reservation policy, not a
/// hardware guarantee of bytes per primitive.
pub(super) fn band_heap_bytes(size: [u32; 2], records: usize) -> Option<u32> {
    const BIN_REFERENCES_PER_GRANULE: u64 = 1 << 15;
    if !(4..=128).contains(&records)
        || !size
            .into_iter()
            .all(|n| (48..=16384).contains(&n) && n.is_multiple_of(16))
    {
        return None;
    }
    let touches = size
        .into_iter()
        .fold(records as u64, |n, pixels| n * u64::from(pixels / 16));
    let bytes = touches.div_ceil(BIN_REFERENCES_PER_GRANULE) * u64::from(HEAP_BYTES);
    (bytes <= u64::from(triangle::MAX_HEAP_BYTES)).then_some(bytes as u32)
}
pub use tiles::OpaqueBudget;
mod verify;
use super::mrt;
use super::raster::{DepthInfo, DepthStencil, RasterDraw, TextureInfo};
use super::vertices::{External, Stream};
use super::{
    Addresses, Buffer, CLEAR_BYTES, Device, Fence, GEOMETRY_BYTES, HEAP_BYTES, Mapping, MemoryKind,
    Program, Record, ShaderStage, Stage, Triangle, batch_graph, input, invalid, triangle,
};
use crate::RasterState;
use crate::submit::{ImageUse, SampleReads};
use g31_execution::{AddressSpace, BatchDispatch, Chain, CheckedChain};
use std::io;
use std::sync::OnceLock;
use triangle::{SampleMode, StoreOrder};

pub(crate) fn strict_audit() -> bool {
    if cfg!(any(test, debug_assertions)) {
        return true;
    }
    static STRICT: OnceLock<bool> = OnceLock::new();
    *STRICT.get_or_init(|| {
        std::env::var_os("G31_STRICT_AUDIT").as_deref() == Some(std::ffi::OsStr::new("1"))
    })
}

pub(super) fn use_idvs(program: &Program) -> bool {
    let Some((pos, _)) = program.idvs_entries() else {
        return false;
    };
    static MODE: OnceLock<i8> = OnceLock::new();
    let mode = *MODE.get_or_init(|| {
        if std::env::var_os("G31_NO_IDVS").as_deref() == Some(std::ffi::OsStr::new("1")) {
            -1
        } else if std::env::var_os("G31_FORCE_IDVS").as_deref() == Some(std::ffi::OsStr::new("1")) {
            1
        } else {
            0
        }
    });
    if mode < 0 {
        return false;
    }
    if mode > 0 {
        return true;
    }
    // Prefer split IDVS only when position+varying shaders do not duplicate
    // heavy transform/trig work beyond the unified VS.
    let unified = program.fragment_entry();
    let split = program.code().len().saturating_sub(pos);
    split <= unified.saturating_add(128)
}

pub(super) fn crc_enabled() -> bool {
    if strict_audit() {
        return false;
    }
    static CRC: OnceLock<bool> = OnceLock::new();
    *CRC.get_or_init(|| {
        std::env::var_os("G31_NO_CRC").as_deref() != Some(std::ffi::OsStr::new("1"))
    })
}

pub(super) fn unique_bos(bos: &mut Vec<&Buffer>) {
    bos.sort_unstable_by_key(|b| b.handle());
    bos.dedup_by_key(|b| b.handle());
}

#[derive(Clone, Copy, Debug)]
pub struct BatchDraw<'a> {
    pub program: &'a Program,
    pub uniforms: &'a [f32],
    pub triangle: Triangle,
}

struct Plan<'a> {
    forward: forward::Policy,
    packed: Option<&'a packed::Lists>,
    fs_wait: Option<&'a Fence>,
    queries: super::occlusion::Batch<'a>,
    draws: &'a [BatchDraw<'a>],
    code: Vec<u8>,
    blends: blends::Library,
    offsets: Vec<u64>,
    output_bytes: u64,
    output_offset: u32,
    order: StoreOrder,
    mode: SampleMode,
    textures: Vec<Option<TextureInfo>>,
    // Empty for one-sampler programs; only a two-sampler draw pays for this.
    secondary: Vec<Option<&'a TextureInfo>>,
    texture_features: [u64; 4],
    suballocated: bool,
    sampled_planes: Vec<&'a Buffer>,
    states: Vec<RasterState>,
    extra: Vec<Option<g31_bifrost::triangle::ExtraAttributes<'a>>>,
    depth: Option<DepthInfo>,
    stream: Option<Stream>,
    mrt: Option<&'a mrt::Batch<'a>>,
}

struct Packet {
    tiler_features: u64,
    draws: Vec<[u8; GEOMETRY_BYTES]>,
    fragment: [u8; g31_bifrost::MAX_CLEAR_BYTES],
    indirect: Option<indirect::Relocations>,
}

// interface::validate verifies the sampler mask against the final
// instructions. A buffer fetch has no implicit derivatives. D24S8
// restore does contain an implicit 2D sample for its stencil byte.
fn quad_helpers(p: &Program) -> bool {
    p.needs_sampled_image() && !p.buffer_sampler()
}

pub(super) fn vertex_bindings(program: &Program, state: &RasterState) -> io::Result<()> {
    if !super::texel::valid_extent(program, state.texel_extent) {
        return Err(invalid("invalid buffer texture size"));
    }
    if state.flat_integer.is_some() != program.flat_integer_attribute().is_some()
        || state.flat_integer.is_some()
            && (!program.buffer_sampler()
                || program.polygon_input()
                || state.primitive != crate::Primitive::Triangles)
    {
        return Err(invalid(
            "flat integer input does not match the direct triangle",
        ));
    }
    if program.four_attributes().is_some()
        && (state.primitive != crate::Primitive::Triangles
            || state.position_w.is_some()
            || program.polygon_input()
            || program.writes_point_size()
            || program.clip_distance_mask() != 0
            || program.interpolator_count() != 1
            || program.sampler().is_some())
    {
        return Err(invalid("unsupported four-attribute raster path"));
    }
    if program.vertex_only() {
        return Err(invalid("capture-only vertices cannot enter a tiler pass"));
    }
    if state.programmable_point_size
        && (!program.writes_point_size() || state.primitive != crate::Primitive::Points)
    {
        return Err(invalid(
            "programmable size requires a point with a size export",
        ));
    }
    state.validate_vertex_inputs().map_err(io::Error::other)?;
    if program.polygon_input() {
        if state.position_z.is_some()
            || state.position_w.is_some()
            || state.uv.is_some()
            || state.colors.is_some()
        {
            return Err(invalid("polygon raster shader requires an expanded VBO"));
        }
        return Ok(());
    }
    let position = match program.position_components() {
        2 => state.position_z.is_none(),
        3 => state.position_z.is_some() && state.position_w.is_none(),
        4 => state.position_z.is_some(),
        _ => false,
    };
    if !position
        || program.uv_attribute().is_some() != state.uv.is_some()
        || program.color_attribute().is_some() != state.colors.is_some()
        || state.colors.is_some()
            && (program.clip_distance_mask() != 0 || program.interpolator_count() != 2)
    {
        return Err(invalid("vertex bindings and linked shader do not match"));
    }
    Ok(())
}

impl<'a> Plan<'a> {
    fn bind_texture(
        &mut self,
        index: usize,
        src: &'a super::raster::SampledImage,
    ) -> io::Result<()> {
        let second = src.second.as_deref().map(|v| &v.info);
        if second.is_some() && self.secondary.is_empty() {
            self.secondary
                .try_reserve_exact(self.draws.len())
                .map_err(io::Error::other)?;
            self.secondary.resize(self.draws.len(), None);
        }
        if let Some(slot) = self.secondary.get_mut(index) {
            *slot = second;
        }
        for image in src.views() {
            if let Some(plane) = image.sampled_plane()
                && !self
                    .sampled_planes
                    .iter()
                    .any(|old| old.shares_image(plane))
            {
                self.sampled_planes
                    .try_reserve(1)
                    .map_err(io::Error::other)?;
                self.sampled_planes.push(plane);
            }
        }
        self.textures[index] = Some(src.info);
        Ok(())
    }
    fn polygon(&self, index: usize) -> Option<super::polygon::Fetch> {
        self.mrt?.polygons.fetches.get(index).copied().flatten()
    }
    fn new(draws: &'a [BatchDraw<'a>]) -> io::Result<Self> {
        if draws.is_empty() || draws.len() > input::MAX_BATCH_DRAWS {
            return Err(invalid("invalid triangle batch count"));
        }
        let head = draws[0].triangle;
        let output_bytes = u64::from(head.stride) * u64::from(head.size[1]);
        let mut code = Vec::new();
        let mut offsets = Vec::new();
        offsets
            .try_reserve_exact(draws.len())
            .map_err(io::Error::other)?;
        for (i, draw) in draws.iter().enumerate() {
            let t = draw.triangle;
            if t.size != head.size
                || t.stride != head.stride
                || t.clear != head.clear
                || draw.program.uniform_words() != draw.uniforms.len()
                || t.points.iter().flatten().any(|v| !v.is_finite())
            {
                return Err(invalid(
                    "mismatched clear, target, uniform layout or invalid vertex",
                ));
            }
            if let Some(n) = draws[..i]
                .iter()
                .position(|old| std::ptr::eq(old.program, draw.program))
            {
                offsets.push(offsets[n]);
            } else {
                super::interface::validate(draw.program)?;
                let bytes = draw.program.code();
                if code.len() + bytes.len() > blends::LIMIT {
                    return Err(invalid("linked programs exceed the executable BO limit"));
                }
                offsets.push(code.len() as u64);
                code.try_reserve(bytes.len()).map_err(io::Error::other)?;
                code.extend_from_slice(bytes);
            }
        }
        let mut textures = Vec::new();
        let mut states = Vec::new();
        textures
            .try_reserve_exact(draws.len())
            .map_err(io::Error::other)?;
        states
            .try_reserve_exact(draws.len())
            .map_err(io::Error::other)?;
        textures.resize(draws.len(), None);
        states.resize(draws.len(), RasterState::default());
        Ok(Self {
            forward: Default::default(),
            packed: None,
            fs_wait: None,
            queries: Default::default(),
            draws,
            output_bytes,
            output_offset: 0,
            code,
            blends: blends::Library::default(),
            offsets,
            order: StoreOrder::Rgba,
            mode: SampleMode::Single,
            textures,
            secondary: Vec::new(),
            texture_features: [0; 4],
            suballocated: false,
            sampled_planes: Vec::new(),
            states,
            extra: Vec::new(),
            depth: None,
            stream: None,
            mrt: None,
        })
    }

    // An external VertexBatch represents one application draw. Its initial
    // attachment restores use separate programs and must keep their own
    // uniforms. All remaining triangles can reuse the same CPU-side values.
    // encode_linked copies them into a separate VS bank in every record.
    fn stream_push(&self) -> io::Result<Option<(usize, Vec<u32>)>> {
        let Some(stream) = self.stream else {
            return Ok(None);
        };
        if !stream.covers(self.draws.len()) {
            return Err(invalid(
                "direct vertex count does not cover all draw records",
            ));
        }
        let start = stream.first_application_draw();
        let draws = &self.draws[start..];
        let first = draws.first().ok_or(invalid("empty vertex stream"))?;
        if draws
            .iter()
            .any(|draw| !std::ptr::eq(draw.program, first.program))
        {
            return Err(invalid("multiple programs in one external vertex stream"));
        }
        if first.program.draw_slots() == [None; 3] {
            return Ok(None);
        }
        let values = stream
            .draw
            .ok_or(invalid("missing vertex draw parameters"))?;
        let words = first
            .program
            .push_for_draw(first.triangle.size, values)
            .map_err(io::Error::other)?;
        Ok(Some((start, words)))
    }

    fn single_program_id(&self) -> Option<u64> {
        if !self.blends.is_empty() || self.draws.is_empty() {
            return None;
        }
        let first = self.draws[0].program;
        self.draws[1..]
            .iter()
            .all(|d| std::ptr::eq(d.program, first))
            .then_some(first.id())
    }

    fn list(&self, i: usize) -> io::Result<Option<packed::Block>> {
        self.packed.map(|lists| lists.block(i)).transpose()
    }

    fn heap_bytes(&self) -> io::Result<u32> {
        if self.forward.bands.is_some() {
            let first = self.draws.first().ok_or(invalid("empty row pass"))?;
            return band_heap_bytes(first.triangle.size, self.draws.len())
                .ok_or(invalid("row pass exceeds the tiler heap limit"));
        }
        let Some(lists) = self.packed else {
            return Ok(HEAP_BYTES);
        };
        if lists.blocks.len() != self.draws.len() {
            return Err(invalid("packed heap count mismatch"));
        }
        packed::heap_bytes(
            self.draws
                .iter()
                .zip(&lists.blocks)
                .map(|(draw, block)| block.heap_load(draw.program.four_attributes().is_some())),
        )
    }

    fn encode(&self, addresses: Addresses, features: u64) -> io::Result<Packet> {
        let heap_bytes = self.heap_bytes()?;
        if let Some(mrt) = self.mrt
            && (self.stream.is_some()
                || !(1..=8).contains(&mrt.frame.count)
                || mrt.routes.len() != self.draws.len()
                || mrt.frame.extent != self.draws[0].triangle.size)
        {
            return Err(invalid("invalid MRT geometry contract"));
        }
        let direct = self.stream_push()?;
        let addresses = Addresses {
            target: addresses
                .target
                .checked_add(u64::from(self.output_offset))
                .ok_or(invalid("output address overflow"))?,
            ..addresses
        };
        let mut draws = Vec::new();
        draws
            .try_reserve_exact(self.draws.len())
            .map_err(io::Error::other)?;
        let mut fragment = [0; g31_bifrost::MAX_CLEAR_BYTES];
        for (i, item) in self.draws.iter().enumerate() {
            let state = self.states[i];
            let geometry = addresses
                .geometry
                .checked_add((i * GEOMETRY_BYTES) as u64)
                .ok_or(invalid("job address overflow"))?;
            if i > 0
                && !strict_audit()
                && let Some(lists) = self.packed
                && self.mrt.is_none()
                && self.stream.is_none()
                && self.queries.buffers().len() == 0
                && self.secondary.get(i).copied().flatten().is_none()
                && self.secondary.get(i - 1).copied().flatten().is_none()
                && self.extra.get(i).copied().flatten().is_none()
                && self.extra.get(i - 1).copied().flatten().is_none()
                && std::ptr::eq(item.program, self.draws[i - 1].program)
                && !use_idvs(item.program)
                && !item.program.reads_instance_id()
                && item.triangle.size == self.draws[i - 1].triangle.size
                && match (self.textures[i], self.textures[i - 1]) {
                    (None, None) => true,
                    (Some(a), Some(b)) => {
                        a.mapping.gpu_va == b.mapping.gpu_va
                            && a.mapping.handle == b.mapping.handle
                            && a.mapping.generation == b.mapping.generation
                            && a.texels().is_none()
                            && b.texels().is_none()
                            && !a.plane().is_some_and(|p| p.depth_pair)
                            && !b.plane().is_some_and(|p| p.depth_pair)
                    }
                    _ => false,
                }
                && self.forward_pixels(i) == self.forward_pixels(i - 1)
                && {
                    let a = &self.states[i - 1];
                    let b = &state;
                    a.primitive == g31_bifrost::raster::Primitive::Triangles
                        && b.primitive == g31_bifrost::raster::Primitive::Triangles
                        && a.primitive_id == b.primitive_id
                        && a.instance_id == b.instance_id
                        && a.viewport == b.viewport
                        && a.flip_y == b.flip_y
                        && a.front_ccw == b.front_ccw
                        && a.cull_front == b.cull_front
                        && a.cull_back == b.cull_back
                        && a.depth_range == b.depth_range
                        && a.blend == b.blend
                        && a.color_mask == b.color_mask
                        && a.sample_mask == b.sample_mask
                        && a.alpha_to_coverage == b.alpha_to_coverage
                        && a.alpha_to_one == b.alpha_to_one
                        && a.multisample == b.multisample
                        && a.depth == b.depth
                        && a.stencil == b.stencil
                        && a.depth_bias == b.depth_bias
                        && a.flat_integer == b.flat_integer
                        && a.texel_extent == b.texel_extent
                        && !a.programmable_point_size
                        && !b.programmable_point_size
                }
            {
                let mut cloned = triangle::clone_packed_scissor(
                    &draws[i - 1],
                    geometry,
                    &state,
                    item.triangle.size,
                );
                if item.uniforms != self.draws[i - 1].uniforms {
                    let vs_push = item
                        .program
                        .push_for_primitive(
                            ShaderStage::Vertex,
                            item.triangle.size,
                            item.uniforms,
                            state.primitive_id,
                        )
                        .map_err(io::Error::other)?;
                    let fs_push = item
                        .program
                        .push_for_primitive(
                            ShaderStage::Fragment,
                            item.triangle.size,
                            item.uniforms,
                            state.primitive_id,
                        )
                        .map_err(io::Error::other)?;
                    triangle::patch_packed_pushes(&mut cloned, geometry, &vs_push, &fs_push);
                }
                lists
                    .block(i)?
                    .bind(&mut cloned, geometry, addresses.geometry, lists, None)?;
                draws.push(cloned);
                continue;
            }
            let (links, _) = self.links(i, addresses.code)?;
            let program = item.program;
            let secondary = self.secondary.get(i).copied().flatten();
            if !super::raster::pair::matches(program, secondary.is_some()) {
                return Err(invalid("shader disagrees with paired texture table"));
            }
            let polygon = self.polygon(i);
            if program.polygon_input() != polygon.is_some() {
                return Err(invalid("missing or unexpected polygon stream"));
            }
            vertex_bindings(program, &state)?;
            let texels = self.textures[i]
                .and_then(TextureInfo::texels)
                .map(|b| b.prepare())
                .transpose()?;
            if program.texel_count_slot().is_some() != texels.is_some()
                || program.size_only() && self.textures[i].is_some()
            {
                return Err(invalid("buffer sampler and texel source disagree"));
            }
            let push = |stage| {
                if stage == ShaderStage::Fragment
                    && let Some(count) = state.texel_extent
                {
                    return program
                        .push_for_extent(
                            item.triangle.size,
                            item.uniforms,
                            state.primitive_id,
                            count,
                        )
                        .map_err(io::Error::other);
                }
                if stage == ShaderStage::Vertex && program.reads_instance_id() {
                    return program
                        .push_for_instance(item.triangle.size, item.uniforms, state.instance_id)
                        .map_err(io::Error::other);
                }
                if let (ShaderStage::Fragment, Some(view)) = (stage, texels.as_ref()) {
                    if let Some(first) = state.flat_integer {
                        return program
                            .push_for_buffer_with_flat(
                                item.triangle.size,
                                item.uniforms,
                                state.primitive_id,
                                view,
                                first,
                                state.instance_id,
                            )
                            .map_err(io::Error::other);
                    }
                    return program
                        .push_for_buffer(
                            item.triangle.size,
                            item.uniforms,
                            state.primitive_id,
                            view,
                        )
                        .map_err(io::Error::other);
                }
                item.program
                    .push_for_primitive(
                        stage,
                        item.triangle.size,
                        item.uniforms,
                        state.primitive_id,
                    )
                    .map_err(io::Error::other)
            };
            let per_primitive;
            let vertex_push = match &direct {
                Some((start, words)) if i >= *start => words,
                _ => {
                    per_primitive = push(ShaderStage::Vertex)?;
                    &per_primitive
                }
            };
            let code = addresses
                .code
                .checked_add(self.offsets[i])
                .ok_or(invalid("code address overflow"))?;
            let mut instance = item
                .triangle
                .encode_linked_with_heap(
                    Addresses {
                        code,
                        geometry,
                        ..addresses
                    },
                    features,
                    triangle::Stages {
                        code: item.program.code(),
                        fragment_entry: item.program.fragment_entry(),
                        vertex_push,
                        fragment_push: &push(ShaderStage::Fragment)?,
                        varying: program.interpolator_count() == 1
                            && program.clip_distance_mask() == 0,
                    },
                    self.order,
                    self.mode,
                    heap_bytes,
                )
                .map_err(io::Error::other)?;
            if item.program.clip_distance_mask() != 0 {
                instance
                    .bind_clip_streams(geometry, item.program.interpolator_count())
                    .map_err(io::Error::other)?;
            } else {
                if program.interpolator_count() > 1 {
                    instance
                        .bind_smooth_streams(geometry, program.interpolator_count())
                        .map_err(io::Error::other)?;
                }
                if program.may_discard() {
                    instance.apply_discard();
                }
            }
            // Every invocation of a VS that writes gl_PointSize needs a
            // live destination, even when its result is not used for tiling.
            if program.writes_point_size() {
                instance
                    .bind_point_size(geometry)
                    .map_err(io::Error::other)?;
            }
            if let Some(mrt) = self.mrt {
                let outputs = program.output_mask();
                let routes = &mrt.routes[i];
                if (u16::from(outputs) >> mrt.frame.count) != 0
                    || routes.iter().enumerate().any(|(slot, color)| {
                        color.is_some()
                            && (mrt.frame.slots[slot].is_none() || outputs & (1 << slot) == 0)
                    })
                {
                    return Err(invalid(
                        "uncovered shader output or unattached blend descriptor",
                    ));
                }
                state
                    .apply_mrt_linked(
                        &mut instance.geometry,
                        item.triangle.size,
                        self.depth.is_some(),
                        &routes[..mrt.frame.count],
                        &links,
                    )
                    .map_err(io::Error::other)?;
            } else {
                if program.output_mask() & !1 != 0 {
                    return Err(invalid("multiple shader outputs require MRT routing"));
                }
                state
                    .apply_linked(
                        &mut instance.geometry,
                        item.triangle.size,
                        self.depth.is_some(),
                        &links,
                    )
                    .map_err(io::Error::other)?;
            }
            if program.four_attributes().is_some() {
                let attrs = self
                    .extra
                    .get(i)
                    .copied()
                    .flatten()
                    .ok_or(invalid("unbound additional attributes"))?;
                if self.stream.is_some() || polygon.is_some() {
                    return Err(invalid("conflicting four-attribute fetches"));
                }
                triangle::bind_four_inputs(&mut instance.geometry, geometry, attrs)
                    .map_err(io::Error::other)?;
            }
            if let Some(fetch) = self.stream.and_then(|s| s.fetch(i)) {
                if state.primitive != crate::Primitive::Triangles || program.writes_point_size() {
                    return Err(invalid("invalid primitive for an external triangle list"));
                }
                fetch.encode(&mut instance.geometry);
            }
            if let Some(fetch) = polygon {
                fetch.check(program, state.primitive.vertices())?;
                fetch.encode(geometry, &mut instance.geometry)?;
            }
            if let Some(view) = texels {
                let slot = program
                    .texel_count_slot()
                    .ok_or(invalid("missing buffer size push"))?;
                view.bind(&mut instance.geometry, geometry, slot)
                    .map_err(io::Error::other)?;
            } else if let Some(&second) = secondary {
                let views = super::raster::pair::descriptors(
                    self.textures[i].ok_or_else(|| invalid("missing primary sampled image"))?,
                    second,
                    self.texture_features,
                )?;
                g31_bifrost::texture::pair::bind(&mut instance.geometry, geometry, &views)
                    .map_err(io::Error::other)?;
            } else if let Some(info) = self.textures[i] {
                let texture = info.mapping;
                let depth_pair = info.plane().is_some_and(|p| p.depth_pair);
                let restore = RasterState {
                    sample_mask: if self.mode == SampleMode::Layered4 {
                        state.sample_mask
                    } else {
                        u16::MAX
                    },
                    ..RasterState::depth_restore()
                };
                if depth_pair != item.program.restores_depth()
                    || depth_pair
                        && (self.depth.is_none()
                            || state != restore
                            || self.mode == SampleMode::Layered4
                                && !matches!(state.sample_mask, 1 | 2 | 4 | 8))
                {
                    return Err(invalid("mismatched depth-restore program, views or tests"));
                }
                if depth_pair {
                    RasterState::apply_depth_restore(&mut instance.geometry);
                }
                if item.program.sampler().is_none() {
                    return Err(invalid("unexpected texture binding"));
                }
                instance.geometry[352..360].copy_from_slice(&texture.gpu_va.to_le_bytes());
                let sampler = texture
                    .gpu_va
                    .checked_add(if depth_pair { 64 } else { 32 })
                    .ok_or_else(|| invalid("sampler pointer overflow"))?;
                instance.geometry[360..368].copy_from_slice(&sampler.to_le_bytes());
                let count = if depth_pair { 0x20001u32 } else { 0x10001u32 };
                instance.geometry[520..524].copy_from_slice(&count.to_le_bytes());
            }
            if i == 0 {
                let part = &mut fragment[..self.fragment_bytes()];
                if let Some(mrt) = self.mrt {
                    mrt.frame.encode(addresses, self.depth, self.mode, part)?;
                } else if let Some(depth) = self.depth {
                    depth.frame(item.triangle, self.order, self.mode, addresses, part)?;
                } else {
                    part.copy_from_slice(&instance.fragment);
                }
            }
            if let Some(report) = self.queries.at(i) {
                report
                    .counter
                    .apply(&mut instance.geometry)
                    .map_err(io::Error::other)?;
            }
            if let Some(lists) = self.packed {
                let idvs = if use_idvs(program) {
                    program
                        .idvs_entries()
                        .map(|(p, v)| (code + p as u64, code + v as u64))
                } else {
                    None
                };
                lists.block(i)?.bind(
                    &mut instance.geometry,
                    geometry,
                    addresses.geometry,
                    lists,
                    idvs,
                )?;
            }
            let fpk = self.forward_pixels(i);
            fpk.apply_shader(&state, &mut instance.geometry, quad_helpers(program))
                .map_err(io::Error::other)?;
            if !strict_audit() && fpk != g31_bifrost::raster::ForwardPixels::Disabled {
                let p = u32::from_le_bytes(
                    instance.geometry[triangle::FS + 16..triangle::FS + 20]
                        .try_into()
                        .unwrap(),
                );
                let patched = match fpk {
                    g31_bifrost::raster::ForwardPixels::Clear
                        if state.stencil.is_none()
                            && state.color_mask == 15
                            && state.scissor.is_none() =>
                    {
                        // Bifrost v7 early-Z runs before FPK so later draws see
                        // cleared Z while obsolete clear shading is killed by FPK.
                        (p & !(0x3f << 19)) | (1 << 19) | (1 << 20) | (2 << 21) | (2 << 23)
                    }
                    g31_bifrost::raster::ForwardPixels::Replace
                    | g31_bifrost::raster::ForwardPixels::BeKilled
                        if state.depth.is_none() && state.stencil.is_none() =>
                    {
                        // When Z/S tests always pass, Weak Early avoids Force Early
                        // serialization in Bifrost v7's fragment pipeline.
                        (p & !(0xf << 21)) | (2 << 21) | (2 << 23)
                    }
                    _ => p,
                };
                if patched != p {
                    instance.geometry[triangle::FS + 16..triangle::FS + 20]
                        .copy_from_slice(&patched.to_le_bytes());
                }
                if matches!(
                    state.blend,
                    g31_bifrost::raster::BlendMode::Replace
                        | g31_bifrost::raster::BlendMode::SrcAlpha
                ) && !state.alpha_to_coverage
                {
                    let ms = u32::from_le_bytes(
                        instance.geometry[triangle::FS + 32..triangle::FS + 36]
                            .try_into()
                            .unwrap(),
                    );
                    instance.geometry[triangle::FS + 32..triangle::FS + 36]
                        .copy_from_slice(&(ms | (3 << 22)).to_le_bytes());
                }
            }
            program.fragment_config().apply(&mut instance.geometry);
            draws.push(instance.geometry);
        }
        triangle::chain_draws(addresses.geometry, &mut draws).map_err(io::Error::other)?;
        Ok(Packet {
            tiler_features: features,
            draws,
            fragment,
            indirect: None,
        })
    }

    fn graph(
        &self,
        image: &Packet,
        mappings: [Mapping; 5],
    ) -> io::Result<(AddressSpace, Chain, Chain)> {
        self.graph_at(image, mappings, 0, &image.fragment[..self.fragment_bytes()])
    }

    fn graph_at(
        &self,
        image: &Packet,
        mappings: [Mapping; 5],
        offset: u32,
        fragment: &[u8],
    ) -> io::Result<(AddressSpace, Chain, Chain)> {
        if let Some(lists) = self.packed {
            lists.validate(self.draws.len())?;
        }
        if self.draws.is_empty() || image.draws.len() != self.draws.len() {
            return Err(invalid("incomplete draw image"));
        }
        // Rebuild the first, shared context solely from trusted metadata.
        // This also covers the hierarchy mask and every reserved/state word.
        let address = mappings[0]
            .gpu_va
            .checked_add(triangle::CONTEXT as u64)
            .ok_or(invalid("tiler context address overflow"))?;
        let expected = g31_bifrost::Tiler {
            extent: self.draws[0].triangle.size,
            samples: self.mode.samples(),
            features: image.tiler_features,
            heap_gpu: mappings[3].gpu_va,
            heap_bytes: self.heap_bytes()?,
        }
        .encode(address)
        .map_err(io::Error::other)?;
        if image.draws[0][triangle::CONTEXT..triangle::VS_PUSH] != expected {
            return Err(invalid("invalid initial tiler context or heap"));
        }
        self.verify_code(mappings[2])?;
        self.verify_opaque(image, mappings, offset, fragment)?;
        let direct = self.stream_push()?;
        let mut records = Vec::new();
        records
            .try_reserve_exact(self.draws.len())
            .map_err(io::Error::other)?;
        for (i, geometry) in image.draws.iter().enumerate() {
            if let Some((start, words)) = &direct
                && i >= *start
            {
                // The raster state owns the first six viewport/depth words.
                // Check every subsequent word and the exact FAU pair count.
                // batch_graph separately verifies the bank's owning VA.
                let pairs = (super::ptr(geometry, 496) >> 15) & 127;
                if pairs * 2 != words.len() as u64
                    || words.iter().enumerate().skip(6).any(|(slot, value)| {
                        let at = triangle::VS_PUSH + 4 * slot;
                        geometry[at..at + 4] != value.to_le_bytes()
                    })
                {
                    return Err(invalid("stale vertex draw parameters or preload count"));
                }
            }
            let (links, blends) = self.links(i, mappings[2].gpu_va)?;
            let program = self.draws[i].program;
            let indirect = image.indirect.as_ref().and_then(|bank| bank.lookup(i));
            if self.polygon(i).is_some_and(|fetch| fetch.geometry) != indirect.is_some() {
                return Err(invalid("missing or unexpected indirect VS push"));
            }
            if let Some((bank, offset)) = indirect {
                let mrt = self
                    .mrt
                    .ok_or(invalid("indirect draw requires a geometry stream"))?;
                let push = bank
                    .gpu_va
                    .checked_add(offset.into())
                    .ok_or(invalid("invalid indirect VS push VA"))?;
                self.states[i]
                    .validate_mrt_linked_with_push(
                        geometry,
                        &mrt.routes[i][..mrt.frame.count],
                        &links,
                        push,
                    )
                    .map_err(io::Error::other)?;
                self.states[i]
                    .validate_primitive_with_push(
                        geometry,
                        self.draws[i].triangle.size,
                        program.writes_point_size(),
                        push,
                    )
                    .map_err(io::Error::other)?;
            } else if let Some(mrt) = self.mrt {
                self.states[i]
                    .validate_mrt_linked(geometry, &mrt.routes[i][..mrt.frame.count], &links)
                    .map_err(io::Error::other)?;
            } else {
                self.states[i]
                    .validate_linked_with_config(geometry, &links, program.fragment_config())
                    .map_err(io::Error::other)?;
            }
            self.states[i]
                .validate_samples(geometry, self.mode)
                .map_err(io::Error::other)?;
            self.forward_pixels(i)
                .validate_shader_with_config(
                    &self.states[i],
                    geometry,
                    self.mode,
                    program.may_discard(),
                    program.restores_depth(),
                    quad_helpers(program),
                    program.fragment_config(),
                )
                .map_err(io::Error::other)?;
            let packed = self.list(i)?;
            if let (Some(block), Some(lists)) = (packed, self.packed) {
                block.validate(
                    i,
                    &self.states[i],
                    geometry,
                    self.draws[i].triangle.size,
                    mappings[0].gpu_va,
                    lists,
                )?;
            } else if indirect.is_none() {
                self.states[i]
                    .validate_primitive(
                        geometry,
                        self.draws[i].triangle.size,
                        program.writes_point_size(),
                    )
                    .map_err(io::Error::other)?;
            }
            records.push(Record {
                packed,
                counter: self.queries.at(i),
                geometry,
                program: Some(program),
                code_bytes: program.code().len() as u64,
                code_offset: self.offsets[i],
                texture: self.textures[i],
                secondary: self.secondary.get(i).copied().flatten(),
                texel_extent: self.states[i].texel_extent,
                fetch: self.stream.and_then(|s| s.fetch(i)),
                polygon: self.polygon(i),
                indirect,
                blends,
                vertices: self.states[i].primitive.vertices(),
                programmable: self.states[i].programmable_point_size,
            });
        }
        batch_graph(
            mappings,
            &records,
            (offset, fragment),
            self.output_offset,
            self.output_bytes,
            self.depth,
            self.mode,
            self.mrt.map(|m| &m.frame),
            self.texture_features,
            self.suballocated,
            self.forward.bands.is_some(),
        )
    }
    fn fragment_bytes(&self) -> usize {
        CLEAR_BYTES
            + 64 * (usize::from(self.depth.is_some()) + self.mrt.map_or(0, |m| m.frame.count - 1))
    }
}

impl Device {
    /// Clear the destination once and draw all triangles in list order.
    /// Draws share extent, row pitch and background. Each draw can bind
    /// different code, uniforms and vertex data. The result covers both
    /// queue slots and all external inputs.
    pub fn draw_program_batch(
        &self,
        draws: &[BatchDraw<'_>],
        dst: &Buffer,
        inputs: &[&Fence],
    ) -> io::Result<Fence> {
        self.submit_batch(draws, dst, inputs, StoreOrder::Rgba, None)
            .map(|s| s.finish)
    }

    /// Use a little-endian AR24 or XR24 plane. Pass logical RGBA colors.
    /// The render target swaps red and blue once during tile writeback.
    pub fn draw_program_batch_bgra(
        &self,
        draws: &[BatchDraw<'_>],
        dst: &Buffer,
        inputs: &[&Fence],
    ) -> io::Result<Fence> {
        self.submit_batch(draws, dst, inputs, StoreOrder::Bgra, None)
            .map(|s| s.finish)
    }

    pub(super) fn submit_batch(
        &self,
        draws: &[BatchDraw<'_>],
        dst: &Buffer,
        inputs: &[&Fence],
        order: StoreOrder,
        texture: Option<&Buffer>,
    ) -> io::Result<super::Submitted> {
        let mut plan = Plan::new(draws)?;
        plan.order = order;
        plan.textures
            .fill(texture.map(|t| TextureInfo::probe(t.mapping())));
        plan.link_blends()?;
        self.execute(&plan, dst, inputs, texture.as_slice(), None, None)
    }

    /// Execute mixed textured and solid triangles in order. One full color
    /// clear and an optional D24S8 clear apply to the entire pass. All
    /// position, UV, color, texture and uniform references are captured per draw.
    pub fn draw_raster_batch(
        &self,
        draws: &[RasterDraw<'_>],
        dst: &Buffer,
        bgra: bool,
        depth: Option<DepthStencil<'_>>,
        inputs: &[&Fence],
    ) -> io::Result<Fence> {
        self.submit_raster(draws, dst, bgra, depth, inputs)
            .map(|s| s.finish)
    }

    pub(super) fn submit_raster(
        &self,
        draws: &[RasterDraw<'_>],
        dst: &Buffer,
        bgra: bool,
        depth: Option<DepthStencil<'_>>,
        inputs: &[&Fence],
    ) -> io::Result<super::Submitted> {
        self.submit_raster_at(
            draws,
            dst,
            0,
            bgra,
            depth,
            inputs,
            None,
            SampleMode::Single,
            None,
            Default::default(),
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "The direct vertex BO must accompany its reserved target through both JM slots"
    )]
    pub(super) fn submit_raster_at(
        &self,
        draws: &[RasterDraw<'_>],
        dst: &Buffer,
        offset: u32,
        bgra: bool,
        depth: Option<DepthStencil<'_>>,
        inputs: &[&Fence],
        external: Option<External<'_>>,
        mode: SampleMode,
        mrt: Option<&mrt::Batch<'_>>,
        forward: forward::Policy,
    ) -> io::Result<super::Submitted> {
        if draws.is_empty() || draws.len() > input::MAX_BATCH_DRAWS {
            return Err(invalid("invalid render pass size"));
        }
        if depth.is_some_and(|d| d.buffer.is_heap() || d.buffer.file_id() != self.id()) {
            return Err(invalid("invalid depth buffer"));
        }
        let mut commands = Vec::new();
        commands
            .try_reserve_exact(draws.len())
            .map_err(io::Error::other)?;
        commands.extend(draws.iter().map(|item| item.draw));
        let mut plan = Plan::new(&commands)?;
        plan.forward = forward;
        plan.queries = super::occlusion::Batch::capture(self, draws)?;
        plan.suballocated = external.as_ref().is_some_and(|s| s.writer.is_some());
        plan.mode = mode;
        plan.mrt = mrt;
        plan.stream = external.as_ref().and_then(|p| p.input.map(|s| s.stream));
        plan.output_offset = offset;
        if bgra {
            plan.order = StoreOrder::Bgra;
        }
        plan.depth = depth.map(DepthInfo::from);
        self.submit_plan(plan, draws, dst, depth, inputs, external)
    }

    fn submit_plan<'a>(
        &self,
        mut plan: Plan<'a>,
        draws: &[RasterDraw<'a>],
        dst: &Buffer,
        depth: Option<DepthStencil<'_>>,
        inputs: &[&Fence],
        external: Option<External<'_>>,
    ) -> io::Result<super::Submitted> {
        plan.texture_features = self.info().texture_features;
        let mut textures: Vec<&Buffer> = Vec::new();
        textures
            .try_reserve_exact(
                draws.len() * 2
                    + 2 * draws
                        .iter()
                        .filter(|item| item.texture.is_some_and(|t| t.second.is_some()))
                        .count(),
            )
            .map_err(io::Error::other)?;
        for (i, record) in draws.iter().enumerate() {
            plan.states[i] = record.state;
            record.validate_extra()?;
            if let Some(extra) = record.extra {
                if plan.extra.is_empty() {
                    plan.extra
                        .try_reserve_exact(draws.len())
                        .map_err(io::Error::other)?;
                    plan.extra.resize(draws.len(), None);
                }
                plan.extra[i] = Some(extra);
            }
            if let Some(src) = record.texture {
                src.validate(self)?;
                plan.bind_texture(i, src)?;
                for bo in src
                    .views()
                    .flat_map(|view| std::iter::once(&view.buffer).chain(view.source.iter()))
                {
                    if !textures.iter().any(|old| old.handle() == bo.handle()) {
                        textures.push(bo);
                    }
                }
            }
        }
        if plan.suballocated {
            // A disjoint subresource of the target already belongs to
            // the exclusive writer. graph() verifies every mip before
            // the writer may cover those reads in either JM slot.
            plan.sampled_planes
                .retain(|source| !source.shares_image(dst));
        }
        plan.link_blends()?;
        if let Some(budget) = plan.forward.bands {
            if !inputs.is_empty()
                || external.is_some()
                || plan.suballocated
                || plan.stream.is_some()
                || !plan.sampled_planes.is_empty()
                || !plan.extra.is_empty()
                || plan.mrt.is_some()
                || plan.mode != SampleMode::Single
                || plan.order != StoreOrder::Rgba
                || !plan.forward.bound_work
                || !plan.forward.corner_budget
                || draws.iter().any(|r| r.occlusion.is_some())
            {
                return Err(invalid("incompatible retained row pass"));
            }
            let rows = budget
                .rows()
                .ok_or(invalid("invalid retained row budget"))?;
            dst.invalidate_crc();
            return self.submit_bands(&plan, rows, dst, &textures, depth.map(|v| v.buffer));
        }
        self.execute(
            &plan,
            dst,
            inputs,
            &textures,
            depth.map(|v| v.buffer),
            external,
        )
    }

    fn execute(
        &self,
        plan: &Plan<'_>,
        dst: &Buffer,
        inputs: &[&Fence],
        textures: &[&Buffer],
        depth: Option<&Buffer>,
        mut external: Option<External<'_>>,
    ) -> io::Result<super::Submitted> {
        let span = plan
            .output_bytes
            .checked_mul(u64::from(plan.mode.color_planes()))
            .ok_or(invalid("color storage size overflow"))?;
        if dst.is_heap()
            || dst.file_id() != self.id()
            || !plan.output_offset.is_multiple_of(64)
            || u64::from(plan.output_offset)
                .checked_add(span)
                .is_none_or(|end| end > dst.size())
        {
            return Err(invalid("invalid triangle destination"));
        }
        let bytes = match plan.packed {
            Some(lists) => lists.validate(plan.draws.len())?,
            None => GEOMETRY_BYTES * plan.draws.len(),
        };
        let size = u32::try_from(bytes).map_err(|_| invalid("geometry allocation overflow"))?;
        let pool::Scratch {
            mut geometry,
            fragment,
            code,
            heap,
            cache,
        } = pool::acquire(
            self,
            plan,
            size,
            external.is_some(),
            inputs,
            |bytes, kind| self.allocate(bytes, kind),
        )?;
        let mut image = plan.encode(
            Addresses {
                geometry: geometry.gpu_va(),
                fragment: fragment.gpu_va(),
                code: code.gpu_va(),
                heap: heap.gpu_va(),
                target: dst.gpu_va(),
            },
            self.info().tiler_features,
        )?;
        let mappings = [&geometry, &fragment, &code, &heap, dst].map(Buffer::mapping);
        let mut patches = indirect::Jobs::prepare(self, plan, &mut image, mappings[0])?;
        let fast_path = !strict_audit() && external.is_none() && patches.is_none();
        if fast_path {
            let crc_key = depth.and_then(|z| {
                let d = plan.depth?;
                (crc_enabled()
                    && plan.order == StoreOrder::Rgba
                    && plan.mode == SampleMode::Single
                    && plan.output_offset == 0
                    && plan.mrt.is_none()
                    && dst.crc_eligible())
                .then_some((z.reservation_id(), d.depth.to_bits(), d.stencil))
            });
            let crc_binding = if let Some(depth_key) = crc_key {
                let head = plan.draws[0].triangle;
                let (bo, row_stride, read) =
                    dst.acquire_crc(self, head.size, head.stride, Some(depth_key))?;
                g31_bifrost::apply_crc(
                    &mut image.fragment[..plan.fragment_bytes()],
                    head.size,
                    g31_bifrost::Color::Rgba8(head.clear),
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
                dst.invalidate_crc();
                None
            };
            fragment.write(0, &image.fragment[..plan.fragment_bytes()])?;
            if !cache.code_hit() {
                code.write(0, &plan.code)?;
            }
            if let Some(lists) = plan.packed {
                let ranges = lists.upload_ranges()?;
                geometry.initialize_data(size, |dst_slice| {
                    cache.upload(dst_slice, image.draws.as_flattened(), lists, &ranges)
                })?;
            } else {
                geometry.write(0, image.draws.as_flattened())?;
            }
            let samples = SampleReads::acquire(&plan.sampled_planes)?;
            let claims = plan.queries.begin()?;
            let mut waits = Vec::new();
            let inputs = if plan.queries.buffers().len() != 0 {
                claims.dependencies(inputs, &mut waits)?;
                &waits
            } else {
                inputs
            };
            let markers = plan
                .packed
                .filter(|lists| lists.trace)
                .map(|lists| packed::trace::Markers::begin(self, lists, inputs))
                .transpose()?;
            let dependency = markers.as_ref().map(|t| [t.start.fence()]);
            let inputs = dependency.as_ref().map_or(inputs, |f| &f[..]);

            // Fast paired JS1 + JS0 path: when there are no external input
            // fences, timestamp markers, occlusion queries, MRT, or trace
            // scopes, submit JS1 -> JS0 under one BO lock pass and retire
            // both on a single JS0 sync_file completion.
            if markers.is_none()
                && inputs.is_empty()
                && plan.queries.buffers().len() == 0
                && plan.mrt.is_none()
                && self.1.trace.is_none()
            {
                let mut vt_handles = [geometry.handle(), code.handle(), heap.handle()];
                vt_handles.sort_unstable();
                let mut vt_len = 1usize;
                for idx in 1..3 {
                    if vt_handles[idx] != vt_handles[vt_len - 1] {
                        vt_handles[vt_len] = vt_handles[idx];
                        vt_len += 1;
                    }
                }
                let mut fs_buffers: Vec<Buffer> = Vec::with_capacity(7 + textures.len());
                fs_buffers.push(geometry.clone());
                fs_buffers.push(fragment.clone());
                fs_buffers.push(code.clone());
                fs_buffers.push(heap.clone());
                fs_buffers.push(dst.clone());
                if let Some(z) = depth {
                    fs_buffers.push(z.clone());
                }
                if let Some((crc_bo, _)) = &crc_binding {
                    fs_buffers.push(crc_bo.clone());
                }
                for &t in textures {
                    fs_buffers.push(t.clone());
                }
                fs_buffers.sort_unstable_by_key(Buffer::handle);
                fs_buffers.dedup_by_key(|b| b.handle());
                let mut fs_stack = [0u32; 16];
                let fs_vec;
                let fs_handles: &[u32] = if fs_buffers.len() <= fs_stack.len() {
                    for (slot, bo) in fs_stack.iter_mut().zip(&fs_buffers) {
                        *slot = bo.handle();
                    }
                    &fs_stack[..fs_buffers.len()]
                } else {
                    fs_vec = fs_buffers.iter().map(Buffer::handle).collect::<Vec<_>>();
                    &fs_vec
                };
                let finish = self.submit_graphics_pair(
                    geometry.gpu_va(),
                    &vt_handles[..vt_len],
                    fragment.gpu_va(),
                    fs_handles,
                    fs_buffers,
                    samples,
                    plan.fs_wait,
                )?;
                if let Some((_, depth_key)) = &crc_binding {
                    dst.mark_crc_submitted(Some(*depth_key), &finish);
                }
                let baked = if cache.has_fast()
                    && plan.draws.len() == 1
                    && plan.blends.is_empty()
                    && plan.textures[0].is_none()
                    && plan.secondary.is_empty()
                    && (plan.order == StoreOrder::Rgba || !strict_audit())
                    && plan.mode == SampleMode::Single
                    && let Some((shared, layout)) =
                        plan.packed.and_then(packed::Lists::single_indexed_layout)
                {
                    let draw = &plan.draws[0];
                    let mut vs_buf = [0u32; 64];
                    let mut fs_buf = [0u32; 64];
                    if let (Ok(vs_len), Ok(fs_len)) = (
                        draw.program.push_into(
                            ShaderStage::Vertex,
                            draw.triangle.size,
                            draw.uniforms,
                            &mut vs_buf,
                        ),
                        draw.program.push_into(
                            ShaderStage::Fragment,
                            draw.triangle.size,
                            draw.uniforms,
                            &mut fs_buf,
                        ),
                    ) {
                        let idvs = use_idvs(draw.program) && layout.idvs_aligned();
                        let rec = &image.draws[0];
                        Some(pool::BakedSnapshot {
                            key: pool::BakedKey {
                                program_id: draw.program.id(),
                                mesh_ptr: std::sync::Arc::as_ptr(shared) as *const u8 as usize,
                                mesh_len: shared.len(),
                                size: draw.triangle.size,
                                stride: draw.triangle.stride,
                                has_depth: plan.depth.is_some(),
                                fpk: self.1.forward_pixels,
                                idvs,
                                state: packed::fixed(plan.states[0]),
                            },
                            mesh_keep: std::sync::Arc::downgrade(shared),
                            clean_hdr0: rec[0..32].try_into().unwrap(),
                            clean_hdr1: rec[triangle::TILER_JOB..triangle::TILER_JOB + 32]
                                .try_into()
                                .unwrap(),
                            clean_ctx: rec[triangle::CONTEXT..triangle::CONTEXT + 256]
                                .try_into()
                                .unwrap(),
                            vs_push_words: vs_len,
                            fs_push_words: fs_len,
                            fragment_bytes: plan.fragment_bytes(),
                            geometry_min: size,
                            vt_handles,
                            vt_len,
                        })
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(snap) = baked {
                    cache.publish_baked(
                        geometry.clone(),
                        fragment.clone(),
                        code,
                        heap,
                        &finish,
                        snap,
                    );
                } else {
                    cache.publish(&geometry, &fragment, code, heap, &finish);
                }
                return Ok(super::Submitted {
                    geometry,
                    fragment,
                    finish,
                });
            }

            // JS1 (Vertex/Tiler): never include fragment-only textures so
            // Panfrost kernel implicit DMA_RESV_USAGE_WRITE fences on shared
            // textures do not serialize FBO1 JS1 behind FBO0 JS0.
            let mut vt_bos: Vec<&Buffer> = Vec::with_capacity(
                3 + plan.queries.buffers().len() + plan.mrt.map_or(0, |m| m.polygons.sources.len()),
            );
            vt_bos.push(&geometry);
            vt_bos.push(&code);
            vt_bos.push(&heap);
            vt_bos.extend(plan.queries.buffers());
            let mut vt_deps: Vec<&Fence> = Vec::new();
            let vt_inputs: &[&Fence] = if let Some(mrt) = plan.mrt
                && !mrt.polygons.sources.is_empty()
            {
                vt_bos.extend(mrt.polygons.buffers());
                vt_deps.extend_from_slice(inputs);
                vt_deps.extend(mrt.polygons.fences());
                &vt_deps
            } else {
                inputs
            };
            unique_bos(&mut vt_bos);
            let vt_maps: Vec<Mapping> = vt_bos.iter().map(|b| b.mapping()).collect();
            let vt = CheckedChain::from_mappings(self.id(), geometry.gpu_va(), false, &vt_maps)
                .map_err(io::Error::other)?;
            let ready =
                self.submit_inner(&vt, &vt_bos, vt_inputs, Stage::VertexTiler, ImageUse::None)?;

            // JS0 (Fragment): pins descriptors, fragment FBD, code, heap, target,
            // depth, optional CRC buffer, fragment textures, queries, and MRT.
            let mut fs_bos: Vec<&Buffer> = Vec::with_capacity(
                7 + textures.len()
                    + plan.queries.buffers().len()
                    + plan.mrt.map_or(0, |m| m.extra.len()),
            );
            fs_bos.push(&geometry);
            fs_bos.push(&fragment);
            fs_bos.push(&code);
            fs_bos.push(&heap);
            fs_bos.push(dst);
            if let Some(z) = depth {
                fs_bos.push(z);
            }
            if let Some((crc_bo, _)) = &crc_binding {
                fs_bos.push(crc_bo);
            }
            fs_bos.extend_from_slice(textures);
            fs_bos.extend(plan.queries.buffers());
            if let Some(mrt) = plan.mrt {
                fs_bos.extend_from_slice(&mrt.extra);
            }
            unique_bos(&mut fs_bos);
            let fs_maps: Vec<Mapping> = fs_bos.iter().map(|b| b.mapping()).collect();
            let fs = CheckedChain::from_mappings(self.id(), fragment.gpu_va(), false, &fs_maps)
                .map_err(io::Error::other)?;
            let split = markers
                .as_ref()
                .map(|_| self.write_timestamp(&[&ready]))
                .transpose()?;
            let mut fragment_inputs: Vec<&Fence> = Vec::with_capacity(3);
            fragment_inputs.push(&ready);
            if let Some(m) = split.as_ref() {
                fragment_inputs.push(m.fence());
            }
            if let Some(prev) = plan.fs_wait {
                fragment_inputs.push(prev);
            }
            let finish = self.submit_inner(
                &fs,
                &fs_bos,
                &fragment_inputs,
                Stage::Fragment,
                ImageUse::Fragment {
                    samples,
                    writer: None,
                },
            )?;
            if let Some((_, depth_key)) = &crc_binding {
                dst.mark_crc_submitted(Some(*depth_key), &finish);
            }
            claims.publish(&finish);
            if let (Some(trace), Some(middle)) = (markers, split) {
                trace.finish(self, &ready, middle, &finish)?;
            }
            cache.publish(&geometry, &fragment, code, heap, &finish);
            return Ok(super::Submitted {
                geometry,
                fragment,
                finish,
            });
        }
        dst.invalidate_crc();
        let graph = plan.graph(&image, mappings)?;
        let assembled = verify::dispatch(
            self.1.encoder.as_ref(),
            plan,
            external.is_some() || patches.is_some(),
            graph,
        );
        fragment.write(0, &image.fragment[..plan.fragment_bytes()])?;
        if !cache.code_hit() {
            code.write(0, &plan.code)?;
        }
        let mut all = Vec::new();
        all.try_reserve_exact(
            textures.len()
                + plan.queries.buffers().len()
                + 6
                + usize::from(patches.is_some())
                + plan
                    .mrt
                    .map_or(0, |m| m.extra.len() + m.polygons.sources.len()),
        )
        .map_err(io::Error::other)?;
        let bindings = [&code, &heap]
            .into_iter()
            .chain(textures.iter().copied())
            .chain(plan.queries.buffers());
        let samples = SampleReads::acquire(&plan.sampled_planes)?;
        // Serialize all counters through the previous JS0, including a
        // helper-led continuation. Keep the no-query path allocation free.
        let claims = plan.queries.begin()?;
        let mut waits = Vec::new();
        let inputs = if plan.queries.buffers().len() != 0 {
            claims.dependencies(inputs, &mut waits)?;
            &waits
        } else {
            inputs
        };
        let source = external.as_ref().and_then(|p| p.input);
        if let Some(src) = source
            && let Some(request) = src.indirect
        {
            if patches.is_some() || plan.mrt.is_some() || depth.is_some() {
                return Err(invalid("incompatible indirect draw pass"));
            }
            let writer = external
                .and_then(|e| e.writer)
                .ok_or(invalid("missing indirect target lease"))?;
            all.extend(std::iter::once(&geometry).chain(bindings));
            all.extend([src.buffer, &fragment, dst]);
            let BatchDispatch::Direct(assembled) = assembled else {
                return Err(invalid("indirect draw requires its original graph"));
            };
            let graphics = draw::Graphics::new(assembled, &all, samples, writer)?;
            let finish = request.submit(
                self,
                &geometry,
                src,
                dst,
                &mut image.draws,
                graphics,
                inputs,
            )?;
            claims.publish(&finish);
            return Ok(super::Submitted {
                geometry,
                fragment,
                finish,
            });
        }
        let proof = match assembled {
            BatchDispatch::Direct(ref graph) => verify::Proof::Direct(graph),
            BatchDispatch::Queued(ticket) => verify::Proof::Queued(ticket),
        };
        let [vt, fs] = proof.upload(|| {
            if let Some(lists) = plan.packed {
                let ranges = lists.upload_ranges()?;
                geometry.initialize_data(size, |dst| {
                    cache.upload(dst, image.draws.as_flattened(), lists, &ranges)
                })?;
            } else {
                geometry.write(0, image.draws.as_flattened())?;
            }
            Ok(())
        })?;
        all.extend(std::iter::once(&geometry).chain(bindings));
        let markers = plan
            .packed
            .filter(|lists| lists.trace)
            .map(|lists| packed::trace::Markers::begin(self, lists, inputs))
            .transpose()?;
        let dependency = markers.as_ref().map(|t| [t.start.fence()]);
        let inputs = dependency.as_ref().map_or(inputs, |f| &f[..]);
        let ready = if let Some(src) = source.map(|s| s.buffer) {
            let fixed = all.len();
            if !all.iter().any(|bo| bo.handle() == src.handle()) {
                all.push(src);
            }
            let pin = external.as_ref().and_then(|p| p.writer.clone());
            let usage = if src.shares_image(dst) {
                ImageUse::Geometry(pin.ok_or(invalid("missing suballocation writer"))?)
            } else {
                ImageUse::Vertex(src, pin)
            };
            let fence = self.submit_inner(&vt, &all, inputs, Stage::VertexTiler, usage)?;
            all.truncate(fixed);
            fence
        } else if let Some(mrt) = plan.mrt
            && !mrt.polygons.sources.is_empty()
        {
            // Each expanded BO and every producer fence must accompany
            // the consuming vertex work, even if a previous stream batch
            // already used other records from the same BO.
            let mut deps = Vec::new();
            deps.try_reserve_exact(
                inputs.len() + mrt.polygons.sources.len() + usize::from(patches.is_some()),
            )
            .map_err(io::Error::other)?;
            deps.extend_from_slice(inputs);
            deps.extend(mrt.polygons.fences());
            let fixed = all.len();
            all.extend(mrt.polygons.buffers());
            let prepared;
            if let Some(jobs) = patches.as_mut() {
                prepared = jobs.submit(self)?;
                all.push(&jobs.buffer);
                deps.push(&prepared);
            }
            let fence = self.submit_inner(&vt, &all, &deps, Stage::VertexTiler, ImageUse::None)?;
            all.truncate(fixed);
            fence
        } else {
            // If JS0 admission fails, any already accepted resolve geometry
            // must still retain its original source and destination leases.
            let pin = external
                .as_ref()
                .and_then(|p| p.writer.clone())
                .map_or(ImageUse::None, ImageUse::Geometry);
            self.submit_inner(&vt, &all, inputs, Stage::VertexTiler, pin)?
        };
        all.push(&fragment);
        if !all.iter().any(|bo| bo.handle() == dst.handle()) {
            all.push(dst);
        }
        if let Some(mrt) = plan.mrt {
            all.extend_from_slice(&mrt.extra);
        }
        all.extend(depth);
        let usage = ImageUse::Fragment {
            samples,
            writer: external.as_mut().map(|p| &mut p.writer),
        };
        let split = markers
            .as_ref()
            .map(|_| self.write_timestamp(&[&ready]))
            .transpose()?;
        let mut fragment_inputs: Vec<&Fence> = Vec::with_capacity(3);
        fragment_inputs.push(&ready);
        if let Some(m) = split.as_ref() {
            fragment_inputs.push(m.fence());
        }
        if let Some(prev) = plan.fs_wait {
            fragment_inputs.push(prev);
        }
        let finish = self.submit_inner(&fs, &all, &fragment_inputs, Stage::Fragment, usage)?;
        claims.publish(&finish);
        if let (Some(trace), Some(middle)) = (markers, split) {
            trace.finish(self, &ready, middle, &finish)?;
        }
        cache.publish(&geometry, &fragment, code, heap, &finish);
        Ok(super::Submitted {
            geometry,
            fragment,
            finish,
        })
    }

    /// Run the same two opaque draws in both orders. Return the number
    /// of shared pixel centers. An extra clear, overwritten push words or
    /// missing dependency must be visible in at least one of the images.
    pub fn probe_overlap(&self, timeout: std::time::Duration) -> io::Result<u32> {
        let vs = super::compile_shader(
            ShaderStage::Vertex,
            include_str!("../../../compiler/tests/shaders/flat.vert"),
        )
        .map_err(io::Error::other)?;
        let fs = super::compile_shader(
            ShaderStage::Fragment,
            include_str!("../../../compiler/tests/shaders/flat.frag"),
        )
        .map_err(io::Error::other)?;
        let program = super::link(&vs, &fs).map_err(io::Error::other)?;
        let red = BatchDraw {
            program: &program,
            triangle: super::INPUT,
            uniforms: &[0., 0., 2., 0., 0., 1.],
        };
        let green = BatchDraw {
            program: &program,
            uniforms: &[0., 0., 0., 2., 0., 1.],
            triangle: Triangle {
                points: [[0.75, -0.25], [-0.75, -0.25], [0.75, 0.75]],
                ..super::INPUT
            },
        };
        let start = std::time::Instant::now();
        let dst = self.allocate(64 * 64 * 4 + 64, MemoryKind::Data)?;
        let mut pixels = [0u8; 64 * 64 * 4 + 64];
        let mut shared = 0;
        for order in [StoreOrder::Rgba, StoreOrder::Bgra] {
            for reverse in [false, true] {
                let draws = if reverse { [green, red] } else { [red, green] };
                pixels.fill(0x73);
                dst.write(0, &pixels)?;
                let batch = self.submit_batch(&draws, &dst, &[], order, None)?;
                batch.finish.wait(timeout.saturating_sub(start.elapsed()))?;
                super::probe::completed(&batch.fragment)?;
                let mut headers = [0u8; 32];
                for i in 0..2 {
                    for job in [0, triangle::TILER_JOB] {
                        batch
                            .geometry
                            .read((i * GEOMETRY_BYTES + job) as u64, &mut headers)?;
                        if g31_bifrost::JobHeader::decode(&headers)
                            .map_err(io::Error::other)?
                            .exception_status
                            != 1
                        {
                            return Err(invalid("overlapping triangle job failed"));
                        }
                    }
                }
                dst.read(0, &mut pixels)?;
                if pixels[64 * 64 * 4..] != [0x73; 64] {
                    return Err(invalid("batch readback overrun"));
                }
                shared = check_overlap(&pixels[..64 * 64 * 4], reverse, order)?;
            }
        }
        Ok(shared)
    }
}

fn check_overlap(bytes: &[u8], reverse: bool, order: StoreOrder) -> io::Result<u32> {
    if bytes.len() != 64 * 64 * 4 {
        return Err(invalid("wrong overlap image size"));
    }
    let mut count = [0u32; 4];
    for (i, pixel) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let x = i % 64;
        let y = i / 64;
        // Integer half-pixel edge tests for the two non-axis edges.
        let red = x >= 8 && y >= 8 && 2 * (2 * x + 1) + 3 * (2 * y + 1) < 272;
        let green = x < 56 && y >= 24 && 2 * (111 - 2 * x) + 3 * (2 * y - 47) < 192;
        count[usize::from(red) + 2 * usize::from(green)] += 1;
        let mut expected = if red && (!green || reverse) {
            [255, 0, 0, 255]
        } else if green {
            [0, 255, 0, 255]
        } else {
            super::INPUT.clear
        };
        if order == StoreOrder::Bgra {
            expected.swap(0, 2);
        }
        if *pixel != expected {
            return Err(io::Error::other(format!(
                "ordered draw pixel ({x},{y}) got {pixel:?}, expected {expected:?}"
            )));
        }
    }
    if count != [2656, 672, 672, 96] {
        return Err(invalid("invalid reference areas"));
    }
    Ok(count[3])
}

#[cfg(test)]
mod tests {
    use super::*;
    mod blend;
    mod blocks;
    mod fpk;
    mod msaa;
    mod occlusion;
    mod outputs;
    mod pair;
    mod polygon;
    mod primitives;
    mod sampled_vulkan;
    mod texels;
    mod threaded;
    use crate::triangle::{INPUT, gradient, ptr};
    use g31_bifrost::JobHeader;
    const BASE: Addresses = Addresses {
        geometry: 0x02000000,
        fragment: 0x03000000,
        code: 0x04000000,
        heap: 0x05000000,
        target: 0x06000000,
    };

    #[test]
    fn four_input_records_preserve_private_data_and_exact_fetch_bounds() {
        use g31_compiler::graphics::{Stage, compile_shader, link};
        let vs = compile_shader(
            Stage::Vertex,
            include_str!("../../../compiler/tests/shaders/four.vert"),
        )
        .unwrap();
        let fs = compile_shader(
            Stage::Fragment,
            include_str!("../../../compiler/tests/shaders/four.frag"),
        )
        .unwrap();
        let p = link(&vs, &fs).unwrap();
        let args = vec![0.; p.uniform_words()];
        let batch = [BatchDraw {
            program: &p,
            uniforms: &args,
            triangle: INPUT,
        }; 2];
        let mut plan = Plan::new(&batch).unwrap();
        plan.states
            .iter_mut()
            .for_each(|s| s.position_z = Some([0., 0.5, 1.]));
        assert!(plan.encode(BASE, 0x809).is_err());
        let n = [[1., 2., 3., 1.], [4., 5., 6., 1.], [7., 8., 9., 1.]];
        let a = [[11., 12., 13., 14.]; 3];
        let b = [[21., 22., 23., 24.]; 3];
        let records = [[n, a, b], [n, b, a]];
        plan.extra = records.iter().map(Some).collect();
        let packet = plan.encode(BASE, 0x809).unwrap();
        let mut mappings = map();
        mappings[2].size = plan.code.len().max(4096).next_power_of_two() as u64;
        let (space, vt, fs) = plan.graph(&packet, mappings).unwrap();
        space.check(&vt).unwrap();
        space.check(&fs).unwrap();
        for (i, g) in packet.draws.iter().enumerate() {
            let base = BASE.geometry + (i * GEOMETRY_BYTES) as u64;
            assert_eq!(ptr(g, 768), (base + 2176) | 1);
            assert_eq!(ptr(g, 776), (192 << 32) | 64);
            assert_eq!((ptr(g, 456) >> 32) & 0xffff, 4);
            for j in 0..3 {
                let mut at = 2176 + 64 * j;
                let [x, y] = INPUT.points[j];
                for v in [
                    [x, y, 0.5 * j as f32, 1.],
                    n[j],
                    if i == 0 { a[j] } else { b[j] },
                    if i == 0 { b[j] } else { a[j] },
                ] {
                    for lane in v {
                        assert_eq!(&g[at..at + 4], &lane.to_le_bytes());
                        at += 4;
                    }
                }
            }
        }
        for at in [136, 144, 460, 768, 776, 780, 784, 2384, 2396, 2404, 2412] {
            let mut packet = plan.encode(BASE, 0x809).unwrap();
            packet.draws[1][at] ^= 1;
            assert!(
                plan.graph(&packet, mappings)
                    .and_then(|(space, a, b)| space
                        .check(&a)
                        .and_then(|_| space.check(&b))
                        .map(|_| ())
                        .map_err(io::Error::other))
                    .is_err(),
                "offset={at}"
            );
        }
    }

    fn map() -> [Mapping; 5] {
        let va = [
            BASE.geometry,
            BASE.fragment,
            BASE.code,
            BASE.heap,
            BASE.target,
        ];
        let sizes = [4096 * 2, 4096, 4096, 2 << 20, 64 * 64 * 4];
        std::array::from_fn(|i| Mapping {
            file: 1,
            handle: i as u32 + 1,
            generation: i as u64 + 1,
            gpu_va: va[i],
            size: sizes[i],
            reservation: i as u64 + 1,
            bda: false,
        })
    }

    #[test]
    fn sampled_views_share_one_transient_read_per_plane_but_attachment_loads_keep_their_owner() {
        use crate::{
            Sampler, SamplerParams,
            submit::faults,
            triangle::raster::{Plane, SampledImage, TextureSource},
        };
        use g31_bifrost::texture::Format;
        let device = faults::fixture();
        let source = Buffer::retirement_fixture(&device);
        let descriptor = Buffer::retirement_fixture_at(&device, 2);
        let tex = SampledImage {
            second: None,
            source: Some(source.clone()),
            buffer: descriptor.clone(),
            attachment_load: false,
            info: TextureInfo {
                source: TextureSource::Plane(Plane {
                    depth_pair: false,
                    mapping: source.mapping(),
                    offset: 0,
                    stride: 64,
                    format: Format::Rgba8,
                }),
                ..TextureInfo::probe(descriptor.mapping())
            },
        };
        let mut other = tex.clone();
        other.buffer = Buffer::retirement_fixture_at(&device, 3);
        other.info = tex.info.rebound(
            other.buffer.mapping(),
            Sampler::NEAREST,
            SamplerParams::default(),
        );
        tex.validate(&device).unwrap();
        other.validate(&device).unwrap();
        let program = super::super::sampled::program().unwrap();
        let draws = super::super::sampled::quad(&program);
        let mut plan = Plan::new(&draws).unwrap();
        plan.bind_texture(0, &tex).unwrap();
        plan.bind_texture(1, &other).unwrap();
        assert_eq!(plan.sampled_planes.len(), 1);
        // Neither a cached view nor a planned draw has submitted work.
        let writer = source.begin_image_write(None).unwrap();
        assert!(SampleReads::acquire(&plan.sampled_planes).is_err());
        let mut load = tex.clone();
        load.attachment_load = true;
        let mut snapshot = Plan::new(&draws).unwrap();
        snapshot.bind_texture(0, &load).unwrap();
        assert!(snapshot.sampled_planes.is_empty());
        drop(SampleReads::acquire(&snapshot.sampled_planes).unwrap());
        assert!(source.image_read().is_err());
        writer.complete();
        let reads = SampleReads::acquire(&plan.sampled_planes).unwrap();
        assert!(source.begin_image_write(None).is_err());
        descriptor.begin_image_write(None).unwrap().complete();
        drop(reads);
        source.begin_image_write(None).unwrap().complete();
        assert!(other.sampled_plane().unwrap().shares_image(&source));
    }

    #[test]
    fn both_orders_have_distinct_known_overlap_results() {
        for reverse in [false, true] {
            let mut image = [INPUT.clear; 4096];
            // Independent construction from the two right triangles'
            // normalized leg distances.
            for green in [reverse, !reverse] {
                for y in 0..64 {
                    for x in 0..64 {
                        let (u, v) = (x as f32 + 0.5, y as f32 + 0.5);
                        let (dx, dy) = if green {
                            (56. - u, v - 24.)
                        } else {
                            (u - 8., v - 8.)
                        };
                        if dx > 0. && dy > 0. && dx / 48. + dy / 32. < 1. {
                            image[y * 64 + x] = if green {
                                [0, 255, 0, 255]
                            } else {
                                [255, 0, 0, 255]
                            };
                        }
                    }
                }
            }
            assert_eq!(
                check_overlap(image.as_flattened(), reverse, StoreOrder::Rgba).unwrap(),
                96
            );
            assert!(check_overlap(image.as_flattened(), !reverse, StoreOrder::Rgba).is_err());
            assert!(check_overlap(image.as_flattened(), reverse, StoreOrder::Bgra).is_err());
            let mut bgra = image;
            for p in &mut bgra {
                p.swap(0, 2);
            }
            assert_eq!(
                check_overlap(bgra.as_flattened(), reverse, StoreOrder::Bgra).unwrap(),
                96
            );
            bgra[0].swap(0, 2);
            assert!(check_overlap(bgra.as_flattened(), reverse, StoreOrder::Bgra).is_err());
            image[9 * 64 + 9] = INPUT.clear;
            assert!(check_overlap(image.as_flattened(), reverse, StoreOrder::Rgba).is_err());
        }
    }

    #[test]
    fn clip_stream_coverage_is_validated_in_both_jobs() {
        use g31_compiler::graphics::{compile_shader, link_with_clip_distances};
        let vs = compile_shader(
            ShaderStage::Vertex,
            include_str!("../../../compiler/tests/shaders/clip.vert"),
        )
        .unwrap();
        let fs = compile_shader(
            ShaderStage::Fragment,
            include_str!("../../../compiler/tests/shaders/clip.frag"),
        )
        .unwrap();
        let program = link_with_clip_distances(&vs, &fs, 255).unwrap();
        let draws = [BatchDraw {
            program: &program,
            triangle: INPUT,
            uniforms: &[0., 0.],
        }];
        let plan = Plan::new(&draws).unwrap();
        let mut image = plan.encode(BASE, 0x809).unwrap();
        let valid = |image: &Packet| {
            plan.graph(image, map())
                .is_ok_and(|(s, v, f)| s.check(&v).is_ok() && s.check(&f).is_ok())
        };
        assert!(valid(&image));
        let g = &image.draws[0];
        assert_eq!(ptr(g, 456) >> 48, 4);
        assert_eq!(ptr(g, 520) >> 48, 3);
        assert_eq!(ptr(g, 528) as u32, 0x01e12200);
        assert_eq!(ptr(g, 544) as u32, 0x3718ffff);
        assert_eq!(ptr(g, 144), BASE.geometry + triangle::CLIP_BUFFERS as u64);
        for i in 0..3 {
            assert_eq!(
                ptr(g, triangle::CLIP_BUFFERS + 16 * (i + 1)),
                BASE.geometry + (triangle::VARYING_DATA + i * 64) as u64 + 1
            );
        }
        assert!(program.may_discard());
        for bit in 0..32 {
            let wrong = 0x01e1_2200u32 ^ (1 << bit);
            image.draws[0][528..532].copy_from_slice(&wrong.to_le_bytes());
            assert!(!valid(&image), "fragment properties bit {bit}");
        }
        image.draws[0][528..532].copy_from_slice(&0x2200u32.to_le_bytes());
        assert!(!valid(&image));
        image.draws[0][528..532].copy_from_slice(&0x01e1_2200u32.to_le_bytes());
        assert!(valid(&image));
        for at in [
            144, 400, 408, 462, 526, 848, 856, 864, 2128, 2136, 2144, 2152, 2160, 2168,
        ] {
            image.draws[0][at] ^= 64;
            assert!(!valid(&image), "attribute or address {at}");
            image.draws[0][at] ^= 64;
        }
    }

    #[test]
    fn shifted_attachment_tracks_the_suballocated_range_in_both_frame_formats() {
        let p = gradient().unwrap();
        let draws = [BatchDraw {
            triangle: INPUT,
            uniforms: &[1.; 6],
            program: &p,
        }];
        let mut plan = Plan::new(&draws).unwrap();
        plan.output_offset = 192;
        let mut maps = map();
        maps[4].size += 192;
        for depth in [false, true] {
            if depth {
                plan.depth = Some(DepthInfo {
                    mapping: Mapping {
                        handle: 6,
                        generation: 6,
                        reservation: 6,
                        size: 16384,
                        gpu_va: 0x07000000,
                        ..map()[0]
                    },
                    stride: 256,
                    depth: 1.,
                    stencil: 0,
                });
            }
            let mut image = plan.encode(BASE, 0x809).unwrap();
            let at = if depth { 288 } else { 224 };
            assert_eq!(ptr(&image.fragment, at), BASE.target + 192);
            let (space, vt, fs) = plan.graph(&image, maps).unwrap();
            assert!(space.check(&vt).is_ok() && space.check(&fs).is_ok());
            let mut short = maps;
            short[4].size -= 1;
            let (s, _, f) = plan.graph(&image, short).unwrap();
            assert!(s.check(&f).is_err());
            image.fragment[at] ^= 64;
            let (s, _, f) = plan.graph(&image, maps).unwrap();
            assert!(s.check(&f).is_err());
            image.fragment[at] ^= 64;
            image.fragment[at + 8] ^= 64;
            assert!(plan.graph(&image, maps).is_err());
        }
        plan.output_offset = 1;
        assert!(plan.encode(BASE, 0x809).is_err());
        plan.output_offset = u32::MAX - 63;
        assert!(plan.encode(BASE, 0x809).is_err());
    }

    #[test]
    fn trilinear_source_requires_coverage_through_the_last_texel() {
        let program = crate::triangle::sampled::program().unwrap();
        let draws = crate::triangle::sampled::quad(&program);
        let mut plan = Plan::new(&draws).unwrap();
        let mut source = TextureInfo::probe(Mapping {
            handle: 6,
            generation: 6,
            reservation: 6,
            size: 1280,
            gpu_va: 0x07000000,
            ..map()[0]
        });
        source.levels = 4;
        source.sampler.mip = Some(crate::Filter::Linear);
        plan.textures.fill(Some(source));
        let image = plan.encode(BASE, 0x809).unwrap();
        let (space, vt, fs) = plan.graph(&image, map()).unwrap();
        assert!(space.check(&vt).is_ok() && space.check(&fs).is_ok());
        source.mapping.size -= 1;
        plan.textures.fill(Some(source));
        assert!(plan.graph(&image, map()).is_err());
    }

    #[test]
    fn utiled_mips_and_rebound_descriptors_are_bound_to_both_graphs() {
        use crate::triangle::raster::TextureSource;
        let program = crate::triangle::sampled::program().unwrap();
        let draws = crate::triangle::sampled::quad(&program);
        let mut plan = Plan::new(&draws).unwrap();
        let base = Mapping {
            handle: 6,
            generation: 6,
            reservation: 6,
            size: 4416,
            gpu_va: 0x0700_0000,
            ..map()[0]
        };
        let mut image = TextureInfo::probe(base);
        image.levels = 4;
        image.source = TextureSource::UTiled(None);
        image.sampler.mip = Some(crate::Filter::Linear);
        let view = image.rebound(
            Mapping {
                handle: 7,
                generation: 7,
                reservation: 7,
                size: 4096,
                gpu_va: 0x0800_0000,
                ..map()[0]
            },
            image.sampler,
            crate::SamplerParams::default(),
        );
        plan.textures.copy_from_slice(&[Some(image), Some(view)]);
        let data = plan.encode(BASE, 0x809).unwrap();
        let (space, vt, fs) = plan.graph(&data, map()).unwrap();
        assert_eq!(space.check(&vt).unwrap().handles(), &[1, 3, 4, 6, 7]);
        assert_eq!(space.check(&fs).unwrap().handles(), &[1, 2, 3, 4, 5, 6, 7]);
        for storage in [
            Mapping { size: 4415, ..base },
            Mapping {
                generation: 99,
                ..base
            },
            Mapping { file: 2, ..base },
            map()[4],
        ] {
            plan.textures[1] = Some(TextureInfo {
                source: TextureSource::UTiled(Some(storage)),
                ..view
            });
            assert!(plan.graph(&data, map()).is_err());
        }
    }
    #[test]
    fn two_samplers_share_only_the_original_upload_across_both_job_slots() {
        use crate::{SamplerParams, Wrap, triangle::raster::TextureSource};
        let program = crate::triangle::sampled::program().unwrap();
        let draws = crate::triangle::sampled::quad(&program);
        let mut plan = Plan::new(&draws).unwrap();
        let binding = |handle: u32| Mapping {
            handle,
            generation: u64::from(handle),
            reservation: u64::from(handle),
            gpu_va: u64::from(handle + 1) << 24,
            size: 4096,
            ..map()[0]
        };
        let mut upload = TextureInfo::probe(binding(6));
        upload.levels = 4;
        let mut sampler = upload.sampler;
        sampler.mip = Some(crate::Filter::Linear);
        let old = upload.rebound(binding(7), sampler, SamplerParams::default());
        let first = old.rebound(
            binding(8),
            sampler,
            SamplerParams {
                bias: -1.5,
                ..Default::default()
            },
        );
        sampler.wrap[0] = Wrap::Border;
        let second = first.rebound(
            binding(9),
            sampler,
            SamplerParams {
                min_lod: 2.,
                ..Default::default()
            },
        );
        plan.textures.copy_from_slice(&[Some(first), Some(second)]);
        let image = plan.encode(BASE, 0x809).unwrap();
        let (space, vt, fs) = plan.graph(&image, map()).unwrap();
        assert_eq!(space.check(&vt).unwrap().handles(), &[1, 3, 4, 6, 8, 9]);
        assert_eq!(
            space.check(&fs).unwrap().handles(),
            &[1, 2, 3, 4, 5, 6, 8, 9]
        );
        for source in [
            map()[4],
            binding(9),
            Mapping {
                file: 2,
                ..binding(6)
            },
            Mapping {
                generation: 99,
                ..binding(6)
            },
            Mapping {
                size: 1279,
                ..binding(6)
            },
        ] {
            plan.textures[1] = Some(TextureInfo {
                source: TextureSource::Levels(source, crate::TextureFormat::Rgba8),
                ..second
            });
            assert!(plan.graph(&image, map()).is_err());
        }
    }

    #[test]
    fn depth_restore_checks_second_texture_header_and_shared_surface() {
        use crate::triangle::raster::Plane;
        let program = g31_compiler::graphics::depth_restore().unwrap();
        let draws = crate::triangle::sampled::quad(&program);
        let mut plan = Plan::new(&draws).unwrap();
        let mapping = |n: u32| Mapping {
            handle: n,
            generation: n as u64,
            reservation: n as u64,
            size: 16384,
            gpu_va: u64::from(n + 1) << 24,
            ..map()[0]
        };
        let texture = TextureInfo {
            mapping: mapping(6),
            size: [64; 2],
            levels: 1,
            clamped: false,
            srgb: false,
            sampler: crate::Sampler::NEAREST,
            params: crate::SamplerParams::default(),
            source: crate::triangle::raster::TextureSource::Plane(Plane {
                depth_pair: true,
                mapping: mapping(7),
                offset: 0,
                stride: 256,
                format: g31_bifrost::texture::Format::Rgba8,
            }),
        };
        let bytes = texture.descriptor().unwrap();
        assert_eq!(ptr(&bytes, 0) as u32, 0x2ec0_0022);
        assert_eq!(ptr(&bytes, 32) as u32, 0x1340_0022);
        assert_eq!(ptr(&bytes, 16), mapping(6).gpu_va + 96);
        assert_eq!(ptr(&bytes, 48), ptr(&bytes, 16));
        assert_eq!(ptr(&bytes, 96), mapping(7).gpu_va);
        plan.textures.fill(Some(texture));
        plan.states.fill(RasterState::depth_restore());
        assert!(plan.encode(BASE, 0x809).is_err());
        plan.depth = Some(DepthInfo {
            mapping: mapping(8),
            stride: 256,
            depth: 1.,
            stencil: 0,
        });
        let mut image = plan.encode(BASE, 0x809).unwrap();
        let (space, first, second) = plan.graph(&image, map()).unwrap();
        assert_eq!(space.check(&first).unwrap().handles(), &[1, 3, 4, 6, 7]);
        assert_eq!(
            space.check(&second).unwrap().handles(),
            &[1, 2, 3, 4, 5, 6, 7, 8]
        );
        for field in [352, 360, 520] {
            image.draws[0][field] ^= 32;
            assert!(
                !plan
                    .graph(&image, map())
                    .is_ok_and(|(s, a, b)| s.check(&a).is_ok() && s.check(&b).is_ok())
            );
            image.draws[0][field] ^= 32;
        }
        plan.depth.as_mut().unwrap().mapping = mapping(7);
        assert!(plan.graph(&image, map()).is_err());
    }

    #[test]
    fn direct_view_retains_separate_descriptor_and_plane_on_both_slots() {
        use crate::triangle::raster::Plane;
        let program = crate::triangle::sampled::program().unwrap();
        let draws = crate::triangle::sampled::quad(&program);
        let mut plan = Plan::new(&draws).unwrap();
        let table = Mapping {
            handle: 6,
            generation: 6,
            reservation: 6,
            size: 4096,
            gpu_va: 0x07000000,
            ..map()[0]
        };
        let pixels = Mapping {
            handle: 7,
            generation: 7,
            reservation: 7,
            size: 4096,
            gpu_va: 0x08000000,
            ..map()[0]
        };
        let mut info = TextureInfo::probe(table);
        info.source = crate::triangle::raster::TextureSource::Plane(Plane {
            depth_pair: false,
            mapping: pixels,
            offset: 128,
            stride: 128,
            format: g31_bifrost::texture::Format::Bgra8,
        });
        plan.textures.fill(Some(info));
        let image = plan.encode(BASE, 0x809).unwrap();
        let (s, vt, fs) = plan.graph(&image, map()).unwrap();
        assert_eq!(s.check(&vt).unwrap().handles(), &[1, 3, 4, 6, 7]);
        assert_eq!(s.check(&fs).unwrap().handles(), &[1, 2, 3, 4, 5, 6, 7]);
        for m in [
            map()[4],
            table,
            Mapping { file: 2, ..pixels },
            Mapping {
                size: 1151,
                ..pixels
            },
        ] {
            let mut bad = info;
            bad.source = crate::triangle::raster::TextureSource::Plane(Plane {
                mapping: m,
                ..info.plane().unwrap()
            });
            plan.textures[1] = Some(bad);
            assert!(plan.graph(&image, map()).is_err());
        }
    }

    #[test]
    fn mixed_pass_tracks_each_image_and_depth_plane_and_rejects_aliases() {
        let textured = crate::triangle::sampled::program().unwrap();
        let solid = gradient().unwrap();
        let tex = BatchDraw {
            program: &textured,
            uniforms: &[],
            triangle: INPUT,
        };
        let draws = [
            tex,
            BatchDraw {
                program: &solid,
                uniforms: &[1.; 6],
                triangle: INPUT,
            },
            tex,
        ];
        let mut plan = Plan::new(&draws).unwrap();
        let mapping = |id: u32| Mapping {
            handle: id,
            generation: id as u64,
            reservation: id as u64,
            size: 16384,
            gpu_va: u64::from(id + 1) << 24,
            ..map()[0]
        };
        plan.textures[0] = Some(TextureInfo::probe(mapping(6)));
        plan.textures[2] = Some(TextureInfo::probe(mapping(7)));
        plan.depth = Some(DepthInfo {
            mapping: mapping(8),
            stride: 256,
            depth: 1.,
            stencil: 22,
        });
        let mut packet = plan.encode(BASE, 0x809).unwrap();
        let (s, vt, fs) = plan.graph(&packet, map()).unwrap();
        assert_eq!(s.check(&vt).unwrap().handles(), &[1, 3, 4, 6, 7]);
        assert_eq!(s.check(&fs).unwrap().handles(), &[1, 2, 3, 4, 5, 6, 7, 8]);
        for (i, expected) in [mapping(6).gpu_va, 0, mapping(7).gpu_va]
            .into_iter()
            .enumerate()
        {
            assert_eq!(ptr(&packet.draws[i], 352), expected);
        }
        assert_eq!(ptr(&packet.fragment, 40), BASE.fragment + 67);
        assert_eq!(ptr(&packet.fragment, 80), BASE.fragment + 320);
        assert_eq!(ptr(&packet.fragment, 208), mapping(8).gpu_va);
        assert_eq!(ptr(&packet.fragment, 288), BASE.target);
        for offset in [40, 80, 208, 216, 288] {
            packet.fragment[offset] ^= 64;
            assert!(
                !plan
                    .graph(&packet, map())
                    .is_ok_and(|(s, _, f)| s.check(&f).is_ok())
            );
            packet.fragment[offset] ^= 64;
        }
        plan.textures[2] = Some(TextureInfo::probe(mapping(8)));
        assert!(plan.graph(&packet, map()).is_err());
        plan.depth.as_mut().unwrap().mapping.size -= 1;
        assert!(plan.encode(BASE, 0x809).is_err());
    }

    #[test]
    fn sampled_shader_requires_live_bound_texture_in_both_chains() {
        use crate::triangle::sampled;
        let program = sampled::program().unwrap();
        let draws = sampled::quad(&program);
        let mut plan = Plan::new(&draws).unwrap();
        let unbound = plan.encode(BASE, 0x809).unwrap();
        assert!(plan.graph(&unbound, map()).is_err());
        let texture = Mapping {
            handle: 6,
            generation: 6,
            reservation: 6,
            size: 4096,
            gpu_va: 0x7000000,
            ..map()[0]
        };
        plan.textures.fill(Some(TextureInfo::probe(texture)));
        let mut image = plan.encode(BASE, 0x809).unwrap();
        let (space, vt, fs) = plan.graph(&image, map()).unwrap();
        assert_eq!(space.check(&vt).unwrap().handles(), &[1, 3, 4, 6]);
        assert_eq!(space.check(&fs).unwrap().handles(), &[1, 2, 3, 4, 5, 6]);
        for i in 0..2 {
            for offset in [352, 360, 520] {
                image.draws[i][offset] ^= 32;
                assert!(
                    !plan
                        .graph(&image, map())
                        .is_ok_and(|(s, v, f)| s.check(&v).is_ok() && s.check(&f).is_ok())
                );
                image.draws[i][offset] ^= 32;
            }
        }
        plan.textures.fill(Some(TextureInfo::probe(Mapping {
            size: 831,
            ..texture
        })));
        assert!(plan.graph(&image, map()).is_err());
        plan.textures.fill(Some(TextureInfo::probe(map()[4])));
        assert!(plan.graph(&image, map()).is_err());
    }

    #[test]
    fn bgra_changes_only_writeback_for_both_clears_and_fragment_results() {
        let program = gradient().unwrap();
        let draws = [BatchDraw {
            program: &program,
            uniforms: &[1.; 6],
            triangle: INPUT,
        }];
        let mut plan = Plan::new(&draws).unwrap();
        let rgba = plan.encode(BASE, 0x809).unwrap();
        plan.order = StoreOrder::Bgra;
        let bgra = plan.encode(BASE, 0x809).unwrap();
        assert_eq!(rgba.draws, bgra.draws);
        for pass in [&rgba, &bgra] {
            assert_eq!(pass.fragment[240..244], INPUT.clear);
        }
        let write = |packet: &Packet, logical: [u8; 4]| {
            let swizzle = u16::from_le_bytes(packet.fragment[198..200].try_into().unwrap());
            std::array::from_fn::<_, 4, _>(|i| logical[usize::from((swizzle >> (3 * i)) & 7)])
        };
        assert_eq!(write(&rgba, INPUT.clear), [9, 19, 27, 255]);
        assert_eq!(write(&bgra, INPUT.clear), [27, 19, 9, 255]);
        assert_eq!(write(&rgba, [197, 81, 36, 107]), [197, 81, 36, 107]);
        assert_eq!(write(&bgra, [197, 81, 36, 107]), [36, 81, 197, 107]);
        let mut restored = bgra.fragment;
        restored[198..200].copy_from_slice(&rgba.fragment[198..200]);
        assert_eq!(restored, rgba.fragment);
    }

    #[test]
    fn share_code_not_uniforms_and_serialize_tilers() {
        let one = gradient().unwrap();
        let two = gradient().unwrap();
        let draw = BatchDraw {
            program: &one,
            uniforms: &[1.; 6],
            triangle: INPUT,
        };
        let draws = [
            draw,
            BatchDraw {
                uniforms: &[0.5; 6],
                ..draw
            },
            BatchDraw {
                program: &two,
                ..draw
            },
        ];
        let plan = Plan::new(&draws).unwrap();
        let image = plan.encode(BASE, 0x809).unwrap();
        assert_eq!(plan.code.len(), one.code().len() + two.code().len());
        let (s, vt, fs) = plan.graph(&image, map()).unwrap();
        assert_eq!(s.check(&vt).unwrap().handles(), &[1, 3, 4]);
        assert_eq!(s.check(&fs).unwrap().handles(), &[1, 2, 3, 4, 5]);
        assert_eq!(ptr(&image.fragment, 120), BASE.geometry + 1088);
        for (i, g) in image.draws.iter().enumerate() {
            let v = JobHeader::decode(g).unwrap();
            let t = JobHeader::decode(&g[192..]).unwrap();
            let offset = (i * GEOMETRY_BYTES) as u64;
            assert_eq!(v.next, BASE.geometry + offset + 192);
            assert_eq!(
                t.next,
                if i == 2 {
                    0
                } else {
                    BASE.geometry + offset + GEOMETRY_BYTES as u64
                }
            );
            assert_eq!([v.index, t.index], [2 * i as u16 + 1, 2 * i as u16 + 2]);
            assert_eq!(t.dependencies, [v.index, 2 * i as u16]);
            assert_eq!(ptr(g, 264), BASE.geometry + 1088);
            assert_eq!(ptr(g, 336), BASE.geometry + offset + 1024);
            assert_eq!(ptr(g, 368), BASE.geometry + offset + 1600);
            assert_eq!(
                ptr(g, 448),
                BASE.code + if i == 2 { one.code().len() as u64 } else { 0 }
            );
            assert_eq!(ptr(g, 1600) as u32, draws[i].uniforms[2].to_bits());
        }
    }

    #[test]
    fn compatibility_fetches_xyzw_and_reuses_the_xyz_descriptor_without_precorrection() {
        use g31_compiler::graphics::{Stage, compile_compat_vertex, compile_shader, link};
        let vs = compile_compat_vertex(include_str!("../../../compiler/tests/shaders/compat.vert"))
            .unwrap();
        let fs = compile_shader(
            Stage::Fragment,
            include_str!("../../../compiler/tests/shaders/compat.frag"),
        )
        .unwrap();
        let program = link(&vs, &fs).unwrap();
        assert_eq!(program.position_components(), 4);
        assert_eq!(program.uniform_words(), 20);
        let mut uniforms = [0.; 20];
        for i in [0, 5, 10, 15, 16, 19] {
            uniforms[i] = 1.;
        }
        let draws = [BatchDraw {
            program: &program,
            triangle: INPUT,
            uniforms: &uniforms,
        }; 2];
        let mut plan = Plan::new(&draws).unwrap();
        assert!(plan.encode(BASE, 0x809).is_err());
        let z = [-0.5, 1., 0.125];
        let w = [0.25, -1.5, 0.];
        plan.states[0].position_z = Some(z);
        plan.states[1].position_z = Some(z);
        plan.states[1].position_w = Some(w);
        let packet = plan.encode(BASE, 0x809).unwrap();
        let (space, vt, fs) = plan.graph(&packet, map()).unwrap();
        space.check(&vt).unwrap();
        space.check(&fs).unwrap();
        for (i, geometry) in packet.draws.iter().enumerate() {
            let base = BASE.geometry + (GEOMETRY_BYTES * i) as u64;
            assert_eq!(
                ptr(geometry, 768),
                (base + triangle::EXTENDED_VERTICES as u64) | 1
            );
            assert_eq!(ptr(geometry, 776), 48 << 32 | 16);
            for (j, [x, y]) in INPUT.points.into_iter().enumerate() {
                let at = triangle::EXTENDED_VERTICES + 16 * j;
                let got = std::array::from_fn(|k| {
                    let start = at + 4 * k;
                    f32::from_le_bytes(geometry[start..start + 4].try_into().unwrap())
                });
                assert_eq!(got, [x, y, z[j], if i == 0 { 1. } else { w[j] }]);
            }
        }
        let xyz = compile_shader(
            Stage::Vertex,
            include_str!("../../../compiler/tests/shaders/position3.vert"),
        )
        .unwrap();
        let tint = compile_shader(
            Stage::Fragment,
            include_str!("../../../compiler/tests/shaders/position3.frag"),
        )
        .unwrap();
        let xyz_program = link(&xyz, &tint).unwrap();
        assert!(vertex_bindings(&xyz_program, &plan.states[0]).is_ok());
        assert!(vertex_bindings(&xyz_program, &plan.states[1]).is_err());
        plan.states[1].position_w = Some([f32::NAN; 3]);
        assert!(vertex_bindings(&program, &plan.states[1]).is_err());
    }

    #[test]
    fn linked_color_and_uv_streams_are_isolated_between_adjacent_draws() {
        use g31_compiler::graphics::{compile_sampled_fragment, compile_uv_vertex, link};
        let vs = compile_uv_vertex(include_str!("../../../compiler/tests/shaders/colored.vert"))
            .unwrap();
        let fs =
            compile_sampled_fragment(include_str!("../../../compiler/tests/shaders/colored.frag"))
                .unwrap();
        let program = link(&vs, &fs).unwrap();
        assert_eq!(program.position_components(), 3);
        assert_eq!(program.color_attribute(), Some("vertexColor"));
        assert_eq!(program.interpolator_count(), 2);
        assert_eq!(program.uniform_words(), 20);
        // Decode (message, ADD opcode, wait mask) independently of the emitter.
        let messages = |code: &[u8]| {
            code.as_chunks::<16>()
                .0
                .iter()
                .filter_map(|clause| {
                    let kind = (clause[14] >> 6) | ((clause[15] & 7) << 2);
                    let op =
                        ((ptr(clause, 8) >> 2) & 0x1ffff) as u32 | (u32::from(clause[0] & 7) << 17);
                    let wait = (ptr(clause, 8) >> 43) as u8;
                    (kind != 0).then_some((kind, op, wait))
                })
                .collect::<Vec<_>>()
        };
        let (vs, fs) = program.code().split_at(program.fragment_entry());
        assert_eq!(
            messages(vs),
            [
                (2, 0x43848, 1),
                (2, 0xc0848, 1),
                (6, 0xc9e88, 1), // UV
                (2, 0x43888, 1),
                (2, 0xc0888, 1),
                (6, 0xc9e88, 1), // RGBA
                (2, 0x43808, 1),
                (2, 0xc0808, 1),
                (6, 0xc9e88, 0), // position
            ]
        );
        assert_eq!(
            messages(fs),
            [
                (1, 0x5030c, 1),
                (1, 0x50304, 1), // save color before UV
                (3, 0x58008, 1),
                (13, 0xc8f41, 0xc1),
                (9, 0xca960, 0),
            ]
        );

        let mut uniforms = [0.; 20];
        for i in [0, 5, 10, 15] {
            uniforms[i] = 1.;
        }
        uniforms[16..].copy_from_slice(&[0.75, 1., 0.25, 0.875]);
        let plain = gradient().unwrap();
        let mut draws = [BatchDraw {
            program: &program,
            triangle: INPUT,
            uniforms: &uniforms,
        }; 3];
        draws[0] = BatchDraw {
            program: &plain,
            triangle: INPUT,
            uniforms: &[1.; 6],
        };
        draws[2].triangle.points = [[0.25, -0.125], [0.5, 0.], [0.125, 0.5]];
        let mut plan = Plan::new(&draws).unwrap();
        let texture = TextureInfo::probe(Mapping {
            handle: 6,
            generation: 6,
            reservation: 6,
            size: 4096,
            gpu_va: 0x07000000,
            ..map()[0]
        });
        plan.textures[1..].fill(Some(texture));
        plan.states[1] = RasterState {
            position_z: Some([-1., 0., 1.]),
            uv: Some([[0., 0.], [1., 0.], [0., 1.]]),
            colors: Some([[1., 0., 0., 1.], [0., 1., 0., 1.], [0., 0., 1., 1.]]),
            ..Default::default()
        };
        plan.states[2] = RasterState {
            position_z: Some([0.25, 0.5, 0.75]),
            uv: Some([[-0.125, 1.], [1., 1.], [0., 0.]]),
            colors: Some([[0.5, 0., 0., 0.25]; 3]),
            ..Default::default()
        };
        let mut packet = plan.encode(BASE, 0x809).unwrap();
        let mut maps = map();
        maps[2].size = 16384;
        let (space, first, second) = plan.graph(&packet, maps).unwrap();
        assert_eq!(space.check(&first).unwrap().handles(), &[1, 3, 4, 6]);
        assert_eq!(space.check(&second).unwrap().handles(), &[1, 2, 3, 4, 5, 6]);
        assert_eq!(ptr(&packet.draws[0], 768), BASE.geometry + 961);
        assert_eq!(ptr(&packet.draws[1], 448), ptr(&packet.draws[2], 448));
        for i in [1, 2] {
            let g = &packet.draws[i];
            let base = BASE.geometry + (i * GEOMETRY_BYTES) as u64;
            let tiler = JobHeader::decode(&g[192..]).unwrap();
            assert_eq!(tiler.dependencies, [2 * i as u16 + 1, 2 * i as u16]);
            assert_eq!(ptr(g, 768), base + 2241);
            assert_eq!(ptr(g, 136), base + 2384);
            assert_eq!(ptr(g, 1872), base + 1921);
            assert_eq!(ptr(g, 1888), base + 1985);
            assert_eq!(ptr(g, 456) >> 32, 0x30003);
            assert_eq!(ptr(g, 520), 0x0002_0000_0001_0001);
            assert_eq!(ptr(g, 528) as u32, 0x2a00);
            for (j, [x, y]) in draws[i].triangle.points.into_iter().enumerate() {
                let state = plan.states[i];
                let [u, v] = state.uv.unwrap()[j];
                let [r, g0, b, a] = state.colors.unwrap()[j];
                let values = [
                    x,
                    y,
                    state.position_z.unwrap()[j],
                    1.,
                    u,
                    v,
                    0.,
                    1.,
                    r,
                    g0,
                    b,
                    a,
                ];
                for (lane, expected) in values.into_iter().enumerate() {
                    let offset = 2240 + 48 * j + lane * 4;
                    assert_eq!(&g[offset..offset + 4], &expected.to_le_bytes());
                }
            }
        }
        for off in [
            128, 136, 144, 400, 408, 460, 462, 526, 768, 776, 780, 784, 856, 1888, 1896, 1904,
            2384, 2388, 2392, 2396, 2400, 2404,
        ] {
            packet.draws[2][off] ^= 64;
            assert!(
                !plan
                    .graph(&packet, maps)
                    .is_ok_and(|(s, v, f)| s.check(&v).is_ok() && s.check(&f).is_ok()),
                "draw 2 offset {off}"
            );
            packet.draws[2][off] ^= 64;
        }
        // Only JS1 reads the vertex input table. Truncating its final
        // descriptor must fail preflight even when all prior vertices fit.
        maps[0].size = (GEOMETRY_BYTES * 2 + 2407) as u64;
        let (s, v, f) = plan.graph(&packet, maps).unwrap();
        assert!(s.check(&v).is_err());
        assert!(s.check(&f).is_ok());
        let original = plan.states[2];
        for bad in [
            RasterState {
                colors: None,
                ..original
            },
            RasterState {
                uv: None,
                ..original
            },
            RasterState {
                position_z: None,
                ..original
            },
        ] {
            plan.states[2] = bad;
            assert!(plan.encode(BASE, 0x809).is_err());
        }
    }

    fn plain_vulkan_program() -> Program {
        use g31_compiler::graphics::link_spirv;
        let words = |bytes: &[u8]| {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect::<Vec<_>>()
        };
        let vs = words(include_bytes!(
            "../../../compiler/tests/shaders/vulkan-named.vert.spv"
        ));
        let fs = words(include_bytes!(
            "../../../compiler/tests/shaders/vulkan-named.frag.spv"
        ));
        link_spirv(&vs, "draw", &fs, "paint").unwrap()
    }

    #[test]
    fn plain_vertex_and_color_suballocations_share_one_handle_in_each_chain() {
        let program = plain_vulkan_program();
        let copy = crate::triangle::sampled::program().unwrap();
        let mut maps = map();
        maps[0].size = 65536;
        maps[2].size = 16384;
        maps[4].size = 128 << 10;
        let dst = maps[4];
        let snapshot = TextureInfo::probe(Mapping {
            handle: 6,
            generation: 6,
            reservation: 6,
            gpu_va: 0x07000000,
            ..maps[0]
        });
        for mode in [SampleMode::Single, SampleMode::Layered4] {
            let layers = mode.color_planes() as usize;
            let span = 4096..4096 + 16384 * layers as u64;
            for keep in [false, true] {
                let mut draws = Vec::new();
                if keep {
                    for _ in 0..layers {
                        draws.extend(crate::triangle::sampled::quad(&copy));
                    }
                }
                let first = draws.len();
                draws.push(BatchDraw {
                    triangle: INPUT,
                    program: &program,
                    uniforms: &[],
                });
                let mut plan = Plan::new(&draws).unwrap();
                plan.suballocated = true;
                plan.output_offset = span.start as u32;
                plan.mode = mode;
                plan.states[first].first_provoking = true;
                for i in 0..first {
                    plan.textures[i] = Some(snapshot);
                    plan.states[i].sample_mask = 1 << (i / 2);
                }
                for stride in [0, 4, 8] {
                    let len = 2 * u64::from(stride) + 8;
                    for start in [span.start - len, span.end] {
                        plan.stream = Some(
                            Stream::checked(
                                dst,
                                dst,
                                start,
                                stride,
                                3,
                                keep,
                                mode,
                                Some(span.clone()),
                            )
                            .unwrap(),
                        );
                        let packet = plan.encode(BASE, 0x809).unwrap();
                        let (space, vt, fs) = plan.graph(&packet, maps).unwrap();
                        let (vt, fs) = (space.check(&vt).unwrap(), space.check(&fs).unwrap());
                        assert_eq!(
                            vt.handles(),
                            if keep {
                                &[1, 3, 4, 5, 6][..]
                            } else {
                                &[1, 3, 4, 5]
                            }
                        );
                        assert_eq!(
                            fs.handles(),
                            if keep {
                                &[1, 2, 3, 4, 5, 6][..]
                            } else {
                                &[1, 2, 3, 4, 5]
                            }
                        );
                        let vertex = &packet.draws[first];
                        assert_eq!(
                            (ptr(vertex, 768) & !63) + (ptr(vertex, 832) >> 32),
                            BASE.target + start
                        );
                        assert_eq!(ptr(&packet.fragment, 224), BASE.target + span.start);
                        plan.suballocated = false;
                        assert!(plan.graph(&packet, maps).is_err());
                        plan.suballocated = true;
                        // Even a stale admission range cannot override
                        // the final FBD's real writeback computed by JS0.
                        plan.stream = Some(
                            Stream::checked(
                                dst,
                                dst,
                                span.end - 4,
                                stride,
                                3,
                                keep,
                                mode,
                                Some(0..64),
                            )
                            .unwrap(),
                        );
                        let overlap = plan.encode(BASE, 0x809).unwrap();
                        assert!(plan.graph(&overlap, maps).is_err());
                    }
                }
            }
        }
    }

    #[test]
    fn spirv_fetches_from_external_bo_only_on_js1() {
        let p = plain_vulkan_program();
        let copy = crate::triangle::sampled::program().unwrap();
        let mut maps = map();
        maps[0].size = 16384;
        maps[2].size = 16384;
        maps[4].size += 128;
        let source = Mapping {
            handle: 6,
            gpu_va: 0x07000000,
            generation: 6,
            reservation: 6,
            size: 168,
            ..maps[0]
        };
        let texture = TextureInfo::probe(Mapping {
            handle: 7,
            gpu_va: 0x08000000,
            generation: 7,
            reservation: 7,
            ..maps[0]
        });
        for keep in [true, false] {
            let mut draws = vec![];
            if keep {
                draws.extend(crate::triangle::sampled::quad(&copy));
            }
            let first = draws.len();
            draws.extend(
                [BatchDraw {
                    triangle: INPUT,
                    program: &p,
                    uniforms: &[],
                }; 2],
            );
            let mut plan = Plan::new(&draws).unwrap();
            plan.order = StoreOrder::Bgra;
            plan.output_offset = 128;
            plan.textures[..first].fill(Some(texture));
            for state in &mut plan.states[first..] {
                state.first_provoking = true;
            }
            plan.stream = Some(Stream::new(source, maps[4], 60, 20, 6, keep).unwrap());
            let mut packet = plan.encode(BASE, 0x809).unwrap();
            let (s, js1, js0) = plan.graph(&packet, maps).unwrap();
            let vt = s.check(&js1).unwrap();
            let frag = s.check(&js0).unwrap();
            assert_eq!(
                vt.handles(),
                if keep {
                    &[1, 3, 4, 6, 7][..]
                } else {
                    &[1, 3, 4, 6]
                }
            );
            assert_eq!(
                frag.handles(),
                if keep {
                    &[1, 2, 3, 4, 5, 7][..]
                } else {
                    &[1, 2, 3, 4, 5]
                }
            );
            assert_eq!(ptr(&packet.fragment, 224), BASE.target + 128);
            for (i, prefix) in packet.draws.iter().take(first).enumerate() {
                assert_eq!(
                    ptr(prefix, 768),
                    BASE.geometry + (i * GEOMETRY_BYTES + 961) as u64
                );
            }
            for (k, (base, skip, size)) in [(0x07000001, 60, 108), (0x07000041, 56, 104)]
                .into_iter()
                .enumerate()
            {
                let g = &packet.draws[first + k];
                assert_eq!(ptr(g, 232) & 0xffff, 0x8008);
                assert_eq!(ptr(g, 768), base);
                assert_eq!(ptr(g, 776), size << 32 | 20);
                assert_eq!(ptr(g, 832), skip << 32 | 0x2bc04200);
                assert_eq!(ptr(g, 456) >> 32, 0x20001);
                assert!(g[960..1008].iter().all(|&v| v == 0));
                let tiler = JobHeader::decode(&g[192..]).unwrap();
                let v = (first + k) as u16 * 2;
                assert_eq!(tiler.dependencies, [v + 1, v]);
            }
            for at in [136, 460, 768, 776, 780, 784, 799, 832, 836] {
                packet.draws[first + 1][at] ^= 64;
                assert!(
                    !plan
                        .graph(&packet, maps)
                        .is_ok_and(|(s, v, f)| s.check(&v).is_ok() && s.check(&f).is_ok()),
                    "field {at}"
                );
                packet.draws[first + 1][at] ^= 64;
            }
            for primitive in [crate::Primitive::Lines, crate::Primitive::Points] {
                plan.states[first].primitive = primitive;
                assert!(plan.encode(BASE, 0x809).is_err());
            }
            plan.states[first].primitive = crate::Primitive::Triangles;
            plan.stream = Some(Stream::new(source, maps[4], 60, 20, 3, keep).unwrap());
            assert!(plan.encode(BASE, 0x809).is_err());
        }
    }

    #[test]
    fn full_batch_reaches_the_last_aligned_record() {
        let program = gradient().unwrap();
        let draws = vec![
            BatchDraw {
                triangle: INPUT,
                program: &program,
                uniforms: &[1.; 6],
            };
            input::MAX_BATCH_DRAWS
        ];
        let plan = Plan::new(&draws).unwrap();
        let packet = plan.encode(BASE, 0x809).unwrap();
        let mut mappings = map();
        let size = (draws.len() * GEOMETRY_BYTES) as u64;
        assert_eq!(size, 608 * 4096);
        mappings[0].size = size;
        let (space, vt, fs) = plan.graph(&packet, mappings).unwrap();
        space.check(&vt).unwrap();
        space.check(&fs).unwrap();
        let last = packet.draws.last().unwrap();
        let last_base = BASE.geometry + size - GEOMETRY_BYTES as u64;
        assert!(last_base.is_multiple_of(64));
        assert_eq!(ptr(last, 24), last_base + 192);
        assert_eq!(ptr(last, 216), 0);
        assert_eq!(ptr(last, 264), BASE.geometry + 1088);
        let tiler = JobHeader::decode(&last[192..]).unwrap();
        assert_eq!(tiler.index, 2048);
        assert_eq!(tiler.dependencies, [2047, 2046]);
    }

    #[test]
    fn packed_attribute_table_and_position_bounds_are_validated() {
        let program = gradient().unwrap();
        let draws = [BatchDraw {
            program: &program,
            triangle: INPUT,
            uniforms: &[1.; 6],
        }];
        let mut plan = Plan::new(&draws).unwrap();
        let mut packet = plan.encode(BASE, 0x809).unwrap();
        let valid = |plan: &Plan<'_>, image: &Packet| {
            plan.graph(image, map())
                .is_ok_and(|(s, v, f)| s.check(&v).is_ok() && s.check(&f).is_ok())
        };
        for at in [
            128, 136, 460, 768, 776, 780, 784, 799, 832, 836, 840, 844, 1864, 1868, 1888,
        ] {
            packet.draws[0][at] ^= 64;
            assert!(
                !valid(&plan, &packet),
                "invalid attribute or position at {at}"
            );
            packet.draws[0][at] ^= 64;
        }
        assert!(valid(&plan, &packet));
        plan.states[0].position_z = Some([1.; 3]);
        assert!(plan.encode(BASE, 0x809).is_err());
        plan.states[0].position_z = None;
        plan.states[0].colors = Some([[1.; 4]; 3]);
        assert!(plan.encode(BASE, 0x809).is_err());
    }

    #[test]
    fn missing_edges_and_aliases_fail_preflight() {
        let p = gradient().unwrap();
        let draws = [BatchDraw {
            program: &p,
            uniforms: &[1.; 6],
            triangle: INPUT,
        }; 2];
        let plan = Plan::new(&draws).unwrap();
        let mut image = plan.encode(BASE, 0x809).unwrap();
        let valid = |image: &Packet, ms| {
            plan.graph(image, ms)
                .is_ok_and(|(s, v, f)| s.check(&v).is_ok() && s.check(&f).is_ok())
        };
        for (i, offset) in [
            (0, 216),
            (1, 212),
            (1, 214),
            (1, 216),
            (1, 264),
            (1, 336),
            (1, 368),
            (1, 512),
            (1, 1872),
        ] {
            image.draws[i][offset] ^= 64;
            assert!(!valid(&image, map()), "record {i} at {offset}");
            image.draws[i][offset] ^= 64;
        }
        for (i, size) in [(0, 2048), (2, 256), (3, 1048576), (4, 1024)] {
            let mut ms = map();
            ms[i].size = size;
            assert!(!valid(&image, ms));
        }
        assert!(valid(&image, map()));
    }

    #[test]
    fn reject_incompatible_pass_state() {
        let p = gradient().unwrap();
        let first = BatchDraw {
            program: &p,
            uniforms: &[1.; 6],
            triangle: INPUT,
        };
        assert!(Plan::new(&[]).is_err());
        assert!(Plan::new(&vec![first; input::MAX_BATCH_DRAWS + 1]).is_err());
        for t in [
            Triangle {
                clear: [0; 4],
                ..INPUT
            },
            Triangle {
                size: [32, 32],
                ..INPUT
            },
            Triangle {
                stride: 320,
                ..INPUT
            },
            Triangle {
                points: [[f32::NAN; 2]; 3],
                ..INPUT
            },
        ] {
            assert!(
                Plan::new(&[
                    first,
                    BatchDraw {
                        triangle: t,
                        ..first
                    }
                ])
                .is_err()
            );
        }
        assert!(
            Plan::new(&[
                first,
                BatchDraw {
                    uniforms: &[1.; 5],
                    ..first
                }
            ])
            .is_err()
        );
    }

    #[test]
    fn shared_tiler_rejects_every_modified_context_word_and_forged_heap_length() {
        let p = gradient().unwrap();
        let draws = [BatchDraw {
            program: &p,
            uniforms: &[1.; 6],
            triangle: INPUT,
        }; 2];
        let plan = Plan::new(&draws).unwrap();
        let mut image = plan.encode(BASE, 0x209).unwrap();
        let valid = |packet: &Packet, maps: [Mapping; 5]| {
            plan.graph(packet, maps).is_ok_and(|(space, js1, js0)| {
                space.check(&js1).is_ok() && space.check(&js0).is_ok()
            })
        };
        assert!(valid(&image, map()));
        for i in (triangle::CONTEXT..triangle::VS_PUSH).step_by(4) {
            image.draws[0][i] ^= 1;
            assert!(!valid(&image, map()), "byte {i}");
            image.draws[0][i] ^= 1;
        }
        let mut fake = map();
        fake[3].size += u64::from(HEAP_BYTES);
        assert!(!valid(&image, fake));
        // A consistent but larger length and top are still not authorized.
        image.draws[0][1284..1288].copy_from_slice(&(2 * HEAP_BYTES).to_le_bytes());
        image.draws[0][1304..1312].copy_from_slice(&(BASE.heap + fake[3].size).to_le_bytes());
        assert!(!valid(&image, fake));
    }
}
