//! Several immutable program and uniform snapshots share one render pass.
//! All allocation, validation and relocation finishes before the first ioctl
//! that can execute work. Only tilers serialize on the shared polygon list.
pub(super) mod blends;
mod checksums;
mod direct;
pub use direct::{
    Call, Calls, Captured, Dispatch, DrawTarget, DrawTargets, PassClear, PassWaits, ReadBuffer,
    RoutedDraw,
};
mod draw;
pub use draw::IndirectBatch;
mod fast_pass;
pub(super) mod forward;
mod host;
pub use host::HostBatch;
mod indirect;
pub(super) mod packed;
pub use fast_pass::PreparedFastSubmit;
pub use packed::{
    Corners, DirectBuf, DrawPlace, DrawState, GeneralMesh, IndexType, IndexedMesh, Integers,
    ListDraw, ListSubmitOpts, MAX_ATTRIBUTES, MAX_DIRECT_BUFFERS, MAX_MESH_PASS_TRIANGLES,
    MAX_PACKED_DRAWS, MAX_PACKED_PASS_TRIANGLES, MAX_PACKED_TRIANGLES, MeshPart, PartIndices,
    PreparedLists, RawAttrFmt, RawAttrSpec, RawBuf, RawMesh, SharedBuf, TriangleArrays,
    clear_quad_program, color_preload_program, decode_raw_attr_bits, depth_only_restore_program,
    depth_restore_program, f16_to_f32, is_packable_draw, is_packable_draw_state,
    is_packable_program,
};
mod pool;
pub(crate) use pool::retire_heap;
pub use pool::{BatchPool, MeshFrame, PackedClearOp};
mod tiles;
mod tls;
pub(super) use tiles::OpaqueBands;
mod store;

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
use checksums::{Checksums, drop_checksums};
use g31_execution::{AddressSpace, BatchDispatch, Chain, CheckedChain};
use std::io;
use triangle::{SampleMode, StoreOrder};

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

#[cfg(test)]
thread_local! {
    static AS_RELEASED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Run `test` with the branches that a release build takes.
#[cfg(test)]
pub(crate) fn as_released<T>(test: impl FnOnce() -> T) -> T {
    let before = AS_RELEASED.replace(true);
    let result = test();
    AS_RELEASED.set(before);
    result
}

#[inline(always)]
pub(crate) fn strict_audit() -> bool {
    #[cfg(test)]
    if AS_RELEASED.get() {
        return false;
    }
    if cfg!(any(test, debug_assertions)) {
        return true;
    }
    static STRICT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match STRICT.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_strict_audit(&STRICT),
    }
}

pub(super) fn use_idvs(program: &Program, cull: bool) -> bool {
    // Without face culling, nearly all on-screen vertices survive into the
    // varying shader; non-IDVS overlaps vertex job i+1 with tiler job i and
    // avoids split-shader transform/dispatch overhead (both small and heavy VS).
    if !cull || program.fragment_config().tls_per_thread != 0 {
        return false;
    }
    let Some((pos, _)) = program.idvs_entries() else {
        return false;
    };
    let unified = program.fragment_entry();
    // Prefer split IDVS only when position+varying shaders do not duplicate
    // heavy transform/trig work beyond the unified VS.
    let split = program.code().len().saturating_sub(pos);
    split <= unified.saturating_mul(2).saturating_add(256)
}

pub(super) fn crc_enabled() -> bool {
    !strict_audit()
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
    tls: Option<tls::Layout>,
    forward: forward::Policy,
    packed: Option<&'a packed::Lists<'a>>,
    fs_waits: &'a [&'a Fence],
    fs_wait_fn: Option<&'a (dyn Fn() -> io::Result<Vec<Fence>> + 'a)>,
    owned_writes: &'a [crate::ImageWrite],
    deferred_owned: Option<&'a std::sync::Mutex<Vec<crate::ImageWrite>>>,
    queries: super::occlusion::Batch<'a>,
    draws: &'a [BatchDraw<'a>],
    code: Vec<u8>,
    code_programs: Vec<&'a Program>,
    code_blends: Vec<std::sync::Arc<[u8]>>,
    code_bytes: usize,
    code_ids: Vec<u64>,
    blends: blends::Library,
    offsets: Vec<u64>,
    output_bytes: u64,
    output_offset: u32,
    order: StoreOrder,
    mode: SampleMode,
    textures: Vec<Option<TextureInfo>>,
    // Empty for one-sampler programs; only a two-sampler draw pays for this.
    secondary: Vec<Option<&'a TextureInfo>>,
    /// For general programs with 1..=4 samplers, all texture views in sampler order.
    multi_textures: Vec<
        Option<(
            [TextureInfo; g31_bifrost::texture::pair::MAX_MULTI_SAMPLERS],
            u8,
        )>,
    >,
    texture_features: [u64; 4],
    suballocated: bool,
    sampled_planes: Vec<&'a Buffer>,
    states: Vec<RasterState>,
    extra: Vec<Option<g31_bifrost::triangle::ExtraAttributes<'a>>>,
    color_layout: crate::StorageLayout,
    target_formats: [crate::TargetFormat; 8],
    depth: Option<DepthInfo>,
    store_zs: bool,
    allow_crc: bool,
    tile_bounds: Option<[u32; 4]>,
    stream: Option<Stream>,
    mrt: Option<&'a mrt::Batch<'a>>,
}

std::thread_local! {
    static SCRATCH_DRAWS: std::cell::RefCell<Vec<[u8; GEOMETRY_BYTES]>> =
        const { std::cell::RefCell::new(Vec::new()) };
    static SCRATCH_AUX: std::cell::RefCell<Vec<u8>> =
        const { std::cell::RefCell::new(Vec::new()) };
    static SCRATCH_TPL: std::cell::RefCell<Vec<[u8; GEOMETRY_BYTES]>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

struct Packet {
    tiler_features: u64,
    draws: Vec<[u8; GEOMETRY_BYTES]>,
    fragment: [u8; g31_bifrost::MAX_CLEAR_BYTES],
    aux_base: usize,
    aux: Vec<u8>,
    multi_table_offs: Vec<Option<u64>>,
    ubuf_offs: Vec<Option<u64>>,
    indirect: Option<indirect::Relocations>,
}

impl Drop for Packet {
    fn drop(&mut self) {
        if self.draws.capacity() > 0 && self.draws.capacity() <= 256 {
            let mut d = std::mem::take(&mut self.draws);
            d.clear();
            let _ = SCRATCH_DRAWS.try_with(|cell| {
                if let Ok(mut slot) = cell.try_borrow_mut()
                    && slot.capacity() < d.capacity()
                {
                    *slot = d;
                }
            });
        }
        if self.aux.capacity() > 0 && self.aux.capacity() <= (256 << 10) {
            let mut a = std::mem::take(&mut self.aux);
            a.clear();
            let _ = SCRATCH_AUX.try_with(|cell| {
                if let Ok(mut slot) = cell.try_borrow_mut()
                    && slot.capacity() < a.capacity()
                {
                    *slot = a;
                }
            });
        }
    }
}

// interface::validate verifies the sampler mask against the final
// instructions. A buffer fetch has no implicit derivatives. D24S8
// restore does contain an implicit 2D sample for its stencil byte.
pub(super) fn quad_helpers(p: &Program) -> bool {
    (p.needs_sampled_image() && !p.buffer_sampler()) || p.uses_quad_helpers()
}

/// A draw as the encoder may see it. A general shader gets its first input
/// from `bind_general_inputs` afterwards, and that can hold any bits.
fn template(item: &BatchDraw<'_>, mut state: RasterState) -> (Triangle, RasterState) {
    let mut triangle = item.triangle;
    if item.program.is_general() {
        let lanes = triangle.points.iter_mut().flatten();
        let lanes = lanes.chain(state.position_z.iter_mut().flatten());
        for lane in lanes.chain(state.position_w.iter_mut().flatten()) {
            if !lane.is_finite() {
                *lane = 0.0;
            }
        }
    }
    (triangle, state)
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
    if program.samples_in_vertices() {
        return Err(invalid("textures for vertices need whole draws"));
    }
    if state.programmable_point_size
        && (!program.writes_point_size() || state.primitive != crate::Primitive::Points)
    {
        return Err(invalid(
            "programmable size requires a point with a size export",
        ));
    }
    if program.is_general() {
        state.validate_vertex_lanes()
    } else {
        state.validate_vertex_inputs()
    }
    .map_err(io::Error::other)?;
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
    if program.is_general() {
        let pos_ok = match program.position_components() {
            1 | 2 => state.position_z.is_none() && state.position_w.is_none(),
            3 => state.position_z.is_some() && state.position_w.is_none(),
            4 => state.position_z.is_some(),
            _ => false,
        };
        if !pos_ok || program.polygon_input() || program.clip_distance_mask() != 0 {
            return Err(invalid("general vertex bindings and shader do not match"));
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
        if src.view_count() == 1 {
            if let Some(plane) = src.sampled_plane()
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
            self.textures[index] = Some(src.info);
            return Ok(());
        }
        if self.draws[index].program.is_general() {
            if src.view_count() > 1 {
                if self.multi_textures.is_empty() {
                    self.multi_textures
                        .try_reserve_exact(self.draws.len())
                        .map_err(io::Error::other)?;
                    self.multi_textures.resize(self.draws.len(), None);
                }
                let mut infos = [src.info; g31_bifrost::texture::pair::MAX_MULTI_SAMPLERS];
                let mut count = 0u8;
                for v in src.views() {
                    if usize::from(count) < infos.len() {
                        infos[usize::from(count)] = v.info;
                        count += 1;
                    }
                }
                self.multi_textures[index] = Some((infos, count));
            }
        } else {
            let second = src.second.as_ref().map(|v| &v.info);
            if second.is_some() && self.secondary.is_empty() {
                self.secondary
                    .try_reserve_exact(self.draws.len())
                    .map_err(io::Error::other)?;
                self.secondary.resize(self.draws.len(), None);
            }
            if let Some(slot) = self.secondary.get_mut(index) {
                *slot = second;
            }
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
    /// The write lease of a pass covers what it samples from its own images,
    /// such as another level in the buffer of its target. An audit checks in
    /// `graph` that the ranges are disjoint.
    fn release_own_planes(&mut self, dst: &Buffer, depth: Option<&Buffer>) {
        let mut planes = std::mem::take(&mut self.sampled_planes);
        planes.retain(|plane| !self.written(dst, depth).any(|own| own.shares_image(plane)));
        self.sampled_planes = planes;
    }
    fn general_views(&self, i: usize) -> Option<&[super::raster::TextureInfo]> {
        self.multi_textures
            .get(i)
            .and_then(|v| v.as_ref().map(|(arr, n)| &arr[..usize::from(*n)]))
            .or_else(|| self.textures[i].as_ref().map(std::slice::from_ref))
    }
    fn polygon(&self, index: usize) -> Option<super::polygon::Fetch> {
        self.mrt?.polygons.fetches.get(index).copied().flatten()
    }
    fn new(draws: &'a [BatchDraw<'a>]) -> io::Result<Self> {
        Self::new_with_states(draws, None)
    }

    fn new_for_rasters(draws: &'a [BatchDraw<'a>], rasters: &[RasterDraw<'a>]) -> io::Result<Self> {
        Self::new_with_states(draws, Some(rasters))
    }

    fn new_with_states(
        draws: &'a [BatchDraw<'a>],
        rasters: Option<&[RasterDraw<'a>]>,
    ) -> io::Result<Self> {
        if draws.is_empty() || draws.len() > input::MAX_BATCH_DRAWS {
            return Err(invalid("invalid triangle batch count"));
        }
        let strict = strict_audit();
        let head = draws[0].triangle;
        let output_bytes = u64::from(head.stride) * u64::from(head.size[1]);
        let mut unique_inline: [Option<&Program>; 16] = [None; 16];
        let mut unique_len = 0usize;
        let mut unique_vec: Vec<&Program> = Vec::new();
        let mut last_prog: Option<(*const Program, usize)> = None;
        // Reuse the final offsets allocation to hold the provisional program
        // indices. Canonicalization below assigns the actual code addresses.
        let mut offsets = Vec::new();
        offsets
            .try_reserve_exact(draws.len())
            .map_err(io::Error::other)?;
        for draw in draws {
            let t = draw.triangle;
            if t.size != head.size
                || t.stride != head.stride
                || t.clear != head.clear
                || draw.program.uniform_words() != draw.uniforms.len()
                || (strict
                    && !draw.program.is_general()
                    && t.points.iter().flatten().any(|v| !v.is_finite()))
            {
                return Err(invalid(
                    "mismatched clear, target, uniform layout or invalid vertex",
                ));
            }
            let p_ptr = std::ptr::from_ref(draw.program);
            let idx = if let Some((lp, li)) = last_prog
                && lp == p_ptr
            {
                li
            } else {
                let pos = if unique_vec.is_empty() {
                    unique_inline[..unique_len]
                        .iter()
                        .position(|old| std::ptr::eq(old.unwrap(), draw.program))
                } else {
                    unique_vec
                        .iter()
                        .position(|&old| std::ptr::eq(old, draw.program))
                };
                let found = if let Some(n) = pos {
                    n
                } else {
                    if strict {
                        super::interface::validate(draw.program)?;
                    }
                    if unique_vec.is_empty() {
                        if unique_len < unique_inline.len() {
                            unique_inline[unique_len] = Some(draw.program);
                            unique_len += 1;
                            unique_len - 1
                        } else {
                            unique_vec.try_reserve(17).map_err(io::Error::other)?;
                            unique_vec.extend(unique_inline.iter().map(|p| p.unwrap()));
                            unique_vec.push(draw.program);
                            unique_vec.len() - 1
                        }
                    } else {
                        unique_vec.try_reserve(1).map_err(io::Error::other)?;
                        unique_vec.push(draw.program);
                        unique_vec.len() - 1
                    }
                };
                last_prog = Some((p_ptr, found));
                found
            };
            offsets.push(idx as u64);
        }
        let unique_count = if unique_vec.is_empty() {
            unique_len
        } else {
            unique_vec.len()
        };
        let unique_at = |k: usize| -> &Program {
            if unique_vec.is_empty() {
                unique_inline[k].unwrap()
            } else {
                unique_vec[k]
            }
        };
        // Canonicalize code-BO layout by program ID in release mode so
        // frame-to-frame draw reordering hits FastCache's executable BO.
        let mut order: [usize; 16] = std::array::from_fn(|i| i);
        let mut order_vec: Vec<usize>;
        let order_slice: &mut [usize] = if unique_count <= order.len() {
            &mut order[..unique_count]
        } else {
            order_vec = (0..unique_count).collect();
            &mut order_vec
        };
        if !strict {
            order_slice.sort_unstable_by_key(|&k| unique_at(k).id());
        }
        let mut unique_offsets_arr = [0u64; 16];
        let mut unique_offsets_vec: Vec<u64>;
        let unique_offsets: &mut [u64] = if unique_count <= unique_offsets_arr.len() {
            &mut unique_offsets_arr[..unique_count]
        } else {
            unique_offsets_vec = vec![0u64; unique_count];
            &mut unique_offsets_vec
        };
        let mut code = Vec::new();
        let mut code_programs = Vec::with_capacity(unique_count);
        let mut code_ids = Vec::with_capacity(unique_count);
        let mut code_bytes = 0usize;
        for &k in order_slice.iter() {
            let prog = unique_at(k);
            let bytes = prog.code();
            if code_bytes + bytes.len() > blends::LIMIT {
                return Err(invalid("linked programs exceed the executable BO limit"));
            }
            unique_offsets[k] = code_bytes as u64;
            if strict {
                code.try_reserve(bytes.len()).map_err(io::Error::other)?;
                code.extend_from_slice(bytes);
            }
            code_programs.push(prog);
            code_ids.push(prog.id());
            code_bytes += bytes.len();
        }
        for slot in &mut offsets {
            *slot = unique_offsets[*slot as usize];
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
        if let Some(r) = rasters {
            states.extend(r.iter().map(|d| d.state));
        } else {
            states.resize(draws.len(), RasterState::default());
        }
        Ok(Self {
            tls: None,
            forward: Default::default(),
            packed: None,
            fs_waits: &[],
            fs_wait_fn: None,
            owned_writes: &[],
            deferred_owned: None,
            queries: Default::default(),
            draws,
            output_bytes,
            output_offset: 0,
            code,
            code_programs,
            code_blends: Vec::new(),
            code_bytes,
            code_ids,
            blends: blends::Library::default(),
            offsets,
            order: StoreOrder::Rgba,
            mode: SampleMode::Single,
            textures,
            secondary: Vec::new(),
            multi_textures: Vec::new(),
            texture_features: [0; 4],
            suballocated: false,
            sampled_planes: Vec::new(),
            states,
            extra: Vec::new(),
            color_layout: crate::StorageLayout::Linear,
            target_formats: [crate::TargetFormat::Rgba8; 8],
            depth: None,
            store_zs: true,
            allow_crc: true,
            tile_bounds: None,
            stream: None,
            mrt: None,
        })
    }

    pub(super) fn code_len(&self) -> usize {
        if !self.code.is_empty() {
            self.code.len()
        } else {
            self.code_bytes
        }
    }

    pub(super) fn materialize_code(&mut self) -> io::Result<()> {
        if !self.code.is_empty() || self.code_bytes == 0 {
            return Ok(());
        }
        self.code
            .try_reserve_exact(self.code_bytes)
            .map_err(io::Error::other)?;
        for prog in &self.code_programs {
            self.code.extend_from_slice(prog.code());
        }
        for blend in &self.code_blends {
            self.code.extend_from_slice(blend);
        }
        Ok(())
    }

    pub(super) fn write_code(&self, bo: &Buffer) -> io::Result<()> {
        if !self.code.is_empty() {
            return bo.write(0, &self.code);
        }
        let mut off = 0u64;
        for prog in &self.code_programs {
            let bytes = prog.code();
            bo.write(off, bytes)?;
            off += bytes.len() as u64;
        }
        for blend in &self.code_blends {
            bo.write(off, blend)?;
            off += blend.len() as u64;
        }
        Ok(())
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
        let first = draws
            .first()
            .ok_or_else(|| invalid("empty vertex stream"))?;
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
            .ok_or_else(|| invalid("missing vertex draw parameters"))?;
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
        let size = self
            .draws
            .first()
            .ok_or_else(|| invalid("pass without a draw"))?
            .triangle
            .size;
        if self.forward.bands.is_some() {
            return band_heap_bytes(size, self.draws.len())
                .ok_or_else(|| invalid("row pass exceeds the tiler heap limit"));
        }
        let Some(lists) = self.packed else {
            return packed::heap_bytes(size, self.draws.iter().map(|_| (false, 1)));
        };
        if lists.blocks.len() != self.draws.len() {
            return Err(invalid("packed heap count mismatch"));
        }
        let loads = self.draws.iter().zip(&lists.blocks).map(|(draw, block)| {
            block.heap_load(
                draw.program.four_attributes().is_some()
                    || draw.program.is_general()
                    || block.general_mesh.is_some(),
            )
        });
        packed::heap_bytes(size, loads)
    }

    fn code_program_ids(&self) -> Option<&[u64]> {
        if self.code.is_empty() && !self.code_ids.is_empty() {
            Some(&self.code_ids)
        } else {
            None
        }
    }

    // Both encoders and the size calculation must walk the same aligned
    // layout. The streaming encoder consumes these offsets in draw order.
    fn aux_slots_for(&self, i: usize, cursor: &mut usize) -> (Option<usize>, Option<usize>) {
        let program = self.draws[i].program;
        let mut take = |bytes: usize| {
            let offset = *cursor;
            *cursor += bytes;
            offset
        };
        let needs_table = program.is_general()
            && program.sampler_count() > 0
            && (strict_audit()
                || program.sampler_count() > 1
                || self
                    .general_views(i)
                    .is_none_or(|v| v.len() != 1 || !super::raster::pair::ordinary(v[0])));
        let table = needs_table.then(|| take(g31_bifrost::texture::pair::MULTI_TABLE_BYTES));
        let uniforms = program
            .uses_uniform_buffer()
            .then(|| take((program.uniform_words() * 4).next_multiple_of(64)));
        (table, uniforms)
    }

    fn aux_bytes(&self, base_bytes: usize) -> usize {
        let mut cursor = base_bytes.next_multiple_of(64);
        let mut any = false;
        for i in 0..self.draws.len() {
            let (t, u) = self.aux_slots_for(i, &mut cursor);
            any |= t.is_some() || u.is_some();
        }
        if any { cursor - base_bytes } else { 0 }
    }

    fn aux_layout(&self, base_bytes: usize) -> (usize, Vec<Option<usize>>, Vec<Option<usize>>) {
        let aux_bytes = self.aux_bytes(base_bytes);
        if aux_bytes == 0 {
            return (0, Vec::new(), Vec::new());
        }
        let mut cursor = base_bytes.next_multiple_of(64);
        let (tex_offs, ubuf_offs) = (0..self.draws.len())
            .map(|i| self.aux_slots_for(i, &mut cursor))
            .unzip();
        (aux_bytes, tex_offs, ubuf_offs)
    }

    fn encode(&self, addresses: Addresses, features: u64) -> io::Result<Packet> {
        self.encode_with_meshes(addresses, features, &[])
    }

    fn encode_with_meshes(
        &self,
        addresses: Addresses,
        features: u64,
        mesh_slices: &[Option<(Buffer, u64)>],
    ) -> io::Result<Packet> {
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
                .ok_or_else(|| invalid("output address overflow"))?,
            ..addresses
        };
        let base_bytes = match self.packed {
            Some(lists) => lists.validate(self.draws.len())?,
            None => GEOMETRY_BYTES * self.draws.len(),
        };
        let (aux_bytes, tex_table_offs, ubuf_offs) = self.aux_layout(base_bytes);
        let mut aux = if aux_bytes > 0 {
            let mut buf = SCRATCH_AUX
                .try_with(|cell| std::mem::take(&mut *cell.borrow_mut()))
                .unwrap_or_default();
            buf.clear();
            buf.resize(aux_bytes, 0);
            buf
        } else {
            Vec::new()
        };
        let mut multi_table_offs = if aux_bytes > 0 {
            vec![None; self.draws.len()]
        } else {
            Vec::new()
        };
        let mut ubuf_rec_offs = if aux_bytes > 0 {
            vec![None; self.draws.len()]
        } else {
            Vec::new()
        };
        let mut draws: Vec<[u8; GEOMETRY_BYTES]> = SCRATCH_DRAWS
            .try_with(|cell| std::mem::take(&mut *cell.borrow_mut()))
            .unwrap_or_default();
        draws.clear();
        if draws.capacity() < self.draws.len() {
            draws
                .try_reserve_exact(self.draws.len() - draws.len())
                .map_err(io::Error::other)?;
        }
        let mut fragment = [0; g31_bifrost::MAX_CLEAR_BYTES];
        for (i, item) in self.draws.iter().enumerate() {
            let (triangle, state) = template(item, self.states[i]);
            let geometry = addresses
                .geometry
                .checked_add((i * GEOMETRY_BYTES) as u64)
                .ok_or_else(|| invalid("job address overflow"))?;
            let same_base_state = |a: &RasterState, b: &RasterState| -> bool {
                a.primitive == g31_bifrost::raster::Primitive::Triangles
                    && b.primitive == g31_bifrost::raster::Primitive::Triangles
                    && a.primitive_id == b.primitive_id
                    && a.instance_id == b.instance_id
                    && a.first_provoking == b.first_provoking
                    && a.viewport == b.viewport
                    && a.flip_y == b.flip_y
                    && a.depth_range == b.depth_range
                    && a.sample_mask == b.sample_mask
                    && a.alpha_to_coverage == b.alpha_to_coverage
                    && a.alpha_to_one == b.alpha_to_one
                    && a.multisample == b.multisample
                    && a.depth_bias == b.depth_bias
                    && a.flat_integer == b.flat_integer
                    && a.texel_extent == b.texel_extent
                    && !a.programmable_point_size
                    && !b.programmable_point_size
            };
            let same_fixed_state = |a: &RasterState, b: &RasterState| -> bool {
                same_base_state(a, b)
                    && a.stencil == b.stencil
                    && a.stencil_back == b.stencil_back
                    && a.blend == b.blend
                    && a.color_mask == b.color_mask
                    && a.depth == b.depth
            };
            let can_relax_fs = self.mode == SampleMode::Single
                && state.stencil_back.is_none_or(|b| state.stencil == Some(b))
                && state.depth_bias.is_none()
                && !state.alpha_to_coverage
                && !state.alpha_to_one
                && state.color_mask <= 15
                && (self.depth.is_some() || (state.depth.is_none() && state.stencil.is_none()))
                && !g31_bifrost::raster::ColorState {
                    blend: state.blend,
                    mask: state.color_mask,
                }
                .needs_shader();
            let cur_mesh = self
                .packed
                .and_then(|l| l.block(i).ok())
                .and_then(|b| b.general_mesh);
            let cur_inst = cur_mesh.is_some_and(|m| m.instances > 1);
            let cur_is_compact = cur_mesh.is_some_and(|m| m.compact.is_some());
            let wants_idvs = use_idvs(item.program, state.cull_front || state.cull_back)
                && cur_mesh.is_some_and(|m| m.indices > 0 && m.idvs_aligned());
            if i > 0
                && !strict_audit()
                && !wants_idvs
                && item.program.fragment_config().tls_per_thread == 0
                && item.program.is_general()
                && let Some(lists) = self.packed
                && self.mrt.is_none()
                && self.stream.is_none()
                && self.queries.buffers().len() == 0
                && !item.program.fragment_reads_instance_id()
                && !item.program.writes_point_size()
                && let Some((prev_idx, exact_fs)) = (0..i)
                    .rev()
                    .find(|&p| {
                        let prev_mesh = lists.block(p).ok().and_then(|b| b.general_mesh);
                        ((draws[p][16] >> 1) & 0x7f) != g31_bifrost::JobType::IndexedVertex as u8
                            && std::ptr::eq(item.program, self.draws[p].program)
                            && item.triangle.size == self.draws[p].triangle.size
                            && (!item.program.reads_instance_id()
                                || self.states[p].instance_id == state.instance_id)
                            && prev_mesh.is_some_and(|m| m.instances > 1) == cur_inst
                            && (!prev_mesh.is_some_and(|m| m.compact.is_some()) || cur_is_compact)
                            && self.forward_pixels(i) == self.forward_pixels(p)
                            && same_fixed_state(&self.states[p], &state)
                    })
                    .map(|p| (p, true))
                    .or_else(|| {
                        can_relax_fs
                            .then(|| {
                                (0..i).rev().find(|&p| {
                                    let prev_mesh =
                                        lists.block(p).ok().and_then(|b| b.general_mesh);
                                    ((draws[p][16] >> 1) & 0x7f)
                                        != g31_bifrost::JobType::IndexedVertex as u8
                                        && std::ptr::eq(item.program, self.draws[p].program)
                                        && item.triangle.size == self.draws[p].triangle.size
                                        && (!item.program.reads_instance_id()
                                            || self.states[p].instance_id == state.instance_id)
                                        && prev_mesh.is_some_and(|m| m.instances > 1) == cur_inst
                                        && (!prev_mesh.is_some_and(|m| m.compact.is_some())
                                            || cur_is_compact)
                                        && same_base_state(&self.states[p], &state)
                                        && !g31_bifrost::raster::ColorState {
                                            blend: self.states[p].blend,
                                            mask: self.states[p].color_mask,
                                        }
                                        .needs_shader()
                                })
                            })?
                            .map(|p| (p, false))
                    })
            {
                let program = item.program;
                let multi_views = self.general_views(i);
                let prev_views = self.general_views(prev_idx);
                let view_count = multi_views.map_or(0, |v| v.len());
                if !super::raster::pair::matches_views(program, view_count) {
                    return Err(invalid("shader disagrees with paired texture table"));
                }
                draws.extend_from_within(prev_idx..=prev_idx);
                let cloned = draws.last_mut().unwrap();
                triangle::relocate_packed_general(
                    cloned,
                    geometry,
                    &state,
                    item.triangle.size,
                    program.interpolator_count(),
                );
                if !exact_fs {
                    let fpk = self.forward_pixels(i);
                    state
                        .reapply_cloned_fs(
                            cloned,
                            geometry,
                            program.may_discard(),
                            fpk,
                            quad_helpers(program),
                            program.fragment_config(),
                            self.target_formats[0],
                        )
                        .map_err(io::Error::other)?;
                }
                if program.uses_uniform_buffer() {
                    let off = ubuf_offs[i].ok_or_else(|| invalid("missing uniform buffer slot"))?;
                    let rel = off - base_bytes;
                    let nbytes = item.uniforms.len() * 4;
                    // SAFETY: little-endian AArch64/x86_64; aux has exact reserved capacity.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            item.uniforms.as_ptr().cast::<u8>(),
                            aux.as_mut_ptr().add(rel),
                            nbytes,
                        );
                    }
                    ubuf_rec_offs[i] = Some(off as u64);
                    let ubuf_va = addresses
                        .geometry
                        .checked_add(off as u64)
                        .ok_or_else(|| invalid("uniform buffer address overflow"))?;
                    let mut vs_buf = [0u32; 64];
                    let mut fs_buf = [0u32; 64];
                    let vs_len = program
                        .push_into_with_ubuf_for_instance(
                            ShaderStage::Vertex,
                            item.triangle.size,
                            item.uniforms,
                            ubuf_va,
                            state.instance_id,
                            &mut vs_buf,
                        )
                        .map_err(io::Error::other)?;
                    let fs_len = program
                        .push_into_with_ubuf(
                            ShaderStage::Fragment,
                            item.triangle.size,
                            item.uniforms,
                            ubuf_va,
                            &mut fs_buf,
                        )
                        .map_err(io::Error::other)?;
                    state.patch_vs_push(&mut vs_buf[..vs_len], item.triangle.size);
                    program.fragment_config().patch_fs_push(
                        &mut fs_buf[..fs_len],
                        item.triangle.size[1],
                        self.states[i].flip_y,
                    );
                    triangle::patch_packed_pushes(
                        cloned,
                        geometry,
                        &vs_buf[..vs_len],
                        &fs_buf[..fs_len],
                    );
                } else if item.uniforms != self.draws[prev_idx].uniforms {
                    let mut vs_buf = [0u32; 64];
                    let mut fs_buf = [0u32; 64];
                    let vs_len = program
                        .push_into_for_instance(
                            ShaderStage::Vertex,
                            item.triangle.size,
                            item.uniforms,
                            state.instance_id,
                            &mut vs_buf,
                        )
                        .map_err(io::Error::other)?;
                    let fs_len = program
                        .push_into(
                            ShaderStage::Fragment,
                            item.triangle.size,
                            item.uniforms,
                            &mut fs_buf,
                        )
                        .map_err(io::Error::other)?;
                    state.patch_vs_push(&mut vs_buf[..vs_len], item.triangle.size);
                    program.fragment_config().patch_fs_push(
                        &mut fs_buf[..fs_len],
                        item.triangle.size[1],
                        self.states[i].flip_y,
                    );
                    triangle::patch_packed_pushes(
                        cloned,
                        geometry,
                        &vs_buf[..vs_len],
                        &fs_buf[..fs_len],
                    );
                }
                if let Some(views) = multi_views {
                    let same_views = prev_views.is_some_and(|pv| {
                        pv.len() == views.len()
                            && pv.iter().zip(views).all(|(a, b)| {
                                a.mapping.gpu_va == b.mapping.gpu_va
                                    && a.mapping.handle == b.mapping.handle
                                    && a.mapping.generation == b.mapping.generation
                                    && a.sampler == b.sampler
                                    && a.params == b.params
                            })
                    });
                    if same_views {
                        if let Some(prev_off) = multi_table_offs.get(prev_idx).copied().flatten() {
                            multi_table_offs[i] = Some(prev_off);
                        }
                    } else if !strict_audit()
                        && views.len() == 1
                        && super::raster::pair::ordinary(views[0])
                    {
                        let va = views[0].mapping.gpu_va;
                        cloned[352..360].copy_from_slice(&va.to_le_bytes());
                        let sampler = va
                            .checked_add(32)
                            .ok_or_else(|| invalid("sampler pointer overflow"))?;
                        cloned[360..368].copy_from_slice(&sampler.to_le_bytes());
                        cloned[520..524].copy_from_slice(&0x10001u32.to_le_bytes());
                    } else {
                        let off = tex_table_offs
                            .get(i)
                            .copied()
                            .flatten()
                            .ok_or_else(|| invalid("missing general sampler table slot"))?;
                        let descs =
                            super::raster::pair::multi_descriptors(views, self.texture_features)?;
                        let table = g31_bifrost::texture::pair::encode_multi_table(&descs)
                            .map_err(io::Error::other)?;
                        let rel = off - base_bytes;
                        aux[rel..rel + g31_bifrost::texture::pair::MULTI_TABLE_BYTES]
                            .copy_from_slice(&table);
                        multi_table_offs[i] = Some(off as u64);
                        let table_va = addresses
                            .geometry
                            .checked_add(off as u64)
                            .ok_or_else(|| invalid("sampler table address overflow"))?;
                        g31_bifrost::texture::pair::bind_multi_table(cloned, table_va, descs.len())
                            .map_err(io::Error::other)?;
                    }
                }
                let external_va = mesh_slices
                    .get(i)
                    .and_then(|o| o.as_ref())
                    .map(|(bo, off)| bo.gpu_va() + *off);
                lists.block(i)?.bind(
                    cloned,
                    geometry,
                    addresses.geometry,
                    lists,
                    None,
                    external_va,
                )?;
                continue;
            }
            if i > 0
                && !strict_audit()
                && !item.program.is_general()
                && let Some(lists) = self.packed
                && self.mrt.is_none()
                && self.stream.is_none()
                && self.queries.buffers().len() == 0
                && self.secondary.get(i).copied().flatten().is_none()
                && self.extra.get(i).copied().flatten().is_none()
                && !use_idvs(item.program, state.cull_front || state.cull_back)
                && !item.program.reads_instance_id()
                && !item.program.writes_point_size()
                && !item.program.restores_depth()
                && !self.textures[i].is_some_and(|t| {
                    t.texels().is_some() || t.plane().is_some_and(|p| p.depth_pair)
                })
                && let Some((prev_idx, exact_fs)) = (0..i)
                    .rev()
                    .find(|&p| {
                        std::ptr::eq(item.program, self.draws[p].program)
                            && item.triangle.size == self.draws[p].triangle.size
                            && self.secondary.get(p).copied().flatten().is_none()
                            && self.extra.get(p).copied().flatten().is_none()
                            && self.textures[i].is_some() == self.textures[p].is_some()
                            && !self.textures[p].is_some_and(|t| {
                                t.texels().is_some() || t.plane().is_some_and(|pl| pl.depth_pair)
                            })
                            && self.forward_pixels(i) == self.forward_pixels(p)
                            && same_fixed_state(&self.states[p], &state)
                    })
                    .map(|p| (p, true))
                    .or_else(|| {
                        can_relax_fs
                            .then(|| {
                                (0..i).rev().find(|&p| {
                                    std::ptr::eq(item.program, self.draws[p].program)
                                        && item.triangle.size == self.draws[p].triangle.size
                                        && self.secondary.get(p).copied().flatten().is_none()
                                        && self.extra.get(p).copied().flatten().is_none()
                                        && self.textures[i].is_some() == self.textures[p].is_some()
                                        && !self.textures[p].is_some_and(|t| {
                                            t.texels().is_some()
                                                || t.plane().is_some_and(|pl| pl.depth_pair)
                                        })
                                        && same_base_state(&self.states[p], &state)
                                })
                            })?
                            .map(|p| (p, false))
                    })
            {
                draws.extend_from_within(prev_idx..=prev_idx);
                let cloned = draws.last_mut().unwrap();
                triangle::relocate_packed_scissor(cloned, geometry, &state, item.triangle.size);
                if !exact_fs {
                    let fpk = self.forward_pixels(i);
                    state
                        .reapply_cloned_fs(
                            cloned,
                            geometry,
                            item.program.may_discard(),
                            fpk,
                            quad_helpers(item.program),
                            item.program.fragment_config(),
                            self.target_formats[0],
                        )
                        .map_err(io::Error::other)?;
                }
                if item.uniforms != self.draws[prev_idx].uniforms {
                    let mut vs_buf = [0u32; 64];
                    let mut fs_buf = [0u32; 64];
                    let vs_len = item
                        .program
                        .push_into(
                            ShaderStage::Vertex,
                            item.triangle.size,
                            item.uniforms,
                            &mut vs_buf,
                        )
                        .map_err(io::Error::other)?;
                    let fs_len = item
                        .program
                        .push_into(
                            ShaderStage::Fragment,
                            item.triangle.size,
                            item.uniforms,
                            &mut fs_buf,
                        )
                        .map_err(io::Error::other)?;
                    state.patch_vs_push(&mut vs_buf[..vs_len], item.triangle.size);
                    item.program.fragment_config().patch_fs_push(
                        &mut fs_buf[..fs_len],
                        item.triangle.size[1],
                        self.states[i].flip_y,
                    );
                    triangle::patch_packed_pushes(
                        cloned,
                        geometry,
                        &vs_buf[..vs_len],
                        &fs_buf[..fs_len],
                    );
                }
                if let (Some(cur), Some(prev)) = (self.textures[i], self.textures[prev_idx])
                    && cur.mapping.gpu_va != prev.mapping.gpu_va
                {
                    let va = cur.mapping.gpu_va;
                    cloned[352..360].copy_from_slice(&va.to_le_bytes());
                    let sampler = va
                        .checked_add(32)
                        .ok_or_else(|| invalid("sampler pointer overflow"))?;
                    cloned[360..368].copy_from_slice(&sampler.to_le_bytes());
                }
                let external_va = mesh_slices
                    .get(i)
                    .and_then(|o| o.as_ref())
                    .map(|(bo, off)| bo.gpu_va() + *off);
                lists.block(i)?.bind(
                    cloned,
                    geometry,
                    addresses.geometry,
                    lists,
                    None,
                    external_va,
                )?;
                continue;
            }
            let (links, _) = self.links(i, addresses.code)?;
            let program = item.program;
            let secondary = self.secondary.get(i).copied().flatten();
            let multi_views = self.general_views(i);
            let view_count = if program.is_general() {
                multi_views.map_or(0, |v| v.len())
            } else {
                usize::from(self.textures[i].is_some()) + usize::from(secondary.is_some())
            };
            if !super::raster::pair::matches_views(program, view_count) {
                return Err(invalid("shader disagrees with paired texture table"));
            }
            let ubuf_va = if let Some(off) = ubuf_offs.get(i).copied().flatten() {
                let rel = off - base_bytes;
                let nbytes = item.uniforms.len() * 4;
                // SAFETY: little-endian target; aux has exact reserved capacity.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        item.uniforms.as_ptr().cast::<u8>(),
                        aux.as_mut_ptr().add(rel),
                        nbytes,
                    );
                }
                ubuf_rec_offs[i] = Some(off as u64);
                addresses
                    .geometry
                    .checked_add(off as u64)
                    .ok_or_else(|| invalid("uniform buffer address overflow"))?
            } else {
                0
            };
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
            let mut vs_stack = [0u32; 64];
            let mut fs_stack = [0u32; 64];
            let vs_vec;
            let fs_vec;
            let simple_push = state.texel_extent.is_none()
                && !program.fragment_reads_instance_id()
                && texels.is_none()
                && state.primitive_id == 0
                && program.has_fast_push();
            let (vertex_push, fragment_push): (&[u32], &[u32]) = if simple_push && direct.is_none()
            {
                let (vl, fl) = if program.uses_uniform_buffer() {
                    (
                        program
                            .push_into_with_ubuf_for_instance(
                                ShaderStage::Vertex,
                                item.triangle.size,
                                item.uniforms,
                                ubuf_va,
                                state.instance_id,
                                &mut vs_stack,
                            )
                            .map_err(io::Error::other)?,
                        program
                            .push_into_with_ubuf(
                                ShaderStage::Fragment,
                                item.triangle.size,
                                item.uniforms,
                                ubuf_va,
                                &mut fs_stack,
                            )
                            .map_err(io::Error::other)?,
                    )
                } else {
                    (
                        program
                            .push_into_for_instance(
                                ShaderStage::Vertex,
                                item.triangle.size,
                                item.uniforms,
                                state.instance_id,
                                &mut vs_stack,
                            )
                            .map_err(io::Error::other)?,
                        program
                            .push_into(
                                ShaderStage::Fragment,
                                item.triangle.size,
                                item.uniforms,
                                &mut fs_stack,
                            )
                            .map_err(io::Error::other)?,
                    )
                };
                (&vs_stack[..vl], &fs_stack[..fl])
            } else {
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
                        if program.uses_uniform_buffer() {
                            let mut buf = [0u32; 64];
                            let n = program
                                .push_into_with_ubuf_for_instance(
                                    ShaderStage::Vertex,
                                    item.triangle.size,
                                    item.uniforms,
                                    ubuf_va,
                                    state.instance_id,
                                    &mut buf,
                                )
                                .map_err(io::Error::other)?;
                            return Ok(buf[..n].to_vec());
                        }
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
                    if program.uses_uniform_buffer() {
                        return item
                            .program
                            .push_with_ubuf(stage, item.triangle.size, item.uniforms, ubuf_va)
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
                let vp: &[u32] = match &direct {
                    Some((start, words)) if i >= *start => words,
                    _ => {
                        vs_vec = push(ShaderStage::Vertex)?;
                        &vs_vec
                    }
                };
                fs_vec = push(ShaderStage::Fragment)?;
                (vp, &fs_vec[..])
            };
            let code = addresses
                .code
                .checked_add(self.offsets[i])
                .ok_or_else(|| invalid("code address overflow"))?;
            let stages = triangle::Stages {
                code: item.program.code(),
                fragment_entry: item.program.fragment_entry(),
                vertex_push,
                fragment_push,
                varying: program.interpolator_count() == 1
                    && program.clip_distance_mask() == 0
                    && !program.is_general(),
            };
            let draw_addrs = Addresses {
                code,
                geometry,
                ..addresses
            };
            let geom: &mut [u8; GEOMETRY_BYTES] = if i == 0 {
                draws.push([0u8; GEOMETRY_BYTES]);
                let slot = draws.last_mut().unwrap();
                triangle
                    .encode_linked_geometry_into(
                        slot,
                        draw_addrs,
                        features,
                        stages,
                        self.mode,
                        heap_bytes,
                        !strict_audit(),
                    )
                    .map_err(io::Error::other)?;
                let part = &mut fragment[..self.fragment_bytes()];
                if let Some(mrt) = self.mrt {
                    mrt.frame.encode(addresses, self.depth, self.mode, part)?;
                } else if let Some(depth) = self.depth {
                    depth.frame_with_store_format(
                        item.triangle,
                        self.order,
                        self.mode,
                        self.color_layout,
                        self.target_formats[0],
                        addresses,
                        part,
                        self.store_zs,
                    )?;
                } else {
                    super::raster::encode_color_frame_format(
                        item.triangle,
                        self.order,
                        self.mode,
                        self.color_layout,
                        self.target_formats[0],
                        addresses,
                        part,
                    )?;
                }
                if let Some([tx0, ty0, tx1, ty1]) = self.tile_bounds
                    && self.mrt.is_none()
                    && self.mode == SampleMode::Single
                {
                    g31_bifrost::set_fragment_tile_bounds(
                        part,
                        item.triangle.size,
                        [tx0, ty0],
                        [tx1, ty1],
                    )
                    .map_err(io::Error::other)?;
                }
                slot
            } else {
                draws.push([0u8; GEOMETRY_BYTES]);
                let slot = draws.last_mut().unwrap();
                triangle
                    .encode_linked_geometry_into(
                        slot,
                        draw_addrs,
                        features,
                        stages,
                        self.mode,
                        heap_bytes,
                        !strict_audit(),
                    )
                    .map_err(io::Error::other)?;
                slot
            };
            if program.is_general() {
                let streams = program.interpolator_count();
                if streams > 0 {
                    let words = program.flat_mask();
                    triangle::bind_general_streams_in_place(geom, geometry, streams, words)
                        .map_err(io::Error::other)?;
                }
                if program.may_discard() {
                    triangle::apply_discard_in_place(geom);
                }
            } else if item.program.clip_distance_mask() != 0 {
                triangle::bind_clip_streams_in_place(
                    geom,
                    geometry,
                    item.program.interpolator_count(),
                )
                .map_err(io::Error::other)?;
            } else {
                if program.interpolator_count() > 1 {
                    triangle::bind_smooth_streams_in_place(
                        geom,
                        geometry,
                        program.interpolator_count(),
                    )
                    .map_err(io::Error::other)?;
                }
                if program.may_discard() {
                    triangle::apply_discard_in_place(geom);
                }
            }
            // Every invocation of a VS that writes gl_PointSize needs a
            // live destination, even when its result is not used for tiling.
            if program.writes_point_size() {
                triangle::bind_point_size_in_place(geom, geometry).map_err(io::Error::other)?;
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
                    .apply_mrt_linked_target_formats(
                        geom,
                        item.triangle.size,
                        self.depth.is_some(),
                        &routes[..mrt.frame.count],
                        &links,
                        &self.target_formats,
                    )
                    .map_err(io::Error::other)?;
            } else {
                if program.output_mask() & !1 != 0 {
                    return Err(invalid("multiple shader outputs require MRT routing"));
                }
                state
                    .apply_linked_target_format(
                        geom,
                        item.triangle.size,
                        self.depth.is_some(),
                        &links,
                        self.target_formats[0],
                    )
                    .map_err(io::Error::other)?;
            }
            if program.is_general() {
                let integers = program.integer_inputs();
                let attr_count = program.general_attributes().len();
                if self.stream.is_some() || polygon.is_some() {
                    return Err(invalid("conflicting general attribute fetches"));
                }
                if (!strict_audit() || attr_count > 4)
                    && self
                        .packed
                        .is_some_and(|lists| lists.blocks[i].general_mesh.is_some())
                {
                    triangle::bind_general_input_table(geom, geometry, attr_count, integers)
                        .map_err(io::Error::other)?;
                } else {
                    if attr_count > 4 {
                        return Err(invalid("unpacked general draw exceeds 4 attributes"));
                    }
                    let mut rows = [[[0.0f32; 4]; 3]; 4];
                    for v in 0..3 {
                        rows[0][v] = [
                            item.triangle.points[v][0],
                            item.triangle.points[v][1],
                            self.states[i].position_z.map_or(0.0, |z| z[v]),
                            self.states[i].position_w.map_or(1.0, |w| w[v]),
                        ];
                    }
                    if attr_count > 1 {
                        let attrs = self
                            .extra
                            .get(i)
                            .copied()
                            .flatten()
                            .ok_or_else(|| invalid("unbound general attributes"))?;
                        rows[1..attr_count].copy_from_slice(&attrs[..(attr_count - 1)]);
                    }
                    triangle::bind_general_inputs(geom, geometry, &rows[..attr_count], integers)
                        .map_err(io::Error::other)?;
                }
            } else if program.four_attributes().is_some() {
                let attrs = self
                    .extra
                    .get(i)
                    .copied()
                    .flatten()
                    .ok_or_else(|| invalid("unbound additional attributes"))?;
                if self.stream.is_some() || polygon.is_some() {
                    return Err(invalid("conflicting four-attribute fetches"));
                }
                triangle::bind_four_inputs(geom, geometry, attrs).map_err(io::Error::other)?;
            }
            if let Some(fetch) = self.stream.and_then(|s| s.fetch(i)) {
                if state.primitive != crate::Primitive::Triangles || program.writes_point_size() {
                    return Err(invalid("invalid primitive for an external triangle list"));
                }
                fetch.encode(geom);
            }
            if let Some(fetch) = polygon {
                fetch.check(program, state.primitive.vertices())?;
                fetch.encode(geometry, geom)?;
            }
            if let Some(view) = texels {
                let slot = program
                    .texel_count_slot()
                    .ok_or_else(|| invalid("missing buffer size push"))?;
                view.bind(geom, geometry, slot).map_err(io::Error::other)?;
            } else if program.is_general()
                && let Some(views) = multi_views
            {
                if !strict_audit() && views.len() == 1 && super::raster::pair::ordinary(views[0]) {
                    let va = views[0].mapping.gpu_va;
                    geom[352..360].copy_from_slice(&va.to_le_bytes());
                    let sampler = va
                        .checked_add(32)
                        .ok_or_else(|| invalid("sampler pointer overflow"))?;
                    geom[360..368].copy_from_slice(&sampler.to_le_bytes());
                    geom[520..524].copy_from_slice(&0x10001u32.to_le_bytes());
                } else {
                    let off = tex_table_offs
                        .get(i)
                        .copied()
                        .flatten()
                        .ok_or_else(|| invalid("missing general sampler table slot"))?;
                    let descs =
                        super::raster::pair::multi_descriptors(views, self.texture_features)?;
                    let table = g31_bifrost::texture::pair::encode_multi_table(&descs)
                        .map_err(io::Error::other)?;
                    let rel = off - base_bytes;
                    aux[rel..rel + g31_bifrost::texture::pair::MULTI_TABLE_BYTES]
                        .copy_from_slice(&table);
                    multi_table_offs[i] = Some(off as u64);
                    let table_va = addresses
                        .geometry
                        .checked_add(off as u64)
                        .ok_or_else(|| invalid("sampler table address overflow"))?;
                    g31_bifrost::texture::pair::bind_multi_table(geom, table_va, descs.len())
                        .map_err(io::Error::other)?;
                }
            } else if let Some(&second) = secondary {
                let views = super::raster::pair::descriptors(
                    self.textures[i].ok_or_else(|| invalid("missing primary sampled image"))?,
                    second,
                    self.texture_features,
                )?;
                g31_bifrost::texture::pair::bind(geom, geometry, &views)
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
                let restore_depth_only = RasterState {
                    sample_mask: restore.sample_mask,
                    scissor: state.scissor,
                    ..RasterState::depth_only_restore()
                };
                if depth_pair != item.program.restores_depth()
                    || depth_pair
                        && (self.depth.is_none()
                            || (state != restore
                                && (strict_audit() || state != restore_depth_only))
                            || self.mode == SampleMode::Layered4
                                && !matches!(state.sample_mask, 1 | 2 | 4 | 8))
                {
                    return Err(invalid("mismatched depth-restore program, views or tests"));
                }
                if depth_pair {
                    RasterState::apply_depth_restore(geom);
                }
                if item.program.sampler().is_none() {
                    return Err(invalid("unexpected texture binding"));
                }
                super::TextureTable::new(depth_pair, Some(item.program))
                    .bind(geom, texture.gpu_va)?;
            }
            if let Some(report) = self.queries.at(i) {
                report.counter.apply(geom).map_err(io::Error::other)?;
            }
            if let Some(lists) = self.packed {
                let idvs = if use_idvs(program, state.cull_front || state.cull_back) {
                    let (pw, vw) = program.idvs_wide();
                    program
                        .idvs_entries()
                        .map(|(p, v)| (code + p as u64, code + v as u64, pw, vw))
                } else {
                    None
                };
                let external_va = mesh_slices
                    .get(i)
                    .and_then(|o| o.as_ref())
                    .map(|(bo, off)| bo.gpu_va() + *off);
                lists.block(i)?.bind(
                    geom,
                    geometry,
                    addresses.geometry,
                    lists,
                    idvs,
                    external_va,
                )?;
            }
            let fpk = self.forward_pixels(i);
            fpk.apply_shader_target_format(
                &state,
                geom,
                quad_helpers(program),
                self.target_formats[0],
            )
            .map_err(io::Error::other)?;
            if !strict_audit() && fpk != g31_bifrost::raster::ForwardPixels::Disabled {
                let p = u32::from_le_bytes(
                    geom[triangle::FS + 16..triangle::FS + 20]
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
                    geom[triangle::FS + 16..triangle::FS + 20]
                        .copy_from_slice(&patched.to_le_bytes());
                }
                if matches!(
                    state.blend,
                    g31_bifrost::raster::BlendMode::Replace
                        | g31_bifrost::raster::BlendMode::SrcAlpha
                ) && !state.alpha_to_coverage
                {
                    let ms = u32::from_le_bytes(
                        geom[triangle::FS + 32..triangle::FS + 36]
                            .try_into()
                            .unwrap(),
                    );
                    geom[triangle::FS + 32..triangle::FS + 36]
                        .copy_from_slice(&(ms | (3 << 22)).to_le_bytes());
                }
            }
            program.fragment_config().apply(geom);
            program
                .fragment_config()
                .apply_window(geom, item.triangle.size[1], state.flip_y);
        }
        triangle::chain_draws(addresses.geometry, &mut draws).map_err(io::Error::other)?;
        Ok(Packet {
            tiler_features: features,
            draws,
            fragment,
            aux_base: base_bytes,
            aux,
            multi_table_offs,
            ubuf_offs: ubuf_rec_offs,
            indirect: None,
        })
    }

    /// Fast release single-pass encoder that writes packed draws, uniform
    /// buffers, multi-sampler tables, and staged mesh payloads directly into
    /// the mapped geometry BO slice without allocating/copying `SCRATCH_DRAWS`,
    /// `SCRATCH_AUX`, or running a second `chain_draws` pass.
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(test), allow(dead_code))]
    fn encode_packed_into_slice(
        &self,
        dst_slice: &mut [u8],
        fragment_out: &mut [u8],
        addresses: Addresses,
        features: u64,
        mesh_slices: &[Option<(Buffer, u64)>],
        lists: &packed::Lists<'_>,
        base_bytes: usize,
        has_aux: bool,
    ) -> io::Result<()> {
        self.encode_packed_into_slice_tls(
            dst_slice,
            fragment_out,
            addresses,
            features,
            mesh_slices,
            lists,
            base_bytes,
            has_aux,
            None,
        )
        .map(|_| ())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_packed_into_slice_tls(
        &self,
        dst_slice: &mut [u8],
        fragment_out: &mut [u8],
        addresses: Addresses,
        features: u64,
        mesh_slices: &[Option<(Buffer, u64)>],
        lists: &packed::Lists<'_>,
        base_bytes: usize,
        has_aux: bool,
        tls_desc: Option<(usize, [u8; 32])>,
    ) -> io::Result<(usize, usize)> {
        let count = self.draws.len();
        let mut aux_offs: Vec<(Option<usize>, Option<usize>)> = Vec::new();
        if has_aux {
            aux_offs
                .try_reserve_exact(count)
                .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
            let mut aux_cursor = base_bytes.next_multiple_of(64);
            for i in 0..count {
                aux_offs.push(self.aux_slots_for(i, &mut aux_cursor));
            }
        }
        if !strict_audit() && (384..=1024).contains(&count) {
            let mid = count / 2;
            struct SendPlan<'a>(*const Plan<'a>);
            // SAFETY: `encode_packed_range` reads only immutable `Plan` fields.
            unsafe impl Sync for SendPlan<'_> {}
            unsafe impl Send for SendPlan<'_> {}
            struct SendPtr(*mut u8);
            // SAFETY: halves `[0..mid)` and `[mid..count)` write strictly
            // disjoint descriptor (`i * GEOMETRY_BYTES`) and precomputed aux ranges.
            unsafe impl Send for SendPtr {}
            let sp = SendPlan(self);
            let dst_ptr = dst_slice.as_mut_ptr();
            let dst_len = dst_slice.len();
            let dp_hi = SendPtr(dst_ptr);
            let aux_ref = aux_offs.as_slice();
            let (lo_res, hi_res) = std::thread::scope(|s| {
                let hi = s.spawn(move || {
                    // SAFETY: `sp` lives through `scope`; `dp_hi` writes only `mid..count` slots.
                    unsafe {
                        let sp = sp;
                        let dp = dp_hi;
                        let plan_ref = &*sp.0;
                        plan_ref.encode_packed_range(
                            mid..count,
                            dp.0,
                            dst_len,
                            None,
                            addresses,
                            features,
                            mesh_slices,
                            lists,
                            aux_ref,
                            tls_desc,
                            true,
                        )
                    }
                });
                // SAFETY: `0..mid` writes strictly disjoint descriptor and aux ranges.
                let lo = unsafe {
                    self.encode_packed_range(
                        0..mid,
                        dst_ptr,
                        dst_len,
                        Some(fragment_out),
                        addresses,
                        features,
                        mesh_slices,
                        lists,
                        aux_ref,
                        tls_desc,
                        false,
                    )
                };
                let hi = hi
                    .join()
                    .map_err(|_| io::Error::other("parallel encode panicked"))?;
                Ok::<_, io::Error>((lo?, hi?))
            })?;
            let (hits_lo, tpls_lo, mut job_index, mut prev_tiler, _) = lo_res;
            let (hits_hi, tpls_hi, _, _, idvs_hi) = hi_res;
            let context_gpu = addresses.geometry + triangle::CONTEXT as u64;
            for i in mid..count {
                let base_off = i * GEOMETRY_BYTES;
                let next = if i + 1 == count {
                    0
                } else {
                    addresses.geometry + ((i + 1) * GEOMETRY_BYTES) as u64
                };
                let is_idvs = (idvs_hi[i >> 6] & (1u64 << (i & 63))) != 0;
                if is_idvs {
                    job_index += 1;
                    let idx = job_index;
                    let h = (idx << 16) | ((g31_bifrost::JobType::IndexedVertex as u32) << 1) | 1;
                    let mut hdr = [0u8; 16];
                    hdr[0..4].copy_from_slice(&h.to_le_bytes());
                    hdr[4..8].copy_from_slice(&prev_tiler.to_le_bytes());
                    hdr[8..16].copy_from_slice(&next.to_le_bytes());
                    dst_slice[base_off + 16..base_off + 32].copy_from_slice(&hdr);
                    dst_slice[base_off + 72..base_off + 80]
                        .copy_from_slice(&context_gpu.to_le_bytes());
                    prev_tiler = idx;
                } else {
                    let v_idx = job_index + 1;
                    let t_idx = job_index + 2;
                    job_index = t_idx;
                    let vh = (v_idx << 16) | ((g31_bifrost::JobType::Vertex as u32) << 1) | 1;
                    let th = (t_idx << 16) | ((g31_bifrost::JobType::Tiler as u32) << 1) | 1;
                    let dep = (prev_tiler << 16) | v_idx;
                    dst_slice[base_off + 16..base_off + 20].copy_from_slice(&vh.to_le_bytes());
                    let mut thdr = [0u8; 16];
                    thdr[0..4].copy_from_slice(&th.to_le_bytes());
                    thdr[4..8].copy_from_slice(&dep.to_le_bytes());
                    thdr[8..16].copy_from_slice(&next.to_le_bytes());
                    dst_slice
                        [base_off + triangle::TILER_JOB + 16..base_off + triangle::TILER_JOB + 32]
                        .copy_from_slice(&thdr);
                    dst_slice
                        [base_off + triangle::TILER_JOB + 72..base_off + triangle::TILER_JOB + 80]
                        .copy_from_slice(&context_gpu.to_le_bytes());
                    prev_tiler = t_idx;
                }
            }
            return Ok((hits_lo + hits_hi, tpls_lo.max(tpls_hi)));
        }
        // SAFETY: single-threaded full slice ownership.
        let (hits, tpls, _, _, _) = unsafe {
            self.encode_packed_range(
                0..count,
                dst_slice.as_mut_ptr(),
                dst_slice.len(),
                Some(fragment_out),
                addresses,
                features,
                mesh_slices,
                lists,
                aux_offs.as_slice(),
                tls_desc,
                false,
            )?
        };
        Ok((hits, tpls))
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_packed_range(
        &self,
        range: std::ops::Range<usize>,
        dst_ptr: *mut u8,
        dst_len: usize,
        mut fragment_out: Option<&mut [u8]>,
        addresses: Addresses,
        features: u64,
        mesh_slices: &[Option<(Buffer, u64)>],
        lists: &packed::Lists<'_>,
        aux_offs: &[(Option<usize>, Option<usize>)],
        tls_desc: Option<(usize, [u8; 32])>,
        defer_chain: bool,
    ) -> io::Result<(usize, usize, u32, u32, [u64; 16])> {
        // SAFETY: caller guarantees disjoint byte ranges per concurrent range invocation.
        let dst_slice = unsafe { std::slice::from_raw_parts_mut(dst_ptr, dst_len) };
        let heap_bytes = self.heap_bytes()?;
        let addresses = Addresses {
            target: addresses
                .target
                .checked_add(u64::from(self.output_offset))
                .ok_or_else(|| invalid("output address overflow"))?,
            ..addresses
        };
        let count = self.draws.len();
        let range_end = range.end;
        let context_gpu = addresses.geometry + triangle::CONTEXT as u64;
        let mut job_index = 0u32;
        let mut prev_tiler = 0u32;
        let mut idvs_mask = [0u64; 16];
        #[derive(Clone, Copy, PartialEq, Eq)]
        struct UbufPushKey {
            program: usize,
            ubuf_va: u64,
            size: [u32; 2],
            viewport: Option<[i32; 4]>,
            depth_range: [u32; 2],
            flip_y: bool,
            instance_id: u32,
        }
        let mut prev_ubuf: Option<(*const f32, usize, u64)> = None;
        let mut prev_ubuf_push: Option<(UbufPushKey, usize, usize)> = None;
        let mut last_tpl_hit = 0usize;
        struct TplGuard(Vec<[u8; GEOMETRY_BYTES]>);
        impl Drop for TplGuard {
            fn drop(&mut self) {
                if self.0.capacity() == 0 {
                    return;
                }
                self.0.clear();
                let v = std::mem::take(&mut self.0);
                let _ = SCRATCH_TPL.try_with(|c| {
                    if let Ok(mut slot) = c.try_borrow_mut()
                        && slot.capacity() < v.capacity()
                    {
                        *slot = v;
                    }
                });
            }
        }
        let mut tpl_buf = if count == 1 {
            Vec::new()
        } else {
            SCRATCH_TPL
                .try_with(|c| c.try_borrow_mut().ok().map(|mut s| std::mem::take(&mut *s)))
                .ok()
                .flatten()
                .unwrap_or_default()
        };
        tpl_buf.clear();
        let mut tpl_guard = TplGuard(tpl_buf);
        let templates = &mut tpl_guard.0;
        #[derive(Clone, Copy)]
        struct TplKey {
            idx: usize,
            program: usize,
            size: [u32; 2],
            fpk: g31_bifrost::raster::ForwardPixels,
            instanced: bool,
            idvs_ok: bool,
            has_tex: bool,
            is_compact: bool,
        }
        let mut tpl_keys: [TplKey; 32] = [TplKey {
            idx: 0,
            program: 0,
            size: [0, 0],
            fpk: g31_bifrost::raster::ForwardPixels::Disabled,
            instanced: false,
            idvs_ok: false,
            has_tex: false,
            is_compact: false,
        }; 32];
        let mut tpl_len = 0usize;
        let mut tpl_hits = 0usize;
        let mut rec = [0u8; GEOMETRY_BYTES];
        let mut vs_stack = [0u32; 64];
        let mut fs_stack = [0u32; 64];
        let chain_one = |b: &mut [u8; GEOMETRY_BYTES],
                         i: usize,
                         job_index: &mut u32,
                         prev_tiler: &mut u32,
                         idvs_mask: &mut [u64; 16]| {
            let is_idvs = ((b[16] >> 1) & 0x7f) == g31_bifrost::JobType::IndexedVertex as u8;
            if defer_chain {
                if is_idvs && i < 1024 {
                    idvs_mask[i >> 6] |= 1u64 << (i & 63);
                }
                return;
            }
            let next = if i + 1 == count {
                0
            } else {
                addresses.geometry + ((i + 1) * GEOMETRY_BYTES) as u64
            };
            if is_idvs {
                *job_index += 1;
                let idx = *job_index;
                let h = (idx << 16) | ((g31_bifrost::JobType::IndexedVertex as u32) << 1) | 1;
                b[16..20].copy_from_slice(&h.to_le_bytes());
                b[20..24].copy_from_slice(&(*prev_tiler).to_le_bytes());
                b[24..32].copy_from_slice(&next.to_le_bytes());
                b[72..80].copy_from_slice(&context_gpu.to_le_bytes());
                *prev_tiler = idx;
            } else {
                let v_idx = *job_index + 1;
                let t_idx = *job_index + 2;
                *job_index = t_idx;
                let vh = (v_idx << 16) | ((g31_bifrost::JobType::Vertex as u32) << 1) | 1;
                let th = (t_idx << 16) | ((g31_bifrost::JobType::Tiler as u32) << 1) | 1;
                b[16..20].copy_from_slice(&vh.to_le_bytes());
                b[triangle::TILER_JOB + 16..triangle::TILER_JOB + 20]
                    .copy_from_slice(&th.to_le_bytes());
                let dep = (*prev_tiler << 16) | v_idx;
                b[triangle::TILER_JOB + 20..triangle::TILER_JOB + 24]
                    .copy_from_slice(&dep.to_le_bytes());
                b[triangle::TILER_JOB + 24..triangle::TILER_JOB + 32]
                    .copy_from_slice(&next.to_le_bytes());
                b[triangle::TILER_JOB + 72..triangle::TILER_JOB + 80]
                    .copy_from_slice(&context_gpu.to_le_bytes());
                *prev_tiler = t_idx;
            }
        };

        for i in range {
            let item = &self.draws[i];
            let (tex_table_off, ubuf_off) = aux_offs.get(i).copied().unwrap_or((None, None));
            let draw_uses_tls = item.program.fragment_config().tls_per_thread != 0;
            let save_template = !draw_uses_tls
                && i + 1 < range_end
                && templates.len() < tpl_keys.len()
                && self.draws[i + 1..(i + 64).min(range_end)]
                    .iter()
                    .any(|d| std::ptr::eq(d.program, item.program));
            let (triangle, state) = template(item, self.states[i]);
            let base_off = i * GEOMETRY_BYTES;
            let geometry = addresses
                .geometry
                .checked_add(base_off as u64)
                .ok_or_else(|| invalid("job address overflow"))?;
            let same_base_state = |a: &RasterState, b: &RasterState| -> bool {
                a.primitive == g31_bifrost::raster::Primitive::Triangles
                    && b.primitive == g31_bifrost::raster::Primitive::Triangles
                    && a.primitive_id == b.primitive_id
                    && a.instance_id == b.instance_id
                    && a.first_provoking == b.first_provoking
                    && a.viewport == b.viewport
                    && a.flip_y == b.flip_y
                    && a.depth_range == b.depth_range
                    && a.sample_mask == b.sample_mask
                    && a.alpha_to_coverage == b.alpha_to_coverage
                    && a.alpha_to_one == b.alpha_to_one
                    && a.multisample == b.multisample
                    && a.depth_bias == b.depth_bias
                    && a.flat_integer == b.flat_integer
                    && a.texel_extent == b.texel_extent
                    && !a.programmable_point_size
                    && !b.programmable_point_size
            };
            let same_fixed_state = |a: &RasterState, b: &RasterState| -> bool {
                same_base_state(a, b)
                    && a.stencil == b.stencil
                    && a.stencil_back == b.stencil_back
                    && a.blend == b.blend
                    && a.color_mask == b.color_mask
                    && a.depth == b.depth
            };
            let can_relax_fs = self.mode == SampleMode::Single
                && state.stencil_back.is_none_or(|b| state.stencil == Some(b))
                && state.depth_bias.is_none()
                && !state.alpha_to_coverage
                && !state.alpha_to_one
                && state.color_mask <= 15
                && (self.depth.is_some() || (state.depth.is_none() && state.stencil.is_none()))
                && !g31_bifrost::raster::ColorState {
                    blend: state.blend,
                    mask: state.color_mask,
                }
                .needs_shader();

            // General-shader fast clone path from L1-resident cold/FS templates.
            let cur_prog = item.program as *const Program as usize;
            let cur_mesh = lists.block(i).ok().and_then(|b| b.general_mesh);
            let cur_inst = cur_mesh.is_some_and(|m| m.instances > 1);
            let cur_is_compact = cur_mesh.is_some_and(|m| m.compact.is_some());
            let cur_idvs_ok = cur_mesh.is_some_and(|m| m.indices > 0 && m.idvs_aligned());
            let cur_fpk = self.forward_pixels(i);
            let wants_idvs =
                use_idvs(item.program, state.cull_front || state.cull_back) && cur_idvs_ok;
            if i > 0
                && !draw_uses_tls
                && item.program.is_general()
                && !item.program.fragment_reads_instance_id()
                && !item.program.writes_point_size()
                && let Some((tpl_pos, prev_idx, exact_fs)) = (last_tpl_hit < tpl_len)
                    .then(|| {
                        let k = &tpl_keys[last_tpl_hit];
                        (k.program == cur_prog
                            && k.size == item.triangle.size
                            && k.fpk == cur_fpk
                            && k.instanced == cur_inst
                            && k.idvs_ok == wants_idvs
                            && (!item.program.reads_instance_id()
                                || self.states[k.idx].instance_id == state.instance_id)
                            && (!k.is_compact || cur_is_compact)
                            && same_fixed_state(&self.states[k.idx], &state))
                        .then_some((last_tpl_hit, k.idx, true))
                    })
                    .flatten()
                    .or_else(|| {
                        tpl_keys[..tpl_len]
                            .iter()
                            .enumerate()
                            .rev()
                            .find(|(_, k)| {
                                k.program == cur_prog
                                    && k.size == item.triangle.size
                                    && k.fpk == cur_fpk
                                    && k.instanced == cur_inst
                                    && k.idvs_ok == wants_idvs
                                    && (!item.program.reads_instance_id()
                                        || self.states[k.idx].instance_id == state.instance_id)
                                    && (!k.is_compact || cur_is_compact)
                                    && same_fixed_state(&self.states[k.idx], &state)
                            })
                            .map(|(ti, k)| (ti, k.idx, true))
                    })
                    .or_else(|| {
                        can_relax_fs.then(|| {
                            tpl_keys[..tpl_len]
                                .iter()
                                .enumerate()
                                .rev()
                                .find(|(_, k)| {
                                    k.program == cur_prog
                                        && k.size == item.triangle.size
                                        && k.instanced == cur_inst
                                        && k.idvs_ok == wants_idvs
                                        && (!item.program.reads_instance_id()
                                            || self.states[k.idx].instance_id == state.instance_id)
                                        && (!k.is_compact || cur_is_compact)
                                        && same_base_state(&self.states[k.idx], &state)
                                        && !g31_bifrost::raster::ColorState {
                                            blend: self.states[k.idx].blend,
                                            mask: self.states[k.idx].color_mask,
                                        }
                                        .needs_shader()
                                })
                                .map(|(ti, k)| (ti, k.idx, false))
                        })?
                    })
            {
                last_tpl_hit = tpl_pos;
                tpl_hits += 1;
                let program = item.program;
                let multi_views = self.general_views(i);
                let prev_views = self.general_views(prev_idx);
                let view_count = multi_views.map_or(0, |v| v.len());
                if !super::raster::pair::matches_views(program, view_count) {
                    return Err(invalid("shader disagrees with paired texture table"));
                }
                let tpl = &templates[tpl_pos];
                rec[..448].copy_from_slice(&tpl[..448]);
                if !exact_fs {
                    rec[512..640].copy_from_slice(&tpl[512..640]);
                }
                rec[704..832].copy_from_slice(&tpl[704..832]);
                match program.interpolator_count() {
                    0 => (),
                    1 | 2 => rec[triangle::VARYING_BUFFERS..triangle::VARYING_BUFFERS + 64]
                        .copy_from_slice(
                            &tpl[triangle::VARYING_BUFFERS..triangle::VARYING_BUFFERS + 64],
                        ),
                    _ => rec[triangle::CLIP_BUFFERS..triangle::CLIP_BUFFERS + 128].copy_from_slice(
                        &tpl[triangle::CLIP_BUFFERS..triangle::CLIP_BUFFERS + 128],
                    ),
                }
                triangle::relocate_packed_general(
                    &mut rec,
                    geometry,
                    &state,
                    item.triangle.size,
                    program.interpolator_count(),
                );
                if !exact_fs {
                    let fpk = self.forward_pixels(i);
                    state
                        .reapply_cloned_fs(
                            &mut rec,
                            geometry,
                            program.may_discard(),
                            fpk,
                            quad_helpers(program),
                            program.fragment_config(),
                            self.target_formats[0],
                        )
                        .map_err(io::Error::other)?;
                }
                let mut vs_push_len = 0usize;
                let mut fs_push_len = 0usize;
                if program.uses_uniform_buffer() {
                    let ubuf_va = if let Some((pp, pl, pva)) = prev_ubuf
                        && pp == item.uniforms.as_ptr()
                        && pl == item.uniforms.len()
                    {
                        pva
                    } else {
                        let off = ubuf_off.ok_or_else(|| invalid("missing uniform buffer slot"))?;
                        let nbytes = item.uniforms.len() * 4;
                        // SAFETY: little-endian AArch64/x86_64; dst_slice has exact reserved size.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                item.uniforms.as_ptr().cast::<u8>(),
                                dst_slice.as_mut_ptr().add(off),
                                nbytes,
                            );
                        }
                        let va = addresses
                            .geometry
                            .checked_add(off as u64)
                            .ok_or_else(|| invalid("uniform buffer address overflow"))?;
                        prev_ubuf = Some((item.uniforms.as_ptr(), item.uniforms.len(), va));
                        va
                    };
                    let ubuf_key = UbufPushKey {
                        program: cur_prog,
                        ubuf_va,
                        size: item.triangle.size,
                        viewport: state.viewport,
                        depth_range: [
                            state.depth_range[0].to_bits(),
                            state.depth_range[1].to_bits(),
                        ],
                        flip_y: state.flip_y,
                        instance_id: state.instance_id,
                    };
                    if let Some((pk, pvs, pfs)) = prev_ubuf_push
                        && pk == ubuf_key
                    {
                        vs_push_len = pvs;
                        fs_push_len = pfs;
                    } else {
                        vs_push_len = program
                            .push_into_with_ubuf_for_instance(
                                ShaderStage::Vertex,
                                item.triangle.size,
                                item.uniforms,
                                ubuf_va,
                                state.instance_id,
                                &mut vs_stack,
                            )
                            .map_err(io::Error::other)?;
                        fs_push_len = program
                            .push_into_with_ubuf(
                                ShaderStage::Fragment,
                                item.triangle.size,
                                item.uniforms,
                                ubuf_va,
                                &mut fs_stack,
                            )
                            .map_err(io::Error::other)?;
                        state.patch_vs_push(&mut vs_stack[..vs_push_len], item.triangle.size);
                        program.fragment_config().patch_fs_push(
                            &mut fs_stack[..fs_push_len],
                            item.triangle.size[1],
                            state.flip_y,
                        );
                        prev_ubuf_push = Some((ubuf_key, vs_push_len, fs_push_len));
                    }
                    if vs_push_len > 0 {
                        rec[112..120]
                            .copy_from_slice(&(geometry + triangle::VS_PUSH as u64).to_le_bytes());
                    }
                    if fs_push_len > 0 {
                        rec[368..376]
                            .copy_from_slice(&(geometry + triangle::FS_PUSH as u64).to_le_bytes());
                    }
                } else if item.uniforms != self.draws[prev_idx].uniforms {
                    prev_ubuf_push = None;
                    vs_push_len = program
                        .push_into_for_instance(
                            ShaderStage::Vertex,
                            item.triangle.size,
                            item.uniforms,
                            state.instance_id,
                            &mut vs_stack,
                        )
                        .map_err(io::Error::other)?;
                    fs_push_len = program
                        .push_into(
                            ShaderStage::Fragment,
                            item.triangle.size,
                            item.uniforms,
                            &mut fs_stack,
                        )
                        .map_err(io::Error::other)?;
                    state.patch_vs_push(&mut vs_stack[..vs_push_len], item.triangle.size);
                    program.fragment_config().patch_fs_push(
                        &mut fs_stack[..fs_push_len],
                        item.triangle.size[1],
                        state.flip_y,
                    );
                    if vs_push_len > 0 {
                        rec[112..120]
                            .copy_from_slice(&(geometry + triangle::VS_PUSH as u64).to_le_bytes());
                    }
                    if fs_push_len > 0 {
                        rec[368..376]
                            .copy_from_slice(&(geometry + triangle::FS_PUSH as u64).to_le_bytes());
                    }
                }
                if let Some(views) = multi_views {
                    let same_views = prev_views.is_some_and(|pv| {
                        pv.len() == views.len()
                            && pv.iter().zip(views).all(|(a, b)| {
                                a.mapping.gpu_va == b.mapping.gpu_va
                                    && a.mapping.handle == b.mapping.handle
                                    && a.mapping.generation == b.mapping.generation
                                    && a.sampler == b.sampler
                                    && a.params == b.params
                            })
                    });
                    if !same_views {
                        if !strict_audit()
                            && views.len() == 1
                            && super::raster::pair::ordinary(views[0])
                        {
                            let va = views[0].mapping.gpu_va;
                            rec[352..360].copy_from_slice(&va.to_le_bytes());
                            let sampler = va
                                .checked_add(32)
                                .ok_or_else(|| invalid("sampler pointer overflow"))?;
                            rec[360..368].copy_from_slice(&sampler.to_le_bytes());
                        } else {
                            let off = tex_table_off
                                .ok_or_else(|| invalid("missing general sampler table slot"))?;
                            let descs = super::raster::pair::multi_descriptors(
                                views,
                                self.texture_features,
                            )?;
                            let table = g31_bifrost::texture::pair::encode_multi_table(&descs)
                                .map_err(io::Error::other)?;
                            dst_slice[off..off + g31_bifrost::texture::pair::MULTI_TABLE_BYTES]
                                .copy_from_slice(&table);
                            let table_va = addresses
                                .geometry
                                .checked_add(off as u64)
                                .ok_or_else(|| invalid("sampler table address overflow"))?;
                            g31_bifrost::texture::pair::bind_multi_table(
                                &mut rec,
                                table_va,
                                descs.len(),
                            )
                            .map_err(io::Error::other)?;
                        }
                    }
                }
                let external_va = mesh_slices
                    .get(i)
                    .and_then(|o| o.as_ref())
                    .map(|(bo, off)| bo.gpu_va() + *off);
                let idvs_va = if wants_idvs {
                    let code_va = addresses
                        .code
                        .checked_add(self.offsets[i])
                        .ok_or_else(|| invalid("shader code address overflow"))?;
                    let (pw, vw) = program.idvs_wide();
                    program
                        .idvs_entries()
                        .map(|(p, v)| (code_va + p as u64, code_va + v as u64, pw, vw))
                } else {
                    None
                };
                if !exact_fs && save_template {
                    templates.push(rec);
                    tpl_keys[tpl_len] = TplKey {
                        idx: i,
                        program: cur_prog,
                        size: item.triangle.size,
                        fpk: cur_fpk,
                        instanced: cur_inst,
                        idvs_ok: wants_idvs,
                        has_tex: self.textures[i].is_some(),
                        is_compact: tpl_keys[tpl_pos].is_compact,
                    };
                    tpl_len += 1;
                }
                lists.block(i)?.bind_cloned(
                    &mut rec,
                    geometry,
                    addresses.geometry,
                    idvs_va,
                    external_va,
                )?;
                chain_one(&mut rec, i, &mut job_index, &mut prev_tiler, &mut idvs_mask);
                dst_slice[base_off..base_off + 448].copy_from_slice(&rec[..448]);
                if !exact_fs {
                    dst_slice[base_off + 512..base_off + 592].copy_from_slice(&rec[512..592]);
                }
                dst_slice[base_off + 704..base_off + 832].copy_from_slice(&rec[704..832]);
                match item.program.interpolator_count() {
                    0 => (),
                    1 | 2 => {
                        dst_slice[base_off + triangle::VARYING_BUFFERS
                            ..base_off + triangle::VARYING_BUFFERS + 64]
                            .copy_from_slice(
                                &rec[triangle::VARYING_BUFFERS..triangle::VARYING_BUFFERS + 64],
                            );
                    }
                    _ => {
                        dst_slice[base_off + triangle::CLIP_BUFFERS
                            ..base_off + triangle::CLIP_BUFFERS + 128]
                            .copy_from_slice(
                                &rec[triangle::CLIP_BUFFERS..triangle::CLIP_BUFFERS + 128],
                            );
                    }
                }
                if let Some(m) = cur_mesh {
                    if m.instances > 1 || m.direct.is_some() {
                        let vd_len = if m.instances > 1 {
                            192
                        } else {
                            m.direct.map_or(64, |d| (usize::from(d.count) + 1) * 16)
                        };
                        dst_slice[base_off + triangle::VARYING_DATA
                            ..base_off + triangle::VARYING_DATA + vd_len]
                            .copy_from_slice(
                                &rec[triangle::VARYING_DATA..triangle::VARYING_DATA + vd_len],
                            );
                        let (table, len) = if m.attrs > 4 {
                            (triangle::EXTENDED_VERTICES, 64)
                        } else {
                            (triangle::EXTENDED_INPUT, 32)
                        };
                        dst_slice[base_off + table..base_off + table + len]
                            .copy_from_slice(&rec[table..table + len]);
                    } else if m.compact.is_some() {
                        let (table, len) = if m.attrs > 4 {
                            (triangle::EXTENDED_VERTICES, 64)
                        } else {
                            (triangle::EXTENDED_INPUT, 32)
                        };
                        dst_slice[base_off + table..base_off + table + len]
                            .copy_from_slice(&rec[table..table + len]);
                    }
                }
                if vs_push_len > 0 {
                    let n = vs_push_len.min(64);
                    // SAFETY: little-endian AArch64/x86_64; `VS_PUSH + 256 <= GEOMETRY_BYTES`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            vs_stack.as_ptr().cast::<u8>(),
                            dst_slice.as_mut_ptr().add(base_off + triangle::VS_PUSH),
                            n * 4,
                        );
                    }
                }
                if fs_push_len > 0 {
                    let n = fs_push_len.min(64);
                    // SAFETY: little-endian AArch64/x86_64; `FS_PUSH + 256 <= GEOMETRY_BYTES`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            fs_stack.as_ptr().cast::<u8>(),
                            dst_slice.as_mut_ptr().add(base_off + triangle::FS_PUSH),
                            n * 4,
                        );
                    }
                }
                continue;
            }

            // Non-general fast clone path from L1-resident cold/FS templates.
            if i > 0
                && !draw_uses_tls
                && !item.program.is_general()
                && self.secondary.get(i).copied().flatten().is_none()
                && self.extra.get(i).copied().flatten().is_none()
                && !use_idvs(item.program, state.cull_front || state.cull_back)
                && !item.program.reads_instance_id()
                && !item.program.writes_point_size()
                && !item.program.restores_depth()
                && !self.textures[i].is_some_and(|t| {
                    t.texels().is_some() || t.plane().is_some_and(|p| p.depth_pair)
                })
                && let Some((tpl_pos, prev_idx, exact_fs)) = tpl_keys[..tpl_len]
                    .iter()
                    .enumerate()
                    .rev()
                    .find(|(_, k)| {
                        k.program == cur_prog
                            && k.size == item.triangle.size
                            && k.has_tex == self.textures[i].is_some()
                            && k.fpk == cur_fpk
                            && k.instanced == cur_inst
                            && (!k.is_compact || cur_is_compact)
                            && self.secondary.get(k.idx).copied().flatten().is_none()
                            && self.extra.get(k.idx).copied().flatten().is_none()
                            && !self.textures[k.idx].is_some_and(|t| {
                                t.texels().is_some() || t.plane().is_some_and(|pl| pl.depth_pair)
                            })
                            && same_fixed_state(&self.states[k.idx], &state)
                    })
                    .map(|(ti, k)| (ti, k.idx, true))
                    .or_else(|| {
                        can_relax_fs.then(|| {
                            tpl_keys[..tpl_len]
                                .iter()
                                .enumerate()
                                .rev()
                                .find(|(_, k)| {
                                    k.program == cur_prog
                                        && k.size == item.triangle.size
                                        && k.has_tex == self.textures[i].is_some()
                                        && k.instanced == cur_inst
                                        && (!k.is_compact || cur_is_compact)
                                        && self.secondary.get(k.idx).copied().flatten().is_none()
                                        && self.extra.get(k.idx).copied().flatten().is_none()
                                        && !self.textures[k.idx].is_some_and(|t| {
                                            t.texels().is_some()
                                                || t.plane().is_some_and(|pl| pl.depth_pair)
                                        })
                                        && same_base_state(&self.states[k.idx], &state)
                                        && !g31_bifrost::raster::ColorState {
                                            blend: self.states[k.idx].blend,
                                            mask: self.states[k.idx].color_mask,
                                        }
                                        .needs_shader()
                                })
                                .map(|(ti, k)| (ti, k.idx, false))
                        })?
                    })
            {
                let tpl = &templates[tpl_pos];
                if exact_fs {
                    rec[..448].copy_from_slice(&tpl[..448]);
                    rec[704..832].copy_from_slice(&tpl[704..832]);
                    match item.program.interpolator_count() {
                        0 => (),
                        1 | 2 => rec[triangle::VARYING_BUFFERS..triangle::VARYING_BUFFERS + 64]
                            .copy_from_slice(
                                &tpl[triangle::VARYING_BUFFERS..triangle::VARYING_BUFFERS + 64],
                            ),
                        _ => rec[triangle::CLIP_BUFFERS..triangle::CLIP_BUFFERS + 128]
                            .copy_from_slice(
                                &tpl[triangle::CLIP_BUFFERS..triangle::CLIP_BUFFERS + 128],
                            ),
                    }
                } else {
                    rec.copy_from_slice(tpl);
                }
                triangle::relocate_packed_scissor(&mut rec, geometry, &state, item.triangle.size);
                if !exact_fs {
                    let fpk = self.forward_pixels(i);
                    state
                        .reapply_cloned_fs(
                            &mut rec,
                            geometry,
                            item.program.may_discard(),
                            fpk,
                            quad_helpers(item.program),
                            item.program.fragment_config(),
                            self.target_formats[0],
                        )
                        .map_err(io::Error::other)?;
                }
                let mut vs_push_len = 0usize;
                let mut fs_push_len = 0usize;
                if item.uniforms != self.draws[prev_idx].uniforms {
                    prev_ubuf_push = None;
                    vs_push_len = item
                        .program
                        .push_into(
                            ShaderStage::Vertex,
                            item.triangle.size,
                            item.uniforms,
                            &mut vs_stack,
                        )
                        .map_err(io::Error::other)?;
                    fs_push_len = item
                        .program
                        .push_into(
                            ShaderStage::Fragment,
                            item.triangle.size,
                            item.uniforms,
                            &mut fs_stack,
                        )
                        .map_err(io::Error::other)?;
                    state.patch_vs_push(&mut vs_stack[..vs_push_len], item.triangle.size);
                    item.program.fragment_config().patch_fs_push(
                        &mut fs_stack[..fs_push_len],
                        item.triangle.size[1],
                        self.states[i].flip_y,
                    );
                    if vs_push_len > 0 {
                        rec[112..120]
                            .copy_from_slice(&(geometry + triangle::VS_PUSH as u64).to_le_bytes());
                    }
                    if fs_push_len > 0 {
                        rec[368..376]
                            .copy_from_slice(&(geometry + triangle::FS_PUSH as u64).to_le_bytes());
                    }
                }
                if let (Some(cur), Some(prev)) = (self.textures[i], self.textures[prev_idx])
                    && cur.mapping.gpu_va != prev.mapping.gpu_va
                {
                    let va = cur.mapping.gpu_va;
                    rec[352..360].copy_from_slice(&va.to_le_bytes());
                    let sampler = va
                        .checked_add(32)
                        .ok_or_else(|| invalid("sampler pointer overflow"))?;
                    rec[360..368].copy_from_slice(&sampler.to_le_bytes());
                }
                if !exact_fs && save_template {
                    templates.push(rec);
                    tpl_keys[tpl_len] = TplKey {
                        idx: i,
                        program: cur_prog,
                        size: item.triangle.size,
                        fpk: cur_fpk,
                        instanced: cur_inst,
                        idvs_ok: wants_idvs,
                        has_tex: self.textures[i].is_some(),
                        is_compact: tpl_keys[tpl_pos].is_compact,
                    };
                    tpl_len += 1;
                }
                let external_va = mesh_slices
                    .get(i)
                    .and_then(|o| o.as_ref())
                    .map(|(bo, off)| bo.gpu_va() + *off);
                lists.block(i)?.bind_cloned(
                    &mut rec,
                    geometry,
                    addresses.geometry,
                    None,
                    external_va,
                )?;
                chain_one(&mut rec, i, &mut job_index, &mut prev_tiler, &mut idvs_mask);
                dst_slice[base_off..base_off + 448].copy_from_slice(&rec[..448]);
                if !exact_fs {
                    dst_slice[base_off + 512..base_off + 592].copy_from_slice(&rec[512..592]);
                }
                dst_slice[base_off + 704..base_off + 832].copy_from_slice(&rec[704..832]);
                match item.program.interpolator_count() {
                    0 => (),
                    1 | 2 => {
                        dst_slice[base_off + triangle::VARYING_BUFFERS
                            ..base_off + triangle::VARYING_BUFFERS + 64]
                            .copy_from_slice(
                                &rec[triangle::VARYING_BUFFERS..triangle::VARYING_BUFFERS + 64],
                            );
                    }
                    _ => {
                        dst_slice[base_off + triangle::CLIP_BUFFERS
                            ..base_off + triangle::CLIP_BUFFERS + 128]
                            .copy_from_slice(
                                &rec[triangle::CLIP_BUFFERS..triangle::CLIP_BUFFERS + 128],
                            );
                    }
                }
                if let Some(m) = cur_mesh {
                    if m.instances > 1 || m.direct.is_some() {
                        let vd_len = if m.instances > 1 {
                            192
                        } else {
                            m.direct.map_or(64, |d| (usize::from(d.count) + 1) * 16)
                        };
                        dst_slice[base_off + triangle::VARYING_DATA
                            ..base_off + triangle::VARYING_DATA + vd_len]
                            .copy_from_slice(
                                &rec[triangle::VARYING_DATA..triangle::VARYING_DATA + vd_len],
                            );
                        let (table, len) = if m.attrs > 4 {
                            (triangle::EXTENDED_VERTICES, 64)
                        } else {
                            (triangle::EXTENDED_INPUT, 32)
                        };
                        dst_slice[base_off + table..base_off + table + len]
                            .copy_from_slice(&rec[table..table + len]);
                    } else if m.compact.is_some() {
                        let (table, len) = if m.attrs > 4 {
                            (triangle::EXTENDED_VERTICES, 64)
                        } else {
                            (triangle::EXTENDED_INPUT, 32)
                        };
                        dst_slice[base_off + table..base_off + table + len]
                            .copy_from_slice(&rec[table..table + len]);
                    }
                }
                if vs_push_len > 0 {
                    let n = vs_push_len.min(64);
                    // SAFETY: little-endian AArch64/x86_64; `VS_PUSH + 256 <= GEOMETRY_BYTES`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            vs_stack.as_ptr().cast::<u8>(),
                            dst_slice.as_mut_ptr().add(base_off + triangle::VS_PUSH),
                            n * 4,
                        );
                    }
                }
                if fs_push_len > 0 {
                    let n = fs_push_len.min(64);
                    // SAFETY: little-endian AArch64/x86_64; `FS_PUSH + 256 <= GEOMETRY_BYTES`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            fs_stack.as_ptr().cast::<u8>(),
                            dst_slice.as_mut_ptr().add(base_off + triangle::FS_PUSH),
                            n * 4,
                        );
                    }
                }
                tpl_hits += 1;
                continue;
            }

            // Cold draw path: encode into L1-resident `rec`, save template, chain, and stream to BO.
            let links = if self.blends.is_empty() {
                [None; 8]
            } else {
                self.links(i, addresses.code)?.0
            };
            let program = item.program;
            let secondary = self.secondary.get(i).copied().flatten();
            let multi_views = self.general_views(i);
            let view_count = if program.is_general() {
                multi_views.map_or(0, |v| v.len())
            } else {
                usize::from(self.textures[i].is_some()) + usize::from(secondary.is_some())
            };
            if !super::raster::pair::matches_views(program, view_count) {
                return Err(invalid("shader disagrees with paired texture table"));
            }
            let ubuf_va = if let Some(off) = ubuf_off {
                if let Some((pp, pl, pva)) = prev_ubuf
                    && pp == item.uniforms.as_ptr()
                    && pl == item.uniforms.len()
                {
                    pva
                } else {
                    let nbytes = item.uniforms.len() * 4;
                    // SAFETY: little-endian target; dst_slice has exact reserved capacity.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            item.uniforms.as_ptr().cast::<u8>(),
                            dst_slice.as_mut_ptr().add(off),
                            nbytes,
                        );
                    }
                    let va = addresses
                        .geometry
                        .checked_add(off as u64)
                        .ok_or_else(|| invalid("uniform buffer address overflow"))?;
                    prev_ubuf = Some((item.uniforms.as_ptr(), item.uniforms.len(), va));
                    va
                }
            } else {
                0
            };
            if program.polygon_input() {
                return Err(invalid("missing or unexpected polygon stream"));
            }
            if strict_audit() {
                vertex_bindings(program, &state)?;
            }
            let texels = self.textures[i]
                .and_then(TextureInfo::texels)
                .map(|b| b.prepare())
                .transpose()?;
            if program.texel_count_slot().is_some() != texels.is_some()
                || program.size_only() && self.textures[i].is_some()
            {
                return Err(invalid("buffer sampler and texel source disagree"));
            }
            let vs_vec;
            let fs_vec;
            let simple_push = state.texel_extent.is_none()
                && !program.fragment_reads_instance_id()
                && texels.is_none()
                && state.primitive_id == 0
                && program.has_fast_push();
            let (vertex_push, fragment_push): (&[u32], &[u32]) = if simple_push {
                prev_ubuf_push = None;
                let (vl, fl) = if program.uses_uniform_buffer() {
                    (
                        program
                            .push_into_with_ubuf_for_instance(
                                ShaderStage::Vertex,
                                item.triangle.size,
                                item.uniforms,
                                ubuf_va,
                                state.instance_id,
                                &mut vs_stack,
                            )
                            .map_err(io::Error::other)?,
                        program
                            .push_into_with_ubuf(
                                ShaderStage::Fragment,
                                item.triangle.size,
                                item.uniforms,
                                ubuf_va,
                                &mut fs_stack,
                            )
                            .map_err(io::Error::other)?,
                    )
                } else {
                    (
                        program
                            .push_into_for_instance(
                                ShaderStage::Vertex,
                                item.triangle.size,
                                item.uniforms,
                                state.instance_id,
                                &mut vs_stack,
                            )
                            .map_err(io::Error::other)?,
                        program
                            .push_into(
                                ShaderStage::Fragment,
                                item.triangle.size,
                                item.uniforms,
                                &mut fs_stack,
                            )
                            .map_err(io::Error::other)?,
                    )
                };
                (&vs_stack[..vl], &fs_stack[..fl])
            } else {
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
                        if program.uses_uniform_buffer() {
                            let mut buf = [0u32; 64];
                            let n = program
                                .push_into_with_ubuf_for_instance(
                                    ShaderStage::Vertex,
                                    item.triangle.size,
                                    item.uniforms,
                                    ubuf_va,
                                    state.instance_id,
                                    &mut buf,
                                )
                                .map_err(io::Error::other)?;
                            return Ok(buf[..n].to_vec());
                        }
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
                    if program.uses_uniform_buffer() {
                        return item
                            .program
                            .push_with_ubuf(stage, item.triangle.size, item.uniforms, ubuf_va)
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
                vs_vec = push(ShaderStage::Vertex)?;
                fs_vec = push(ShaderStage::Fragment)?;
                (&vs_vec[..], &fs_vec[..])
            };
            let code = addresses
                .code
                .checked_add(self.offsets[i])
                .ok_or_else(|| invalid("code address overflow"))?;
            let stages = triangle::Stages {
                code: item.program.code(),
                fragment_entry: item.program.fragment_entry(),
                vertex_push,
                fragment_push,
                varying: program.interpolator_count() == 1
                    && program.clip_distance_mask() == 0
                    && !program.is_general(),
            };
            let draw_addrs = Addresses {
                code,
                geometry,
                ..addresses
            };
            triangle
                .encode_linked_geometry_into_opt(
                    &mut rec,
                    draw_addrs,
                    features,
                    stages,
                    self.mode,
                    heap_bytes,
                    true,
                    i == 0,
                )
                .map_err(io::Error::other)?;
            if i == 0
                && let Some(frag) = fragment_out.as_deref_mut()
            {
                let part = &mut frag[..self.fragment_bytes()];
                let color_bytes = if self.color_layout.is_afbc() {
                    self.output_bytes
                } else {
                    self.output_bytes * u64::from(self.mode.color_planes())
                };
                if let Some(depth) = self.depth {
                    depth.frame_with_store_bytes_format(
                        item.triangle,
                        self.order,
                        self.mode,
                        self.color_layout,
                        self.target_formats[0],
                        color_bytes,
                        addresses,
                        part,
                        self.store_zs,
                    )?;
                } else {
                    super::raster::encode_color_frame_bytes_format(
                        item.triangle,
                        self.order,
                        self.mode,
                        self.color_layout,
                        self.target_formats[0],
                        color_bytes,
                        addresses,
                        part,
                    )?;
                }
                if let Some([tx0, ty0, tx1, ty1]) = self.tile_bounds
                    && self.mode == SampleMode::Single
                {
                    g31_bifrost::set_fragment_tile_bounds(
                        part,
                        item.triangle.size,
                        [tx0, ty0],
                        [tx1, ty1],
                    )
                    .map_err(io::Error::other)?;
                }
            }
            let geom = &mut rec;
            if program.is_general() {
                let streams = program.interpolator_count();
                if streams > 0 {
                    let words = program.flat_mask();
                    triangle::bind_general_streams_in_place(geom, geometry, streams, words)
                        .map_err(io::Error::other)?;
                }
                if program.may_discard() {
                    triangle::apply_discard_in_place(geom);
                }
            } else if item.program.clip_distance_mask() != 0 {
                triangle::bind_clip_streams_in_place(
                    geom,
                    geometry,
                    item.program.interpolator_count(),
                )
                .map_err(io::Error::other)?;
            } else {
                if program.interpolator_count() > 1 {
                    triangle::bind_smooth_streams_in_place(
                        geom,
                        geometry,
                        program.interpolator_count(),
                    )
                    .map_err(io::Error::other)?;
                }
                if program.may_discard() {
                    triangle::apply_discard_in_place(geom);
                }
            }
            if program.writes_point_size() {
                triangle::bind_point_size_in_place(geom, geometry).map_err(io::Error::other)?;
            }
            if program.output_mask() & !1 != 0 {
                return Err(invalid("multiple shader outputs require MRT routing"));
            }
            if strict_audit() {
                state
                    .apply_linked_target_format(
                        geom,
                        item.triangle.size,
                        self.depth.is_some(),
                        &links,
                        self.target_formats[0],
                    )
                    .map_err(io::Error::other)?;
            } else {
                state
                    .apply_linked_trusted_target_format(
                        geom,
                        item.triangle.size,
                        self.depth.is_some(),
                        &links,
                        self.target_formats[0],
                    )
                    .map_err(io::Error::other)?;
            }
            if program.is_general() {
                let integers = program.integer_inputs();
                let attr_count = program.general_attributes().len();
                if lists.blocks[i].general_mesh.is_some() {
                    triangle::bind_general_input_table(geom, geometry, attr_count, integers)
                        .map_err(io::Error::other)?;
                } else {
                    if attr_count > 4 {
                        return Err(invalid("unpacked general draw exceeds 4 attributes"));
                    }
                    let mut rows = [[[0.0f32; 4]; 3]; 4];
                    for v in 0..3 {
                        rows[0][v] = [
                            item.triangle.points[v][0],
                            item.triangle.points[v][1],
                            self.states[i].position_z.map_or(0.0, |z| z[v]),
                            self.states[i].position_w.map_or(1.0, |w| w[v]),
                        ];
                    }
                    if attr_count > 1 {
                        let attrs = self
                            .extra
                            .get(i)
                            .copied()
                            .flatten()
                            .ok_or_else(|| invalid("unbound general attributes"))?;
                        rows[1..attr_count].copy_from_slice(&attrs[..(attr_count - 1)]);
                    }
                    triangle::bind_general_inputs(geom, geometry, &rows[..attr_count], integers)
                        .map_err(io::Error::other)?;
                }
            } else if program.four_attributes().is_some() {
                let attrs = self
                    .extra
                    .get(i)
                    .copied()
                    .flatten()
                    .ok_or_else(|| invalid("unbound additional attributes"))?;
                triangle::bind_four_inputs(geom, geometry, attrs).map_err(io::Error::other)?;
            }
            if let Some(view) = texels {
                let slot = program
                    .texel_count_slot()
                    .ok_or_else(|| invalid("missing buffer size push"))?;
                view.bind(geom, geometry, slot).map_err(io::Error::other)?;
            } else if program.is_general()
                && let Some(views) = multi_views
            {
                if !strict_audit() && views.len() == 1 && super::raster::pair::ordinary(views[0]) {
                    let va = views[0].mapping.gpu_va;
                    geom[352..360].copy_from_slice(&va.to_le_bytes());
                    let sampler = va
                        .checked_add(32)
                        .ok_or_else(|| invalid("sampler pointer overflow"))?;
                    geom[360..368].copy_from_slice(&sampler.to_le_bytes());
                    geom[520..524].copy_from_slice(&0x10001u32.to_le_bytes());
                } else {
                    let off = tex_table_off
                        .ok_or_else(|| invalid("missing general sampler table slot"))?;
                    let descs =
                        super::raster::pair::multi_descriptors(views, self.texture_features)?;
                    let table = g31_bifrost::texture::pair::encode_multi_table(&descs)
                        .map_err(io::Error::other)?;
                    dst_slice[off..off + g31_bifrost::texture::pair::MULTI_TABLE_BYTES]
                        .copy_from_slice(&table);
                    let table_va = addresses
                        .geometry
                        .checked_add(off as u64)
                        .ok_or_else(|| invalid("sampler table address overflow"))?;
                    g31_bifrost::texture::pair::bind_multi_table(geom, table_va, descs.len())
                        .map_err(io::Error::other)?;
                }
            } else if let Some(&second) = secondary {
                let views = super::raster::pair::descriptors(
                    self.textures[i].ok_or_else(|| invalid("missing primary sampled image"))?,
                    second,
                    self.texture_features,
                )?;
                g31_bifrost::texture::pair::bind(geom, geometry, &views)
                    .map_err(io::Error::other)?;
            } else if let Some(info) = self.textures[i] {
                let texture = info.mapping;
                let depth_pair = info.plane().is_some_and(|p| p.depth_pair);
                if depth_pair != item.program.restores_depth() {
                    return Err(invalid("mismatched depth-restore program, views or tests"));
                }
                if depth_pair {
                    RasterState::apply_depth_restore(geom);
                }
                if item.program.sampler().is_none() {
                    return Err(invalid("unexpected texture binding"));
                }
                super::TextureTable::new(depth_pair, Some(item.program))
                    .bind(geom, texture.gpu_va)?;
            }
            let idvs = if use_idvs(program, state.cull_front || state.cull_back) {
                let (pw, vw) = program.idvs_wide();
                program
                    .idvs_entries()
                    .map(|(p, v)| (code + p as u64, code + v as u64, pw, vw))
            } else {
                None
            };
            let fpk = self.forward_pixels(i);
            fpk.apply_shader_target_format(
                &state,
                geom,
                quad_helpers(program),
                self.target_formats[0],
            )
            .map_err(io::Error::other)?;
            if fpk != g31_bifrost::raster::ForwardPixels::Disabled {
                let p = u32::from_le_bytes(
                    geom[triangle::FS + 16..triangle::FS + 20]
                        .try_into()
                        .unwrap(),
                );
                let patched = match fpk {
                    g31_bifrost::raster::ForwardPixels::Clear
                        if state.stencil.is_none()
                            && state.color_mask == 15
                            && state.scissor.is_none() =>
                    {
                        (p & !(0x3f << 19)) | (1 << 19) | (1 << 20) | (2 << 21) | (2 << 23)
                    }
                    g31_bifrost::raster::ForwardPixels::Replace
                    | g31_bifrost::raster::ForwardPixels::BeKilled
                        if state.depth.is_none() && state.stencil.is_none() =>
                    {
                        (p & !(0xf << 21)) | (2 << 21) | (2 << 23)
                    }
                    _ => p,
                };
                if patched != p {
                    geom[triangle::FS + 16..triangle::FS + 20]
                        .copy_from_slice(&patched.to_le_bytes());
                }
                if matches!(
                    state.blend,
                    g31_bifrost::raster::BlendMode::Replace
                        | g31_bifrost::raster::BlendMode::SrcAlpha
                ) && !state.alpha_to_coverage
                {
                    let ms = u32::from_le_bytes(
                        geom[triangle::FS + 32..triangle::FS + 36]
                            .try_into()
                            .unwrap(),
                    );
                    geom[triangle::FS + 32..triangle::FS + 36]
                        .copy_from_slice(&(ms | (3 << 22)).to_le_bytes());
                }
            }
            program.fragment_config().apply(geom);
            program
                .fragment_config()
                .apply_window(geom, item.triangle.size[1], state.flip_y);
            if draw_uses_tls && let Some((at, encoded)) = tls_desc {
                geom[at..at + 32].copy_from_slice(&encoded);
            }
            // Save template before `bind` so both IDVS and non-IDVS general draws
            // can clone from the canonical pre-IDVS record layout.
            let pre_bind_tpl = if save_template && idvs.is_some() {
                Some(*geom)
            } else {
                None
            };
            let external_va = mesh_slices
                .get(i)
                .and_then(|o| o.as_ref())
                .map(|(bo, off)| bo.gpu_va() + *off);
            lists
                .block(i)?
                .bind(geom, geometry, addresses.geometry, lists, idvs, external_va)?;
            if let Some(tpl) = pre_bind_tpl {
                templates.push(tpl);
                tpl_keys[tpl_len] = TplKey {
                    idx: i,
                    program: cur_prog,
                    size: item.triangle.size,
                    fpk: cur_fpk,
                    instanced: cur_inst,
                    idvs_ok: wants_idvs,
                    has_tex: self.textures[i].is_some(),
                    is_compact: cur_is_compact,
                };
                tpl_len += 1;
            } else if save_template {
                templates.push(*geom);
                tpl_keys[tpl_len] = TplKey {
                    idx: i,
                    program: cur_prog,
                    size: item.triangle.size,
                    fpk: cur_fpk,
                    instanced: cur_inst,
                    idvs_ok: wants_idvs,
                    has_tex: self.textures[i].is_some(),
                    is_compact: cur_is_compact,
                };
                tpl_len += 1;
            }
            chain_one(geom, i, &mut job_index, &mut prev_tiler, &mut idvs_mask);
            if i == 0 {
                dst_slice[base_off..base_off + GEOMETRY_BYTES].copy_from_slice(geom);
            } else {
                dst_slice[base_off..base_off + triangle::CONTEXT]
                    .copy_from_slice(&geom[..triangle::CONTEXT]);
                dst_slice[base_off + triangle::VS_PUSH..base_off + GEOMETRY_BYTES]
                    .copy_from_slice(&geom[triangle::VS_PUSH..]);
            }
        }
        Ok((tpl_hits, tpl_len, job_index, prev_tiler, idvs_mask))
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
            .ok_or_else(|| invalid("tiler context address overflow"))?;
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
                    .ok_or_else(|| invalid("indirect draw requires a geometry stream"))?;
                let push = bank
                    .gpu_va
                    .checked_add(offset.into())
                    .ok_or_else(|| invalid("invalid indirect VS push VA"))?;
                self.states[i]
                    .validate_mrt_storage_formats(
                        geometry,
                        &mrt.routes[i][..mrt.frame.count],
                        &links,
                        &self.target_formats,
                        Some(push),
                        self.tls_for(i, mappings[0])?,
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
                    .validate_mrt_storage_formats(
                        geometry,
                        &mrt.routes[i][..mrt.frame.count],
                        &links,
                        &self.target_formats,
                        None,
                        self.tls_for(i, mappings[0])?,
                    )
                    .map_err(io::Error::other)?;
            } else {
                self.states[i]
                    .validate_linked_with_config_target_format(
                        geometry,
                        &links,
                        program.fragment_config(),
                        self.target_formats[0],
                    )
                    .map_err(io::Error::other)?;
            }
            self.states[i]
                .validate_samples(geometry, self.mode)
                .map_err(io::Error::other)?;
            self.forward_pixels(i)
                .validate_shader_with_config_target_format(
                    &self.states[i],
                    geometry,
                    self.mode,
                    program.may_discard(),
                    program.restores_depth(),
                    quad_helpers(program),
                    program.fragment_config(),
                    self.target_formats[0],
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
                multi_textures: if self.draws[i].program.is_general() {
                    self.general_views(i)
                } else {
                    None
                },
                multi_table_off: image.multi_table_offs.get(i).copied().flatten(),
                ubuf_off: image.ubuf_offs.get(i).copied().flatten(),
                texel_extent: self.states[i].texel_extent,
                fetch: self.stream.and_then(|s| s.fetch(i)),
                polygon: self.polygon(i),
                indirect,
                blends,
                vertices: self.states[i].primitive.vertices(),
                programmable: self.states[i].programmable_point_size,
            });
        }
        let (space, mut vertex, mut fragment) = batch_graph(
            mappings,
            &records,
            (offset, fragment),
            self.output_offset,
            self.output_bytes,
            self.color_layout,
            self.target_formats,
            self.depth,
            self.store_zs,
            self.mode,
            self.mrt.map(|m| &m.frame),
            self.texture_features,
            self.suballocated,
            self.forward.bands.is_some(),
        )?;
        self.reference_tls(image, mappings[0], &mut vertex, &mut fragment)?;
        Ok((space, vertex, fragment))
    }
    fn fragment_bytes(&self) -> usize {
        CLEAR_BYTES
            + 64 * (usize::from(self.depth.is_some() && self.store_zs)
                + self.mrt.map_or(0, |m| m.frame.count - 1))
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
        plan.prepare_tls(self.info())?;
        self.execute(&plan, dst, inputs, texture.as_slice(), None, None)
    }

    /// Execute mixed textured and solid triangles in order. One full color
    /// clear and an optional depth clear apply to the entire pass. All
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
        self.submit_raster_at_opts(
            draws,
            dst,
            offset,
            bgra,
            depth,
            inputs,
            external,
            mode,
            mrt,
            forward,
            &[],
            &[],
            true,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "The direct vertex BO must accompany its reserved target through both JM slots"
    )]
    pub(super) fn submit_raster_at_chained_deferred<'a>(
        &self,
        draws: &[RasterDraw<'a>],
        dst: &Buffer,
        offset: u32,
        bgra: bool,
        depth: Option<DepthStencil<'_>>,
        inputs: &[&Fence],
        external: Option<External<'a>>,
        mode: SampleMode,
        mrt: Option<&'a mrt::Batch<'a>>,
        forward: forward::Policy,
        fs_waits: &'a [&'a Fence],
        fs_wait_fn: Option<&'a (dyn Fn() -> io::Result<Vec<Fence>> + 'a)>,
        owned_writes: &'a [crate::ImageWrite],
        deferred_owned: Option<&'a std::sync::Mutex<Vec<crate::ImageWrite>>>,
    ) -> io::Result<super::Submitted> {
        self.submit_raster_at_opts_deferred(
            draws,
            dst,
            offset,
            bgra,
            depth,
            inputs,
            external,
            mode,
            mrt,
            forward,
            fs_waits,
            fs_wait_fn,
            owned_writes,
            deferred_owned,
            true,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "The direct vertex BO must accompany its reserved target through both JM slots"
    )]
    pub(super) fn submit_raster_at_opts(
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
        fs_waits: &[&Fence],
        owned_writes: &[crate::ImageWrite],
        store_zs: bool,
    ) -> io::Result<super::Submitted> {
        self.submit_raster_at_opts_deferred(
            draws,
            dst,
            offset,
            bgra,
            depth,
            inputs,
            external,
            mode,
            mrt,
            forward,
            fs_waits,
            None,
            owned_writes,
            None,
            store_zs,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "The direct vertex BO must accompany its reserved target through both JM slots"
    )]
    fn submit_raster_at_opts_deferred<'a>(
        &self,
        draws: &[RasterDraw<'a>],
        dst: &Buffer,
        offset: u32,
        bgra: bool,
        depth: Option<DepthStencil<'_>>,
        inputs: &[&Fence],
        external: Option<External<'a>>,
        mode: SampleMode,
        mrt: Option<&'a mrt::Batch<'a>>,
        forward: forward::Policy,
        fs_waits: &'a [&'a Fence],
        fs_wait_fn: Option<&'a (dyn Fn() -> io::Result<Vec<Fence>> + 'a)>,
        owned_writes: &'a [crate::ImageWrite],
        deferred_owned: Option<&'a std::sync::Mutex<Vec<crate::ImageWrite>>>,
        store_zs: bool,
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
        let mut plan = Plan::new_for_rasters(&commands, draws)?;
        plan.forward = forward;
        plan.fs_waits = fs_waits;
        plan.fs_wait_fn = fs_wait_fn;
        plan.owned_writes = owned_writes;
        plan.deferred_owned = deferred_owned;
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
        plan.store_zs = store_zs;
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
        if let Some(z) = depth.filter(|z| z.format != crate::DepthFormat::D24S8) {
            let first = draws.first().ok_or_else(|| invalid("empty batch"))?;
            let Triangle { size, stride, .. } = first.draw.triangle;
            super::pass::depths::validate(self, z, size)?;
            let color = crate::ColorAttachment {
                buffer: dst,
                size,
                stride,
                bgra: false,
            };
            if !plan.store_zs
                || !z.disjoint_from_color(color, plan.output_offset)?
                || !draws
                    .iter()
                    .all(|draw| super::pass::depths::valid_draw(z.format, draw))
            {
                return Err(invalid("invalid depth writeback or stencil operation"));
            }
        }
        plan.texture_features = self.info().texture_features;
        plan.color_layout = dst.storage_layout();
        if let Some(mrt) = plan.mrt {
            plan.target_formats = mrt.frame.formats();
        } else {
            plan.target_formats[0] = dst.target_format();
        }
        if plan.color_layout.is_afbc() && !draws.is_empty() {
            plan.output_bytes = u64::from(
                g31_bifrost::afbc_tiled_layout(draws[0].draw.triangle.size, 4)
                    .map_err(io::Error::other)?
                    .total_bytes,
            );
        }
        let strict = strict_audit();
        let mut textures: Vec<&Buffer> = Vec::new();
        let tex_cap: usize = draws
            .iter()
            .map(|item| item.texture.map_or(0, |t| 2 * t.view_count()))
            .sum();
        if tex_cap > 0 {
            textures
                .try_reserve_exact(tex_cap)
                .map_err(io::Error::other)?;
            plan.sampled_planes
                .try_reserve(draws.len())
                .map_err(io::Error::other)?;
        }
        if tex_cap > 0 && draws.len() > 128 {
            #[inline(never)]
            fn bind_many_textures<'a>(
                dev: &Device,
                draws: &[RasterDraw<'a>],
                plan: &mut Plan<'a>,
                textures: &mut Vec<&'a Buffer>,
                strict: bool,
            ) -> io::Result<()> {
                let mut seen_tex_ptrs = [0usize; 512];
                let mut seen_tex_handles = [0u32; 512];
                let mut seen_tex_overflow = false;
                let mut push_tex_bo = |bo: &'a Buffer| {
                    let h = bo.handle();
                    if h != 0 && !seen_tex_overflow {
                        let mut idx = (h.wrapping_mul(0x9e37_79b1) >> 23) as usize & 511;
                        for _ in 0..8 {
                            let cur = seen_tex_handles[idx];
                            if cur == h {
                                return;
                            }
                            if cur == 0 {
                                seen_tex_handles[idx] = h;
                                textures.push(bo);
                                return;
                            }
                            idx = (idx + 1) & 511;
                        }
                        seen_tex_overflow = true;
                    }
                    if !textures.iter().any(|old| old.handle() == h) {
                        textures.push(bo);
                    }
                };
                for (i, record) in draws.iter().enumerate() {
                    let skip_gm_extra = !strict
                        && record.extra.is_none()
                        && plan
                            .packed
                            .is_some_and(|l| l.block(i).is_ok_and(|b| b.general_mesh.is_some()));
                    if !skip_gm_extra
                        && (strict
                            || record.extra.is_some()
                            || record.draw.program.is_general()
                            || record.draw.program.four_attributes().is_some())
                    {
                        record.validate_extra()?;
                    }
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
                        let ptr = std::ptr::from_ref(src) as usize;
                        let slot = (ptr.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 55) & 511;
                        if src.view_count() == 1 && seen_tex_ptrs[slot] == ptr {
                            plan.textures[i] = Some(src.info);
                            continue;
                        }
                        src.validate(dev)?;
                        plan.bind_texture(i, src)?;
                        if src.view_count() == 1 {
                            seen_tex_ptrs[slot] = ptr;
                            push_tex_bo(&src.buffer);
                            if let Some(s) = &src.source {
                                push_tex_bo(s);
                            }
                        } else {
                            for bo in src.views().flat_map(|view| {
                                std::iter::once(&view.buffer).chain(view.source.iter())
                            }) {
                                push_tex_bo(bo);
                            }
                        }
                    }
                }
                Ok(())
            }
            bind_many_textures(self, draws, &mut plan, &mut textures, strict)?;
        } else {
            let mut seen_tex_ptrs = [0usize; 8];
            let mut seen_tex_next = 0usize;
            for (i, record) in draws.iter().enumerate() {
                let skip_gm_extra = !strict
                    && record.extra.is_none()
                    && plan
                        .packed
                        .is_some_and(|l| l.block(i).is_ok_and(|b| b.general_mesh.is_some()));
                if !skip_gm_extra
                    && (strict
                        || record.extra.is_some()
                        || record.draw.program.is_general()
                        || record.draw.program.four_attributes().is_some())
                {
                    record.validate_extra()?;
                }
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
                    let ptr = std::ptr::from_ref(src) as usize;
                    if src.view_count() == 1 && seen_tex_ptrs.contains(&ptr) {
                        plan.textures[i] = Some(src.info);
                        continue;
                    }
                    src.validate(self)?;
                    plan.bind_texture(i, src)?;
                    if src.view_count() == 1 {
                        seen_tex_ptrs[seen_tex_next] = ptr;
                        seen_tex_next = (seen_tex_next + 1) & 7;
                    }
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
        }
        plan.release_own_planes(dst, depth.map(|z| z.buffer));
        plan.link_blends()?;
        plan.prepare_tls(self.info())?;
        if external.is_some()
            || (plan.mrt.is_some() && strict_audit())
            || plan.stream.is_some()
            || plan.queries.buffers().len() != 0
            || plan.forward.bands.is_some()
        {
            plan.materialize_code()?;
        }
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
                .ok_or_else(|| invalid("invalid retained row budget"))?;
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
            .ok_or_else(|| invalid("color storage size overflow"))?;
        if dst.is_heap()
            || dst.file_id() != self.id()
            || !plan.output_offset.is_multiple_of(64)
            || u64::from(plan.output_offset)
                .checked_add(span)
                .is_none_or(|end| end > dst.size())
        {
            return Err(invalid("invalid triangle destination"));
        }
        let base_bytes = match plan.packed {
            Some(lists) => lists.validate(plan.draws.len())?,
            None => GEOMETRY_BYTES * plan.draws.len(),
        };
        let aux_bytes = plan.aux_bytes(base_bytes);
        let bytes = base_bytes
            .checked_add(aux_bytes)
            .ok_or_else(|| invalid("geometry allocation overflow"))?;
        let size = u32::try_from(bytes).map_err(|_| invalid("geometry allocation overflow"))?;
        let use_tls_ring = !strict_audit() && external.is_none() && plan.mrt.is_none();
        let tls_slot = if use_tls_ring
            && let Some(layout) = plan.tls
            && let Some(pool) = self.1.pool.as_ref()
        {
            pool.acquire_tls_slot(self, layout.tls_bytes())
        } else {
            None
        };
        let size = if tls_slot.is_some() {
            size
        } else {
            plan.tls.map_or(size, tls::Layout::allocation)
        };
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
        let mut mesh_slices: Vec<Option<(Buffer, u64)>> = Vec::new();
        let mut extra_mesh_bos: Vec<Buffer> = Vec::new();
        if let Some(lists) = plan.packed
            && !lists.external_meshes.is_empty()
        {
            mesh_slices
                .try_reserve_exact(lists.external_meshes.len())
                .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
            if lists.external_meshes.len() > 4 {
                #[inline(never)]
                fn resolve_many_meshes(
                    dev: &Device,
                    entries: &[Option<&GeneralMesh>],
                    mesh_slices: &mut Vec<Option<(Buffer, u64)>>,
                    extra_mesh_bos: &mut Vec<Buffer>,
                ) -> io::Result<()> {
                    let mut seen_slots: [(usize, usize); 64] = [(0, 0); 64];
                    for entry in entries {
                        let resolved = match entry {
                            None => None,
                            Some(m) => {
                                let ptr = std::ptr::from_ref(*m) as usize;
                                let slot = (ptr.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58) & 63;
                                if seen_slots[slot].0 == ptr {
                                    mesh_slices[seen_slots[slot].1].clone()
                                } else {
                                    let s = m.gpu_slice(dev)?;
                                    for extra in m.extra_gpu_bos().iter().flatten() {
                                        if !extra_mesh_bos
                                            .iter()
                                            .any(|prev| prev.handle() == extra.handle())
                                        {
                                            extra_mesh_bos.push(extra.clone());
                                        }
                                    }
                                    seen_slots[slot] = (ptr, mesh_slices.len());
                                    Some(s)
                                }
                            }
                        };
                        mesh_slices.push(resolved);
                    }
                    Ok(())
                }
                resolve_many_meshes(
                    self,
                    &lists.external_meshes,
                    &mut mesh_slices,
                    &mut extra_mesh_bos,
                )?;
            } else {
                for entry in &lists.external_meshes {
                    let resolved = match entry {
                        None => None,
                        Some(m) => {
                            let s = m.gpu_slice(self)?;
                            for extra in m.extra_gpu_bos().iter().flatten() {
                                if !extra_mesh_bos
                                    .iter()
                                    .any(|prev| prev.handle() == extra.handle())
                                {
                                    extra_mesh_bos.push(extra.clone());
                                }
                            }
                            Some(s)
                        }
                    };
                    mesh_slices.push(resolved);
                }
            }
        }
        let direct_fast = !strict_audit()
            && external.is_none()
            && plan.mrt.is_none()
            && plan.stream.is_none()
            && plan.queries.buffers().len() == 0
            && self.1.trace.is_none()
            && inputs.len() <= 4
            && plan.packed.is_some_and(|l| !l.trace)
            && (plan.draws.len() > 1 || plan.draws[0].program.is_general());
        if direct_fast {
            let lists = plan.packed.unwrap();
            let tls_desc = match plan.tls {
                Some(layout) => Some(layout.encode_direct(
                    geometry.mapping(),
                    tls_slot.as_ref().map(|(bo, off)| (bo.mapping(), *off)),
                )?),
                None => None,
            };
            let mut frag_buf = [0u8; 576];
            debug_assert!(plan.fragment_bytes() <= frag_buf.len());
            let mut encode_err: Option<io::Error> = None;
            let addrs = Addresses {
                geometry: geometry.gpu_va(),
                fragment: fragment.gpu_va(),
                code: code.gpu_va(),
                heap: heap.gpu_va(),
                target: dst.gpu_va(),
            };
            let tiler_features = self.info().tiler_features;
            geometry.initialize_data(size, |dst_slice| {
                if let Err(e) = plan.encode_packed_into_slice_tls(
                    dst_slice,
                    &mut frag_buf,
                    addrs,
                    tiler_features,
                    &mesh_slices,
                    lists,
                    base_bytes,
                    aux_bytes > 0,
                    tls_desc,
                ) {
                    encode_err = Some(e);
                    return;
                }
                if let Err(e) = lists.copy_payload_direct(&mut dst_slice[..base_bytes]) {
                    encode_err = Some(e);
                }
            })?;
            if let Some(e) = encode_err {
                return Err(e);
            }
            let checksums = plan.checksums(dst, depth);
            if !cache.code_hit() {
                plan.write_code(&code)?;
            }
            let mut vt_handles_ext = [0u32; 8];
            let (gh, ch, hh) = (geometry.handle(), code.handle(), heap.handle());
            vt_handles_ext[0] = gh;
            let mut vt_ext_len = 1usize;
            if ch != gh {
                vt_handles_ext[vt_ext_len] = ch;
                vt_ext_len += 1;
            }
            if hh != gh && hh != ch {
                vt_handles_ext[vt_ext_len] = hh;
                vt_ext_len += 1;
            }
            let mut vt_vec: Vec<u32> = Vec::new();
            let mut last_mesh_h = 0u32;
            for bo in mesh_slices
                .iter()
                .flatten()
                .map(|(bo, _)| bo)
                .chain(extra_mesh_bos.iter())
            {
                let h = bo.handle();
                if h == last_mesh_h {
                    continue;
                }
                last_mesh_h = h;
                if vt_vec.is_empty() {
                    if !vt_handles_ext[..vt_ext_len].contains(&h) {
                        if vt_ext_len < vt_handles_ext.len() {
                            vt_handles_ext[vt_ext_len] = h;
                            vt_ext_len += 1;
                        } else {
                            vt_vec.extend_from_slice(&vt_handles_ext[..vt_ext_len]);
                            vt_vec.push(h);
                        }
                    }
                } else if !vt_vec.contains(&h) {
                    vt_vec.push(h);
                }
            }
            let vt_slice: &[u32] = if vt_vec.is_empty() {
                &vt_handles_ext[..vt_ext_len]
            } else {
                &vt_vec
            };
            let mut fs_buffers: Vec<Buffer> =
                Vec::with_capacity(7 + textures.len() + mesh_slices.len().min(4));
            fs_buffers.push(geometry.clone());
            fs_buffers.push(fragment.clone());
            fs_buffers.push(code.clone());
            fs_buffers.push(heap.clone());
            fs_buffers.push(dst.clone());
            if let Some((tls_bo, _)) = &tls_slot {
                fs_buffers.push(tls_bo.clone());
            }
            if let Some(z) = depth {
                fs_buffers.push(z.clone());
            }
            for &t in textures {
                fs_buffers.push(t.clone());
            }
            fs_buffers.sort_unstable_by_key(Buffer::handle);
            fs_buffers.dedup_by_key(|b| b.handle());
            let mut fs_stack = [0u32; 16];
            let mut fs_vec: Vec<u32> = Vec::new();
            let mut fs_len = 0usize;
            if fs_buffers.len() <= fs_stack.len() {
                for (slot, bo) in fs_stack.iter_mut().zip(&fs_buffers) {
                    *slot = bo.handle();
                }
                fs_len = fs_buffers.len();
            } else {
                fs_vec = fs_buffers.iter().map(Buffer::handle).collect::<Vec<_>>();
            }
            let mut last_fs_mesh_h = 0u32;
            let mut added_mesh = false;
            for bo in mesh_slices
                .iter()
                .flatten()
                .map(|(bo, _)| bo)
                .chain(extra_mesh_bos.iter())
            {
                let h = bo.handle();
                if h == last_fs_mesh_h {
                    continue;
                }
                last_fs_mesh_h = h;
                if !fs_buffers.iter().any(|b| b.handle() == h) {
                    fs_buffers.push(bo.clone());
                    added_mesh = true;
                }
            }
            if added_mesh {
                fs_buffers.sort_unstable_by_key(Buffer::handle);
            }
            // Upload fragment FBD before blocking on deferred waits when CRC
            // cannot patch it, overlapping the WC write with the previous lane.
            if checksums.is_none() {
                fragment.write(0, &frag_buf[..plan.fragment_bytes()])?;
            }
            let deferred_waits = match plan.fs_wait_fn {
                Some(resolve) => resolve()?,
                None => Vec::new(),
            };
            // Look at the checksums only now. After the deferred waits, the
            // passes before this one have recorded what they wrote.
            let crc_table = if let Some(checksums) = &checksums {
                let frame = &mut frag_buf[..plan.fragment_bytes()];
                let table = checksums.bind(self, frame)?;
                fragment.write(0, frame)?;
                Some(table)
            } else {
                drop_checksums(plan.written(dst, depth));
                None
            };
            let mut added_crc = false;
            if let Some(crc_bo) = &crc_table {
                let ch = crc_bo.handle();
                if fs_vec.is_empty() {
                    if !fs_stack[..fs_len].contains(&ch) {
                        if fs_len < fs_stack.len() {
                            fs_stack[fs_len] = ch;
                            fs_len += 1;
                            fs_stack[..fs_len].sort_unstable();
                        } else {
                            fs_vec.extend_from_slice(&fs_stack[..fs_len]);
                            fs_vec.push(ch);
                            fs_vec.sort_unstable();
                        }
                    }
                } else if !fs_vec.contains(&ch) {
                    fs_vec.push(ch);
                    fs_vec.sort_unstable();
                }
                if !fs_buffers.iter().any(|b| b.handle() == ch) {
                    fs_buffers.push(crc_bo.clone());
                    added_crc = true;
                }
            }
            if added_crc {
                fs_buffers.sort_unstable_by_key(Buffer::handle);
            }
            let fs_handles: &[u32] = if fs_vec.is_empty() {
                &fs_stack[..fs_len]
            } else {
                &fs_vec
            };
            let deferred_guard = plan
                .deferred_owned
                .map(|m| m.lock().unwrap_or_else(|e| e.into_inner()));
            let extra_owned = deferred_guard.as_deref().map_or(&[][..], Vec::as_slice);
            let samples =
                self.sample_reads(&plan.sampled_planes, plan.owned_writes, extra_owned)?;
            let fs_waits_vec: Vec<&Fence>;
            let fs_waits_slice: &[&Fence] = if deferred_waits.is_empty() {
                plan.fs_waits
            } else {
                let mut v = Vec::with_capacity(plan.fs_waits.len() + deferred_waits.len());
                v.extend_from_slice(plan.fs_waits);
                v.extend(deferred_waits.iter());
                fs_waits_vec = v;
                &fs_waits_vec
            };
            let finish = self.submit_graphics_pair_waits_opt(
                geometry.gpu_va(),
                vt_slice,
                fragment.gpu_va(),
                fs_handles,
                fs_buffers,
                samples,
                inputs,
                fs_waits_slice,
                crc_table.is_some(),
            )?;
            drop(deferred_guard);
            if let Some(checksums) = &checksums {
                checksums.submitted(&finish);
                crate::submit::run_submitted_hook(&finish);
            }
            cache.publish(&geometry, &fragment, code, heap, &finish);
            return Ok(super::Submitted {
                geometry,
                fragment,
                finish,
            });
        }
        let mut image = plan.encode_with_meshes(
            Addresses {
                geometry: geometry.gpu_va(),
                fragment: fragment.gpu_va(),
                code: code.gpu_va(),
                heap: heap.gpu_va(),
                target: dst.gpu_va(),
            },
            self.info().tiler_features,
            &mesh_slices,
        )?;
        let mappings = [&geometry, &fragment, &code, &heap, dst].map(Buffer::mapping);
        let mut patches = indirect::Jobs::prepare(self, plan, &mut image, mappings[0])?;
        let fast_path = !strict_audit() && external.is_none() && patches.is_none();
        if let Some((ref tls_bo, tls_off)) = tls_slot {
            if !fast_path {
                return Err(invalid(
                    "external fragment TLS requires fast submission path",
                ));
            }
            plan.bind_tls_external(&mut image, mappings[0], tls_bo.mapping(), tls_off)?;
        } else {
            plan.bind_tls(&mut image, mappings[0])?;
        }
        if fast_path {
            let checksums = plan.checksums(dst, depth);
            if !cache.code_hit() {
                plan.write_code(&code)?;
            }
            if let Some(lists) = plan.packed {
                let ranges = lists.upload_ranges()?;
                geometry.initialize_data(size, |dst_slice| {
                    cache.upload(
                        &mut dst_slice[..image.aux_base],
                        image.draws.as_flattened(),
                        lists,
                        &ranges,
                    );
                    if !image.aux.is_empty() {
                        dst_slice[image.aux_base..image.aux_base + image.aux.len()]
                            .copy_from_slice(&image.aux);
                    }
                })?;
            } else {
                geometry.write(0, image.draws.as_flattened())?;
                if !image.aux.is_empty() {
                    geometry.write(image.aux_base as u64, &image.aux)?;
                }
            }
            if checksums.is_none() {
                fragment.write(0, &image.fragment[..plan.fragment_bytes()])?;
            }
            let can_pair_early = inputs.len() <= 4
                && plan.queries.buffers().len() == 0
                && plan.packed.is_none_or(|lists| !lists.trace)
                && plan.mrt.is_none_or(|m| m.polygons.sources.is_empty())
                && self.1.trace.is_none();
            if can_pair_early {
                let mut vt_handles_stack = [geometry.handle(), code.handle(), heap.handle()];
                vt_handles_stack.sort_unstable();
                let mut vt_len = 1usize;
                for idx in 1..3 {
                    if vt_handles_stack[idx] != vt_handles_stack[vt_len - 1] {
                        vt_handles_stack[vt_len] = vt_handles_stack[idx];
                        vt_len += 1;
                    }
                }
                let mut vt_handles_ext = [0u32; 8];
                vt_handles_ext[..vt_len].copy_from_slice(&vt_handles_stack[..vt_len]);
                let mut vt_ext_len = vt_len;
                let mut vt_vec: Vec<u32> = Vec::new();
                let mut last_mesh_h = 0u32;
                for bo in mesh_slices
                    .iter()
                    .flatten()
                    .map(|(bo, _)| bo)
                    .chain(extra_mesh_bos.iter())
                {
                    let h = bo.handle();
                    if h == last_mesh_h {
                        continue;
                    }
                    last_mesh_h = h;
                    if vt_vec.is_empty() {
                        if !vt_handles_ext[..vt_ext_len].contains(&h) {
                            if vt_ext_len < vt_handles_ext.len() {
                                vt_handles_ext[vt_ext_len] = h;
                                vt_ext_len += 1;
                            } else {
                                vt_vec.extend_from_slice(&vt_handles_ext[..vt_ext_len]);
                                vt_vec.push(h);
                            }
                        }
                    } else if !vt_vec.contains(&h) {
                        vt_vec.push(h);
                    }
                }
                let vt_slice: &[u32] = if vt_vec.is_empty() {
                    vt_handles_ext[..vt_ext_len].sort_unstable();
                    &vt_handles_ext[..vt_ext_len]
                } else {
                    vt_vec.sort_unstable();
                    &vt_vec
                };
                let mut fs_buffers: Vec<Buffer> =
                    Vec::with_capacity(8 + textures.len() + mesh_slices.len().min(4));
                fs_buffers.push(geometry.clone());
                fs_buffers.push(fragment.clone());
                fs_buffers.push(code.clone());
                fs_buffers.push(heap.clone());
                fs_buffers.push(dst.clone());
                if let Some((tls_bo, _)) = &tls_slot {
                    fs_buffers.push(tls_bo.clone());
                }
                if let Some(z) = depth {
                    fs_buffers.push(z.clone());
                }
                if let Some(mrt) = plan.mrt {
                    for &extra in &mrt.extra {
                        fs_buffers.push(extra.clone());
                    }
                }
                for &t in textures {
                    fs_buffers.push(t.clone());
                }
                fs_buffers.sort_unstable_by_key(Buffer::handle);
                fs_buffers.dedup_by_key(|b| b.handle());
                let mut fs_stack = [0u32; 16];
                let mut fs_vec: Vec<u32> = Vec::new();
                let mut fs_len = 0usize;
                if fs_buffers.len() <= fs_stack.len() {
                    for (slot, bo) in fs_stack.iter_mut().zip(&fs_buffers) {
                        *slot = bo.handle();
                    }
                    fs_len = fs_buffers.len();
                } else {
                    fs_vec = fs_buffers.iter().map(Buffer::handle).collect::<Vec<_>>();
                }
                let mut last_fs_mesh_h = 0u32;
                let mut added_mesh = false;
                for bo in mesh_slices
                    .iter()
                    .flatten()
                    .map(|(bo, _)| bo)
                    .chain(extra_mesh_bos.iter())
                {
                    let h = bo.handle();
                    if h == last_fs_mesh_h {
                        continue;
                    }
                    last_fs_mesh_h = h;
                    if !fs_buffers.iter().any(|b| b.handle() == h) {
                        fs_buffers.push(bo.clone());
                        added_mesh = true;
                    }
                }
                if added_mesh {
                    fs_buffers.sort_unstable_by_key(Buffer::handle);
                }
                // Resolve deferred waits only after all BO/handle/FBD prep is done.
                let deferred_waits = match plan.fs_wait_fn {
                    Some(resolve) => resolve()?,
                    None => Vec::new(),
                };
                let crc_table = if let Some(checksums) = &checksums {
                    let frame = &mut image.fragment[..plan.fragment_bytes()];
                    let table = checksums.bind(self, frame)?;
                    fragment.write(0, frame)?;
                    Some(table)
                } else {
                    drop_checksums(plan.written(dst, depth));
                    None
                };
                if let Some(crc_bo) = &crc_table {
                    let ch = crc_bo.handle();
                    if fs_vec.is_empty() {
                        if !fs_stack[..fs_len].contains(&ch) {
                            if fs_len < fs_stack.len() {
                                fs_stack[fs_len] = ch;
                                fs_len += 1;
                                fs_stack[..fs_len].sort_unstable();
                            } else {
                                fs_vec.extend_from_slice(&fs_stack[..fs_len]);
                                fs_vec.push(ch);
                                fs_vec.sort_unstable();
                            }
                        }
                    } else if !fs_vec.contains(&ch) {
                        fs_vec.push(ch);
                        fs_vec.sort_unstable();
                    }
                    if !fs_buffers.iter().any(|b| b.handle() == ch) {
                        fs_buffers.push(crc_bo.clone());
                        fs_buffers.sort_unstable_by_key(Buffer::handle);
                    }
                }
                let fs_handles: &[u32] = if fs_vec.is_empty() {
                    &fs_stack[..fs_len]
                } else {
                    &fs_vec
                };
                let samples = {
                    let dg = plan
                        .deferred_owned
                        .map(|m| m.lock().unwrap_or_else(|e| e.into_inner()));
                    self.sample_reads(
                        &plan.sampled_planes,
                        plan.owned_writes,
                        dg.as_deref().map_or(&[][..], Vec::as_slice),
                    )?
                };
                let mut fs_waits: Vec<&Fence> =
                    Vec::with_capacity(plan.fs_waits.len() + deferred_waits.len());
                fs_waits.extend_from_slice(plan.fs_waits);
                fs_waits.extend(deferred_waits.iter());
                let finish = self.submit_graphics_pair_waits_opt(
                    geometry.gpu_va(),
                    vt_slice,
                    fragment.gpu_va(),
                    fs_handles,
                    fs_buffers,
                    samples,
                    inputs,
                    &fs_waits,
                    crc_table.is_some(),
                )?;
                if let Some(checksums) = &checksums {
                    checksums.submitted(&finish);
                    crate::submit::run_submitted_hook(&finish);
                }
                let baked = if cache.has_fast()
                    && plan.tls.is_none()
                    && plan.draws.len() == 1
                    && !plan.draws[0].program.is_general()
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
                    let push_ok = draw
                        .program
                        .push_into(
                            ShaderStage::Vertex,
                            draw.triangle.size,
                            draw.uniforms,
                            &mut vs_buf,
                        )
                        .ok()
                        .zip(
                            draw.program
                                .push_into(
                                    ShaderStage::Fragment,
                                    draw.triangle.size,
                                    draw.uniforms,
                                    &mut fs_buf,
                                )
                                .ok(),
                        );
                    push_ok.map(|(vs_w, fs_w)| {
                        let d0 = &image.draws[0];
                        let is_idvs =
                            ((d0[16] >> 1) & 0x7f) == g31_bifrost::JobType::IndexedVertex as u8;
                        let mut clean_hdr0 = [0u8; 32];
                        let mut clean_hdr1 = [0u8; 32];
                        let mut clean_ctx = [0u8; 256];
                        clean_hdr0.copy_from_slice(&d0[..32]);
                        clean_hdr1
                            .copy_from_slice(&d0[triangle::TILER_JOB..triangle::TILER_JOB + 32]);
                        clean_ctx.copy_from_slice(&d0[triangle::CONTEXT..triangle::VS_PUSH]);
                        let mut vth = [0u32; 3];
                        let vtl = vt_slice.len().min(3);
                        vth[..vtl].copy_from_slice(&vt_slice[..vtl]);
                        pool::BakedSnapshot {
                            key: pool::BakedKey {
                                program_id: draw.program.id(),
                                mesh_ptr: shared.as_ptr() as usize,
                                mesh_len: shared.len(),
                                size: draw.triangle.size,
                                stride: draw.triangle.stride,
                                target_format: plan.target_formats[0],
                                has_depth: depth.is_some(),
                                fpk: plan.forward_pixels(0)
                                    != g31_bifrost::raster::ForwardPixels::Disabled,
                                idvs: is_idvs,
                                state: plan.states[0],
                            },
                            mesh_keep: std::sync::Arc::downgrade(shared),
                            clean_hdr0,
                            clean_hdr1,
                            clean_ctx,
                            vs_push_words: vs_w,
                            fs_push_words: fs_w,
                            fragment_bytes: plan.fragment_bytes(),
                            geometry_min: (GEOMETRY_BYTES + layout.bytes()) as u32,
                            vt_handles: vth,
                            vt_len: vtl,
                        }
                    })
                } else {
                    None
                };
                if let Some(snapshot) = baked {
                    cache.publish_baked(
                        geometry.clone(),
                        fragment.clone(),
                        code,
                        heap,
                        &finish,
                        snapshot,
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
            let mut prefetched_waits = if let Some(resolve) = plan.fs_wait_fn {
                Some(resolve()?)
            } else {
                None
            };
            let crc_table = if let Some(checksums) = &checksums {
                let frame = &mut image.fragment[..plan.fragment_bytes()];
                let table = checksums.bind(self, frame)?;
                fragment.write(0, frame)?;
                Some(table)
            } else {
                drop_checksums(plan.written(dst, depth));
                None
            };
            let samples = {
                let dg = plan
                    .deferred_owned
                    .map(|m| m.lock().unwrap_or_else(|e| e.into_inner()));
                self.sample_reads(
                    &plan.sampled_planes,
                    plan.owned_writes,
                    dg.as_deref().map_or(&[][..], Vec::as_slice),
                )?
            };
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

            // JS1 (Vertex/Tiler): never include fragment-only textures so
            // Panfrost kernel implicit DMA_RESV_USAGE_WRITE fences on shared
            // textures do not serialize FBO1 JS1 behind FBO0 JS0.
            let mut vt_bos: Vec<&Buffer> = Vec::with_capacity(
                3 + mesh_slices.len().min(4) + plan.mrt.map_or(0, |m| m.polygons.sources.len()),
            );
            vt_bos.push(&geometry);
            vt_bos.push(&code);
            vt_bos.push(&heap);
            for bo in mesh_slices
                .iter()
                .flatten()
                .map(|(bo, _)| bo)
                .chain(extra_mesh_bos.iter())
            {
                vt_bos.push(bo);
            }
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
                    + mesh_slices.len().min(4)
                    + plan.queries.buffers().len()
                    + plan.mrt.map_or(0, |m| m.extra.len()),
            );
            fs_bos.push(&geometry);
            fs_bos.push(&fragment);
            fs_bos.push(&code);
            fs_bos.push(&heap);
            fs_bos.push(dst);
            if let Some((tls_bo, _)) = &tls_slot {
                fs_bos.push(tls_bo);
            }
            if let Some(z) = depth {
                fs_bos.push(z);
            }
            if let Some(crc_bo) = &crc_table {
                fs_bos.push(crc_bo);
            }
            fs_bos.extend_from_slice(textures);
            for bo in mesh_slices
                .iter()
                .flatten()
                .map(|(bo, _)| bo)
                .chain(extra_mesh_bos.iter())
            {
                fs_bos.push(bo);
            }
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
            let deferred_waits = match prefetched_waits.take() {
                Some(w) => w,
                None => match plan.fs_wait_fn {
                    Some(resolve) => resolve()?,
                    None => Vec::new(),
                },
            };
            fragment_inputs.extend_from_slice(plan.fs_waits);
            fragment_inputs.extend(deferred_waits.iter());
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
            if let Some(checksums) = &checksums {
                checksums.submitted(&finish);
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
        let graph = plan.graph(&image, mappings)?;
        let assembled = verify::dispatch(
            self.1.encoder.as_ref(),
            plan,
            external.is_some() || patches.is_some(),
            graph,
        );
        fragment.write(0, &image.fragment[..plan.fragment_bytes()])?;
        if !cache.code_hit() {
            plan.write_code(&code)?;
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
        let mut prefetched_waits = if plan.deferred_owned.is_some()
            && let Some(resolve) = plan.fs_wait_fn
        {
            Some(resolve()?)
        } else {
            None
        };
        let samples = {
            let dg = plan
                .deferred_owned
                .map(|m| m.lock().unwrap_or_else(|e| e.into_inner()));
            self.sample_reads(
                &plan.sampled_planes,
                plan.owned_writes,
                dg.as_deref().map_or(&[][..], Vec::as_slice),
            )?
        };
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
                .ok_or_else(|| invalid("missing indirect target lease"))?;
            all.extend(std::iter::once(&geometry).chain(bindings));
            all.extend([src.buffer, &fragment, dst]);
            let BatchDispatch::Direct(assembled) = assembled else {
                return Err(invalid("indirect draw requires its original graph"));
            };
            drop_checksums([dst]);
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
                    cache.upload(
                        &mut dst[..image.aux_base],
                        image.draws.as_flattened(),
                        lists,
                        &ranges,
                    );
                    if !image.aux.is_empty() {
                        dst[image.aux_base..image.aux_base + image.aux.len()]
                            .copy_from_slice(&image.aux);
                    }
                })?;
            } else {
                geometry.write(0, image.draws.as_flattened())?;
                if !image.aux.is_empty() {
                    geometry.write(image.aux_base as u64, &image.aux)?;
                }
            }
            Ok(())
        })?;
        all.extend(std::iter::once(&geometry).chain(bindings));
        for bo in mesh_slices
            .iter()
            .flatten()
            .map(|(bo, _)| bo)
            .chain(extra_mesh_bos.iter())
        {
            if !all.iter().any(|old| old.handle() == bo.handle()) {
                all.push(bo);
            }
        }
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
                ImageUse::Geometry(pin.ok_or_else(|| invalid("missing suballocation writer"))?)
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
            for &extra in &mrt.extra {
                if !all.iter().any(|bo| bo.handle() == extra.handle()) {
                    all.push(extra);
                }
            }
        }
        if let Some(z) = depth
            && !all.iter().any(|bo| bo.handle() == z.handle())
        {
            all.push(z);
        }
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
        let deferred_waits = match prefetched_waits.take() {
            Some(w) => w,
            None => match plan.fs_wait_fn {
                Some(resolve) => resolve()?,
                None => Vec::new(),
            },
        };
        fragment_inputs.extend_from_slice(plan.fs_waits);
        fragment_inputs.extend(deferred_waits.iter());
        drop_checksums(plan.written(dst, depth));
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
            super::INPUT.clear.to_unorm()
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
    pub(super) mod spill;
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
            triangle::raster::{ImageView, Plane, SampledImage, TextureSource},
        };
        use g31_bifrost::texture::Format;
        let device = faults::fixture();
        let source = Buffer::retirement_fixture(&device);
        let descriptor = Buffer::retirement_fixture_at(&device, 2);
        let tex = SampledImage::new(ImageView {
            second: None,
            source: Some(source.clone()),
            buffer: descriptor.clone(),
            attachment_load: false,
            info: TextureInfo {
                source: TextureSource::Plane(Plane {
                    layout: crate::StorageLayout::Linear,
                    depth_pair: false,
                    mapping: source.mapping(),
                    offset: 0,
                    stride: 64,
                    format: Format::Rgba8,
                }),
                ..TextureInfo::probe(descriptor.mapping())
            },
        });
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
        // A pass has reserved the images that it writes already.
        let target = Buffer::retirement_fixture_at(&device, 5);
        plan.release_own_planes(&target, None);
        assert_eq!(plan.sampled_planes.len(), 1);
        for (color, depth) in [(&source, None), (&target, Some(&source))] {
            let mut own = Plan::new(&draws).unwrap();
            own.bind_texture(0, &tex).unwrap();
            own.release_own_planes(color, depth);
            assert!(own.sampled_planes.is_empty());
        }
        source.begin_image_write(None).unwrap().complete();
        assert!(other.sampled_plane().unwrap().shares_image(&source));
    }

    #[test]
    fn both_orders_have_distinct_known_overlap_results() {
        for reverse in [false, true] {
            let mut image = [INPUT.clear.to_unorm(); 4096];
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
            image[9 * 64 + 9] = INPUT.clear.to_unorm();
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
                    format: crate::DepthFormat::D24S8,
                    offset: 0,
                    layout: crate::StorageLayout::Linear,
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
            size: 8192,
            gpu_va: 0x0700_0000,
            ..map()[0]
        };
        let mut image = TextureInfo::probe(base);
        image.levels = 4;
        image.source = TextureSource::UTiled(None, crate::Packing::RGBA8);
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
            Mapping { size: 8191, ..base },
            Mapping {
                generation: 99,
                ..base
            },
            Mapping { file: 2, ..base },
            map()[4],
        ] {
            plan.textures[1] = Some(TextureInfo {
                source: TextureSource::UTiled(Some(storage), crate::Packing::RGBA8),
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
    fn packed_depth_preloads_keep_both_views_and_match_explicit_stencil_conversion() {
        use g31_bifrost::raster::FragmentConfig;
        use g31_compiler::graphics::{depth_only_restore_uv, depth_restore, depth_restore_uv};
        let explicit = depth_restore().unwrap();
        let both = depth_restore_uv().unwrap();
        let depth = depth_only_restore_uv().unwrap();
        let cfg = both.fragment_config();
        assert_eq!(
            cfg.message_preload,
            FragmentConfig::var_tex(0, 0, false, true, true)
        );
        assert_eq!(
            cfg.message_preload_2,
            FragmentConfig::var_tex(0, 1, false, true, true)
        );
        assert!(cfg.wait_6 && cfg.wait_7);
        assert_eq!(both.fragment_tuples(), 5);
        assert_eq!(explicit.fragment_tuples(), 8);
        assert_eq!(
            &both.code()[both.fragment_entry()..both.fragment_end()],
            &explicit.code()[explicit.fragment_entry() + 3 * 16..explicit.fragment_end()]
        );
        for (p, offset, count) in [
            (&both, 0, 0x20002),
            (&explicit, 0, 0x20001),
            (&depth, 32, 0x10001),
        ] {
            let table = crate::triangle::TextureTable::new(true, Some(p));
            let mut geom = [0; 1024];
            table.bind(&mut geom, 0x1000).unwrap();
            assert_eq!(ptr(&geom, 352), 0x1000 + offset);
            assert_eq!(ptr(&geom, 360), 0x1040);
            assert_eq!(ptr(&geom, 520) as u32, count);
            assert!(table.bind(&mut geom, u64::MAX - 32).is_err());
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
                layout: crate::StorageLayout::Linear,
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
        assert_eq!(ptr(&bytes, 16), mapping(6).gpu_va + 128);
        assert_eq!(ptr(&bytes, 48), ptr(&bytes, 16));
        assert_eq!(bytes[64..96], bytes[96..128]);
        assert_eq!(ptr(&bytes, 128), mapping(7).gpu_va);
        plan.textures.fill(Some(texture));
        plan.states.fill(RasterState::depth_restore());
        assert!(plan.encode(BASE, 0x809).is_err());
        plan.depth = Some(DepthInfo {
            format: crate::DepthFormat::D24S8,
            offset: 0,
            layout: crate::StorageLayout::Linear,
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
            layout: crate::StorageLayout::Linear,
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
            format: crate::DepthFormat::D24S8,
            offset: 0,
            layout: crate::StorageLayout::Linear,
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
            assert_eq!(pass.fragment[240..244], INPUT.clear.to_unorm());
        }
        let write = |packet: &Packet, logical: [u8; 4]| {
            let swizzle = u16::from_le_bytes(packet.fragment[198..200].try_into().unwrap());
            std::array::from_fn::<_, 4, _>(|i| logical[usize::from((swizzle >> (3 * i)) & 7)])
        };
        assert_eq!(write(&rgba, INPUT.clear.to_unorm()), [9, 19, 27, 255]);
        assert_eq!(write(&bgra, INPUT.clear.to_unorm()), [27, 19, 9, 255]);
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
    fn general_shaders_draw_points_and_lines_from_any_data() {
        use g31_compiler::graphics::{Stage, compile_general_shader, link};
        let fragment = "#version 300 es
            precision highp float; out vec4 c; void main() { c = vec4(1.0); }";
        let fragment = compile_general_shader(Stage::Fragment, fragment).unwrap();
        for inputs in 1..=4 {
            let mut source = String::from("#version 300 es\nin vec4 a0;");
            let mut sum = String::from("a0");
            for i in 1..inputs {
                source += &format!("in vec4 a{i};");
                sum += &format!(" + a{i}");
            }
            source += &format!("void main() {{ gl_Position = {sum}; gl_PointSize = 4.0; }}");
            let vertex = compile_general_shader(Stage::Vertex, &source).unwrap();
            let program = link(&vertex, &fragment).unwrap();
            for primitive in [
                crate::Primitive::Points,
                crate::Primitive::Lines,
                crate::Primitive::Triangles,
            ] {
                let mut state = RasterState {
                    primitive,
                    position_z: Some([0.0; 3]),
                    position_w: Some([1.0; 3]),
                    ..Default::default()
                };
                vertex_bindings(&program, &state).unwrap();
                // The bits of a negative whole number.
                state.position_w = Some([f32::from_bits(u32::MAX); 3]);
                vertex_bindings(&program, &state).unwrap();
                // The encoder gets a finite value in its place.
                let mut item = BatchDraw {
                    program: &program,
                    triangle: INPUT,
                    uniforms: &[],
                };
                item.triangle.points[1][0] = f32::NAN;
                let (triangle, shown) = template(&item, state);
                assert_eq!(triangle.points[1][0], 0.0);
                assert_eq!(triangle.points[2], INPUT.points[2]);
                assert_eq!(shown.position_w, Some([0.0; 3]));
                assert_eq!(shown.position_z, state.position_z);
            }
        }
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
                clear: [0; 4].into(),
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

    #[test]
    fn encode_with_meshes_ordinary_single_sampler_general_draw_needs_no_aux_table() {
        use g31_compiler::graphics::{Stage, compile_general_shader, link};
        let vs = compile_general_shader(
            Stage::Vertex,
            "#version 300 es
             layout(location = 0) in vec2 pos;
             layout(location = 1) in vec2 uv;
             out vec2 v_uv;
             void main() { v_uv = uv; gl_Position = vec4(pos, 0.0, 1.0); }",
        )
        .unwrap();
        let fs = compile_general_shader(
            Stage::Fragment,
            "#version 300 es
             precision highp float;
             uniform sampler2D tex;
             in vec2 v_uv;
             out vec4 color;
             void main() { color = texture(tex, v_uv); }",
        )
        .unwrap();
        let p = link(&vs, &fs).unwrap();
        assert!(p.is_general());
        assert_eq!(p.sampler_count(), 1);
        let draws = [
            BatchDraw {
                program: &p,
                uniforms: &[],
                triangle: INPUT,
            },
            BatchDraw {
                program: &p,
                uniforms: &[],
                triangle: INPUT,
            },
        ];
        let mut plan = Plan::new(&draws).unwrap();
        let tex0 = TextureInfo::probe(Mapping {
            handle: 6,
            generation: 6,
            reservation: 6,
            size: 4096,
            gpu_va: 0x0700_0000,
            ..map()[0]
        });
        let tex1 = TextureInfo::probe(Mapping {
            handle: 7,
            generation: 7,
            reservation: 7,
            size: 4096,
            gpu_va: 0x0800_0000,
            ..map()[0]
        });
        plan.textures[0] = Some(tex0);
        plan.textures[1] = Some(tex1);
        let extra_rec = [[[0.0f32, 0.0, 0.0, 1.0]; 3]; 3];
        plan.extra = vec![Some(&extra_rec), Some(&extra_rec)];
        // Ordinary 1-sampler general draws bind directly without an aux table
        // slot in release mode; both initial encode and cloned paths must work
        // even when `aux_bytes == 0` (regression test for Vulkan fbo_keep_load).
        let packet = plan.encode(BASE, 0x809).unwrap();
        assert_eq!(packet.draws.len(), 2);
        if !strict_audit() {
            assert_eq!(ptr(&packet.draws[0], 352), tex0.mapping.gpu_va);
            assert_eq!(ptr(&packet.draws[1], 352), tex1.mapping.gpu_va);
        }
    }

    #[test]
    fn encode_packed_clone_preserves_flip_y_viewport_and_depth_range() {
        use g31_compiler::graphics::{Stage, compile_general_shader, link};
        let vs = compile_general_shader(
            Stage::Vertex,
            "#version 300 es
             layout(location = 0) in vec2 pos;
             layout(location = 1) in vec2 uv;
             uniform vec4 offset;
             out vec2 v_uv;
             void main() { v_uv = uv; gl_Position = vec4(pos + offset.xy, 0.0, 1.0); }",
        )
        .unwrap();
        let fs = compile_general_shader(
            Stage::Fragment,
            "#version 300 es
             precision highp float;
             uniform vec4 tint;
             in vec2 v_uv;
             out vec4 color;
             void main() { color = vec4(v_uv, 0.0, 1.0) * tint; }",
        )
        .unwrap();
        let p_gen = link(&vs, &fs).unwrap();
        assert!(p_gen.is_general());
        assert!(!p_gen.uses_uniform_buffer());
        assert_eq!(p_gen.uniform_words(), 8);

        let vs_ubuf = compile_general_shader(
            Stage::Vertex,
            "#version 300 es
             layout(location = 0) in vec2 pos;
             layout(location = 1) in vec2 uv;
             uniform vec4 slots[20];
             out vec2 v_uv;
             void main() {
                 v_uv = uv;
                 int idx = int(uv.x * 15.0);
                 gl_Position = vec4(pos + slots[idx].xy, 0.0, 1.0);
             }",
        )
        .unwrap();
        let p_ubuf = link(&vs_ubuf, &fs).unwrap();
        assert!(p_ubuf.is_general());
        assert!(p_ubuf.uses_uniform_buffer());

        let vs_fixed = g31_compiler::graphics::compile_uv_vertex(
            "#version 300 es
             in vec2 pos;
             in vec2 uv;
             uniform vec4 shift;
             out vec2 v_uv;
             void main() { v_uv = uv; gl_Position = vec4(pos + shift.xy, 0.0, 1.0); }",
        )
        .unwrap();
        let fs_fixed = g31_compiler::graphics::compile_shader(
            Stage::Fragment,
            "#version 300 es
             precision highp float;
             uniform vec4 tint;
             in vec2 v_uv;
             out vec4 color;
             void main() { color = vec4(v_uv, 0.0, 1.0) * tint; }",
        )
        .unwrap();
        let p_fixed = link(&vs_fixed, &fs_fixed).unwrap();
        assert!(!p_fixed.is_general());

        let u_gen0 = [0.0f32, 0.0, 0.0, 0.0, 1.0, 0.2, 0.3, 1.0];
        let u_gen1 = [0.25f32, -0.25, 0.0, 0.0, 0.4, 0.8, 0.9, 1.0];
        let u_ubuf0 = vec![0.1f32; p_ubuf.uniform_words()];
        let mut u_ubuf1 = vec![0.2f32; p_ubuf.uniform_words()];
        u_ubuf1[0] = 0.7;
        let u_fix0 = [0.0f32, 0.0, 0.0, 0.0, 1.0, 0.2, 0.3, 1.0];
        let u_fix1 = [0.1f32, -0.1, 0.0, 0.0, 0.3, 0.7, 0.9, 1.0];

        let state = RasterState {
            flip_y: true,
            viewport: Some([64, 32, 800, 600]),
            depth_range: [0.2, 0.8],
            cull_back: true,
            ..RasterState::default()
        };
        let pts = [[[-0.5f32, -0.5], [0.5, -0.5], [0.0, 0.5]]; 2];
        let uvs = [[[0.0f32, 0.0], [1.0, 0.0], [0.5, 1.0]]; 2];
        let extra = [[[[0.0f32, 0.0, 0.0, 1.0]; 3]; 3]; 2];
        let list_draws = [
            ListDraw::arrays(TriangleArrays {
                program: &p_gen,
                uniforms: &u_gen0,
                state: state.into(),
                texture: None,
                per_instance: 2,
                points: &pts,
                z: None,
                uv: None,
                colors: None,
                extra: Some(&extra),
            }),
            ListDraw::arrays(TriangleArrays {
                program: &p_gen,
                uniforms: &u_gen1,
                state: state.into(),
                texture: None,
                per_instance: 2,
                points: &pts,
                z: None,
                uv: None,
                colors: None,
                extra: Some(&extra),
            }),
            ListDraw::arrays(TriangleArrays {
                program: &p_ubuf,
                uniforms: &u_ubuf0,
                state: state.into(),
                texture: None,
                per_instance: 2,
                points: &pts,
                z: None,
                uv: None,
                colors: None,
                extra: Some(&extra),
            }),
            ListDraw::arrays(TriangleArrays {
                program: &p_ubuf,
                uniforms: &u_ubuf1,
                state: state.into(),
                texture: None,
                per_instance: 2,
                points: &pts,
                z: None,
                uv: None,
                colors: None,
                extra: Some(&extra),
            }),
            ListDraw::arrays(TriangleArrays {
                program: &p_fixed,
                uniforms: &u_fix0,
                state: state.into(),
                texture: None,
                per_instance: 2,
                points: &pts,
                z: None,
                uv: Some(&uvs),
                colors: None,
                extra: None,
            }),
            ListDraw::arrays(TriangleArrays {
                program: &p_fixed,
                uniforms: &u_fix1,
                state: state.into(),
                texture: None,
                per_instance: 2,
                points: &pts,
                z: None,
                uv: Some(&uvs),
                colors: None,
                extra: None,
            }),
        ];
        let (ref_draws, ref_lists) = packed::PreparedLists::prepare_draws(
            [1024, 768],
            4096,
            [0, 0, 0, 255].into(),
            &list_draws,
            false,
        )
        .unwrap()
        .unwrap()
        .into_parts();
        let cmds: Vec<BatchDraw<'_>> = ref_draws.iter().map(|r| r.draw).collect();
        let mut plan = Plan::new_for_rasters(&cmds, &ref_draws).unwrap();
        plan.packed = Some(&ref_lists);
        plan.extra = ref_draws.iter().map(|r| r.extra).collect();
        let base_bytes = ref_lists.validate(plan.draws.len()).unwrap();
        let aux_bytes = plan.aux_bytes(base_bytes);
        let mut dst = vec![0u8; base_bytes + aux_bytes];
        let mut frag = vec![0u8; plan.fragment_bytes()];
        let (hits, _) = plan
            .encode_packed_into_slice_tls(
                &mut dst,
                &mut frag,
                BASE,
                0x809,
                &vec![None; plan.draws.len()],
                &ref_lists,
                base_bytes,
                aux_bytes > 0,
                None,
            )
            .unwrap();
        assert_eq!(
            hits, 3,
            "general push, general ubuf, and fixed second draws must all hit clone path"
        );

        let read_vs_window = |draw_idx: usize| -> [u32; 6] {
            let off = draw_idx * GEOMETRY_BYTES + triangle::VS_PUSH;
            std::array::from_fn(|k| {
                u32::from_le_bytes(dst[off + k * 4..off + (k + 1) * 4].try_into().unwrap())
            })
        };
        let expected = [
            400.0f32.to_bits(),
            464.0f32.to_bits(),
            (-300.0f32).to_bits(),
            332.0f32.to_bits(),
            0.3f32.to_bits(),
            0.5f32.to_bits(),
        ];
        for draw_idx in 0..plan.draws.len() {
            assert_eq!(
                read_vs_window(draw_idx),
                expected,
                "draw {draw_idx} must preserve flip_y, viewport, and depth_range in VS_PUSH[0..6]"
            );
        }
    }

    /// A draw that reuses an earlier record must end up with the state a
    /// fresh record has, whatever format the pass renders to.
    #[test]
    fn encode_packed_clone_matches_a_fresh_record() {
        use g31_bifrost::raster::{BlendMode, TargetFormat};
        use g31_compiler::graphics::{
            Stage, compile_general_shader, compile_shader, compile_uv_vertex, link,
        };
        const FRAGMENT: &str = "#version 300 es
             precision highp float;
             in vec2 v_uv;
             out vec4 color;
             void main() { color = vec4(v_uv, 0.0, 1.0); }";
        let general = link(
            &compile_general_shader(
                Stage::Vertex,
                "#version 300 es
                 layout(location = 0) in vec2 pos;
                 layout(location = 1) in vec2 uv;
                 out vec2 v_uv;
                 void main() { v_uv = uv; gl_Position = vec4(pos, 0.0, 1.0); }",
            )
            .unwrap(),
            &compile_general_shader(Stage::Fragment, FRAGMENT).unwrap(),
        )
        .unwrap();
        let fixed = link(
            &compile_uv_vertex(
                "#version 300 es
                 in vec2 pos;
                 in vec2 uv;
                 out vec2 v_uv;
                 void main() { v_uv = uv; gl_Position = vec4(pos, 0.0, 1.0); }",
            )
            .unwrap(),
            &compile_shader(Stage::Fragment, FRAGMENT).unwrap(),
        )
        .unwrap();
        assert!(general.is_general() && !fixed.is_general());

        let points = [[[-0.5f32, -0.5], [0.5, -0.5], [0.0, 0.5]]; 2];
        let uv = [[[0.0f32, 0.0], [1.0, 0.0], [0.5, 1.0]]; 2];
        let extra = [[[[0.0f32, 0.0, 0.0, 1.0]; 3]; 3]; 2];
        let encode = |program: &Program, states: &[RasterState], format: TargetFormat| {
            let draws: Vec<ListDraw<'_>> = states
                .iter()
                .map(|&state| {
                    ListDraw::arrays(TriangleArrays {
                        program,
                        uniforms: &[],
                        state: state.into(),
                        texture: None,
                        per_instance: 2,
                        points: &points,
                        z: None,
                        uv: (!program.is_general()).then_some(&uv[..]),
                        colors: None,
                        extra: program.is_general().then_some(&extra[..]),
                    })
                })
                .collect();
            let (rasters, lists) = packed::PreparedLists::prepare_draws(
                [1024, 768],
                8192,
                [0; 4].into(),
                &draws,
                false,
            )
            .unwrap()
            .unwrap()
            .into_parts();
            let cmds: Vec<BatchDraw<'_>> = rasters.iter().map(|r| r.draw).collect();
            let mut plan = Plan::new_for_rasters(&cmds, &rasters).unwrap();
            plan.packed = Some(&lists);
            plan.extra = rasters.iter().map(|r| r.extra).collect();
            plan.target_formats[0] = format;
            let base_bytes = lists.validate(plan.draws.len()).unwrap();
            let aux_bytes = plan.aux_bytes(base_bytes);
            let mut geometry = vec![0u8; base_bytes + aux_bytes];
            let mut fragment = vec![0u8; plan.fragment_bytes()];
            let (clones, _) = plan
                .encode_packed_into_slice_tls(
                    &mut geometry,
                    &mut fragment,
                    BASE,
                    0x809,
                    &vec![None; plan.draws.len()],
                    &lists,
                    base_bytes,
                    aux_bytes > 0,
                    None,
                )
                .unwrap();
            // Primitive flags, then fragment properties to stencil, then blend.
            let last = (plan.draws.len() - 1) * GEOMETRY_BYTES;
            let word =
                |at: usize| u32::from_le_bytes(geometry[last + at..][..4].try_into().unwrap());
            let state: Vec<u32> = [232, 320]
                .into_iter()
                .chain((triangle::FS + 16..triangle::FS + 48).step_by(4))
                .chain((triangle::FS + 64..triangle::FS + 80).step_by(4))
                .map(word)
                .collect();
            (clones, state)
        };

        let replace = RasterState::default();
        let alpha = RasterState {
            blend: BlendMode::SrcAlpha,
            ..replace
        };
        let other_vertex = RasterState {
            first_provoking: !replace.first_provoking,
            ..replace
        };
        for program in [&general, &fixed] {
            for format in [
                TargetFormat::Rgba8,
                TargetFormat::R8,
                TargetFormat::Rg8,
                TargetFormat::Srgb8Alpha8,
                TargetFormat::Rg16Float,
                TargetFormat::Rgba16Float,
                TargetFormat::Rgb565,
                TargetFormat::Rgb10A2,
            ] {
                let (clones, reused) = encode(program, &[replace, alpha], format);
                assert_eq!(clones, 1, "{format:?}: the second draw reuses the first");
                let (_, fresh) = encode(program, &[alpha], format);
                assert_eq!(
                    reused,
                    fresh,
                    "{format:?}, general {}",
                    program.is_general()
                );
            }
            let (_, second) = encode(program, &[replace, other_vertex], TargetFormat::Rgba8);
            let (_, fresh) = encode(program, &[other_vertex], TargetFormat::Rgba8);
            assert_eq!(
                second,
                fresh,
                "provoking vertex, general {}",
                program.is_general()
            );
        }
    }
}
