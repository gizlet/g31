//! Ultra-thin direct submit fast path for 1-2 draw single-sample passes
//! (`Inputs::Quad`, `Inputs::General` arrays, and external/inline
//! `GeneralMesh` draws, with up to 2 ordinary textures).
//!
//! Skips `PreparedLists`, `Lists`, `Plan`, `CodeBudget`, `blends::Library`, and
//! intermediate vertex staging buffers completely, stamping descriptors and
//! quad vertices straight into the pooled geometry/fragment BOs while
//! preserving every `f49`, lease, CRC, `SubmittedHook`, and `FastCache`
//! invariant. Any unsupported shape returns `Ok(None)` so callers fall back
//! cleanly to `PreparedLists::prepare_draws` + `submit_lists_deferred_waits_opts`.

use super::*;
use crate::ClearColor;
use crate::ColorAttachment;
use g31_bifrost::raster::{ColorState, Primitive};
use g31_bifrost::triangle::list::{self, GeneralMeshLayout, Layout};

pub(super) enum DrawKind<'a> {
    Quad {
        points: &'a [[[f32; 2]; 3]],
        /// Zero without any, as in a clear.
        uv: Option<&'a [[[f32; 2]; 3]]>,
        layout: Layout,
    },
    GeneralArrays {
        points: &'a [[[f32; 2]; 3]],
        z: Option<&'a [[f32; 3]]>,
        extra: Option<&'a [[[[f32; 4]; 3]; 3]]>,
        attrs: u8,
        layout: Layout,
    },
    Mesh {
        mesh: &'a packed::GeneralMesh,
        layout: GeneralMeshLayout,
        inline: bool,
    },
}

pub(super) struct FastDraw<'a> {
    pub(super) program: &'a Program,
    pub(super) uniforms: &'a [f32],
    pub(super) texture: Option<&'a super::super::raster::SampledImage>,
    pub(super) state: RasterState,
    pub(super) kind: DrawKind<'a>,
    pub(super) arena_off: usize,
    pub(super) tex_table_off: Option<usize>,
    pub(super) code_off: u64,
    pub(super) blend_off: Option<u64>,
    pub(super) depth_pair: bool,
}

const MAX_FAST_DRAWS: usize = 3;
/// Longest buffer list of the fragment job.
const MAX_FS_BUFFERS: usize = 20;
/// Longest buffer list of the vertex job.
const MAX_VT_BUFFERS: usize = 16;
/// Most separate images (render targets, external images) a pass samples.
const MAX_SAMPLED_PLANES: usize = 6;
const PRE_FRAME_CODE_ID: u64 = u64::MAX - 1;

struct CachedPreFrameShader {
    bytes: std::sync::Arc<[u8]>,
    wait_6: bool,
    wait_7: bool,
}

fn cached_pre_frame_shader() -> io::Result<&'static CachedPreFrameShader> {
    static SHADER: std::sync::OnceLock<CachedPreFrameShader> = std::sync::OnceLock::new();
    if let Some(s) = SHADER.get() {
        return Ok(s);
    }
    let compiled = g31_bifrost::pre_frame_color_shader().map_err(io::Error::other)?;
    Ok(SHADER.get_or_init(|| CachedPreFrameShader {
        bytes: std::sync::Arc::from(compiled.bytes),
        wait_6: compiled.wait_6,
        wait_7: compiled.wait_7,
    }))
}

fn is_fullscreen_identity_preload(points: &[[[f32; 2]; 3]], uv: Option<&[[[f32; 2]; 3]]>) -> bool {
    const FULL_TRI_PTS: [[[f32; 2]; 3]; 1] = [[[-1., -1.], [3., -1.], [-1., 3.]]];
    const FULL_TRI_UV: [[[f32; 2]; 3]; 1] = [[[0., 0.], [2., 0.], [0., 2.]]];
    const FULL_QUAD_PTS: [[[f32; 2]; 3]; 2] = [
        [[-1., -1.], [1., -1.], [-1., 1.]],
        [[1., -1.], [1., 1.], [-1., 1.]],
    ];
    const FULL_QUAD_UV: [[[f32; 2]; 3]; 2] = [
        [[0., 0.], [1., 0.], [0., 1.]],
        [[1., 0.], [1., 1.], [0., 1.]],
    ];
    let Some(uv) = uv else {
        return false;
    };
    (points == FULL_TRI_PTS && uv == FULL_TRI_UV) || (points == FULL_QUAD_PTS && uv == FULL_QUAD_UV)
}

#[derive(Clone, Copy)]
struct PreFramePlan<'a> {
    tex: &'a super::super::raster::SampledImage,
    geom_off: usize,
    code_off: u64,
    wait_6: bool,
    wait_7: bool,
}

struct FastPlan<'a> {
    draws: [Option<FastDraw<'a>>; MAX_FAST_DRAWS],
    count: usize,
    pre_frame: Option<PreFramePlan<'a>>,
    code_progs: [Option<&'a Program>; MAX_FAST_DRAWS],
    code_prog_count: usize,
    blend_bins: [Option<std::sync::Arc<[u8]>>; MAX_FAST_DRAWS],
    blend_bin_count: usize,
    code_ids: [u64; MAX_FAST_DRAWS * 2],
    code_id_count: usize,
    code_len: usize,
    geom_bytes: u32,
    frag_bytes: usize,
    heap_bytes: u32,
    output_bytes: u64,
    output_offset: u32,
    color_layout: crate::StorageLayout,
    target_format: crate::TargetFormat,
    /// Nobody stores the color, see `MemoryKind::Unseen`.
    unseen: bool,
    order: StoreOrder,
    clear: ClearColor,
    size: [u32; 2],
    stride: u32,
    texture_features: [u64; 4],
    depth: Option<DepthInfo>,
    store_zs: bool,
    allow_crc: bool,
    tile_bounds: Option<[u32; 4]>,
    forward_pixels: bool,
    /// The number before that of the first job.
    first_job: u16,
    /// How much of a heap the pass needs, and where that starts if others use the rest.
    heap_part: u32,
    heap_start: Option<u32>,
}

pub(super) type BlendEntry = (u64, std::sync::Arc<[u8]>);

type ParsedDraw<'a> = (
    &'a Program,
    &'a [f32],
    Option<&'a super::super::raster::SampledImage>,
    RasterState,
    DrawKind<'a>,
    usize,
    usize,
);

#[cold]
#[inline(never)]
pub(super) fn validate_depth_attachment(
    device: &Device,
    dst: ColorAttachment<'_>,
    color_offset: u32,
    size: [u32; 2],
    d: DepthStencil<'_>,
) -> io::Result<bool> {
    if d.format != crate::DepthFormat::D24S8 {
        return Ok(false);
    }
    check_depth(device, dst, color_offset, size, d)?;
    Ok(true)
}

/// Whether a pass can draw into this depth buffer and this color, whatever the
/// format of the depth.
pub(super) fn check_depth(
    device: &Device,
    dst: ColorAttachment<'_>,
    color_offset: u32,
    size: [u32; 2],
    d: DepthStencil<'_>,
) -> io::Result<()> {
    if d.buffer.file_id() != device.id()
        || d.buffer.is_heap()
        || !(0.0..=1.0).contains(&d.clear_depth)
        || !d.fits(size)?
        || !d.disjoint_from_color(dst, color_offset)?
    {
        return Err(invalid("invalid packed depth attachment"));
    }
    Ok(())
}

#[inline(never)]
fn parse_general_arrays<'a>(
    a: &packed::TriangleArrays<'a>,
    attrs: u8,
    inputs: list::Inputs,
) -> io::Result<Option<ParsedDraw<'a>>> {
    let expects_extra = attrs > 1;
    if a.uv.is_some()
        || a.extra.is_some() != expects_extra
        || a.z
            .is_some_and(|rows| rows.iter().flatten().any(|v| !v.is_finite()))
        || a.extra.is_some_and(|rows| {
            rows.iter()
                .flatten()
                .flatten()
                .flatten()
                .any(|v| !v.is_finite())
        })
    {
        return Ok(None);
    }
    let layout = Layout::with_primitive(a.points.len() * 3, inputs, 3).map_err(io::Error::other)?;
    let bytes = layout.bytes();
    Ok(Some((
        a.program,
        a.uniforms,
        a.texture,
        *a.state,
        DrawKind::GeneralArrays {
            points: a.points,
            z: a.z,
            extra: a.extra,
            attrs,
            layout,
        },
        a.points.len(),
        bytes,
    )))
}

#[inline(never)]
fn parse_mesh_draw<'a>(
    mesh: &'a packed::GeneralMesh,
    program: &'a Program,
    uniforms: &'a [f32],
    texture: Option<&'a super::super::raster::SampledImage>,
    state: &RasterState,
) -> io::Result<Option<ParsedDraw<'a>>> {
    if !mesh.fits(program)
        || !packed::is_fixed_mesh(state, program)
        || (state.primitive, mesh.primitive()) != (Primitive::Triangles, Primitive::Triangles)
        || mesh.primitives() == 0
        || mesh.primitives() > packed::MAX_MESH_PASS_TRIANGLES
    {
        return Ok(None);
    }
    let Some(inputs) = packed::Inputs::for_program(program) else {
        return Ok(None);
    };
    let layout = mesh.draw_layout(inputs)?;
    let inline = mesh.is_inline();
    let bytes = if inline {
        if layout.input_bytes() > mesh.bytes() {
            return Ok(None);
        }
        layout.input_bytes().next_multiple_of(64) + layout.output_bytes()
    } else {
        layout.output_bytes()
    };
    Ok(Some((
        program,
        uniforms,
        texture,
        *state,
        DrawKind::Mesh {
            mesh,
            layout,
            inline,
        },
        mesh.primitives(),
        bytes,
    )))
}

/// One draw of a pass, checked, and what it needs from the pass.
pub(super) struct Parsed<'a> {
    pub(super) draw: FastDraw<'a>,
    pub(super) triangles: usize,
    pub(super) arena_bytes: usize,
    pub(super) blend: Option<BlendEntry>,
}

/// None if the draw needs the general path.
pub(super) fn parse_draw<'a>(
    device: &Device,
    draw: &packed::ListDraw<'a>,
    size: [u32; 2],
    format: crate::TargetFormat,
    has_depth: bool,
) -> io::Result<Option<Parsed<'a>>> {
    let mut blend = None;
    let (program, uniforms, texture, state, kind, tris, arena_bytes) = match draw {
        packed::ListDraw::Arrays(a) => {
            if !a.valid_shape()
                || a.colors.is_some()
                || a.state.primitive != Primitive::Triangles
                || a.points.len() > packed::MAX_PACKED_TRIANGLES
                || a.points.iter().flatten().flatten().any(|v| !v.is_finite())
            {
                return Ok(None);
            }
            match packed::Inputs::for_program(a.program) {
                Some(packed::Inputs::Quad) => {
                    if a.z.is_some() || a.extra.is_some() {
                        return Ok(None);
                    }
                    let layout = Layout::with_primitive(a.points.len() * 3, list::Inputs::XyUv, 3)
                        .map_err(io::Error::other)?;
                    let bytes = layout.bytes();
                    (
                        a.program,
                        a.uniforms,
                        a.texture,
                        *a.state,
                        DrawKind::Quad {
                            points: a.points,
                            uv: a.uv,
                            layout,
                        },
                        a.points.len(),
                        bytes,
                    )
                }
                Some(packed::Inputs::General {
                    attrs,
                    streams,
                    integers,
                }) if attrs <= 4 => {
                    let inputs = list::Inputs::General {
                        attrs,
                        streams,
                        integers,
                    };
                    let Some(parsed_draw) = parse_general_arrays(a, attrs, inputs)? else {
                        return Ok(None);
                    };
                    parsed_draw
                }
                _ => return Ok(None),
            }
        }
        packed::ListDraw::GeneralMesh {
            mesh,
            program,
            uniforms,
            texture,
            state,
        } => {
            let Some(parsed_draw) = parse_mesh_draw(mesh, program, uniforms, *texture, state)?
            else {
                return Ok(None);
            };
            parsed_draw
        }
        packed::ListDraw::Indexed { .. } => return Ok(None),
    };

    // Conservative per-draw gate: single-sample, no TLS, no uniform
    // buffer, <=2 ordinary textures, fast push constants. Slot-0 blend
    // shaders (e.g. Arithmetic / Logic) are cached in `blends`.
    let color0 = ColorState {
        blend: state.blend,
        mask: state.color_mask,
    };
    if !packed::compatible(program)
        || !program.has_fast_push()
        || program.uses_uniform_buffer()
        || program.fragment_config().tls_per_thread != 0
        || program.polygon_input()
        || program.texel_count_slot().is_some()
        || (program.size_only() && texture.is_some())
        || uniforms.len() != program.uniform_words()
        || state.color_mask > 15
        || state.position_w.is_some()
        || state.flat_integer.is_some()
        || state.texel_extent.is_some()
        || state.programmable_point_size
        || texture.is_some() != program.needs_sampled_image()
    {
        return Ok(None);
    }
    if color0.needs_shader() {
        blend = Some(compile_blend_slot0(program, &state, color0, format)?);
    }
    state
        .validate_raster(size, has_depth)
        .map_err(io::Error::other)?;
    let mut depth_pair = false;
    let view_count = texture.map_or(0, |t| t.view_count());
    if !super::super::raster::pair::matches_views(program, view_count) {
        return Ok(None);
    }
    if let Some(tex) = texture {
        let max_views = if program.is_general() {
            g31_bifrost::texture::pair::MAX_MULTI_SAMPLERS
        } else {
            2
        };
        if !(1..=max_views).contains(&view_count) || tex.info.texels().is_some() {
            return Ok(None);
        }
        tex.validate(device)?;
        if view_count >= 2 {
            if tex
                .views()
                .any(|v| v.attachment_load || !super::super::raster::pair::ordinary(v.info))
            {
                return Ok(None);
            }
        } else if program.is_general() {
            if !super::super::raster::pair::ordinary(tex.info) {
                return Ok(None);
            }
        } else {
            depth_pair = tex.info.plane().is_some_and(|p| p.depth_pair);
            if depth_pair != program.restores_depth() || program.sampler().is_none() {
                return Ok(None);
            }
        }
    }
    Ok(Some(Parsed {
        draw: FastDraw {
            program,
            uniforms,
            texture,
            state,
            kind,
            arena_off: 0,
            tex_table_off: None,
            code_off: 0,
            blend_off: None,
            depth_pair,
        },
        triangles: tris,
        arena_bytes,
        blend,
    }))
}

#[cold]
#[inline(never)]
pub(super) fn compile_blend_slot0(
    program: &Program,
    state: &RasterState,
    color0: ColorState,
    format: crate::TargetFormat,
) -> io::Result<(u64, std::sync::Arc<[u8]>)> {
    let colors = blends::single(state);
    let active = u8::from(state.color_mask != 0);
    blends::validate(program, &colors, active)?;
    blends::compile_single_slot0(color0, format)
}

#[cold]
#[inline(never)]
fn attach_blend_bins(
    parsed: &mut [Option<FastDraw<'_>>],
    draw_blends: &mut [Option<BlendEntry>; MAX_FAST_DRAWS],
    code_ids: &mut [u64; MAX_FAST_DRAWS * 2],
    code_id_count: &mut usize,
    code_len: &mut usize,
    blend_bins: &mut [Option<std::sync::Arc<[u8]>>; MAX_FAST_DRAWS],
    blend_bin_count: &mut usize,
) -> bool {
    if !(*code_len).is_multiple_of(16) {
        return false;
    }
    let count = parsed.len();
    let mut uniq_ids = [0u64; MAX_FAST_DRAWS];
    let mut uniq_bins: [Option<std::sync::Arc<[u8]>>; MAX_FAST_DRAWS] = [None, None, None];
    let mut uniq_count = 0usize;
    let mut draw_ids = [0u64; MAX_FAST_DRAWS];
    for i in 0..count {
        if let Some((id, bytes)) = draw_blends[i].take() {
            draw_ids[i] = id;
            if !uniq_ids[..uniq_count].contains(&id) {
                let mut pos = uniq_count;
                while pos > 0 && uniq_ids[pos - 1] > id {
                    uniq_ids[pos] = uniq_ids[pos - 1];
                    uniq_bins[pos] = uniq_bins[pos - 1].take();
                    pos -= 1;
                }
                uniq_ids[pos] = id;
                uniq_bins[pos] = Some(bytes);
                uniq_count += 1;
            }
        }
    }
    let mut offsets = [0u64; MAX_FAST_DRAWS];
    for k in 0..uniq_count {
        let bytes = uniq_bins[k].take().unwrap();
        offsets[k] = *code_len as u64;
        *code_len += bytes.len();
        code_ids[*code_id_count] = uniq_ids[k];
        *code_id_count += 1;
        blend_bins[k] = Some(bytes);
    }
    *blend_bin_count = uniq_count;
    for i in 0..count {
        let id = draw_ids[i];
        if id != 0 {
            let k = (0..uniq_count).find(|&k| uniq_ids[k] == id).unwrap();
            parsed[i].as_mut().unwrap().blend_off = Some(offsets[k]);
        }
    }
    true
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn encode_multi_tex(
    program: &Program,
    tex: &super::super::raster::SampledImage,
    tex_table_off: Option<usize>,
    texture_features: [u64; 4],
    addresses: Addresses,
    geometry: u64,
    dst_slice: &mut [u8],
    rec: &mut [u8; GEOMETRY_BYTES],
) -> io::Result<()> {
    if program.is_general() {
        let off = tex_table_off.ok_or_else(|| invalid("missing general sampler table slot"))?;
        let mut infos = [tex.info; g31_bifrost::texture::pair::MAX_MULTI_SAMPLERS];
        let mut count = 0usize;
        for (slot, v) in infos.iter_mut().zip(tex.views()) {
            *slot = v.info;
            count += 1;
        }
        let descs =
            super::super::raster::pair::multi_descriptors(&infos[..count], texture_features)?;
        let table =
            g31_bifrost::texture::pair::encode_multi_table(&descs).map_err(io::Error::other)?;
        dst_slice[off..off + g31_bifrost::texture::pair::MULTI_TABLE_BYTES].copy_from_slice(&table);
        let table_va = addresses
            .geometry
            .checked_add(off as u64)
            .ok_or_else(|| invalid("sampler table address overflow"))?;
        g31_bifrost::texture::pair::bind_multi_table(rec, table_va, descs.len())
            .map_err(io::Error::other)
    } else if let Some(second) = &tex.second {
        let views =
            super::super::raster::pair::descriptors(tex.info, second.info, texture_features)?;
        g31_bifrost::texture::pair::bind(rec, geometry, &views).map_err(io::Error::other)
    } else {
        Ok(())
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn encode_general_arrays(
    points: &[[[f32; 2]; 3]],
    z: Option<&[[f32; 3]]>,
    extra: Option<&[[[[f32; 4]; 3]; 3]]>,
    attrs: u8,
    layout: Layout,
    arena_off: usize,
    geometry: u64,
    arena_va: u64,
    dst_slice: &mut [u8],
    rec: &mut [u8; GEOMETRY_BYTES],
) -> io::Result<()> {
    layout.bind_fast(rec, geometry, arena_va);
    let staged = points.len() * 3 * layout.stride();
    let payload = &mut dst_slice[arena_off..arena_off + staged];
    let attr_count = usize::from(attrs);
    for (t_idx, pts) in points.iter().enumerate() {
        let mut rows = [[[0.0f32; 4]; 3]; 4];
        let z_tri = z.map(|rows| rows[t_idx]);
        for j in 0..3 {
            rows[0][j] = [pts[j][0], pts[j][1], z_tri.map_or(0.0, |v| v[j]), 1.0];
        }
        if let Some(ex) = extra {
            rows[1..attr_count].copy_from_slice(&ex[t_idx][..(attr_count - 1)]);
        }
        layout
            .write_general_prim_fast(payload, t_idx, 3, &rows[..attr_count])
            .map_err(io::Error::other)?;
    }
    Ok(())
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn encode_mesh_draw(
    mesh: &packed::GeneralMesh,
    layout: GeneralMeshLayout,
    inline: bool,
    program: &Program,
    state: &RasterState,
    arena_off: usize,
    geometry: u64,
    arena_va: u64,
    code: u64,
    mesh_va: Option<u64>,
    dst_slice: &mut [u8],
    rec: &mut [u8; GEOMETRY_BYTES],
) -> io::Result<()> {
    let (inputs_va, outputs_va) = if inline {
        let in_bytes = layout.input_bytes();
        mesh.write_payload_into(&mut dst_slice[arena_off..arena_off + in_bytes])?;
        let out_va = arena_va + in_bytes.next_multiple_of(64) as u64;
        (arena_va, out_va)
    } else {
        let in_va = mesh_va.ok_or_else(|| invalid("missing general mesh GPU buffer"))?;
        (in_va, arena_va)
    };
    let idvs = if direct::in_halves(program, state, &direct::Shape::whole(&layout)) {
        let (pw, vw) = program.idvs_wide();
        program
            .idvs_entries()
            .map(|(p, v)| (code + p as u64, code + v as u64, pw, vw))
    } else {
        None
    };
    if let Some((pos_va, var_va, pos_wide, var_wide)) = idvs {
        layout.bind_idvs_fast(
            rec, geometry, inputs_va, outputs_va, pos_va, var_va, pos_wide, var_wide,
        );
    } else {
        layout.bind_split_fast(rec, geometry, inputs_va, outputs_va);
    }
    Ok(())
}

#[cold]
#[inline(never)]
fn upload_code_cold(
    code: &Buffer,
    code_progs: &[Option<&Program>],
    blend_bins: &[Option<std::sync::Arc<[u8]>>],
) -> io::Result<()> {
    let mut off = 0u64;
    for prog in code_progs.iter().flatten() {
        let bytes = prog.code();
        code.write(off, bytes)?;
        off += bytes.len() as u64;
    }
    for blend in blend_bins.iter().flatten() {
        code.write(off, blend)?;
        off += blend.len() as u64;
    }
    code.seal();
    Ok(())
}

#[cold]
#[inline(never)]
fn bind_checksums(
    device: &Device,
    checksums: &Checksums,
    fragment: &Buffer,
    frame: &mut [u8],
    fs_stack: &mut [u32; MAX_FS_BUFFERS],
    fs_len: &mut usize,
    fs_buffers: &mut Vec<Buffer>,
) -> io::Result<()> {
    let table = checksums.bind(device, frame)?;
    fragment.write(0, frame)?;
    let ch = table.handle();
    if !fs_stack[..*fs_len].contains(&ch) {
        let pos = fs_stack[..*fs_len].partition_point(|&h| h < ch);
        fs_stack.copy_within(pos..*fs_len, pos + 1);
        fs_stack[pos] = ch;
        *fs_len += 1;
    }
    let pos = fs_buffers.partition_point(|b| b.handle() < ch);
    if fs_buffers.get(pos).is_none_or(|b| b.handle() != ch) {
        fs_buffers.insert(pos, table);
    }
    Ok(())
}

/// Tiny insertion sort + in-place dedup by GEM handle for 5..12 FS BOs.
/// Avoids instantiating `slice::sort_unstable_by_key` (~3 KiB pdqsort in L1I).
#[inline]
fn sort_dedup_buffers(bufs: &mut Vec<Buffer>) {
    let len = bufs.len();
    for i in 1..len {
        let mut j = i;
        while j > 0 && bufs[j - 1].handle() > bufs[j].handle() {
            bufs.swap(j - 1, j);
            j -= 1;
        }
    }
    bufs.dedup_by_key(|b| b.handle());
}

/// Distinct GEM handles. Zero is never a handle and marks a taken slot.
struct Handles<const N: usize> {
    list: [u32; N],
    len: usize,
}

impl<const N: usize> Handles<N> {
    /// Starts with `len` slots taken by buffers that are not known yet.
    fn after(len: usize) -> Self {
        Self { list: [0; N], len }
    }

    /// False when the list is full and does not have `handle`.
    fn add(&mut self, handle: u32) -> bool {
        if !self.list[..self.len].contains(&handle) {
            let Some(slot) = self.list.get_mut(self.len) else {
                return false;
            };
            *slot = handle;
            self.len += 1;
        }
        true
    }
}

/// Whether the fixed-size lists of [`BufferLists`] can hold every buffer of
/// the pass. One that needs more takes the general path.
#[inline]
fn buffers_fit(
    pre_frame: Option<&super::super::raster::SampledImage>,
    draws: &[Option<FastDraw<'_>>],
    depth: bool,
) -> bool {
    // Geometry, fragment, code, heap and colour. Depth adds its own buffer,
    // and `bind_checksums` may add the CRC table of the colour buffer.
    let mut fs = Handles::<MAX_FS_BUFFERS>::after(if depth { 7 } else { 5 });
    let mut planes: [Option<&Buffer>; MAX_SAMPLED_PLANES] = [None; MAX_SAMPLED_PLANES];
    let textures = draws.iter().flatten().filter_map(|d| d.texture);
    for view in pre_frame
        .into_iter()
        .chain(textures)
        .flat_map(|t| t.views())
    {
        if !fs.add(view.buffer.handle())
            || view.source.as_ref().is_some_and(|s| !fs.add(s.handle()))
        {
            return false;
        }
        if let Some(plane) = view.sampled_plane()
            && !planes.iter().flatten().any(|old| old.shares_image(plane))
        {
            let Some(free) = planes.iter_mut().find(|p| p.is_none()) else {
                return false;
            };
            *free = Some(plane);
        }
    }
    // Geometry, code and heap, then the main buffer of each mesh. A staged
    // mesh may not have been uploaded yet, so its handle is not known.
    let meshes = || {
        draws.iter().flatten().filter_map(|d| match &d.kind {
            DrawKind::Mesh {
                mesh,
                inline: false,
                ..
            } => Some(mesh),
            _ => None,
        })
    };
    let mut vt = Handles::<MAX_VT_BUFFERS>::after(3 + meshes().count());
    meshes().all(|mesh| {
        mesh.extra_gpu_bos()
            .iter()
            .flatten()
            .all(|bo| vt.add(bo.handle()))
    })
}

/// GPU buffers of the meshes that a pass does not inline.
#[derive(Default)]
struct MeshBuffers {
    vas: [Option<u64>; MAX_FAST_DRAWS],
    main: [Option<Buffer>; MAX_FAST_DRAWS],
    extra: Vec<Buffer>,
}

/// Buffers of both jobs of a pass.
struct BufferLists<'a> {
    vt_handles: [u32; MAX_VT_BUFFERS],
    vt_len: usize,
    fs_stack: [u32; MAX_FS_BUFFERS],
    fs_len: usize,
    /// Everything the pass keeps alive, mesh buffers included.
    fs_buffers: Vec<Buffer>,
    sampled_planes: [&'a Buffer; MAX_SAMPLED_PLANES],
    sampled_len: usize,
}

impl FastPlan<'_> {
    /// The checksums of this pass if it keeps any. It has to clear and store
    /// all of the color image and have a depth image.
    fn checksums(&self, dst: ColorAttachment<'_>) -> Option<Checksums> {
        if !crc_enabled()
            || self.depth.is_none()
            || !self.allow_crc
            || !self.store_zs
            || self.order != StoreOrder::Rgba
        {
            return None;
        }
        let color = ColorAttachment {
            size: self.size,
            stride: self.stride,
            ..dst
        };
        Checksums::new(color, self.target_format, self.output_offset, self.clear)
    }

    #[inline]
    fn mesh_buffers(&self, device: &Device) -> io::Result<MeshBuffers> {
        let mut meshes = MeshBuffers::default();
        for (i, draw) in self.draws.iter().enumerate() {
            if let Some(d) = draw
                && let DrawKind::Mesh {
                    mesh,
                    inline: false,
                    ..
                } = &d.kind
            {
                let (bo, off) = mesh.gpu_slice(device)?;
                meshes.vas[i] = Some(bo.gpu_va() + off);
                meshes.main[i] = Some(bo);
                meshes
                    .extra
                    .extend(mesh.extra_gpu_bos().iter().flatten().cloned());
            }
        }
        Ok(meshes)
    }

    /// Collect the buffers of both jobs. `scratch` is geometry, fragment,
    /// code and heap. `buffers_fit` has turned away a pass with too many.
    #[inline]
    fn buffer_lists<'b>(
        &'b self,
        scratch: [&Buffer; 4],
        dst: &'b Buffer,
        depth: Option<&Buffer>,
        meshes: MeshBuffers,
    ) -> BufferLists<'b> {
        // Minimal VT handles on stack (no sort needed for panfrost submit).
        let [geometry, fragment, code, heap] = scratch;
        let mut vt_handles = [0u32; MAX_VT_BUFFERS];
        let mut vt_len = 0usize;
        let of_draws = (self.count != 0).then_some([geometry, code, heap]);
        for bo in of_draws
            .into_iter()
            .flatten()
            .chain(meshes.main.iter().flatten())
            .chain(&meshes.extra)
        {
            let h = bo.handle();
            if !vt_handles[..vt_len].contains(&h) {
                vt_handles[vt_len] = h;
                vt_len += 1;
            }
        }

        // Sorted/deduped FS buffers (sort required for AB-BA bo.lock() order).
        let mut fs_buffers: Vec<Buffer> = crate::submit::take_buffer_vec(18);
        match of_draws {
            Some(_) => fs_buffers.extend(scratch.into_iter().cloned()),
            None => fs_buffers.push(fragment.clone()),
        }
        fs_buffers.push(dst.clone());
        fs_buffers.extend(depth.cloned());
        let mut sampled_planes = [dst; MAX_SAMPLED_PLANES];
        let mut sampled_len = 0usize;
        let textures = self.draws.iter().flatten().filter_map(|d| d.texture);
        for view in self
            .pre_frame
            .map(|pf| pf.tex)
            .into_iter()
            .chain(textures)
            .flat_map(|t| t.views())
        {
            fs_buffers.push(view.buffer.clone());
            fs_buffers.extend(view.source.clone());
            // The write lease of the pass covers what it samples from its own
            // images, such as another level of its target.
            if let Some(plane) = view.sampled_plane()
                && !sampled_planes[..sampled_len]
                    .iter()
                    .chain([&dst])
                    .chain(&depth)
                    .any(|old| old.shares_image(plane))
            {
                sampled_planes[sampled_len] = plane;
                sampled_len += 1;
            }
        }
        sort_dedup_buffers(&mut fs_buffers);
        let fs_len = fs_buffers.len();
        let mut fs_stack = [0u32; MAX_FS_BUFFERS];
        for (slot, bo) in fs_stack[..fs_len].iter_mut().zip(&fs_buffers) {
            *slot = bo.handle();
        }
        for bo in meshes.main.into_iter().flatten().chain(meshes.extra) {
            let h = bo.handle();
            let pos = fs_buffers.partition_point(|b| b.handle() < h);
            if fs_buffers.get(pos).is_none_or(|b| b.handle() != h) {
                fs_buffers.insert(pos, bo);
            }
        }
        BufferLists {
            vt_handles,
            vt_len,
            fs_stack,
            fs_len,
            fs_buffers,
            sampled_planes,
            sampled_len,
        }
    }
}

/// What the records of a pass have in common.
pub(super) struct RecordPass {
    pub(super) size: [u32; 2],
    pub(super) stride: u32,
    pub(super) clear: ClearColor,
    pub(super) heap_bytes: u32,
    pub(super) features: u64,
    pub(super) texture_features: [u64; 4],
    pub(super) target_format: crate::TargetFormat,
    pub(super) has_depth: bool,
    pub(super) forward_pixels: bool,
}

impl RecordPass {
    /// Encode a draw into a record that will be at `geometry`, without its
    /// place in the chain of jobs. Its vertices go to `dst_slice` at once.
    /// Only the first record of a pass needs the context of the tiler.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode(
        &self,
        d: &FastDraw<'_>,
        rec: &mut [u8; GEOMETRY_BYTES],
        geometry: u64,
        addresses: Addresses,
        tiler: bool,
        mesh_va: Option<u64>,
        dst_slice: &mut [u8],
    ) -> io::Result<()> {
        const EMPTY_LINKS: g31_bifrost::blend::Links = [None; 8];
        let mut vs_stack = [0u32; 64];
        let mut fs_stack = [0u32; 64];
        let program = d.program;
        let state = d.state;
        let code = addresses
            .code
            .checked_add(d.code_off)
            .ok_or_else(|| invalid("code address overflow"))?;
        let vl = program
            .push_into_for_instance(
                ShaderStage::Vertex,
                self.size,
                d.uniforms,
                state.instance_id,
                &mut vs_stack,
            )
            .map_err(io::Error::other)?;
        let fl = program
            .push_into(ShaderStage::Fragment, self.size, d.uniforms, &mut fs_stack)
            .map_err(io::Error::other)?;
        let stages = triangle::Stages {
            code: program.code(),
            fragment_entry: program.fragment_entry(),
            vertex_push: &vs_stack[..vl],
            fragment_push: &fs_stack[..fl],
            varying: program.interpolator_count() == 1
                && program.clip_distance_mask() == 0
                && !program.is_general(),
        };
        let head_points = match &d.kind {
            DrawKind::Quad { points, .. } | DrawKind::GeneralArrays { points, .. } => points[0],
            DrawKind::Mesh { mesh, .. } => mesh.first_head().0,
        };
        let tri = Triangle {
            size: self.size,
            stride: self.stride,
            points: head_points,
            color: [0; 4],
            clear: self.clear,
        };
        let draw_addrs = Addresses {
            code,
            geometry,
            ..addresses
        };
        tri.encode_linked_geometry_into_opt(
            rec,
            draw_addrs,
            self.features,
            stages,
            SampleMode::Single,
            self.heap_bytes,
            true,
            tiler,
        )
        .map_err(io::Error::other)?;
        if program.is_general() {
            let streams = program.interpolator_count();
            if streams > 0 {
                let words = program.flat_mask();
                triangle::bind_general_streams_in_place(rec, geometry, streams, words)
                    .map_err(io::Error::other)?;
            }
            if program.may_discard() {
                triangle::apply_discard_in_place(rec);
            }
        } else {
            if program.interpolator_count() > 1 {
                triangle::bind_smooth_streams_in_place(rec, geometry, program.interpolator_count())
                    .map_err(io::Error::other)?;
            }
            if program.may_discard() {
                triangle::apply_discard_in_place(rec);
            }
        }
        // Match `PreparedLists` head state (which places `uv[0]`/`z[0]` in
        // `state` for `TriangleArrays` and `GeneralMesh` draws).
        let head_state = match &d.kind {
            DrawKind::Quad { uv, .. } => RasterState {
                uv: uv.map(|rows| rows[0]),
                ..state
            },
            DrawKind::GeneralArrays { z, .. } => RasterState {
                position_z: z.map(|rows| rows[0]),
                ..state
            },
            DrawKind::Mesh { mesh, .. } => {
                let (_, first_z, first_extra) = mesh.first_head();
                let is_general = program.is_general();
                RasterState {
                    position_z: (program.position_components() >= 3).then_some(first_z),
                    uv: (!is_general && program.uv_attribute().is_some())
                        .then(|| first_extra[0].map(|v| [v[0], v[1]])),
                    colors: (!is_general && program.color_attribute().is_some())
                        .then_some(first_extra[1]),
                    ..state
                }
            }
        };
        let links = if let Some(boff) = d.blend_off {
            let pc = addresses
                .code
                .checked_add(boff)
                .ok_or_else(|| invalid("blend PC overflow"))?;
            let next = program.blend_return(0);
            let return_pc = if next == 0 {
                0
            } else {
                code.checked_add(next as u64)
                    .ok_or_else(|| invalid("blend return overflow"))?
            };
            let mut l = EMPTY_LINKS;
            l[0] = Some(g31_bifrost::blend::BlendLink { pc, return_pc });
            l
        } else {
            EMPTY_LINKS
        };
        head_state
            .apply_linked_trusted_target_format(
                rec,
                self.size,
                self.has_depth,
                &links,
                self.target_format,
            )
            .map_err(io::Error::other)?;
        if program.is_general() {
            triangle::bind_general_input_table(
                rec,
                geometry,
                program.general_attributes().len(),
                program.integer_inputs(),
            )
            .map_err(io::Error::other)?;
        }
        if let Some(tex) = d.texture {
            if tex.view_count() > 1 {
                encode_multi_tex(
                    program,
                    tex,
                    d.tex_table_off,
                    self.texture_features,
                    addresses,
                    geometry,
                    dst_slice,
                    rec,
                )?;
            } else if program.is_general() {
                let va = tex.info.mapping.gpu_va;
                rec[352..360].copy_from_slice(&va.to_le_bytes());
                let sampler = va
                    .checked_add(32)
                    .ok_or_else(|| invalid("sampler pointer overflow"))?;
                rec[360..368].copy_from_slice(&sampler.to_le_bytes());
                rec[520..524].copy_from_slice(&0x10001u32.to_le_bytes());
            } else {
                if d.depth_pair {
                    RasterState::apply_depth_restore(rec);
                }
                super::super::TextureTable::new(d.depth_pair, Some(program))
                    .bind(rec, tex.info.mapping.gpu_va)?;
            }
        }
        let fpk = forward::forward_pixels_single(self.forward_pixels, program, &head_state, false);
        forward::apply(fpk, &head_state, rec, program, self.target_format)?;
        program.fragment_config().apply(rec);
        program
            .fragment_config()
            .apply_window(rec, self.size[1], head_state.flip_y);

        let arena_va = addresses
            .geometry
            .checked_add(d.arena_off as u64)
            .ok_or_else(|| invalid("packed arena overflow"))?;
        match &d.kind {
            DrawKind::Quad { points, uv, layout } => {
                layout.bind_fast(rec, geometry, arena_va);
                // Stream packed [px, py, u, v] quad payload directly into
                // the mapped geometry BO with zero intermediate staging Vec.
                let payload = &mut dst_slice[d.arena_off..d.arena_off + points.len() * 48];
                for (t_idx, pts) in points.iter().enumerate() {
                    let uvs = uv.map_or([[0.; 2]; 3], |rows| rows[t_idx]);
                    let base = t_idx * 48;
                    for j in 0..3 {
                        let off = base + j * 16;
                        payload[off..off + 4].copy_from_slice(&pts[j][0].to_le_bytes());
                        payload[off + 4..off + 8].copy_from_slice(&pts[j][1].to_le_bytes());
                        payload[off + 8..off + 12].copy_from_slice(&uvs[j][0].to_le_bytes());
                        payload[off + 12..off + 16].copy_from_slice(&uvs[j][1].to_le_bytes());
                    }
                }
            }
            DrawKind::GeneralArrays {
                points,
                z,
                extra,
                attrs,
                layout,
            } => encode_general_arrays(
                points,
                *z,
                *extra,
                *attrs,
                *layout,
                d.arena_off,
                geometry,
                arena_va,
                dst_slice,
                rec,
            )?,
            DrawKind::Mesh {
                mesh,
                layout,
                inline,
            } => encode_mesh_draw(
                mesh,
                *layout,
                *inline,
                program,
                &head_state,
                d.arena_off,
                geometry,
                arena_va,
                code,
                mesh_va,
                dst_slice,
                rec,
            )?,
        }
        Ok(())
    }
}

impl<'a> FastPlan<'a> {
    #[allow(clippy::too_many_arguments)]
    fn try_build(
        device: &Device,
        size: [u32; 2],
        stride: u32,
        clear: ClearColor,
        draws: &[packed::ListDraw<'a>],
        dst: ColorAttachment<'_>,
        offset: u64,
        depth: Option<DepthStencil<'_>>,
        opts: packed::ListSubmitOpts,
        allow_in_audit: bool,
    ) -> io::Result<Option<Self>> {
        if (!allow_in_audit && strict_audit())
            || draws.len() > MAX_FAST_DRAWS
            || device.1.trace.is_some()
            || dst.size != size
            || dst.stride != stride
            || draws.iter().any(|draw| draw.place().is_some())
        {
            return Ok(None);
        }
        let offset = u32::try_from(offset).map_err(|_| invalid("packed color offset overflow"))?;
        dst.validate(device, offset)?;
        if let Some(d) = depth
            && !validate_depth_attachment(device, dst, offset, size, d)?
        {
            return Ok(None);
        }
        let color_layout = dst.buffer.storage_layout();
        let target_format = dst.buffer.target_format();
        let output_bytes = if color_layout.is_afbc() {
            u64::from(
                g31_bifrost::afbc_tiled_layout(size, 4)
                    .map_err(io::Error::other)?
                    .total_bytes,
            )
        } else {
            u64::from(stride) * u64::from(size[1])
        };
        if u64::from(offset)
            .checked_add(output_bytes)
            .is_none_or(|end| end > dst.buffer.size())
        {
            return Err(invalid("invalid triangle destination"));
        }

        // Promote full-attachment `color_preload_program` draw 0 on single-RT
        // color-only keep passes to Bifrost v7 hardware `Pre Frame 0` wallpaper
        // preload (`INTERSECT` + `clean_pixel_write_enable = 0`), ONLY when no
        // subsequent draw in the pass can FPK-kill the preload draw. On Mali-G31,
        // `Pre Frame 0` runs before the polygon list and cannot be FPK-killed by
        // opaque full-mask `Replace` draws (`fbo_mrt_blit`, `fbo_keep_load`),
        // whereas blended / partial-color-mask draws (`fbo_feedback_atlas` Draw
        // 0..5) cannot FPK-kill preload anyway and win by eliminating the extra
        // Vertex+Tiler jobs and clean-tile DRAM writeback.
        let can_fpk_kill_preload = draws.len() >= 2
            && draws[1..].iter().any(|d| {
                let (s, may_discard) = match d {
                    packed::ListDraw::Arrays(a) => (&a.state, a.program.may_discard()),
                    packed::ListDraw::GeneralMesh { state, program, .. } => {
                        (state, program.may_discard())
                    }
                    packed::ListDraw::Indexed { state, program, .. } => {
                        (state, program.may_discard())
                    }
                };
                !may_discard
                    && s.color_mask == 15
                    && s.blend == g31_bifrost::raster::BlendMode::Replace
                    && !s.alpha_to_coverage
                    && !s.alpha_to_one
                    && s.sample_mask == u16::MAX
            });
        let pre_frame_tex: Option<&'a super::super::raster::SampledImage> = if !allow_in_audit
            && !strict_audit()
            && !can_fpk_kill_preload
            && depth.is_none()
            && draws.len() >= 2
            && let packed::ListDraw::Arrays(a) = &draws[0]
            && let Ok(preload_prog) = packed::color_preload_program()
            && std::ptr::eq(a.program, preload_prog)
            && is_fullscreen_identity_preload(a.points, a.uv)
            && a.uniforms.is_empty()
            && a.colors.is_none()
            && a.z.is_none()
            && a.extra.is_none()
            && a.state.primitive == Primitive::Triangles
            && a.state.blend == g31_bifrost::raster::BlendMode::Replace
            && a.state.color_mask == 15
            && !a.state.alpha_to_coverage
            && !a.state.alpha_to_one
            && !a.state.flip_y
            && a.state.depth.is_none()
            && a.state.stencil.is_none()
            && a.state.viewport.is_none()
            && (a.state.scissor.is_none() || opts.tile_bounds.is_some())
            && let Some(tex) = a.texture
            && tex.view_count() == 1
            && tex.info.texels().is_none()
            && tex.info.size == size
            && !tex.info.plane().is_some_and(|p| p.depth_pair)
            && tex
                .source
                .as_ref()
                .is_some_and(|s| s.shares_image(dst.buffer))
        {
            tex.validate(device)?;
            Some(tex)
        } else {
            None
        };
        let draws = if pre_frame_tex.is_some() {
            &draws[1..]
        } else {
            draws
        };

        let mut parsed: [Option<FastDraw<'a>>; MAX_FAST_DRAWS] = [None, None, None];
        let mut draw_blends: [Option<(u64, std::sync::Arc<[u8]>)>; MAX_FAST_DRAWS] =
            [None, None, None];
        let mut cursor = GEOMETRY_BYTES * draws.len();
        let mut total_tris = 0usize;
        let mut triangles = [0usize; MAX_FAST_DRAWS];
        for (i, draw) in draws.iter().enumerate() {
            let format = dst.buffer.target_format();
            let Some(mut one) = parse_draw(device, draw, size, format, depth.is_some())? else {
                return Ok(None);
            };
            one.draw.arena_off = cursor;
            cursor = cursor
                .checked_add(one.arena_bytes)
                .ok_or_else(|| invalid("packed geometry size overflow"))?;
            total_tris = total_tris.saturating_add(one.triangles);
            triangles[i] = one.triangles;
            draw_blends[i] = one.blend;
            parsed[i] = Some(one.draw);
        }
        if total_tris > packed::MAX_MESH_PASS_TRIANGLES
            || !buffers_fit(pre_frame_tex, &parsed[..draws.len()], depth.is_some())
        {
            return Ok(None);
        }
        // Reserve aux slots for general 2-sampler tables (matching Plan::aux_bytes).
        let mut aux_cursor = cursor.next_multiple_of(64);
        let mut has_aux = false;
        for draw in parsed.iter_mut().take(draws.len()) {
            let d = draw.as_mut().unwrap();
            if d.program.is_general() && d.texture.is_some_and(|t| t.view_count() > 1) {
                d.tex_table_off = Some(aux_cursor);
                aux_cursor = aux_cursor
                    .checked_add(g31_bifrost::texture::pair::MULTI_TABLE_BYTES)
                    .ok_or_else(|| invalid("packed aux size overflow"))?;
                has_aux = true;
            }
        }
        let mut total_geom = if has_aux { aux_cursor } else { cursor };
        let pre_frame_geom_off = if pre_frame_tex.is_some() {
            let off = total_geom.next_multiple_of(64);
            total_geom = off
                .checked_add(g31_bifrost::PRE_FRAME_BYTES)
                .ok_or_else(|| invalid("pre-frame geometry size overflow"))?;
            Some(off)
        } else {
            None
        };
        // A pass that only clears has neither vertices nor a tiler.
        let Ok(geom_bytes) = u32::try_from(total_geom.max(GEOMETRY_BYTES)) else {
            return Ok(None);
        };

        // Canonicalize 1-3 programs by program ID, then append 0-3 unique
        // cached blend shaders canonicalized by blend ID so FastCache's code
        // BO hits regardless of draw ordering (even with blend shaders).
        let mut code_ids = [0u64; MAX_FAST_DRAWS * 2];
        let mut code_progs: [Option<&'a Program>; MAX_FAST_DRAWS] = [None, None, None];
        let mut code_prog_count = 0usize;
        let mut code_len = 0usize;
        if draws.len() <= 1 {
            let p0 = match &parsed[0] {
                Some(draw) => draw.program,
                // Nothing runs, but the buffers of a pass belong together.
                None => packed::clear_quad_program()?,
            };
            code_ids[0] = p0.id();
            code_progs[0] = Some(p0);
            code_prog_count = 1;
            code_len = p0.code().len();
        } else {
            for draw in parsed.iter().take(draws.len()) {
                let p = draw.as_ref().unwrap().program;
                let pid = p.id();
                if !code_progs[..code_prog_count]
                    .iter()
                    .any(|old| std::ptr::eq(old.unwrap(), p))
                {
                    let mut pos = code_prog_count;
                    while pos > 0 && code_progs[pos - 1].unwrap().id() > pid {
                        code_progs[pos] = code_progs[pos - 1];
                        pos -= 1;
                    }
                    code_progs[pos] = Some(p);
                    code_prog_count += 1;
                }
            }
            let mut offsets = [0u64; MAX_FAST_DRAWS];
            for k in 0..code_prog_count {
                let p = code_progs[k].unwrap();
                offsets[k] = code_len as u64;
                code_ids[k] = p.id();
                code_len += p.code().len();
            }
            for draw in parsed.iter_mut().take(draws.len()) {
                let d = draw.as_mut().unwrap();
                let k = (0..code_prog_count)
                    .find(|&k| std::ptr::eq(code_progs[k].unwrap(), d.program))
                    .unwrap();
                d.code_off = offsets[k];
            }
        }
        let mut code_id_count = code_prog_count;
        let mut blend_bins: [Option<std::sync::Arc<[u8]>>; MAX_FAST_DRAWS] = [None, None, None];
        let mut blend_bin_count = 0usize;
        if draw_blends[..draws.len()].iter().any(Option::is_some)
            && !attach_blend_bins(
                &mut parsed[..draws.len()],
                &mut draw_blends,
                &mut code_ids,
                &mut code_id_count,
                &mut code_len,
                &mut blend_bins,
                &mut blend_bin_count,
            )
        {
            return Ok(None);
        }
        let pre_frame = if let (Some(tex), Some(geom_off)) = (pre_frame_tex, pre_frame_geom_off) {
            if !code_len.is_multiple_of(16)
                || blend_bin_count >= MAX_FAST_DRAWS
                || code_id_count >= MAX_FAST_DRAWS * 2
            {
                return Ok(None);
            }
            let sh = cached_pre_frame_shader()?;
            let code_off = code_len as u64;
            code_len += sh.bytes.len();
            blend_bins[blend_bin_count] = Some(sh.bytes.clone());
            blend_bin_count += 1;
            code_ids[code_id_count] = PRE_FRAME_CODE_ID;
            code_id_count += 1;
            Some(PreFramePlan {
                tex,
                geom_off,
                code_off,
                wait_6: sh.wait_6,
                wait_7: sh.wait_7,
            })
        } else {
            None
        };
        if code_len > blends::LIMIT {
            return Ok(None);
        }

        let heap_bytes = packed::heap_bytes(size, std::iter::once((true, total_tris.max(1))))?;
        let scissors = parsed.iter().flatten().map(|draw| draw.state.scissor);
        let loads = scissors.zip(triangles);
        let heap_part = packed::part_bytes(size, device.info().shader_count(), loads);
        let frag_bytes = if depth.is_some() && opts.store_zs {
            576
        } else {
            512
        };

        Ok(Some(Self {
            draws: parsed,
            count: draws.len(),
            pre_frame,
            code_progs,
            code_prog_count,
            blend_bins,
            blend_bin_count,
            code_ids,
            code_id_count,
            code_len,
            geom_bytes,
            frag_bytes,
            heap_bytes,
            output_bytes,
            output_offset: offset,
            color_layout,
            target_format,
            unseen: dst.buffer.is_unseen(),
            order: if dst.bgra {
                StoreOrder::Bgra
            } else {
                StoreOrder::Rgba
            },
            clear,
            size,
            stride,
            texture_features: device.info().texture_features,
            depth: depth.map(DepthInfo::from),
            store_zs: opts.store_zs,
            allow_crc: opts.allow_crc
                && opts.tile_bounds.is_none()
                && pre_frame.is_none()
                && !dst.buffer.is_unseen(),
            tile_bounds: opts.tile_bounds,
            forward_pixels: device.1.forward_pixels,
            first_job: 0,
            heap_part,
            heap_start: None,
        }))
    }

    /// How many tuples the fragment shaders run, if they take no branch.
    fn work(&self) -> u64 {
        let area = |[x0, y0, x1, y1]: [u32; 4]| {
            u64::from(x1.saturating_sub(x0)) * u64::from(y1.saturating_sub(y0))
        };
        let [width, height] = self.size;
        let all = area(self.tile_bounds.unwrap_or([0, 0, width, height]));
        let tuples = self.draws.iter().flatten().map(|draw| {
            let own = draw.state.scissor.map_or(all, |[_, _, w, h]| {
                all.min(w.max(0) as u64 * h.max(0) as u64)
            });
            own * draw.program.fragment_tuples() as u64
        });
        tuples.sum()
    }

    fn records(&self, features: u64) -> RecordPass {
        RecordPass {
            size: self.size,
            stride: self.stride,
            clear: self.clear,
            heap_bytes: self.heap_bytes,
            features,
            texture_features: self.texture_features,
            target_format: self.target_format,
            has_depth: self.depth.is_some(),
            forward_pixels: self.forward_pixels,
        }
    }

    /// The fragment job of the pass, and the picture that it starts with.
    fn encode_frame(
        &self,
        dst_slice: &mut [u8],
        frag_buf: &mut [u8],
        addresses: Addresses,
    ) -> io::Result<()> {
        let tri = Triangle {
            size: self.size,
            stride: self.stride,
            points: [[0.; 2]; 3],
            color: [0; 4],
            clear: self.clear,
        };
        let part = &mut frag_buf[..self.frag_bytes];
        if let Some(depth) = self.depth {
            depth.frame_with_store_bytes_format(
                tri,
                self.order,
                SampleMode::Single,
                self.color_layout,
                self.target_format,
                self.output_bytes,
                addresses,
                part,
                self.store_zs,
            )?;
        } else {
            super::super::raster::encode_color_frame_bytes_format(
                tri,
                self.order,
                SampleMode::Single,
                self.color_layout,
                self.target_format,
                self.output_bytes,
                addresses,
                part,
            )?;
        }
        if let Some([tx0, ty0, tx1, ty1]) = self.tile_bounds {
            g31_bifrost::set_fragment_tile_bounds(part, self.size, [tx0, ty0], [tx1, ty1])
                .map_err(io::Error::other)?;
        }
        if self.unseen {
            g31_bifrost::leave_out_colors(part).map_err(io::Error::other)?;
        }
        if let Some(pf) = self.pre_frame {
            let pf_va = addresses
                .geometry
                .checked_add(pf.geom_off as u64)
                .ok_or_else(|| invalid("pre-frame VA overflow"))?;
            let shader_va = addresses
                .code
                .checked_add(pf.code_off)
                .ok_or_else(|| invalid("pre-frame shader VA overflow"))?;
            let tex_va = pf.tex.info.mapping.gpu_va;
            let sampler_va = tex_va
                .checked_add(32)
                .ok_or_else(|| invalid("pre-frame sampler VA overflow"))?;
            let pf_slice: &mut [u8; g31_bifrost::PRE_FRAME_BYTES] = (&mut dst_slice
                [pf.geom_off..pf.geom_off + g31_bifrost::PRE_FRAME_BYTES])
                .try_into()
                .unwrap();
            g31_bifrost::encode_pre_frame_color(
                pf_slice,
                pf_va,
                self.size,
                shader_va,
                pf.wait_6,
                pf.wait_7,
                tex_va,
                sampler_va,
                self.target_format,
            )
            .map_err(io::Error::other)?;
            g31_bifrost::apply_pre_frame_color(part, pf_va).map_err(io::Error::other)?;
        }
        Ok(())
    }

    fn encode_into_slice(
        &self,
        dst_slice: &mut [u8],
        frag_buf: &mut [u8],
        addresses: Addresses,
        features: u64,
        mesh_vas: [Option<u64>; MAX_FAST_DRAWS],
    ) -> io::Result<Option<u32>> {
        let addresses = Addresses {
            target: addresses
                .target
                .checked_add(u64::from(self.output_offset))
                .ok_or_else(|| invalid("output address overflow"))?,
            ..addresses
        };
        let context_gpu = addresses.geometry + triangle::CONTEXT as u64;
        let mut job_index = u32::from(self.first_job);
        let mut prev_tiler = 0u32;
        let mut last = None;
        let mut rec = [0u8; GEOMETRY_BYTES];
        let pass = self.records(features);
        self.encode_frame(dst_slice, frag_buf, addresses)?;
        if self.count == 0 {
            g31_bifrost::leave_out_tiler(frag_buf).map_err(io::Error::other)?;
        }

        for i in 0..self.count {
            let d = self.draws[i].as_ref().unwrap();
            let base_off = i * GEOMETRY_BYTES;
            let geometry = addresses
                .geometry
                .checked_add(base_off as u64)
                .ok_or_else(|| invalid("job address overflow"))?;
            pass.encode(
                d,
                &mut rec,
                geometry,
                addresses,
                i == 0,
                mesh_vas[i],
                dst_slice,
            )?;

            if i == 0
                && let Some(start) = self.heap_start
            {
                let context = &mut rec[triangle::CONTEXT..];
                let start = addresses.heap + u64::from(start);
                g31_bifrost::use_part_of_heap(context, start, self.heap_part)
                    .map_err(io::Error::other)?;
            }

            // Chain job headers.
            let next = if i + 1 == self.count {
                0
            } else {
                addresses.geometry + ((i + 1) * GEOMETRY_BYTES) as u64
            };
            let is_idvs = ((rec[16] >> 1) & 0x7f) == g31_bifrost::JobType::IndexedVertex as u8;
            if is_idvs {
                job_index += 1;
                let idx = job_index;
                let h = (idx << 16) | ((g31_bifrost::JobType::IndexedVertex as u32) << 1) | 1;
                rec[16..20].copy_from_slice(&h.to_le_bytes());
                rec[20..24].copy_from_slice(&prev_tiler.to_le_bytes());
                rec[24..32].copy_from_slice(&next.to_le_bytes());
                rec[72..80].copy_from_slice(&context_gpu.to_le_bytes());
                prev_tiler = idx;
                last = Some(base_off as u32);
            } else {
                let v_idx = job_index + 1;
                let t_idx = job_index + 2;
                job_index = t_idx;
                let vh = (v_idx << 16) | ((g31_bifrost::JobType::Vertex as u32) << 1) | 1;
                let th = (t_idx << 16) | ((g31_bifrost::JobType::Tiler as u32) << 1) | 1;
                rec[16..20].copy_from_slice(&vh.to_le_bytes());
                rec[triangle::TILER_JOB + 16..triangle::TILER_JOB + 20]
                    .copy_from_slice(&th.to_le_bytes());
                let dep = (prev_tiler << 16) | v_idx;
                rec[triangle::TILER_JOB + 20..triangle::TILER_JOB + 24]
                    .copy_from_slice(&dep.to_le_bytes());
                rec[triangle::TILER_JOB + 24..triangle::TILER_JOB + 32]
                    .copy_from_slice(&next.to_le_bytes());
                rec[triangle::TILER_JOB + 72..triangle::TILER_JOB + 80]
                    .copy_from_slice(&context_gpu.to_le_bytes());
                prev_tiler = t_idx;
                last = Some((base_off + triangle::TILER_JOB) as u32);
            }

            if i == 0 {
                dst_slice[base_off..base_off + GEOMETRY_BYTES].copy_from_slice(&rec);
            } else {
                dst_slice[base_off..base_off + triangle::CONTEXT]
                    .copy_from_slice(&rec[..triangle::CONTEXT]);
                dst_slice[base_off + triangle::VS_PUSH..base_off + GEOMETRY_BYTES]
                    .copy_from_slice(&rec[triangle::VS_PUSH..]);
            }
        }
        Ok(last)
    }
}

/// Owned, `Send + 'static` encoded fast-pass payload produced by
/// [`Device::prepare_fast_draws`]. All CPU descriptor encoding, vertex
/// staging, shader upload, and BO list construction are complete; calling
/// [`Self::submit`] runs only dependency waits, lease acquisition, and the
/// `PANFROST_SUBMIT` ioctls (allowing parallel encoder workers to hand off to
/// a single ordered submitter thread).
struct PreparedCrc {
    checksums: Checksums,
    frag_bytes: u16,
    frag_buf: [u8; 576],
}

pub struct PreparedFastSubmit {
    geometry: Buffer,
    fragment: Buffer,
    code: Buffer,
    heap: Buffer,
    cache: pool::OwnedCache,
    fs_buffers: Vec<Buffer>,
    crc: Option<Box<PreparedCrc>>,
    vt_handles: [u32; MAX_VT_BUFFERS],
    fs_stack: [u32; MAX_FS_BUFFERS],
    sampled_handles: [u32; MAX_SAMPLED_PLANES],
    /// Where the color and depth images are in `fs_buffers`. Without depth,
    /// both are the color image.
    written: [u8; 2],
    vt_len: u8,
    fs_len: u8,
    sampled_len: u8,
}

impl PreparedFastSubmit {
    /// Resolve deferred waits, acquire read leases, issue `PANFROST_SUBMIT`
    /// for VT + FS (strictly preserving `f49`), and publish scratch BOs back
    /// to the originating [`BatchPool`].
    #[allow(clippy::too_many_arguments)]
    pub fn submit(
        mut self,
        device: &Device,
        inputs: &[&Fence],
        fs_waits: &[&Fence],
        fs_wait_fn: Option<&dyn Fn() -> io::Result<Vec<Fence>>>,
        owned_writes: &[crate::ImageWrite],
        deferred_owned: Option<&std::sync::Mutex<Vec<crate::ImageWrite>>>,
    ) -> io::Result<Fence> {
        let deferred_waits = match fs_wait_fn {
            Some(resolve) => resolve()?,
            None => Vec::new(),
        };
        let mut fs_len = usize::from(self.fs_len);
        let checksums = if let Some(mut crc) = self.crc.take() {
            bind_checksums(
                device,
                &crc.checksums,
                &self.fragment,
                &mut crc.frag_buf[..usize::from(crc.frag_bytes)],
                &mut self.fs_stack,
                &mut fs_len,
                &mut self.fs_buffers,
            )?;
            Some(crc.checksums)
        } else {
            drop_checksums(self.written.map(|i| &self.fs_buffers[usize::from(i)]));
            None
        };
        let sampled_len = usize::from(self.sampled_len);
        let placeholder = &self.fs_buffers[0];
        let mut sampled_refs: [&Buffer; MAX_SAMPLED_PLANES] = [placeholder; MAX_SAMPLED_PLANES];
        for (slot, &h) in sampled_refs
            .iter_mut()
            .zip(&self.sampled_handles[..sampled_len])
        {
            let pos = self.fs_buffers.partition_point(|b| b.handle() < h);
            *slot = self
                .fs_buffers
                .get(pos)
                .filter(|b| b.handle() == h)
                .ok_or_else(|| invalid("missing sampled plane buffer"))?;
        }
        let deferred_guard = deferred_owned.map(|m| m.lock().unwrap_or_else(|e| e.into_inner()));
        let extra_owned = deferred_guard.as_deref().map_or(&[][..], Vec::as_slice);
        let samples =
            device.sample_reads(&sampled_refs[..sampled_len], owned_writes, extra_owned)?;
        let mut fs_waits_stack: [std::mem::MaybeUninit<&Fence>; 12] =
            [const { std::mem::MaybeUninit::uninit() }; 12];
        let fs_waits_heap: Vec<&Fence>;
        let fs_waits_slice: &[&Fence] = if deferred_waits.is_empty() {
            fs_waits
        } else {
            let total = fs_waits.len() + deferred_waits.len();
            if total <= fs_waits_stack.len() {
                let mut n = 0usize;
                for &f in fs_waits {
                    fs_waits_stack[n].write(f);
                    n += 1;
                }
                for f in &deferred_waits {
                    fs_waits_stack[n].write(f);
                    n += 1;
                }
                // SAFETY: `&Fence` is Copy and the first `n` entries are initialized.
                unsafe { std::slice::from_raw_parts(fs_waits_stack.as_ptr().cast::<&Fence>(), n) }
            } else {
                let mut v = Vec::with_capacity(total);
                v.extend_from_slice(fs_waits);
                v.extend(deferred_waits.iter());
                fs_waits_heap = v;
                &fs_waits_heap
            }
        };
        let vertex_handles = &self.vt_handles[..usize::from(self.vt_len)];
        let vertex = match vertex_handles {
            // It only clears.
            [] => 0,
            _ => self.geometry.gpu_va(),
        };
        let finish = device.submit_graphics_pair_waits_opt(
            vertex,
            vertex_handles,
            self.fragment.gpu_va(),
            &self.fs_stack[..fs_len],
            self.fs_buffers,
            samples,
            inputs,
            fs_waits_slice,
            checksums.is_some(),
        )?;
        drop(deferred_guard);
        if let Some(checksums) = &checksums {
            checksums.submitted(&finish);
            crate::submit::run_submitted_hook(&finish);
        }
        self.cache.publish(
            &self.geometry,
            &self.fragment,
            self.code,
            self.heap,
            &finish,
        );
        Ok(finish)
    }
}

impl Device {
    /// Phase 1 of the fast submit path: validate 1-3 single-sample draws,
    /// acquire pooled scratch BOs, encode geometry/fragment descriptors,
    /// upload code on cache miss, and assemble BO lists without issuing any
    /// wait or `PANFROST_SUBMIT` ioctl. Returns `Ok(None)` if the pass
    /// requires the general `PreparedLists` path.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_fast_draws(
        &self,
        size: [u32; 2],
        stride: u32,
        clear: ClearColor,
        draws: &[packed::ListDraw<'_>],
        dst: ColorAttachment<'_>,
        offset: u64,
        depth: Option<DepthStencil<'_>>,
        opts: packed::ListSubmitOpts,
    ) -> io::Result<Option<PreparedFastSubmit>> {
        self.prepare_fast_draws_inner(size, stride, clear, draws, dst, offset, depth, opts, false)
    }

    /// The same for a pass that only clears its images. One job does that.
    pub fn prepare_clear(
        &self,
        clear: ClearColor,
        dst: ColorAttachment<'_>,
        offset: u64,
        depth: Option<DepthStencil<'_>>,
        opts: packed::ListSubmitOpts,
    ) -> io::Result<Option<PreparedFastSubmit>> {
        let (size, stride) = (dst.size, dst.stride);
        self.prepare_fast_draws_inner(size, stride, clear, &[], dst, offset, depth, opts, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_fast_draws_inner(
        &self,
        size: [u32; 2],
        stride: u32,
        clear: ClearColor,
        draws: &[packed::ListDraw<'_>],
        dst: ColorAttachment<'_>,
        offset: u64,
        depth: Option<DepthStencil<'_>>,
        opts: packed::ListSubmitOpts,
        allow_in_audit: bool,
    ) -> io::Result<Option<PreparedFastSubmit>> {
        let Some(plan) = FastPlan::try_build(
            self,
            size,
            stride,
            clear,
            draws,
            dst,
            offset,
            depth,
            opts,
            allow_in_audit,
        )?
        else {
            return Ok(None);
        };
        let (program_id, program_ids): (Option<u64>, Option<&[u64]>) = if plan.code_id_count == 1 {
            (Some(plan.code_ids[0]), None)
        } else {
            (None, Some(&plan.code_ids[..plan.code_id_count]))
        };
        let pool::Scratch {
            mut geometry,
            fragment,
            code,
            heap,
            cache,
        } = pool::acquire_fast(
            self,
            plan.geom_bytes,
            plan.frag_bytes as u32,
            pool::Heap::Needed(plan.heap_bytes),
            plan.code_len,
            program_id,
            program_ids,
            |bytes, kind| self.allocate(bytes, kind),
        )?;
        let cache = cache.into_owned();

        let meshes = plan.mesh_buffers(self)?;

        let mut frag_buf = [0u8; 576];
        let mut encode_err: Option<io::Error> = None;
        let addrs = Addresses {
            geometry: geometry.gpu_va(),
            fragment: fragment.gpu_va(),
            code: code.gpu_va(),
            heap: heap.gpu_va(),
            target: dst.buffer.gpu_va(),
        };
        let tiler_features = self.info().tiler_features;
        geometry.initialize_data(plan.geom_bytes, |dst_slice| {
            if let Err(e) =
                plan.encode_into_slice(dst_slice, &mut frag_buf, addrs, tiler_features, meshes.vas)
            {
                encode_err = Some(e);
            }
        })?;
        if let Some(e) = encode_err {
            return Err(e);
        }

        if !cache.code_hit() {
            upload_code_cold(
                &code,
                &plan.code_progs[..plan.code_prog_count],
                &plan.blend_bins[..plan.blend_bin_count],
            )?;
        }

        let checksums = plan.checksums(dst);

        let BufferLists {
            vt_handles,
            vt_len,
            fs_stack,
            fs_len,
            fs_buffers,
            sampled_planes,
            sampled_len,
        } = plan.buffer_lists(
            [&geometry, &fragment, &code, &heap],
            dst.buffer,
            depth.map(|z| z.buffer),
            meshes,
        );
        let mut sampled_handles = [0u32; MAX_SAMPLED_PLANES];
        for (slot, plane) in sampled_handles
            .iter_mut()
            .zip(&sampled_planes[..sampled_len])
        {
            *slot = plane.handle();
        }

        let written = [dst.buffer, depth.map_or(dst.buffer, |z| z.buffer)]
            .map(|image| fs_buffers.partition_point(|b| b.handle() < image.handle()) as u8);
        let crc = if let Some(checksums) = checksums {
            Some(Box::new(PreparedCrc {
                checksums,
                frag_bytes: plan.frag_bytes as u16,
                frag_buf,
            }))
        } else {
            fragment.write(0, &frag_buf[..plan.frag_bytes])?;
            None
        };

        Ok(Some(PreparedFastSubmit {
            geometry,
            fragment,
            code,
            heap,
            cache,
            fs_buffers,
            crc,
            vt_handles,
            fs_stack,
            sampled_handles,
            written,
            vt_len: vt_len as u8,
            fs_len: fs_len as u8,
            sampled_len: sampled_len as u8,
        }))
    }

    /// Direct zero-move single-pass submit for 1-3 draw `Inputs::Quad` /
    /// `Inputs::General` / `GeneralMesh` passes without constructing
    /// `PreparedLists`, `Plan`, or owned `PreparedFastSubmit` handoff structs.
    /// Returns `Ok(None)` if the pass requires the general `PreparedLists` path.
    #[allow(clippy::too_many_arguments)]
    pub fn try_submit_fast_draws(
        &self,
        size: [u32; 2],
        stride: u32,
        clear: ClearColor,
        draws: &[packed::ListDraw<'_>],
        dst: ColorAttachment<'_>,
        offset: u64,
        depth: Option<DepthStencil<'_>>,
        inputs: &[&Fence],
        fs_waits: &[&Fence],
        fs_wait_fn: Option<&dyn Fn() -> io::Result<Vec<Fence>>>,
        owned_writes: &[crate::ImageWrite],
        deferred_owned: Option<&std::sync::Mutex<Vec<crate::ImageWrite>>>,
        opts: packed::ListSubmitOpts,
    ) -> io::Result<Option<Fence>> {
        if inputs.len() > 4 || draws.is_empty() {
            return Ok(None);
        }
        let Some(mut plan) = FastPlan::try_build(
            self, size, stride, clear, draws, dst, offset, depth, opts, false,
        )?
        else {
            return Ok(None);
        };
        let (program_id, program_ids): (Option<u64>, Option<&[u64]>) = if plan.code_id_count == 1 {
            (Some(plan.code_ids[0]), None)
        } else {
            (None, Some(&plan.code_ids[..plan.code_id_count]))
        };
        // A pass that waits for others shares its heap with them.
        let checksums = plan.checksums(dst);
        let joins = checksums.is_none() && self.collects()?;
        let shared = joins.then(|| self.part_of_heap(plan.heap_part)).flatten();
        let (heap, heap_start) = match shared {
            Some((heap, start)) => (pool::Heap::Given(heap), start),
            None => (pool::Heap::Needed(plan.heap_bytes), 0),
        };
        let pool::Scratch {
            mut geometry,
            fragment,
            code,
            heap,
            cache,
        } = pool::acquire_fast(
            self,
            plan.geom_bytes,
            plan.frag_bytes as u32,
            heap,
            plan.code_len,
            program_id,
            program_ids,
            |bytes, kind| self.allocate(bytes, kind),
        )?;

        let meshes = plan.mesh_buffers(self)?;

        let mut frag_buf = [0u8; 576];
        let addrs = Addresses {
            geometry: geometry.gpu_va(),
            fragment: fragment.gpu_va(),
            code: code.gpu_va(),
            heap: heap.gpu_va(),
            target: dst.buffer.gpu_va(),
        };
        let tiler_features = self.info().tiler_features;
        // The first pass that uses a heap leaves the rest of it to others.
        let joins = joins && heap.is_heap_warm();
        let fits = u64::from(plan.heap_part) < heap.size();
        plan.heap_start = (joins && fits).then_some(heap_start);
        plan.first_job = if joins { self.first_job() } else { 0 };
        let mut last = Ok(None);
        geometry.initialize_data(plan.geom_bytes, |dst| {
            let (meshes, frame) = (meshes.vas, &mut frag_buf);
            last = plan.encode_into_slice(dst, frame, addrs, tiler_features, meshes);
        })?;
        let last = last?;

        if !cache.code_hit() {
            upload_code_cold(
                &code,
                &plan.code_progs[..plan.code_prog_count],
                &plan.blend_bins[..plan.blend_bin_count],
            )?;
        }

        let BufferLists {
            vt_handles,
            vt_len,
            mut fs_stack,
            mut fs_len,
            mut fs_buffers,
            sampled_planes,
            sampled_len,
        } = plan.buffer_lists(
            [&geometry, &fragment, &code, &heap],
            dst.buffer,
            depth.map(|z| z.buffer),
            meshes,
        );

        if checksums.is_none() {
            fragment.write(0, &frag_buf[..plan.frag_bytes])?;
        }
        let deferred_waits = match fs_wait_fn {
            Some(resolve) => resolve()?,
            None => Vec::new(),
        };
        if let Some(checksums) = &checksums {
            bind_checksums(
                self,
                checksums,
                &fragment,
                &mut frag_buf[..plan.frag_bytes],
                &mut fs_stack,
                &mut fs_len,
                &mut fs_buffers,
            )?;
        } else {
            drop_checksums(std::iter::once(dst.buffer).chain(depth.map(|z| z.buffer)));
        }
        let deferred_guard = deferred_owned.map(|m| m.lock().unwrap_or_else(|e| e.into_inner()));
        let extra_owned = deferred_guard.as_deref().map_or(&[][..], Vec::as_slice);
        let samples =
            self.sample_reads(&sampled_planes[..sampled_len], owned_writes, extra_owned)?;
        let mut fs_waits_stack: [std::mem::MaybeUninit<&Fence>; 12] =
            [const { std::mem::MaybeUninit::uninit() }; 12];
        let fs_waits_heap: Vec<&Fence>;
        let fs_waits_slice: &[&Fence] = if deferred_waits.is_empty() {
            fs_waits
        } else {
            let total = fs_waits.len() + deferred_waits.len();
            if total <= fs_waits_stack.len() {
                let mut n = 0usize;
                for &f in fs_waits {
                    fs_waits_stack[n].write(f);
                    n += 1;
                }
                for f in &deferred_waits {
                    fs_waits_stack[n].write(f);
                    n += 1;
                }
                // SAFETY: `&Fence` is Copy and the first `n` entries are initialized.
                unsafe { std::slice::from_raw_parts(fs_waits_stack.as_ptr().cast::<&Fence>(), n) }
            } else {
                let mut v = Vec::with_capacity(total);
                v.extend_from_slice(fs_waits);
                v.extend(deferred_waits.iter());
                fs_waits_heap = v;
                &fs_waits_heap
            }
        };
        let waits = [inputs, fs_waits_slice];
        let (vertex, vertex_buffers) = (geometry.gpu_va(), &vt_handles[..vt_len]);
        let (frame, frame_buffers) = (fragment.gpu_va(), &fs_stack[..fs_len]);
        let finish = if joins {
            let place = crate::submit::chain::Place {
                geometry: &geometry,
                last,
                fragment: &fragment,
                room: plan.frag_bytes.next_multiple_of(64) as u32,
                first: plan.first_job,
                heap: (&heap, heap_start + plan.heap_part),
                work: plan.work(),
                written: [dst.buffer, depth.map_or(dst.buffer, |z| z.buffer)].map(Buffer::handle),
            };
            let jobs = [(vertex, vertex_buffers), (frame, frame_buffers)];
            self.submit_small_pass(&place, jobs, fs_buffers, samples, waits)?
        } else {
            self.submit_graphics_pair_waits_opt(
                vertex,
                vertex_buffers,
                frame,
                frame_buffers,
                fs_buffers,
                samples,
                inputs,
                fs_waits_slice,
                checksums.is_some(),
            )?
        };
        drop(deferred_guard);
        if let Some(checksums) = &checksums {
            checksums.submitted(&finish);
            crate::submit::run_submitted_hook(&finish);
        }
        // The chain keeps the heap for the passes that follow.
        cache.publish(
            &geometry,
            &fragment,
            code,
            (!joins).then_some(heap),
            &finish,
        );
        Ok(Some(finish))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ColorAttachment, DepthFormat, DepthStencil, Sampler, SamplerParams,
        submit::faults,
        triangle::raster::{ImageView, Plane, SampledImage, TextureSource},
    };
    use g31_bifrost::texture::Format;

    #[test]
    fn a_pass_that_only_clears_has_one_job_without_a_tiler() {
        use g31_bifrost::{ClearPass, Color, Depth, Layout, Samples, Surface, Target};
        let device = faults::fixture();
        let bo = |handle| Buffer::batch_fixture(&device, handle, MemoryKind::Data, 64 * 64 * 4);
        let (color, depth) = (bo(10), bo(11));
        let scratch = [bo(12), bo(13), bo(14), bo(15)];
        let dst = ColorAttachment {
            buffer: &color,
            size: [64, 64],
            stride: 256,
            bgra: false,
        };
        let ds = DepthStencil {
            format: DepthFormat::D24S8,
            offset: 0,
            buffer: &depth,
            stride: 256,
            clear_depth: 0.5,
            clear_stencil: 7,
        };
        let addresses = Addresses {
            geometry: 0x0200_0000,
            fragment: 0x0300_0000,
            code: 0x0400_0000,
            heap: 0x0500_0000,
            target: color.gpu_va(),
        };
        let rows = |gpu| Surface {
            gpu,
            bytes: 64 * 256,
            layout: Layout::Linear { pitch: 256 },
        };
        for ds in [None, Some(ds)] {
            let opts = packed::ListSubmitOpts {
                store_zs: true,
                allow_crc: false,
                tile_bounds: None,
            };
            let clear = [10, 20, 30, 255].into();
            let plan = FastPlan::try_build(
                &device,
                dst.size,
                dst.stride,
                clear,
                &[],
                dst,
                0,
                ds,
                opts,
                true,
            );
            let plan = plan.unwrap().unwrap();
            let mut geometry = vec![0; plan.geom_bytes as usize];
            let mut frame = [0; 576];
            plan.encode_into_slice(&mut geometry, &mut frame, addresses, 0x209, [None; 3])
                .unwrap();
            let pass = ClearPass {
                extent: dst.size,
                samples: Samples::One,
                colors: &[Target {
                    surface: rows(color.gpu_va()),
                    clear: Color::Rgba8([10, 20, 30, 255]),
                    resolve: false,
                }],
                depth: ds.map(|_| (rows(depth.gpu_va()), Depth::D24S8(0.5, 7))),
            };
            let mut alone = [0; 576];
            let bytes = pass.encode(addresses.fragment, &mut alone).unwrap();
            assert_eq!(bytes, plan.frag_bytes);
            assert_eq!(frame[..bytes], alone[..bytes]);
            assert!(geometry.iter().all(|&byte| byte == 0));
            // Its buffers are those of one job.
            let lists = plan.buffer_lists(
                scratch.each_ref(),
                &color,
                ds.map(|ds| ds.buffer),
                MeshBuffers::default(),
            );
            assert_eq!(lists.vt_len, 0);
            let all = [color.handle(), depth.handle(), scratch[1].handle()];
            let all = all.iter().filter(|&&h| ds.is_some() || h != depth.handle());
            assert!(lists.fs_stack[..lists.fs_len].iter().eq(all));
        }
    }

    #[test]
    fn fast_pass_matches_prepared_lists_bit_for_bit() {
        direct::LIKE_BEFORE.set(true);
        let p_preload = color_preload_program().unwrap();
        let vs_src = "#version 300 es\nin vec2 pos;\nin vec2 uv;\nout vec2 v;\nvoid main() {\n    v = uv;\n    gl_Position = vec4(pos, 0.0, 1.0);\n}\n";
        let fs_src = "#version 300 es\nprecision highp float;\nuniform vec4 u_tint;\nuniform highp sampler2D u_tex;\nin vec2 v;\nout vec4 color;\nvoid main() {\n    color = texture(u_tex, v) * u_tint;\n}\n";
        let vs = g31_compiler::graphics::compile_uv_vertex(vs_src).unwrap();
        let fs = g31_compiler::graphics::compile_sampled_fragment(fs_src).unwrap();
        let p_tinted = g31_compiler::graphics::link(&vs, &fs).unwrap();

        let device = faults::fixture().with_forward_pixel_kill();
        let target_bo = Buffer::batch_fixture(&device, 10, MemoryKind::Data, 64 * 64 * 4);
        let depth_bo = Buffer::batch_fixture(&device, 11, MemoryKind::Data, 64 * 64 * 4);
        let source = Buffer::retirement_fixture(&device);
        let desc_a = Buffer::retirement_fixture_at(&device, 2);
        let tex_a = SampledImage::new(ImageView {
            second: None,
            source: Some(source.clone()),
            buffer: desc_a.clone(),
            attachment_load: false,
            info: TextureInfo {
                source: TextureSource::Plane(Plane {
                    layout: crate::StorageLayout::Linear,
                    depth_pair: false,
                    mapping: source.mapping(),
                    offset: 0,
                    stride: 256,
                    format: Format::Rgba8,
                }),
                ..TextureInfo::probe(desc_a.mapping())
            },
        });
        let mut tex_b = tex_a.clone();
        tex_b.buffer = Buffer::retirement_fixture_at(&device, 3);
        tex_b.info = tex_a.info.rebound(
            tex_b.buffer.mapping(),
            Sampler::NEAREST,
            SamplerParams::default(),
        );
        let pts: [[[f32; 2]; 3]; 2] = [
            [[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0]],
            [[1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
        ];
        let uv: [[[f32; 2]; 3]; 2] = [
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            [[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        ];
        let dst = ColorAttachment {
            buffer: &target_bo,
            size: [64, 64],
            stride: 256,
            bgra: false,
        };
        let ds = DepthStencil {
            format: DepthFormat::D24S8,
            offset: 0,
            buffer: &depth_bo,
            stride: 256,
            clear_depth: 1.0,
            clear_stencil: 0,
        };
        let addrs = Addresses {
            geometry: 0x0200_0000,
            fragment: 0x0300_0000,
            code: 0x0400_0000,
            heap: 0x0500_0000,
            target: target_bo.gpu_va(),
        };
        let uniforms = [0.25f32, 0.5, 0.75, 1.0];

        let check_case = |label: &str,
                          list_draws: &[packed::ListDraw<'_>],
                          depth: Option<DepthStencil<'_>>,
                          opts: packed::ListSubmitOpts| {
            let fast = FastPlan::try_build(
                &device,
                [64, 64],
                256,
                [10, 20, 30, 255].into(),
                list_draws,
                dst,
                0,
                depth,
                opts,
                true,
            )
            .unwrap()
            .expect(label);

            let (ref_draws, ref_lists) = packed::PreparedLists::prepare_draws(
                [64, 64],
                256,
                [10, 20, 30, 255].into(),
                list_draws,
                depth.is_some(),
            )
            .unwrap()
            .unwrap()
            .into_parts();
            let cmds: Vec<BatchDraw<'_>> = ref_draws.iter().map(|r| r.draw).collect();
            let mut ref_plan = Plan::new_for_rasters(&cmds, &ref_draws).unwrap();
            ref_plan.packed = Some(&ref_lists);
            ref_plan.forward = forward::Policy::new(true);
            ref_plan.depth = depth.map(DepthInfo::from);
            ref_plan.store_zs = opts.store_zs;
            ref_plan.tile_bounds = opts.tile_bounds;
            ref_plan.texture_features = device.info().texture_features;
            ref_plan.extra = ref_draws.iter().map(|r| r.extra).collect();
            for (idx, r) in ref_draws.iter().enumerate() {
                if let Some(t) = r.texture {
                    ref_plan.bind_texture(idx, t).unwrap();
                }
            }
            ref_plan.link_blends().unwrap();
            assert_eq!(fast.code_len, ref_plan.code.len(), "{label} code_len");
            let base_bytes = ref_lists.validate(ref_plan.draws.len()).unwrap();
            let aux_bytes = ref_plan.aux_bytes(base_bytes);
            let ref_geom_bytes = base_bytes + aux_bytes;
            assert_eq!(
                fast.geom_bytes as usize, ref_geom_bytes,
                "{label} geom_bytes"
            );
            assert_eq!(
                fast.frag_bytes,
                ref_plan.fragment_bytes(),
                "{label} frag_bytes"
            );

            let mut fast_geom = vec![0u8; ref_geom_bytes];
            let mut fast_frag = [0u8; 576];
            fast.encode_into_slice(
                &mut fast_geom,
                &mut fast_frag,
                addrs,
                0x209,
                [None, None, None],
            )
            .unwrap();

            let mut ref_geom = vec![0u8; ref_geom_bytes];
            let mut ref_frag = [0u8; 576];
            ref_plan
                .encode_packed_into_slice(
                    &mut ref_geom,
                    &mut ref_frag,
                    addrs,
                    0x209,
                    &[],
                    &ref_lists,
                    base_bytes,
                    aux_bytes > 0,
                )
                .unwrap();
            ref_lists
                .copy_payload_direct(&mut ref_geom[..base_bytes])
                .unwrap();
            // `ref_plan` calls `bind_general_inputs` for non-mesh general draws,
            // writing dead inline fallback vertices into `EXTENDED_VERTICES`
            // (overridden by `layout.bind_fast` pointing `INPUT_BUFFER` to
            // `arena_va`), whereas `FastPlan` uses `bind_general_input_table`.
            // Clear that unreferenced scratch area on both before comparing.
            for (i, d) in list_draws.iter().enumerate() {
                if let packed::ListDraw::Arrays(a) = d
                    && a.program.is_general()
                {
                    let base = i * GEOMETRY_BYTES;
                    let off = if a.program.general_attributes().len() == 4 {
                        triangle::FOUR_VERTICES
                    } else {
                        triangle::EXTENDED_VERTICES
                    };
                    let len = a.program.general_attributes().len() * 48;
                    ref_geom[base + off..base + off + len].fill(0);
                    fast_geom[base + off..base + off + len].fill(0);
                }
            }

            assert_eq!(fast_geom, ref_geom, "{label}: geometry BO mismatch");
            assert_eq!(
                &fast_frag[..fast.frag_bytes],
                &ref_frag[..fast.frag_bytes],
                "{label}: fragment BO mismatch"
            );
        };

        // 1. Single-draw fullscreen quad (copy / multipass shape).
        let d_single = [packed::ListDraw::arrays(packed::TriangleArrays {
            program: &p_tinted,
            uniforms: &uniforms,
            texture: Some(&tex_a),
            state: RasterState::default().into(),
            per_instance: 2,
            points: &pts,
            z: None,
            uv: Some(&uv),
            colors: None,
            extra: None,
        })];
        check_case(
            "single_quad",
            &d_single,
            None,
            packed::ListSubmitOpts::default(),
        );

        // A clear, which has no texture coordinates.
        let red = [1.0f32, 0.0, 0.0, 1.0];
        let d_clear = [packed::ListDraw::arrays(packed::TriangleArrays {
            program: packed::clear_quad_program().unwrap(),
            uniforms: &red,
            texture: None,
            state: (RasterState {
                scissor: Some([4, 8, 16, 32]),
                ..Default::default()
            })
            .into(),
            per_instance: 2,
            points: &pts,
            z: None,
            uv: None,
            colors: None,
            extra: None,
        })];
        check_case("clear", &d_clear, None, packed::ListSubmitOpts::default());

        // 2. 2-draw [color_preload, tinted_copy] with tile_bounds & scissor (atlas blit shape).
        let d_blit = [
            packed::ListDraw::arrays(packed::TriangleArrays {
                program: p_preload,
                uniforms: &[],
                texture: Some(&tex_a),
                state: RasterState::default().into(),
                per_instance: 2,
                points: &pts,
                z: None,
                uv: Some(&uv),
                colors: None,
                extra: None,
            }),
            packed::ListDraw::arrays(packed::TriangleArrays {
                program: &p_tinted,
                uniforms: &uniforms,
                texture: Some(&tex_b),
                state: (RasterState {
                    scissor: Some([8, 8, 32, 32]),
                    ..Default::default()
                })
                .into(),
                per_instance: 2,
                points: &pts,
                z: None,
                uv: Some(&uv),
                colors: None,
                extra: None,
            }),
        ];
        check_case(
            "two_draw_blit_tile_bounds",
            &d_blit,
            None,
            packed::ListSubmitOpts {
                store_zs: false,
                allow_crc: false,
                tile_bounds: Some([0, 0, 1, 1]),
            },
        );

        // 3. Single-draw with D24S8 depth (both stored and transient).
        check_case(
            "single_depth_store",
            &d_single,
            Some(ds),
            packed::ListSubmitOpts {
                store_zs: true,
                allow_crc: false,
                tile_bounds: None,
            },
        );
        check_case(
            "single_depth_transient",
            &d_single,
            Some(ds),
            packed::ListSubmitOpts {
                store_zs: false,
                allow_crc: false,
                tile_bounds: None,
            },
        );

        // 4. Two-texture composite quad (multipass Pass 11 / tex_bw shape).
        let fs_pair_src = "#version 300 es\nprecision highp float;\nin vec2 v;\nuniform highp sampler2D a;\nuniform highp sampler2D b;\nout vec4 color;\nvoid main() {\n    color = texture(a, v) + texture(b, v);\n}\n";
        let fs_pair = g31_compiler::graphics::compile_sampled_fragment(fs_pair_src).unwrap();
        let p_pair = g31_compiler::graphics::link(&vs, &fs_pair).unwrap();
        let mut tex_pair = tex_a.clone();
        tex_pair.second = Some(tex_b.clone());
        let d_pair = [packed::ListDraw::arrays(packed::TriangleArrays {
            program: &p_pair,
            uniforms: &[],
            texture: Some(&tex_pair),
            state: RasterState::default().into(),
            per_instance: 2,
            points: &pts,
            z: None,
            uv: Some(&uv),
            colors: None,
            extra: None,
        })];
        check_case(
            "two_texture_composite",
            &d_pair,
            None,
            packed::ListSubmitOpts::default(),
        );

        // 4b. Three-draw pass with 3 distinct programs (verifies 3-draw job chaining + code canonicalization).
        let [d_blit0, d_blit1] = d_blit;
        let [d_pair0] = d_pair;
        let d_three_progs = [d_blit0, d_blit1, d_pair0];
        check_case(
            "three_draw_three_programs",
            &d_three_progs,
            None,
            packed::ListSubmitOpts::default(),
        );

        // 5. General GLSL 2-texture quad (`DrawKind::GeneralArrays` + multi-sampler aux table).
        let g_vs = "#version 300 es\nin vec2 a_pos;\nin vec2 a_uv;\nout vec2 v_uv;\nvoid main() {\n    v_uv = a_uv;\n    gl_Position = vec4(a_pos, 0.0, 1.0);\n}\n";
        let g_fs = "#version 300 es\nprecision highp float;\nin vec2 v_uv;\nuniform highp sampler2D u_a;\nuniform highp sampler2D u_b;\nuniform vec4 u_scale;\nout vec4 o_col;\nvoid main() {\n    o_col = (texture(u_a, v_uv) + texture(u_b, v_uv)) * u_scale;\n}\n";
        let g_vs = g31_compiler::graphics::compile_general_shader(
            g31_compiler::graphics::Stage::Vertex,
            g_vs,
        )
        .unwrap();
        let g_fs = g31_compiler::graphics::compile_general_shader(
            g31_compiler::graphics::Stage::Fragment,
            g_fs,
        )
        .unwrap();
        let p_general = g31_compiler::graphics::link(&g_vs, &g_fs).unwrap();
        assert!(p_general.is_general());
        let extra_uv: [[[[f32; 4]; 3]; 3]; 2] = [
            [
                [
                    [0.0, 0.0, 0.0, 1.0],
                    [1.0, 0.0, 0.0, 1.0],
                    [0.0, 1.0, 0.0, 1.0],
                ],
                [[0.0; 4]; 3],
                [[0.0; 4]; 3],
            ],
            [
                [
                    [1.0, 0.0, 0.0, 1.0],
                    [1.0, 1.0, 0.0, 1.0],
                    [0.0, 1.0, 0.0, 1.0],
                ],
                [[0.0; 4]; 3],
                [[0.0; 4]; 3],
            ],
        ];
        let d_general = [packed::ListDraw::arrays(packed::TriangleArrays {
            program: &p_general,
            uniforms: &uniforms,
            texture: Some(&tex_pair),
            state: RasterState::default().into(),
            per_instance: 2,
            points: &pts,
            z: None,
            uv: None,
            colors: None,
            extra: Some(&extra_uv),
        })];
        check_case(
            "general_arrays_two_texture",
            &d_general,
            None,
            packed::ListSubmitOpts::default(),
        );

        // 6. Inline GeneralMesh draw (small VBO / quad mesh).
        let (_, idx_off, staged_len) = packed::GeneralMesh::staged_layout(4, 6, 2).unwrap();
        let mut staged = vec![0u8; staged_len];
        let quad_pos: [[f32; 4]; 4] = [
            [-1.0, -1.0, 0.0, 1.0],
            [1.0, -1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0, 1.0],
            [-1.0, 1.0, 0.0, 1.0],
        ];
        let quad_uv: [[f32; 4]; 4] = [
            [0.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
        ];
        for v in 0..4 {
            let base = v * 32;
            for c in 0..4 {
                staged[base + c * 4..base + c * 4 + 4]
                    .copy_from_slice(&quad_pos[v][c].to_le_bytes());
                staged[base + 16 + c * 4..base + 16 + c * 4 + 4]
                    .copy_from_slice(&quad_uv[v][c].to_le_bytes());
            }
        }
        let idxs: [u16; 6] = [0, 1, 2, 0, 2, 3];
        for (k, &idx) in idxs.iter().enumerate() {
            staged[idx_off + k * 2..idx_off + k * 2 + 2].copy_from_slice(&idx.to_le_bytes());
        }
        let mut first_tri = [[[0.0f32; 4]; 3]; 4];
        first_tri[0] = [quad_pos[0], quad_pos[1], quad_pos[2]];
        first_tri[1] = [quad_uv[0], quad_uv[1], quad_uv[2]];
        let inline_mesh = std::sync::Arc::new(
            packed::GeneralMesh::new(4, 2, 6, staged, first_tri, true).unwrap(),
        );
        assert!(inline_mesh.is_inline());
        let d_inline = [packed::ListDraw::GeneralMesh {
            mesh: &inline_mesh,
            program: &p_general,
            uniforms: &uniforms,
            texture: Some(&tex_pair),
            state: RasterState::default().into(),
        }];
        let fast_inline = FastPlan::try_build(
            &device,
            [64, 64],
            256,
            [10, 20, 30, 255].into(),
            &d_inline,
            dst,
            0,
            None,
            packed::ListSubmitOpts::default(),
            true,
        )
        .unwrap()
        .expect("inline_general_mesh_two_texture");
        let mesh_layout = inline_mesh
            .draw_layout(packed::Inputs::for_program(&p_general).unwrap())
            .unwrap();
        let expected_base = GEOMETRY_BYTES
            + mesh_layout.input_bytes().next_multiple_of(64)
            + mesh_layout.output_bytes();
        let expected_total =
            expected_base.next_multiple_of(64) + g31_bifrost::texture::pair::MULTI_TABLE_BYTES;
        assert_eq!(fast_inline.geom_bytes as usize, expected_total);
        let mut inline_geom = vec![0u8; expected_total];
        let mut inline_frag = [0u8; 576];
        fast_inline
            .encode_into_slice(
                &mut inline_geom,
                &mut inline_frag,
                addrs,
                0x209,
                [None, None, None],
            )
            .unwrap();
        let mut expected_payload = vec![0u8; mesh_layout.input_bytes()];
        inline_mesh
            .write_payload_into(&mut expected_payload)
            .unwrap();
        assert_eq!(
            &inline_geom[GEOMETRY_BYTES..GEOMETRY_BYTES + mesh_layout.input_bytes()],
            &expected_payload[..],
            "inline_general_mesh payload mismatch"
        );

        // 7. 2-draw [color_preload, tinted_copy] with Arithmetic blend shader
        //    (ONE, CONSTANT_COLOR, ZERO, ONE) + RGB-only mask + scissor + tile_bounds
        //    — exact `fbo_feedback_atlas` Blend::AddConst shape!
        let arith = g31_bifrost::blend::Arithmetic {
            rgb: g31_bifrost::blend::Channel {
                src: g31_bifrost::blend::Factor::One,
                dst: g31_bifrost::blend::Factor::ConstantColor,
                equation: g31_bifrost::blend::Equation::Add,
            },
            alpha: g31_bifrost::blend::Channel {
                src: g31_bifrost::blend::Factor::Zero,
                dst: g31_bifrost::blend::Factor::One,
                equation: g31_bifrost::blend::Equation::Add,
            },
            constant: [
                (120.0f32 / 255.0).to_bits(),
                (160.0f32 / 255.0).to_bits(),
                (200.0f32 / 255.0).to_bits(),
                1.0f32.to_bits(),
            ],
        };
        let d_blend = [
            packed::ListDraw::arrays(packed::TriangleArrays {
                program: p_preload,
                uniforms: &[],
                texture: Some(&tex_a),
                state: RasterState::default().into(),
                per_instance: 2,
                points: &pts,
                z: None,
                uv: Some(&uv),
                colors: None,
                extra: None,
            }),
            packed::ListDraw::arrays(packed::TriangleArrays {
                program: &p_tinted,
                uniforms: &uniforms,
                texture: Some(&tex_b),
                state: (RasterState {
                    blend: g31_bifrost::raster::BlendMode::Arithmetic(arith),
                    color_mask: 0x7,
                    scissor: Some([8, 8, 32, 32]),
                    ..Default::default()
                })
                .into(),
                per_instance: 2,
                points: &pts,
                z: None,
                uv: Some(&uv),
                colors: None,
                extra: None,
            }),
        ];
        let blend_opts = packed::ListSubmitOpts {
            store_zs: false,
            allow_crc: false,
            tile_bounds: Some([0, 0, 1, 1]),
        };
        let fast_blend = FastPlan::try_build(
            &device,
            [64, 64],
            256,
            [10, 20, 30, 255].into(),
            &d_blend,
            dst,
            0,
            None,
            blend_opts,
            true,
        )
        .unwrap()
        .expect("two_draw_blend_shader_arithmetic");
        // `PreparedLists::prepare_draws` gates blend shaders off under
        // `strict_audit()` (cfg(test)), so prepare the identical geometry lists
        // with `Replace` then apply the Arithmetic blend and `link_blends()`
        // on `ref_plan` to verify geometry, fragment, and code BOs bit-for-bit.
        let mut d_blend_ref = d_blend;
        if let packed::ListDraw::Arrays(ref mut a) = d_blend_ref[1] {
            a.state.blend = g31_bifrost::raster::BlendMode::Replace;
        }
        let (ref_draws, ref_lists) = packed::PreparedLists::prepare_draws(
            [64, 64],
            256,
            [10, 20, 30, 255].into(),
            &d_blend_ref,
            false,
        )
        .unwrap()
        .unwrap()
        .into_parts();
        let cmds: Vec<BatchDraw<'_>> = ref_draws.iter().map(|r| r.draw).collect();
        let mut ref_plan = Plan::new_for_rasters(&cmds, &ref_draws).unwrap();
        ref_plan.states[1].blend = g31_bifrost::raster::BlendMode::Arithmetic(arith);
        ref_plan.packed = Some(&ref_lists);
        ref_plan.forward = forward::Policy::new(true);
        ref_plan.store_zs = blend_opts.store_zs;
        ref_plan.tile_bounds = blend_opts.tile_bounds;
        ref_plan.texture_features = device.info().texture_features;
        for (idx, r) in ref_draws.iter().enumerate() {
            if let Some(t) = r.texture {
                ref_plan.bind_texture(idx, t).unwrap();
            }
        }
        ref_plan.link_blends().unwrap();
        let mut fast_code = Vec::with_capacity(fast_blend.code_len);
        for prog in fast_blend.code_progs[..fast_blend.code_prog_count]
            .iter()
            .flatten()
        {
            fast_code.extend_from_slice(prog.code());
        }
        for bin in fast_blend.blend_bins[..fast_blend.blend_bin_count]
            .iter()
            .flatten()
        {
            fast_code.extend_from_slice(bin);
        }
        assert_eq!(
            fast_code, ref_plan.code,
            "two_draw_blend_shader_arithmetic: code BO mismatch"
        );
        let base_bytes = ref_lists.validate(ref_plan.draws.len()).unwrap();
        assert_eq!(fast_blend.geom_bytes as usize, base_bytes);
        let mut fast_geom = vec![0u8; base_bytes];
        let mut fast_frag = [0u8; 576];
        fast_blend
            .encode_into_slice(
                &mut fast_geom,
                &mut fast_frag,
                addrs,
                0x209,
                [None, None, None],
            )
            .unwrap();
        let mut ref_geom = vec![0u8; base_bytes];
        let mut ref_frag = [0u8; 576];
        ref_plan
            .encode_packed_into_slice(
                &mut ref_geom,
                &mut ref_frag,
                addrs,
                0x209,
                &[],
                &ref_lists,
                base_bytes,
                false,
            )
            .unwrap();
        ref_lists
            .copy_payload_direct(&mut ref_geom[..base_bytes])
            .unwrap();
        assert_eq!(
            fast_geom, ref_geom,
            "two_draw_blend_shader_arithmetic: geometry BO mismatch"
        );
        assert_eq!(
            &fast_frag[..fast_blend.frag_bytes],
            &ref_frag[..fast_blend.frag_bytes],
            "two_draw_blend_shader_arithmetic: fragment BO mismatch"
        );

        // 7b. Three-draw pass with Arithmetic blend shader + color_mask=7
        //     (verifies 3-draw code canonicalization, blend linking, and bit-for-bit vs Plan).
        let d_three_blend = [
            packed::ListDraw::arrays(packed::TriangleArrays {
                program: p_preload,
                uniforms: &[],
                texture: Some(&tex_a),
                state: RasterState::default().into(),
                per_instance: 2,
                points: &pts,
                z: None,
                uv: Some(&uv),
                colors: None,
                extra: None,
            }),
            packed::ListDraw::arrays(packed::TriangleArrays {
                program: &p_tinted,
                uniforms: &uniforms,
                texture: Some(&tex_b),
                state: (RasterState {
                    blend: g31_bifrost::raster::BlendMode::Arithmetic(arith),
                    color_mask: 0x7,
                    scissor: Some([8, 8, 32, 32]),
                    ..Default::default()
                })
                .into(),
                per_instance: 2,
                points: &pts,
                z: None,
                uv: Some(&uv),
                colors: None,
                extra: None,
            }),
            packed::ListDraw::arrays(packed::TriangleArrays {
                program: &p_pair,
                uniforms: &[],
                texture: Some(&tex_pair),
                state: RasterState::default().into(),
                per_instance: 2,
                points: &pts,
                z: None,
                uv: Some(&uv),
                colors: None,
                extra: None,
            }),
        ];
        let fast_three_blend = FastPlan::try_build(
            &device,
            [64, 64],
            256,
            [10, 20, 30, 255].into(),
            &d_three_blend,
            dst,
            0,
            None,
            blend_opts,
            true,
        )
        .unwrap()
        .expect("three_draw_blend_shader_arithmetic");
        let (ref3_draws, ref3_lists) = packed::PreparedLists::prepare_draws(
            [64, 64],
            256,
            [10, 20, 30, 255].into(),
            &[
                packed::ListDraw::arrays(packed::TriangleArrays {
                    program: p_preload,
                    uniforms: &[],
                    texture: Some(&tex_a),
                    state: RasterState::default().into(),
                    per_instance: 2,
                    points: &pts,
                    z: None,
                    uv: Some(&uv),
                    colors: None,
                    extra: None,
                }),
                packed::ListDraw::arrays(packed::TriangleArrays {
                    program: &p_tinted,
                    uniforms: &uniforms,
                    texture: Some(&tex_b),
                    state: (RasterState {
                        color_mask: 0x7,
                        scissor: Some([8, 8, 32, 32]),
                        ..Default::default()
                    })
                    .into(),
                    per_instance: 2,
                    points: &pts,
                    z: None,
                    uv: Some(&uv),
                    colors: None,
                    extra: None,
                }),
                packed::ListDraw::arrays(packed::TriangleArrays {
                    program: &p_pair,
                    uniforms: &[],
                    texture: Some(&tex_pair),
                    state: RasterState::default().into(),
                    per_instance: 2,
                    points: &pts,
                    z: None,
                    uv: Some(&uv),
                    colors: None,
                    extra: None,
                }),
            ],
            false,
        )
        .unwrap()
        .unwrap()
        .into_parts();
        let cmds3: Vec<BatchDraw<'_>> = ref3_draws.iter().map(|r| r.draw).collect();
        let mut ref3_plan = Plan::new_for_rasters(&cmds3, &ref3_draws).unwrap();
        ref3_plan.states[1].blend = g31_bifrost::raster::BlendMode::Arithmetic(arith);
        ref3_plan.packed = Some(&ref3_lists);
        ref3_plan.forward = forward::Policy::new(true);
        ref3_plan.store_zs = blend_opts.store_zs;
        ref3_plan.tile_bounds = blend_opts.tile_bounds;
        ref3_plan.texture_features = device.info().texture_features;
        for (idx, r) in ref3_draws.iter().enumerate() {
            if let Some(t) = r.texture {
                ref3_plan.bind_texture(idx, t).unwrap();
            }
        }
        ref3_plan.link_blends().unwrap();
        let mut fast3_code = Vec::with_capacity(fast_three_blend.code_len);
        for prog in fast_three_blend.code_progs[..fast_three_blend.code_prog_count]
            .iter()
            .flatten()
        {
            fast3_code.extend_from_slice(prog.code());
        }
        for bin in fast_three_blend.blend_bins[..fast_three_blend.blend_bin_count]
            .iter()
            .flatten()
        {
            fast3_code.extend_from_slice(bin);
        }
        assert_eq!(
            fast3_code, ref3_plan.code,
            "three_draw_blend_shader_arithmetic: code BO mismatch"
        );
        let base3_bytes = ref3_lists.validate(ref3_plan.draws.len()).unwrap();
        assert_eq!(fast_three_blend.geom_bytes as usize, base3_bytes);
        let mut fast3_geom = vec![0u8; base3_bytes];
        let mut fast3_frag = [0u8; 576];
        fast_three_blend
            .encode_into_slice(
                &mut fast3_geom,
                &mut fast3_frag,
                addrs,
                0x209,
                [None, None, None],
            )
            .unwrap();
        let mut ref3_geom = vec![0u8; base3_bytes];
        let mut ref3_frag = [0u8; 576];
        ref3_plan
            .encode_packed_into_slice(
                &mut ref3_geom,
                &mut ref3_frag,
                addrs,
                0x209,
                &[],
                &ref3_lists,
                base3_bytes,
                false,
            )
            .unwrap();
        ref3_lists
            .copy_payload_direct(&mut ref3_geom[..base3_bytes])
            .unwrap();
        assert_eq!(
            fast3_geom, ref3_geom,
            "three_draw_blend_shader_arithmetic: geometry BO mismatch"
        );
        assert_eq!(
            &fast3_frag[..fast_three_blend.frag_bytes],
            &ref3_frag[..fast_three_blend.frag_bytes],
            "three_draw_blend_shader_arithmetic: fragment BO mismatch"
        );
        assert!(
            std::mem::size_of::<PreparedFastSubmit>() <= 400,
            "PreparedFastSubmit regressed in size: {} bytes",
            std::mem::size_of::<PreparedFastSubmit>()
        );

        // 8. XYUV non-general GeneralMesh + Arithmetic blend shader (exact
        //    `fbo_feedback_atlas` feedback render pass shape!).
        assert!(packed::GeneralMesh::supports_xyuv(&p_tinted));
        let mut raw_vb = Vec::with_capacity(4 * 16);
        let raw_verts: [([f32; 2], [f32; 2]); 4] = [
            ([-1.0, -1.0], [0.0, 0.0]),
            ([1.0, -1.0], [1.0, 0.0]),
            ([1.0, 1.0], [1.0, 1.0]),
            ([-1.0, 1.0], [0.0, 1.0]),
        ];
        for (p, t) in raw_verts {
            raw_vb.extend_from_slice(&p[0].to_le_bytes());
            raw_vb.extend_from_slice(&p[1].to_le_bytes());
            raw_vb.extend_from_slice(&t[0].to_le_bytes());
            raw_vb.extend_from_slice(&t[1].to_le_bytes());
        }
        let mut raw_eb = Vec::with_capacity(6 * 2);
        for idx in [0u16, 1, 2, 0, 2, 3] {
            raw_eb.extend_from_slice(&idx.to_le_bytes());
        }
        let mut raw = packed::RawMesh {
            bufs: vec![packed::RawBuf::Owned(raw_vb)],
            raw_indices: packed::RawBuf::Owned(raw_eb),
            min_id: 0,
            unique: vec![0, 1, 2, 3],
            attrs: {
                let mut attrs = [packed::RawAttrSpec::NONE; list::MAX_ATTRIBUTES];
                for (attr, offset) in attrs.iter_mut().zip([0, 8]) {
                    *attr = packed::RawAttrSpec {
                        fmt: packed::RawAttrFmt::F32_2,
                        buf_idx: 0,
                        offset,
                        stride: 16,
                    };
                }
                attrs
            },
            n_attrs: 2,
            n_verts: 4,
            indices_len: 6,
            index_offset: 64,
            input_bytes: 128,
            compact: None,
        };
        raw.enable_compact();
        let xyuv_mesh = std::sync::Arc::new(
            packed::GeneralMesh::new_raw_with_mode(raw, first_tri, false).unwrap(),
        );
        assert!(xyuv_mesh.xyuv_bounds().is_some());
        let d_xyuv = [
            packed::ListDraw::arrays(packed::TriangleArrays {
                program: p_preload,
                uniforms: &[],
                texture: Some(&tex_a),
                state: RasterState::default().into(),
                per_instance: 2,
                points: &pts,
                z: None,
                uv: Some(&uv),
                colors: None,
                extra: None,
            }),
            packed::ListDraw::GeneralMesh {
                mesh: &xyuv_mesh,
                program: &p_tinted,
                uniforms: &uniforms,
                texture: Some(&tex_b),
                state: (RasterState {
                    blend: g31_bifrost::raster::BlendMode::Arithmetic(arith),
                    color_mask: 0x7,
                    scissor: Some([8, 8, 32, 32]),
                    ..Default::default()
                })
                .into(),
            },
        ];
        let fast_xyuv = FastPlan::try_build(
            &device,
            [64, 64],
            256,
            [10, 20, 30, 255].into(),
            &d_xyuv,
            dst,
            0,
            None,
            packed::ListSubmitOpts {
                store_zs: false,
                allow_crc: false,
                tile_bounds: Some([0, 0, 1, 1]),
            },
            true,
        )
        .unwrap()
        .expect("xyuv_general_mesh_with_blend_shader");
        assert_eq!(fast_xyuv.code_prog_count, 2);
        assert_eq!(fast_xyuv.blend_bin_count, 1);
        assert_eq!(fast_xyuv.code_id_count, 3);
        assert!(fast_xyuv.code_ids[2] >= (1u64 << 62));
        let mut xyuv_geom = vec![0u8; fast_xyuv.geom_bytes as usize];
        let mut xyuv_frag = [0u8; 576];
        fast_xyuv
            .encode_into_slice(
                &mut xyuv_geom,
                &mut xyuv_frag,
                addrs,
                0x209,
                [None, Some(0x0700_0000), None],
            )
            .unwrap();
    }

    fn general_program(vs: &str, fs: &str) -> Program {
        use g31_compiler::graphics::{Stage, compile_general_shader, link};
        link(
            &compile_general_shader(Stage::Vertex, vs).unwrap(),
            &compile_general_shader(Stage::Fragment, fs).unwrap(),
        )
        .unwrap()
    }

    /// `n` chained textures. A render target is a descriptor and an image of
    /// its own, any other texture a single buffer.
    fn textures(device: &Device, first: u32, n: u32, render_targets: bool) -> SampledImage {
        let mut next = None;
        for i in (first..first + n).rev() {
            let view = Buffer::retirement_fixture_at(device, 2000 + i);
            let source = render_targets.then(|| Buffer::retirement_fixture_at(device, 1000 + i));
            let mut info = TextureInfo::probe(view.mapping());
            if let Some(image) = &source {
                info.source = TextureSource::Plane(Plane {
                    layout: crate::StorageLayout::Linear,
                    depth_pair: false,
                    mapping: image.mapping(),
                    offset: 0,
                    stride: 256,
                    format: Format::Rgba8,
                });
            }
            next = Some(SampledImage::new(ImageView {
                second: next.take(),
                source,
                info,
                buffer: view,
                attachment_load: false,
            }));
        }
        next.unwrap()
    }

    /// A mesh read straight from `buffers`: indices, then one per attribute.
    fn direct_mesh(device: &Device, buffers: &[Buffer]) -> std::sync::Arc<packed::GeneralMesh> {
        let mut bos: [Option<Buffer>; 8] = Default::default();
        for (slot, bo) in bos.iter_mut().zip(buffers) {
            *slot = Some(bo.clone());
        }
        let vertices = packed::DirectBuf {
            offset: 0,
            stride: 16,
            bytes: 64,
        };
        let attributes: Vec<_> = (1..buffers.len())
            .map(|i| packed::RawAttrSpec {
                fmt: packed::RawAttrFmt::F32_4,
                buf_idx: i as u8 - 1,
                offset: 0,
                stride: 16,
            })
            .collect();
        std::sync::Arc::new(
            packed::GeneralMesh::new_direct_dedup_ext(
                device,
                Primitive::Triangles,
                bos,
                buffers.len(),
                Some((0, 0, 6, packed::IndexType::U16)),
                std::array::from_fn(|i| (i as u8 + 1, vertices)),
                [0; packed::MAX_DIRECT_BUFFERS],
                attributes.len(),
                &attributes,
                4,
                1,
                None,
            )
            .unwrap(),
        )
    }

    /// Sorted buffers of the vertex job, of the fragment job, and all that
    /// the pass keeps alive. None when the small pass declines `draws`.
    fn job_buffers(
        device: &Device,
        draws: &[packed::ListDraw<'_>],
        depth: bool,
    ) -> Option<[Vec<u32>; 3]> {
        let [target, zs, geometry, fragment, code, heap]: [Buffer; 6] = std::array::from_fn(|i| {
            Buffer::batch_fixture(device, 10 + i as u32, MemoryKind::Data, 64 * 64 * 4)
        });
        let dst = ColorAttachment {
            buffer: &target,
            size: [64, 64],
            stride: 256,
            bgra: false,
        };
        let depth = depth.then_some(DepthStencil {
            format: DepthFormat::D24S8,
            offset: 0,
            buffer: &zs,
            stride: 256,
            clear_depth: 1.0,
            clear_stencil: 0,
        });
        let plan = FastPlan::try_build(
            device,
            [64, 64],
            256,
            [0; 4].into(),
            draws,
            dst,
            0,
            depth,
            packed::ListSubmitOpts::default(),
            true,
        )
        .unwrap()?;
        let meshes = plan.mesh_buffers(device).unwrap();
        let lists = plan.buffer_lists(
            [&geometry, &fragment, &code, &heap],
            dst.buffer,
            depth.map(|z| z.buffer),
            meshes,
        );
        let mut jobs = [
            lists.vt_handles[..lists.vt_len].to_vec(),
            lists.fs_stack[..lists.fs_len].to_vec(),
            lists.fs_buffers.iter().map(Buffer::handle).collect(),
        ];
        jobs.iter_mut().for_each(|j| j.sort_unstable());
        Some(jobs)
    }

    #[test]
    fn small_pass_lists_every_buffer_or_declines() {
        let points = [[[-1.0, -1.0], [3.0, -1.0], [-1.0, 3.0]]; 2];
        let extra = [[[[0.0, 0.0, 0.0, 1.0]; 3]; 3]; 2];
        for (draws, per_draw, targets, depth, taken) in [
            (1, 6, true, false, true),
            (1, 7, true, false, false),
            (1, 8, true, false, false),
            (3, 2, true, false, true),
            (3, 3, true, false, false),
            (3, 5, false, false, true),
            (3, 6, false, false, false),
            (3, 4, false, true, true),
            (3, 5, false, true, false),
        ] {
            let device = faults::fixture().with_forward_pixel_kill();
            let mut fs = String::from(
                "#version 300 es\nprecision highp float;\nin vec2 v_uv;\nout vec4 color;\n",
            );
            for i in 0..per_draw {
                fs += &format!("uniform highp sampler2D t{i};\n");
            }
            fs += "void main() {\n    vec4 c = vec4(0.0);\n";
            for i in 0..per_draw {
                fs += &format!("    c += texture(t{i}, v_uv);\n");
            }
            fs += "    color = c;\n}\n";
            let program = general_program(
                "#version 300 es\nin vec2 pos;\nin vec2 uv;\nout vec2 v_uv;\nvoid main() {\n    v_uv = uv;\n    gl_Position = vec4(pos, 0.0, 1.0);\n}\n",
                &fs,
            );
            let images: Vec<_> = (0..draws)
                .map(|d| textures(&device, 100 * d, per_draw, targets))
                .collect();
            let list: Vec<_> = images
                .iter()
                .map(|image| {
                    packed::ListDraw::arrays(packed::TriangleArrays {
                        program: &program,
                        uniforms: &[],
                        texture: Some(image),
                        state: RasterState::default().into(),
                        per_instance: 2,
                        points: &points,
                        z: None,
                        uv: None,
                        colors: None,
                        extra: Some(&extra),
                    })
                })
                .collect();
            let mut want = vec![10, 12, 13, 14, 15];
            want.extend(depth.then_some(11));
            for i in (0..draws).flat_map(|d| (0..per_draw).map(move |i| 100 * d + i)) {
                want.push(2000 + i);
                want.extend(targets.then_some(1000 + i));
            }
            want.sort_unstable();
            assert_eq!(
                job_buffers(&device, &list, depth),
                taken.then(|| [vec![12, 14, 15], want.clone(), want]),
                "{draws} draws, {per_draw} textures each, render targets {targets}, depth {depth}"
            );
        }

        for (draws, attributes, shared, taken) in [
            (3, 3, false, true),
            (3, 4, false, false),
            (2, 5, false, true),
            (2, 6, false, false),
            (3, 6, true, true),
        ] {
            let device = faults::fixture().with_forward_pixel_kill();
            let mut vs = String::from("#version 300 es\n");
            for i in 0..attributes {
                vs += &format!("layout(location = {i}) in vec4 a{i};\n");
            }
            vs += "void main() {\n    gl_Position = a0";
            for i in 1..attributes {
                vs += &format!(" + a{i}");
            }
            vs += ";\n}\n";
            let program = general_program(
                &vs,
                "#version 300 es\nprecision highp float;\nout vec4 color;\nvoid main() { color = vec4(1.0); }\n",
            );
            let sets: Vec<Vec<Buffer>> = (0..if shared { 1 } else { draws })
                .map(|d| {
                    (0..=attributes)
                        .map(|i| {
                            let handle = 100 * (d + 1) + i;
                            Buffer::batch_fixture(&device, handle, MemoryKind::Data, 4096)
                        })
                        .collect()
                })
                .collect();
            let meshes: Vec<_> = (0..draws as usize)
                .map(|d| direct_mesh(&device, &sets[d % sets.len()]))
                .collect();
            let list: Vec<_> = meshes
                .iter()
                .map(|mesh| packed::ListDraw::GeneralMesh {
                    mesh,
                    program: &program,
                    uniforms: &[],
                    texture: None,
                    state: RasterState::default().into(),
                })
                .collect();
            let of_meshes: Vec<u32> = sets.iter().flatten().map(Buffer::handle).collect();
            let fs = vec![10, 12, 13, 14, 15];
            assert_eq!(
                job_buffers(&device, &list, false),
                taken.then(|| [
                    [vec![12, 14, 15], of_meshes.clone()].concat(),
                    fs.clone(),
                    [fs, of_meshes].concat(),
                ]),
                "{draws} meshes, {attributes} attributes each, shared {shared}"
            );
        }
    }

    #[test]
    fn prepared_fast_submit_is_send_static_and_outlives_pool() {
        fn assert_send_static<T: Send + 'static>() {}
        assert_send_static::<PreparedFastSubmit>();
    }
}
