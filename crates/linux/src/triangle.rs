//! A linked vertex/tiler submission and a separate dependent fragment
//! submission. A draw instance owns all writable state including its heap.
pub(super) mod batch;
mod clip;
#[cfg(test)]
#[path = "../../bifrost/tests/polygon/decode.rs"]
pub(crate) mod decode;
pub(super) mod geometry;
pub(super) mod input;
mod interface;
mod markers;
pub use markers::{MarkedTriangle, TriangleTiming};
mod mixed;
pub(super) mod mrt;
pub(super) mod occlusion;
pub(super) mod pass;
pub(super) mod polygon;
pub(super) mod raster;
mod sampled;
mod texel;
pub(super) mod vertices;
use super::{Buffer, Device, Fence, MemoryKind, Stage, invalid, probe};
use g31_bifrost::{
    CLEAR_BYTES, JobHeader, JobType,
    isa::{FRAGMENT_ENTRY, GRAPHICS_CODE_BYTES},
    triangle::{
        self, Addresses, GEOMETRY_BYTES, HEAP_BYTES, POSITIONS, SampleMode, TILER_JOB, Triangle,
    },
};
use g31_compiler::graphics::{Program, Stage as ShaderStage, compile_shader, link};
use g31_execution::{Address, AddressSpace, Chain, Mapping};
use std::{io, time::Duration};

const INPUT: Triangle = Triangle {
    size: [64, 64],
    stride: 256,
    points: [[-0.75, -0.75], [0.75, -0.75], [-0.75, 0.25]],
    color: [255, 128, 51, 255],
    clear: [9, 19, 27, 255],
};

fn ptr(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

/// One image can have two view headers for reading D24S8. The single
/// depth preload addresses the second header as texture zero. Two VAR_TEX
/// preloads require a sampler at each texture index. Explicit instructions
/// for the same pair use sampler zero for both accesses.
struct TextureTable {
    texture: u64,
    sampler: u64,
    surface: u64,
    textures: u32,
    samplers: u32,
}

impl TextureTable {
    fn new(paired: bool, program: Option<&Program>) -> Self {
        if !paired {
            return Self {
                texture: 0,
                sampler: 32,
                surface: 64,
                textures: 1,
                samplers: 1,
            };
        }
        let cfg = program.map(Program::fragment_config).unwrap_or_default();
        let dual = cfg.message_preload_2 != 0;
        let depth_only = cfg.message_preload != 0 && !dual;
        Self {
            texture: if depth_only { 32 } else { 0 },
            sampler: 64,
            surface: g31_bifrost::texture::ZS_SURFACE as u64,
            textures: if depth_only { 1 } else { 2 },
            samplers: if dual { 2 } else { 1 },
        }
    }

    fn counts(&self) -> u32 {
        (self.textures << 16) | self.samplers
    }

    /// Where the textures and the samplers start.
    fn addresses(&self, va: u64) -> [u64; 2] {
        [va + self.texture, va + self.sampler]
    }

    fn bind(&self, geom: &mut [u8], va: u64) -> io::Result<()> {
        let texture = va
            .checked_add(self.texture)
            .ok_or_else(|| invalid("texture pointer overflow"))?;
        let sampler = va
            .checked_add(self.sampler)
            .ok_or_else(|| invalid("sampler pointer overflow"))?;
        geom[352..360].copy_from_slice(&texture.to_le_bytes());
        geom[360..368].copy_from_slice(&sampler.to_le_bytes());
        geom[520..524].copy_from_slice(&self.counts().to_le_bytes());
        Ok(())
    }
}

fn graph(
    mappings: [Mapping; 5],
    image: &triangle::Jobs<impl AsRef<[u8]>>,
    output_bytes: u64,
    program: Option<&Program>,
) -> io::Result<(AddressSpace, Chain, Chain)> {
    crate::RasterState::default()
        .validate_fragment_properties(
            &image.geometry,
            SampleMode::Single,
            program.is_some_and(Program::may_discard),
            program.is_some_and(Program::restores_depth),
        )
        .map_err(io::Error::other)?;
    let data = Record {
        packed: None,
        geometry: &image.geometry,
        counter: None,
        program,
        code_offset: 0,
        code_bytes: image.code.as_ref().len() as u64,
        texture: None,
        secondary: None,
        multi_textures: None,
        multi_table_off: None,
        ubuf_off: None,
        texel_extent: None,
        fetch: None,
        polygon: None,
        indirect: None,
        blends: [None; 8],
        vertices: 3,
        programmable: false,
    };
    batch_graph(
        mappings,
        &[data],
        (0, &image.fragment),
        0,
        output_bytes,
        crate::StorageLayout::Linear,
        [crate::TargetFormat::Rgba8; 8],
        None,
        true,
        SampleMode::Single,
        None,
        [0; 4],
        false,
        false,
    )
}

struct Record<'a> {
    packed: Option<batch::packed::Block>,
    counter: Option<&'a occlusion::Binding>,
    geometry: &'a [u8; GEOMETRY_BYTES],
    program: Option<&'a Program>,
    code_offset: u64,
    code_bytes: u64,
    texture: Option<raster::TextureInfo>,
    secondary: Option<&'a raster::TextureInfo>,
    multi_textures: Option<&'a [raster::TextureInfo]>,
    multi_table_off: Option<u64>,
    ubuf_off: Option<u64>,
    texel_extent: Option<u32>,
    fetch: Option<vertices::Fetch>,
    polygon: Option<polygon::Fetch>,
    indirect: Option<(Mapping, u32)>,
    blends: batch::blends::Calls,
    vertices: usize,
    programmable: bool,
}

impl Record<'_> {
    fn textures(&self) -> impl Iterator<Item = raster::TextureInfo> {
        self.texture.into_iter().chain(self.secondary.copied())
    }
}

/// Validate all indirect fetches against the linked shader, independent
/// of the raster state used to produce the packet. The packed XYUV form
/// uses a single hardware attribute even when both API inputs are active.
fn vertex_layout(
    g: &[u8; GEOMETRY_BYTES],
    program: Option<&Program>,
) -> io::Result<(u64, u64, u64)> {
    let xyz = match program.map_or(2, Program::position_components) {
        2 => false,
        3 | 4 => true,
        _ => return Err(invalid("unsupported vertex position width")),
    };
    let uv = program.is_some_and(|p| p.uv_attribute().is_some());
    let color = program.is_some_and(|p| p.color_attribute().is_some());
    if color
        && (!xyz
            || !uv
            || program.is_some_and(|p| p.clip_distance_mask() != 0 || p.interpolator_count() != 2))
    {
        return Err(invalid("unsupported vertex color interface"));
    }
    let (table, data, count) = if let Some(p) = program.filter(|p| p.is_general()) {
        let count = p.general_attributes().len();
        let data = if count == 4 {
            triangle::FOUR_VERTICES
        } else {
            triangle::EXTENDED_VERTICES
        };
        (triangle::EXTENDED_INPUT, data, count)
    } else if program.is_some_and(|p| p.four_attributes().is_some()) {
        (triangle::EXTENDED_INPUT, triangle::FOUR_VERTICES, 4)
    } else if xyz {
        (
            triangle::EXTENDED_INPUT,
            triangle::EXTENDED_VERTICES,
            1 + usize::from(uv) + usize::from(color),
        )
    } else {
        (832, 960, 1)
    };
    if (ptr(g, 456) >> 32) & 0xffff != count as u64 || g[784..800].iter().any(|&b| b != 0) {
        return Err(invalid("invalid vertex attribute buffer"));
    }
    let general = program.filter(|p| p.is_general());
    for i in 0..count {
        let format = match general {
            Some(p) => u64::from(p.integer_inputs().vector(i)),
            None => (191 << 22) | (u64::from(xyz) << 9),
        };
        if ptr(g, table + i * 8) != (format | ((i as u64 * 16) << 32)) {
            return Err(invalid("invalid vertex attribute format or offset"));
        }
    }
    Ok((table as u64, data as u64, count as u64))
}

#[allow(
    clippy::too_many_arguments,
    reason = "Validate both job chains and all render target metadata"
)]
fn batch_graph(
    [geom, frag, code, heap, dst]: [Mapping; 5],
    records: &[Record<'_>],
    (fragment_offset, f): (u32, &[u8]),
    output_offset: u32,
    output_bytes: u64,
    color_layout: crate::StorageLayout,
    target_formats: [crate::TargetFormat; 8],
    depth: Option<raster::DepthInfo>,
    store_zs: bool,
    mode: SampleMode,
    mrt: Option<&mrt::Frame>,
    texture_features: [u64; 4],
    suballocated: bool,
    banded: bool,
) -> io::Result<(AddressSpace, Chain, Chain)> {
    if records.is_empty() || records.len() > input::MAX_BATCH_DRAWS {
        return Err(invalid("triangle count out of range"));
    }
    occlusion::validate_roles(records, [geom, frag, code, heap, dst], mrt, depth)?;
    texel::validate_roles(records, [geom, frag, code, heap, dst], mrt, depth)?;
    let p = JobHeader::decode(f).map_err(io::Error::other)?;
    if p.kind != JobType::Fragment || p.index != 1 || p.next != 0 || !probe::fresh(p) {
        return Err(invalid("bad G31 draw header"));
    }
    let mut space = AddressSpace::new(geom.file);
    let a = space.insert(geom).map_err(io::Error::other)?;
    let b = space.insert(frag).map_err(io::Error::other)?;
    let c = space.insert(code).map_err(io::Error::other)?;
    let d = space.insert(heap).map_err(io::Error::other)?;
    let e = space.insert(dst).map_err(io::Error::other)?;
    let count = mrt.map_or(1, |frame| frame.count);
    if !(1..=8).contains(&count) {
        return Err(invalid("invalid MRT slot count"));
    }
    let emit_zs = depth.is_some() && store_zs;
    let extra = 64 * (usize::from(emit_zs) + count - 1);
    if f.len() != CLEAR_BYTES + extra {
        return Err(invalid("unexpected attachment image length"));
    }
    // Every job keeps the real mapping identity and allocation size.
    // Only the descriptor offsets are relative to the private record.
    let base = u64::from(fragment_offset);
    if !base.is_multiple_of(f.len() as u64) || base + f.len() as u64 > frag.size {
        return Err(invalid("invalid fragment record offset or size"));
    }
    let pixel = |at, len| Address::new(b, base + at, len);
    // Reconstruct the footprint from this relocated FBD and the
    // final expanded command chain, independent of the allocation.
    let extent = u32::from_le_bytes(f[96..100].try_into().unwrap());
    let size = [(extent & 0xffff) + 1, (extent >> 16) + 1];
    let heap_bytes = if banded {
        if records.iter().any(|r| r.packed.is_some()) {
            return Err(invalid("packed records in an ordered row pass"));
        }
        batch::band_heap_bytes(size, records.len()).ok_or(invalid("invalid row heap footprint"))?
    } else {
        let loads = records.iter().map(|r| {
            r.packed.map_or((false, 1), |block| {
                block.heap_load(
                    r.program
                        .is_some_and(|p| p.four_attributes().is_some() || p.is_general()),
                )
            })
        });
        batch::packed::heap_bytes(size, loads)?
    };
    if heap.size != u64::from(heap_bytes) || !heap.gpu_va.is_multiple_of(HEAP_BYTES.into()) {
        return Err(invalid("unexpected heap capacity or alignment"));
    }
    let arena = Address::new(d, 0, u64::from(heap_bytes));
    let context = Address::new(a, 1088, 192);
    let cursor = Address::new(a, 1280, 32);
    let vertex = Address::new(a, 0, 192);
    let fragment = pixel(0, 64);
    let fb = pixel(64, 192 + extra as u64);
    // Vertex, tiler, shader and stream descriptors repeat at each
    // record. Use conservative capacity hints for the two independent
    // graphs. Textures or blend calls can add more sources.
    let n = records.len();
    let (mut first, mut second) = if n >= 16 {
        let region = Address::new(a, 0, (n * GEOMETRY_BYTES) as u64);
        (
            Chain::with_descriptors(vertex, region, 7 * n, 26 * n).map_err(io::Error::other)?,
            Chain::with_descriptors(fragment, region, 3 * n, 8 * n).map_err(io::Error::other)?,
        )
    } else {
        (Chain::new(vertex), Chain::new(fragment))
    };
    let tag = 1 | (u64::from(emit_zs) << 1) | (((count - 1) as u64) << 2);
    if ptr(f, 40) & 63 != tag {
        return Err(invalid("invalid FBD tag"));
    }
    second.reference(fragment, fb, ptr(f, 40) & !63);
    second.reference(fb, pixel(256 + extra as u64, 256), ptr(f, 80));
    second.reference(fb, context, ptr(f, 120));
    let width = u64::from(u16::from_le_bytes([f[96], f[97]])) + 1;
    let height = u64::from(u16::from_le_bytes([f[98], f[99]])) + 1;
    let writes = |bo| {
        bo == e
            || mrt.is_some_and(|frame| frame.slots.iter().flatten().any(|p| p.mapping.bo() == bo))
    };
    let samples = mode.samples();
    let output_start = u64::from(output_offset);
    let output_end = output_bytes
        .checked_mul(u64::from(mode.color_planes()))
        .and_then(|bytes| output_start.checked_add(bytes))
        .ok_or(invalid("writeback span overflow"))?;
    let disjoint_target =
        suballocated && mrt.is_none() && depth.is_none() && output_end <= dst.size;
    let word = |at: usize| u32::from_le_bytes(f[at..at + 4].try_into().unwrap());
    if let Some(frame) = mrt {
        frame.reference_with_formats(
            &mut space,
            &mut second,
            fb,
            [geom, frag, code, heap, dst],
            depth,
            mode,
            &target_formats,
            f,
        )?;
    } else {
        let pitch = ptr(f, 232 + extra) & 0xffff_ffff;
        // Independently check JS0 writeback mode and sample locations. Frame
        // stride always describes one layer, even when the BO must hold four.
        let writeback = match mode {
            SampleMode::Single => 0,
            SampleMode::Layered4 => 3,
            SampleMode::Resolve4 => 1,
        };
        let color_block = match color_layout {
            crate::StorageLayout::Linear => 2u32,
            crate::StorageLayout::UTiled => 1u32,
            crate::StorageLayout::AfbcColor | crate::StorageLayout::AfbcDepth => 13u32,
        };
        let target_fmt = target_formats[0];
        let (expected_internal, expected_fmt, expected_srgb) = match target_fmt {
            crate::TargetFormat::Rgba8 => (1u32, 19u32, 0u32),
            crate::TargetFormat::R8 => (1, 16, 0),
            crate::TargetFormat::Rg8 => (1, 17, 0),
            crate::TargetFormat::Rgb565 => (5, 21, 0),
            crate::TargetFormat::Srgb8Alpha8 => (1, 19, 1 << 14),
            crate::TargetFormat::Rg16Float => (34, 3, 0),
            crate::TargetFormat::Rgba16Float => (35, 5, 0),
        };
        let expected_w1_lo = (1 << 15)
            | expected_srgb
            | (writeback << 12)
            | (color_block << 8)
            | (expected_fmt << 3)
            | 1;
        if word(108) & 0x0038_003f != (samples as u32).ilog2() | samples.pattern() << 3
            || word(192 + extra) != expected_internal << 26
            || word(196 + extra) & 0xffff != expected_w1_lo
            || f[256 + extra..] != samples.locations()
        {
            return Err(invalid("inconsistent sample pattern or color writeback"));
        }
        if color_layout.is_afbc() {
            let afbc = g31_bifrost::afbc_tiled_layout([width as u32, height as u32], 4)
                .map_err(io::Error::other)?;
            let header = ptr(f, 208 + extra);
            let body = ptr(f, 224 + extra);
            if !output_offset.is_multiple_of(4096)
                || word(216 + extra) != afbc.row_stride
                || body != header.wrapping_add(u64::from(afbc.body_offset))
                || u64::from(afbc.total_bytes) != output_bytes
            {
                return Err(invalid("mismatched AFBC attachment descriptor"));
            }
            second.reference(
                fb,
                Address::new(e, u64::from(output_offset), u64::from(afbc.total_bytes)),
                header,
            );
        } else {
            let cpp = u64::from(target_fmt.bytes_per_pixel());
            let pitch_ok = if color_layout.is_utiled() {
                pitch.is_multiple_of(16 * 64)
                    && pitch / 16 >= width * cpp
                    && pitch * height.div_ceil(16) == output_bytes
            } else {
                pitch.is_multiple_of(64) && pitch >= width * cpp && pitch * height == output_bytes
            };
            if !output_offset.is_multiple_of(64)
                || !pitch_ok
                || ptr(f, 232 + extra) >> 32 != output_bytes
            {
                return Err(invalid("mismatched attachment pitch or byte span"));
            }
            second.reference(
                fb,
                Address::new(
                    e,
                    u64::from(output_offset),
                    output_bytes * u64::from(mode.color_planes()),
                ),
                ptr(f, 224 + extra),
            );
        }
    }
    if let Some(z) = depth {
        if [a, b, c, d].contains(&z.mapping.bo()) || writes(z.mapping.bo()) {
            return Err(invalid("aliased depth attachment"));
        }
        let offset = u64::from(z.offset);
        if !offset.is_multiple_of(64) || (offset != 0 && z.layout != crate::StorageLayout::Linear) {
            return Err(invalid("invalid depth attachment offset"));
        }
        if z.format == crate::DepthFormat::D16
            && (z.layout != crate::StorageLayout::Linear
                || mode != SampleMode::Single
                || !store_zs
                || z.stencil != 0
                || word(112) != ((1 << 21) | (1 << 18))
                || word(116) != z.depth.to_bits())
        {
            return Err(invalid("invalid D16 depth descriptor"));
        }
        space.insert(z.mapping).map_err(io::Error::other)?;
        if !store_zs {
            // In-tile depth has no external writeback pointer. Check its
            // exact control word and clear values, and still validate the
            // full four-plane allocation and the attachment's alias roles.
            let bytes = u64::from(pass::footprint([width as u32, height as u32], z.stride)?) * 4;
            if mode != SampleMode::Resolve4
                || z.layout != crate::StorageLayout::Linear
                || offset + bytes > z.mapping.size
                || word(112) != ((1 << 16) | u32::from(z.stencil))
                || word(116) != z.depth.to_bits()
            {
                return Err(invalid("invalid transient four-sample D24S8"));
            }
        }
    }
    if let Some(z) = depth.filter(|_| store_zs) {
        let offset = u64::from(z.offset);
        let bo = z.mapping.bo();
        let depth_block = match z.layout {
            crate::StorageLayout::Linear => 2u32,
            crate::StorageLayout::UTiled => 1u32,
            crate::StorageLayout::AfbcColor | crate::StorageLayout::AfbcDepth => 13u32,
        };
        let layers = if samples == crate::Samples::One { 0 } else { 3 };
        let format = match z.format {
            crate::DepthFormat::D16 => 1,
            crate::DepthFormat::D24S8 => 5,
        };
        if word(204) != (1 << 10) | (layers << 8) | (depth_block << 4) | format {
            return Err(invalid("depth descriptor format mismatch"));
        }
        if z.layout.is_afbc() {
            let afbc = g31_bifrost::afbc_tiled_layout([width as u32, height as u32], 4)
                .map_err(io::Error::other)?;
            let header = ptr(f, 208);
            let body = ptr(f, 224);
            if word(216) != afbc.row_stride
                || body != header.wrapping_add(u64::from(afbc.body_offset))
            {
                return Err(invalid("D24S8 AFBC descriptor mismatch"));
            }
            second.reference(fb, Address::new(bo, 0, u64::from(afbc.total_bytes)), header);
        } else {
            let (row, size) = if z.layout.is_utiled() {
                let row = u64::from(z.stride) * 16;
                (row, height.div_ceil(16) * row)
            } else {
                (u64::from(z.stride), height * u64::from(z.stride))
            };
            if !z.stride.is_multiple_of(64)
                || u64::from(z.stride) < width * u64::from(z.format.bytes())
                || ptr(f, 216) != ((size << 32) | row)
                || size > u64::from(u32::MAX)
            {
                return Err(invalid("depth descriptor stride mismatch"));
            }
            second.reference(
                fb,
                Address::new(bo, offset, size * samples as u64),
                ptr(f, 208),
            );
        }
    }
    let base = records[0].geometry;
    mode.validate_geometry(base).map_err(io::Error::other)?;
    let heap_top = heap
        .gpu_va
        .checked_add(u64::from(heap_bytes))
        .ok_or(invalid("heap address overflow"))?;
    if ptr(base, 1280) != u64::from(heap_bytes) << 32
        || ptr(base, 1288) != heap.gpu_va
        || ptr(base, 1296) != heap.gpu_va
        || ptr(base, 1304) != heap_top
    {
        return Err(invalid("tiler heap descriptor mismatch"));
    }
    for chain in [&mut first, &mut second] {
        chain.reference(context, cursor, ptr(base, 1112));
        chain.reference(cursor, arena, ptr(base, 1288));
        chain.reference(cursor, arena, ptr(base, 1296));
    }
    let mut packed_end = records.len() * GEOMETRY_BYTES;
    for (i, record) in records.iter().enumerate() {
        let g = record.geometry;
        let program = record.program;
        if let Some(views) = record.multi_textures {
            // General shaders use a contiguous table even for more than two
            // samplers. The legacy secondary slot is not part of this table.
            if program
                .is_none_or(|p| !p.is_general() || !raster::pair::matches_views(p, views.len()))
                || record.secondary.is_some()
                || record.fetch.is_some()
                || record.multi_table_off.is_none()
                || record.texture.is_none_or(|t| {
                    !raster::pair::ordinary(t)
                        || views.first().is_none_or(|v| v.mapping != t.mapping)
                })
            {
                return Err(invalid("mismatched general texture tables"));
            }
        } else if record.multi_table_off.is_some()
            || program.map_or(record.secondary.is_some(), |p| {
                !raster::pair::matches(p, record.secondary.is_some())
            })
            || record.secondary.is_some()
                && (record.fetch.is_some()
                    || record.texture.is_none_or(|t| !raster::pair::ordinary(t)))
        {
            return Err(invalid("mismatched linked texture tables"));
        }
        let code_bytes = record.code_bytes;
        code.executable(record.code_offset, code_bytes)
            .map_err(io::Error::other)?;
        let v = JobHeader::decode(g).map_err(io::Error::other)?;
        let t = JobHeader::decode(&g[TILER_JOB..]).map_err(io::Error::other)?;
        let previous = 2 * i as u16;
        if v.kind != JobType::Vertex
            || t.kind != JobType::Tiler
            || v.index != previous + 1
            || t.index != previous + 2
            || v.dependencies != [0, 0]
            || t.dependencies != [v.index, previous]
            || !probe::fresh(v)
            || !probe::fresh(t)
        {
            return Err(invalid("invalid vertex or tiler dependencies"));
        }
        let geo = |at, len| Address::new(a, (i * GEOMETRY_BYTES) as u64 + at, len);
        let entry = program.map_or(FRAGMENT_ENTRY, Program::fragment_entry) as u64;
        if entry >= code_bytes {
            return Err(invalid("missing fragment program"));
        }
        let shader = |at| {
            Address::new(
                c,
                record.code_offset + at,
                if at == 0 { entry } else { code_bytes - entry },
            )
        };
        let streams = program.map_or(0, Program::interpolator_count);
        let size_output = program.is_some_and(Program::writes_point_size);
        let outputs = streams + 1 + usize::from(size_output);
        let arrays = if let Some(block) = record.packed {
            // Packed vertex ranges are identical for one and four samples.
            // Attachment bounds and sample state are checked separately.
            // Packed Resolve4 is valid only for the checked transient path,
            // which has no external depth writeback or query reports.
            if (mode == SampleMode::Resolve4 && (store_zs || record.counter.is_some()))
                || mrt.is_some()
                || suballocated
                || records.len() > batch::MAX_PACKED_DRAWS
            {
                return Err(invalid("incompatible packed pass"));
            }
            Some(block.streams(record, geom, &mut packed_end)?)
        } else {
            None
        };
        let n = arrays.map_or(record.vertices, |a| a.vertices);
        let mode = match record.vertices {
            1 => 1u32,
            2 => 2,
            3 => 8,
            _ => return Err(invalid("invalid primitive vertex count")),
        };
        let bytes = 16 * n as u64;
        let descriptor = |offset| [ptr(g, offset), ptr(g, offset + 8)];
        let word = |at: usize| u32::from_le_bytes(g[at..at + 4].try_into().unwrap());
        let native = arrays.and_then(|a| a.native);
        if let Some(fetch) = native {
            fetch.launch(g, program.ok_or(invalid("missing indexed program"))?)?;
        } else if record.programmable && (n != 1 || !size_output)
            || word(32) != n as u32 - 1
            || word(224) != word(32)
            || word(244) != word(32)
            || word(36) != 0x2800_0000
            || word(40) != 5 << 26
            || word(228) != word(36)
            || word(232) & !(1 << 15)
                != mode | (u32::from(record.programmable) << 12) | (3 << 16) | (6 << 26)
            || ptr(g, 236) != 0
            || ptr(g, 248) != 0
            || word(64) != 3
            || ptr(g, 68) != 0
            || ptr(g, 324) != 0
        {
            return Err(invalid("invalid primitive invocation or vertex range"));
        }
        let smooth = streams > 0;
        if streams > 6
            || (ptr(g, 456) >> 48) as usize != outputs
            || (ptr(g, 520) >> 48) as usize != streams
        {
            return Err(invalid("shader varying interface mismatch"));
        }
        let table = if size_output
            || program.is_some_and(|p| p.clip_distance_mask() != 0)
            || streams >= 3
        {
            triangle::CLIP_BUFFERS
        } else if smooth {
            triangle::VARYING_BUFFERS
        } else {
            800
        };
        let table_range = geo(table as u64, 16 * (outputs + 1) as u64);
        if program.is_some_and(Program::polygon_input) != record.polygon.is_some() {
            return Err(invalid("mismatched polygon fetch origin"));
        }
        let (input_table, vertex_data, attribute_count) = if native.is_some() {
            (triangle::EXTENDED_INPUT as u64, None, 4)
        } else if let Some(fetch) = record.polygon {
            let m = fetch.mapping;
            if mrt.is_none()
                || record.fetch.is_some()
                || [geom, frag, code, heap, dst]
                    .iter()
                    .any(|b| b.reservation == m.reservation || b.bo() == m.bo())
                || mrt.is_some_and(|f| {
                    f.slots
                        .iter()
                        .flatten()
                        .any(|p| p.mapping.reservation == m.reservation || p.mapping.bo() == m.bo())
                })
                || depth.is_some_and(|z| {
                    z.mapping.reservation == m.reservation || z.mapping.bo() == m.bo()
                })
                || record.texture.is_some_and(|t| {
                    t.mapping.bo() == m.bo()
                        || t.separate_storage().is_some_and(|s| s.bo() == m.bo())
                })
                || word(460) & 0xffff != fetch.attributes
                || g[784..800].iter().any(|&b| b != 0)
            {
                return Err(invalid("aliased polygon stream or invalid input count"));
            }
            fetch.check(program.ok_or(invalid("missing passthrough shader"))?, n)?;
            space.insert(m).map_err(io::Error::other)?;
            let table = triangle::EXTENDED_INPUT;
            let attrs: [u64; 4] = std::array::from_fn(|lane| ptr(g, table + 8 * lane));
            let bind = if fetch.geometry {
                Chain::geometry_stream
            } else {
                Chain::polygon_stream
            };
            bind(
                &mut first,
                geo(768, 32),
                m,
                fetch.first,
                fetch.vertices,
                descriptor(768),
                &attrs[..fetch.attributes as usize],
            )
            .map_err(io::Error::other)?;
            (table as u64, None, u64::from(fetch.attributes))
        } else if let Some(fetch) = record.fetch {
            let separated = disjoint_target
                && fetch.mapping == dst
                && (fetch.start >= output_end
                    || fetch
                        .start
                        .checked_add(fetch.size)
                        .is_some_and(|end| end <= output_start));
            if [a, b, c, d].contains(&fetch.mapping.bo())
                || writes(fetch.mapping.bo()) && !separated
                || mrt.is_some()
                || depth.is_some()
                || record.texture.is_some()
                    != program.is_some_and(|p| p.sampled_binding().is_some())
                || record
                    .texture
                    .is_some_and(|t| t.mapping.bo() == fetch.mapping.bo())
                || n != 3
                || size_output
            {
                return Err(invalid("external vertex storage overlaps draw resources"));
            }
            vertices::validate_shader(program.ok_or(invalid("missing external vertex program"))?)?;
            fetch.validate(g)?;
            let bo = space.insert(fetch.mapping).map_err(io::Error::other)?;
            (832, Some(Address::new(bo, fetch.start, fetch.size)), 1)
        } else {
            let (table, at, count) = vertex_layout(g, program)?;
            (
                table,
                Some(arrays.map_or(geo(at, bytes * count), |a| a.input)),
                count,
            )
        };
        let push = |linked: usize, old: u64| {
            if program.is_some() {
                geo(linked as u64, 256)
            } else {
                geo(old, 16)
            }
        };
        let vs_push = if let Some((bank, offset)) = record.indirect {
            if !record.polygon.is_some_and(|fetch| fetch.geometry)
                || !offset.is_multiple_of(64)
                || u64::from(offset) + 64 > bank.size
                || [geom, frag, code, heap, dst]
                    .iter()
                    .any(|m| m.bo() == bank.bo() || m.reservation == bank.reservation)
                || record
                    .polygon
                    .is_some_and(|fetch| fetch.mapping.bo() == bank.bo())
                || writes(bank.bo())
                || depth.is_some_and(|z| z.mapping.bo() == bank.bo())
            {
                return Err(invalid("aliased or out-of-bounds indirect push"));
            }
            let key = space.insert(bank).map_err(io::Error::other)?;
            Address::new(key, offset.into(), 64)
        } else {
            push(triangle::VS_PUSH, 864)
        };
        let fs_push = push(triangle::FS_PUSH, 896);
        let has_fs_data = ptr(g, 560) & (127 << 15) != 0;
        if !has_fs_data && ptr(g, 368) != 0 {
            return Err(invalid("nonempty unused FS push pointer"));
        }
        let vertex = geo(0, 192);
        let tiler = geo(192, 256);
        let draw = geo(512, 64 + 16 * count as u64);
        for (slot, program) in record.blends[..count].iter().enumerate() {
            let at = 576 + 16 * slot;
            let shader_mode = ptr(g, at) & (1 << 9) != 0 && ptr(g, at + 8) & 3 == 0;
            if shader_mode != program.is_some() {
                return Err(invalid("unexpected or absent blend program reference"));
            }
        }
        let storage = geo(
            if mrt.is_some() {
                triangle::MRT_TLS as u64
            } else {
                640
            },
            32,
        );
        let positions = arrays.map_or(geo(POSITIONS as u64, bytes), |a| a.positions);
        let stream = |chain: &mut Chain, table, data, stride, words| {
            if let Some(arrays) = arrays {
                arrays.reference(chain, table, data, stride, words)
            } else {
                chain
                    .primitive_stream(table, data, n, stride, words)
                    .map_err(io::Error::other)
            }
        };
        let buffer = record.texture.and_then(|t| t.texels());
        texel::check_extent(record)?;
        if program.and_then(Program::texel_count_slot).is_some() != buffer.is_some()
            || buffer.is_none() && (ptr(g, 384) != 0 || ptr(g, 392) != 0 || word(524) & 0xffff != 0)
        {
            return Err(invalid("mismatched fragment attribute binding"));
        }
        if let Some(binding) = buffer {
            binding.reference(record, &mut space, tiler, arena, &mut first, &mut second)?;
        } else if let (Some(multi), Some(table_off)) =
            (record.multi_textures, record.multi_table_off)
        {
            let count = multi.len();
            let expected_word = ((count as u32) << 16) | (count as u32);
            if count == 0
                || count > g31_bifrost::texture::pair::MAX_MULTI_SAMPLERS
                || ptr(g, 520) as u32 != expected_word
            {
                return Err(invalid("general multi-sampler count mismatch"));
            }
            let descriptors = raster::pair::multi_descriptors(multi, texture_features)?;
            let tex_region = Address::new(a, table_off, 32 * count as u64);
            let smp_region = Address::new(
                a,
                table_off + (g31_bifrost::texture::pair::MULTI_TABLE_BYTES / 2) as u64,
                32 * count as u64,
            );
            first.reference(tiler, tex_region, ptr(g, 352));
            first.reference(tiler, smp_region, ptr(g, 360));
            second.indirect(arena, tex_region);
            second.indirect(arena, smp_region);
            for (unit, &info) in multi.iter().enumerate() {
                let m = info.mapping;
                if [a, b, c, d].contains(&m.bo())
                    || writes(m.bo())
                    || depth.is_some_and(|z| z.mapping.bo() == m.bo())
                {
                    return Err(invalid("invalid multi-texture binding"));
                }
                let bo = space.insert(m).map_err(io::Error::other)?;
                let surface_count = usize::from(info.levels) * usize::from(info.layers());
                let level = Address::new(bo, 64, 16 * surface_count as u64);
                let bytes = &descriptors[unit];
                let source = if let Some(mapping) = info.separate_storage() {
                    let source = mapping.bo();
                    let separated =
                        disjoint_target && info.separated(dst, output_start..output_end)?;
                    if [a, b, c, d, bo].contains(&source)
                        || writes(source) && !separated
                        || depth.is_some_and(|z| z.mapping.bo() == source)
                    {
                        return Err(invalid("texture feedback or aliased output"));
                    }
                    space.insert(mapping).map_err(io::Error::other)?
                } else {
                    bo
                };
                let pointer = ptr(bytes, 16);
                first.reference(tex_region, level, pointer);
                second.reference(tex_region, level, pointer);
                let default_off = match info.source {
                    raster::TextureSource::Afbc(_) => sampled::AFBC_PIXELS as u64,
                    raster::TextureSource::UTiled(..) => sampled::UTILED_PIXELS as u64,
                    _ => sampled::PIXELS as u64,
                };
                let mut base = info.plane().map_or(default_off, |p| u64::from(p.offset));
                for surf in 0..surface_count {
                    if let Some(external) = info.external(surf) {
                        base = external.offset.into();
                    }
                    let at = 64 + 16 * surf;
                    let (va, size) = info.mip_span(surf, ptr(bytes, at), ptr(bytes, at + 8))?;
                    let pixels = Address::new(source, base, size);
                    first.reference(level, pixels, va);
                    second.reference(level, pixels, va);
                    base += size;
                }
            }
        } else if program.is_some_and(Program::needs_sampled_image) {
            use g31_bifrost::texture::pair;
            let primary = record
                .texture
                .ok_or_else(|| invalid("missing sampled texture"))?;
            let views = if let Some(&other) = record.secondary {
                // Both heads live in geometry; neither old descriptor
                // nor pixel storage may alias a writer or private arena.
                let overlaps = |m: Mapping| {
                    [geom, frag, code, heap, dst]
                        .iter()
                        .any(|b| b.reservation == m.reservation)
                        || depth.is_some_and(|d| d.mapping.reservation == m.reservation)
                        || mrt.is_some_and(|f| {
                            f.slots
                                .iter()
                                .flatten()
                                .any(|p| p.mapping.reservation == m.reservation)
                        })
                };
                if record
                    .textures()
                    .any(|t| overlaps(t.mapping) || t.separate_storage().is_some_and(overlaps))
                {
                    return Err(invalid("sampled texture pair aliases draw storage"));
                }
                let descriptors = raster::pair::descriptors(primary, other, texture_features)?;
                pair::validate(g, geom.gpu_va + (i * GEOMETRY_BYTES) as u64, &descriptors)
                    .map_err(io::Error::other)?;
                Some(descriptors)
            } else {
                None
            };
            for (unit, info) in record.textures().enumerate() {
                let m = info.mapping;
                if [a, b, c, d].contains(&m.bo())
                    || writes(m.bo())
                    || depth.is_some_and(|z| z.mapping.bo() == m.bo())
                {
                    return Err(invalid("invalid texture binding"));
                }
                let bo = space.insert(m).map_err(io::Error::other)?;
                let paired = info.plane().is_some_and(|p| p.depth_pair);
                let table = TextureTable::new(paired, program);
                if program.is_some_and(Program::restores_depth) != paired
                    || paired && depth.is_none()
                    || ptr(g, 520) as u32
                        != if views.is_some() {
                            0x20002
                        } else {
                            table.counts()
                        }
                {
                    return Err(invalid("missing texture and sampler counts"));
                }
                let (texture, sampler) = if views.is_some() {
                    (
                        geo(pair::TEXTURES as u64, 64),
                        geo(pair::SAMPLERS as u64, 64),
                    )
                } else {
                    (
                        Address::new(bo, table.texture, 32 * u64::from(table.textures)),
                        Address::new(bo, table.sampler, 32 * u64::from(table.samplers)),
                    )
                };
                let surface_count = usize::from(info.levels) * usize::from(info.layers());
                let level = Address::new(bo, table.surface, 16 * surface_count as u64);
                let one;
                let bytes = if let Some(tables) = &views {
                    &tables[unit]
                } else {
                    one = info.descriptor_with_features(texture_features)?;
                    &one
                };
                let source = if let Some(mapping) = info.separate_storage() {
                    let source = mapping.bo();
                    let separated =
                        disjoint_target && info.separated(dst, output_start..output_end)?;
                    if [a, b, c, d, bo].contains(&source)
                        || writes(source) && !separated
                        || depth.is_some_and(|z| z.mapping.bo() == source)
                    {
                        return Err(invalid("texture feedback or aliased output"));
                    }
                    space.insert(mapping).map_err(io::Error::other)?
                } else {
                    bo
                };
                let default_off = match info.source {
                    raster::TextureSource::Afbc(_) => sampled::AFBC_PIXELS as u64,
                    raster::TextureSource::UTiled(..) => sampled::UTILED_PIXELS as u64,
                    _ => sampled::PIXELS as u64,
                };
                let offset = info.plane().map_or(default_off, |p| u64::from(p.offset));
                if unit == 0 {
                    first.reference(tiler, texture, ptr(g, 352));
                    first.reference(tiler, sampler, ptr(g, 360));
                    second.indirect(arena, texture);
                    second.indirect(arena, sampler);
                }
                let pointer = if views.is_some() {
                    ptr(g, pair::TEXTURES + 32 * unit + 16)
                } else {
                    ptr(bytes, 16)
                };
                for chain in [&mut first, &mut second] {
                    chain.reference(texture, level, pointer);
                    if paired {
                        chain.reference(texture, level, ptr(bytes, 48));
                    }
                }
                // Both jobs use this immutable table. Check each mip once,
                // then retain its complete backing range in each graph.
                let mut base = offset;
                for surf in 0..surface_count {
                    if let Some(external) = info.external(surf) {
                        base = external.offset.into();
                    }
                    let at = table.surface as usize + 16 * surf;
                    let (va, size) = info.mip_span(surf, ptr(bytes, at), ptr(bytes, at + 8))?;
                    let pixels = Address::new(source, base, size);
                    first.reference(level, pixels, va);
                    second.reference(level, pixels, va);
                    base += size;
                }
            }
        } else if record.texture.is_some()
            || record.secondary.is_some()
            || ptr(g, 352) != 0
            || ptr(g, 360) != 0
            || ptr(g, 520) as u32 != 0
        {
            return Err(invalid("unexpected texture references"));
        }
        if let Some(ubuf_off) = record.ubuf_off
            && let Some(p) = program
        {
            let ubuf_bytes = (p.uniform_words() * 4).next_multiple_of(64) as u64;
            let ubuf_region = Address::new(a, ubuf_off, ubuf_bytes);
            first.indirect(vertex, ubuf_region);
            second.indirect(arena, ubuf_region);
        }
        first.reference(vertex, tiler, v.next);
        if i + 1 < records.len() {
            first.reference(tiler, geo(GEOMETRY_BYTES as u64, 192), t.next);
        } else if t.next != 0 {
            return Err(invalid("unterminated triangle chain"));
        }
        let buffers = native.map_or_else(|| geo(768, 32), |fetch| fetch.table(vertex));
        for (field, target) in [
            (112, vs_push),
            (120, geo(448, 64)),
            (128, buffers),
            (136, geo(input_table, 8 * attribute_count)),
            (144, table_range),
            (152, geo(840, 8 * outputs as u64)),
            (176, storage),
        ] {
            first.reference(vertex, target, ptr(g, field));
        }
        first.reference(geo(448, 64), shader(0), ptr(g, 448));
        let terminator = table + outputs * 16;
        if ptr(g, 840) != (94 << 22) || g[terminator..terminator + 16].iter().any(|&b| b != 0) {
            return Err(invalid("invalid position or varying buffer table"));
        }
        if let (Some(fetch), Some(arrays)) = (native, arrays) {
            fetch.bind(&mut first, vertex, tiler, arrays.input, g)?;
        } else if let Some(vertex_data) = vertex_data {
            if record.fetch.is_some() {
                first.reference(geo(768, 32), vertex_data, ptr(g, 768) & !63);
            } else {
                stream(
                    &mut first,
                    geo(768, 32),
                    vertex_data,
                    16 * attribute_count as u32,
                    descriptor(768),
                )?;
            }
        }
        stream(&mut first, table_range, positions, 16, descriptor(table))?;
        if size_output {
            // The VS writes this last varying even when the tiler is
            // consuming a fixed size or drawing a different primitive.
            let slot = streams + 1;
            if ptr(g, 840 + 8 * slot) != (199 << 22) | slot as u64 {
                return Err(invalid("invalid half-float point size output"));
            }
            let sizes = geo(triangle::POINT_SIZE as u64, 2 * n as u64);
            first
                .primitive_stream(table_range, sizes, n, 2, descriptor(table + 16 * slot))
                .map_err(io::Error::other)?;
            if record.programmable {
                first.reference(tiler, sizes, ptr(g, 256));
            }
        }
        // Indexed lists reject counters before checking the launch image.
        if native.is_none() {
            occlusion::attach(record, &mut space, &mut first, &mut second, tiler, arena)?;
        }
        if has_fs_data {
            first.reference(tiler, fs_push, ptr(g, 368));
        }
        for (field, target) in [
            (264, context),
            (336, positions),
            (376, draw),
            (416, geo(704, 32)),
            (432, storage),
        ] {
            first.reference(tiler, target, ptr(g, field));
        }
        // The tiler creates polygon lists in the heap. Their draw references
        // are GPU-generated and remain live for the fragment chain.
        for target in [draw, storage, positions, geo(704, 32)] {
            second.indirect(arena, target);
        }
        if has_fs_data {
            second.indirect(arena, fs_push);
        }
        if smooth {
            let attribute = geo(848, 8 * streams as u64);
            first.reference(tiler, table_range, ptr(g, 400));
            first.reference(tiler, attribute, ptr(g, 408));
            second.indirect(arena, table_range);
            second.indirect(arena, attribute);
            for index in 0..streams {
                let data = if let Some(arrays) = arrays {
                    arrays.varying(index)?
                } else {
                    geo((triangle::VARYING_DATA + 64 * index) as u64, bytes)
                };
                let offset = table + 16 * (index + 1);
                if ptr(g, 848 + 8 * index) != ((191 << 22) | (index + 1) as u64) {
                    return Err(invalid("invalid interpolation stream"));
                }
                for chain in [&mut first, &mut second] {
                    stream(chain, table_range, data, 16, descriptor(offset))?;
                }
            }
            stream(&mut second, table_range, positions, 16, descriptor(table))?;
        } else if ptr(g, 400) != 0 || ptr(g, 408) != 0 {
            return Err(invalid("unexpected fragment varying pointer"));
        }
        for chain in [&mut first, &mut second] {
            chain.reference(draw, shader(entry), ptr(g, 512));
            for (slot, call) in record.blends.into_iter().enumerate() {
                let Some(call) = call else {
                    continue;
                };
                if slot >= count {
                    return Err(invalid("blend program outside framebuffer"));
                }
                let next = program
                    .ok_or(invalid("missing fragment shader"))?
                    .blend_return(slot);
                let return_offset = if next == 0 {
                    None
                } else {
                    Some(
                        record
                            .code_offset
                            .checked_add(next as u64)
                            .ok_or(invalid("invalid blend return"))?,
                    )
                };
                chain
                    .blend_shader(
                        draw,
                        code,
                        shader(entry),
                        Address::new(c, call.offset.into(), call.bytes.into()),
                        return_offset,
                        ptr(g, 584 + 16 * slot),
                    )
                    .map_err(io::Error::other)?;
            }
        }
    }
    Ok((space, first, second))
}

struct Submitted<T = Fence> {
    geometry: Buffer,
    fragment: Buffer,
    finish: T,
}

// Both diagnostics and ordinary draws submit the same frozen graphs.
// The scheduler can add predecessors but cannot substitute BOs or flags.
struct DrawPair<'a> {
    device: &'a Device,
    vertex: g31_execution::CheckedChain<'a>,
    fragment: g31_execution::CheckedChain<'a>,
    pins: [&'a Buffer; 5],
}

impl DrawPair<'_> {
    fn vertex(&self, inputs: &[&Fence]) -> io::Result<Fence> {
        let [geometry, _, code, heap, _] = self.pins;
        self.device.submit(
            &self.vertex,
            &[geometry, code, heap],
            inputs,
            Stage::VertexTiler,
        )
    }

    fn fragment(&self, inputs: &[&Fence]) -> io::Result<Fence> {
        self.device
            .submit(&self.fragment, &self.pins, inputs, Stage::Fragment)
    }
}

/// One private, immutable copy of the fixed vertex and fragment shaders.
/// Its BO is pinned by both physical chains of every consuming draw.
pub struct TriangleCode(Buffer);

impl TriangleCode {
    pub fn generation(&self) -> u64 {
        self.0.generation()
    }
    pub fn reservation(&self) -> u64 {
        self.0.reservation_id()
    }
    pub fn bytes(&self) -> u64 {
        self.0.size()
    }
    pub fn draw(
        &self,
        device: &Device,
        draw: Triangle,
        dst: &Buffer,
        inputs: &[&Fence],
    ) -> io::Result<Fence> {
        device
            .submit_triangle(None, Some(self), draw, dst, inputs)
            .map(|s| s.finish)
    }
}

impl Device {
    pub fn triangle_code(&self) -> io::Result<TriangleCode> {
        let code = self.allocate(GRAPHICS_CODE_BYTES as u32, MemoryKind::Code)?;
        code.write(0, &g31_bifrost::isa::flat_shaders())?;
        Ok(TriangleCode(code))
    }

    fn submit_triangle(
        &self,
        linked: Option<(&Program, &[f32])>,
        retained: Option<&TriangleCode>,
        draw: Triangle,
        dst: &Buffer,
        inputs: &[&Fence],
    ) -> io::Result<Submitted> {
        self.with_triangle(linked, retained, draw, dst, |pair| {
            let produced = pair.vertex(inputs)?;
            pair.fragment(&[&produced])
        })
    }

    fn with_triangle<T>(
        &self,
        linked: Option<(&Program, &[f32])>,
        retained: Option<&TriangleCode>,
        draw: Triangle,
        dst: &Buffer,
        run: impl FnOnce(DrawPair<'_>) -> io::Result<T>,
    ) -> io::Result<Submitted<T>> {
        if retained.is_some_and(|code| linked.is_some() || code.0.file_id() != self.id()) {
            return Err(invalid("foreign or incompatible fixed shader allocation"));
        }
        if let Some((program, _)) = linked {
            interface::validate(program)?;
        }
        if linked.is_some_and(|(program, _)| {
            program.position_components() != 2
                || program.color_attribute().is_some()
                || program.uv_attribute().is_some()
                || program.sampler().is_some()
        }) {
            return Err(invalid(
                "additional vertex inputs and samplers require a raster draw binding",
            ));
        }
        let output_bytes = u64::from(draw.stride) * u64::from(draw.size[1]);
        if dst.is_heap() || dst.file_id() != self.id() || dst.size() < output_bytes {
            return Err(invalid("invalid triangle destination"));
        }
        // This pass takes no write lease.
        dst.invalidate_crc();
        let geometry = self.allocate(GEOMETRY_BYTES as u32, MemoryKind::Data)?;
        let fragment = self.allocate(CLEAR_BYTES as u32, MemoryKind::Data)?;
        let code_bytes = linked.map_or(GRAPHICS_CODE_BYTES, |(p, _)| p.code().len());
        let code = match retained {
            Some(program) => program.0.clone(),
            None => self.allocate(
                code_bytes
                    .try_into()
                    .map_err(|_| invalid("program too long"))?,
                MemoryKind::Code,
            )?,
        };
        let heap = self.allocate(HEAP_BYTES, MemoryKind::TilerHeap)?;
        let addresses = Addresses {
            geometry: geometry.gpu_va(),
            fragment: fragment.gpu_va(),
            code: code.gpu_va(),
            heap: heap.gpu_va(),
            target: dst.gpu_va(),
        };
        let fixed;
        let mut image = if let Some((program, values)) = linked {
            let vs = program
                .push(ShaderStage::Vertex, draw.size, values)
                .map_err(io::Error::other)?;
            let fs = program
                .push(ShaderStage::Fragment, draw.size, values)
                .map_err(io::Error::other)?;
            draw.encode_linked(
                addresses,
                self.info().tiler_features,
                triangle::Stages {
                    code: program.code(),
                    fragment_entry: program.fragment_entry(),
                    vertex_push: &vs,
                    fragment_push: &fs,
                    varying: program.varying().is_some(),
                },
            )
            .map_err(io::Error::other)?
        } else {
            let packet = draw
                .encode(addresses, self.info().tiler_features)
                .map_err(io::Error::other)?;
            fixed = packet.code;
            triangle::Jobs {
                geometry: packet.geometry,
                fragment: packet.fragment,
                code: fixed.as_slice(),
            }
        };
        if let Some((p, _)) = linked {
            if p.clip_distance_mask() != 0 {
                image
                    .bind_clip_streams(addresses.geometry, p.interpolator_count())
                    .map_err(io::Error::other)?;
            } else if p.may_discard() {
                image.apply_discard();
            }
        }
        if linked.is_some_and(|(p, _)| p.writes_point_size()) {
            image
                .bind_point_size(addresses.geometry)
                .map_err(io::Error::other)?;
        }
        let mappings = [&geometry, &fragment, &code, &heap, dst].map(Buffer::mapping);
        let (space, first, second) = graph(mappings, &image, output_bytes, linked.map(|x| x.0))?;
        let vt = space.check(&first).map_err(io::Error::other)?;
        let fs = space.check(&second).map_err(io::Error::other)?;
        geometry.write(0, &image.geometry)?;
        fragment.write(0, &image.fragment)?;
        if retained.is_none() {
            code.write(0, image.code)?;
        } else if image.code != g31_bifrost::isa::flat_shaders() {
            return Err(invalid("fixed shader encoding changed"));
        }
        let finish = run(DrawPair {
            device: self,
            vertex: vt,
            fragment: fs,
            pins: [&geometry, &fragment, &code, &heap, dst],
        })?;
        Ok(Submitted {
            geometry,
            fragment,
            finish,
        })
    }

    /// Clear a linear RGBA8 image and draw one opaque triangle, retaining
    /// the graphics resources in each submission until actual retirement.
    pub fn draw_triangle(
        &self,
        draw: Triangle,
        dst: &Buffer,
        inputs: &[&Fence],
    ) -> io::Result<Fence> {
        self.submit_triangle(None, None, draw, dst, inputs)
            .map(|s| s.finish)
    }

    /// Execute a linked vec2-position pipeline. Uniform words follow
    /// Program::uniforms(). The linked FS replaces the fixed draw color.
    pub fn draw_program(
        &self,
        program: &Program,
        uniforms: &[f32],
        draw: Triangle,
        dst: &Buffer,
        inputs: &[&Fence],
    ) -> io::Result<Fence> {
        if program.fragment_config().tls_per_thread != 0 {
            return self.draw_program_batch(
                &[batch::BatchDraw {
                    program,
                    uniforms,
                    triangle: draw,
                }],
                dst,
                inputs,
            );
        }
        self.submit_triangle(Some((program, uniforms)), None, draw, dst, inputs)
            .map(|s| s.finish)
    }

    /// Verify the transformed vertices in addition to all pixels and the
    /// three JM headers. Return the number of covered pixel centers.
    pub fn probe_triangle(&self, timeout: Duration) -> io::Result<u32> {
        self.probe_draw(timeout, None)
    }

    /// Compile a real GLSL ES pair and verify the interpolated gradient.
    pub fn probe_program(&self, timeout: Duration) -> io::Result<u32> {
        let program = gradient()?;
        self.probe_draw(timeout, Some((&program, &[1.0; 6])))
    }

    fn probe_draw(
        &self,
        timeout: Duration,
        program: Option<(&Program, &[f32])>,
    ) -> io::Result<u32> {
        let dst = self.allocate(64 * 64 * 4 + 64, MemoryKind::Data)?;
        let mut pixels = [0x39; 64 * 64 * 4 + 64];
        dst.write(0, &pixels)?;
        let submitted = self.submit_triangle(program, None, INPUT, &dst, &[])?;
        submitted.finish.wait(timeout)?;
        probe::completed(&submitted.geometry)?;
        probe::completed(&submitted.fragment)?;
        let mut header = [0; 32];
        submitted.geometry.read(TILER_JOB as u64, &mut header)?;
        if JobHeader::decode(&header)
            .map_err(io::Error::other)?
            .exception_status
            != 1
        {
            return Err(invalid("G31 tiler job did not complete"));
        }
        let mut positions = [0; 48];
        submitted.geometry.read(POSITIONS as u64, &mut positions)?;
        for (vertex, coord) in [[8f32, 8.], [56., 8.], [8., 40.]].into_iter().enumerate() {
            for (index, expected) in [coord[0], coord[1], 0.5, 1.0].into_iter().enumerate() {
                let offset = vertex * 16 + index * 4;
                if positions[offset..offset + 4] != expected.to_le_bytes() {
                    return Err(io::Error::other(format!(
                        "G31 transformed vertex {vertex} component {index} mismatch"
                    )));
                }
            }
        }
        if program.is_some() {
            let mut vary = [0u8; 48];
            submitted
                .geometry
                .read(triangle::VARYING_DATA as u64, &mut vary)?;
            for (i, [x, y]) in INPUT.points.iter().copied().enumerate() {
                for (j, v) in [x * 0.5 + 0.5, y * 0.5 + 0.5, 0.25, 1.0]
                    .into_iter()
                    .enumerate()
                {
                    let at = 16 * i + 4 * j;
                    if vary[at..at + 4] != v.to_le_bytes() {
                        return Err(invalid("G31 vertex varying mismatch"));
                    }
                }
            }
        }
        dst.read(0, &mut pixels)?;
        if pixels[64 * 64 * 4..] != [0x39; 64] {
            return Err(invalid("G31 triangle output overrun"));
        }
        check_pixels(&pixels[..64 * 64 * 4], program.is_some())
    }
}

fn gradient() -> io::Result<Program> {
    let vs = compile_shader(
        ShaderStage::Vertex,
        include_str!("../../compiler/tests/shaders/gradient.vert"),
    )
    .map_err(io::Error::other)?;
    let fs = compile_shader(
        ShaderStage::Fragment,
        include_str!("../../compiler/tests/shaders/gradient.frag"),
    )
    .map_err(io::Error::other)?;
    link(&vs, &fs).map_err(io::Error::other)
}

fn check_pixels(bytes: &[u8], smooth: bool) -> io::Result<u32> {
    if bytes.len() != 64 * 64 * 4 {
        return Err(invalid("wrong triangle image size"));
    }
    let mut count = 0;
    for (i, actual) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let x = i % 64;
        let y = i / 64;
        // Half-integer centers. The diagonal 2x + 3y = 136 cannot
        // contain a center, so the result is independent of edge tie rules.
        let inside = x >= 8 && y >= 8 && 2 * (2 * x + 1) + 3 * (2 * y + 1) < 272;
        let expected = if inside {
            count += 1;
            if smooth {
                let unorm = |i: usize| (((i * 2 + 1) * 255 + 64) / 128) as u8;
                [64, unorm(y), unorm(x), 255]
            } else {
                INPUT.color
            }
        } else {
            INPUT.clear
        };
        if *actual != expected {
            return Err(io::Error::other(format!(
                "G31 triangle ({x},{y}) got {actual:?}, expected {expected:?}"
            )));
        }
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    const BASE: Addresses = Addresses {
        geometry: 0x02000000,
        fragment: 0x03000000,
        code: 0x04000000,
        heap: 0x05000000,
        target: 0x06000000,
    };
    fn map() -> [Mapping; 5] {
        let va = [
            BASE.geometry,
            BASE.fragment,
            BASE.code,
            BASE.heap,
            BASE.target,
        ];
        let sizes = [4096, 4096, 4096, 2 << 20, 64 * 64 * 4];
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
    fn verify_every_prepared_reference_in_each_slot() {
        let image = INPUT.encode(BASE, 0x809).unwrap();
        let (space, a, b) = graph(map(), &image, 64 * 64 * 4, None).unwrap();
        assert_eq!(space.check(&a).unwrap().handles(), &[1, 3, 4]);
        assert_eq!(space.check(&b).unwrap().handles(), &[1, 2, 3, 4, 5]);
        let accepts = |image: &triangle::Jobs| {
            graph(map(), image, 64 * 64 * 4, None)
                .is_ok_and(|(s, x, y)| s.check(&x).is_ok() && s.check(&y).is_ok())
        };
        for field in [
            24, 112, 120, 128, 136, 144, 152, 176, 264, 336, 368, 376, 416, 432, 448, 512, 768,
            800, 1112, 1288, 1296, 1304,
        ] {
            let mut wrong = INPUT.encode(BASE, 0x809).unwrap();
            wrong.geometry[field] ^= 64;
            assert!(!accepts(&wrong), "geometry {field}");
        }
        for field in [40, 80, 120, 224] {
            let mut wrong = INPUT.encode(BASE, 0x809).unwrap();
            wrong.fragment[field] ^= 64;
            assert!(!accepts(&wrong), "fragment {field}");
        }
    }

    #[test]
    fn linked_graph_binds_both_push_arrays_and_interpolated_storage() {
        let p = gradient().unwrap();
        let vs = p.push(ShaderStage::Vertex, [64, 64], &[1.0; 6]).unwrap();
        let fs = p.push(ShaderStage::Fragment, [64, 64], &[1.0; 6]).unwrap();
        let pack = || {
            INPUT
                .encode_linked(
                    BASE,
                    0x809,
                    triangle::Stages {
                        code: p.code(),
                        fragment_entry: p.fragment_entry(),
                        vertex_push: &vs,
                        fragment_push: &fs,
                        varying: true,
                    },
                )
                .unwrap()
        };
        let image = pack();
        let (s, a, b) = graph(map(), &image, 64 * 64 * 4, Some(&p)).unwrap();
        assert_eq!(s.check(&a).unwrap().handles(), &[1, 3, 4]);
        assert_eq!(s.check(&b).unwrap().handles(), &[1, 2, 3, 4, 5]);
        let g = &image.geometry;
        assert_eq!(ptr(g, 112), BASE.geometry + 1344);
        assert_eq!(ptr(g, 368), BASE.geometry + 1600);
        assert_eq!(ptr(g, 144), BASE.geometry + 1856);
        assert_eq!(ptr(g, 400), ptr(g, 144));
        assert_eq!(ptr(g, 408), BASE.geometry + 848);
        assert_eq!(ptr(g, 1872), BASE.geometry + 1921);
        assert_eq!(ptr(g, 512), BASE.code + p.fragment_entry() as u64);
        assert_eq!(ptr(g, 496) >> 15, vs.len() as u64 / 2);
        assert_eq!(ptr(g, 560) >> 15, fs.len() as u64 / 2);
        assert!(!p.may_discard());
        let mut stale = pack();
        stale.apply_discard();
        assert!(graph(map(), &stale, 64 * 64 * 4, Some(&p)).is_err());
        for offset in [112, 144, 368, 400, 408, 512, 1856, 1872] {
            let mut bad = pack();
            bad.geometry[offset] ^= 64;
            let accepted = graph(map(), &bad, 64 * 64 * 4, Some(&p))
                .is_ok_and(|(s, a, b)| s.check(&a).is_ok() && s.check(&b).is_ok());
            assert!(!accepted, "geometry pointer {offset}");
        }
    }

    #[test]
    fn interpolated_oracle_rejects_flat_fill_and_channel_swap() {
        let mut image = [INPUT.clear; 4096];
        for y in 8usize..40 {
            for x in 8usize..56 {
                let uv = |i: usize| (i as f32 + 0.5) / 64.0;
                if (uv(x) - 0.125) / 0.75 + (uv(y) - 0.125) / 0.5 < 1.0 {
                    image[y * 64 + x] = [
                        64,
                        (uv(y) * 255.).round() as u8,
                        (uv(x) * 255.).round() as u8,
                        255,
                    ];
                }
            }
        }
        assert_eq!(check_pixels(image.as_flattened(), true).unwrap(), 768);
        assert!(check_pixels(image.as_flattened(), false).is_err());
        image[9 * 64 + 10].swap(1, 2);
        assert!(check_pixels(image.as_flattened(), true).is_err());
    }

    #[test]
    fn independent_area_reference_and_negative_controls() {
        let mut image = [INPUT.clear; 4096];
        assert!(check_pixels(image.as_flattened(), false).is_err());
        for y in 8..40 {
            for x in 8..56 {
                let w = (x as f32 - 7.5) / 48.0 + (y as f32 - 7.5) / 32.0;
                if w < 1.0 {
                    image[y * 64 + x] = INPUT.color;
                }
            }
        }
        assert_eq!(check_pixels(image.as_flattened(), false).unwrap(), 768);
        image[8 * 64 + 8] = INPUT.clear;
        assert!(check_pixels(image.as_flattened(), false).is_err());
    }
}
