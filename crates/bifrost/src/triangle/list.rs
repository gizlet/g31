//! A bounded, non-indexed, single-instance JM triangle list.
//!
//! Input layouts match the original per-triangle descriptor tables.
//! The caller must also prove the linked shader uses neither IDs nor
//! primitive expansion, and validate BO roles against the submission graph.
use super::{
    CLIP_BUFFERS, EXTENDED_INPUT, EXTENDED_VERTICES, FOUR_VERTICES, FS, FS_PUSH, GEOMETRY_BYTES,
    INPUT, INPUT_BUFFER, OUTPUT, OUTPUT_BUFFER, POSITIONS, TILER_JOB, VARYING_BUFFERS,
    VARYING_DATA, VERTICES, VS, VS_PUSH, double, end, vec4, word,
};
use crate::{
    Error, JobHeader, JobType,
    raster::{Primitive, RasterState},
};

/// Bound per-list storage to one ordinary batch. v7 invocation counts,
/// primitive counts and 1D buffer lengths are all 32-bit fields.
pub const MAX_TRIANGLES: usize = 1024;
pub const MAX_VERTICES: usize = 3 * MAX_TRIANGLES;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vertex {
    pub position: [f32; 4],
    pub uv: [f32; 2],
    pub color: [f32; 4],
}

/// One arena for an immutable input array followed by non-overlapping
/// writable position and smooth varying arrays. Sizes in descriptors
/// exclude all inter-array padding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    vertices: usize,
    inputs: Inputs,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Inputs {
    Xy,
    XyUv,
    Xyz,
    XyzUv,
    PositionUvColor,
    Four,
    General { attrs: u8, streams: u8 },
}

type Record = [u8; GEOMETRY_BYTES];

fn get(b: &Record, at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
fn ptr(b: &Record, at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

impl Layout {
    /// One smooth stream uses packed XYUV. Two streams use three
    /// interleaved vec4s with UV expanded to (u,v,0,1).
    pub fn new(vertices: usize, streams: usize) -> Result<Self, Error> {
        let inputs = match streams {
            1 => Inputs::XyUv,
            2 => Inputs::PositionUvColor,
            _ => return Err(Error::InvalidTarget),
        };
        Self::with_inputs(vertices, inputs)
    }

    /// A position with optional UV and one smooth output. XY shares a
    /// descriptor with UV. XYZ uses a second descriptor when UV is present.
    pub fn position(vertices: usize, components: u8, uv: bool) -> Result<Self, Error> {
        let inputs = match (components, uv) {
            (2, false) => Inputs::Xy,
            (2, true) => Inputs::XyUv,
            (3, false) => Inputs::Xyz,
            (3, true) => Inputs::XyzUv,
            _ => return Err(Error::InvalidTarget),
        };
        Self::with_inputs(vertices, inputs)
    }

    /// Four F32 vec4 slots, with XYZ1 in the first two, and one smooth
    /// output. Bind only after `bind_four_inputs` has built the template.
    pub fn four_attributes(vertices: usize) -> Result<Self, Error> {
        Self::with_inputs(vertices, Inputs::Four)
    }

    /// General `1..=8` vec4 attribute slots and `0..=6` smooth varying streams.
    pub fn general(vertices: usize, attrs: u8, streams: u8) -> Result<Self, Error> {
        if !(1..=8).contains(&attrs) || streams > 6 {
            return Err(Error::InvalidTarget);
        }
        Self::with_inputs(vertices, Inputs::General { attrs, streams })
    }

    /// Construct a packed list layout for non-triangle primitives (`verts_per_prim`
    /// is 1 for points, 2 for lines, or 3 for triangles).
    pub fn with_primitive(
        vertices: usize,
        inputs: Inputs,
        verts_per_prim: usize,
    ) -> Result<Self, Error> {
        if !matches!(verts_per_prim, 1..=3)
            || vertices < verts_per_prim
            || vertices > MAX_VERTICES
            || !vertices.is_multiple_of(verts_per_prim)
        {
            return Err(Error::InvalidExtent);
        }
        Ok(Self { vertices, inputs })
    }

    fn with_inputs(vertices: usize, inputs: Inputs) -> Result<Self, Error> {
        Self::with_primitive(vertices, inputs, 3)
    }

    pub fn vertices(self) -> usize {
        self.vertices
    }
    pub fn streams(self) -> usize {
        match self.inputs {
            Inputs::PositionUvColor => 2,
            Inputs::General { streams, .. } => usize::from(streams),
            _ => 1,
        }
    }
    pub fn stride(self) -> usize {
        match self.inputs {
            Inputs::Xy | Inputs::XyUv | Inputs::Xyz => 16,
            Inputs::XyzUv => 32,
            Inputs::PositionUvColor => 48,
            Inputs::Four => 64,
            Inputs::General { attrs, .. } => usize::from(attrs) * 16,
        }
    }

    fn input_offset(self) -> usize {
        match self.inputs {
            Inputs::Xy | Inputs::XyUv => VERTICES,
            Inputs::Xyz | Inputs::XyzUv | Inputs::PositionUvColor => EXTENDED_VERTICES,
            Inputs::Four => FOUR_VERTICES,
            Inputs::General { attrs: 4, .. } => FOUR_VERTICES,
            Inputs::General { .. } => EXTENDED_VERTICES,
        }
    }
    fn varying_table(self) -> usize {
        match self.streams() {
            0 => OUTPUT_BUFFER,
            1 | 2 => VARYING_BUFFERS,
            _ => CLIP_BUFFERS,
        }
    }
    fn span(self) -> usize {
        (self.vertices * 16).next_multiple_of(64)
    }
    pub fn position_offset(self) -> usize {
        (self.vertices * self.stride()).next_multiple_of(64)
    }
    pub fn varying_offset(self, index: usize) -> Option<usize> {
        (index < self.streams()).then(|| self.position_offset() + (index + 1) * self.span())
    }
    pub fn input_bytes(self) -> usize {
        self.vertices * self.stride()
    }
    pub fn bytes(self) -> usize {
        self.position_offset() + (self.streams() + 1) * self.span()
    }

    fn triangle_offset(self, out: &[u8], index: usize) -> Result<usize, Error> {
        if out.len() < self.bytes() {
            return Err(Error::Truncated);
        }
        if index >= self.vertices / 3 {
            return Err(Error::InvalidExtent);
        }
        Ok(index * 3 * self.stride())
    }

    fn input_prim_offset(self, out: &[u8], index: usize, vpp: usize) -> Result<usize, Error> {
        if out.len() < self.input_bytes() {
            return Err(Error::Truncated);
        }
        if !matches!(vpp, 1..=3) || index >= self.vertices / vpp {
            return Err(Error::InvalidExtent);
        }
        Ok(index * vpp * self.stride())
    }

    /// Fast primitive writer (1, 2, or 3 vertices) for validated GL arrays.
    pub fn write_prim_fast(
        self,
        out: &mut [u8],
        index: usize,
        vpp: usize,
        vertices: [Vertex; 3],
    ) -> Result<(), Error> {
        let first = self.input_prim_offset(out, index, vpp)?;
        for (i, v) in vertices.into_iter().take(vpp).enumerate() {
            let at = first + i * self.stride();
            let [x, y, z, _] = v.position;
            let [u, t] = v.uv;
            match self.inputs {
                Inputs::Xy => vec4(out, at, [x, y, 0.5, 1.]),
                Inputs::XyUv => vec4(out, at, [x, y, u, t]),
                Inputs::Xyz | Inputs::XyzUv => {
                    vec4(out, at, [x, y, z, 1.]);
                    if self.inputs == Inputs::XyzUv {
                        vec4(out, at + 16, [u, t, 0., 1.]);
                    }
                }
                Inputs::PositionUvColor => {
                    vec4(out, at, v.position);
                    vec4(out, at + 16, [u, t, 0., 1.]);
                    vec4(out, at + 32, v.color);
                }
                Inputs::Four | Inputs::General { .. } => return Err(Error::InvalidTarget),
            }
        }
        Ok(())
    }

    /// Fast triangle writer for already finiteness-validated GL arrays.
    pub fn write_triangle_fast(
        self,
        out: &mut [u8],
        index: usize,
        vertices: [Vertex; 3],
    ) -> Result<(), Error> {
        self.write_prim_fast(out, index, 3, vertices)
    }

    /// The slice begins at the arena, never at the containing BO's base.
    /// Validate the entire triangle before modifying any vertex.
    pub fn write_triangle(
        self,
        out: &mut [u8],
        index: usize,
        vertices: [Vertex; 3],
    ) -> Result<(), Error> {
        let first = self.triangle_offset(out, index)?;
        if matches!(self.inputs, Inputs::Four | Inputs::General { .. })
            || vertices.iter().any(|v| {
                v.position
                    .iter()
                    .chain(&v.uv)
                    .chain(&v.color)
                    .any(|n| !n.is_finite())
            })
        {
            return Err(Error::InvalidTarget);
        }
        for (i, v) in vertices.into_iter().enumerate() {
            let at = first + i * self.stride();
            let [x, y, z, _] = v.position;
            let [u, t] = v.uv;
            // Preserve the original single-triangle defaults for unused
            // lanes, including the Z of a position-only XY input.
            match self.inputs {
                Inputs::Xy => vec4(out, at, [x, y, 0.5, 1.]),
                Inputs::XyUv => vec4(out, at, [x, y, u, t]),
                Inputs::Xyz | Inputs::XyzUv => {
                    vec4(out, at, [x, y, z, 1.]);
                    if self.inputs == Inputs::XyzUv {
                        vec4(out, at + 16, [u, t, 0., 1.]);
                    }
                }
                Inputs::PositionUvColor => {
                    vec4(out, at, v.position);
                    vec4(out, at + 16, [u, t, 0., 1.]);
                    vec4(out, at + 32, v.color);
                }
                Inputs::Four | Inputs::General { .. } => unreachable!(),
            }
        }
        Ok(())
    }

    /// Each vertex contains position XYZ1, another XYZ1 and two vec4s.
    /// The caller assembles indices and attribute divisors before packing.
    pub fn write_four_triangle(
        self,
        out: &mut [u8],
        index: usize,
        vertices: [[[f32; 4]; 4]; 3],
    ) -> Result<(), Error> {
        let first = self.triangle_offset(out, index)?;
        if self.inputs != Inputs::Four
            || vertices.iter().any(|v| v[0][3] != 1. || v[1][3] != 1.)
            || vertices.iter().flatten().flatten().any(|v| !v.is_finite())
        {
            return Err(Error::InvalidTarget);
        }
        for (i, vertex) in vertices.into_iter().enumerate() {
            for (slot, value) in vertex.into_iter().enumerate() {
                vec4(out, first + i * 64 + slot * 16, value);
            }
        }
        Ok(())
    }

    /// Fast four-attribute primitive writer (1, 2, or 3 vertices).
    pub fn write_four_prim_fast(
        self,
        out: &mut [u8],
        index: usize,
        vpp: usize,
        vertices: [[[f32; 4]; 4]; 3],
    ) -> Result<(), Error> {
        let first = self.input_prim_offset(out, index, vpp)?;
        if self.inputs != Inputs::Four
            || vertices
                .iter()
                .take(vpp)
                .any(|v| v[0][3] != 1. || v[1][3] != 1.)
        {
            return Err(Error::InvalidTarget);
        }
        for (i, vertex) in vertices.into_iter().take(vpp).enumerate() {
            for (slot, value) in vertex.into_iter().enumerate() {
                vec4(out, first + i * 64 + slot * 16, value);
            }
        }
        Ok(())
    }

    /// Fast four-attribute triangle writer into a tight input-only staging slice.
    pub fn write_four_triangle_fast(
        self,
        out: &mut [u8],
        index: usize,
        vertices: [[[f32; 4]; 4]; 3],
    ) -> Result<(), Error> {
        self.write_four_prim_fast(out, index, 3, vertices)
    }

    /// Write one triangle of `1..=4` vec4 attributes for `Layout::general`.
    pub fn write_general_triangle(
        self,
        out: &mut [u8],
        index: usize,
        attrs: &[[[f32; 4]; 3]],
    ) -> Result<(), Error> {
        let first = self.triangle_offset(out, index)?;
        let Inputs::General { attrs: count, .. } = self.inputs else {
            return Err(Error::InvalidTarget);
        };
        if attrs.len() != usize::from(count)
            || attrs
                .iter()
                .any(|rows| rows.iter().flatten().any(|v| !v.is_finite()))
        {
            return Err(Error::InvalidTarget);
        }
        let stride = self.stride();
        for v in 0..3 {
            let at = first + v * stride;
            for (slot, rows) in attrs.iter().enumerate() {
                vec4(out, at + slot * 16, rows[v]);
            }
        }
        Ok(())
    }

    /// Fast general primitive writer (1, 2, or 3 vertices).
    pub fn write_general_prim_fast(
        self,
        out: &mut [u8],
        index: usize,
        vpp: usize,
        attrs: &[[[f32; 4]; 3]],
    ) -> Result<(), Error> {
        let first = self.input_prim_offset(out, index, vpp)?;
        let Inputs::General { attrs: count, .. } = self.inputs else {
            return Err(Error::InvalidTarget);
        };
        if attrs.len() != usize::from(count) {
            return Err(Error::InvalidTarget);
        }
        let stride = self.stride();
        for v in 0..vpp {
            let at = first + v * stride;
            for (slot, rows) in attrs.iter().enumerate() {
                vec4(out, at + slot * 16, rows[v]);
            }
        }
        Ok(())
    }

    /// Fast general triangle writer for already finiteness-validated GL arrays
    /// into a tight input-only staging slice.
    pub fn write_general_triangle_fast(
        self,
        out: &mut [u8],
        index: usize,
        attrs: &[[[f32; 4]; 3]],
    ) -> Result<(), Error> {
        self.write_general_prim_fast(out, index, 3, attrs)
    }
    fn bounds(self, geometry: u64, arena: u64, len: usize) -> Result<(), Error> {
        if len < self.bytes() {
            return Err(Error::Truncated);
        }
        let stop = end(geometry, GEOMETRY_BYTES as u64, 64)?;
        let limit = end(arena, len as u64, 64)?;
        if geometry < limit && arena < stop {
            return Err(Error::Overlap);
        }
        Ok(())
    }

    // Mesa pan_jm.c jm_launch_draw (PAN_ARCH <= 7, one instance):
    // invocations = N-1, only workgroups_z_shift=32, split=min efficient.
    // v7.xml: Primitive.index_count has a separate minus(1) modifier.
    // No instance padding, stride-based divisor, or indexed-vertex job.
    pub(super) fn check_template(
        self,
        b: &Record,
        gpu: u64,
        arena: u64,
        extent: usize,
    ) -> Result<(), Error> {
        let vs = JobHeader::decode(b)?;
        let tiler = JobHeader::decode(&b[TILER_JOB..])?;
        if vs.kind != JobType::Vertex
            || tiler.kind != JobType::Tiler
            || vs.barrier
            || tiler.barrier
            || b[..16] != [0; 16]
            || b[TILER_JOB..TILER_JOB + 16] != [0; 16]
            || vs.next != gpu + TILER_JOB as u64
            || get(b, 32) != 2
            || get(b, 224) != 2
            || get(b, 244) != 2
            || get(b, 36) != 0x2800_0000
            || get(b, 228) != 0x2800_0000
            || get(b, 40) != 5 << 26
            || get(b, 64) != 3
            || ptr(b, 68) != 0
            // None of the supported vertex shaders binds sampler tables.
            || ptr(b, 96) != 0
            || ptr(b, 104) != 0
            || get(b, VS + 8) != 0
            || get(b, 232) & !(1 << 15) != 8 | (3 << 16) | (6 << 26)
            || ptr(b, 236) != 0
            || ptr(b, 248) != 0
            || ptr(b, 256) != u64::from(1f32.to_bits())
            || ptr(b, 324) != 0
            || crate::occlusion::check_fields(b).is_err()
        {
            return Err(Error::InvalidJob);
        }
        // chain_draws keeps complete geometry records contiguous and
        // reuses only the first context. A foreign link could otherwise
        // turn the VS destination into a job or a tiler descriptor.
        let stride = GEOMETRY_BYTES as u64;
        let prior = vs.index - 1;
        if !prior.is_multiple_of(2)
            || vs.dependencies != [0, 0]
            || vs.index.checked_add(1) != Some(tiler.index)
            || tiler.dependencies != [vs.index, prior]
            || (tiler.next != 0 && tiler.next != gpu + stride)
        {
            return Err(Error::InvalidJob);
        }
        let first = gpu
            .checked_sub(stride * u64::from(prior / 2))
            .ok_or(Error::InvalidAddress)?;
        let last = gpu + stride + u64::from(tiler.next != 0) * stride;
        end(first, last - first, 64)?;
        if ptr(b, TILER_JOB + 72) != first + super::CONTEXT as u64 {
            return Err(Error::InvalidTiler);
        }
        // Full BO sizes and all other records belong to the submission
        // graph. Here we can additionally exclude the ranges implied by
        // this header, the two entry points and the first report slot.
        let limit = end(arena, extent as u64, 64)?;
        let overlaps = |lo: u64, hi: u64| arena < hi && lo < limit;
        let code = ptr(b, VS);
        let frag = ptr(b, FS);
        if end(code, 128, 16)? > frag {
            return Err(Error::InvalidAddress);
        }
        let counter = ptr(b, TILER_JOB + 128 + 26 * 4);
        if overlaps(first, last)
            || overlaps(code, end(frag, 128, 16)?)
            || counter != 0 && overlaps(counter, end(counter, 8, 8)?)
        {
            return Err(Error::Overlap);
        }
        let attrs = self.stride() / 16;
        let ext = self.input_offset() != VERTICES;
        let table = if ext { EXTENDED_INPUT } else { INPUT };
        let vtable = self.varying_table();
        if get(b, VS + 12) != ((self.streams() as u32 + 1) << 16) | attrs as u32
            || get(b, FS + 12) != (self.streams() as u32) << 16
            || ptr(b, 112) != gpu + VS_PUSH as u64
            || ptr(b, 120) != gpu + VS as u64
            || ptr(b, 376) != gpu + FS as u64
            || (ptr(b, 368) != 0 && ptr(b, 368) != gpu + FS_PUSH as u64)
            || ptr(b, 128) != gpu + INPUT_BUFFER as u64
            || ptr(b, 136) != gpu + table as u64
            || ptr(b, 144) != gpu + vtable as u64
            || (self.streams() != 0 && ptr(b, 400) != ptr(b, 144))
            || ptr(b, 152) != gpu + OUTPUT as u64
            || (self.streams() != 0 && ptr(b, 408) != gpu + (OUTPUT + 8) as u64)
            || ptr(b, 336) != gpu + POSITIONS as u64
        {
            return Err(Error::InvalidAddress);
        }
        let input = self.input_offset();
        if ptr(b, INPUT_BUFFER) != (gpu + input as u64) | 1
            || get(b, INPUT_BUFFER + 8) != self.stride() as u32
            || get(b, INPUT_BUFFER + 12) != (self.stride() * 3) as u32
            || b[INPUT_BUFFER + 16..INPUT_BUFFER + 32] != [0; 16]
        {
            return Err(Error::InvalidStride);
        }
        for i in 0..attrs {
            let fmt = (191 << 22) | if ext { 1 << 9 } else { 0 };
            if get(b, table + 8 * i) != fmt || get(b, table + 8 * i + 4) != (16 * i) as u32 {
                return Err(Error::InvalidStride);
            }
        }
        for slot in 0..=self.streams() {
            let desc = vtable + slot * 16;
            let (at, format) = if slot == 0 {
                (POSITIONS, 94)
            } else {
                (VARYING_DATA + (slot - 1) * 64, 191)
            };
            if ptr(b, OUTPUT + slot * 8) != (format << 22) | slot as u64
                || ptr(b, desc) != (gpu + at as u64) | 1
                || get(b, desc + 8) != 16
                || get(b, desc + 12) != 48
            {
                return Err(Error::InvalidStride);
            }
        }
        let terminator = vtable + (self.streams() + 1) * 16;
        if b[terminator..terminator + 16] != [0; 16] {
            return Err(Error::InvalidStride);
        }
        Ok(())
    }

    fn relocate(self, b: &mut Record, gpu: u64, arena: Option<u64>) {
        let n = if arena.is_some() {
            self.vertices as u32
        } else {
            3
        };
        for at in [32, 224, 244] {
            word(b, at, n - 1);
        }
        let original = self.input_offset();
        double(b, INPUT_BUFFER, arena.unwrap_or(gpu + original as u64) | 1);
        word(b, INPUT_BUFFER + 8, self.stride() as u32);
        word(b, INPUT_BUFFER + 12, n * self.stride() as u32);
        let vtable = self.varying_table();
        for slot in 0..=self.streams() {
            let ptr = if let Some(addr) = arena {
                addr + (self.position_offset() + slot * self.span()) as u64
            } else if slot == 0 {
                gpu + POSITIONS as u64
            } else {
                gpu + (VARYING_DATA + (slot - 1) * 64) as u64
            };
            let desc = vtable + slot * 16;
            if slot == 0 {
                double(b, 336, ptr);
            }
            double(b, desc, ptr | 1);
            word(b, desc + 12, n * 16);
        }
    }

    /// Bind after linking and applying raster state, before chaining.
    pub fn bind(self, b: &mut Record, geometry: u64, arena: u64, len: usize) -> Result<(), Error> {
        self.bounds(geometry, arena, len)?;
        self.check_template(b, geometry, arena, self.bytes())?;
        self.relocate(b, geometry, Some(arena));
        Ok(())
    }

    /// Fast release bind for trusted records constructed by Plan::encode.
    pub fn bind_fast(self, b: &mut Record, geometry: u64, arena: u64) {
        self.relocate(b, geometry, Some(arena));
    }

    /// Also accepts a chained record. Rebuild the original single-triangle
    /// fields to reuse the full primitive check, then compare every patched
    /// byte with the expected arena addresses, byte limits and launch.
    pub fn validate(
        self,
        state: &RasterState,
        b: &Record,
        size: [u32; 2],
        geometry: u64,
        arena: u64,
        len: usize,
    ) -> Result<(), Error> {
        self.bounds(geometry, arena, len)?;
        let z = self.input_offset() != VERTICES;
        let uv = matches!(
            self.inputs,
            Inputs::XyUv | Inputs::XyzUv | Inputs::PositionUvColor
        );
        let color = self.inputs == Inputs::PositionUvColor;
        state.validate_vertex_inputs()?;
        if state.primitive != Primitive::Triangles
            || state.primitive_id != 0
            || state.instance_id != 0
            || state.flat_integer.is_some()
            || state.texel_extent.is_some()
            || state.position_z.is_some() != z
            || !color && state.position_w.is_some()
            || state.colors.is_some() != color
            || state.uv.is_some() != uv
        {
            return Err(Error::InvalidTarget);
        }
        let mut expected = *b;
        self.relocate(&mut expected, geometry, None);
        self.check_template(&expected, geometry, arena, self.bytes())?;
        state.validate_primitive(&expected, size, false)?;
        self.relocate(&mut expected, geometry, Some(arena));
        if expected != *b {
            return Err(Error::InvalidJob);
        }
        Ok(())
    }
}

/// Split-BO single-instance triangle mesh layout for general shaders (`1..=4`
/// vec4 input attributes, `0..=3` smooth varying streams), supporting both
/// `UINT16` hardware-indexed (`indices > 0`) and non-indexed (`indices == 0`)
/// static vertex buffers.
///
/// Immutable interleaved vertex attributes (and optional `u16` indices) live
/// in a persistent GPU buffer (`inputs_gpu`), while writable vertex shader
/// Hardware vertex attribute format for native Bifrost v7 `MALI_ATTRIBUTE` fetch.
/// Each format returns a `vec4<f32>` to the vertex shader via `LD_ATTR`, with
/// missing lanes filled by hardware swizzle (`(0, 0, 1)` via `RGB1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttrFormat {
    R32F,
    Rg32F,
    Rgb32F,
    Rgba32F,
    Rgb8Unorm,
    Rgba8Unorm,
    Rgb8Snorm,
    Rgba8Snorm,
}

impl AttrFormat {
    pub const fn bytes(self) -> usize {
        match self {
            Self::R32F | Self::Rgba8Unorm | Self::Rgba8Snorm => 4,
            Self::Rg32F => 8,
            Self::Rgb32F => 12,
            Self::Rgba32F => 16,
            Self::Rgb8Unorm | Self::Rgb8Snorm => 3,
        }
    }

    pub const fn word0(self, buf_idx: u32) -> u32 {
        // Mesa 26.2.8 pan_format.c / v7.xml format indices and channel orders.
        // RGB1 = 16 fills missing lanes with (0, 0, 1); RGBA = 0 reads all 4.
        const RGB1: u32 = 16;
        const RGBA: u32 = 0;
        let (fmt, order) = match self {
            Self::R32F => (167, RGB1),
            Self::Rg32F => (175, RGB1),
            Self::Rgb32F => (183, RGB1),
            Self::Rgba32F => (191, RGBA),
            Self::Rgb8Unorm => (179, RGB1),
            Self::Rgba8Unorm => (187, RGBA),
            Self::Rgb8Snorm => (115, RGB1),
            Self::Rgba8Snorm => (123, RGBA),
        };
        (fmt << 22) | (order << 10) | (1 << 9) | buf_idx
    }
}

/// Native compact interleaved vertex attribute layout (`instances == 1`).
/// Allows Bifrost hardware `LD_ATTR` to fetch compact `f32`/`u8n`/`i8n` vertex
/// streams directly instead of expanding every attribute to 16-byte `RGBA32F`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompactAttrs {
    pub stride: u16,
    pub formats: [AttrFormat; 8],
    pub offsets: [u16; 8],
}

/// Client attribute buffers and optional `u16` indices read in place by the
/// vertex and tiler jobs. When `absolute_va` is false, offsets are relative to
/// `inputs_gpu`; when true, they are absolute 64-bit GPU virtual addresses so
/// distinct vertex and index BOs can be bound together. Each buffer is rebased
/// down to a 64-byte boundary and its attributes absorb the misalignment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectInputs {
    /// `(offset or GPU VA of vertex 0, stride, readable bytes)` per attribute buffer.
    pub buffers: [(u64, u32, u32); 3],
    pub count: u8,
    /// Attribute buffer of each attribute slot.
    pub buffer_of: [u8; 8],
    /// Byte offset or GPU VA of the first index.
    pub index_offset: u64,
    /// True when `buffers[i].0` and `index_offset` are already absolute GPU VAs.
    pub absolute_va: bool,
}

/// outputs (positions + varyings) live in the per-frame geometry BO (`outputs_gpu`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeneralMeshLayout {
    pub vertices: usize,
    pub indices: usize,
    pub instances: usize,
    pub padded: usize,
    pub attrs: u8,
    pub inst_mask: u8,
    pub streams: u8,
    pub compact: Option<CompactAttrs>,
    pub direct: Option<DirectInputs>,
}

impl GeneralMeshLayout {
    pub fn new(vertices: usize, indices: usize, attrs: u8, streams: u8) -> Result<Self, Error> {
        Self::new_instanced(vertices, indices, 1, attrs, 0, streams)
    }

    pub fn new_instanced(
        vertices: usize,
        indices: usize,
        instances: usize,
        attrs: u8,
        inst_mask: u8,
        streams: u8,
    ) -> Result<Self, Error> {
        let mask_valid = ((1u16 << attrs) - 1) as u8;
        if !(1..=8).contains(&attrs)
            || streams > 6
            || instances == 0
            || (inst_mask & !mask_valid) != 0
            || (instances == 1 && inst_mask != 0)
        {
            return Err(Error::InvalidTarget);
        }
        let vert_attrs = (0..attrs).filter(|s| inst_mask & (1 << s) == 0).count();
        if vert_attrs == 0 {
            return Err(Error::InvalidTarget);
        }
        let max_tris = super::native::MAX_TRIANGLES;
        if indices > 0 {
            if !(3..=usize::from(u16::MAX)).contains(&vertices)
                || !indices.is_multiple_of(3)
                || indices / 3 > max_tris / instances
            {
                return Err(Error::InvalidExtent);
            }
        } else if vertices < 3 || !vertices.is_multiple_of(3) || vertices / 3 > max_tris / instances
        {
            return Err(Error::InvalidExtent);
        }
        let padded = if instances == 1 {
            vertices
        } else {
            super::native::padded(vertices)
        };
        if instances > 1 && padded > (6 * max_tris) / instances {
            return Err(Error::InvalidExtent);
        }
        Ok(Self {
            vertices,
            indices,
            instances,
            padded,
            attrs,
            inst_mask,
            streams,
            compact: None,
            direct: None,
        })
    }

    /// Fetch compact attributes from up to three client buffers instead of
    /// one interleaved stream. Requires a compact layout; supports both
    /// `u16`-indexed and non-indexed draws.
    pub fn with_direct(mut self, direct: DirectInputs) -> Result<Self, Error> {
        let Some(c) = self.compact else {
            return Err(Error::InvalidTarget);
        };
        let count = usize::from(direct.count);
        if !(1..=3).contains(&count) || (self.indices > 0 && !direct.index_offset.is_multiple_of(2))
        {
            return Err(Error::InvalidTarget);
        }
        for &(_, stride, bytes) in &direct.buffers[..count] {
            if stride == 0 || bytes > u32::MAX - 64 {
                return Err(Error::InvalidExtent);
            }
        }
        for s in 0..usize::from(self.attrs) {
            let b = usize::from(direct.buffer_of[s]);
            let (_, stride, bytes) = *direct
                .buffers
                .get(b)
                .filter(|_| b < count)
                .ok_or(Error::InvalidTarget)?;
            let end = u64::from(c.offsets[s]) + c.formats[s].bytes() as u64;
            let need = (self.vertices as u64 - 1) * u64::from(stride) + end;
            if end > u64::from(stride) || need > u64::from(bytes) || c.offsets[s] > u16::MAX - 64 {
                return Err(Error::InvalidExtent);
            }
        }
        self.direct = Some(direct);
        Ok(self)
    }

    pub fn with_compact(mut self, compact: CompactAttrs) -> Result<Self, Error> {
        if self.instances != 1 || self.inst_mask != 0 || compact.stride == 0 {
            return Err(Error::InvalidTarget);
        }
        let stride = usize::from(compact.stride);
        for s in 0..usize::from(self.attrs) {
            let end = usize::from(compact.offsets[s])
                .checked_add(compact.formats[s].bytes())
                .ok_or(Error::InvalidExtent)?;
            if end > stride {
                return Err(Error::InvalidExtent);
            }
        }
        self.compact = Some(compact);
        Ok(self)
    }

    pub const fn vert_attrs(self) -> usize {
        let mut n = 0usize;
        let mut s = 0u8;
        while s < self.attrs {
            if (self.inst_mask & (1 << s)) == 0 {
                n += 1;
            }
            s += 1;
        }
        n
    }

    pub const fn inst_attrs(self) -> usize {
        self.attrs as usize - self.vert_attrs()
    }

    pub const fn stride(self) -> usize {
        match self.compact {
            Some(c) => c.stride as usize,
            None => self.vert_attrs() * 16,
        }
    }

    pub const fn inst_stride(self) -> usize {
        self.inst_attrs() * 16
    }

    pub const fn vertex_bytes(self) -> usize {
        self.vertices * self.stride()
    }

    pub const fn instance_offset(self) -> usize {
        self.vertex_bytes().next_multiple_of(64)
    }

    pub const fn instance_bytes(self) -> usize {
        if self.instances > 1 && self.inst_attrs() > 0 {
            self.instances * self.inst_stride()
        } else {
            0
        }
    }

    pub const fn index_offset(self) -> usize {
        if self.instance_bytes() > 0 {
            (self.instance_offset() + self.instance_bytes()).next_multiple_of(64)
        } else {
            self.vertex_bytes().next_multiple_of(64)
        }
    }

    pub const fn input_bytes(self) -> usize {
        if self.indices > 0 {
            self.index_offset() + self.indices * 2
        } else if self.instance_bytes() > 0 {
            self.instance_offset() + self.instance_bytes()
        } else {
            self.vertex_bytes()
        }
    }

    pub const fn triangles(self) -> usize {
        let per = if self.indices > 0 {
            self.indices / 3
        } else {
            self.vertices / 3
        };
        per * self.instances
    }

    pub const fn out_span(self) -> usize {
        (self.padded * self.instances * 16).next_multiple_of(64)
    }

    /// IDVS requires different instances to fall on distinct 64-byte cache lines
    /// for 16-byte positions (`padded` must be a multiple of 4 when instanced).
    pub const fn idvs_aligned(self) -> bool {
        self.instances == 1 || self.padded.is_multiple_of(4)
    }

    pub const fn output_bytes(self) -> usize {
        (self.streams as usize + 1) * self.out_span()
    }

    fn varying_table(self) -> usize {
        match self.streams {
            0 => OUTPUT_BUFFER,
            1 | 2 => VARYING_BUFFERS,
            _ => CLIP_BUFFERS,
        }
    }

    /// Fast release bind relocating input fetches to a persistent `inputs_gpu`
    /// buffer and writable VS outputs (positions + varyings) to `outputs_gpu`.
    pub fn bind_split_fast(self, b: &mut Record, gpu: u64, inputs_gpu: u64, outputs_gpu: u64) {
        let multi = self.instances > 1;
        if !multi {
            let verts = self.vertices as u32;
            word(b, 32, verts - 1);
            word(b, 224, verts - 1);
            word(
                b,
                40,
                if self.vertices >= 64 {
                    6 << 26
                } else {
                    5 << 26
                },
            );
            let base_va = if self.direct.is_some_and(|d| d.absolute_va) {
                0
            } else {
                inputs_gpu
            };
            let index_offset = self
                .direct
                .map_or(self.index_offset() as u64, |d| d.index_offset);
            if self.indices > 0 {
                b[233] = (b[233] & !3) | 2; // PRIMITIVE.index_type = UINT16, no restart.
                word(b, 244, (self.indices - 1) as u32);
                double(b, 248, base_va + index_offset);
            } else {
                b[233] &= !3;
                word(b, 244, verts - 1);
                double(b, 248, 0);
            }
            // Attribute buffers must start on 64 bytes. Each client buffer
            // is rebased down and its attributes absorb the misalignment.
            let mut misalign = [0u32; 3];
            if let Some(d) = self.direct {
                let table = super::VARYING_DATA;
                b[table..table + 4 * 16].fill(0);
                for (i, &(offset, stride, bytes)) in
                    d.buffers[..usize::from(d.count)].iter().enumerate()
                {
                    let va = base_va + offset;
                    misalign[i] = (va & 63) as u32;
                    double(b, table + 16 * i, (va & !63) | 1);
                    word(b, table + 16 * i + 8, stride);
                    word(b, table + 16 * i + 12, bytes + misalign[i]);
                }
                double(b, 128, gpu + table as u64);
            } else {
                double(b, INPUT_BUFFER, inputs_gpu | 1);
                word(b, INPUT_BUFFER + 8, self.stride() as u32);
                word(b, INPUT_BUFFER + 12, self.vertex_bytes() as u32);
            }
            if let Some(c) = self.compact {
                let table = if self.attrs > 4 {
                    EXTENDED_VERTICES
                } else {
                    EXTENDED_INPUT
                };
                double(b, 136, gpu + table as u64);
                for s in 0..usize::from(self.attrs) {
                    let buffer = self.direct.map_or(0, |d| d.buffer_of[s]);
                    word(b, table + 8 * s, c.formats[s].word0(u32::from(buffer)));
                    word(
                        b,
                        table + 8 * s + 4,
                        u32::from(c.offsets[s]) + misalign[usize::from(buffer)],
                    );
                }
            }
        } else {
            let shift = self.vertices.next_power_of_two().ilog2();
            let invocation = (self.vertices - 1) as u64 | (((self.instances - 1) as u64) << shift);
            let stride_code = super::native::encode_padded(self.padded);
            for base in [0, super::TILER_JOB] {
                word(b, base + 32, invocation as u32);
                word(b, base + 36, (2 << 28) | (shift << 22));
            }
            word(b, 40, 5 << 26);
            b[66] = stride_code;
            b[322] = stride_code;
            if self.indices > 0 {
                b[233] = (b[233] & !3) | 2;
                word(b, 244, (self.indices - 1) as u32);
                double(b, 248, inputs_gpu + self.index_offset() as u64);
            } else {
                b[233] &= !3;
                word(b, 244, (self.vertices - 1) as u32);
                double(b, 248, 0);
            }
            // Place instanced attribute buffer table in unused VARYING_DATA (1920..2112),
            // cleanly disjoint from VARYING_BUFFERS (1856..1920) and CLIP_BUFFERS (2112..2240).
            let table = super::VARYING_DATA;
            let attr_table = if self.attrs > 4 {
                EXTENDED_VERTICES
            } else {
                EXTENDED_INPUT
            };
            double(b, 128, gpu + table as u64);
            double(b, 136, gpu + attr_table as u64);
            b[table..table + 3 * 64].fill(0);
            double(b, table, inputs_gpu | 3 | (u64::from(stride_code) << 56));
            word(b, table + 8, self.stride() as u32);
            word(b, table + 12, self.vertex_bytes() as u32);
            if self.inst_attrs() > 0 {
                let (mode, divisor) = if self.padded.is_power_of_two() {
                    (2u64, self.padded.trailing_zeros() as u8)
                } else {
                    let (re, numerator) = super::native::npot(self.padded);
                    word(b, table + 48, 32); // continuation, unscaled API divisor 1
                    word(b, table + 52, numerator);
                    word(b, table + 60, 1);
                    (4u64, re)
                };
                double(
                    b,
                    table + 32,
                    (inputs_gpu + self.instance_offset() as u64)
                        | mode
                        | (u64::from(divisor) << 56),
                );
                word(b, table + 40, self.inst_stride() as u32);
                word(b, table + 44, self.instance_bytes() as u32);
            }
            let mut v_slot = 0u32;
            let mut i_slot = 0u32;
            for s in 0..self.attrs {
                let is_inst = (self.inst_mask & (1 << s)) != 0;
                let (buf_idx, off) = if is_inst {
                    let o = i_slot * 16;
                    i_slot += 1;
                    (2u32, o)
                } else {
                    let o = v_slot * 16;
                    v_slot += 1;
                    (0u32, o)
                };
                word(
                    b,
                    attr_table + 8 * usize::from(s),
                    (191 << 22) | (1 << 9) | buf_idx,
                );
                word(b, attr_table + 8 * usize::from(s) + 4, off);
            }
        }
        let vtable = self.varying_table();
        let out_span = self.out_span();
        let out_bytes = (self.padded * self.instances * 16) as u32;
        for slot in 0..=usize::from(self.streams) {
            let ptr = outputs_gpu + (slot * out_span) as u64;
            let desc = vtable + slot * 16;
            if slot == 0 {
                double(b, 336, ptr);
            }
            double(b, desc, ptr | 1);
            word(b, desc + 12, out_bytes);
        }
    }

    /// Fast release bind using Bifrost v7 IDVS (`MALI_JOB_TYPE_INDEXED_VERTEX`)
    /// with persistent `inputs_gpu` and writable `outputs_gpu`, configuring the
    /// VS RSD for split Position (`pos_va`) + Varying (`var_va`) shading.
    #[allow(clippy::too_many_arguments)]
    pub fn bind_idvs_fast(
        self,
        b: &mut Record,
        gpu: u64,
        inputs_gpu: u64,
        outputs_gpu: u64,
        pos_va: u64,
        var_va: u64,
        pos_wide: bool,
        var_wide: bool,
    ) {
        self.bind_split_fast(b, gpu, inputs_gpu, outputs_gpu);
        let vdraw: [u8; 128] = b[64..192].try_into().unwrap();
        b.copy_within(super::TILER_JOB..super::TILER_JOB + 256, 0);
        b[256..384].copy_from_slice(&vdraw);
        b[384..448].fill(0);
        word(
            b,
            16,
            (1 << 16) | ((crate::JobType::IndexedVertex as u32) << 1) | 1,
        );
        word(b, 20, 0);
        double(b, 24, 0);
        // Primitive.secondary_shader = true (bit 18 of word 0 at offset 40).
        b[42] |= 1 << 2;
        // VS RSD: Primary = Position VS (preloads r58, r59, r61, r62, FAU);
        // Secondary = Varying VS (preloads r61, r62, FAU).
        // Bits 13:12 = primary reg mode (2=32-reg, 0=64-reg),
        // bits 15:14 = secondary reg mode (2=32-reg, 0=64-reg).
        double(b, super::VS, pos_va);
        let pos_mode = if pos_wide { 0u32 } else { 2u32 };
        let var_mode = if var_wide { 0u32 } else { 2u32 };
        word(b, super::VS + 16, (pos_mode << 12) | (var_mode << 14));
        let preload = u32::from_le_bytes(b[super::VS + 48..super::VS + 52].try_into().unwrap());
        word(b, super::VS + 48, preload | (1 << 10) | (1 << 11));
        word(b, super::VS + 52, preload);
        double(b, super::VS + 56, var_va);
    }
}

#[cfg(test)]
mod compact_tests {
    use super::*;

    #[test]
    fn direct_inputs_rebase_buffers_and_keep_client_indices() {
        let get = |b: &Record, at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        let get64 = |b: &Record, at: usize| u64::from_le_bytes(b[at..at + 8].try_into().unwrap());
        let compact = CompactAttrs {
            stride: 28,
            formats: [
                AttrFormat::Rgb32F,
                AttrFormat::Rg32F,
                AttrFormat::Rgba8Unorm,
                AttrFormat::Rgba8Unorm,
                AttrFormat::Rgba8Unorm,
                AttrFormat::Rgba32F,
                AttrFormat::Rgba32F,
                AttrFormat::Rgba32F,
            ],
            offsets: [16, 0, 8, 0, 4, 0, 0, 0],
        };
        let direct = DirectInputs {
            buffers: [
                (0x1004, 28, 99 * 28 + 28),
                (0x9000 + 8, 8, 99 * 8 + 8),
                (0, 0, 0),
            ],
            count: 2,
            buffer_of: [0, 0, 0, 1, 1, 0, 0, 0],
            index_offset: 0xa002,
            absolute_va: false,
        };
        let base = GeneralMeshLayout::new(100, 180, 5, 0)
            .unwrap()
            .with_compact(compact)
            .unwrap();
        let layout = base.with_direct(direct).unwrap();
        // The last vertex of every buffer must be readable.
        let mut short = direct;
        short.buffers[1].2 -= 1;
        assert!(base.with_direct(short).is_err());
        let mut stray = direct;
        stray.buffer_of[4] = 2;
        assert!(base.with_direct(stray).is_err());
        assert!(
            GeneralMeshLayout::new(100, 180, 5, 0)
                .unwrap()
                .with_direct(direct)
                .is_err()
        );

        let mut rec = [0u8; GEOMETRY_BYTES];
        let (gpu, inputs, outputs) = (0x1000_0000u64, 0x2000_0000u64, 0x3000_0000u64);
        layout.bind_split_fast(&mut rec, gpu, inputs, outputs);
        let table = super::super::VARYING_DATA;
        assert_eq!(get64(&rec, 128), gpu + table as u64);
        assert_eq!(get64(&rec, 248), inputs + 0xa002);
        assert_eq!(get(&rec, 244), 179);
        assert_eq!(get64(&rec, table), (inputs + 0x1000) | 1);
        assert_eq!(
            (get(&rec, table + 8), get(&rec, table + 12)),
            (28, 2800 + 4)
        );
        assert_eq!(get64(&rec, table + 16), (inputs + 0x9000) | 1);
        assert_eq!((get(&rec, table + 24), get(&rec, table + 28)), (8, 800 + 8));
        assert_eq!(rec[table + 32..table + 48], [0; 16]);
        let attrs = EXTENDED_VERTICES;
        assert_eq!(get64(&rec, 136), gpu + attrs as u64);
        for (s, (buffer, offset)) in [(0, 20), (0, 4), (0, 12), (1, 8), (1, 12)]
            .into_iter()
            .enumerate()
        {
            assert_eq!(get(&rec, attrs + 8 * s), compact.formats[s].word0(buffer));
            assert_eq!(get(&rec, attrs + 8 * s + 4), offset);
        }
    }

    #[test]
    fn compact_attr_formats_and_bind_split_fast() {
        assert_eq!(
            AttrFormat::R32F.word0(0),
            (167 << 22) | (16 << 10) | (1 << 9)
        );
        assert_eq!(
            AttrFormat::Rg32F.word0(0),
            (175 << 22) | (16 << 10) | (1 << 9)
        );
        assert_eq!(
            AttrFormat::Rgb32F.word0(0),
            (183 << 22) | (16 << 10) | (1 << 9)
        );
        assert_eq!(AttrFormat::Rgba32F.word0(0), (191 << 22) | (1 << 9));
        assert_eq!(
            AttrFormat::Rgb8Unorm.word0(0),
            (179 << 22) | (16 << 10) | (1 << 9)
        );
        assert_eq!(AttrFormat::Rgba8Unorm.word0(0), (187 << 22) | (1 << 9));
        assert_eq!(
            AttrFormat::Rgb8Snorm.word0(0),
            (115 << 22) | (16 << 10) | (1 << 9)
        );
        assert_eq!(AttrFormat::Rgba8Snorm.word0(0), (123 << 22) | (1 << 9));

        // PPSSPP skin6_i8 layout: 36 bytes/vert instead of 96 bytes/vert.
        let compact = CompactAttrs {
            stride: 36,
            formats: [
                AttrFormat::Rgb32F,
                AttrFormat::Rgba8Snorm,
                AttrFormat::Rg32F,
                AttrFormat::Rgba8Unorm,
                AttrFormat::Rgba8Unorm,
                AttrFormat::Rgba8Unorm,
                AttrFormat::Rgba32F,
                AttrFormat::Rgba32F,
            ],
            offsets: [0, 12, 16, 24, 28, 32, 0, 0],
        };
        let layout = GeneralMeshLayout::new(100, 180, 6, 2)
            .unwrap()
            .with_compact(compact)
            .unwrap();
        assert_eq!(layout.stride(), 36);
        assert_eq!(layout.vertex_bytes(), 3600);
        assert_eq!(layout.index_offset(), 3648);
        assert_eq!(layout.input_bytes(), 3648 + 360);

        // Out-of-bounds offset must be rejected.
        let mut bad = compact;
        bad.offsets[5] = 34; // 34 + 4 = 38 > 36
        assert!(
            GeneralMeshLayout::new(100, 180, 6, 2)
                .unwrap()
                .with_compact(bad)
                .is_err()
        );

        // bind_split_fast writes compact table at EXTENDED_VERTICES (6 attrs > 4).
        let mut rec = [0u8; GEOMETRY_BYTES];
        let gpu = 0x1000_0000u64;
        let inputs = 0x2000_0000u64;
        let outputs = 0x3000_0000u64;
        layout.bind_split_fast(&mut rec, gpu, inputs, outputs);
        assert_eq!(
            u64::from_le_bytes(rec[136..144].try_into().unwrap()),
            gpu + EXTENDED_VERTICES as u64
        );
        assert_eq!(
            u32::from_le_bytes(rec[INPUT_BUFFER + 8..INPUT_BUFFER + 12].try_into().unwrap()),
            36
        );
        assert_eq!(
            u32::from_le_bytes(
                rec[INPUT_BUFFER + 12..INPUT_BUFFER + 16]
                    .try_into()
                    .unwrap()
            ),
            3600
        );
        for s in 0..6 {
            let w0 = u32::from_le_bytes(
                rec[EXTENDED_VERTICES + 8 * s..EXTENDED_VERTICES + 8 * s + 4]
                    .try_into()
                    .unwrap(),
            );
            let w1 = u32::from_le_bytes(
                rec[EXTENDED_VERTICES + 8 * s + 4..EXTENDED_VERTICES + 8 * s + 8]
                    .try_into()
                    .unwrap(),
            );
            assert_eq!(w0, compact.formats[s].word0(0));
            assert_eq!(w1, u32::from(compact.offsets[s]));
        }

        // bind_idvs_fast moves vdraw (64..192) -> (256..384), preserving attr table ptr at 328..336.
        let mut idvs_rec = [0u8; GEOMETRY_BYTES];
        layout.bind_idvs_fast(
            &mut idvs_rec,
            gpu,
            inputs,
            outputs,
            0x4000,
            0x5000,
            false,
            true,
        );
        assert_eq!(
            u64::from_le_bytes(idvs_rec[328..336].try_into().unwrap()),
            gpu + EXTENDED_VERTICES as u64
        );
        assert_eq!(
            u32::from_le_bytes(idvs_rec[VS + 16..VS + 20].try_into().unwrap()),
            2 << 12
        );
    }
}
