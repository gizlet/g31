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
    General {
        attrs: u8,
        streams: u8,
        integers: Integers,
    },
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
        let inputs = Inputs::General {
            attrs,
            streams,
            integers: Integers::default(),
        };
        Self::with_inputs(vertices, inputs)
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
            let fmt = match self.inputs {
                Inputs::General { integers, .. } => integers.vector(i),
                _ => (191 << 22) | if ext { 1 << 9 } else { 0 },
            };
            if get(b, table + 8 * i) != fmt || get(b, table + 8 * i + 4) != (16 * i) as u32 {
                return Err(Error::InvalidStride);
            }
        }
        for slot in 0..=self.streams() {
            let desc = vtable + slot * 16;
            // A varying has floats or words.
            let (at, formats) = if slot == 0 {
                (POSITIONS, [94 << 22; 2])
            } else {
                let formats = [false, true].map(super::output_format);
                (VARYING_DATA + (slot - 1) * 64, formats)
            };
            let format = ptr(b, OUTPUT + slot * 8);
            if !formats
                .map(|f| u64::from(f) | slot as u64)
                .contains(&format)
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
/// Native register class written by Bifrost v7 `LD_ATTR_IMM` for an [`AttrFormat`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AttrClass {
    Float,
    Sint,
    Uint,
}

/// Hardware index element type matching `v7.xml` `PRIMITIVE.index_type`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum IndexType {
    #[default]
    None = 0,
    U8 = 1,
    U16 = 2,
    U32 = 3,
}

impl IndexType {
    pub const fn byte_width(self) -> usize {
        match self {
            Self::None => 0,
            Self::U8 => 1,
            Self::U16 => 2,
            Self::U32 => 4,
        }
    }

    pub const fn hw_code(self) -> u8 {
        self as u8
    }

    /// Vertices that indices of this type can tell apart, as far as a mesh can
    /// have them.
    pub const fn most_vertices(self) -> usize {
        match self {
            Self::U8 => u8::MAX as usize + 1,
            Self::U16 => u16::MAX as usize + 1,
            Self::U32 => 6 * super::native::MAX_TRIANGLES,
            Self::None => usize::MAX,
        }
    }

    pub const fn from_byte_width(width: usize) -> Option<Self> {
        match width {
            0 => Some(Self::None),
            1 => Some(Self::U8),
            2 => Some(Self::U16),
            4 => Some(Self::U32),
            _ => None,
        }
    }
}

/// Hardware vertex attribute format for native Bifrost v7 `MALI_ATTRIBUTE` fetch.
/// Format indices and channel orders come directly from `v7.xml` (`RGB1 = 16` fills
/// missing lanes with `(0, 0, 1)` in the native register class; `RGBA = 0` reads all 4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AttrFormat {
    R32F,
    Rg32F,
    Rgb32F,
    Rgba32F,
    R16F,
    Rg16F,
    Rgb16F,
    Rgba16F,
    R8Unorm,
    Rg8Unorm,
    Rgb8Unorm,
    Rgba8Unorm,
    Bgra8Unorm,
    R8Snorm,
    Rg8Snorm,
    Rgb8Snorm,
    Rgba8Snorm,
    R16Unorm,
    Rg16Unorm,
    Rgb16Unorm,
    Rgba16Unorm,
    R16Snorm,
    Rg16Snorm,
    Rgb16Snorm,
    Rgba16Snorm,
    Rgb10A2Unorm,
    Rgb10A2Snorm,
    Rgb10A2Uint,
    Rgb10A2Sint,
    R8Uint,
    Rg8Uint,
    Rgb8Uint,
    Rgba8Uint,
    R16Uint,
    Rg16Uint,
    Rgb16Uint,
    Rgba16Uint,
    R32Uint,
    Rg32Uint,
    Rgb32Uint,
    Rgba32Uint,
    R8Sint,
    Rg8Sint,
    Rgb8Sint,
    Rgba8Sint,
    R16Sint,
    Rg16Sint,
    Rgb16Sint,
    Rgba16Sint,
    R32Sint,
    Rg32Sint,
    Rgb32Sint,
    Rgba32Sint,
}

impl AttrFormat {
    /// Returns `(byte_width, v7_format_id, rgb_component_order, reg_class)`.
    /// Every format ID and order is verified against `v7.xml` and Mesa `pan_format.c`.
    pub const fn encode(self) -> (usize, u32, u32, AttrClass) {
        const RGB1: u32 = 16;
        const RGBA: u32 = 0;
        const BGRA: u32 = 4;
        match self {
            Self::R32F => (4, 167, RGB1, AttrClass::Float),
            Self::Rg32F => (8, 175, RGB1, AttrClass::Float),
            Self::Rgb32F => (12, 183, RGB1, AttrClass::Float),
            Self::Rgba32F => (16, 191, RGBA, AttrClass::Float),
            Self::R16F => (2, 199, RGB1, AttrClass::Float),
            Self::Rg16F => (4, 207, RGB1, AttrClass::Float),
            Self::Rgb16F => (6, 215, RGB1, AttrClass::Float),
            Self::Rgba16F => (8, 223, RGBA, AttrClass::Float),
            Self::R8Unorm => (1, 163, RGB1, AttrClass::Float),
            Self::Rg8Unorm => (2, 171, RGB1, AttrClass::Float),
            Self::Rgb8Unorm => (3, 179, RGB1, AttrClass::Float),
            Self::Rgba8Unorm => (4, 187, RGBA, AttrClass::Float),
            Self::Bgra8Unorm => (4, 187, BGRA, AttrClass::Float),
            Self::R8Snorm => (1, 99, RGB1, AttrClass::Float),
            Self::Rg8Snorm => (2, 107, RGB1, AttrClass::Float),
            Self::Rgb8Snorm => (3, 115, RGB1, AttrClass::Float),
            Self::Rgba8Snorm => (4, 123, RGBA, AttrClass::Float),
            Self::R16Unorm => (2, 164, RGB1, AttrClass::Float),
            Self::Rg16Unorm => (4, 172, RGB1, AttrClass::Float),
            Self::Rgb16Unorm => (6, 180, RGB1, AttrClass::Float),
            Self::Rgba16Unorm => (8, 188, RGBA, AttrClass::Float),
            Self::R16Snorm => (2, 100, RGB1, AttrClass::Float),
            Self::Rg16Snorm => (4, 108, RGB1, AttrClass::Float),
            Self::Rgb16Snorm => (6, 116, RGB1, AttrClass::Float),
            Self::Rgba16Snorm => (8, 124, RGBA, AttrClass::Float),
            // LSB-first packed 2_10_10_10_REV (R=[9:0], G=[19:10], B=[29:20], A=[31:30]).
            Self::Rgb10A2Unorm => (4, 67, RGBA, AttrClass::Float),
            Self::Rgb10A2Snorm => (4, 69, RGBA, AttrClass::Float),
            Self::Rgb10A2Uint => (4, 71, RGBA, AttrClass::Uint),
            Self::Rgb10A2Sint => (4, 73, RGBA, AttrClass::Sint),
            Self::R8Uint => (1, 131, RGB1, AttrClass::Uint),
            Self::Rg8Uint => (2, 139, RGB1, AttrClass::Uint),
            Self::Rgb8Uint => (3, 147, RGB1, AttrClass::Uint),
            Self::Rgba8Uint => (4, 155, RGBA, AttrClass::Uint),
            Self::R16Uint => (2, 132, RGB1, AttrClass::Uint),
            Self::Rg16Uint => (4, 140, RGB1, AttrClass::Uint),
            Self::Rgb16Uint => (6, 148, RGB1, AttrClass::Uint),
            Self::Rgba16Uint => (8, 156, RGBA, AttrClass::Uint),
            Self::R32Uint => (4, 133, RGB1, AttrClass::Uint),
            Self::Rg32Uint => (8, 141, RGB1, AttrClass::Uint),
            Self::Rgb32Uint => (12, 149, RGB1, AttrClass::Uint),
            Self::Rgba32Uint => (16, 157, RGBA, AttrClass::Uint),
            Self::R8Sint => (1, 195, RGB1, AttrClass::Sint),
            Self::Rg8Sint => (2, 203, RGB1, AttrClass::Sint),
            Self::Rgb8Sint => (3, 211, RGB1, AttrClass::Sint),
            Self::Rgba8Sint => (4, 219, RGBA, AttrClass::Sint),
            Self::R16Sint => (2, 196, RGB1, AttrClass::Sint),
            Self::Rg16Sint => (4, 204, RGB1, AttrClass::Sint),
            Self::Rgb16Sint => (6, 212, RGB1, AttrClass::Sint),
            Self::Rgba16Sint => (8, 220, RGBA, AttrClass::Sint),
            Self::R32Sint => (4, 197, RGB1, AttrClass::Sint),
            Self::Rg32Sint => (8, 205, RGB1, AttrClass::Sint),
            Self::Rgb32Sint => (12, 213, RGB1, AttrClass::Sint),
            Self::Rgba32Sint => (16, 221, RGBA, AttrClass::Sint),
        }
    }

    pub const fn bytes(self) -> usize {
        self.encode().0
    }

    pub const fn class(self) -> AttrClass {
        self.encode().3
    }

    /// Natural component alignment in bytes (1 for 8-bit, 2 for 16-bit, 4 for 32-bit/packed).
    pub const fn comp_align(self) -> usize {
        match self {
            Self::R8Unorm
            | Self::Rg8Unorm
            | Self::Rgb8Unorm
            | Self::Rgba8Unorm
            | Self::Bgra8Unorm
            | Self::R8Snorm
            | Self::Rg8Snorm
            | Self::Rgb8Snorm
            | Self::Rgba8Snorm
            | Self::R8Uint
            | Self::Rg8Uint
            | Self::Rgb8Uint
            | Self::Rgba8Uint
            | Self::R8Sint
            | Self::Rg8Sint
            | Self::Rgb8Sint
            | Self::Rgba8Sint => 1,
            Self::R16F
            | Self::Rg16F
            | Self::Rgb16F
            | Self::Rgba16F
            | Self::R16Unorm
            | Self::Rg16Unorm
            | Self::Rgb16Unorm
            | Self::Rgba16Unorm
            | Self::R16Snorm
            | Self::Rg16Snorm
            | Self::Rgb16Snorm
            | Self::Rgba16Snorm
            | Self::R16Uint
            | Self::Rg16Uint
            | Self::Rgb16Uint
            | Self::Rgba16Uint
            | Self::R16Sint
            | Self::Rg16Sint
            | Self::Rgb16Sint
            | Self::Rgba16Sint => 2,
            Self::R32F
            | Self::Rg32F
            | Self::Rgb32F
            | Self::Rgba32F
            | Self::R32Uint
            | Self::Rg32Uint
            | Self::Rgb32Uint
            | Self::Rgba32Uint
            | Self::R32Sint
            | Self::Rg32Sint
            | Self::Rgb32Sint
            | Self::Rgba32Sint
            | Self::Rgb10A2Unorm
            | Self::Rgb10A2Snorm
            | Self::Rgb10A2Uint
            | Self::Rgb10A2Sint => 4,
        }
    }

    pub const fn word0(self, buf_idx: u32) -> u32 {
        let (_, fmt, order, _) = self.encode();
        (fmt << 22) | (order << 10) | (1 << 9) | buf_idx
    }

    /// How many lanes of 32 bits it has, if it has any.
    pub const fn words(self) -> Option<usize> {
        match self {
            Self::R32F | Self::R32Uint | Self::R32Sint => Some(1),
            Self::Rg32F | Self::Rg32Uint | Self::Rg32Sint => Some(2),
            Self::Rgb32F | Self::Rgb32Uint | Self::Rgb32Sint => Some(3),
            Self::Rgba32F | Self::Rgba32Uint | Self::Rgba32Sint => Some(4),
            _ => None,
        }
    }
}

/// The inputs that a vertex shader reads as integers, a bit for each. All
/// others are floats.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Integers {
    pub signed: u32,
    pub unsigned: u32,
}

impl Integers {
    pub const fn contains(self, slot: usize) -> bool {
        (self.signed | self.unsigned) >> slot & 1 != 0
    }

    /// The format for an input. Vectors of 32 bits come as floats when the CPU
    /// has collected them, and an application can have the sign wrong. Neither
    /// may change their bits, as a conversion would.
    pub const fn format(self, slot: usize, format: AttrFormat) -> AttrFormat {
        use AttrFormat as F;
        let formats = if self.signed >> slot & 1 != 0 {
            [F::R32Sint, F::Rg32Sint, F::Rgb32Sint, F::Rgba32Sint]
        } else if self.unsigned >> slot & 1 != 0 {
            [F::R32Uint, F::Rg32Uint, F::Rgb32Uint, F::Rgba32Uint]
        } else {
            return format;
        };
        match format.words() {
            Some(lanes) => formats[lanes - 1],
            None => format,
        }
    }

    /// The first word of the descriptor for a vector of four lanes in the
    /// first buffer.
    pub const fn vector(self, slot: usize) -> u32 {
        self.format(slot, AttrFormat::Rgba32F).word0(0)
    }
}

/// Native compact vertex attribute layout (single- or multi-instance).
/// Allows Bifrost hardware `LD_ATTR` to fetch compact vertex streams directly
/// instead of expanding every attribute to 16-byte `RGBA32F`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompactAttrs {
    pub stride: u16,
    pub formats: [AttrFormat; MAX_ATTRIBUTES],
    pub offsets: [u16; MAX_ATTRIBUTES],
}

impl CompactAttrs {
    /// Returns `(sint_mask, uint_mask)` for active attribute slots `0..attrs`.
    pub const fn class_masks(self, attrs: u8) -> (u32, u32) {
        let mut sint = 0;
        let mut uint = 0;
        let mut s = 0u8;
        while s < attrs && (s as usize) < MAX_ATTRIBUTES {
            match self.formats[s as usize].class() {
                AttrClass::Float => {}
                AttrClass::Sint => sint |= 1 << s,
                AttrClass::Uint => uint |= 1 << s,
            }
            s += 1;
        }
        (sint, uint)
    }
}

/// Vectors that a vertex shader can read: sixteen of the application, and the number of
/// the vertex.
pub const MAX_ATTRIBUTES: usize = 17;
/// Vectors that it can write next to the position.
pub const MAX_STREAMS: usize = 16;
/// Room for the table that `GeneralMeshLayout::write_inputs` fills.
pub const MAX_INPUT_BUFFERS_BYTES: usize = 32 * MAX_DIRECT_BUFFERS + 16;

/// Maximum number of client attribute buffer streams bound directly via
/// `VARYING_DATA` (`1920..2112`, 192 bytes = `6 * 32`-byte slots with NPOT
/// continuations, or `6 * 16`-byte slots + terminator when non-instanced).
pub const MAX_DIRECT_BUFFERS: usize = 6;

/// Client attribute buffers and optional `u8`/`u16`/`u32` indices read in place
/// by the vertex and tiler jobs. When `absolute_va` is false, offsets are
/// relative to `inputs_gpu`; when true, they are absolute 64-bit GPU virtual
/// addresses so distinct vertex and index BOs can be bound together. Each
/// buffer is rebased down to a 64-byte boundary and its attributes absorb the
/// misalignment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectInputs {
    /// `(offset or GPU VA of element 0, stride, readable bytes)` per attribute buffer.
    pub buffers: [(u64, u32, u32); MAX_DIRECT_BUFFERS],
    /// Per-buffer instance divisor (`0` = per-vertex, `d >= 1` = per-instance).
    pub divisors: [u32; MAX_DIRECT_BUFFERS],
    pub count: u8,
    /// Attribute buffer of each attribute slot.
    pub buffer_of: [u8; MAX_ATTRIBUTES],
    /// Byte offset or GPU VA of the first index.
    pub index_offset: u64,
    /// The number of the first vertex in an index, negated. The buffers start
    /// at that vertex.
    pub index_bias: i32,
    /// True when `buffers[i].0` and `index_offset` are already absolute GPU VAs.
    pub absolute_va: bool,
}

/// outputs (positions + varyings) live in the per-frame geometry BO (`outputs_gpu`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeneralMeshLayout {
    pub primitive: Primitive,
    pub vertices: usize,
    pub indices: usize,
    pub index_type: IndexType,
    pub instances: usize,
    pub padded: usize,
    pub attrs: u8,
    pub inst_mask: u32,
    pub streams: u8,
    pub integers: Integers,
    pub compact: Option<CompactAttrs>,
    pub direct: Option<DirectInputs>,
}

impl GeneralMeshLayout {
    /// The same bytes, described as a buffer with vertices and one with
    /// instances.
    fn in_buffers(self) -> Self {
        if self.direct.is_some() {
            return self;
        }
        let instanced = self.inst_attrs() > 0;
        let mut direct = DirectInputs {
            buffers: [(0, 0, 0); MAX_DIRECT_BUFFERS],
            divisors: [0; MAX_DIRECT_BUFFERS],
            count: 1 + u8::from(instanced),
            buffer_of: [0; MAX_ATTRIBUTES],
            index_offset: self.index_offset() as u64,
            index_bias: 0,
            absolute_va: false,
        };
        direct.buffers[0] = (0, self.stride() as u32, self.vertex_bytes() as u32);
        if instanced {
            let (at, stride) = (self.instance_offset(), self.inst_stride());
            direct.buffers[1] = (at as u64, stride as u32, self.instance_bytes() as u32);
            direct.divisors[1] = 1;
        }
        let mut compact = self.compact.unwrap_or(CompactAttrs {
            stride: self.stride() as u16,
            formats: [AttrFormat::Rgba32F; MAX_ATTRIBUTES],
            offsets: [0; MAX_ATTRIBUTES],
        });
        let mut next = [0; 2];
        for slot in 0..usize::from(self.attrs) {
            let from = usize::from(self.inst_mask >> slot & 1 != 0);
            direct.buffer_of[slot] = from as u8;
            if from != 0 || self.compact.is_none() {
                compact.formats[slot] = AttrFormat::Rgba32F;
                compact.offsets[slot] = 16 * next[from];
            }
            next[from] += 1;
        }
        Self {
            compact: Some(compact),
            direct: Some(direct),
            ..self
        }
    }

    /// The vertices of one instance alone.
    pub fn instance(self, number: usize) -> Option<Self> {
        let mut part = self.in_buffers();
        let inputs = part.direct.as_mut()?;
        for i in 0..usize::from(inputs.count) {
            let divisor = std::mem::take(&mut inputs.divisors[i]);
            // All vertices read the same one.
            if let Some(element) = (number as u32).checked_div(divisor) {
                let (at, stride, bytes) = &mut inputs.buffers[i];
                let before = element.checked_mul(*stride)?;
                *at += u64::from(before);
                *bytes = bytes.checked_sub(before)?;
                *stride = 0;
            }
        }
        part.instances = 1;
        part.padded = part.vertices;
        Some(part)
    }

    /// Other `vertices` in the same buffers, from the one that is `by` behind
    /// the first of these. None if there are no buffers or not so many bytes.
    pub fn part(mut self, by: i32, vertices: usize) -> Option<Self> {
        let last = self.vertices as u64 - 1;
        let inputs = self.direct.as_mut().filter(|_| self.instances == 1)?;
        let count = usize::from(inputs.count);
        for (at, stride, bytes) in &mut inputs.buffers[..count] {
            // A vertex reads less than a stride.
            let one = u64::from(*bytes) - last * u64::from(*stride);
            let all = (vertices as u64 - 1) * u64::from(*stride) + one;
            *at = at.wrapping_add_signed(i64::from(by) * i64::from(*stride));
            *bytes = u32::try_from(all).ok()?;
        }
        self.vertices = vertices;
        self.padded = vertices;
        Some(self)
    }

    /// The same vertices for a shader that reads some inputs as integers.
    pub fn reading(self, integers: Integers) -> Self {
        Self { integers, ..self }
    }

    pub fn new(vertices: usize, indices: usize, attrs: u8, streams: u8) -> Result<Self, Error> {
        Self::new_instanced(vertices, indices, 1, attrs, 0, streams)
    }

    pub fn new_instanced(
        vertices: usize,
        indices: usize,
        instances: usize,
        attrs: u8,
        inst_mask: u32,
        streams: u8,
    ) -> Result<Self, Error> {
        Self::new_instanced_typed(
            Primitive::Triangles,
            vertices,
            indices,
            if indices > 0 {
                IndexType::U16
            } else {
                IndexType::None
            },
            instances,
            attrs,
            inst_mask,
            streams,
        )
    }

    /// Separate vertices, each of them `attrs` vectors.
    pub fn rows(primitive: Primitive, vertices: usize, attrs: u8) -> Result<Self, Error> {
        if vertices == 0
            || vertices > 3 * super::native::MAX_TRIANGLES
            || !(1..=MAX_ATTRIBUTES).contains(&usize::from(attrs))
        {
            return Err(Error::InvalidExtent);
        }
        Ok(Self {
            primitive,
            vertices,
            indices: 0,
            index_type: IndexType::None,
            instances: 1,
            padded: vertices,
            attrs,
            inst_mask: 0,
            streams: 0,
            integers: Integers::default(),
            compact: None,
            direct: None,
        })
    }

    /// Two vectors for each vertex and two for each instance, with indices of
    /// 16 bits. All of it is in one piece, as `native::Layout` has it.
    pub fn pairs(mesh: super::native::Layout) -> Self {
        Self {
            primitive: Primitive::Triangles,
            vertices: mesh.vertices(),
            indices: mesh.indices(),
            index_type: IndexType::U16,
            instances: mesh.instances(),
            padded: mesh.padded_vertices(),
            attrs: 4,
            inst_mask: 0b1100,
            streams: 1,
            integers: Integers::default(),
            compact: None,
            direct: None,
        }
    }

    /// `indices` or else `vertices` are those of a list of `primitive`.
    #[allow(clippy::too_many_arguments)]
    pub fn new_instanced_typed(
        primitive: Primitive,
        vertices: usize,
        indices: usize,
        index_type: IndexType,
        instances: usize,
        attrs: u8,
        inst_mask: u32,
        streams: u8,
    ) -> Result<Self, Error> {
        if !(1..=MAX_ATTRIBUTES).contains(&usize::from(attrs))
            || usize::from(streams) > MAX_STREAMS
            || instances == 0
            || inst_mask >> attrs != 0
            || (instances == 1 && inst_mask != 0)
            || (indices > 0) != (index_type != IndexType::None)
        {
            return Err(Error::InvalidTarget);
        }
        let vert_attrs = (0..attrs).filter(|s| inst_mask & (1 << s) == 0).count();
        if vert_attrs == 0 {
            return Err(Error::InvalidTarget);
        }
        let max_tris = super::native::MAX_TRIANGLES;
        let corners = primitive.vertices();
        let list = if indices > 0 { indices } else { vertices };
        if !(corners..=index_type.most_vertices()).contains(&vertices)
            || !list.is_multiple_of(corners)
            || list / corners > max_tris / instances
        {
            return Err(Error::InvalidExtent);
        }
        let padded = if instances == 1 {
            vertices
        } else {
            super::native::padded(vertices)
        };
        if instances > 1 {
            if padded > (6 * max_tris) / instances {
                return Err(Error::InvalidExtent);
            }
            let shift = vertices.next_power_of_two().ilog2();
            if shift >= 32 || ((instances - 1) as u64) >= (1u64 << (32 - shift)) {
                return Err(Error::InvalidExtent);
            }
        }
        Ok(Self {
            primitive,
            vertices,
            indices,
            index_type,
            instances,
            padded,
            attrs,
            inst_mask,
            streams,
            integers: Integers::default(),
            compact: None,
            direct: None,
        })
    }

    /// Fetch compact attributes from up to six client buffers instead of one
    /// interleaved stream. Requires a compact layout; supports `u8`/`u16`/`u32`
    /// indexed and non-indexed draws, single- and multi-instance.
    pub fn with_direct(mut self, direct: DirectInputs) -> Result<Self, Error> {
        let Some(c) = self.compact else {
            return Err(Error::InvalidTarget);
        };
        let count = usize::from(direct.count);
        let idx_align = self.index_type.byte_width() as u64;
        if !(1..=MAX_DIRECT_BUFFERS).contains(&count)
            || (self.indices > 0 && idx_align > 1 && !direct.index_offset.is_multiple_of(idx_align))
        {
            return Err(Error::InvalidTarget);
        }
        for (&(_, stride, bytes), &div) in direct.buffers[..count]
            .iter()
            .zip(&direct.divisors[..count])
        {
            if stride == 0 && div != 0 || bytes > u32::MAX - 64 {
                return Err(Error::InvalidExtent);
            }
            if div > 0 && self.instances == 1 {
                return Err(Error::InvalidTarget);
            }
            if div > 1 {
                let eff = self.padded.checked_mul(div as usize);
                if eff.is_none_or(|e| e == 0 || e > u32::MAX as usize) {
                    return Err(Error::InvalidExtent);
                }
            }
        }
        for s in 0..usize::from(self.attrs) {
            let b = usize::from(direct.buffer_of[s]);
            let (_, stride, bytes) = *direct
                .buffers
                .get(b)
                .filter(|_| b < count)
                .ok_or(Error::InvalidTarget)?;
            let div = direct.divisors[b];
            if ((self.inst_mask & (1 << s)) != 0) != (div != 0) {
                return Err(Error::InvalidTarget);
            }
            let elems = if div == 0 {
                self.vertices as u64
            } else {
                ((self.instances - 1) / div as usize) as u64 + 1
            };
            let end = u64::from(c.offsets[s]) + c.formats[s].bytes() as u64;
            let need = (elems - 1) * u64::from(stride) + end;
            // Without a stride all vertices read the same.
            if stride != 0 && end > u64::from(stride)
                || need > u64::from(bytes)
                || c.offsets[s] > u16::MAX - 64
            {
                return Err(Error::InvalidExtent);
            }
        }
        self.direct = Some(direct);
        Ok(self)
    }

    pub fn with_compact(mut self, compact: CompactAttrs) -> Result<Self, Error> {
        if compact.stride == 0 {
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
        self.instances * self.inst_stride()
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
            self.index_offset() + self.indices * self.index_type.byte_width()
        } else if self.instance_bytes() > 0 {
            self.instance_offset() + self.instance_bytes()
        } else {
            self.vertex_bytes()
        }
    }

    pub const fn primitives(self) -> usize {
        let list = if self.indices > 0 {
            self.indices
        } else {
            self.vertices
        };
        list / self.primitive.vertices() * self.instances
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

    /// Vertices that the shader stores outputs for, those between the
    /// instances included.
    pub const fn stored_vertices(&self) -> usize {
        self.padded * self.instances
    }

    /// The encoded number of vertices from one instance to the next, as the
    /// flags of a draw have it.
    pub fn instance_flags(&self) -> u32 {
        if self.instances == 1 {
            0
        } else {
            u32::from(super::native::encode_padded(self.padded)) << 16
        }
    }

    /// What the hardware adds to each index.
    pub fn index_bias(&self) -> i32 {
        self.direct.map_or(0, |d| d.index_bias)
    }

    /// Address of the first index, or zero.
    pub fn index_address(&self, inputs_gpu: u64) -> u64 {
        match &self.direct {
            _ if self.indices == 0 => 0,
            Some(d) if d.absolute_va => d.index_offset,
            Some(d) => inputs_gpu + d.index_offset,
            None => inputs_gpu + self.index_offset() as u64,
        }
    }

    /// Write what the vertex shader reads its inputs through: a table of
    /// buffers with an empty one at the end, and one descriptor for each
    /// input. Returns the bytes of the first table.
    pub fn write_inputs(
        &self,
        inputs_gpu: u64,
        buffers: &mut [u8; MAX_INPUT_BUFFERS_BYTES],
        attributes: &mut [u8; 8 * MAX_ATTRIBUTES],
    ) -> usize {
        // An instanced draw can need two entries for a buffer. The hardware
        // counts entries.
        let multi = self.instances > 1;
        let size = if multi { 32 } else { 16 };
        let mut buffer = |i: usize, va: u64, stride: usize, bytes: usize, divisor: usize| {
            let at = i * size;
            buffers[at..at + size].fill(0);
            let (mode, shift) = if !multi {
                (1, 0)
            } else if divisor == 0 {
                (3, super::native::encode_padded(self.padded))
            } else {
                let step = self.padded * divisor;
                if step.is_power_of_two() {
                    (2, step.trailing_zeros() as u8)
                } else {
                    let (shift, numerator) = super::native::npot(step);
                    word(buffers, at + 16, 32);
                    word(buffers, at + 20, numerator);
                    word(buffers, at + 28, divisor as u32);
                    (4, shift)
                }
            };
            // Buffers start on 64 bytes. The inputs make up for the rest.
            let rest = va & 63;
            double(buffers, at, (va & !63) | mode | (u64::from(shift) << 56));
            word(buffers, at + 8, stride as u32);
            word(buffers, at + 12, (bytes + rest as usize) as u32);
            rest as u32
        };
        let mut input = |slot: usize, format: AttrFormat, buffer: usize, offset: u32| {
            let format = self.integers.format(slot, format);
            word(
                attributes,
                8 * slot,
                format.word0((buffer * size / 16) as u32),
            );
            word(attributes, 8 * slot + 4, offset);
        };
        let attrs = usize::from(self.attrs);
        let count = if let (Some(d), Some(c)) = (&self.direct, &self.compact) {
            let count = usize::from(d.count);
            let base = if d.absolute_va { 0 } else { inputs_gpu };
            let mut rest = [0; MAX_DIRECT_BUFFERS];
            for i in 0..count {
                let (offset, stride, bytes) = d.buffers[i];
                let divisor = d.divisors[i] as usize;
                rest[i] = buffer(i, base + offset, stride as usize, bytes as usize, divisor);
            }
            for slot in 0..attrs {
                let from = usize::from(d.buffer_of[slot]);
                let offset = u32::from(c.offsets[slot]) + rest[from];
                input(slot, c.formats[slot], from, offset);
            }
            count
        } else {
            buffer(0, inputs_gpu, self.stride(), self.vertex_bytes(), 0);
            let instanced = self.inst_attrs() > 0;
            if instanced {
                // A single instance reads the same vectors for all vertices.
                let stride = if multi { self.inst_stride() } else { 0 };
                let va = inputs_gpu + self.instance_offset() as u64;
                buffer(1, va, stride, self.instance_bytes(), 1);
            }
            let mut next = [0u32; 2];
            for slot in 0..attrs {
                let from = usize::from(self.inst_mask & (1 << slot) != 0);
                match &self.compact {
                    Some(c) if from == 0 => {
                        input(slot, c.formats[slot], 0, c.offsets[slot].into());
                    }
                    _ => input(slot, AttrFormat::Rgba32F, from, 16 * next[from]),
                }
                next[from] += 1;
            }
            1 + usize::from(instanced)
        };
        let end = count * size;
        buffers[end..end + 16].fill(0);
        end + 16
    }

    /// Whether a `Record` has room for all inputs and outputs.
    pub const fn fits_record(&self) -> bool {
        self.attrs <= 8 && self.streams <= 6
    }

    /// Fast release bind relocating input fetches to a persistent `inputs_gpu`
    /// buffer and writable VS outputs (positions + varyings) to `outputs_gpu`.
    pub fn bind_split_fast(self, b: &mut Record, gpu: u64, inputs_gpu: u64, outputs_gpu: u64) {
        assert!(self.fits_record());
        let multi = self.instances > 1;
        let base_va = if self.direct.is_some_and(|d| d.absolute_va) {
            0
        } else {
            inputs_gpu
        };
        let index_offset = self
            .direct
            .map_or(self.index_offset() as u64, |d| d.index_offset);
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
            if self.indices > 0 {
                b[233] = (b[233] & !3) | self.index_type.hw_code();
                word(b, 236, self.index_bias() as u32);
                word(b, 244, (self.indices - 1) as u32);
                double(b, 248, base_va + index_offset);
            } else {
                b[233] &= !3;
                word(b, 244, verts - 1);
                double(b, 248, 0);
            }
            // Attribute buffers must start on 64 bytes. Each client buffer
            // is rebased down and its attributes absorb the misalignment.
            let mut misalign = [0u32; MAX_DIRECT_BUFFERS];
            if let Some(d) = self.direct {
                let table = super::VARYING_DATA;
                let count = usize::from(d.count);
                b[table..table + (count + 1) * 16].fill(0);
                for (i, &(offset, stride, bytes)) in d.buffers[..count].iter().enumerate() {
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
                    let format = self.integers.format(s, c.formats[s]);
                    word(b, table + 8 * s, format.word0(u32::from(buffer)));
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
                b[233] = (b[233] & !3) | self.index_type.hw_code();
                word(b, 236, self.index_bias() as u32);
                word(b, 244, (self.indices - 1) as u32);
                double(b, 248, base_va + index_offset);
            } else {
                b[233] &= !3;
                word(b, 244, (self.vertices - 1) as u32);
                double(b, 248, 0);
            }
            // Place instanced attribute buffer table in unused VARYING_DATA (1920..2112),
            // fitting up to 6 * 32-byte Attribute Buffer slots with NPOT continuations,
            // cleanly disjoint from VARYING_BUFFERS (1856..1920) and CLIP_BUFFERS (2112..2240).
            let table = super::VARYING_DATA;
            let attr_table = if self.attrs > 4 {
                EXTENDED_VERTICES
            } else {
                EXTENDED_INPUT
            };
            double(b, 128, gpu + table as u64);
            double(b, 136, gpu + attr_table as u64);
            if let Some(d) = self.direct {
                let count = usize::from(d.count);
                b[table..table + MAX_DIRECT_BUFFERS * 32].fill(0);
                let mut misalign = [0u32; MAX_DIRECT_BUFFERS];
                for i in 0..count {
                    let (offset, stride, bytes) = d.buffers[i];
                    let div = d.divisors[i];
                    let va = base_va + offset;
                    misalign[i] = (va & 63) as u32;
                    let slot = table + 32 * i;
                    let (mode, divisor) = if div == 0 {
                        (3u64, stride_code)
                    } else {
                        let eff = self.padded * div as usize;
                        if eff.is_power_of_two() {
                            (2u64, eff.trailing_zeros() as u8)
                        } else {
                            let (re, numerator) = super::native::npot(eff);
                            word(b, slot + 16, 32); // continuation
                            word(b, slot + 20, numerator);
                            word(b, slot + 28, div);
                            (4u64, re)
                        }
                    };
                    double(b, slot, ((va & !63) | mode) | (u64::from(divisor) << 56));
                    word(b, slot + 8, stride);
                    word(b, slot + 12, bytes + misalign[i]);
                }
                let c = self.compact.expect("direct layout requires compact");
                for s in 0..usize::from(self.attrs) {
                    let buffer = d.buffer_of[s];
                    // Hardware indexes 32-byte Attribute Buffer slots in 16-byte units.
                    let format = self.integers.format(s, c.formats[s]);
                    word(b, attr_table + 8 * s, format.word0(u32::from(buffer) * 2));
                    word(
                        b,
                        attr_table + 8 * s + 4,
                        u32::from(c.offsets[s]) + misalign[usize::from(buffer)],
                    );
                }
            } else {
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
                    let (buf_idx, off, fmt) = if is_inst {
                        let o = i_slot * 16;
                        i_slot += 1;
                        (2u32, o, AttrFormat::Rgba32F)
                    } else if let Some(c) = self.compact {
                        (
                            0u32,
                            u32::from(c.offsets[usize::from(s)]),
                            c.formats[usize::from(s)],
                        )
                    } else {
                        let o = v_slot * 16;
                        v_slot += 1;
                        (0u32, o, AttrFormat::Rgba32F)
                    };
                    let fmt = self.integers.format(usize::from(s), fmt);
                    word(b, attr_table + 8 * usize::from(s), fmt.word0(buf_idx));
                    word(b, attr_table + 8 * usize::from(s) + 4, off);
                }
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

    /// The values of the first inputs, and zeros or vectors behind them.
    fn inputs<T: Copy, const N: usize>(first: [T; N], rest: T) -> [T; MAX_ATTRIBUTES] {
        std::array::from_fn(|i| *first.get(i).unwrap_or(&rest))
    }

    #[test]
    fn a_layout_has_whole_primitives_of_every_kind() {
        let layout = |primitive, vertices, indices, instances| {
            let kind = IndexType::from_byte_width(if indices == 0 { 0 } else { 2 }).unwrap();
            GeneralMeshLayout::new_instanced_typed(
                primitive, vertices, indices, kind, instances, 1, 0, 0,
            )
            .map(GeneralMeshLayout::primitives)
        };
        let most = 1 << 20;
        for (primitive, corners) in [
            (Primitive::Points, 1),
            (Primitive::Lines, 2),
            (Primitive::Triangles, 3),
        ] {
            let bad = Err(Error::InvalidExtent);
            assert_eq!(layout(primitive, corners, 0, 1), Ok(1));
            assert_eq!(layout(primitive, corners - 1, 0, 1), bad);
            assert_eq!(layout(primitive, 5 * corners, 0, 7), Ok(35));
            // The number of vertices does not matter where there are indices.
            assert_eq!(layout(primitive, 7, 4 * corners, 3), Ok(12));
            assert_eq!(layout(primitive, corners - 1, 4 * corners, 1), bad);
            if corners > 1 {
                assert_eq!(layout(primitive, 5 * corners + 1, 0, 1), bad);
                assert_eq!(layout(primitive, 7, 4 * corners - 1, 1), bad);
            }
            assert_eq!(layout(primitive, 7, most * corners, 1), Ok(most));
            assert_eq!(layout(primitive, 7, most * corners / 2 + corners, 2), bad);
        }
    }

    #[test]
    fn direct_inputs_rebase_buffers_and_keep_client_indices() {
        let get = |b: &Record, at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        let get64 = |b: &Record, at: usize| u64::from_le_bytes(b[at..at + 8].try_into().unwrap());
        let compact = CompactAttrs {
            stride: 28,
            formats: inputs(
                [
                    AttrFormat::Rgb32F,
                    AttrFormat::Rg32F,
                    AttrFormat::Rgba8Unorm,
                    AttrFormat::Rgba8Unorm,
                    AttrFormat::Rgba8Unorm,
                    AttrFormat::Rgba32F,
                    AttrFormat::Rgba32F,
                    AttrFormat::Rgba32F,
                ],
                AttrFormat::Rgba32F,
            ),
            offsets: inputs([16, 0, 8, 0, 4, 0, 0, 0], 0),
        };
        let direct = DirectInputs {
            buffers: [
                (0x1004, 28, 99 * 28 + 28),
                (0x9000 + 8, 8, 99 * 8 + 8),
                (0, 0, 0),
                (0, 0, 0),
                (0, 0, 0),
                (0, 0, 0),
            ],
            divisors: [0; MAX_DIRECT_BUFFERS],
            count: 2,
            buffer_of: inputs([0, 0, 0, 1, 1, 0, 0, 0], 0),
            index_offset: 0xa002,
            index_bias: 0,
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
            formats: inputs(
                [
                    AttrFormat::Rgb32F,
                    AttrFormat::Rgba8Snorm,
                    AttrFormat::Rg32F,
                    AttrFormat::Rgba8Unorm,
                    AttrFormat::Rgba8Unorm,
                    AttrFormat::Rgba8Unorm,
                    AttrFormat::Rgba32F,
                    AttrFormat::Rgba32F,
                ],
                AttrFormat::Rgba32F,
            ),
            offsets: inputs([0, 12, 16, 24, 28, 32, 0, 0], 0),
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

    #[test]
    fn an_instance_alone_reads_what_it_reads_among_others() {
        let word =
            |bytes: &[u8], at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        let address = |bytes: &[u8], at: usize| {
            u64::from(word(bytes, at)) | u64::from(word(bytes, at + 4)) << 32
        };
        // Vectors 0 and 3 belong to the vertices, 1 and 2 to the instances.
        let (points, none) = (Primitive::Points, IndexType::None);
        let all = GeneralMeshLayout::new_instanced_typed(points, 101, 0, none, 7, 4, 0b0110, 0);
        let all = all.unwrap();
        const GPU: u64 = 0x0200_0000;
        for number in [0, 1, 6] {
            let one = all.instance(number).unwrap();
            assert_eq!((one.instances, one.vertices, one.padded), (1, 101, 101));
            let mut buffers = [0; MAX_INPUT_BUFFERS_BYTES];
            let mut inputs = [0; 8 * MAX_ATTRIBUTES];
            one.write_inputs(GPU, &mut buffers, &mut inputs);
            let instances = GPU + (101 * 32u64).next_multiple_of(64);
            for (slot, start, stride) in [
                (0, GPU, 32),
                (1, instances + 32 * number as u64, 0),
                (2, instances + 32 * number as u64 + 16, 0),
                (3, GPU + 16, 32),
            ] {
                let input = word(&inputs, 8 * slot);
                assert_eq!(input >> 10, AttrFormat::Rgba32F.word0(0) >> 10);
                let at = 16 * (input & 0x1ff) as usize;
                let pointer = address(&buffers, at);
                assert_eq!((pointer & 63, word(&buffers, at + 8)), (1, stride));
                let offset = u64::from(word(&inputs, 8 * slot + 4));
                assert_eq!((pointer & !63) + offset, start, "input {slot}");
                let end = (pointer & !63) + u64::from(word(&buffers, at + 12));
                assert!(end >= start + 100 * u64::from(stride) + 16);
            }
        }
        assert!(all.instance(8).is_none(), "behind the last one");
    }

    #[test]
    fn integers_keep_their_bits_on_the_way_to_the_shader() {
        use AttrFormat as F;
        let integers = Integers {
            signed: 0b0010,
            unsigned: 0b1100,
        };
        assert_eq!(
            [0, 1, 2, 3, 4].map(|slot| integers.contains(slot)),
            [false, true, true, true, false]
        );
        for (slot, stored, read) in [
            // The CPU puts all numbers into vectors of four floats.
            (0, F::Rgba32F, F::Rgba32F),
            (1, F::Rgba32F, F::Rgba32Sint),
            (2, F::Rgba32F, F::Rgba32Uint),
            // The shader decides about the sign, not the array.
            (1, F::R32Uint, F::R32Sint),
            (2, F::Rgb32Sint, F::Rgb32Uint),
            (3, F::Rg32Uint, F::Rg32Uint),
            // Smaller ones are extended by the sign that they have.
            (1, F::Rgba8Uint, F::Rgba8Uint),
            (2, F::Rg16Sint, F::Rg16Sint),
            (3, F::Rgb10A2Uint, F::Rgb10A2Uint),
            // Floats of a buffer with integers.
            (0, F::R32Uint, F::R32Uint),
        ] {
            assert_eq!(integers.format(slot, stored), read, "input {slot}");
        }

        // Every way of describing the inputs of a draw.
        let expected = [191, 221, 157, 157].map(|id: u32| id << 22 | 1 << 9);
        let word =
            |bytes: &[u8], at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        let gpu = 0x0200_0000;
        let mut record: Record = [0; GEOMETRY_BYTES];
        crate::triangle::bind_general_input_table(&mut record, gpu, 4, integers).unwrap();
        for (slot, expected) in expected.into_iter().enumerate() {
            assert_eq!(word(&record, EXTENDED_INPUT + 8 * slot), expected);
        }
        let mut record: Record = [0; GEOMETRY_BYTES];
        let rows = [[[f32::NAN; 4]; 3]; 4];
        crate::triangle::bind_general_inputs(&mut record, gpu, &rows, integers).unwrap();
        for (slot, expected) in expected.into_iter().enumerate() {
            assert_eq!(word(&record, EXTENDED_INPUT + 8 * slot), expected);
        }
        for instances in [1, 5] {
            let layout = GeneralMeshLayout::new_instanced(3, 0, instances, 4, 0, 1)
                .unwrap()
                .reading(integers);
            let mut buffers = [0; MAX_INPUT_BUFFERS_BYTES];
            let mut inputs = [0; 8 * MAX_ATTRIBUTES];
            layout.write_inputs(gpu, &mut buffers, &mut inputs);
            for (slot, expected) in expected.into_iter().enumerate() {
                assert_eq!(word(&inputs, 8 * slot), expected);
            }
        }
        let layout = GeneralMeshLayout::new_instanced(3, 0, 5, 4, 0, 1).unwrap();
        let mut record: Record = [0; GEOMETRY_BYTES];
        layout
            .reading(integers)
            .bind_split_fast(&mut record, gpu, 2 * gpu, 3 * gpu);
        for (slot, expected) in expected.into_iter().enumerate() {
            assert_eq!(word(&record, EXTENDED_INPUT + 8 * slot), expected);
        }
    }

    #[test]
    fn v7_attr_format_matrix_and_class_masks() {
        const RGB1: u32 = 16;
        const RGBA: u32 = 0;
        let expected: &[(AttrFormat, usize, u32, u32, AttrClass)] = &[
            (AttrFormat::R32F, 4, 167, RGB1, AttrClass::Float),
            (AttrFormat::Rg32F, 8, 175, RGB1, AttrClass::Float),
            (AttrFormat::Rgb32F, 12, 183, RGB1, AttrClass::Float),
            (AttrFormat::Rgba32F, 16, 191, RGBA, AttrClass::Float),
            (AttrFormat::R16F, 2, 199, RGB1, AttrClass::Float),
            (AttrFormat::Rg16F, 4, 207, RGB1, AttrClass::Float),
            (AttrFormat::Rgb16F, 6, 215, RGB1, AttrClass::Float),
            (AttrFormat::Rgba16F, 8, 223, RGBA, AttrClass::Float),
            (AttrFormat::R8Unorm, 1, 163, RGB1, AttrClass::Float),
            (AttrFormat::Rg8Unorm, 2, 171, RGB1, AttrClass::Float),
            (AttrFormat::Rgb8Unorm, 3, 179, RGB1, AttrClass::Float),
            (AttrFormat::Rgba8Unorm, 4, 187, RGBA, AttrClass::Float),
            (AttrFormat::R8Snorm, 1, 99, RGB1, AttrClass::Float),
            (AttrFormat::Rg8Snorm, 2, 107, RGB1, AttrClass::Float),
            (AttrFormat::Rgb8Snorm, 3, 115, RGB1, AttrClass::Float),
            (AttrFormat::Rgba8Snorm, 4, 123, RGBA, AttrClass::Float),
            (AttrFormat::R16Unorm, 2, 164, RGB1, AttrClass::Float),
            (AttrFormat::Rg16Unorm, 4, 172, RGB1, AttrClass::Float),
            (AttrFormat::Rgb16Unorm, 6, 180, RGB1, AttrClass::Float),
            (AttrFormat::Rgba16Unorm, 8, 188, RGBA, AttrClass::Float),
            (AttrFormat::R16Snorm, 2, 100, RGB1, AttrClass::Float),
            (AttrFormat::Rg16Snorm, 4, 108, RGB1, AttrClass::Float),
            (AttrFormat::Rgb16Snorm, 6, 116, RGB1, AttrClass::Float),
            (AttrFormat::Rgba16Snorm, 8, 124, RGBA, AttrClass::Float),
            (AttrFormat::Rgb10A2Unorm, 4, 67, RGBA, AttrClass::Float),
            (AttrFormat::Rgb10A2Snorm, 4, 69, RGBA, AttrClass::Float),
            (AttrFormat::Rgb10A2Uint, 4, 71, RGBA, AttrClass::Uint),
            (AttrFormat::Rgb10A2Sint, 4, 73, RGBA, AttrClass::Sint),
            (AttrFormat::R8Uint, 1, 131, RGB1, AttrClass::Uint),
            (AttrFormat::Rg8Uint, 2, 139, RGB1, AttrClass::Uint),
            (AttrFormat::Rgb8Uint, 3, 147, RGB1, AttrClass::Uint),
            (AttrFormat::Rgba8Uint, 4, 155, RGBA, AttrClass::Uint),
            (AttrFormat::R16Uint, 2, 132, RGB1, AttrClass::Uint),
            (AttrFormat::Rg16Uint, 4, 140, RGB1, AttrClass::Uint),
            (AttrFormat::Rgb16Uint, 6, 148, RGB1, AttrClass::Uint),
            (AttrFormat::Rgba16Uint, 8, 156, RGBA, AttrClass::Uint),
            (AttrFormat::R32Uint, 4, 133, RGB1, AttrClass::Uint),
            (AttrFormat::Rg32Uint, 8, 141, RGB1, AttrClass::Uint),
            (AttrFormat::Rgb32Uint, 12, 149, RGB1, AttrClass::Uint),
            (AttrFormat::Rgba32Uint, 16, 157, RGBA, AttrClass::Uint),
            (AttrFormat::R8Sint, 1, 195, RGB1, AttrClass::Sint),
            (AttrFormat::Rg8Sint, 2, 203, RGB1, AttrClass::Sint),
            (AttrFormat::Rgb8Sint, 3, 211, RGB1, AttrClass::Sint),
            (AttrFormat::Rgba8Sint, 4, 219, RGBA, AttrClass::Sint),
            (AttrFormat::R16Sint, 2, 196, RGB1, AttrClass::Sint),
            (AttrFormat::Rg16Sint, 4, 204, RGB1, AttrClass::Sint),
            (AttrFormat::Rgb16Sint, 6, 212, RGB1, AttrClass::Sint),
            (AttrFormat::Rgba16Sint, 8, 220, RGBA, AttrClass::Sint),
            (AttrFormat::R32Sint, 4, 197, RGB1, AttrClass::Sint),
            (AttrFormat::Rg32Sint, 8, 205, RGB1, AttrClass::Sint),
            (AttrFormat::Rgb32Sint, 12, 213, RGB1, AttrClass::Sint),
            (AttrFormat::Rgba32Sint, 16, 221, RGBA, AttrClass::Sint),
        ];
        assert_eq!(expected.len(), 52);
        for &(fmt, bytes, id, order, class) in expected {
            assert_eq!(fmt.encode(), (bytes, id, order, class), "{fmt:?}");
            assert_eq!(fmt.word0(3), (id << 22) | (order << 10) | (1 << 9) | 3);
        }
        // Rustcraft 12-byte vertex layout: I16×3 @ 0, U8×2 @ 6, U8×4 @ 8.
        let rustcraft = CompactAttrs {
            stride: 12,
            formats: inputs(
                [
                    AttrFormat::Rgb16Sint,
                    AttrFormat::Rg8Uint,
                    AttrFormat::Rgba8Uint,
                    AttrFormat::Rgba32F,
                    AttrFormat::Rgba32F,
                    AttrFormat::Rgba32F,
                    AttrFormat::Rgba32F,
                    AttrFormat::Rgba32F,
                ],
                AttrFormat::Rgba32F,
            ),
            offsets: inputs([0, 6, 8, 0, 0, 0, 0, 0], 0),
        };
        assert_eq!(rustcraft.class_masks(3), (0b001, 0b110));
        assert_eq!(AttrFormat::Rgb16Sint.comp_align(), 2);
        assert_eq!(AttrFormat::Rg8Uint.comp_align(), 1);
        assert_eq!(AttrFormat::Rgb10A2Unorm.comp_align(), 4);
    }

    #[test]
    fn direct_inputs_u32_six_buffers_and_instanced_divisors() {
        let get = |b: &Record, at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        let get64 = |b: &Record, at: usize| u64::from_le_bytes(b[at..at + 8].try_into().unwrap());
        // 5 vertices (NPOT padded=5), 6 indices (U32), 4 instances, 6 distinct buffers:
        // bufs 0..4 per-vertex (div=0), buf 4 div=1 (NPOT), buf 5 div=2 (NPOT cont div=2).
        let compact = CompactAttrs {
            stride: 16,
            formats: inputs(
                [
                    AttrFormat::Rgb32F,
                    AttrFormat::Rgba16F,
                    AttrFormat::Rg8Unorm,
                    AttrFormat::Rgba8Snorm,
                    AttrFormat::Rgba32F,
                    AttrFormat::R16Snorm,
                    AttrFormat::Rgba32F,
                    AttrFormat::Rgba32F,
                ],
                AttrFormat::Rgba32F,
            ),
            offsets: [0; MAX_ATTRIBUTES],
        };
        let direct = DirectInputs {
            buffers: [
                (0x1000, 12, 5 * 12),
                (0x2000, 8, 5 * 8),
                (0x3000, 2, 5 * 2),
                (0x4000, 4, 5 * 4),
                (0x5000, 16, 4 * 16),
                (0x6000, 2, 2 * 2),
            ],
            divisors: [0, 0, 0, 0, 1, 2],
            count: 6,
            buffer_of: inputs([0, 1, 2, 3, 4, 5, 0, 0], 0),
            index_offset: 0x7004,
            index_bias: -3,
            absolute_va: true,
        };
        let layout = GeneralMeshLayout::new_instanced_typed(
            Primitive::Triangles,
            5,
            6,
            IndexType::U32,
            4,
            6,
            0b11_0000,
            0,
        )
        .unwrap()
        .with_compact(compact)
        .unwrap()
        .with_direct(direct)
        .unwrap();
        let mut rec = [0u8; GEOMETRY_BYTES];
        let (gpu, inputs, outputs) = (0x1000_0000u64, 0x2000_0000u64, 0x3000_0000u64);
        layout.bind_split_fast(&mut rec, gpu, inputs, outputs);
        assert_eq!(rec[233] & 3, IndexType::U32.hw_code());
        assert_eq!(get(&rec, 244), 5);
        assert_eq!(get64(&rec, 248), 0x7004);
        let table = super::super::VARYING_DATA;
        assert_eq!(get64(&rec, 128), gpu + table as u64);
        // Per-vertex buffers 0..4 use 1D Modulus (3).
        for i in 0..4 {
            assert_eq!(get64(&rec, table + 32 * i) & 0x3f, 3);
        }
        // Per-instance NPOT buffers 4 (div=1, eff=5) and 5 (div=2, eff=10)
        // write continuations using npot(padded * div) per Mali Bifrost v7.
        let (re1, num1) = super::super::native::npot(5);
        assert_eq!(get64(&rec, table + 32 * 4) & 0x3f, 4);
        assert_eq!((get64(&rec, table + 32 * 4) >> 56) as u8, re1);
        assert_eq!(get(&rec, table + 32 * 4 + 16), 32);
        assert_eq!(get(&rec, table + 32 * 4 + 20), num1);
        assert_eq!(get(&rec, table + 32 * 4 + 28), 1);
        let (re2, num2) = super::super::native::npot(10);
        assert_ne!((re1, num1), (re2, num2));
        assert_eq!(get64(&rec, table + 32 * 5) & 0x3f, 4);
        assert_eq!((get64(&rec, table + 32 * 5) >> 56) as u8, re2);
        assert_eq!(get(&rec, table + 32 * 5 + 16), 32);
        assert_eq!(get(&rec, table + 32 * 5 + 20), num2);
        assert_eq!(get(&rec, table + 32 * 5 + 28), 2);
        // Hardware indexes 32-byte Attribute Buffer slots in 16-byte units.
        for (s, fmt) in compact.formats.iter().enumerate().take(6) {
            assert_eq!(
                get(&rec, EXTENDED_VERTICES + 8 * s),
                fmt.word0((s * 2) as u32)
            );
        }
        // Also check U8 index type.
        let u8_layout = GeneralMeshLayout::new_instanced_typed(
            Primitive::Triangles,
            3,
            3,
            IndexType::U8,
            1,
            1,
            0,
            0,
        )
        .unwrap();
        let mut rec_u8 = [0u8; GEOMETRY_BYTES];
        u8_layout.bind_split_fast(&mut rec_u8, gpu, inputs, outputs);
        assert_eq!(rec_u8[233] & 3, IndexType::U8.hw_code());
    }
}
