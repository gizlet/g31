//! A bounded, non-indexed, single-instance JM triangle list.
//!
//! Only the linked XY/UV and XYZW + UV + RGBA layouts are eligible.
//! The caller must also prove the linked shader uses neither IDs nor
//! primitive expansion, and validate BO roles against the submission graph.
use super::{
    EXTENDED_INPUT, EXTENDED_VERTICES, FS, FS_PUSH, GEOMETRY_BYTES, INPUT, INPUT_BUFFER, OUTPUT,
    POSITIONS, TILER_JOB, VARYING_BUFFERS, VARYING_DATA, VERTICES, VS, VS_PUSH, double, end, vec4,
    word,
};
use crate::{
    Error, JobHeader, JobType,
    raster::{Primitive, RasterState},
};

/// Application-side batching limit, not a hardware counter width.
pub const MAX_TRIANGLES: usize = 64;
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
    streams: usize,
}
type Record = [u8; GEOMETRY_BYTES];

fn get(b: &Record, at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
fn ptr(b: &Record, at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

impl Layout {
    /// One smooth stream uses a packed XYUV input. Two streams use
    /// three interleaved vec4s with UV expanded to (u,v,0,1).
    pub fn new(vertices: usize, streams: usize) -> Result<Self, Error> {
        if !(3..=MAX_VERTICES).contains(&vertices) || !vertices.is_multiple_of(3) {
            return Err(Error::InvalidExtent);
        }
        if !matches!(streams, 1 | 2) {
            return Err(Error::InvalidTarget);
        }
        Ok(Self { vertices, streams })
    }
    pub fn vertices(self) -> usize {
        self.vertices
    }
    pub fn streams(self) -> usize {
        self.streams
    }
    pub fn stride(self) -> usize {
        if self.streams == 1 { 16 } else { 48 }
    }
    fn span(self) -> usize {
        (self.vertices * 16).next_multiple_of(64)
    }
    pub fn position_offset(self) -> usize {
        (self.vertices * self.stride()).next_multiple_of(64)
    }
    pub fn varying_offset(self, index: usize) -> Option<usize> {
        (index < self.streams).then(|| self.position_offset() + (index + 1) * self.span())
    }
    pub fn bytes(self) -> usize {
        self.position_offset() + (self.streams + 1) * self.span()
    }

    /// The slice begins at the arena, never at the containing BO's base.
    /// Validate the entire triangle before modifying any vertex.
    pub fn write_triangle(
        self,
        out: &mut [u8],
        index: usize,
        vertices: [Vertex; 3],
    ) -> Result<(), Error> {
        if out.len() < self.bytes() {
            return Err(Error::Truncated);
        }
        if index >= self.vertices / 3 {
            return Err(Error::InvalidExtent);
        }
        if vertices.iter().any(|v| {
            v.position
                .iter()
                .chain(&v.uv)
                .chain(&v.color)
                .any(|n| !n.is_finite())
        }) {
            return Err(Error::InvalidTarget);
        }
        for (i, v) in vertices.into_iter().enumerate() {
            let at = (3 * index + i) * self.stride();
            let [u, t] = v.uv;
            if self.streams == 1 {
                vec4(out, at, [v.position[0], v.position[1], u, t]);
            } else {
                vec4(out, at, v.position);
                vec4(out, at + 16, [u, t, 0., 1.]);
                vec4(out, at + 32, v.color);
            }
        }
        Ok(())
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
    fn check_template(self, b: &Record, gpu: u64, arena: u64) -> Result<(), Error> {
        let vs = JobHeader::decode(b)?;
        let tiler = JobHeader::decode(&b[TILER_JOB..])?;
        if vs.kind != JobType::Vertex
            || tiler.kind != JobType::Tiler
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
        let limit = arena + self.bytes() as u64;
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
        let ext = self.streams == 2;
        let table = if ext { EXTENDED_INPUT } else { INPUT };
        if get(b, VS + 12) != ((self.streams as u32 + 1) << 16) | attrs as u32
            || get(b, FS + 12) >> 16 != self.streams as u32
            || ptr(b, 112) != gpu + VS_PUSH as u64
            || ptr(b, 120) != gpu + VS as u64
            || ptr(b, 376) != gpu + FS as u64
            || (ptr(b, 368) != 0 && ptr(b, 368) != gpu + FS_PUSH as u64)
            || ptr(b, 128) != gpu + INPUT_BUFFER as u64
            || ptr(b, 136) != gpu + table as u64
            || ptr(b, 144) != gpu + VARYING_BUFFERS as u64
            || ptr(b, 400) != ptr(b, 144)
            || ptr(b, 152) != gpu + OUTPUT as u64
            || ptr(b, 408) != gpu + (OUTPUT + 8) as u64
            || ptr(b, 336) != gpu + POSITIONS as u64
        {
            return Err(Error::InvalidAddress);
        }
        let input = if ext { EXTENDED_VERTICES } else { VERTICES };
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
        for slot in 0..=self.streams {
            let desc = VARYING_BUFFERS + slot * 16;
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
        let terminator = VARYING_BUFFERS + (self.streams + 1) * 16;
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
        let original = if self.streams == 1 {
            VERTICES
        } else {
            EXTENDED_VERTICES
        };
        double(b, INPUT_BUFFER, arena.unwrap_or(gpu + original as u64) | 1);
        word(b, INPUT_BUFFER + 12, n * self.stride() as u32);
        for slot in 0..=self.streams {
            let ptr = if let Some(addr) = arena {
                addr + (self.position_offset() + slot * self.span()) as u64
            } else if slot == 0 {
                gpu + POSITIONS as u64
            } else {
                gpu + (VARYING_DATA + (slot - 1) * 64) as u64
            };
            let desc = VARYING_BUFFERS + slot * 16;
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
        self.check_template(b, geometry, arena)?;
        self.relocate(b, geometry, Some(arena));
        Ok(())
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
        let ext = self.streams == 2;
        state.validate_vertex_inputs()?;
        if state.primitive != Primitive::Triangles
            || state.primitive_id != 0
            || state.instance_id != 0
            || state.flat_integer.is_some()
            || state.texel_extent.is_some()
            || state.position_z.is_some() != ext
            || state.colors.is_some() != ext
            || state.uv.is_none()
        {
            return Err(Error::InvalidTarget);
        }
        let mut expected = *b;
        self.relocate(&mut expected, geometry, None);
        self.check_template(&expected, geometry, arena)?;
        state.validate_primitive(&expected, size, false)?;
        self.relocate(&mut expected, geometry, Some(arena));
        if expected != *b {
            return Err(Error::InvalidJob);
        }
        Ok(())
    }
}
