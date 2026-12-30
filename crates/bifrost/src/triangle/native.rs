//! Non-IDVS v7 indexed triangles. The vertex shader runs once per
//! vertex in the declared range and per instance. Only the tiler reads
//! the compact index list. The caller checks shader IDs, BO ownership
//! and inter-record aliases, and rebases all indices and inputs to zero.
use super::{
    EXTENDED_INPUT, FOUR_VERTICES, FS, GEOMETRY_BYTES, INPUT_BUFFER, POSITIONS, VARYING_BUFFERS,
    VARYING_DATA, double, end, list, vec4, word,
};
use crate::{
    Error,
    raster::{Primitive, RasterState},
};

pub const MAX_TRIANGLES: usize = 1 << 20;
// Bound sparse index spans and both writable arrays even when the
// number of rasterized triangles is small.
const MAX_PADDED: usize = 6 * MAX_TRIANGLES;
const ROW: usize = 32;
/// The old inline input payload is inactive after relocation. Slot 2
/// must be even for the NPOT continuation at 3. Slot 4 terminates it.
pub const TABLE: usize = FOUR_VERTICES;
const _: () = assert!(TABLE.is_multiple_of(32) && TABLE + 5 * 16 <= EXTENDED_INPUT);
type Record = [u8; GEOMETRY_BYTES];
type Row = [[f32; 4]; 2];

/// The CPU needs only the input prefix. All address bounds, including
/// the two writable streams, use the full GPU arena length.
#[derive(Clone, Copy)]
pub struct Staged<'a> {
    pub inputs: &'a [u8],
    pub arena_bytes: usize,
}

impl<'a> From<&'a [u8]> for Staged<'a> {
    fn from(inputs: &'a [u8]) -> Self {
        Self {
            inputs,
            arena_bytes: inputs.len(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    vertices: usize,
    indices: usize,
    instances: usize,
    padded: usize,
}

/// Vertices from one instance to the next in what a vertex shader stores.
// Mesa pan_encoder.h pan_padded_vertex_count. Above 19, choose a
// representable stride from the leading four bits. Non-IDVS uses the
// actual range, without the additional four-vertex IDVS alignment.
pub fn padded(n: usize) -> usize {
    match n {
        0..10 => n,
        10..20 => n.next_multiple_of(2),
        _ => {
            let shift = n.ilog2() - 3;
            let size = match n >> shift {
                8 => 9,
                9 => 10,
                10 | 11 => 12,
                12 | 13 => 14,
                _ => 16,
            };
            size << shift
        }
    }
}

// A v7 padded field encodes (2*P+1)<<R in 3+5 bits.
pub(super) fn encode_padded(value: usize) -> u8 {
    let r = value.trailing_zeros();
    let p = value >> (r + 1);
    debug_assert!(r < 32 && p < 8);
    (r as u8) | ((p as u8) << 5)
}

// Mesa pan_compute_npot_divisor. Hardware restores the implicit high
// bit of the 32-bit numerator and applies the one-bit correction E.
pub(super) fn npot(divisor: usize) -> (u8, u32) {
    let r = divisor.ilog2();
    let d = divisor as u64;
    let rounded = (1u64 << (32 + r)) + d / 2;
    let e = u8::from(rounded % d > d / 2);
    ((r as u8) | (e << 5), ((rounded / d) - (1 << 31)) as u32)
}

impl Layout {
    /// Counts describe one index list shared by every instance.
    pub fn new(vertices: usize, indices: usize, instances: usize) -> Result<Self, Error> {
        if !(3..=usize::from(u16::MAX)).contains(&vertices)
            || !indices.is_multiple_of(3)
            || indices == 0
            || instances == 0
            || indices / 3 > MAX_TRIANGLES / instances
        {
            return Err(Error::InvalidExtent);
        }
        let padded = if instances == 1 {
            vertices
        } else {
            padded(vertices)
        };
        if padded > MAX_PADDED / instances {
            return Err(Error::InvalidExtent);
        }
        Ok(Self {
            vertices,
            indices,
            instances,
            padded,
        })
    }
    pub fn vertices(self) -> usize {
        self.vertices
    }
    pub fn indices(self) -> usize {
        self.indices
    }
    pub fn instances(self) -> usize {
        self.instances
    }
    pub fn padded_vertices(self) -> usize {
        self.padded
    }
    /// IDVS requires different instances to fall on distinct 64-byte cache lines
    /// for 16-byte positions (`padded` must be a multiple of 4 when instanced).
    pub fn idvs_aligned(self) -> bool {
        self.instances == 1 || self.padded.is_multiple_of(4)
    }
    pub fn vertex_offset(self) -> usize {
        0
    }
    pub fn instance_offset(self) -> usize {
        (ROW * self.vertices).next_multiple_of(64)
    }
    pub fn index_offset(self) -> usize {
        self.instance_offset() + (ROW * self.instances).next_multiple_of(64)
    }
    pub fn position_offset(self) -> usize {
        self.input_bytes().next_multiple_of(64)
    }
    pub fn input_bytes(self) -> usize {
        self.index_offset() + self.indices * 2
    }
    fn output(self) -> usize {
        self.padded * self.instances * 16
    }
    pub fn varying_offset(self) -> usize {
        self.position_offset() + self.output().next_multiple_of(64)
    }
    pub fn output_bytes(self) -> usize {
        2 * self.output().next_multiple_of(64)
    }
    pub fn bytes(self) -> usize {
        self.varying_offset() + self.output().next_multiple_of(64)
    }

    /// Write only real inputs. Positions and normals are XYZ1. Instance
    /// attributes consume the two vec4s in the same order as slots 2 and 3.
    pub fn write(
        self,
        out: &mut [u8],
        vertices: &[Row],
        instances: &[Row],
        indices: &[u16],
    ) -> Result<(), Error> {
        if out.len() < self.bytes() {
            return Err(Error::Truncated);
        }
        self.write_inputs(out, vertices, instances, indices)
    }

    /// Write a staging prefix without allocating CPU mirrors for GPU output.
    pub fn write_inputs(
        self,
        out: &mut [u8],
        vertices: &[Row],
        instances: &[Row],
        indices: &[u16],
    ) -> Result<(), Error> {
        if out.len() < self.input_bytes() {
            return Err(Error::Truncated);
        }
        if vertices.len() != self.vertices
            || instances.len() != self.instances
            || indices.len() != self.indices
        {
            return Err(Error::InvalidExtent);
        }
        if indices.iter().any(|&i| usize::from(i) >= self.vertices)
            || vertices.iter().flatten().any(|v| v[3] != 1.)
            || vertices
                .iter()
                .chain(instances)
                .flatten()
                .flatten()
                .any(|x| !x.is_finite())
        {
            return Err(Error::InvalidTarget);
        }
        for (start, rows) in [(0, vertices), (self.instance_offset(), instances)] {
            for (i, [a, b]) in rows.iter().enumerate() {
                vec4(out, start + i * ROW, *a);
                vec4(out, start + i * ROW + 16, *b);
            }
        }
        for (i, n) in indices.iter().enumerate() {
            let off = self.index_offset() + i * 2;
            out[off..off + 2].copy_from_slice(&n.to_le_bytes());
        }
        Ok(())
    }

    fn data(self, gpu: u64, arena: u64, staged: Staged<'_>) -> Result<(), Error> {
        let data = staged.inputs;
        if staged.arena_bytes < self.bytes()
            || data.len() < self.input_bytes()
            || data.len() > staged.arena_bytes
        {
            return Err(Error::Truncated);
        }
        let limit = end(arena, staged.arena_bytes as u64, 64)?;
        let stop = end(gpu, GEOMETRY_BYTES as u64, 64)?;
        if arena < stop && gpu < limit {
            return Err(Error::Overlap);
        }
        for (at, n, xyz) in [
            (0, self.vertices, true),
            (self.instance_offset(), self.instances, false),
        ] {
            for (i, &bytes) in data[at..at + n * ROW].as_chunks::<4>().0.iter().enumerate() {
                let x = f32::from_le_bytes(bytes);
                if !x.is_finite() || xyz && i % 4 == 3 && x != 1. {
                    return Err(Error::InvalidTarget);
                }
            }
        }
        let at = self.index_offset();
        if data[at..at + self.indices * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .any(|&x| usize::from(u16::from_le_bytes(x)) >= self.vertices)
        {
            return Err(Error::InvalidTarget);
        }
        Ok(())
    }

    fn template(self, b: &Record, gpu: u64, arena: u64) -> Result<(), Error> {
        list::Layout::four_attributes(3)?.check_template(b, gpu, arena, self.bytes())?;
        crate::occlusion::validate(b, None)?;
        if b[FS + 8..FS + 12] != [0; 4] || b[352..368] != [0; 16] {
            return Err(Error::InvalidTarget);
        }
        Ok(())
    }

    fn patch(self, b: &mut Record, gpu: u64, arena: u64) {
        self.patch_split(b, gpu, arena, arena + self.position_offset() as u64);
    }

    fn patch_split(self, b: &mut Record, gpu: u64, inputs_gpu: u64, outputs_gpu: u64) {
        // pan_jm.c jm_launch_draw: graphics workgroups are (1,N,I).
        // Both jobs launch the same real vertex count. Padding is a
        // memory stride and never contributes an invocation or index.
        let multi = self.instances > 1;
        let shift = if multi {
            self.vertices.next_power_of_two().ilog2()
        } else {
            32
        };
        let invocation = (self.vertices - 1) as u64 | (((self.instances - 1) as u64) << shift);
        let stride = if multi { encode_padded(self.padded) } else { 0 };
        for base in [0, super::TILER_JOB] {
            word(b, base + 32, invocation as u32);
            word(b, base + 36, 2 << 28 | shift << 22);
        }
        b[66] = stride;
        b[322] = stride;
        b[233] |= 2; // PRIMITIVE.index_type = UINT16, no restart.
        word(b, 244, self.indices as u32 - 1);
        double(b, 248, inputs_gpu + self.index_offset() as u64);
        double(b, 128, gpu + TABLE as u64);
        b[TABLE..TABLE + 3 * 64].fill(0);
        let form = if multi { 3 } else { 1 };
        double(b, TABLE, inputs_gpu | form | (u64::from(stride) << 56));
        word(b, TABLE + 8, ROW as u32);
        word(b, TABLE + 12, (self.vertices * ROW) as u32);
        let (mode, divisor) = if !multi {
            (1, 0)
        } else if self.padded.is_power_of_two() {
            (2, self.padded.trailing_zeros() as u8)
        } else {
            let (re, numerator) = npot(self.padded);
            word(b, TABLE + 48, 32); // continuation, unscaled API divisor 1
            word(b, TABLE + 52, numerator);
            word(b, TABLE + 60, 1);
            (4, re)
        };
        double(
            b,
            TABLE + 32,
            (inputs_gpu + self.instance_offset() as u64) | mode | (u64::from(divisor) << 56),
        );
        word(b, TABLE + 40, if multi { ROW as u32 } else { 0 });
        word(b, TABLE + 44, (self.instances * ROW) as u32);
        for i in 0..4 {
            word(
                b,
                EXTENDED_INPUT + 8 * i,
                (191 << 22) | (1 << 9) | if i < 2 { 0 } else { 2 },
            );
            word(b, EXTENDED_INPUT + 8 * i + 4, ((i % 2) * 16) as u32);
        }
        let out_stride = self.output().next_multiple_of(64) as u64;
        for (i, addr) in [outputs_gpu, outputs_gpu + out_stride]
            .into_iter()
            .enumerate()
        {
            let desc = VARYING_BUFFERS + 16 * i;
            double(b, desc, addr | 1);
            word(b, desc + 12, self.output() as u32);
        }
        double(b, 336, outputs_gpu);
    }

    /// Release-mode fast bind allowing multiple draws in one JS1 chain to share
    /// a single immutable vertex/instance/index input slice while writing
    /// per-draw `(positions, varyings)` to disjoint output regions.
    pub fn bind_split_fast(self, b: &mut Record, gpu: u64, inputs_gpu: u64, outputs_gpu: u64) {
        self.patch_split(b, gpu, inputs_gpu, outputs_gpu);
    }

    /// Bind a four-input single-triangle template. Chained records keep
    /// the original job links, dependencies, and shared tiler context.
    pub fn bind(self, b: &mut Record, gpu: u64, arena: u64, data: &[u8]) -> Result<(), Error> {
        self.bind_staged(b, gpu, arena, data.into())
    }

    /// Bind a template using separately staged vertex, instance and index inputs.
    pub fn bind_staged(
        self,
        b: &mut Record,
        gpu: u64,
        arena: u64,
        data: Staged<'_>,
    ) -> Result<(), Error> {
        self.data(gpu, arena, data)?;
        self.template(b, gpu, arena)?;
        self.patch(b, gpu, arena);
        Ok(())
    }

    /// Fast release bind for pre-validated IndexedMesh records.
    pub fn bind_staged_fast(self, b: &mut Record, gpu: u64, arena: u64) {
        self.patch(b, gpu, arena);
    }

    /// Fast release bind using Bifrost v7 IDVS (`MALI_JOB_TYPE_INDEXED_VERTEX`):
    /// collapses the Vertex + Tiler job pair in `b[0..448]` into a single
    /// 384-byte Indexed Vertex Job at `b[0..384]` and configures VS RSD for
    /// split Position (`pos_va`) + Varying (`var_va`) shading.
    pub fn bind_idvs_fast(self, b: &mut Record, gpu: u64, arena: u64, pos_va: u64, var_va: u64) {
        self.patch(b, gpu, arena);
        let vdraw: [u8; 128] = b[64..192].try_into().unwrap();
        b.copy_within(super::TILER_JOB..super::TILER_JOB + 256, 0);
        b[256..384].copy_from_slice(&vdraw);
        b[384..448].fill(0);
        // Header: Index=1, Type=IndexedVertex (10), Is64b=1, no dependencies.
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
        // Secondary = Varying VS (preloads r61, r62, FAU), both 32-per-thread.
        double(b, super::VS, pos_va);
        word(b, super::VS + 16, (2 << 12) | (2 << 14));
        let preload = u32::from_le_bytes(b[super::VS + 48..super::VS + 52].try_into().unwrap());
        word(b, super::VS + 48, preload | (1 << 10) | (1 << 11));
        word(b, super::VS + 52, preload);
        double(b, super::VS + 56, var_va);
    }

    pub fn validate(
        self,
        state: &RasterState,
        b: &Record,
        size: [u32; 2],
        gpu: u64,
        arena: u64,
        data: &[u8],
    ) -> Result<(), Error> {
        self.validate_staged(state, b, size, gpu, arena, data.into())
    }

    /// Check the same descriptors and GPU spans as a complete arena.
    pub fn validate_staged(
        self,
        state: &RasterState,
        b: &Record,
        size: [u32; 2],
        gpu: u64,
        arena: u64,
        data: Staged<'_>,
    ) -> Result<(), Error> {
        self.data(gpu, arena, data)?;
        state.validate_vertex_inputs()?;
        if state.primitive != Primitive::Triangles
            || state.position_z.is_none()
            || state.position_w.is_some()
            || state.primitive_id != 0
            || state.instance_id != 0
            || state.flat_integer.is_some()
            || state.texel_extent.is_some()
            || state.uv.is_some()
            || state.colors.is_some()
        {
            return Err(Error::InvalidTarget);
        }
        let mut old = *b;
        for at in [32, 224, 244] {
            word(&mut old, at, 2);
        }
        for at in [36, 228] {
            word(&mut old, at, 0x2800_0000);
        }
        old[66] = 0;
        old[322] = 0;
        old[233] &= !7;
        double(&mut old, 248, 0);
        double(&mut old, 128, gpu + INPUT_BUFFER as u64);
        for i in 0..4 {
            word(&mut old, EXTENDED_INPUT + 8 * i, (191 << 22) | (1 << 9));
            word(&mut old, EXTENDED_INPUT + 8 * i + 4, (i * 16) as u32);
        }
        for (i, offset) in [POSITIONS, VARYING_DATA].into_iter().enumerate() {
            let desc = VARYING_BUFFERS + i * 16;
            double(&mut old, desc, (gpu + offset as u64) | 1);
            word(&mut old, desc + 12, 48);
        }
        double(&mut old, 336, gpu + POSITIONS as u64);
        self.template(&old, gpu, arena)?;
        state.validate_primitive(&old, size, false)?;
        self.patch(&mut old, gpu, arena);
        if old != *b {
            return Err(Error::InvalidJob);
        }
        Ok(())
    }
}
