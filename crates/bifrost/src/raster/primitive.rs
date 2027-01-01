//! JM primitive and fixed-function fields, checked both on the original
//! record and on a chain whose later tiler contexts have been discarded.
use super::{CLIP_DEPTH, Error, MAX_LINE_WIDTH, MAX_POINT_SIZE, Primitive, RasterState};
use crate::{
    double, end,
    triangle::{
        CLIP_BUFFERS, EXTENDED_INPUT, EXTENDED_VERTICES, GEOMETRY_BYTES, POINT_SIZE, POSITIONS,
        VARYING_BUFFERS, VARYING_DATA, VS, VS_PUSH,
    },
    word,
};

/// Descriptors of a viewport together with a scissor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    pub descriptor: [u32; 8],
    /// Scale and offset of x, y and depth, for the vertex shader.
    pub transform: [u32; 6],
    /// Winding and culling, for the draw.
    pub flags: u32,
}

fn ptr(b: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(b[offset..offset + 8].try_into().unwrap())
}
fn get(b: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(b[offset..offset + 4].try_into().unwrap())
}

// Only the GS passthrough has an external push bank. The CPU image
// still contains the original viewport and four projection constants.
// Restore its internal pointer in a private copy *after* validating the
// relocation so all normal primitive/MRT checks still apply. Provenance
// and the producer of the 64-byte record belong to the submission graph.
pub(super) fn original_push(
    b: &[u8; GEOMETRY_BYTES],
    vs_push: u64,
) -> Result<[u8; GEOMETRY_BYTES], Error> {
    let base = ptr(b, 120)
        .checked_sub(VS as u64)
        .ok_or(Error::InvalidAddress)?;
    let stop = end(base, GEOMETRY_BYTES as u64, 64)?;
    let push_end = end(vs_push, 64, 64)?;
    if ptr(b, 112) != vs_push {
        return Err(Error::InvalidAddress);
    }
    if base < push_end && vs_push < stop {
        return Err(Error::Overlap);
    }
    if get(b, VS + 48) != (3 << 13) | (5 << 15)
        || [1., MAX_POINT_SIZE, -32768., 32768.]
            .iter()
            .enumerate()
            .any(|(i, v)| get(b, VS_PUSH + 24 + 4 * i) != v.to_bits())
    {
        return Err(Error::InvalidUniform);
    }
    let mut original = *b;
    double(&mut original, 112, base + VS_PUSH as u64);
    Ok(original)
}

fn layout(b: &[u8; GEOMETRY_BYTES]) -> Result<(u64, usize, usize, bool), Error> {
    let base = ptr(b, 120).checked_sub(448).ok_or(Error::InvalidAddress)?;
    end(base, GEOMETRY_BYTES as u64, 64)?;
    let streams = (get(b, 524) >> 16) as usize;
    let count = (get(b, 460) >> 16) as usize;
    if streams > 6 || !(streams + 1..=streams + 2).contains(&count) {
        return Err(Error::InvalidTarget);
    }
    let size = count == streams + 2;
    let table = if size || streams >= 3 || streams != 0 && ptr(b, 144) == base + CLIP_BUFFERS as u64
    {
        CLIP_BUFFERS
    } else if streams == 0 {
        800
    } else {
        VARYING_BUFFERS
    };
    if ptr(b, 144) != base + table as u64
        || ptr(b, 152) != base + 840
        || ptr(b, 376) != base + 512
        || ptr(b, 400) != if streams == 0 { 0 } else { base + table as u64 }
        || ptr(b, 408) != if streams == 0 { 0 } else { base + 848 }
    {
        return Err(Error::InvalidAddress);
    }
    if size && ptr(b, 112) != base + VS_PUSH as u64 {
        return Err(Error::InvalidAddress);
    }
    for slot in 0..count {
        // A varying has floats or words.
        let (at, formats, stride) = if slot == 0 {
            (POSITIONS, [94 << 22; 2], 16)
        } else if size && slot + 1 == count {
            (POINT_SIZE, [199 << 22; 2], 2)
        } else {
            let formats = [false, true].map(crate::triangle::output_format);
            (VARYING_DATA + (slot - 1) * 64, formats, 16)
        };
        let format = ptr(b, 840 + slot * 8);
        if !formats
            .map(|f| u64::from(f) | slot as u64)
            .contains(&format)
            || ptr(b, table + slot * 16) != (base + at as u64) | 1
            || get(b, table + slot * 16 + 8) != stride
        {
            return Err(Error::InvalidAddress);
        }
    }
    Ok((base, table, count, size))
}

impl RasterState {
    pub(super) fn check_primitive(&self) -> Result<(), Error> {
        let max = match self.primitive {
            Primitive::Points => MAX_POINT_SIZE,
            Primitive::Lines => MAX_LINE_WIDTH,
            Primitive::Triangles => 1.,
        };
        if !(1.0..=max).contains(&self.primitive_size)
            || self.programmable_point_size && self.primitive != Primitive::Points
        {
            return Err(Error::InvalidTarget);
        }
        if let Some(bias) = self.depth_bias
            && (self.primitive != Primitive::Triangles
                || !bias.factor.is_finite()
                || !(2. * bias.units).is_finite()
                || !bias.clamp.is_finite())
        {
            return Err(Error::InvalidTarget);
        }
        Ok(())
    }

    pub(super) fn point_origin_max_y(&self) -> bool {
        // Max Y is the lower edge in a top-down presentation buffer.
        self.primitive == Primitive::Points && (self.point_coord_lower_left ^ !self.flip_y)
    }

    pub(super) fn patch_primitive(
        &self,
        b: &mut [u8; GEOMETRY_BYTES],
        size: [u32; 2],
        msaa: bool,
    ) -> Result<(), Error> {
        let n = self.primitive.vertices() as u32;
        let line = self.primitive == Primitive::Lines;
        let first = line || self.first_provoking;
        let array_size = self.programmable_point_size;
        let mut width = u64::from(self.primitive_size.to_bits());
        if n != 3 {
            let (base, table, count, writes) = layout(b)?;
            if ptr(b, 112) != base + VS_PUSH as u64 {
                return Err(Error::InvalidAddress);
            }
            if array_size && !writes {
                return Err(Error::InvalidTarget);
            }
            if array_size {
                width = base + POINT_SIZE as u64;
            }
            let stride = get(b, 776);
            let external = ptr(b, 136) == base + EXTENDED_INPUT as u64
                && ptr(b, 768) != ((base + EXTENDED_VERTICES as u64) | 1);
            if !(matches!(stride, 16 | 32 | 48) || stride == 64 && external)
                || stride != 16 * (get(b, 460) & 0xffff)
            {
                return Err(Error::InvalidStride);
            }
            let mut bytes = n * stride;
            if external {
                // A GPU-expanded stream starts on an arbitrary float4
                // boundary inside its first 64-byte address block.
                let skip = get(b, EXTENDED_INPUT + 4);
                if skip >= 64
                    || !skip.is_multiple_of(1 << stride.trailing_zeros())
                    || ptr(b, 768) & 63 != 1
                    || (0..stride / 16).any(|i| {
                        ptr(b, EXTENDED_INPUT + 8 * i as usize)
                            != (191 << 22) | (1 << 9) | (u64::from(skip + 16 * i) << 32)
                    })
                {
                    return Err(Error::InvalidStride);
                }
                bytes += skip;
                let gpu = ptr(b, 768) & !63;
                let stop = end(gpu, bytes.into(), 64)?;
                if gpu < base + GEOMETRY_BYTES as u64 && base < stop {
                    return Err(Error::Overlap);
                }
            }
            word(b, 780, bytes);
            for i in 0..count {
                let stride = if writes && i + 1 == count { 2 } else { 16 };
                word(b, table + i * 16 + 12, n * stride);
            }
        }
        for at in [32, 224, 244] {
            word(b, at, n - 1);
        }
        word(
            b,
            232,
            self.primitive as u32
                | (u32::from(array_size) << 12)
                | (u32::from(first) << 15)
                | (3 << 16)
                | (6 << 26),
        );
        double(b, 256, width);
        // Bifrost lines always set PRIMITIVE.first_provoking_vertex.
        // Only lines select the actual end using DRAW.flat_shading_vertex.
        b[321] = (b[321] & !1) | u8::from(line && self.first_provoking);
        let bias = self.depth_bias.unwrap_or_default();
        // Scale units for fixed-point depth (D24), per pan_cmdstream.c.
        word(b, 532, (2. * bias.units).to_bits());
        word(b, 536, bias.factor.to_bits());
        word(b, 540, bias.clamp.to_bits());
        let flags = (get(b, 548) & 0x0fff_ffff)
            | ((u32::from(self.depth_bias.is_some()) * 3) << 28)
            | (u32::from(line && !msaa && !self.rectangular_lines) << 30);
        word(b, 548, flags);
        b[531] = (b[531] & !8) | (u8::from(self.point_origin_max_y()) << 3);
        self.patch_window(b, size);
        Ok(())
    }

    /// What the viewport and the scissor of a draw mean for its descriptors.
    pub fn window(&self, size: [u32; 2]) -> Window {
        self.window_at(size, self.viewport, self.scissor, self.depth_range)
    }

    /// The same for a draw with other ones.
    pub fn window_at(
        &self,
        size: [u32; 2],
        viewport: Option<[i32; 4]>,
        scissor: Option<[i32; 4]>,
        [near, far]: [f32; 2],
    ) -> Window {
        let full = [0, 0, size[0] as i32, size[1] as i32];
        let vp = viewport.unwrap_or(full);
        let sc = scissor.unwrap_or(full);
        let mut corners = [0u32; 2];
        let mut transform = [0u32; 6];
        let mut empty = false;
        for i in 0..2 {
            let min = vp[i].max(sc[i]).max(0);
            let max = vp[i]
                .saturating_add(vp[i + 2])
                .min(sc[i].saturating_add(sc[i + 2]))
                .min(full[i + 2]);
            if min >= max {
                empty = true;
            } else {
                corners[0] |= (min as u32) << (i * 16);
                corners[1] |= ((max - 1) as u32) << (i * 16);
            }
            let scale = vp[i + 2] as f32 * 0.5;
            let signed_scale = if i == 1 && self.flip_y { -scale } else { scale };
            transform[i * 2] = signed_scale.to_bits();
            transform[i * 2 + 1] = (vp[i] as f32 + scale).to_bits();
        }
        if empty {
            corners = [0; 2];
        }
        let polygon = self.primitive == Primitive::Triangles;
        let flags = (u32::from(self.front_ccw) << 5)
            | (u32::from(polygon && (self.cull_front || empty)) << 6)
            | (u32::from(polygon && (self.cull_back || empty)) << 7);
        // Face culling does not discard points or lines. For an empty
        // viewport/scissor, put every vertex past the far clip plane.
        // This suppresses stencil and depth writes as well as color.
        let depth = if empty && !polygon {
            transform[4] = 0;
            transform[5] = 2f32.to_bits();
            [0., 1.]
        } else {
            transform[4] = ((far - near) * 0.5).to_bits();
            transform[5] = ((near + far) * 0.5).to_bits();
            [near.min(far), near.max(far)]
        };
        Window {
            descriptor: [
                f32::NEG_INFINITY.to_bits(),
                f32::NEG_INFINITY.to_bits(),
                f32::INFINITY.to_bits(),
                f32::INFINITY.to_bits(),
                depth[0].to_bits(),
                depth[1].to_bits(),
                corners[0],
                corners[1],
            ],
            transform,
            flags,
        }
    }

    /// Fast scissor-only patch for a cloned Triangles record sharing its
    /// predecessor's VS_PUSH, RSD, and viewport transform.
    pub fn patch_scissor(&self, b: &mut [u8; GEOMETRY_BYTES], size: [u32; 2]) {
        let window = self.window(size);
        b[320] = (b[320] & !0xe0) | window.flags as u8;
        word(b, 728, window.descriptor[6]);
        word(b, 732, window.descriptor[7]);
    }

    /// Patch the six viewport/depth-range words (`VS_PUSH[0..6]`) in a freshly
    /// computed vertex push buffer to match [`Self::patch_window`]. Cloned and
    /// baked-replay draws that recompute vertex push constants via `push_into`
    /// without re-running `apply_linked` must call this so `flip_y`, custom
    /// viewports, and custom depth ranges are preserved.
    pub fn patch_vs_push(&self, vs_push: &mut [u32], size: [u32; 2]) {
        if let Some(words) = vs_push.first_chunk_mut() {
            *words = self.window(size).transform;
        }
    }

    fn patch_window(&self, b: &mut [u8; GEOMETRY_BYTES], size: [u32; 2]) {
        let window = self.window(size);
        for (i, value) in window.transform.into_iter().enumerate() {
            word(b, VS_PUSH + 4 * i, value);
        }
        b[320] = (b[320] & !0xe0) | window.flags as u8;
        for (i, &value) in window.descriptor.iter().enumerate().skip(4) {
            word(b, 704 + 4 * i, value);
        }
    }

    /// Verify the primitive and its vertex outputs before submission.
    /// Sample coverage and shader resource addresses are checked separately.
    pub fn validate_primitive(
        &self,
        b: &[u8; GEOMETRY_BYTES],
        size: [u32; 2],
        writes_point_size: bool,
    ) -> Result<(), Error> {
        self.validate_raster(size, true)?;
        let (base, table, count, writes) = layout(b)?;
        let n = self.primitive.vertices() as u32;
        if writes != writes_point_size
            || get(b, 36) != 0x28000000
            || get(b, 228) != 0x28000000
            || get(b, 40) != 5 << 26
            || get(b, 64) != 3
            || ptr(b, 68) != 0
            || crate::occlusion::check_fields(b).is_err()
            || ptr(b, 324) != 0
            || get(b, 236) != 0
            || get(b, 240) != 0
            || ptr(b, 248) != 0
            || ptr(b, 336) != base + POSITIONS as u64
            || get(b, 544) & CLIP_DEPTH != CLIP_DEPTH
            || get(b, 548) & 0x0ffc_0000 != 0
            || (0..count).any(|slot| {
                let offset = table + slot * 16;
                get(b, offset + 12) != n * get(b, offset + 8)
            })
            || b[table + 16 * count..table + 16 * (count + 1)]
                .iter()
                .any(|&v| v != 0)
        {
            return Err(Error::InvalidJob);
        }
        let mut expected = *b;
        self.patch_primitive(&mut expected, size, get(b, 544) & (1 << 16) != 0)?;
        if expected != *b {
            return Err(Error::InvalidJob);
        }
        Ok(())
    }

    /// Verify a geometry-shader draw whose original VS push bank is
    /// selected or depth-clipped on the GPU using the indirect count.
    pub fn validate_primitive_with_push(
        &self,
        b: &[u8; GEOMETRY_BYTES],
        size: [u32; 2],
        writes_point_size: bool,
        vs_push: u64,
    ) -> Result<(), Error> {
        self.validate_primitive(&original_push(b, vs_push)?, size, writes_point_size)
    }
}
