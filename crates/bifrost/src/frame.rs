//! V7 fragment-only clear passes with up to eight color targets, a combined
//! depth/stencil target and a common sample count. Partial clears that need
//! old tile contents must use a separate draw or preload pass.

use crate::{Error, JobType, MAX_COLORS, Samples, TileLayout, double, end, single, word};

pub const MAX_CLEAR_BYTES: usize = 64 + 128 + 64 + 64 * MAX_COLORS + 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// Bytes per pixel row.
    Linear { pitch: u32 },
    /// Bytes per logical row as advertised to WSI. The descriptor stores
    /// sixteen times this number, the pitch of a row of 16x16 tiles.
    UTiled { pitch: u32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Surface {
    pub gpu: u64,
    /// Bytes resident from gpu onward, including all sample planes.
    pub bytes: u64,
    pub layout: Layout,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Plane {
    gpu: u64,
    size: u64,
    block: u32,
    row: u32,
    step: u32,
}

impl Layout {
    pub(crate) fn checked(
        self,
        width: u32,
        height: u32,
        cpp: u32,
    ) -> Result<(u32, u32, u32), Error> {
        if !(1..=65536).contains(&width) || !(1..=65536).contains(&height) {
            return Err(Error::InvalidExtent);
        }
        if !matches!(cpp, 1 | 2 | 4 | 8 | 16) {
            return Err(Error::InvalidTarget);
        }
        let (block, pitch, rows, scale) = match self {
            Self::Linear { pitch } => (2, pitch, height, 1),
            Self::UTiled { pitch } => {
                if !pitch.is_multiple_of(16 * cpp) {
                    return Err(Error::InvalidStride);
                }
                (1, pitch, height.div_ceil(16), 16)
            }
        };
        if pitch < width * cpp || !pitch.is_multiple_of(64) {
            return Err(Error::InvalidStride);
        }
        let row = pitch.checked_mul(scale).ok_or(Error::InvalidStride)?;
        let step = row.checked_mul(rows).ok_or(Error::InvalidStride)?;
        Ok((block, row, step))
    }

    /// Byte offset of a pixel in the first sample plane, for transfers and
    /// independent readback. x and y start at the first stored texel.
    pub fn offset(self, extent: [u32; 2], cpp: u32, xy: [u32; 2]) -> Result<u32, Error> {
        let [width, height] = extent;
        let [x, y] = xy;
        let (_, row, _) = self.checked(width, height, cpp)?;
        if x >= width || y >= height {
            return Err(Error::InvalidExtent);
        }
        Ok(match self {
            Self::Linear { .. } => y * row + x * cpp,
            Self::UTiled { .. } => {
                let mut morton = 0;
                for shift in 0..4 {
                    let quadrant = ((x ^ y) >> shift & 1) | ((y >> shift & 1) << 1);
                    morton |= quadrant << (2 * shift);
                }
                (y / 16) * row + (x / 16 * 256 + morton) * cpp
            }
        })
    }
}

impl Surface {
    fn plane(self, extent: [u32; 2], cpp: u32, samples: Samples) -> Result<Plane, Error> {
        let (block, row, step) = self.layout.checked(extent[0], extent[1], cpp)?;
        let size = u64::from(step) * samples as u64;
        end(self.gpu, size, 64)?;
        if size > self.bytes {
            return Err(Error::InvalidAddress);
        }
        Ok(Plane {
            gpu: self.gpu,
            size,
            block,
            row,
            step,
        })
    }
}

impl Plane {
    fn encode(self, buffer: &mut [u8]) {
        double(buffer, 0, self.gpu);
        word(buffer, 8, self.row);
        word(buffer, 12, self.step);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Color {
    /// Clear bytes are always supplied in logical r,g,b,a order.
    Rgba8([u8; 4]),
    Bgra8([u8; 4]),
    Raw32(u32),
    Raw64([u32; 2]),
    Raw128([u32; 4]),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Target {
    pub surface: Surface,
    pub clear: Color,
    /// Resolve normalized samples to one plane. Otherwise write each
    /// sample into its own plane, separated by the surface stride.
    pub resolve: bool,
}

impl Color {
    fn cpp(self) -> u32 {
        match self {
            Self::Raw128(_) => 16,
            Self::Raw64(_) => 8,
            _ => 4,
        }
    }
    fn fields(self) -> (u32, u32, u32, [u32; 4]) {
        const RGBA: u32 = 0x688;
        const BGRA: u32 = 0x60a;
        match self {
            Self::Rgba8(bytes) => (1, 19, RGBA, [u32::from_le_bytes(bytes); 4]),
            Self::Bgra8(bytes) => (1, 19, BGRA, [u32::from_le_bytes(bytes); 4]),
            Self::Raw32(x) => (34, 3, RGBA, [x; 4]),
            Self::Raw64([x, y]) => (35, 5, RGBA, [x, y, x, y]),
            Self::Raw128(words) => (36, 7, RGBA, words),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Depth {
    D16(f32),
    D24S8(f32, u8),
    D32(f32),
}

#[derive(Debug, Clone, Copy)]
pub struct ClearPass<'a> {
    pub extent: [u32; 2],
    pub samples: Samples,
    pub colors: &'a [Target],
    pub depth: Option<(Surface, Depth)>,
}

/// Attachment positions are physical render-target numbers. A hole has a
/// disabled RT descriptor and consumes no tile memory or backing address.
#[derive(Debug, Clone, Copy)]
pub struct MrtPass<'a> {
    pub extent: [u32; 2],
    pub samples: Samples,
    pub colors: &'a [Option<Target>],
    pub depth: Option<(Surface, Depth)>,
}

fn frame_length(count: usize, depth: bool, color: bool) -> Result<usize, Error> {
    if count > MAX_COLORS || (!color && !depth) {
        return Err(Error::InvalidTarget);
    }
    Ok(64 + 128 + 64 * (usize::from(depth) + count.max(1)) + 256)
}

impl ClearPass<'_> {
    pub fn encoded_len(&self) -> Result<usize, Error> {
        frame_length(
            self.colors.len(),
            self.depth.is_some(),
            !self.colors.is_empty(),
        )
    }

    /// Encode one complete JS0 packet without touching the caller's image
    /// on failure. The sample table follows the variable length RT array.
    pub fn encode(&self, job_gpu: u64, output: &mut [u8]) -> Result<usize, Error> {
        self.encode_pass(job_gpu, None, output)
    }

    /// Build the JS0 consumer of a JS1 polygon list. The tiler allocation
    /// includes the referenced heap descriptor and must remain resident
    /// until writeback. The caller validates the matching geometry chain.
    pub fn encode_for_tiler(
        &self,
        job_gpu: u64,
        tiler_gpu: u64,
        output: &mut [u8],
    ) -> Result<usize, Error> {
        self.encode_pass(job_gpu, Some(tiler_gpu), output)
    }

    fn encode_pass(
        &self,
        job_gpu: u64,
        tiler: Option<u64>,
        output: &mut [u8],
    ) -> Result<usize, Error> {
        self.encoded_len()?;
        let mut slots = [None; MAX_COLORS];
        for (slot, &rt) in slots.iter_mut().zip(self.colors) {
            *slot = Some(rt);
        }
        MrtPass {
            extent: self.extent,
            samples: self.samples,
            colors: &slots[..self.colors.len()],
            depth: self.depth,
        }
        .encode_pass(job_gpu, tiler, output)
    }
}

impl MrtPass<'_> {
    pub fn encoded_len(&self) -> Result<usize, Error> {
        frame_length(
            self.colors.len(),
            self.depth.is_some(),
            self.colors.iter().take(MAX_COLORS).any(Option::is_some),
        )
    }

    pub fn encode(&self, job_gpu: u64, output: &mut [u8]) -> Result<usize, Error> {
        self.encode_pass(job_gpu, None, output)
    }

    pub fn encode_for_tiler(
        &self,
        job_gpu: u64,
        tiler_gpu: u64,
        output: &mut [u8],
    ) -> Result<usize, Error> {
        self.encode_pass(job_gpu, Some(tiler_gpu), output)
    }

    fn encode_pass(
        &self,
        job_gpu: u64,
        tiler: Option<u64>,
        output: &mut [u8],
    ) -> Result<usize, Error> {
        let len = self.encoded_len()?;
        let out = output.get_mut(..len).ok_or(Error::Truncated)?;
        let mut ranges = [(0u64, 0u64); MAX_COLORS + 3];
        ranges[0] = (job_gpu, end(job_gpu, len as u64, 64)?);
        let mut used = 1;
        if let Some(context) = tiler {
            let last = end(context, crate::TILER_BYTES as u64, 64)?;
            if context < ranges[0].1 && job_gpu < last {
                return Err(Error::Overlap);
            }
            ranges[1] = (context, last);
            used += 1;
        }
        let mut retain = |plane: Plane| {
            let last = plane.gpu + plane.size;
            if ranges[..used]
                .iter()
                .any(|&(start, stop)| plane.gpu < stop && start < last)
            {
                return Err(Error::Overlap);
            }
            ranges[used] = (plane.gpu, last);
            used += 1;
            Ok(())
        };
        let mut widths = [0; MAX_COLORS];
        for (slot, rt) in self.colors.iter().enumerate() {
            widths[slot] = rt.map_or(0, |t| t.clear.cpp() as u8);
        }
        let tile = TileLayout::select(&widths, self.samples)?;
        let count = self.colors.len().max(1) as u32;
        let mut image = [0; MAX_CLEAR_BYTES];
        let b = &mut image[..len];
        let layered = if self.samples == Samples::One { 0 } else { 3 };
        let mut zs_flags = 1 << 16;
        let mut z = 0.0;
        let mut base = 192;
        if let Some((surface, depth)) = self.depth {
            let (internal, format, cpp, depth_value, stencil) = match depth {
                Depth::D16(v) => (0, 1, 2, v, 0),
                // Stencil rides the ZS store. No separate S plane is enabled.
                Depth::D24S8(v, s) => (1, 5, 4, v, s),
                Depth::D32(v) => (2, 14, 4, v, 0),
            };
            if !(0.0..=1.0).contains(&depth_value) {
                return Err(Error::InvalidTarget);
            }
            let plane = surface.plane(self.extent, cpp, self.samples)?;
            retain(plane)?;
            z = depth_value;
            zs_flags = (1 << 21) | (1 << 18) | (internal << 16) | u32::from(stencil);
            word(
                b,
                base + 12,
                format | (plane.block << 4) | (layered << 8) | (1 << 10),
            );
            plane.encode(&mut b[base + 16..base + 32]);
            base += 64;
        }
        for i in 0..count as usize {
            let pos = base + i * 64;
            let Some(rt) = self.colors.get(i).copied().flatten() else {
                // Use the end of tile memory for an unbound slot, with
                // all write enables and addresses zero. v7 requires a
                // nonzero block format even on the depth-only dummy RT.
                word(b, pos, (1 << 26) | tile.color_bytes);
                word(b, pos + 4, 1 << 8);
                continue;
            };
            let (mode, samples) = if rt.resolve {
                if self.samples == Samples::One
                    || !matches!(rt.clear, Color::Rgba8(_) | Color::Bgra8(_))
                {
                    return Err(Error::InvalidSamples);
                }
                (1, Samples::One)
            } else {
                (layered, self.samples)
            };
            let plane = rt.surface.plane(self.extent, rt.clear.cpp(), samples)?;
            retain(plane)?;
            let (internal, format, swizzle, lanes) = rt.clear.fields();
            word(b, pos, (internal << 26) | tile.offset[i]);
            // Write even clean tiles. Dithering is enabled in the output
            // conversion. The clear values are already in tile precision.
            word(
                b,
                pos + 4,
                (1 << 31)
                    | (swizzle << 16)
                    | (1 << 15)
                    | (mode << 12)
                    | (plane.block << 8)
                    | (format << 3)
                    | 1,
            );
            plane.encode(&mut b[pos + 32..pos + 48]);
            for (lane, packed) in lanes.into_iter().enumerate() {
                word(b, pos + 48 + lane * 4, packed);
            }
        }
        let x = self.extent[0] - 1;
        let y = self.extent[1] - 1;
        single(JobType::Fragment, b);
        word(b, 36, (x >> 4) | ((y >> 4) << 16));
        let tag = 1 | (u64::from(self.depth.is_some()) << 1) | (u64::from(count - 1) << 2);
        double(b, 40, (job_gpu + 64) | tag);
        let samples_at = len - 256;
        double(b, 80, job_gpu + samples_at as u64);
        word(b, 96, x | y << 16);
        word(b, 104, x | y << 16);
        word(b, 108, tile.fb_word(count, self.samples));
        word(b, 112, zs_flags);
        word(b, 116, z.to_bits());
        double(b, 120, tiler.unwrap_or(0));
        b[samples_at..].copy_from_slice(&self.samples.locations());
        out.copy_from_slice(b);
        Ok(len)
    }
}
