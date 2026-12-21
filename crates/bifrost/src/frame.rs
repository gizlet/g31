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
    /// Bifrost v7 16x16 superblock AFBC with 8x8 tiled headers.
    AfbcTiled { ytr: bool },
}

/// Bifrost v7 AFBC Tiled (16x16 superblocks, 8x8 tiled headers) allocation and
/// descriptor parameters for a single-sample 32-bit surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AfbcTiledLayout {
    /// Superblock columns rounded to 8-superblock tiles (FBD Header Row Stride).
    pub row_stride: u32,
    /// Texture `Surface With Stride` row stride in bytes (`row_stride * 128`).
    pub tex_row_stride: u32,
    /// Offset in bytes from Header VA to Body VA (4096-byte aligned).
    pub body_offset: u32,
    /// Total required bytes (`body_offset + worst_case_body_bytes`).
    pub total_bytes: u32,
}

pub fn afbc_tiled_layout(extent: [u32; 2], cpp: u32) -> Result<AfbcTiledLayout, Error> {
    let [width, height] = extent;
    if !(1..=16384).contains(&width) || !(1..=16384).contains(&height) {
        return Err(Error::InvalidExtent);
    }
    if cpp != 4 {
        return Err(Error::InvalidTarget);
    }
    let sb_x = width.div_ceil(16).next_multiple_of(8);
    let sb_y = height.div_ceil(16).next_multiple_of(8);
    if sb_x > 8191 {
        return Err(Error::InvalidStride);
    }
    let blocks = sb_x.checked_mul(sb_y).ok_or(Error::InvalidStride)?;
    let body_offset = blocks
        .checked_mul(16)
        .and_then(|n| n.checked_next_multiple_of(4096))
        .ok_or(Error::InvalidStride)?;
    let body_bytes = blocks
        .checked_mul(16 * 16 * cpp)
        .ok_or(Error::InvalidStride)?;
    let total_bytes = body_offset
        .checked_add(body_bytes)
        .ok_or(Error::InvalidStride)?;
    let tex_row_stride = sb_x.checked_mul(128).ok_or(Error::InvalidStride)?;
    Ok(AfbcTiledLayout {
        row_stride: sb_x,
        tex_row_stride,
        body_offset,
        total_bytes,
    })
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
    afbc: Option<(u32, bool)>,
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
            Self::AfbcTiled { .. } => return Err(Error::InvalidTarget),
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
            Self::AfbcTiled { .. } => return Err(Error::InvalidTarget),
        })
    }
}

impl Surface {
    fn plane(self, extent: [u32; 2], cpp: u32, samples: Samples) -> Result<Plane, Error> {
        if let Layout::AfbcTiled { ytr } = self.layout {
            if samples != Samples::One {
                return Err(Error::InvalidSamples);
            }
            let afbc = afbc_tiled_layout(extent, cpp)?;
            let size = u64::from(afbc.total_bytes);
            end(self.gpu, size, 4096)?;
            if size > self.bytes {
                return Err(Error::InvalidAddress);
            }
            return Ok(Plane {
                gpu: self.gpu,
                size,
                block: 13,
                row: afbc.row_stride,
                step: afbc.total_bytes,
                afbc: Some((afbc.body_offset, ytr)),
            });
        }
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
            afbc: None,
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
        self.encode_pass(job_gpu, None, output, true)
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
        self.encode_pass(job_gpu, Some(tiler_gpu), output, true)
    }

    /// Build a JS0 consumer that keeps the in-tile Z/S buffer and clear value
    /// without emitting the 64-byte ZS/CRC extension or writing Z/S to DRAM.
    pub fn encode_for_tiler_transient_depth(
        &self,
        job_gpu: u64,
        tiler_gpu: u64,
        output: &mut [u8],
    ) -> Result<usize, Error> {
        self.encode_pass(job_gpu, Some(tiler_gpu), output, false)
    }

    fn encode_pass(
        &self,
        job_gpu: u64,
        tiler: Option<u64>,
        output: &mut [u8],
        store_zs: bool,
    ) -> Result<usize, Error> {
        frame_length(
            self.colors.len(),
            self.depth.is_some() && store_zs,
            !self.colors.is_empty(),
        )?;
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
        .encode_pass(job_gpu, tiler, output, store_zs)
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
        self.encode_pass(job_gpu, None, output, true)
    }

    pub fn encode_for_tiler(
        &self,
        job_gpu: u64,
        tiler_gpu: u64,
        output: &mut [u8],
    ) -> Result<usize, Error> {
        self.encode_pass(job_gpu, Some(tiler_gpu), output, true)
    }

    fn encode_pass(
        &self,
        job_gpu: u64,
        tiler: Option<u64>,
        output: &mut [u8],
        store_zs: bool,
    ) -> Result<usize, Error> {
        let emit_zs = self.depth.is_some() && store_zs;
        let len = frame_length(
            self.colors.len(),
            emit_zs,
            self.colors.iter().take(MAX_COLORS).any(Option::is_some),
        )?;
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
        let layered = if self.samples == Samples::One { 0 } else { 3 };
        let mut zs_flags = 1 << 16;
        let mut z = 0.0;
        let mut depth_store: Option<(Plane, u32)> = None;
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
            z = depth_value;
            if store_zs {
                let plane = surface.plane(self.extent, cpp, self.samples)?;
                retain(plane)?;
                zs_flags = (1 << 21) | (1 << 18) | (internal << 16) | u32::from(stencil);
                depth_store = Some((plane, format));
            } else {
                // Keep in-tile Z/S buffer and clear values without a ZS/CRC extension.
                // Z Write Enable must stay clear: without the extension there is
                // no ZS writeback target, and the tile unit would unload Z/S to
                // whatever address it last held (garbage after a GPU power cycle).
                zs_flags = (internal << 16) | u32::from(stencil);
            }
        }
        let mut color_planes: [Option<(Target, Plane, u32)>; MAX_COLORS] = [None; MAX_COLORS];
        for (i, slot) in color_planes.iter_mut().enumerate().take(count as usize) {
            let Some(rt) = self.colors.get(i).copied().flatten() else {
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
            *slot = Some((rt, plane, mode));
        }
        // All validation passed; write directly into `out` without a 1 KiB
        // intermediate stack buffer or extra copy.
        let samples_at = len - 256;
        out[..samples_at].fill(0);
        let mut base = 192;
        if let Some((plane, format)) = depth_store {
            word(
                out,
                base + 12,
                format | (plane.block << 4) | (layered << 8) | (1 << 10),
            );
            if let Some((body_offset, _)) = plane.afbc {
                double(out, base + 16, plane.gpu);
                word(out, base + 24, plane.row);
                double(out, base + 32, plane.gpu + u64::from(body_offset));
            } else {
                plane.encode(&mut out[base + 16..base + 32]);
            }
            base += 64;
        }
        for (i, entry) in color_planes.iter().enumerate().take(count as usize) {
            let pos = base + i * 64;
            let Some((rt, plane, mode)) = *entry else {
                // Use the end of tile memory for an unbound slot, with
                // all write enables and addresses zero. v7 requires a
                // nonzero block format even on the depth-only dummy RT.
                word(out, pos, (1 << 26) | tile.color_bytes);
                word(out, pos + 4, 1 << 8);
                continue;
            };
            let (internal, format, swizzle, lanes) = rt.clear.fields();
            word(out, pos, (internal << 26) | tile.offset[i]);
            // Write even clean tiles. Dithering is enabled in the output
            // conversion. The clear values are already in tile precision.
            word(
                out,
                pos + 4,
                (1 << 31)
                    | (swizzle << 16)
                    | (1 << 15)
                    | (mode << 12)
                    | (plane.block << 8)
                    | (format << 3)
                    | 1,
            );
            if let Some((body_offset, ytr)) = plane.afbc {
                double(out, pos + 16, plane.gpu);
                word(out, pos + 24, plane.row);
                word(out, pos + 28, u32::from(ytr) << 17);
                double(out, pos + 32, plane.gpu + u64::from(body_offset));
                word(out, pos + 40, 0);
            } else {
                plane.encode(&mut out[pos + 32..pos + 48]);
            }
            for (lane, packed) in lanes.into_iter().enumerate() {
                word(out, pos + 48 + lane * 4, packed);
            }
        }
        let x = self.extent[0] - 1;
        let y = self.extent[1] - 1;
        single(JobType::Fragment, out);
        word(out, 36, (x >> 4) | ((y >> 4) << 16));
        let tag = 1 | (u64::from(emit_zs) << 1) | (u64::from(count - 1) << 2);
        double(out, 40, (job_gpu + 64) | tag);
        double(out, 80, job_gpu + samples_at as u64);
        word(out, 96, x | y << 16);
        word(out, 104, x | y << 16);
        word(out, 108, tile.fb_word(count, self.samples));
        word(out, 112, zs_flags);
        word(out, 116, z.to_bits());
        double(out, 120, tiler.unwrap_or(0));
        out[samples_at..].copy_from_slice(self.samples.locations_ref());
        Ok(len)
    }
}

/// Bifrost v7 Transaction Elimination (CRC) + Empty Tile Elimination binding
/// for RT0 inside a single-RT depth framebuffer descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Crc {
    pub gpu: u64,
    pub row_stride: u32,
    pub bytes: u64,
    /// When true, compare computed/empty tile CRCs against the previous pass's
    /// CRC buffer and elide DRAM writeback for matching tiles.
    pub read: bool,
}

/// Compute `(row_stride, total_bytes)` for a Bifrost v7 16x16-tile CRC buffer
/// aligned to 32x32 meta-tiles (8 bytes per 16x16 tile).
pub fn crc_layout(extent: [u32; 2]) -> Result<(u32, u32), Error> {
    let [width, height] = extent;
    if !(1..=65536).contains(&width) || !(1..=65536).contains(&height) {
        return Err(Error::InvalidExtent);
    }
    let tx = width
        .div_ceil(32)
        .checked_mul(2)
        .ok_or(Error::InvalidExtent)?;
    let ty = height
        .div_ceil(32)
        .checked_mul(2)
        .ok_or(Error::InvalidExtent)?;
    let row_stride = tx.checked_mul(8).ok_or(Error::InvalidStride)?;
    let size = row_stride.checked_mul(ty).ok_or(Error::InvalidStride)?;
    Ok((row_stride, size))
}

/// Bifrost v7 Empty Tile Elimination sentinel CRC hash for a single cleared
/// render target (RT0). Bit 63 is 0 (hardware sets bit 63 for non-empty tiles)
/// and bit 62 is 1 so zero-initialized CRC buffers never match.
pub fn crc_clear_color(clear: Color) -> u64 {
    const PRIMES: [u64; 4] = [16381, 16369, 16363, 16361];
    let (_, _, _, lanes) = clear.fields();
    let mut hash = 0u64;
    for (prime, lane) in PRIMES.into_iter().zip(lanes) {
        hash ^= prime * u64::from(lane);
    }
    (1u64 << 62) | ((hash & ((1u64 << 46) - 1)) << 16)
}

/// Patch an encoded single-RT depth FBD (`length >= 576`, `Has ZS CRC Extension`
/// set) to enable v7 CRC Transaction Elimination and Empty Tile Elimination.
pub fn apply_crc(frame: &mut [u8], extent: [u32; 2], clear: Color, crc: Crc) -> Result<(), Error> {
    let (row_stride, size) = crc_layout(extent)?;
    if crc.row_stride != row_stride || crc.bytes < u64::from(size) {
        return Err(Error::InvalidStride);
    }
    end(crc.gpu, u64::from(size), 64)?;
    if frame.len() < 576 {
        return Err(Error::Truncated);
    }
    let zs_flags = u32::from_le_bytes(frame[112..116].try_into().unwrap());
    if zs_flags & (1 << 21) == 0 {
        return Err(Error::InvalidTarget);
    }
    let mut flags = (zs_flags & !(0xf << 28)) | (1 << 31) | (1 << 29);
    if crc.read {
        flags |= (1 << 30) | (1 << 28);
    }
    word(frame, 112, flags);
    const BASE: usize = 192;
    double(frame, BASE, crc.gpu);
    word(frame, BASE + 8, crc.row_stride);
    let w3 = u32::from_le_bytes(frame[BASE + 12..BASE + 16].try_into().unwrap());
    word(frame, BASE + 12, w3 & !(7 << 11));
    double(frame, BASE + 48, crc_clear_color(clear));
    Ok(())
}

/// Restrict a Bifrost v7 fragment job's inclusive 16×16 tile execution range
/// (`[min_tile, max_tile]`). Safe when neither color nor depth is cleared by
/// the FBD (i.e. `ColorLoad::Keep` with preserved/absent depth) and every draw
/// in the pass is bounded within the tile box; untouched tiles retain their
/// existing Linear, U-Tiled, or fixed-slot AFBC-Tiled contents in DRAM.
pub fn set_fragment_tile_bounds(
    frame: &mut [u8],
    extent: [u32; 2],
    min_tile: [u32; 2],
    max_tile: [u32; 2],
) -> Result<(), Error> {
    if frame.len() < crate::CLEAR_BYTES || extent[0] == 0 || extent[1] == 0 {
        return Err(Error::InvalidExtent);
    }
    let last_x = (extent[0] - 1) >> 4;
    let last_y = (extent[1] - 1) >> 4;
    if min_tile[0] > max_tile[0]
        || max_tile[0] > last_x
        || min_tile[1] > max_tile[1]
        || max_tile[1] > last_y
    {
        return Err(Error::InvalidExtent);
    }
    word(frame, 32, min_tile[0] | (min_tile[1] << 16));
    word(frame, 36, max_tile[0] | (max_tile[1] << 16));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_fragment_tile_bounds_patches_tile_range_and_validates() {
        let mut frame = [0u8; crate::CLEAR_BYTES];
        set_fragment_tile_bounds(&mut frame, [864, 272], [24, 0], [27, 2]).unwrap();
        assert_eq!(u32::from_le_bytes(frame[32..36].try_into().unwrap()), 24);
        assert_eq!(
            u32::from_le_bytes(frame[36..40].try_into().unwrap()),
            27 | (2 << 16)
        );
        assert!(set_fragment_tile_bounds(&mut frame, [864, 272], [28, 0], [27, 2]).is_err());
        assert!(set_fragment_tile_bounds(&mut frame, [864, 272], [0, 0], [54, 0]).is_err());
    }

    #[test]
    fn crc_layout_aligns_to_32x32_metatiles() {
        assert_eq!(crc_layout([640, 480]).unwrap(), (320, 9600));
        assert_eq!(crc_layout([1, 1]).unwrap(), (16, 32));
        assert_eq!(crc_layout([33, 33]).unwrap(), (32, 128));
    }

    #[test]
    fn crc_clear_color_sets_bit62_clears_bit63_and_differs_by_color() {
        let a = crc_clear_color(Color::Rgba8([0, 0, 0, 0]));
        let b = crc_clear_color(Color::Rgba8([104, 138, 170, 255]));
        assert_eq!(a >> 62, 1);
        assert_eq!(b >> 62, 1);
        assert_eq!(a & 0xffff, 0);
        assert_eq!(b & 0xffff, 0);
        assert_ne!(a, b);
    }

    #[test]
    fn transient_depth_never_enables_zs_writeback_without_an_extension() {
        let color = Target {
            surface: Surface {
                gpu: 64 << 20,
                bytes: 640 * 4 * 480,
                layout: Layout::Linear { pitch: 640 * 4 },
            },
            clear: Color::Rgba8([0, 0, 0, 255]),
            resolve: false,
        };
        let depth = (
            Surface {
                gpu: 68 << 20,
                bytes: 640 * 4 * 480,
                layout: Layout::Linear { pitch: 640 * 4 },
            },
            Depth::D24S8(1.0, 7),
        );
        let mut buf = [0u8; 576];
        ClearPass {
            extent: [640, 480],
            samples: Samples::One,
            colors: &[color],
            depth: Some(depth),
        }
        .encode_for_tiler_transient_depth(40 << 20, 44 << 20, &mut buf)
        .unwrap();
        // FBD pointer: no ZS/CRC extension.
        assert_eq!(u64::from_le_bytes(buf[40..48].try_into().unwrap()) & 2, 0);
        let flags = u32::from_le_bytes(buf[112..116].try_into().unwrap());
        // D24 kept in tile with its stencil clear value; no Z/S write-back,
        // no ZS/CRC extension, no preload/unload.
        assert_eq!(flags, (1 << 16) | 7);
    }

    #[test]
    fn apply_crc_patches_v7_fbd_without_clobbering_zs_words() {
        let extent = [640, 480];
        let color = Target {
            surface: Surface {
                gpu: 64 << 20,
                bytes: 640 * 4 * 480,
                layout: Layout::Linear { pitch: 640 * 4 },
            },
            clear: Color::Rgba8([104, 138, 170, 255]),
            resolve: false,
        };
        let depth = (
            Surface {
                gpu: 68 << 20,
                bytes: 640 * 4 * 480,
                layout: Layout::Linear { pitch: 640 * 4 },
            },
            Depth::D24S8(1.0, 0),
        );
        let mut buf = [0u8; 576];
        ClearPass {
            extent,
            samples: Samples::One,
            colors: &[color],
            depth: Some(depth),
        }
        .encode_for_tiler(40 << 20, 44 << 20, &mut buf)
        .unwrap();
        let zs_before = buf[204..224].to_vec();
        let (row_stride, bytes) = crc_layout(extent).unwrap();
        apply_crc(
            &mut buf,
            extent,
            color.clear,
            Crc {
                gpu: 72 << 20,
                row_stride,
                bytes: u64::from(bytes),
                read: true,
            },
        )
        .unwrap();
        let flags = u32::from_le_bytes(buf[112..116].try_into().unwrap());
        assert_eq!(flags >> 28, 0xf);
        assert_ne!(flags & (1 << 21), 0);
        assert_ne!(flags & (1 << 18), 0);
        assert_eq!(
            u64::from_le_bytes(buf[192..200].try_into().unwrap()),
            72 << 20
        );
        assert_eq!(
            u32::from_le_bytes(buf[200..204].try_into().unwrap()),
            row_stride
        );
        assert_eq!(&buf[204..224], &zs_before[..]);
        assert_eq!(
            u64::from_le_bytes(buf[240..248].try_into().unwrap()),
            crc_clear_color(color.clear)
        );
    }

    #[test]
    fn afbc_tiled_fbd_and_texture_match_v7_hardware_layout() {
        let l640 = afbc_tiled_layout([640, 480], 4).unwrap();
        assert_eq!(l640.row_stride, 40);
        assert_eq!(l640.tex_row_stride, 5120);
        assert_eq!(l640.body_offset, 0x5000);
        assert_eq!(l640.total_bytes, 1_331_200);

        let l1024 = afbc_tiled_layout([1024, 1024], 4).unwrap();
        assert_eq!(l1024.row_stride, 64);
        assert_eq!(l1024.tex_row_stride, 8192);
        assert_eq!(l1024.body_offset, 0x10000);
        assert_eq!(l1024.total_bytes, 4_259_840);

        let color_va = 64u64 << 20;
        let depth_va = 68u64 << 20;
        let color = Target {
            surface: Surface {
                gpu: color_va,
                bytes: u64::from(l640.total_bytes),
                layout: Layout::AfbcTiled { ytr: true },
            },
            clear: Color::Rgba8([104, 138, 170, 255]),
            resolve: false,
        };
        let depth = (
            Surface {
                gpu: depth_va,
                bytes: u64::from(l640.total_bytes),
                layout: Layout::AfbcTiled { ytr: false },
            },
            Depth::D24S8(1.0, 0),
        );
        let mut buf = [0u8; 576];
        ClearPass {
            extent: [640, 480],
            samples: Samples::One,
            colors: &[color],
            depth: Some(depth),
        }
        .encode_for_tiler(40 << 20, 44 << 20, &mut buf)
        .unwrap();
        // ZS AFBC words (base = 192): w3 = D24S8 | AFBC Tiled (13) | Clean Tile
        assert_eq!(
            u32::from_le_bytes(buf[204..208].try_into().unwrap()),
            5 | (13 << 4) | (1 << 10)
        );
        assert_eq!(
            u64::from_le_bytes(buf[208..216].try_into().unwrap()),
            depth_va
        );
        assert_eq!(u32::from_le_bytes(buf[216..220].try_into().unwrap()), 40);
        assert_eq!(
            u64::from_le_bytes(buf[224..232].try_into().unwrap()),
            depth_va + 0x5000
        );
        // RT0 AFBC words (pos = 256): w1 has block format 13, w4..5 Header, w6 Row Stride, w7 YTR, w8..9 Body
        assert_eq!(
            (u32::from_le_bytes(buf[260..264].try_into().unwrap()) >> 8) & 0xf,
            13
        );
        assert_eq!(
            u64::from_le_bytes(buf[272..280].try_into().unwrap()),
            color_va
        );
        assert_eq!(u32::from_le_bytes(buf[280..284].try_into().unwrap()), 40);
        assert_eq!(
            u32::from_le_bytes(buf[284..288].try_into().unwrap()),
            1 << 17
        );
        assert_eq!(
            u64::from_le_bytes(buf[288..296].try_into().unwrap()),
            color_va + 0x5000
        );
        // CRC overlay must not clobber AFBC ZS Header/Stride/Body
        let zs_before = buf[204..232].to_vec();
        let (crc_rs, crc_sz) = crc_layout([640, 480]).unwrap();
        apply_crc(
            &mut buf,
            [640, 480],
            color.clear,
            Crc {
                gpu: 72 << 20,
                row_stride: crc_rs,
                bytes: u64::from(crc_sz),
                read: true,
            },
        )
        .unwrap();
        assert_eq!(&buf[204..232], &zs_before[..]);

        // AFBC Texture descriptor check
        let tex = crate::texture::Texture2D {
            size: [640, 480],
            format: crate::texture::Format::Rgba8,
            srgb: false,
            mips: &[color.surface],
        }
        .encode(50 << 20, crate::texture::Sampler::NEAREST)
        .unwrap();
        assert_eq!(
            (u32::from_le_bytes(tex[8..12].try_into().unwrap()) >> 12) & 0xf,
            12
        );
        assert_eq!(
            u64::from_le_bytes(tex[64..72].try_into().unwrap()),
            color_va | 0x39
        );
        assert_eq!(u32::from_le_bytes(tex[72..76].try_into().unwrap()), 5120);
        assert_eq!(
            u32::from_le_bytes(tex[76..80].try_into().unwrap()),
            1_331_200
        );
    }
}
