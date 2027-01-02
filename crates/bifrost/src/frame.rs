//! V7 fragment-only clear passes with up to eight color targets, a combined
//! depth/stencil target and a common sample count. Partial clears that need
//! old tile contents must use a separate draw or preload pass.

use crate::{
    Error, JobType, MAX_COLORS, Samples, TileLayout, double, end,
    raster::{Range, RawFormat, TargetFormat},
    single,
    texel::Class,
    word,
};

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

/// Width and height of a compressed block.
const AFBC_BLOCK: u32 = 16;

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
    if !matches!(cpp, 2 | 4) {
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
        // Only a sampled RGB32F image has twelve bytes.
        if !matches!(cpp, 1 | 2 | 4 | 8 | 12 | 16) {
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

/// What a clear writes, as a shader has it in its registers. These are numbers
/// of 32 bits, whose sign and range only the format of a target can limit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ClearColor([u32; 4]);

impl ClearColor {
    pub const fn words(words: [u32; 4]) -> Self {
        Self(words)
    }
    pub const fn floats([r, g, b, a]: [f32; 4]) -> Self {
        Self([r.to_bits(), g.to_bits(), b.to_bits(), a.to_bits()])
    }
    /// Eight bits for each number from zero to one.
    pub const fn unorm([r, g, b, a]: [u8; 4]) -> Self {
        let floats = [r as f32, g as f32, b as f32, a as f32];
        let [r, g, b, a] = floats;
        Self::floats([r / 255., g / 255., b / 255., a / 255.])
    }
    pub fn to_floats(self) -> [f32; 4] {
        self.0.map(f32::from_bits)
    }
    pub fn to_unorm(self) -> [u8; 4] {
        self.to_floats().map(|v| scaled(v, 255) as u8)
    }
    /// For a target whose alpha is always one.
    pub fn opaque(self) -> Self {
        let [r, g, b, _] = self.0;
        Self([r, g, b, 1f32.to_bits()])
    }
}

impl From<[u8; 4]> for ClearColor {
    fn from(bytes: [u8; 4]) -> Self {
        Self::unorm(bytes)
    }
}

/// A number from zero to one as one from zero to `most`.
fn scaled(v: f32, most: u16) -> u32 {
    (v.clamp(0., 1.) * f32::from(most)).round_ties_even() as u32
}

/// A number from −1 to 1, or from 0 to 1, as a part of the largest integer with so many
/// bits.
fn part(v: f32, signed: bool, bits: u8) -> u32 {
    let all = (1u32 << bits) - 1;
    let (least, most) = if signed { (-1., all >> 1) } else { (0., all) };
    let steps = (v.clamp(least, 1.) * most as f32).round_ties_even();
    steps as i32 as u32 & all
}

/// The nearest half float, or an even one of two.
fn half(v: f32) -> u16 {
    let sign = (v.to_bits() >> 16) as u16 & 0x8000;
    if v.is_nan() {
        return sign | 0x7e00;
    }
    if v.abs() >= 65520. {
        return sign | 0x7c00;
    }
    // The exponent of the product differs from that of a half float by nothing
    // but its place.
    const BIAS: f32 = f32::from_bits((127 - 112) << 23);
    let bits = (v.abs() * BIAS).to_bits();
    sign | ((bits + 0xfff + (bits >> 13 & 1)) >> 13) as u16
}

/// The nearest float without a sign, with five bits for the exponent and so
/// many behind the point. Large numbers become the largest one.
fn unsigned(v: f32, mantissa: u32) -> u32 {
    let infinity = 31 << mantissa;
    if v.is_nan() {
        return infinity | 1;
    }
    if v == f32::INFINITY {
        return infinity;
    }
    let shift = 23 - mantissa;
    const BIAS: f32 = f32::from_bits((127 - 112) << 23);
    let bits = (v.max(0.) * BIAS).to_bits();
    let rounded = (bits + (1 << (shift - 1)) - 1 + (bits >> shift & 1)) >> shift;
    rounded.min(infinity - 1)
}

/// The texel of a raw format, in the lowest bits.
fn raw_texel(format: RawFormat, clear: ClearColor) -> u128 {
    let mut texel = 0;
    let mut at = 0;
    let channels = format.widths().into_iter().zip(clear.0);
    for (bits, word) in channels.take(format.channels().into()) {
        let number = f32::from_bits(word);
        let value = match (format.class(), bits) {
            _ if format.range() != Range::All => {
                part(number, format.range() == Range::Signed, bits)
            }
            (Class::Uint, 32) | (Class::Sint, 32) | (Class::Float, 32) => word,
            (Class::Uint, _) => word.min((1 << bits) - 1),
            (Class::Sint, _) => {
                let most = (1 << (bits - 1)) - 1;
                (word as i32).clamp(-most - 1, most) as u32 & ((1 << bits) - 1)
            }
            (Class::Float, 16) => half(number).into(),
            (Class::Float, _) => unsigned(number, u32::from(bits) - 5),
        };
        texel |= u128::from(value) << at;
        at += u32::from(bits);
    }
    texel
}

fn srgb(linear: f32) -> f32 {
    let c = linear.clamp(0., 1.);
    if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1. / 2.4) - 0.055
    }
}

/// What the tiles of a target hold after a clear.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Color {
    /// Clear bytes are always supplied in logical r,g,b,a order.
    Rgba8([u8; 4]),
    Bgra8([u8; 4]),
    /// Encoded bytes. The blend unit encodes what is drawn, but nothing encodes
    /// a clear.
    Srgb8Alpha8([u8; 4]),
    /// The same with blue in the first byte of each pixel.
    Sbgr8Alpha8([u8; 4]),
    /// Single-channel 8-bit UNORM writeback (v7 `Color Format::R8` = 16).
    R8(u8),
    /// Two-channel 8-bit UNORM writeback (v7 `Color Format::R8G8` = 17).
    Rg8([u8; 2]),
    /// Packed 16-bit RGB565 writeback (v7 `Internal::R5G6B5A0`=5, `Color::R5G6B5`=21).
    /// The numbers have five, six and five bits.
    Rgb565([u8; 3]),
    /// Numbers with five bits, and one for alpha.
    Bgr5A1([u8; 4]),
    /// Red in the lowest ten bits, alpha in the two highest.
    Rgb10A2(u32),
    /// Four-channel IEEE-754 binary16 writeback (v7 `RAW64` = 35/5).
    Rgba16Float([u16; 4]),
    Raw8(u8),
    Raw16(u16),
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
    /// The color `clear` in a target. With `bgra` its bytes start with blue.
    pub fn of(format: TargetFormat, bgra: bool, clear: ClearColor) -> Self {
        let color = clear.to_floats();
        let bytes = clear.to_unorm();
        match format {
            TargetFormat::Rgba8 if bgra => Self::Bgra8(bytes),
            TargetFormat::Rgba8 => Self::Rgba8(bytes),
            TargetFormat::R8 => Self::R8(bytes[0]),
            TargetFormat::Rg8 => Self::Rg8([bytes[0], bytes[1]]),
            TargetFormat::Srgb8Alpha8 => {
                let [r, g, b, a] = color;
                let encoded = ClearColor::floats([srgb(r), srgb(g), srgb(b), a]).to_unorm();
                match bgra {
                    true => Self::Sbgr8Alpha8(encoded),
                    false => Self::Srgb8Alpha8(encoded),
                }
            }
            TargetFormat::Rgb565 => {
                let most = [31, 63, 31];
                Self::Rgb565(std::array::from_fn(|i| scaled(color[i], most[i]) as u8))
            }
            TargetFormat::Bgr5A1 => {
                let most = [31, 31, 31, 1];
                Self::Bgr5A1(std::array::from_fn(|i| scaled(color[i], most[i]) as u8))
            }
            TargetFormat::Rgb10A2 => {
                let most = [1023, 1023, 1023, 3];
                let parts: [u32; 4] = std::array::from_fn(|i| scaled(color[i], most[i]));
                Self::Rgb10A2(parts[0] | parts[1] << 10 | parts[2] << 20 | parts[3] << 30)
            }
            TargetFormat::Rg16Float => {
                Self::Raw32(u32::from(half(color[0])) | u32::from(half(color[1])) << 16)
            }
            TargetFormat::Rgba16Float => Self::Rgba16Float(color.map(half)),
            TargetFormat::Raw(format) => {
                let texel = raw_texel(format, clear);
                let words = [0, 32, 64, 96].map(|at| (texel >> at) as u32);
                match format.bytes() {
                    1 => Self::Raw8(texel as u8),
                    2 => Self::Raw16(texel as u16),
                    4 => Self::Raw32(words[0]),
                    8 => Self::Raw64([words[0], words[1]]),
                    _ => Self::Raw128(words),
                }
            }
        }
    }
    fn cpp(self) -> u32 {
        match self {
            Self::R8(_) | Self::Raw8(_) => 1,
            Self::Rg8(_) | Self::Rgb565(_) | Self::Bgr5A1(_) | Self::Raw16(_) => 2,
            Self::Rgba16Float(_) | Self::Raw64(_) => 8,
            Self::Raw128(_) => 16,
            _ => 4,
        }
    }
    /// Internal tile-buffer bytes per sample. Normalized 8-bit formats
    /// (including R8/RG8) occupy 4 bytes in the v7 tile buffer.
    fn tile_cpp(self) -> u32 {
        match self {
            Self::Raw8(_) => 1,
            Self::Raw16(_) => 2,
            Self::Rgba16Float(_) | Self::Raw64(_) => 8,
            Self::Raw128(_) => 16,
            _ => 4,
        }
    }
    fn srgb(self) -> bool {
        matches!(self, Self::Srgb8Alpha8(_) | Self::Sbgr8Alpha8(_))
    }
    fn fields(self) -> (u32, u32, u32, [u32; 4]) {
        const RGBA: u32 = 0x688;
        const BGRA: u32 = 0x60a;
        match self {
            Self::Rgba8(bytes) | Self::Srgb8Alpha8(bytes) => {
                (1, 19, RGBA, [u32::from_le_bytes(bytes); 4])
            }
            Self::Bgra8(bytes) | Self::Sbgr8Alpha8(bytes) => {
                (1, 19, BGRA, [u32::from_le_bytes(bytes); 4])
            }
            Self::R8(v) => (1, 16, RGBA, [u32::from_le_bytes([v, 0, 0, 255]); 4]),
            Self::Rg8([r, g]) => (1, 17, RGBA, [u32::from_le_bytes([r, g, 0, 255]); 4]),
            Self::Rgb565(parts) => {
                let [r, g, b] = parts.map(u32::from);
                (5, 21, BGRA, [r << 5 | g << 14 | b << 25; 4])
            }
            Self::Bgr5A1(parts) => {
                let [r, g, b, a] = parts.map(u32::from);
                (6, 28, BGRA, [r << 5 | g << 15 | b << 25 | a << 31; 4])
            }
            Self::Rgb10A2(x) => (2, 24, RGBA, [x; 4]),
            Self::Rgba16Float([r, g, b, a]) => {
                let lo = u32::from(r) | (u32::from(g) << 16);
                let hi = u32::from(b) | (u32::from(a) << 16);
                (35, 5, RGBA, [lo, hi, lo, hi])
            }
            Self::Raw8(x) => (32, 0, RGBA, [u32::from(x) * 0x0101_0101; 4]),
            Self::Raw16(x) => (33, 1, RGBA, [u32::from(x) * 0x0001_0001; 4]),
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
    /// The stencil is in the second word of each pixel.
    D32S8(f32, u8),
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

    /// The same without room and memory for depth and stencil, which only live in the tiles.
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
        let emit_zs = self.depth.is_some() && store_zs;
        // Draws can count samples without any image.
        let color = self.colors.iter().take(MAX_COLORS).any(Option::is_some);
        let len = frame_length(self.colors.len(), emit_zs, color || tiler.is_some())?;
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
            widths[slot] = rt.map_or(0, |t| t.clear.tile_cpp() as u8);
        }
        let tile = TileLayout::select(&widths, self.samples)?;
        // Several tiles share a compressed block then. The GPU has to be told
        // so, or else it reads a block for one of them while it stores it for
        // another.
        let parts_blocks = tile.width.min(tile.height) < AFBC_BLOCK;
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
                Depth::D32S8(v, s) => (2, 15, 8, v, s),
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
            let in_order = u32::from(parts_blocks && plane.afbc.is_some());
            word(
                out,
                base + 12,
                format | (plane.block << 4) | (layered << 8) | (1 << 10) | (in_order << 14),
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
                    | (u32::from(rt.clear.srgb()) << 14)
                    | (mode << 12)
                    | (plane.block << 8)
                    | (format << 3)
                    | 1,
            );
            if let Some((body_offset, ytr)) = plane.afbc {
                double(out, pos + 16, plane.gpu);
                word(out, pos + 24, plane.row);
                let in_order = u32::from(parts_blocks);
                word(out, pos + 28, (u32::from(ytr) << 17) | (in_order << 20));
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

/// Keep an encoded frame from storing its colors. They have a place in the tiles then
/// and nowhere else.
pub fn leave_out_colors(frame: &mut [u8]) -> Result<(), Error> {
    let tag = *frame.get(40).ok_or(Error::Truncated)?;
    let first = 192 + 64 * usize::from(tag >> 1 & 1);
    for i in 0..=usize::from(tag >> 2 & 7) {
        let at = first + 64 * i;
        let words = frame.get_mut(at + 4..at + 8).ok_or(Error::Truncated)?;
        // Neither tiles with a draw nor those without one.
        words[0] &= !1;
        words[3] &= !0x80;
    }
    Ok(())
}

/// Take the tiler out of a frame that was encoded for one. Without draws, the pass
/// only gives its images the values that they are cleared to.
pub fn leave_out_tiler(frame: &mut [u8]) -> Result<(), Error> {
    frame.get_mut(120..128).ok_or(Error::Truncated)?.fill(0);
    Ok(())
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

/// Checksum of a tile without geometry, for a single render target (RT0). The
/// GPU stores it as given and skips such a tile when the table already holds
/// the same value, so no two clear colors may share one. Formats of up to four
/// bytes repeat one word in all lanes, and that word fits as it is.
///
/// Bit 63 is 0 (the GPU sets it for tiles with geometry) and bit 62 is 1, so
/// that a zeroed table never matches.
pub fn crc_clear_color(clear: Color) -> Result<u64, Error> {
    if clear.cpp() > 4 {
        return Err(Error::InvalidTarget);
    }
    let (_, _, _, [word, ..]) = clear.fields();
    Ok((1 << 62) | (u64::from(word) << 16))
}

/// Patch an encoded single-RT depth FBD (`length >= 576`, `Has ZS CRC Extension`
/// set) to enable v7 CRC Transaction Elimination and Empty Tile Elimination.
pub fn apply_crc(frame: &mut [u8], extent: [u32; 2], clear: Color, crc: Crc) -> Result<(), Error> {
    let empty_tile = crc_clear_color(clear)?;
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
    double(frame, BASE + 48, empty_tile);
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

/// Size of the 64-byte-aligned Bifrost v7 hardware `Pre Frame 0` color preload
/// descriptor block: `frame_shader_dcds` (3×128B) + screen-space quad `position`
/// (64B) + quad `uv` (64B) + fragment RSD (128B) + varying tables (64B) +
/// viewport (64B) + TLS (64B). Every sub-descriptor is 64-byte aligned.
pub const PRE_FRAME_BYTES: usize = 832;

/// Compiled Bifrost v7 hardware `Pre Frame 0` color-preload fragment shader
/// (hardware `VAR_TEX` FP16 preload into `r0:r1` -> `ATEST.f16` -> `BLEND.f16`).
#[derive(Debug, Clone)]
pub struct PreFrameColorShader {
    pub bytes: Vec<u8>,
    pub wait_6: bool,
    pub wait_7: bool,
}

/// Compile the Bifrost v7 hardware `Pre Frame 0` color-preload fragment shader.
/// Uses hardware `VAR_TEX` FP16 message preload (varying 0 -> texture 0 -> `r0:r1`)
/// followed directly by `ATEST.f16` and `BLEND.f16` (2 tuples, zero ALU).
pub fn pre_frame_color_shader() -> Result<PreFrameColorShader, Error> {
    use crate::isa::GraphicsOp;
    let ops = [
        GraphicsOp::AlphaTestF16 { src: 1, hi: true },
        GraphicsOp::BlendTargetF16(0),
    ];
    let mut bytes = Vec::new();
    let encoded =
        crate::isa::schedule::general::encode(&ops, true, &mut bytes)?.ok_or(Error::InvalidJob)?;
    if encoded.wide_regs || encoded.tls_per_thread != 0 || !bytes.len().is_multiple_of(16) {
        return Err(Error::InvalidJob);
    }
    Ok(PreFrameColorShader {
        bytes,
        wait_6: encoded.wait_6,
        wait_7: encoded.wait_7,
    })
}

/// Encode the 832-byte Bifrost v7 `Pre Frame 0` wallpaper color-preload block
/// at `base_va` (64-byte aligned). `tex_va` points to a 32-byte Bifrost v7
/// texture descriptor and `sampler_va` points to its 32-byte sampler descriptor.
/// `format` is the format of the render target.
#[allow(clippy::too_many_arguments)]
pub fn encode_pre_frame_color(
    out: &mut [u8; PRE_FRAME_BYTES],
    base_va: u64,
    extent: [u32; 2],
    shader_va: u64,
    wait_6: bool,
    wait_7: bool,
    tex_va: u64,
    sampler_va: u64,
    format: crate::raster::TargetFormat,
) -> Result<(), Error> {
    if !(1..=65536).contains(&extent[0]) || !(1..=65536).contains(&extent[1]) {
        return Err(Error::InvalidExtent);
    }
    end(base_va, PRE_FRAME_BYTES as u64, 64)?;
    end(shader_va, 16, 16)?;
    end(tex_va, 32, 32)?;
    end(sampler_va, 32, 32)?;
    const POS_OFF: usize = 384;
    const UV_OFF: usize = 448;
    const RSD_OFF: usize = 512;
    const VBUF_OFF: usize = 640;
    const VAR_OFF: usize = 672;
    const VP_OFF: usize = 704;
    const TLS_OFF: usize = 768;
    out.fill(0);
    // DCD[0] (128 bytes at offset 0; DCD[1] and DCD[2] remain zeroed).
    // Word 0 = 3: 4-component position + 64-bit draw + 32-byte texture descriptors.
    word(out, 0, 3);
    double(out, 16, base_va + POS_OFF as u64);
    double(out, 32, tex_va);
    double(out, 40, sampler_va);
    double(out, 56, base_va + RSD_OFF as u64);
    double(out, 80, base_va + VBUF_OFF as u64);
    double(out, 88, base_va + VAR_OFF as u64);
    double(out, 96, base_va + VP_OFF as u64);
    double(out, 112, base_va + TLS_OFF as u64);
    // Screen-space quad vertices: (0,0), (W,0), (0,H), (W,H).
    let (w, h) = (extent[0] as f32, extent[1] as f32);
    for (i, [x, y]) in [(0.0f32, 0.0f32), (w, 0.0), (0.0, h), (w, h)]
        .into_iter()
        .map(|(x, y)| [x, y])
        .enumerate()
    {
        let at = POS_OFF + i * 16;
        word(out, at, x.to_bits());
        word(out, at + 4, y.to_bits());
        word(out, at + 8, 0.0f32.to_bits());
        word(out, at + 12, 1.0f32.to_bits());
    }
    // Normalized UV coordinates for hardware VAR_TEX preload: (0,0), (1,0), (0,1), (1,1).
    for (i, [u, v]) in [(0.0f32, 0.0f32), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
        .into_iter()
        .map(|(u, v)| [u, v])
        .enumerate()
    {
        let at = UV_OFF + i * 16;
        word(out, at, u.to_bits());
        word(out, at + 4, v.to_bits());
        word(out, at + 8, 0.0f32.to_bits());
        word(out, at + 12, 1.0f32.to_bits());
    }
    // Varying buffer descriptor (1D array of 4 vec4s, stride 16, size 64) + terminator.
    double(out, VBUF_OFF, (base_va + UV_OFF as u64) | 1);
    word(out, VBUF_OFF + 8, 16);
    word(out, VBUF_OFF + 12, 64);
    // Varying 0 attribute descriptor: RGBA32F, buffer index 0, offset 0.
    word(out, VAR_OFF, 191 << 22);
    // Fragment RSD (96 bytes at RSD_OFF).
    double(out, RSD_OFF, shader_va);
    word(out, RSD_OFF + 8, 0x0001_0001); // 1 texture, 1 sampler
    word(out, RSD_OFF + 12, 0x0001_0000); // 1 input varying
    let waits = (u32::from(wait_6) << 30) | (u32::from(wait_7) << 31);
    // Allow later opaque full-mask draws to FPK-kill overwritten preload pixels
    // (`BeKilled` bit 20 + `WEAK_EARLY` bits 22:21 / 24:23), matching normal
    // `color_preload_program` while staying 100% safe for blended / masked draws.
    word(
        out,
        RSD_OFF + 16,
        crate::raster::FIXED_FRAGMENT | (1 << 20) | (2 << 21) | (2 << 23) | waits,
    );
    word(
        out,
        RSD_OFF + 32,
        crate::raster::CLIP_DEPTH | (7 << 24) | (3 << 22) | 0xffff,
    );
    word(out, RSD_OFF + 48, 1 << 7); // coverage (r60)
    // Message Preload 1: VAR_TEX varying 0, texture/sampler 0, FP16, skip=true.
    let preload = crate::raster::FragmentConfig::var_tex(0, 0, true, true, false);
    out[RSD_OFF + 60..RSD_OFF + 62].copy_from_slice(&preload.to_le_bytes());
    // Fixed-function Replace blend descriptor for RT0, from FP16 to the
    // format of the target.
    let blend = crate::raster::ColorState::preload(format)?;
    for (i, value) in blend.into_iter().enumerate() {
        word(out, RSD_OFF + 64 + i * 4, value);
    }
    // Viewport covering full attachment (0,0)..(W-1,H-1).
    word(out, VP_OFF, f32::NEG_INFINITY.to_bits());
    word(out, VP_OFF + 4, f32::NEG_INFINITY.to_bits());
    word(out, VP_OFF + 8, f32::INFINITY.to_bits());
    word(out, VP_OFF + 12, f32::INFINITY.to_bits());
    word(out, VP_OFF + 20, 1.0f32.to_bits());
    word(out, VP_OFF + 28, (extent[0] - 1) | ((extent[1] - 1) << 16));
    // TLS with WLS disabled.
    word(out, TLS_OFF + 4, 31);
    Ok(())
}

/// Have the hardware draw what is at `draw` in every tile of a fragment job that has nothing else
/// to draw.
pub fn draw_by_frame(frame: &mut [u8], draw: u64) -> Result<(), Error> {
    const ALWAYS: u32 = 1;
    if frame.len() < crate::CLEAR_BYTES {
        return Err(Error::Truncated);
    }
    end(draw, PRE_FRAME_BYTES as u64, 64)?;
    word(frame, 64, ALWAYS);
    double(frame, 88, draw);
    Ok(())
}

/// Bind a hardware `Pre Frame 0` wallpaper DCD (`INTERSECT` mode) onto an
/// encoded Bifrost v7 fragment job and clear `RT0.clean_pixel_write_enable`
/// (bit 31) so untouched tiles skip both preload and DRAM writeback.
pub fn apply_pre_frame_color(frame: &mut [u8], dcd_va: u64) -> Result<(), Error> {
    if frame.len() < crate::CLEAR_BYTES {
        return Err(Error::Truncated);
    }
    end(dcd_va, PRE_FRAME_BYTES as u64, 64)?;
    let has_zs = ((frame[40] >> 1) & 1) != 0;
    let rt0 = 192 + if has_zs { 64 } else { 0 };
    if frame.len() < rt0 + 64 {
        return Err(Error::Truncated);
    }
    // FBD + 0 = 2 (Pre Frame 0 = INTERSECT: run only on dirty tiles).
    word(frame, 64, 2);
    // FBD + 24 = frame_shader_dcds pointer.
    double(frame, 88, dcd_va);
    // RT0 w1 bit 31 = clean_pixel_write_enable -> 0 (preserve clean tiles in DRAM).
    let w1 = u32::from_le_bytes(frame[rt0 + 4..rt0 + 8].try_into().unwrap());
    word(frame, rt0 + 4, w1 & !(1 << 31));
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
    fn pre_frame_color_shader_and_fbd_patch_match_v7_layout() {
        let sh = pre_frame_color_shader().unwrap();
        assert!(!sh.bytes.is_empty() && sh.bytes.len().is_multiple_of(16));
        let mut pf = [0u8; PRE_FRAME_BYTES];
        encode_pre_frame_color(
            &mut pf,
            0x0400_0000,
            [864, 272],
            0x0500_0000,
            sh.wait_6,
            sh.wait_7,
            0x0600_0000,
            0x0600_0020,
            crate::raster::TargetFormat::Rgba8,
        )
        .unwrap();
        let u32at = |b: &[u8], o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let u64at = |b: &[u8], o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        assert_eq!(u32at(&pf, 0), 3);
        assert_eq!(u64at(&pf, 16), 0x0400_0000 + 384);
        assert_eq!(u64at(&pf, 32), 0x0600_0000);
        assert_eq!(u64at(&pf, 40), 0x0600_0020);
        assert_eq!(u64at(&pf, 56), 0x0400_0000 + 512);
        assert_eq!(u64at(&pf, 80), 0x0400_0000 + 640);
        assert_eq!(u64at(&pf, 88), 0x0400_0000 + 672);
        assert_eq!(u64at(&pf, 96), 0x0400_0000 + 704);
        assert_eq!(u64at(&pf, 112), 0x0400_0000 + 768);
        assert_eq!(u32at(&pf, 512 + 8), 0x0001_0001);
        assert_eq!(u32at(&pf, 512 + 12), 0x0001_0000);
        assert_eq!(u32at(&pf, 512 + 48), 1 << 7);
        assert_eq!(
            u16::from_le_bytes(pf[512 + 60..512 + 62].try_into().unwrap()),
            crate::raster::FragmentConfig::var_tex(0, 0, true, true, false)
        );
        assert_eq!(u32at(&pf, 704 + 28), 863 | (271 << 16));
        assert_eq!(u32at(&pf, 768 + 4), 31);

        let mut frame = [0u8; crate::CLEAR_BYTES];
        let afbc = afbc_tiled_layout([864, 272], 4).unwrap();
        ClearPass {
            extent: [864, 272],
            samples: Samples::One,
            colors: &[Target {
                surface: Surface {
                    gpu: 0x0800_0000,
                    bytes: u64::from(afbc.total_bytes),
                    layout: Layout::AfbcTiled { ytr: false },
                },
                clear: Color::Rgba8([0; 4]),
                resolve: false,
            }],
            depth: None,
        }
        .encode_for_tiler(0x0300_0000, 0x0310_0000, &mut frame)
        .unwrap();
        assert_ne!(u32at(&frame, 196) & (1 << 31), 0);
        apply_pre_frame_color(&mut frame, 0x0400_0000).unwrap();
        assert_eq!(u32at(&frame, 64), 2);
        assert_eq!(u64at(&frame, 88), 0x0400_0000);
        assert_eq!(u32at(&frame, 196) & (1 << 31), 0);
    }

    #[test]
    fn color_preload_writes_the_format_of_its_target() {
        use crate::raster::TargetFormat as F;
        for (format, memory, srgb) in [
            (F::Rgba8, 237 << 12, 0),
            (F::R8, 237 << 12, 0),
            (F::Rg8, 237 << 12, 0),
            (F::Srgb8Alpha8, 237 << 12 | 1 << 20, 1 << 10),
            (F::Rgb565, 227 << 12 | 16, 0),
            (F::Rg16Float, 207 << 12, 0),
            (F::Rgba16Float, 223 << 12, 0),
        ] {
            let mut pf = [0u8; PRE_FRAME_BYTES];
            let (base, code, tex) = (0x0400_0000, 0x0500_0000, 0x0600_0000);
            encode_pre_frame_color(
                &mut pf,
                base,
                [64, 64],
                code,
                false,
                false,
                tex,
                tex + 32,
                format,
            )
            .unwrap();
            let blend: Vec<u32> = pf[512 + 64..512 + 80]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| u32::from_le_bytes(b))
                .collect();
            let expected = [1 << 9 | 1 << 11 | srgb, 0xf012_2122, 1 | 3 << 3, memory];
            assert_eq!(blend, expected, "{format:?}");
        }
    }

    #[test]
    fn texels_of_twelve_bytes_keep_the_row_alignment() {
        let row = |pitch| Layout::Linear { pitch }.checked(10, 4, 12);
        assert_eq!(row(128), Ok((2, 128, 512)));
        assert_eq!(row(120), Err(Error::InvalidStride));
        assert_eq!(row(64), Err(Error::InvalidStride));
    }

    #[test]
    fn a_target_is_cleared_to_the_nearest_color_that_it_can_hold() {
        use TargetFormat as F;
        let of = |format, color| Color::of(format, false, ClearColor::floats(color));
        let wide = [0.1, -1., 2., f32::NAN];
        assert_eq!(of(F::Rgba8, wide), Color::Rgba8([26, 0, 255, 0]));
        assert_eq!(of(F::R8, wide), Color::R8(26));
        assert_eq!(of(F::Rg8, wide), Color::Rg8([26, 0]));
        let bytes = [51, 153, 102, 51];
        let color = ClearColor::unorm(bytes);
        assert_eq!(Color::of(F::Rgba8, true, color), Color::Bgra8(bytes));
        let encoded = Color::Srgb8Alpha8([124, 203, 170, 51]);
        assert_eq!(Color::of(F::Srgb8Alpha8, false, color), encoded);
        // Eight linear bits would make 13 of both dark colors.
        let dark = of(F::Srgb8Alpha8, [0.002, 0.0031, 1., 0.5]);
        assert_eq!(dark, Color::Srgb8Alpha8([7, 10, 255, 128]));
        let small = [1., 0.5, 0.1, 0.4];
        assert_eq!(of(F::Rgb565, small), Color::Rgb565([31, 32, 3]));
        let ten = 1023 | 512 << 10 | 102 << 20 | 1 << 30;
        assert_eq!(of(F::Rgb10A2, small), Color::Rgb10A2(ten));
        let floats = [1., -2.5, 65504., 1e9];
        let halves = [0x3c00, 0xc100, 0x7bff, 0x7c00];
        assert_eq!(of(F::Rgba16Float, floats), Color::Rgba16Float(halves));
        assert_eq!(of(F::Rg16Float, floats), Color::Raw32(0xc100_3c00));
    }

    #[test]
    fn half_floats_are_the_nearest_ones() {
        for (v, bits) in [
            (0., 0),
            (-0., 0x8000),
            (0.1, 0x2e66),
            (1. / 3., 0x3555),
            (65519.996, 0x7bff),
            (65520., 0x7c00),
            (f32::NEG_INFINITY, 0xfc00),
            (2f32.powi(-14), 0x0400),
            (2f32.powi(-24), 1),
            (2f32.powi(-25), 0),
            (2f32.powi(-25) * 1.01, 1),
            // Halfway between two of them, and a little more.
            (1. + 2f32.powi(-11), 0x3c00),
            (1. + 3. * 2f32.powi(-11), 0x3c02),
            (1. + 2f32.powi(-11) + 2f32.powi(-20), 0x3c01),
        ] {
            assert_eq!(half(v), bits, "{v}");
        }
        for byte in 0..=255 {
            assert_eq!(ClearColor::unorm([byte; 4]).to_unorm(), [byte; 4]);
        }
    }

    #[test]
    fn a_clear_of_a_raw_target_has_its_texel() {
        let of = |format, color| Color::of(TargetFormat::Raw(format), false, color);
        let color = ClearColor::floats([-1., 0.25, -7., 0.9]);
        assert_eq!(of(RawFormat::R8Snorm, color), Color::Raw8(129));
        assert_eq!(of(RawFormat::Rg8Snorm, color), Color::Raw16(0x2081));
        assert_eq!(of(RawFormat::Rgba8Snorm, color), Color::Raw32(0x7281_2081));
        assert_eq!(of(RawFormat::R16Snorm, color), Color::Raw16(0x8001));
        assert_eq!(of(RawFormat::Rg16Snorm, color), Color::Raw32(0x2000_8001));
        assert_eq!(of(RawFormat::Rg16Unorm, color), Color::Raw32(0x4000_0000));
        let words = Color::Raw64([0x4000_0000, 0xe666_0000]);
        assert_eq!(of(RawFormat::Rgba16Unorm, color), words);
        assert_eq!(of(RawFormat::R16Float, color), Color::Raw16(0xbc00));
        // The packed floats have no sign.
        assert_eq!(
            of(RawFormat::R11fG11fB10f, color),
            Color::Raw32(0x340 << 11)
        );
    }

    #[test]
    fn empty_tile_checksums_tell_all_clear_colors_apart() {
        let value = |word: u32| crc_clear_color(Color::Rgba8(word.to_le_bytes())).unwrap();
        // Each pair shared a value while the checksum was a hash.
        assert_ne!(value(0xff0b_ee2a), value(0xff0b_eeaa));
        assert_ne!(value(0x0000_0001), value(0x0000_2499));
        for clear in [
            Color::Rgba8([1, 2, 3, 4]),
            Color::Bgra8([1, 2, 3, 4]),
            Color::Srgb8Alpha8([1, 2, 3, 4]),
            Color::R8(9),
            Color::Rg8([9, 8]),
            Color::Rgb565([11, 20, 9]),
            Color::Raw32(0x1234_5678),
        ] {
            let value = crc_clear_color(clear).unwrap();
            assert_eq!(value >> 62, 1);
            assert_eq!(value & 0xffff, 0);
            assert_eq!([(value >> 16) as u32; 4], clear.fields().3, "{clear:?}");
        }
        for clear in [
            Color::Rgba16Float([7; 4]),
            Color::Raw64([7; 2]),
            Color::Raw128([7; 4]),
        ] {
            assert!(crc_clear_color(clear).is_err(), "{clear:?}");
        }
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
            crc_clear_color(color.clear).unwrap()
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

    #[test]
    fn depths_without_a_stencil_are_compressed_as_well() {
        use crate::texture::{Format, Sampler, Texture2D};
        assert!(afbc_tiled_layout([64, 64], 8).is_err());
        let depths = [
            (Depth::D16(1.0), Format::Z16, 2, 1),
            (Depth::D32(1.0), Format::Z32, 4, 14),
        ];
        for (depth, format, texel, code) in depths {
            let size = [1024, 600];
            let layout = afbc_tiled_layout(size, texel).unwrap();
            // Blocks of 16 by 16 texels, eight rows of them together.
            assert_eq!(layout.total_bytes, 40 * 1024 + 64 * 40 * 256 * texel);
            let surface = |bytes| Surface {
                gpu: 64 << 20,
                bytes,
                layout: Layout::AfbcTiled { ytr: false },
            };
            let whole = surface(layout.total_bytes.into());
            let frame = |surface| {
                let mut out = [0u8; 576];
                let pass = ClearPass {
                    extent: size,
                    samples: Samples::One,
                    colors: &[Target {
                        surface: Surface {
                            gpu: 80 << 20,
                            bytes: 4096 * 600,
                            layout: Layout::Linear { pitch: 4096 },
                        },
                        clear: Color::Rgba8([0; 4]),
                        resolve: false,
                    }],
                    depth: Some((surface, depth)),
                };
                let encoded = pass.encode_for_tiler(40 << 20, 44 << 20, &mut out);
                encoded.map(|_| out)
            };
            let out = frame(whole).unwrap();
            let word = |at: usize| u32::from_le_bytes(out[at..at + 4].try_into().unwrap());
            assert_eq!(word(204), code | 13 << 4 | 1 << 10);
            assert_eq!([word(208), word(216)], [64 << 20, 64]);
            assert_eq!(word(224), (64 << 20) + 40 * 1024);
            assert!(frame(surface(whole.bytes - 1)).is_err());

            let texture = |surface: Surface| {
                let texture = Texture2D {
                    size,
                    format,
                    srgb: false,
                    mips: &[surface],
                };
                texture.encode(50 << 20, Sampler::NEAREST)
            };
            let out = texture(whole).unwrap();
            let word = |at: usize| u32::from_le_bytes(out[at..at + 4].try_into().unwrap());
            assert_eq!([word(64), word(72)], [64 << 20 | 0x38, 64 * 128]);
            assert_eq!(word(76), layout.total_bytes);
            assert!(texture(surface(whole.bytes - 1)).is_err());
        }
    }

    #[test]
    fn tiles_that_share_a_compressed_block_take_turns() {
        let bytes = afbc_tiled_layout([64, 64], 4).unwrap().total_bytes;
        let surface = |at: u64, layout| Surface {
            gpu: (64 + at) << 20,
            bytes: bytes.into(),
            layout,
        };
        let color = |at, layout| Target {
            surface: surface(at, layout),
            clear: Color::Rgba8([0; 4]),
            resolve: false,
        };
        let packed = Layout::AfbcTiled { ytr: true };
        let rows = Layout::Linear { pitch: 256 };
        // Four colors leave tiles of sixteen pixels in both directions, and the
        // fifth does not.
        for (count, order) in [(4, 0), (5, 1)] {
            let colors: Vec<_> = (0..count as u64)
                .map(|i| Some(color(i, if i == 0 { rows } else { packed })))
                .collect();
            let pass = MrtPass {
                extent: [64, 64],
                samples: Samples::One,
                colors: &colors,
                depth: Some((surface(9, packed), Depth::D24S8(1.0, 0))),
            };
            let mut job = [0; crate::MAX_CLEAR_BYTES];
            pass.encode_for_tiler(40 << 20, 44 << 20, &mut job).unwrap();
            let read = |at: usize| u32::from_le_bytes(job[at..at + 4].try_into().unwrap());
            assert_eq!(read(192 + 12) >> 14 & 1, order);
            assert_eq!(read(256 + 28), 0, "these are rows");
            for i in 1..count {
                assert_eq!(read(256 + 64 * i + 28), 1 << 17 | order << 20);
            }
        }
    }

    #[test]
    fn a_frame_can_leave_out_its_colors() {
        let surface = |at: u64| Surface {
            gpu: (64 + at) << 20,
            bytes: 64 * 256,
            layout: Layout::Linear { pitch: 256 },
        };
        let color = |at| Target {
            surface: surface(at),
            clear: Color::Rgba8([1, 2, 3, 4]),
            resolve: false,
        };
        let pass = |colors: usize, depth: bool| {
            let colors: Vec<_> = (0..colors as u64).map(|i| Some(color(i))).collect();
            let mut job = vec![0; crate::MAX_CLEAR_BYTES];
            let len = MrtPass {
                extent: [64, 64],
                samples: Samples::One,
                colors: &colors,
                depth: depth.then_some((surface(9), Depth::D24S8(1.0, 0))),
            }
            .encode_for_tiler(40 << 20, 44 << 20, &mut job)
            .unwrap();
            job.truncate(len);
            job
        };
        for (colors, depth) in [(1, false), (1, true), (3, true)] {
            let before = pass(colors, depth);
            let mut after = before.clone();
            leave_out_colors(&mut after).unwrap();
            let first = 192 + 64 * usize::from(depth);
            let mut expected = before.clone();
            for at in (0..colors).map(|i| first + 64 * i + 4) {
                let old = u32::from_le_bytes(before[at..at + 4].try_into().unwrap());
                assert_eq!(old & 0x8000_0001, 0x8000_0001, "both kinds of tiles");
                word(&mut expected, at, old & !0x8000_0001);
            }
            assert_eq!(after, expected);
        }
        assert_eq!(leave_out_colors(&mut [0; 199]), Err(Error::Truncated));
    }

    #[test]
    fn compact_srgb_and_half_float_color_descriptors_match_v7_xml() {
        let mut buf = [0u8; MAX_CLEAR_BYTES];
        let cases = [
            (Color::R8(0x42), 64u32, 1u32, 16u32, false),
            (Color::Rg8([0x12, 0x34]), 64, 1, 17, false),
            (
                Color::Srgb8Alpha8([0x10, 0x20, 0x30, 0xff]),
                128,
                1,
                19,
                true,
            ),
            (
                Color::Rgba16Float([0x3c00, 0, 0, 0x3c00]),
                256,
                35,
                5,
                false,
            ),
        ];
        for (color, pitch, expected_internal, expected_fmt, expected_srgb) in cases {
            let rt = Target {
                surface: Surface {
                    gpu: 64 << 20,
                    bytes: u64::from(pitch) * 16,
                    layout: Layout::Linear { pitch },
                },
                clear: color,
                resolve: false,
            };
            let pass = ClearPass {
                extent: [16, 16],
                samples: Samples::One,
                colors: &[rt],
                depth: None,
            };
            let len = pass.encode(32 << 20, &mut buf).unwrap();
            assert!(len >= 256);
            let w0 = u32::from_le_bytes(buf[192..196].try_into().unwrap());
            let w1 = u32::from_le_bytes(buf[196..200].try_into().unwrap());
            assert_eq!(w0 >> 26, expected_internal);
            assert_eq!((w1 >> 3) & 0x1f, expected_fmt);
            assert_eq!((w1 >> 14) & 1 != 0, expected_srgb);
        }
        // Blend descriptor formats match v7.xml Pixel Format indices + Blend.sRGB (bit 10).
        assert_eq!(crate::raster::TargetFormat::R8.bytes_per_pixel(), 1);
        assert_eq!(crate::raster::TargetFormat::Rg8.bytes_per_pixel(), 2);
        assert_eq!(
            crate::raster::TargetFormat::Rgba16Float.bytes_per_pixel(),
            8
        );
    }
}
