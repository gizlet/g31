//! Textures with depths, and with a stencil beside them. The memory of the CPU
//! has the same texels as that of the GPU. Most formats become words with 24
//! bits of depth and the stencil in the last byte. Floats keep all their bits,
//! and a stencil beside one has a word of its own.
use super::*;
use g31_linux::{DepthFormat, TexelFormat, TextureFormat};

/// How memory has them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gl) enum Depths {
    Packed,
    Float,
    FloatStencil,
}

impl Depths {
    pub fn of(internal: u32) -> Option<Self> {
        match internal {
            DEPTH32F => Some(Self::Float),
            D32FS8 => Some(Self::FloatStencil),
            _ => is_depth_format(internal).then_some(Self::Packed),
        }
    }

    /// Those of a plane, whose format says it if they are floats.
    pub fn of_plane(fourcc: u32) -> Self {
        let floats = [Self::Float, Self::FloatStencil];
        let known = floats.into_iter().find(|depths| depths.fourcc() == fourcc);
        known.unwrap_or(Self::Packed)
    }

    /// How passes write them.
    pub fn target(self) -> DepthFormat {
        match self {
            Self::Packed => DepthFormat::D24S8,
            Self::Float => DepthFormat::D32F,
            Self::FloatStencil => DepthFormat::D32FS8,
        }
    }

    pub fn fourcc(self) -> u32 {
        self.target().fourcc()
    }

    pub fn bytes(self) -> usize {
        self.target().bytes() as usize
    }

    /// How a draw reads the depths of a texture, or the stencil.
    pub(super) fn texture(self, stencil: bool) -> TextureFormat {
        match (self, stencil) {
            (Self::Packed, false) => TextureFormat::Z24X8,
            (Self::Packed, true) => TextureFormat::Texel(TexelFormat::Rgba8Uint),
            (Self::FloatStencil, false) => TextureFormat::Rg32Float,
            (Self::FloatStencil, true) => TextureFormat::Texel(TexelFormat::Rg32Uint),
            (Self::Float, _) => TextureFormat::R32Float,
        }
    }

    /// Where the channels of such a lookup come from, if `swizzle` is what a
    /// program makes of a texture that has nothing but red.
    pub(super) fn channels(self, stencil: bool, swizzle: [u8; 4]) -> [u8; 4] {
        const ZERO: u8 = 4;
        const ONE: u8 = 5;
        let red = match (self, stencil) {
            (Self::Packed | Self::Float, false) => return swizzle,
            (Self::FloatStencil, false) => 0,
            (Self::FloatStencil, true) => 1,
            (Self::Packed | Self::Float, true) => 3,
        };
        swizzle.map(|channel| match channel {
            0 => red,
            1 | 2 => ZERO,
            3 => ONE,
            constant => constant,
        })
    }

    /// Store a texel of a program, which has `client_bytes(ty)` bytes.
    fn store(self, ty: u32, texel: &[u8], out: &mut [u8]) {
        if self == Self::Packed {
            return out.copy_from_slice(&packed(ty, texel).to_le_bytes());
        }
        let (depth, stencil) = out.split_at_mut(4);
        depth.copy_from_slice(&unit(float(texel)).to_le_bytes());
        if let [byte, unused @ ..] = stencil {
            *byte = texel[4];
            unused.fill(0);
        }
    }

    /// Fill memory with the texel that a clear leaves.
    pub(super) fn fill(self, (depth, stencil): (f32, u8), out: &mut [u8]) {
        let depth = unit(depth);
        let mut texel = [0; 8];
        match self {
            Self::Packed => {
                let word = fixed(depth) | u32::from(stencil) << 24;
                texel[..4].copy_from_slice(&word.to_le_bytes());
            }
            Self::Float | Self::FloatStencil => {
                texel[..4].copy_from_slice(&depth.to_le_bytes());
                texel[4] = stencil;
            }
        }
        let bytes = self.bytes();
        for out in out.chunks_exact_mut(bytes) {
            out.copy_from_slice(&texel[..bytes]);
        }
    }
}

/// No number becomes zero.
fn unit(depth: f32) -> f32 {
    if depth.is_nan() {
        0.
    } else {
        depth.clamp(0., 1.)
    }
}

fn fixed(depth: f32) -> u32 {
    (unit(depth) * 16_777_215.0).round() as u32
}

fn float(texel: &[u8]) -> f32 {
    f32::from_le_bytes([texel[0], texel[1], texel[2], texel[3]])
}

/// The word for one texel of a program: 24 bits of depth, and the stencil, zero
/// without one, in the top byte.
fn packed(ty: u32, texel: &[u8]) -> u32 {
    let word = || u32::from_le_bytes([texel[0], texel[1], texel[2], texel[3]]);
    match ty {
        U16 => {
            let v = u32::from(u16::from_le_bytes([texel[0], texel[1]]));
            v << 8 | v >> 8
        }
        UINT => word() >> 8,
        UNSIGNED_INT_24_8 => word().rotate_right(8),
        FLOAT => fixed(float(texel)),
        FLOAT_32_UNSIGNED_INT_24_8_REV => fixed(float(texel)) | u32::from(texel[4]) << 24,
        _ => 0,
    }
}

pub(in crate::gl) fn is_depth_format(internal: u32) -> bool {
    matches!(
        internal,
        DEPTH_COMPONENT | DEPTH16 | DEPTH24 | DEPTH32F | DEPTH_STENCIL | D24S8 | D32FS8
    )
}

pub(in crate::gl) fn canonical_depth_format(internal: u32) -> u32 {
    match internal {
        DEPTH_COMPONENT => DEPTH24,
        DEPTH_STENCIL => D24S8,
        other => other,
    }
}

/// Whether a level of this format takes texels with this layout and type.
pub(super) fn takes(internal: u32, format: u32, ty: u32) -> bool {
    matches!(
        (internal, format, ty),
        (DEPTH_COMPONENT | DEPTH16, DEPTH_COMPONENT, U16 | UINT)
            | (DEPTH24, DEPTH_COMPONENT, UINT)
            | (DEPTH32F, DEPTH_COMPONENT, FLOAT)
            | (DEPTH_STENCIL | D24S8, DEPTH_STENCIL, UNSIGNED_INT_24_8)
            | (D32FS8, DEPTH_STENCIL, FLOAT_32_UNSIGNED_INT_24_8_REV)
    )
}

/// The bytes of a texel of a program.
fn client_bytes(ty: u32) -> Option<usize> {
    match ty {
        U16 => Some(2),
        UINT | FLOAT | UNSIGNED_INT_24_8 => Some(4),
        FLOAT_32_UNSIGNED_INT_24_8_REV => Some(8),
        _ => None,
    }
}

impl Unpack {
    /// The rows of such texels with all that says where they are.
    pub(super) fn depth_rows(self, size: [u32; 2], format: u32, ty: u32) -> Result<Rows> {
        let bytes = client_bytes(ty).ok_or(INVALID_OPERATION)?;
        let (span, start, pitch, row_bytes) = self.layout(size, bytes)?;
        Ok(Rows {
            span,
            start,
            pitch,
            row_bytes,
            format,
            half_float: false,
            convert: None,
            packed: None,
            raw: None,
        })
    }
}

impl Rows {
    /// Store rows from `depth_rows` one after the other.
    /// SAFETY: as `copy`.
    pub(super) unsafe fn copy_depth(
        &self,
        base: *const c_void,
        size: [u32; 2],
        ty: u32,
        depths: Depths,
        out: &mut [u8],
    ) {
        if size.contains(&0) {
            return;
        }
        let width = size[0] as usize;
        let from = self.row_bytes / width;
        let to = depths.bytes();
        for (y, out) in out.chunks_exact_mut(width * to).enumerate() {
            let start = self.start + y * self.pitch;
            // SAFETY: checked end arithmetic, caller guarantees active rows.
            let row =
                unsafe { std::slice::from_raw_parts(base.cast::<u8>().add(start), self.row_bytes) };
            for (texel, out) in row.chunks_exact(from).zip(out.chunks_exact_mut(to)) {
                depths.store(ty, texel, out);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stored(internal: u32, ty: u32, texel: &[u8]) -> Vec<u8> {
        let depths = Depths::of(internal).unwrap();
        let mut out = vec![0xee; depths.bytes()];
        depths.store(ty, texel, &mut out);
        out
    }

    #[test]
    fn packed_words_have_the_nearest_depth_and_the_stencil_on_top() {
        let word = |internal, ty, texel: &[u8]| {
            u32::from_le_bytes(stored(internal, ty, texel).try_into().unwrap())
        };
        assert_eq!(word(DEPTH16, U16, &[0xcd, 0xab]), 0xab_cdab);
        assert_eq!(word(DEPTH16, U16, &[0xff, 0xff]), 0xff_ffff);
        assert_eq!(word(DEPTH24, UINT, &[1, 2, 3, 4]), 0x04_0302);
        assert_eq!(word(D24S8, UNSIGNED_INT_24_8, &[1, 2, 3, 4]), 0x0104_0302);
    }

    #[test]
    fn floats_keep_their_bits_within_the_range_of_depths() {
        for (given, kept) in [
            (0.1f32, 0.1f32),
            (1.0 - f32::EPSILON / 2., 1.0 - f32::EPSILON / 2.),
            (f32::MIN_POSITIVE, f32::MIN_POSITIVE),
            (-0.5, 0.),
            (7., 1.),
            (f32::NAN, 0.),
        ] {
            let texel = given.to_le_bytes();
            assert_eq!(stored(DEPTH32F, FLOAT, &texel), kept.to_le_bytes());
            let mut both = texel.to_vec();
            both.extend([0xa5, 1, 2, 3]);
            let mut with_stencil = kept.to_le_bytes().to_vec();
            with_stencil.extend([0xa5, 0, 0, 0]);
            let ty = FLOAT_32_UNSIGNED_INT_24_8_REV;
            assert_eq!(stored(D32FS8, ty, &both), with_stencil);
        }
    }

    #[test]
    fn a_clear_leaves_the_texel_that_an_upload_of_its_values_makes() {
        let filled = |internal, clear| {
            let depths = Depths::of(internal).unwrap();
            let mut out = vec![0xee; 3 * depths.bytes()];
            depths.fill(clear, &mut out);
            let (first, rest) = out.split_at(depths.bytes());
            assert_eq!(rest, [first, first].concat());
            first.to_vec()
        };
        for (depth, stencil) in [(0f32, 0u8), (0.3, 7), (1., 255)] {
            let float = depth.to_le_bytes();
            assert_eq!(filled(DEPTH32F, (depth, 0)), float);
            assert_eq!(filled(DEPTH32F, (depth, stencil)), float);
            let ty = FLOAT_32_UNSIGNED_INT_24_8_REV;
            let both = [&float[..], &[stencil, 0, 0, 0]].concat();
            assert_eq!(filled(D32FS8, (depth, stencil)), stored(D32FS8, ty, &both));
            let word = fixed(depth) << 8 | u32::from(stencil);
            let texel = stored(D24S8, UNSIGNED_INT_24_8, &word.to_le_bytes());
            assert_eq!(filled(D24S8, (depth, stencil)), texel);
        }
    }

    #[test]
    fn lookups_find_red_where_memory_has_it() {
        let plain = [0, 1, 2, 3];
        for depths in [Depths::Packed, Depths::Float] {
            assert_eq!(depths.channels(false, plain), plain);
        }
        assert_eq!(Depths::FloatStencil.channels(false, plain), [0, 4, 4, 5]);
        assert_eq!(Depths::FloatStencil.channels(true, plain), [1, 4, 4, 5]);
        assert_eq!(Depths::Packed.channels(true, plain), [3, 4, 4, 5]);
        assert_eq!(Depths::Packed.channels(true, [5, 0, 1, 4]), [5, 3, 4, 4]);
    }

    #[test]
    fn planes_say_which_depths_they_have() {
        for depths in [Depths::Packed, Depths::Float, Depths::FloatStencil] {
            assert_eq!(Depths::of_plane(depths.fourcc()), depths);
        }
        // Renderbuffers mark packed ones as four bytes.
        assert_eq!(
            Depths::of_plane(u32::from_le_bytes(*b"AB24")),
            Depths::Packed
        );
    }
}
