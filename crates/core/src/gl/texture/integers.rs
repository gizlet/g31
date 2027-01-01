//! Formats of integers. A level keeps its texels as the program has uploaded
//! them. The GPU knows no texels of three numbers with 8 or 16 bits, so those
//! get a fourth one, which is one.
use super::{
    BYTE, INT, R8_SNORM, R11F_G11F_B10F, R16, R16_SNORM, R16F, R32F, R32I, R32UI, RG8_SNORM, RG16,
    RG16_SNORM, RG32F, RGB16F, RGBA8_SNORM, RGBA16, RGBA16_SNORM, RGBA32F, SHORT, U8, U16, UINT,
    UNSIGNED_INT_2_10_10_10_REV,
};
use g31_linux::{RawFormat, TexelClass, TexelFormat, TextureFormat};

const RGB10_A2UI: u32 = 0x906f;
pub(super) const RED_INTEGER: u32 = 0x8d94;
pub(super) const RG_INTEGER: u32 = 0x8228;
pub(super) const RGB_INTEGER: u32 = 0x8d98;
pub(super) const RGBA_INTEGER: u32 = 0x8d99;

/// Whether the texels of a client have integers in this format.
pub(super) fn are_in(format: u32) -> bool {
    matches!(
        format,
        RED_INTEGER | RG_INTEGER | RGB_INTEGER | RGBA_INTEGER
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gl) struct Integers {
    /// Those that the program knows.
    pub channels: u8,
    pub signed: bool,
    /// The type of a number in the memory of the program, or of a texel.
    ty: u32,
    /// How a level has them.
    pub texture: TextureFormat,
}

impl Integers {
    pub fn of(internal: u32) -> Option<Self> {
        use TexelFormat as T;
        let (channels, ty, texel) = match internal {
            0x8231 => (1, BYTE, T::R8Sint),
            0x8232 => (1, U8, T::R8Uint),
            0x8233 => (1, SHORT, T::R16Sint),
            0x8234 => (1, U16, T::R16Uint),
            R32I => (1, INT, T::R32Sint),
            R32UI => (1, UINT, T::R32Uint),
            0x8237 => (2, BYTE, T::Rg8Sint),
            0x8238 => (2, U8, T::Rg8Uint),
            0x8239 => (2, SHORT, T::Rg16Sint),
            0x823a => (2, U16, T::Rg16Uint),
            0x823b => (2, INT, T::Rg32Sint),
            0x823c => (2, UINT, T::Rg32Uint),
            0x8d8f => (3, BYTE, T::Rgba8Sint),
            0x8d7d => (3, U8, T::Rgba8Uint),
            0x8d89 => (3, SHORT, T::Rgba16Sint),
            0x8d77 => (3, U16, T::Rgba16Uint),
            0x8d83 => (3, INT, T::Rgb32Sint),
            0x8d71 => (3, UINT, T::Rgb32Uint),
            0x8d8e => (4, BYTE, T::Rgba8Sint),
            0x8d7c => (4, U8, T::Rgba8Uint),
            0x8d88 => (4, SHORT, T::Rgba16Sint),
            0x8d76 => (4, U16, T::Rgba16Uint),
            0x8d82 => (4, INT, T::Rgba32Sint),
            0x8d70 => (4, UINT, T::Rgba32Uint),
            RGB10_A2UI => {
                return Some(Self {
                    channels: 4,
                    signed: false,
                    ty: UNSIGNED_INT_2_10_10_10_REV,
                    texture: TextureFormat::Rgb10A2Uint,
                });
            }
            _ => return None,
        };
        Some(Self {
            channels,
            signed: texel.class() == TexelClass::Sint,
            ty,
            texture: TextureFormat::Texel(texel),
        })
    }

    /// Format and type of the only texels that a program can upload.
    pub fn client(self) -> (u32, u32) {
        let formats = [RED_INTEGER, RG_INTEGER, RGB_INTEGER, RGBA_INTEGER];
        (formats[usize::from(self.channels) - 1], self.ty)
    }

    /// Bytes of such a texel.
    pub fn client_bytes(self) -> usize {
        let bits: u32 = self.bits()[..self.channels.into()].iter().sum();
        bits as usize / 8
    }

    /// Bits of each number.
    pub fn bits(self) -> [u32; 4] {
        match self.ty {
            UNSIGNED_INT_2_10_10_10_REV => [10, 10, 10, 2],
            BYTE | U8 => [8; 4],
            SHORT | U16 => [16; 4],
            _ => [32; 4],
        }
    }

    /// The bytes of the number one where the level has a fourth number that the
    /// program does not know.
    pub fn fourth(self) -> &'static [u8] {
        match (self.channels, self.bits()[3]) {
            (3, 8) => &[1],
            (3, 16) => &[1, 0],
            _ => &[],
        }
    }

    /// The four numbers of a texel in memory. Those that it does not have are
    /// zero, and the last one is one.
    fn split(self, texel: &[u8]) -> [i64; 4] {
        let mut bytes = [0; 16];
        bytes[..texel.len()].copy_from_slice(texel);
        let texel = u128::from_le_bytes(bytes);
        let mut numbers = [0, 0, 0, 1];
        let mut at = 0;
        for (number, bits) in numbers.iter_mut().zip(self.bits()) {
            if at >= 8 * self.texture.block_bytes() {
                break;
            }
            // To the top and back, so that a negative one stays negative.
            let top = ((texel >> at) as u64) << (64 - bits);
            *number = match self.signed {
                true => top as i64 >> (64 - bits),
                false => (top >> (64 - bits)) as i64,
            };
            at += bits;
        }
        numbers
    }

    /// The texel with the nearest numbers that the format has.
    fn join(self, numbers: [i64; 4], texel: &mut [u8]) {
        let mut bytes = 0u128;
        let mut at = 0;
        for (number, bits) in numbers.into_iter().zip(self.bits()) {
            let (least, most) = match self.signed {
                true => (-1i64 << (bits - 1), (1i64 << (bits - 1)) - 1),
                false => (0, (1i64 << bits) - 1),
            };
            let kept = number.clamp(least, most) as u64 & (u64::MAX >> (64 - bits));
            bytes |= u128::from(kept) << at;
            at += bits;
        }
        let len = texel.len();
        texel.copy_from_slice(&bytes.to_le_bytes()[..len]);
    }

    /// Store a row of texels of another format, with the nearest numbers.
    pub fn convert(self, row: &[u8], from: Self, out: &mut [u8]) {
        let [size, old] = [self, from].map(|i| i.texture.block_bytes() as usize);
        for (texel, out) in row.chunks_exact(old).zip(out.chunks_exact_mut(size)) {
            let mut numbers = from.split(texel);
            if self.channels == 3 {
                numbers[3] = 1;
            }
            self.join(numbers, out);
        }
    }

    /// Whether a program can read the texels in this form: as they are, or as
    /// four numbers of 32 bits.
    pub fn read_as(self, format: u32, ty: u32) -> bool {
        let wide = if self.signed { INT } else { UINT };
        [self.client(), (RGBA_INTEGER, wide)].contains(&(format, ty))
    }

    /// A row of texels in one of these forms.
    pub fn unpack(self, row: &[u8], format: u32, ty: u32, out: &mut [u8]) {
        let stored = self.texture.block_bytes() as usize;
        if (format, ty) == self.client() {
            let known = self.client_bytes();
            if known == stored {
                return out.copy_from_slice(row);
            }
            for (texel, out) in row.chunks_exact(stored).zip(out.chunks_exact_mut(known)) {
                out.copy_from_slice(&texel[..known]);
            }
            return;
        }
        for (texel, out) in row.chunks_exact(stored).zip(out.as_chunks_mut::<16>().0) {
            for (bytes, number) in out.as_chunks_mut().0.iter_mut().zip(self.split(texel)) {
                *bytes = (number as u32).to_le_bytes();
            }
        }
    }
}

/// Formats that a tile holds as they are in memory, besides RG16F and RGBA16F,
/// and what the GPU calls them.
const TARGETS: [(u32, RawFormat); 34] = [
    (R16F, RawFormat::R16Float),
    (RGB16F, RawFormat::Rgbx16Float),
    (R11F_G11F_B10F, RawFormat::R11fG11fB10f),
    (R32F, RawFormat::R32Float),
    (RG32F, RawFormat::Rg32Float),
    (RGBA32F, RawFormat::Rgba32Float),
    (R8_SNORM, RawFormat::R8Snorm),
    (RG8_SNORM, RawFormat::Rg8Snorm),
    (RGBA8_SNORM, RawFormat::Rgba8Snorm),
    (R16, RawFormat::R16Unorm),
    (RG16, RawFormat::Rg16Unorm),
    (RGBA16, RawFormat::Rgba16Unorm),
    (R16_SNORM, RawFormat::R16Snorm),
    (RG16_SNORM, RawFormat::Rg16Snorm),
    (RGBA16_SNORM, RawFormat::Rgba16Snorm),
    (0x8231, RawFormat::R8Sint),
    (0x8232, RawFormat::R8Uint),
    (0x8233, RawFormat::R16Sint),
    (0x8234, RawFormat::R16Uint),
    (R32I, RawFormat::R32Sint),
    (R32UI, RawFormat::R32Uint),
    (0x8237, RawFormat::Rg8Sint),
    (0x8238, RawFormat::Rg8Uint),
    (0x8239, RawFormat::Rg16Sint),
    (0x823a, RawFormat::Rg16Uint),
    (0x823b, RawFormat::Rg32Sint),
    (0x823c, RawFormat::Rg32Uint),
    (0x8d8e, RawFormat::Rgba8Sint),
    (0x8d7c, RawFormat::Rgba8Uint),
    (0x8d88, RawFormat::Rgba16Sint),
    (0x8d76, RawFormat::Rgba16Uint),
    (0x8d82, RawFormat::Rgba32Sint),
    (0x8d70, RawFormat::Rgba32Uint),
    (RGB10_A2UI, RawFormat::Rgb10A2Uint),
];

/// What a pass draws to if an image has this format.
pub(in crate::gl) fn raw_target(internal: u32) -> Option<RawFormat> {
    let found = TARGETS.iter().find(|(gl, _)| *gl == internal);
    found.map(|(_, raw)| *raw)
}

/// The format of the images that such a pass draws to.
pub(in crate::gl) fn of_raw_target(raw: RawFormat) -> Option<u32> {
    let found = TARGETS.iter().find(|(_, known)| *known == raw);
    found.map(|(gl, _)| *gl)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [u32; 25] = [
        0x8231, 0x8232, 0x8233, 0x8234, 0x8235, 0x8236, 0x8237, 0x8238, 0x8239, 0x823a, 0x823b,
        0x823c, 0x8d8f, 0x8d7d, 0x8d89, 0x8d77, 0x8d83, 0x8d71, 0x8d8e, 0x8d7c, 0x8d88, 0x8d76,
        0x8d82, 0x8d70, 0x906f,
    ];

    #[test]
    fn every_format_is_known_in_the_same_way_everywhere() {
        for internal in ALL {
            let format = Integers::of(internal).unwrap();
            let stored = format.texture.block_bytes() as usize;
            assert_eq!(
                stored,
                format.client_bytes() + format.fourth().len(),
                "{internal:#x}"
            );
            assert_eq!(super::super::native_bpp(internal), Some(stored));
            assert_eq!(super::super::raw_layout(internal), Some(format.client()));
            assert!(are_in(format.client().0));
            // Only those with three channels are no targets.
            let raw = raw_target(internal);
            assert_eq!(raw.is_some(), format.channels != 3, "{internal:#x}");
            if let Some(raw) = raw {
                assert_eq!(raw.texture(), format.texture);
                assert_eq!(raw.class() == TexelClass::Sint, format.signed);
                assert_eq!(raw.channels(), format.channels);
                assert_eq!(of_raw_target(raw), Some(internal));
            }
        }
        assert_eq!(Integers::of(0x8058), None);
        assert_eq!(raw_target(0x8058), None);
    }

    #[test]
    fn numbers_keep_their_value_or_become_the_nearest_one() {
        let of = |internal| Integers::of(internal).unwrap();
        let store = |format: Integers, numbers| {
            let mut texel = vec![0; format.texture.block_bytes() as usize];
            format.join(numbers, &mut texel);
            texel
        };
        for internal in ALL {
            let format = of(internal);
            let small = [1, 2, 3, 1];
            let mut want = [0, 0, 0, 1];
            let known = usize::from(format.channels).min(3);
            want[..known].copy_from_slice(&small[..known]);
            assert_eq!(format.split(&store(format, small)), want, "{internal:#x}");
            let least = format.split(&store(format, [i64::MIN; 4]))[0];
            let most = format.split(&store(format, [i64::MAX; 4]))[0];
            let bits = format.bits()[0];
            let limits = match format.signed {
                true => (-1 << (bits - 1), (1 << (bits - 1)) - 1),
                false => (0, (1 << bits) - 1),
            };
            assert_eq!((least, most), limits, "{internal:#x}");
        }
        // RGB10_A2UI has its last number in the two highest bits.
        assert_eq!(store(of(0x906f), [1023, 0, 1, 3]), [0xff, 0x03, 0x10, 0xc0]);

        let mut out = [0; 8];
        let row = [-1i32, 300].map(i32::to_le_bytes);
        // Two texels of R32I in RG8I, and one in RGB16UI.
        of(0x8237).convert(row.as_flattened(), of(R32I), &mut out[..4]);
        assert_eq!(out[..4], [255, 0, 127, 0]);
        of(0x8d77).convert(&row[1], of(R32I), &mut out);
        assert_eq!(out, [44, 1, 0, 0, 0, 0, 1, 0]);
    }

    #[test]
    fn programs_read_texels_as_they_are_or_with_four_wide_numbers() {
        let format = Integers::of(0x8237).unwrap();
        assert!(format.read_as(RG_INTEGER, BYTE) && format.read_as(RGBA_INTEGER, INT));
        assert!(!format.read_as(RG_INTEGER, INT) && !format.read_as(RGBA_INTEGER, UINT));
        let row = [0xff, 5];
        let mut same = [0; 2];
        format.unpack(&row, RG_INTEGER, BYTE, &mut same);
        assert_eq!(same, row);
        let mut wide = [0; 16];
        format.unpack(&row, RGBA_INTEGER, INT, &mut wide);
        assert_eq!(wide, *[-1i32, 5, 0, 1].map(i32::to_le_bytes).as_flattened());
        let mut known = [0; 6];
        let three = Integers::of(0x8d7d).unwrap();
        three.unpack(&[1, 2, 3, 1, 4, 5, 6, 1], RGB_INTEGER, U8, &mut known);
        assert_eq!(known, [1, 2, 3, 4, 5, 6]);
    }
}
