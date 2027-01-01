//! Formats of floats, and of integers that stand for numbers from −1 to 1 or with 16
//! bits for numbers from 0 to 1. A level keeps its texels as the program has uploaded
//! them. The GPU knows no texels of three numbers with 8 or 16 bits, so those get a
//! fourth channel, which is one. The formats of OpenGL ES 2.0 without red, green and
//! blue become colors with all four.
use super::*;

/// The largest number of RGB9_E5.
const MOST_SHARED: f32 = 65408.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Half,
    Single,
    /// 11, 11 and 10 bits without a sign.
    Packed,
    /// Three times nine bits with one exponent.
    Shared,
    /// Bytes from −127 to 127, for numbers from −1 to 1.
    Signed,
    /// The same with 16 bits.
    LongSigned,
    /// 16 bits for numbers from 0 to 1.
    Long,
}

/// The only channels of a format that has neither red nor green nor blue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Old {
    Luminance,
    Alpha,
    Both,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gl) struct Floats {
    /// Those that the program knows.
    pub channels: u8,
    kind: Kind,
    old: Option<Old>,
}

impl Floats {
    pub fn of(internal: u32) -> Option<Self> {
        let (channels, kind) = match internal {
            R16F => (1, Kind::Half),
            RG16F => (2, Kind::Half),
            RGB16F => (3, Kind::Half),
            RGBA16F => (4, Kind::Half),
            R32F => (1, Kind::Single),
            RG32F => (2, Kind::Single),
            RGB32F => (3, Kind::Single),
            RGBA32F => (4, Kind::Single),
            R11F_G11F_B10F => (3, Kind::Packed),
            RGB9_E5 => (3, Kind::Shared),
            R8_SNORM => (1, Kind::Signed),
            RG8_SNORM => (2, Kind::Signed),
            RGB8_SNORM => (3, Kind::Signed),
            RGBA8_SNORM => (4, Kind::Signed),
            R16_SNORM => (1, Kind::LongSigned),
            RG16_SNORM => (2, Kind::LongSigned),
            RGB16_SNORM => (3, Kind::LongSigned),
            RGBA16_SNORM => (4, Kind::LongSigned),
            R16 => (1, Kind::Long),
            RG16 => (2, Kind::Long),
            RGB16 => (3, Kind::Long),
            RGBA16 => (4, Kind::Long),
            _ => return Self::of_old(internal),
        };
        Some(Self {
            channels,
            kind,
            old: None,
        })
    }

    fn of_old(internal: u32) -> Option<Self> {
        let (old, kind) = match internal {
            ALPHA32F => (Old::Alpha, Kind::Single),
            LUMINANCE32F => (Old::Luminance, Kind::Single),
            LUMINANCE_ALPHA32F => (Old::Both, Kind::Single),
            ALPHA16F => (Old::Alpha, Kind::Half),
            LUMINANCE16F => (Old::Luminance, Kind::Half),
            LUMINANCE_ALPHA16F => (Old::Both, Kind::Half),
            _ => return None,
        };
        Some(Self {
            channels: if old == Old::Both { 2 } else { 1 },
            kind,
            old: Some(old),
        })
    }

    /// Channels of a texel in a level.
    fn stored(self) -> usize {
        match (self.kind, self.old) {
            (_, Some(_)) => 4,
            (Kind::Half | Kind::Signed | Kind::LongSigned | Kind::Long, _)
                if self.channels == 3 =>
            {
                4
            }
            _ => self.channels.into(),
        }
    }

    /// What OpenGL calls numbers like these.
    pub fn component_type(self) -> u32 {
        match self.kind {
            Kind::Signed | Kind::LongSigned => 0x8f9c,
            Kind::Long => 0x8c17,
            _ => FLOAT,
        }
    }

    /// Where the channels that the program knows are in a texel of a level.
    pub fn known(self) -> &'static [usize] {
        match self.old {
            Some(Old::Luminance) => &[0],
            Some(Old::Alpha) => &[3],
            Some(Old::Both) => &[0, 3],
            None => &[0, 1, 2, 3][..self.channels.into()],
        }
    }

    /// Whether the numbers are integers in memory, with a sign or without.
    pub fn is_normalized(self) -> bool {
        matches!(self.kind, Kind::Signed | Kind::LongSigned | Kind::Long)
    }

    /// Where the channels of a level come from in what the program gives, if they are not
    /// simply the first ones. 4 stands for zero and 5 for one.
    pub fn spread(self) -> Option<[u8; 4]> {
        self.old.map(|old| match old {
            Old::Luminance => [0, 0, 0, 5],
            Old::Alpha => [4, 4, 4, 0],
            Old::Both => [0, 0, 0, 1],
        })
    }

    /// The same for what a pass has left in a framebuffer.
    pub fn copied(self) -> Option<[u8; 4]> {
        self.old.map(|old| match old {
            Old::Luminance => [0, 0, 0, 5],
            Old::Alpha => [4, 4, 4, 3],
            Old::Both => [0, 0, 0, 3],
        })
    }

    /// Whether copies from a framebuffer can write the format.
    pub fn takes_copies(self) -> bool {
        self.kind != Kind::Shared
    }

    /// Bits of each number.
    pub fn bits(self) -> [u32; 4] {
        let bits = match self.kind {
            Kind::Half => [16; 4],
            Kind::Single => [32; 4],
            Kind::Packed => [11, 11, 10, 0],
            Kind::Shared => [9, 9, 9, 0],
            Kind::Signed => [8; 4],
            Kind::LongSigned | Kind::Long => [16; 4],
        };
        match self.old {
            Some(Old::Luminance) => [0; 4],
            Some(_) => [0, 0, 0, bits[3]],
            None => std::array::from_fn(|i| if i < self.channels.into() { bits[i] } else { 0 }),
        }
    }

    /// Format and type of the texels that become those of a level without a
    /// change.
    pub fn client(self) -> (u32, u32) {
        let format = match self.old {
            Some(Old::Luminance) => LUMINANCE,
            Some(Old::Alpha) => ALPHA,
            Some(Old::Both) => LUMINANCE_ALPHA,
            None => [RED, RG, RGB, RGBA][usize::from(self.channels) - 1],
        };
        let ty = match self.kind {
            Kind::Half => HALF_FLOAT,
            Kind::Single => FLOAT,
            Kind::Packed => UNSIGNED_INT_10F_11F_11F_REV,
            Kind::Shared => UNSIGNED_INT_5_9_9_9_REV,
            Kind::Signed => BYTE,
            Kind::LongSigned => SHORT,
            Kind::Long => U16,
        };
        (format, ty)
    }

    /// Bytes of a texel in the memory of a program that uses one of these types,
    /// if the format takes it.
    pub fn client_bytes(self, ty: u32) -> Option<usize> {
        let channels = usize::from(self.channels);
        match (self.kind, ty) {
            (Kind::Signed, BYTE) => Some(channels),
            (Kind::LongSigned, SHORT) | (Kind::Long, U16) => Some(2 * channels),
            (Kind::Signed | Kind::LongSigned | Kind::Long, _) => None,
            (Kind::Packed | Kind::Shared, _) if ty == self.client().1 => Some(4),
            (_, FLOAT) => Some(4 * channels),
            (Kind::Single, _) => None,
            (_, HALF_FLOAT) => Some(2 * channels),
            _ => None,
        }
    }

    /// Bytes of a texel in a level.
    pub fn bytes(self) -> usize {
        match self.kind {
            Kind::Half | Kind::LongSigned | Kind::Long => 2 * self.stored(),
            Kind::Single => 4 * self.stored(),
            Kind::Packed | Kind::Shared => 4,
            Kind::Signed => self.stored(),
        }
    }

    /// The bytes of the number one where a level has a channel that the program
    /// does not know.
    pub fn fourth(self) -> &'static [u8] {
        match (self.kind, self.channels) {
            (Kind::Half, 3) => &[0, 0x3c],
            (Kind::Signed, 3) => &[127],
            (Kind::LongSigned, 3) => &[255, 127],
            (Kind::Long, 3) => &[255, 255],
            _ => &[],
        }
    }

    /// How the GPU samples a level.
    pub fn texture(self) -> g31_linux::TextureFormat {
        use g31_linux::TextureFormat as F;
        let channels = if self.old.is_some() { 4 } else { self.channels };
        match (self.kind, channels) {
            (Kind::Half, 1) => F::R16Float,
            (Kind::Half, 2) => F::Rg16Float,
            // Passes leave any number as the alpha of these.
            (Kind::Half, 3) => F::Rgbx16Float,
            (Kind::Half, _) => F::Rgba16Float,
            (Kind::Single, 1) => F::R32Float,
            (Kind::Single, 2) => F::Rg32Float,
            (Kind::Single, 3) => F::Rgb32Float,
            (Kind::Single, _) => F::Rgba32Float,
            (Kind::Packed, _) => F::R11fG11fB10f,
            (Kind::Shared, _) => F::Rgb9E5Float,
            (Kind::Signed, 1) => F::R8Snorm,
            (Kind::Signed, 2) => F::Rg8Snorm,
            (Kind::Signed, _) => F::Rgba8Snorm,
            (Kind::LongSigned, 1) => F::R16Snorm,
            (Kind::LongSigned, 2) => F::Rg16Snorm,
            (Kind::LongSigned, 3) => F::Rgbx16Snorm,
            (Kind::LongSigned, _) => F::Rgba16Snorm,
            (Kind::Long, 1) => F::R16Unorm,
            (Kind::Long, 2) => F::Rg16Unorm,
            (Kind::Long, 3) => F::Rgbx16Unorm,
            (Kind::Long, _) => F::Rgba16Unorm,
        }
    }

    /// The color of a texel of a level. Channels that the format does not have
    /// are zero, and alpha is one.
    pub fn load(self, texel: &[u8]) -> [f32; 4] {
        let mut color = [0.0, 0.0, 0.0, 1.0];
        let known = match self.old {
            Some(_) => &mut color[..],
            None => &mut color[..self.channels.into()],
        };
        match self.kind {
            Kind::Half => {
                for (value, &bits) in known.iter_mut().zip(texel.as_chunks().0) {
                    *value = f16_to_f32(u16::from_le_bytes(bits));
                }
            }
            Kind::Single => {
                for (value, &bits) in known.iter_mut().zip(texel.as_chunks().0) {
                    *value = f32::from_le_bytes(bits);
                }
            }
            Kind::Packed => {
                let word = word(texel);
                let halves = [word << 4, word >> 11 << 4, word >> 22 << 5];
                known.copy_from_slice(&halves.map(|bits| f16_to_f32(bits as u16 & 0x7ff0)));
            }
            Kind::Shared => {
                let word = word(texel);
                let unit = f32::exp2((word >> 27) as f32 - 24.0);
                let parts = [word, word >> 9, word >> 18];
                known.copy_from_slice(&parts.map(|bits| (bits & 511) as f32 * unit));
            }
            Kind::Signed => {
                for (value, &byte) in known.iter_mut().zip(texel) {
                    // Two bytes stand for −1.
                    *value = (f32::from(byte as i8) / 127.0).max(-1.0);
                }
            }
            Kind::LongSigned => {
                for (value, &bytes) in known.iter_mut().zip(texel.as_chunks().0) {
                    *value = (f32::from(i16::from_le_bytes(bytes)) / 32767.0).max(-1.0);
                }
            }
            Kind::Long => {
                for (value, &bytes) in known.iter_mut().zip(texel.as_chunks().0) {
                    *value = f32::from(u16::from_le_bytes(bytes)) / 65535.0;
                }
            }
        }
        color
    }

    /// Write a color as a texel of a level, which has the channels of the level already.
    pub fn store(self, color: [f32; 4], texel: &mut [u8]) {
        let [r, g, b, _] = color;
        let alpha = if self.channels == 3 { 1.0 } else { color[3] };
        let color = [r, g, b, alpha];
        match self.kind {
            Kind::Half => {
                for (bits, value) in texel.as_chunks_mut().0.iter_mut().zip(color) {
                    *bits = f32_to_f16(value).to_le_bytes();
                }
            }
            Kind::Single => {
                for (bits, value) in texel.as_chunks_mut().0.iter_mut().zip(color) {
                    *bits = value.to_le_bytes();
                }
            }
            Kind::Packed => texel.copy_from_slice(&pack_r11g11b10f([r, g, b]).to_le_bytes()),
            Kind::Shared => texel.copy_from_slice(&share_exponent([r, g, b]).to_le_bytes()),
            Kind::Signed => {
                for (byte, value) in texel.iter_mut().zip(color) {
                    *byte = signed_byte(value);
                }
            }
            Kind::LongSigned => {
                for (bytes, value) in texel.as_chunks_mut().0.iter_mut().zip(color) {
                    *bytes = signed_word(value).to_le_bytes();
                }
            }
            Kind::Long => {
                for (bytes, value) in texel.as_chunks_mut().0.iter_mut().zip(color) {
                    *bytes = unsigned_word(value).to_le_bytes();
                }
            }
        }
    }

    /// Whether a program can read the texels in this form.
    pub fn read_as(self, client: Client, format: u32, ty: u32) -> bool {
        let all = client == Client::Desktop && matches!(format, RED | RG | RGB);
        let types = match ty {
            BYTE => self.kind == Kind::Signed,
            SHORT => self.kind == Kind::LongSigned,
            U16 => self.kind == Kind::Long,
            FLOAT | HALF_FLOAT => !self.is_normalized() || client == Client::Desktop,
            _ => false,
        };
        (format, ty) == self.client() || types && (format == RGBA || all)
    }

    /// A row of texels in one of these forms.
    pub fn unpack(self, row: &[u8], format: u32, ty: u32, out: &mut [u8]) {
        let stored = self.bytes();
        if (format, ty) == self.client() && self.client_bytes(ty) == Some(stored) {
            return out.copy_from_slice(row);
        }
        let count = match format {
            RED => 1,
            RG => 2,
            RGB => 3,
            _ => 4,
        };
        let step = count
            * match ty {
                FLOAT => 4,
                HALF_FLOAT | SHORT | U16 => 2,
                _ => 1,
            };
        for (texel, out) in row.chunks_exact(stored).zip(out.chunks_exact_mut(step)) {
            let color = self.load(texel);
            match ty {
                FLOAT => {
                    for (bytes, value) in out.as_chunks_mut().0.iter_mut().zip(color) {
                        *bytes = value.to_le_bytes();
                    }
                }
                HALF_FLOAT => {
                    for (bytes, value) in out.as_chunks_mut().0.iter_mut().zip(color) {
                        *bytes = f32_to_f16(value).to_le_bytes();
                    }
                }
                SHORT => {
                    for (bytes, value) in out.as_chunks_mut().0.iter_mut().zip(color) {
                        *bytes = signed_word(value).to_le_bytes();
                    }
                }
                U16 => {
                    for (bytes, value) in out.as_chunks_mut().0.iter_mut().zip(color) {
                        *bytes = unsigned_word(value).to_le_bytes();
                    }
                }
                _ => {
                    for (byte, value) in out.iter_mut().zip(color) {
                        *byte = signed_byte(value);
                    }
                }
            }
        }
    }
}

/// The nearest of the numbers from −1 to 1 that a byte has.
fn signed_byte(v: f32) -> u8 {
    (v.clamp(-1.0, 1.0) * 127.0).round_ties_even() as i8 as u8
}

fn signed_word(v: f32) -> i16 {
    (v.clamp(-1.0, 1.0) * 32767.0).round_ties_even() as i16
}

fn unsigned_word(v: f32) -> u16 {
    (v.clamp(0.0, 1.0) * 65535.0).round_ties_even() as u16
}

fn word(texel: &[u8]) -> u32 {
    u32::from_le_bytes(std::array::from_fn(|i| texel[i]))
}

/// The color that a program gives with floats of 32 or 16 bits.
pub(super) fn color_of(ty: u32, texel: &[u8]) -> [f32; 4] {
    let mut color = [0.0, 0.0, 0.0, 1.0];
    if ty == FLOAT {
        for (value, &bytes) in color.iter_mut().zip(texel.as_chunks().0) {
            *value = f32::from_le_bytes(bytes);
        }
    } else {
        for (value, &bytes) in color.iter_mut().zip(texel.as_chunks().0) {
            *value = f16_to_f32(u16::from_le_bytes(bytes));
        }
    }
    color
}

pub(super) fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = (h >> 10) & 0x1f;
    let mant = u32::from(h & 0x03ff);
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((u32::from(exp) + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// The nearest half float, or the even one of two.
pub(super) fn f32_to_f16(v: f32) -> u16 {
    let sign = (v.to_bits() >> 16) as u16 & 0x8000;
    let size = v.to_bits() & 0x7fff_ffff;
    sign | match size {
        0x7f80_0001.. => 0x7e00,
        // 65536 and above.
        0x4780_0000.. => 0x7c00,
        // Below the smallest normal value, count in steps of 2^-24.
        ..0x3880_0000 => (v.abs() * 16_777_216.0).round_ties_even() as u16,
        _ => {
            let rebased = size - (112 << 23);
            ((rebased + 0xfff + (rebased >> 13 & 1)) >> 13) as u16
        }
    }
}

/// Unsigned floats with 6, 6 and 5 bits of fraction. Too large values become
/// the largest one, as in Mesa.
fn pack_r11g11b10f(color: [f32; 3]) -> u32 {
    let [r, g, b] = color.map(|v| {
        if v.is_nan() || v == f32::INFINITY {
            u32::from(f32_to_f16(v))
        } else {
            u32::from(f32_to_f16(v.max(0.0)).min(0x7bff))
        }
    });
    r >> 4 | (g >> 4) << 11 | (b >> 5) << 22
}

/// Three numbers with nine bits each and the exponent that the largest one
/// needs. Negative ones and those that are no numbers become zero.
fn share_exponent(color: [f32; 3]) -> u32 {
    let color = color.map(|v| if v > 0.0 { v.min(MOST_SHARED) } else { 0.0 });
    let most = color.into_iter().fold(0.0, f32::max);
    // The exponent of the largest one, but none that the format does not have.
    let exponent = ((most.to_bits() >> 23) as i32 - 127).max(-16) + 1;
    let scale = |exponent: i32| f32::exp2((9 - exponent) as f32);
    let rounded = |exponent: i32, v: f32| (v * scale(exponent) + 0.5) as u32;
    let exponent = exponent + i32::from(rounded(exponent, most) == 512);
    let [r, g, b] = color.map(|v| rounded(exponent, v));
    r | g << 9 | b << 18 | ((exponent + 15) as u32) << 27
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [u32; 22] = [
        R16F,
        RG16F,
        RGB16F,
        RGBA16F,
        R32F,
        RG32F,
        RGB32F,
        RGBA32F,
        R11F_G11F_B10F,
        RGB9_E5,
        R8_SNORM,
        RG8_SNORM,
        RGB8_SNORM,
        RGBA8_SNORM,
        R16,
        RG16,
        RGB16,
        RGBA16,
        R16_SNORM,
        RG16_SNORM,
        RGB16_SNORM,
        RGBA16_SNORM,
    ];

    fn stored(format: Floats, color: [f32; 4]) -> Vec<u8> {
        let mut texel = vec![0; format.bytes()];
        format.store(color, &mut texel);
        texel
    }

    #[test]
    fn every_format_keeps_numbers_that_it_has() {
        for internal in ALL {
            let format = Floats::of(internal).unwrap();
            assert_eq!(super::super::native_bpp(internal), Some(format.bytes()));
            if let Some(raw) = raw_target(internal) {
                assert_eq!(raw.texture(), format.texture(), "{internal:#x}");
            }
            assert_eq!(format.texture().block_bytes() as usize, format.bytes());
            let color = match format.component_type() {
                0x8f9c if format.bits()[0] == 8 => [1.0, -1.0, 9.0 / 127.0, -100.0 / 127.0],
                0x8f9c => [1.0, -1.0, 9.0 / 32767.0, -7000.0 / 32767.0],
                0x8c17 => [1.0, 0.0, 9.0 / 65535.0, 40000.0 / 65535.0],
                _ => [0.75, 2.0, 0.125, 0.5],
            };
            let mut want = [0.0, 0.0, 0.0, 1.0];
            let known = ..usize::from(format.channels);
            want[known].copy_from_slice(&color[known]);
            assert_eq!(format.load(&stored(format, color)), want, "{internal:#x}");
            // A program can have them as it has uploaded them.
            let (kept, ty) = format.client();
            let bytes = format.client_bytes(ty).unwrap();
            let mut out = vec![0; bytes];
            format.unpack(&stored(format, color), kept, ty, &mut out);
            assert_eq!(out, stored(format, color)[..bytes], "{internal:#x}");
            // What a level has beyond that is the number one.
            let ones = stored(format, [1.0; 4]);
            assert_eq!(ones[bytes..], *format.fourth(), "{internal:#x}");
        }
        assert_eq!(Floats::of(RGBA8), None);
    }

    #[test]
    fn a_shared_exponent_keeps_nine_bits_of_the_largest_number() {
        let format = Floats::of(RGB9_E5).unwrap();
        let back = |color: [f32; 3]| {
            let [r, g, b] = color;
            let [r, g, b, a] = format.load(&stored(format, [r, g, b, 0.0]));
            assert_eq!(a, 1.0);
            [r, g, b]
        };
        assert_eq!(back([1.0, 0.5, 0.25]), [1.0, 0.5, 0.25]);
        assert_eq!(back([-1.0, f32::NAN, 0.0]), [0.0; 3]);
        assert_eq!(back([f32::INFINITY, 1e9, 1.0]), [65408.0, 65408.0, 0.0]);
        // 511.5 of 512 becomes the next power of two.
        assert_eq!(back([0.9995, 0.0, 0.0]), [1.0, 0.0, 0.0]);
        // The smallest numbers count in steps of 2^-24.
        assert_eq!(back([f32::exp2(-24.0), 0.0, 0.0])[0], f32::exp2(-24.0));
        assert_eq!(back([f32::exp2(-26.0), 0.0, 0.0]), [0.0; 3]);
        for i in 0..4000 {
            let v = f32::exp2(i as f32 / 125.0 - 16.0);
            let near = back([v, 0.0, 0.0])[0];
            let most = f32::max(v / 511.0, f32::exp2(-25.0));
            assert!((near - v.min(65408.0)).abs() <= most, "{v} {near}");
        }
    }

    #[test]
    fn packed_floats_come_back_with_their_fraction() {
        let format = Floats::of(R11F_G11F_B10F).unwrap();
        let color = [1.0 + 1.0 / 64.0, 3.0, 1.0 + 1.0 / 32.0, 1.0];
        assert_eq!(format.load(&stored(format, color)), color);
        let large = format.load(&stored(format, [1e9, f32::INFINITY, -1.0, 0.0]));
        assert_eq!(large, [65024.0, f32::INFINITY, 0.0, 1.0]);
    }

    #[test]
    fn bytes_with_a_sign_have_the_nearest_number_from_minus_one_to_one() {
        let format = Floats::of(RGBA8_SNORM).unwrap();
        assert_eq!(
            stored(format, [-7.0, 0.5, f32::INFINITY, -0.01]),
            [129, 64, 127, 255]
        );
        assert_eq!(format.load(&[128, 129, 0, 127]), [-1.0, -1.0, 0.0, 1.0]);
        for byte in -127..=127i8 {
            let texel = [byte as u8; 4];
            assert_eq!(stored(format, format.load(&texel)), texel);
        }
        let (es, desktop) = (Client::Es, Client::Desktop);
        let red = Floats::of(R8_SNORM).unwrap();
        assert!(red.read_as(es, RGBA, BYTE) && red.read_as(es, RED, BYTE));
        assert!(!red.read_as(es, RGBA, FLOAT) && red.read_as(desktop, RGBA, FLOAT));
        assert!(!Floats::of(R16F).unwrap().read_as(es, RGBA, BYTE));
        let mut four = [9; 8];
        red.unpack(&[200, 5], RGBA, BYTE, &mut four);
        assert_eq!(four, [200, 0, 0, 127, 5, 0, 0, 127]);
    }

    #[test]
    fn programs_read_floats_as_they_are_or_with_four_wide_numbers() {
        let format = Floats::of(RG16F).unwrap();
        let (es, desktop) = (Client::Es, Client::Desktop);
        assert!(format.read_as(es, RG, HALF_FLOAT) && format.read_as(es, RGBA, FLOAT));
        assert!(!format.read_as(es, RG, FLOAT) && !format.read_as(es, RGBA, U8));
        assert!(format.read_as(desktop, RED, FLOAT) && !format.read_as(desktop, RGBA, U8));
        let texel = stored(format, [0.5, -2.0, 7.0, 7.0]);
        let mut wide = [0; 16];
        format.unpack(&texel, RGBA, FLOAT, &mut wide);
        let want = [0.5f32, -2.0, 0.0, 1.0].map(f32::to_le_bytes);
        assert_eq!(wide, *want.as_flattened());
        let mut red = [0; 4];
        format.unpack(&texel, RED, FLOAT, &mut red);
        assert_eq!(red, want[0]);
    }
}
