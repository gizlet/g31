//! Colors as texels of an image, for clears that no pass does.
use ash::vk;
use vk::Format as F;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Unorm,
    Srgb,
    Snorm,
    Uint,
    Sint,
    /// Of 32, 16, 11 or 10 bits. The last two have no sign.
    Float,
    /// Nine bits each, and five for the exponent of all three.
    Shared,
}

/// A channel, with 0 for red and 3 for alpha, and its bits.
type Part = (usize, u32);
const BYTES: &[Part] = &[(0, 8), (1, 8), (2, 8), (3, 8)];
const SWAPPED: &[Part] = &[(2, 8), (1, 8), (0, 8), (3, 8)];
const SHORTS: &[Part] = &[(0, 16), (1, 16), (2, 16), (3, 16)];
const WORDS: &[Part] = &[(0, 32), (1, 32), (2, 32), (3, 32)];
const TEN: &[Part] = &[(0, 10), (1, 10), (2, 10), (3, 2)];

/// What a texel consists of, from its lowest bit on.
fn parts(format: F) -> Option<(Kind, &'static [Part])> {
    use Kind::*;
    Some(match format {
        F::R8_UNORM => (Unorm, &BYTES[..1]),
        F::R8_SNORM => (Snorm, &BYTES[..1]),
        F::R8_UINT => (Uint, &BYTES[..1]),
        F::R8_SINT => (Sint, &BYTES[..1]),
        F::R8G8_UNORM => (Unorm, &BYTES[..2]),
        F::R8G8_SNORM => (Snorm, &BYTES[..2]),
        F::R8G8_UINT => (Uint, &BYTES[..2]),
        F::R8G8_SINT => (Sint, &BYTES[..2]),
        F::R8G8B8A8_UNORM | F::A8B8G8R8_UNORM_PACK32 => (Unorm, BYTES),
        F::R8G8B8A8_SNORM | F::A8B8G8R8_SNORM_PACK32 => (Snorm, BYTES),
        F::R8G8B8A8_UINT | F::A8B8G8R8_UINT_PACK32 => (Uint, BYTES),
        F::R8G8B8A8_SINT | F::A8B8G8R8_SINT_PACK32 => (Sint, BYTES),
        F::R8G8B8A8_SRGB | F::A8B8G8R8_SRGB_PACK32 => (Srgb, BYTES),
        F::B8G8R8A8_UNORM => (Unorm, SWAPPED),
        F::B8G8R8A8_SRGB => (Srgb, SWAPPED),
        F::R5G6B5_UNORM_PACK16 => (Unorm, &[(2, 5), (1, 6), (0, 5)]),
        F::A1R5G5B5_UNORM_PACK16 => (Unorm, &[(2, 5), (1, 5), (0, 5), (3, 1)]),
        F::R4G4B4A4_UNORM_PACK16 => (Unorm, &[(3, 4), (2, 4), (1, 4), (0, 4)]),
        F::B4G4R4A4_UNORM_PACK16 => (Unorm, &[(3, 4), (0, 4), (1, 4), (2, 4)]),
        F::A2B10G10R10_UNORM_PACK32 => (Unorm, TEN),
        F::A2B10G10R10_UINT_PACK32 => (Uint, TEN),
        F::B10G11R11_UFLOAT_PACK32 => (Float, &[(0, 11), (1, 11), (2, 10)]),
        F::E5B9G9R9_UFLOAT_PACK32 => (Shared, &[(0, 9), (1, 9), (2, 9)]),
        F::R16_UNORM => (Unorm, &SHORTS[..1]),
        F::R16_SNORM => (Snorm, &SHORTS[..1]),
        F::R16_UINT => (Uint, &SHORTS[..1]),
        F::R16_SINT => (Sint, &SHORTS[..1]),
        F::R16_SFLOAT => (Float, &SHORTS[..1]),
        F::R16G16_UNORM => (Unorm, &SHORTS[..2]),
        F::R16G16_SNORM => (Snorm, &SHORTS[..2]),
        F::R16G16_UINT => (Uint, &SHORTS[..2]),
        F::R16G16_SINT => (Sint, &SHORTS[..2]),
        F::R16G16_SFLOAT => (Float, &SHORTS[..2]),
        F::R16G16B16A16_UNORM => (Unorm, SHORTS),
        F::R16G16B16A16_SNORM => (Snorm, SHORTS),
        F::R16G16B16A16_UINT => (Uint, SHORTS),
        F::R16G16B16A16_SINT => (Sint, SHORTS),
        F::R16G16B16A16_SFLOAT => (Float, SHORTS),
        F::R32_UINT | F::R32_SINT | F::R32_SFLOAT => (Float, &WORDS[..1]),
        F::R32G32_UINT | F::R32G32_SINT | F::R32G32_SFLOAT => (Float, &WORDS[..2]),
        F::R32G32B32A32_UINT | F::R32G32B32A32_SINT | F::R32G32B32A32_SFLOAT => (Float, WORDS),
        _ => return None,
    })
}

/// A number as sRGB stores it.
pub(in crate::device) fn encoded(linear: f32) -> f32 {
    let c = linear.clamp(0., 1.);
    if c <= 0.0031308 {
        12.92 * c
    } else {
        1.055 * c.powf(1. / 2.4) - 0.055
    }
}

fn half(v: f32) -> u32 {
    let bits = v.to_bits();
    let sign = bits >> 16 & 0x8000;
    let magnitude = f32::from_bits(bits & 0x7fff_ffff);
    let value = if v.is_nan() {
        0x7e00
    } else if magnitude >= 65520.0 {
        0x7c00
    } else if magnitude < 6.103_515_6e-5 {
        // Below the smallest normal number.
        (magnitude * 16_777_216.0).round_ties_even() as u32
    } else {
        // The exponent has another bias. Rounding may carry into it.
        let bits = magnitude.to_bits() - (112 << 23);
        let rest = bits & 0x1fff;
        let up = rest > 0x1000 || rest == 0x1000 && bits >> 13 & 1 != 0;
        (bits >> 13) + u32::from(up)
    };
    sign | value
}

/// A half float without its sign and the last of its bits. Too large numbers become the
/// largest one.
fn short(v: f32, bits: u32) -> u32 {
    let most = (31 << (bits - 5)) - 1;
    if v.is_nan() {
        return most + 2;
    }
    if v == f32::INFINITY {
        return most + 1;
    }
    let unit = f32::from_bits((127 - 112) << 23);
    let drop = 23 - (bits - 5);
    let scaled = (v.max(0.) * unit).to_bits();
    let rounded = (scaled + (1 << (drop - 1)) - 1 + (scaled >> drop & 1)) >> drop;
    rounded.min(most)
}

/// Three numbers with the exponent that the largest one needs.
fn shared(color: [f32; 3]) -> u32 {
    let color = color.map(|v| if v > 0. { v.min(65408.) } else { 0. });
    let most = color.into_iter().fold(0., f32::max);
    let exponent = ((most.to_bits() >> 23) as i32 - 127).max(-16) + 1;
    let steps = |exponent: i32, v: f32| (v * f32::exp2((9 - exponent) as f32) + 0.5) as u32;
    let exponent = exponent + i32::from(steps(exponent, most) == 512);
    let [r, g, b] = color.map(|v| steps(exponent, v));
    r | g << 9 | b << 18 | ((exponent + 15) as u32) << 27
}

/// The texel over and over again, and the bytes of one. None for formats with blocks and
/// for depths.
pub(in crate::device) fn texels(format: F, v: vk::ClearColorValue) -> Option<([u8; 16], u64)> {
    let (kind, parts) = parts(format)?;
    // SAFETY: all variants consist of four words. The kind of numbers in the format
    // says which one the application has filled in.
    let (floats, ints, uints) = unsafe { (v.float32, v.int32, v.uint32) };
    let mut texel = 0u128;
    let mut at = 0;
    for &(channel, bits) in parts {
        let all = u32::MAX >> (32 - bits);
        let scaled = |v: f32, least: f32, most: u32| {
            (v.clamp(least, 1.) * most as f32).round_ties_even() as i32 as u32 & all
        };
        let value = floats[channel];
        let word = match kind {
            _ if bits == 32 => uints[channel],
            Kind::Unorm => scaled(value, 0., all),
            Kind::Srgb if channel < 3 => scaled(encoded(value), 0., all),
            Kind::Srgb => scaled(value, 0., all),
            Kind::Snorm => scaled(value, -1., all >> 1),
            Kind::Uint => uints[channel].min(all),
            Kind::Sint => {
                let most = (all >> 1) as i32;
                ints[channel].clamp(-most - 1, most) as u32 & all
            }
            Kind::Float if bits == 16 => half(value),
            Kind::Float => short(value, bits),
            Kind::Shared => 0,
        };
        texel |= u128::from(word) << at;
        at += bits;
    }
    if kind == Kind::Shared {
        texel = shared([0, 1, 2].map(|i| floats[i])).into();
        at = 32;
    }
    let bytes = at as usize / 8;
    let texel = texel.to_le_bytes();
    Some((std::array::from_fn(|i| texel[i % bytes]), bytes as u64))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn texels_repeat_and_have_the_layout_of_their_format() {
        let value = vk::ClearColorValue {
            float32: [1.0, 0.5, 0.25, 0.0],
        };
        for (format, texel) in [
            (F::R8_UNORM, &[255][..]),
            (F::R8G8_UNORM, &[255, 128]),
            (F::R5G6B5_UNORM_PACK16, &[8, 0b1111_1100]),
            (F::R4G4B4A4_UNORM_PACK16, &[0x40, 0xf8]),
            (F::B4G4R4A4_UNORM_PACK16, &[0xf0, 0x48]),
            (F::A1R5G5B5_UNORM_PACK16, &[0b0000_1000, 0b0111_1110]),
            (F::R8G8B8A8_UNORM, &[255, 128, 64, 0]),
            (F::R8G8B8A8_SNORM, &[127, 64, 32, 0]),
            (F::B8G8R8A8_UNORM, &[64, 128, 255, 0]),
            (F::R8G8B8A8_SRGB, &[255, 188, 137, 0]),
            (F::R16G16_SFLOAT, &[0, 0x3c, 0, 0x38]),
            (F::R16G16B16A16_SFLOAT, &[0, 0x3c, 0, 0x38, 0, 0x34, 0, 0]),
            (F::R32G32_SFLOAT, &[0, 0, 0x80, 0x3f, 0, 0, 0, 0x3f]),
            // 1023, 512 and 256 with ten bits each.
            (F::A2B10G10R10_UNORM_PACK32, &[0xff, 0x03, 0x08, 0x10]),
        ] {
            let expected: Vec<u8> = texel.iter().copied().cycle().take(16).collect();
            let (all, size) = texels(format, value).unwrap();
            let want = (&expected[..], texel.len() as u64);
            assert_eq!((&all[..], size), want, "{}", format.as_raw());
        }
        assert!(texels(F::ETC2_R8G8B8_UNORM_BLOCK, value).is_none());
        let value = vk::ClearColorValue {
            int32: [-3, 200, 0, -1],
        };
        let (all, size) = texels(F::R8G8B8A8_SINT, value).unwrap();
        assert_eq!((&all[..4], size), (&[253, 127, 0, 255][..], 4));
        let (all, size) = texels(F::R32G32B32A32_SINT, value).unwrap();
        assert_eq!(
            (&all[..8], size),
            (&[253, 255, 255, 255, 200, 0, 0, 0][..], 16)
        );
    }

    #[test]
    fn halves_round_to_the_nearest_even_number() {
        for (v, bits) in [
            (0.0, 0),
            (-0.0, 0x8000),
            (1.0, 0x3c00),
            (-2.0, 0xc000),
            (65504.0, 0x7bff),
            (65519.0, 0x7bff),
            (65520.0, 0x7c00),
            (f32::NEG_INFINITY, 0xfc00),
            // Halfway between two numbers, once below and once above an even one.
            (1.0 + 1.0 / 2048.0, 0x3c00),
            (1.0 + 3.0 / 2048.0, 0x3c02),
            // The largest number below 2 that still rounds up to it.
            (2.0 - 1.0 / 2048.0, 0x4000),
            (6.103_515_6e-5, 0x0400),
            (5.960_464_5e-8, 1),
            (2.980_232_2e-8, 0),
        ] {
            assert_eq!(half(v), bits, "{v}");
        }
        // The same without a sign, with six and five bits behind the point.
        for (v, bits, want) in [
            (1.0, 11, 0x3c0),
            (1.0, 10, 0x1e0),
            (-4.0, 11, 0),
            (1e9, 11, 0x7bf),
            (f32::INFINITY, 10, 0x3e0),
        ] {
            assert_eq!(short(v, bits), want, "{v}");
        }
        assert_eq!(
            shared([1.0, 0.5, 0.25]),
            256 | 128 << 9 | 64 << 18 | 16 << 27
        );
    }
}
