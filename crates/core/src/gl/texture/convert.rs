//! Loops over rows of texels. The compiler makes them work on many texels at
//! once as long as nothing inside depends on the format, and nothing can go
//! beyond the end of a row. That is five to ten times as fast.
use super::*;

#[inline(always)]
fn each<const N: usize>(row: &[u8], out: &mut [u8], texel: impl Fn([u8; N]) -> [u8; 4]) {
    let texels = row.as_chunks::<N>().0.iter();
    for (to, from) in out.as_chunks_mut::<4>().0.iter_mut().zip(texels) {
        *to = texel(*from);
    }
}

/// Bytes of `format` as RGBA8, for a level with so many `channels`.
pub(super) fn bytes(format: u32, channels: u32, row: &[u8], out: &mut [u8]) {
    match format {
        RGBA => out.copy_from_slice(row),
        RGB => each(row, out, |[r, g, b]| [r, g, b, 255]),
        BGRA => each(row, out, |[b, g, r, a]| [r, g, b, a]),
        RED => each(row, out, |[r]| [r, 0, 0, 255]),
        ALPHA => each(row, out, |[a]| [0, 0, 0, a]),
        LUMINANCE => each(row, out, |[l]| [l, l, l, 255]),
        LUMINANCE_ALPHA => each(row, out, |[l, a]| [l, l, l, a]),
        _ => each(row, out, |[r, g]| [r, g, 0, 255]),
    }
    let given = match format {
        // Those have the channels that the formats of ES 2.0 say already.
        ALPHA | LUMINANCE | LUMINANCE_ALPHA => 0,
        RED => 1,
        RGB => 3,
        RGBA | BGRA => 4,
        _ => 2,
    };
    keep(channels, given, out);
}

/// Texels with all channels in one word as RGBA8.
pub(super) fn packed(ty: u32, channels: u32, row: &[u8], out: &mut [u8]) {
    let five = |v: u16| (v << 3 | v >> 2) as u8;
    match ty {
        UNSIGNED_SHORT_5_6_5 => each(row, out, |texel| {
            let v = u16::from_le_bytes(texel);
            let green = v >> 5 & 0x3f;
            let green = (green << 2 | green >> 4) as u8;
            [five(v >> 11), green, five(v & 0x1f), 255]
        }),
        UNSIGNED_SHORT_4_4_4_4 => each(row, out, |texel| {
            let v = u16::from_le_bytes(texel);
            [v >> 12, v >> 8, v >> 4, v].map(|v| (v & 0xf) as u8 * 17)
        }),
        UNSIGNED_INT_2_10_10_10_REV => each(row, out, |texel| {
            let parts = ten::split(u32::from_le_bytes(texel));
            let near = |i: usize| (parts[i] * 510 + ten::MOST[i]) / (2 * ten::MOST[i]);
            std::array::from_fn(|i| near(i) as u8)
        }),
        _ => each(row, out, |texel| {
            let v = u16::from_le_bytes(texel);
            let alpha = if v & 1 != 0 { 255 } else { 0 };
            let [r, g, b] = [v >> 11, v >> 6 & 0x1f, v >> 1 & 0x1f].map(five);
            [r, g, b, alpha]
        }),
    }
    let given = if ty == UNSIGNED_SHORT_5_6_5 { 3 } else { 4 };
    keep(channels, given, out);
}

/// Leaves out what a level with fewer channels has no room for.
fn keep(channels: u32, given: u32, out: &mut [u8]) {
    if channels < given {
        let kept = (1 << (8 * channels)) - 1;
        for texel in out.as_chunks_mut::<4>().0 {
            *texel = (u32::from_le_bytes(*texel) & kept | 0xff00_0000).to_le_bytes();
        }
    }
}

/// Replaces texels with the nearest ones that a format with fewer bits has room for.
pub(super) fn round(internal: u32, texels: &mut [u8]) {
    let bits = match internal {
        RGB565 => [5, 6, 5, 8],
        RGB5_A1 => [5, 5, 5, 1],
        RGBA4 => [4; 4],
        _ => return,
    };
    let tables = bits.map(|bits| {
        let most = (1u32 << bits) - 1;
        let table: [u8; 256] = std::array::from_fn(|value| {
            let mut near = ((value as u32 * most + 127) / 255) << (8 - bits);
            // The lower bits repeat the others.
            let mut known = bits;
            while known < 8 {
                near |= near >> known;
                known *= 2;
            }
            near as u8
        });
        table
    });
    for texel in texels.as_chunks_mut::<4>().0 {
        for (value, table) in texel.iter_mut().zip(&tables) {
            *value = table[usize::from(*value)];
        }
    }
}

/// The averages of each 2x2 texels of two rows.
pub(super) fn halve(above: &[u8], below: &[u8], out: &mut [u8]) {
    // Two channels of a texel, with room for the sum of four.
    const TWO: u32 = 0x00ff_00ff;
    let above = above.as_chunks::<4>().0.as_chunks::<2>().0;
    let below = below.as_chunks::<4>().0.as_chunks::<2>().0;
    let texels = out.as_chunks_mut::<4>().0.iter_mut();
    for ((to, [a, b]), [c, d]) in texels.zip(above).zip(below) {
        let square = [a, b, c, d].map(|texel| u32::from_le_bytes(*texel));
        let average = |shift: u32| {
            let sum: u32 = square.iter().map(|v| v >> shift & TWO).sum();
            ((sum + 0x0002_0002) >> 2 & TWO) << shift
        };
        *to = (average(0) | average(8)).to_le_bytes();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(len: usize) -> Vec<u8> {
        let next = |v: &u32| Some(v.wrapping_mul(1_103_515_245).wrapping_add(12345));
        let numbers = std::iter::successors(Some(9), next);
        numbers.map(|v| (v >> 16) as u8).take(len).collect()
    }

    #[test]
    fn rows_of_all_formats_become_rgba8() {
        for width in [1, 7, 16, 61] {
            let formats = [
                (RED, 1),
                (RG, 2),
                (RGB, 3),
                (RGBA, 4),
                (BGRA, 4),
                (ALPHA, 1),
                (LUMINANCE, 1),
                (LUMINANCE_ALPHA, 2),
            ];
            for (format, size) in formats {
                for channels in 1..=4 {
                    let row = noise(size * width);
                    let mut out = vec![0x5a; 4 * width];
                    bytes(format, channels, &row, &mut out);
                    for (p, found) in row.chunks(size).zip(out.chunks(4)) {
                        let mut texel = match format {
                            RED => [p[0], 0, 0, 255],
                            RG => [p[0], p[1], 0, 255],
                            RGB => [p[0], p[1], p[2], 255],
                            BGRA => [p[2], p[1], p[0], p[3]],
                            ALPHA => [0, 0, 0, p[0]],
                            LUMINANCE => [p[0], p[0], p[0], 255],
                            LUMINANCE_ALPHA => [p[0], p[0], p[0], p[1]],
                            _ => [p[0], p[1], p[2], p[3]],
                        };
                        if channels < 4 && !legacy_color(format) {
                            texel[channels as usize..3].fill(0);
                            texel[3] = 255;
                        }
                        assert_eq!(found, texel, "{format:x} with {channels}");
                    }
                }
            }
        }
    }

    #[test]
    fn rows_of_16_bits_become_rgba8() {
        let row: Vec<u8> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
        let layouts = [
            (UNSIGNED_SHORT_5_6_5, [5, 6, 5, 0]),
            (UNSIGNED_SHORT_4_4_4_4, [4; 4]),
            (UNSIGNED_SHORT_5_5_5_1, [5, 5, 5, 1]),
        ];
        for (ty, layout) in layouts {
            for channels in 1..=4 {
                let mut out = vec![0; 2 * row.len()];
                packed(ty, channels, &row, &mut out);
                for (v, found) in (0..=u16::MAX).zip(out.chunks(4)) {
                    let mut shift = 16;
                    let mut texel = layout.map(|bits: u32| {
                        shift -= bits;
                        let most = (1u32 << bits) - 1;
                        match bits {
                            0 => 255,
                            // To the nearest of 255 steps.
                            _ => (((u32::from(v) >> shift & most) * 255 + most / 2) / most) as u8,
                        }
                    });
                    if channels < 4 {
                        texel[channels as usize..3].fill(0);
                        texel[3] = 255;
                    }
                    let near = |(a, b): (&u8, &u8)| a.abs_diff(*b) <= 1;
                    assert!(
                        found.iter().zip(&texel).all(near),
                        "{v:x}: {found:?} {texel:?}"
                    );
                    if channels < 4 {
                        assert_eq!(found[channels as usize..3], texel[channels as usize..3]);
                        assert_eq!(found[3], 255);
                    }
                }
            }
        }
    }

    #[test]
    fn colors_go_to_the_nearest_one_of_their_format() {
        for (internal, bits) in [
            (RGB565, [5, 6, 5, 8]),
            (RGBA4, [4; 4]),
            (RGB5_A1, [5, 5, 5, 1]),
        ] {
            let all: Vec<u8> = (0..=255).flat_map(|v| [v; 4]).collect();
            let mut found = all.clone();
            round(internal, &mut found);
            for (texel, before) in found.as_chunks::<4>().0.iter().zip(0..=255u32) {
                for (&v, bits) in texel.iter().zip(bits) {
                    let most = (1u32 << bits) - 1;
                    let near = (before * most + 127) / 255;
                    // The bits of the number, again and again.
                    let bit = |i: u32| near >> (bits - 1 - i % bits) & 1;
                    let want = (0..8).fold(0, |sum, i| sum << 1 | bit(i));
                    assert_eq!(u32::from(v), want, "{internal:x}: {before}");
                }
            }
            round(RGBA8, &mut found);
            let again = found.clone();
            round(internal, &mut found);
            assert_eq!(found, again);
        }
    }

    #[test]
    fn halves_are_averages_rounded_up() {
        let (above, below) = (noise(8 * 37), noise(8 * 74)[8 * 37..].to_vec());
        let mut out = vec![0; 4 * 37];
        halve(&above, &below, &mut out);
        for (i, &found) in out.iter().enumerate() {
            let at = i / 4 * 8 + i % 4;
            let four = [above[at], above[at + 4], below[at], below[at + 4]];
            let sum: u32 = four.into_iter().map(u32::from).sum();
            assert_eq!(u32::from(found), (sum + 2) / 4);
        }
    }
}
