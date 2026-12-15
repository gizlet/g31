use g31_bifrost::{
    Error,
    texture::{
        BlockFormat::{self, *},
        Format,
    },
};
use g31_blocks::{decode, encode_rgtc};

#[test]
fn exact_palette_indices_cross_byte_and_row_boundaries() {
    // Red selects entries 0..7 twice. Green selects 7..0 twice.
    let red = [210, 14, 182, 154, 126, 98, 70, 42];
    let green = [21, 42, 63, 84, 105, 126, 0, 147];
    let src: Vec<_> = (0..16)
        .flat_map(|i| [red[i % 8], green[i % 8], i as u8, 255])
        .collect();
    let mut bytes = [0; 16];
    encode_rgtc(Bc5, [4, 4], &src, &mut bytes).unwrap();
    assert_eq!(
        bytes,
        [
            210, 14, 0x88, 0xc6, 0xfa, 0x88, 0xc6, 0xfa, 147, 0, 0x77, 0x39, 0x05, 0x77, 0x39,
            0x05,
        ]
    );
    let mut single = [0; 8];
    encode_rgtc(Bc4, [4, 4], &src, &mut single).unwrap();
    assert_eq!(single, bytes[..8]);
    let mut output = [0; 64];
    assert_eq!(
        decode(Bc5, false, [4, 4], &bytes, &mut output),
        Ok(Format::Rg16Unorm)
    );
    for (i, &texel) in output.as_chunks::<4>().0.iter().enumerate() {
        assert_eq!(texel, [red[i % 8], red[i % 8], green[i % 8], green[i % 8]]);
    }
}

fn component(raw: u8, signed: bool) -> i32 {
    if signed {
        i32::from(raw as i8).max(-127)
    } else {
        i32::from(raw)
    }
}

#[test]
fn every_constant_and_the_last_one_texel_mip_are_exact() {
    for raw in 0..=u8::MAX {
        for (format, signed) in [(Bc5, false), (Bc5Snorm, true)] {
            let input = [raw, !raw, 99, 201];
            let mut bytes = [0xcc; 16];
            encode_rgtc(format, [1, 1], &input, &mut bytes).unwrap();
            for (c, chunk) in bytes.as_chunks::<8>().0.iter().enumerate() {
                let value = component(input[c], signed) as u8;
                assert_eq!(chunk, &[value, value, 0, 0, 0, 0, 0, 0]);
            }
        }
    }
}

fn check_image(format: BlockFormat, width: u32, height: u32) {
    let signed = matches!(format, Bc4Snorm | Bc5Snorm);
    let channels = if matches!(format, Bc5 | Bc5Snorm) {
        2
    } else {
        1
    };
    let size = [width, height];
    let mut state = 0x6ad6_952bu32;
    let src: Vec<_> = (0..4 * width * height)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state as u8
        })
        .collect();
    let (w, h) = (width as usize, height as usize);
    let (pw, ph) = (w.next_multiple_of(4), h.next_multiple_of(4));
    let count = pw * ph / 16 * 8 * channels;
    let mut guard = vec![0x5a; count + 10];
    let blocks = &mut guard[5..5 + count];
    encode_rgtc(format, size, &src, blocks).unwrap();
    // Decode the stored partial blocks at their full physical extent.
    // All selectors outside the logical image must replicate the edge.
    let mut decoded = vec![0; pw * ph * channels * 2];
    decode(format, false, [pw as u32, ph as u32], blocks, &mut decoded).unwrap();
    for y in 0..ph {
        for x in 0..pw {
            let clamped = y.min(h - 1) * pw + x.min(w - 1);
            for c in 0..channels {
                let at = 2 * ((y * pw + x) * channels + c);
                let edge = 2 * (clamped * channels + c);
                assert_eq!(decoded[at..at + 2], decoded[edge..edge + 2]);
                let bytes = 8 * ((y / 4 * (pw / 4) + x / 4) * channels + c);
                let data = &blocks[bytes..bytes + 8];
                let actual = component(src[4 * (y.min(h - 1) * w + x.min(w - 1)) + c], signed);
                let (high, low) = (component(data[0], signed), component(data[1], signed));
                assert!(low <= actual && actual <= high);
                let bits = u64::from_le_bytes(data.try_into().unwrap());
                let index = ((bits >> (16 + 3 * (4 * (y % 4) + x % 4))) & 7) as i32;
                let step = match index {
                    0 => 0,
                    1 => 7,
                    n => n - 1,
                };
                let interpolated = (7 - step) * high + step * low;
                let error = (7 * actual - interpolated).abs();
                assert!(2 * error <= high - low);
                if actual == low || actual == high {
                    assert_eq!(error, 0);
                }
                // Check the independent decoder and its final 16-bit rounding.
                let value = u16::from_le_bytes(decoded[at..at + 2].try_into().unwrap());
                let (v, scale, maximum) = if signed {
                    (i32::from(value as i16), 32767, 127)
                } else {
                    (i32::from(value), 65535, 255)
                };
                assert!(2 * (7 * maximum * v - interpolated * scale).abs() <= 7 * maximum);
            }
        }
    }
    let mut unused = src;
    for pixel in unused.as_chunks_mut::<4>().0 {
        for byte in &mut pixel[channels..] {
            *byte = !*byte;
        }
    }
    let mut repacked = vec![0; count];
    encode_rgtc(format, size, &unused, &mut repacked).unwrap();
    assert_eq!(repacked, blocks);
    assert_eq!(guard[..5], [0x5a; 5]);
    assert_eq!(guard[5 + count..], [0x5a; 5]);
}

#[test]
fn independent_red_green_palettes_and_clamped_partial_blocks() {
    for format in [Bc4, Bc4Snorm, Bc5, Bc5Snorm] {
        for [width, height] in [
            [1, 13],
            [2, 3],
            [4, 4],
            [5, 6],
            [7, 9],
            [17, 17],
            [41, 1],
            [73, 61],
        ] {
            check_image(format, width, height);
        }
    }
}

#[test]
fn validation_is_transactional_for_both_spans() {
    let mut guards = [0xa5; 24];
    for format in [
        Bc1Rgb,
        Etc2Rgba8,
        EacR11,
        Astc {
            width: 4,
            height: 4,
        },
    ] {
        assert_eq!(
            encode_rgtc(format, [4, 4], &[0; 64], &mut guards[..8]),
            Err(Error::InvalidTarget)
        );
    }
    for (src, dst) in [(0, 16), (63, 16), (65, 16), (64, 15), (64, 17)] {
        assert_eq!(
            encode_rgtc(Bc5Snorm, [4, 4], &[0; 65][..src], &mut guards[..dst]),
            Err(Error::InvalidExtent)
        );
    }
    for size in [[0, 1], [1, 0], [16385, 4], [u32::MAX, u32::MAX]] {
        assert_eq!(
            encode_rgtc(Bc4, size, &[], &mut guards),
            Err(Error::InvalidExtent)
        );
    }
    assert_eq!(guards, [0xa5; 24]);
}
