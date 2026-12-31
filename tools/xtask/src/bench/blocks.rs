//! Measure only the CPU materialization of a complete mip chain.
//! Upload spans include the descriptor, sampler and 64-byte row padding.
//! They do not imply any compression support on the machine running this test.
use super::*;
use BlockFormat::*;
use g31_bifrost::texture::{BlockFormat, Format};
use g31_blocks::{decode, decoded_format};

// Neither axis is a multiple of any of the block footprints. Successive
// levels end in 4x3, 2x1, 1x1, each requiring a full compressed block.
const BASE: [u32; 2] = [67, 61];
const LEVELS: usize = 7;
const ASTC: [(u8, u8); 14] = [
    (4, 4),
    (5, 4),
    (5, 5),
    (6, 5),
    (6, 6),
    (8, 5),
    (8, 6),
    (8, 8),
    (10, 5),
    (10, 6),
    (10, 8),
    (10, 10),
    (12, 10),
    (12, 12),
];

#[derive(Clone, Copy)]
struct Case {
    token: u32,
    block: BlockFormat,
    srgb: bool,
}

fn cases() -> impl Iterator<Item = Case> {
    let etc = [
        EacR11,
        EacR11Snorm,
        EacRg11,
        EacRg11Snorm,
        Etc2Rgb8,
        Etc2Rgb8,
        Etc2Rgb8A1,
        Etc2Rgb8A1,
        Etc2Rgba8,
        Etc2Rgba8,
    ]
    .into_iter()
    .enumerate()
    .map(|(i, block)| Case {
        token: 0x9270 + i as u32,
        block,
        srgb: i >= 4 && i % 2 == 1,
    });
    let astc = [false, true].into_iter().flat_map(|srgb| {
        ASTC.into_iter()
            .enumerate()
            .map(move |(i, (width, height))| Case {
                token: (if srgb { 0x93d0 } else { 0x93b0 }) + i as u32,
                block: Astc { width, height },
                srgb,
            })
    });
    let rgtc = [Bc4, Bc4Snorm, Bc5, Bc5Snorm]
        .into_iter()
        .enumerate()
        .map(|(i, block)| Case {
            token: 0x8dbb + i as u32,
            block,
            srgb: false,
        });
    etc.chain(astc).chain(rgtc)
}

// Use the public blocks.c workload's endpoint and selector patterns.
// An ASTC mode 0x42 block has a 4x4 two-bit weight grid and CEM 12
// direct RGBA endpoints. The weight stream is packed in reverse bit order.
fn astc(seed: u8) -> [u8; 16] {
    let mut bits = 0x42u128 | (12 << 13);
    for (i, (a, b)) in [(32, 224), (64, 194), (90, 186), (230, 44)]
        .into_iter()
        .enumerate()
    {
        bits |= u128::from(a + seed) << (17 + i * 16);
        bits |= u128::from(b - seed) << (25 + i * 16);
    }
    for i in 0..16 {
        let weight = (i % 4 + 2 * (i / 4) + seed) & 3;
        bits |= u128::from(weight.reverse_bits() >> 6) << (126 - 2 * i);
    }
    bits.to_le_bytes()
}
fn selector(x: u8, y: u8, seed: u8) -> u8 {
    (3 * x + y + seed) & 7
}

fn channel(bc: bool, signed: bool, seed: u8) -> [u8; 8] {
    if bc {
        let (lo, hi) = if signed {
            ((-96i8 + seed as i8) as u8, 84 - seed)
        } else {
            (24 + seed, 214 - seed)
        };
        let block = if seed.is_multiple_of(2) {
            [hi, lo]
        } else {
            [lo, hi]
        }
        .map(u64::from);
        let mut bits = block[0] | block[1] << 8;
        for i in 0..16 {
            bits |= u64::from(selector(i % 4, i / 4, seed)) << (16 + 3 * i);
        }
        bits.to_le_bytes()
    } else {
        let base = if signed {
            if seed.is_multiple_of(2) {
                (-26i8) as u8
            } else {
                31
            }
        } else {
            84 + 5 * seed
        };
        let mut bits = u64::from(base) << 56 | 0x40 << 48;
        for i in 0..16 {
            bits |= u64::from(selector(i / 4, i % 4, seed)) << (45 - 3 * i);
        }
        bits.to_be_bytes()
    }
}
fn rgb(punch: bool, seed: u8) -> [u8; 8] {
    let mut block = [0; 8];
    for i in 0..3 {
        block[i as usize] = if punch {
            ((9 + 4 * i + seed) << 3) | 2
        } else {
            ((2 + i + seed) << 4) | (13 - i)
        };
    }
    block[3] = 4;
    let mut indices = 0u32;
    for i in 0..16 {
        let s = u32::from(selector(i / 4, i % 4, seed) & 3);
        indices |= (s & 1) << i | (s >> 1) << (16 + i);
    }
    block[4..].copy_from_slice(&indices.to_be_bytes());
    block
}

struct Level {
    size: [u32; 2],
    raw: Vec<u8>,
    decoded: Vec<u8>,
}

fn data(format: BlockFormat, mip: usize) -> Result<Level> {
    let size = BASE.map(|x| (x >> mip).max(1));
    let mut raw = vec![0; format.level_bytes(size)?];
    for (i, dst) in raw
        .chunks_exact_mut(format.block_bytes() as usize)
        .enumerate()
    {
        let seed = ((i + 3 * mip) % 8) as u8;
        match format {
            Astc { .. } => dst.copy_from_slice(&astc(seed)),
            Etc2Rgb8 | Etc2Rgb8A1 => dst.copy_from_slice(&rgb(format == Etc2Rgb8A1, seed)),
            Etc2Rgba8 => {
                dst[..8].copy_from_slice(&channel(false, false, seed));
                dst[8..].copy_from_slice(&rgb(false, seed));
            }
            Bc4 | Bc4Snorm | Bc5 | Bc5Snorm | EacR11 | EacR11Snorm | EacRg11 | EacRg11Snorm => {
                let signed = matches!(format, Bc4Snorm | Bc5Snorm | EacR11Snorm | EacRg11Snorm);
                let bc = matches!(format, Bc4 | Bc4Snorm | Bc5 | Bc5Snorm);
                for (c, bytes) in dst.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                    *bytes = channel(bc, signed, seed + c as u8);
                }
            }
            _ => anyhow::bail!("unexpected optional format in required block workload"),
        }
    }
    Ok(Level {
        size,
        raw,
        decoded: Vec::new(),
    })
}

fn measure_case(Case { token, block, srgb }: Case, iterations: usize) -> Result<Value> {
    let target = decoded_format(block, srgb).context("unsupported fallback texture")?;
    let mut levels = (0..LEVELS)
        .map(|i| data(block, i))
        .collect::<Result<Vec<_>>>()?;
    for level in &mut levels {
        level.decoded.resize(target.level_bytes(level.size)?, 0);
    }
    let mut times = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let start = Instant::now();
        for level in &mut levels {
            black_box(decode(
                block,
                srgb,
                level.size,
                black_box(&level.raw),
                black_box(&mut level.decoded),
            )?);
        }
        times.push(start.elapsed().as_nanos() as f64);
    }
    let width = target.block_bytes() as usize;
    let base = &levels[0].decoded;
    ensure!(
        base[..width] != base[width..2 * width],
        "constant or invalid block workload {token:#x}"
    );
    let raw = levels.iter().map(|l| l.raw.len()).sum::<usize>();
    let decoded = levels.iter().map(|l| l.decoded.len()).sum::<usize>();
    let native = g31_linux::texture_bytes(BASE, LEVELS, Format::Block(block))?;
    let fallback = g31_linux::texture_bytes(BASE, LEVELS, target)?;
    Ok(json!({
        "api":if (0x8dbb..=0x8dbe).contains(&token){"gl"}else{"gles"},
        "token":token,"format":format!("{block:?}"),"srgb":srgb,
        "decoded_format":format!("{target:?}"),"block_size":block.dimensions(),
        "base":BASE,"mip_levels":LEVELS,"raw_bytes":raw,"decoded_bytes":decoded,
        "native_upload_bytes":native,"fallback_upload_bytes":fallback,
        "base_raw_sha256":crate::build::digest(&levels[0].raw),
        "base_decoded_sha256":crate::build::digest(base),
        "decode_ns":distribution(&times)?
    }))
}

pub(super) fn measure(iterations: usize) -> Result<Vec<Value>> {
    ensure!(iterations != 0, "missing block decoder samples");
    cases().map(|case| measure_case(case, iterations)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn required_tokens_include_every_encoding_and_every_short_mip() {
        assert!(measure(0).is_err());
        let results = measure(2).unwrap();
        let expected = (0x9270..=0x9279)
            .chain(0x93b0..=0x93bd)
            .chain(0x93d0..=0x93dd)
            .chain(0x8dbb..=0x8dbe);
        assert_eq!(results.len(), 42);
        assert_eq!(results.iter().filter(|r| r["api"] == "gles").count(), 38);
        assert_eq!(results.iter().filter(|r| r["api"] == "gl").count(), 4);
        for (r, token) in results.iter().zip(expected) {
            assert_eq!(r["token"], token);
            let srgb = matches!(token, 0x9275 | 0x9277 | 0x9279 | 0x93d0..=0x93dd);
            assert_eq!(r["srgb"], srgb);
            let unit = if matches!(token, 0x9270 | 0x9271 | 0x9274..=0x9277 | 0x8dbb | 0x8dbc) {
                8u32
            } else {
                16
            };
            let cpp = match token {
                0x9270 | 0x9271 | 0x8dbb | 0x8dbc => 2u32,
                0x93b0..=0x93bd => 8,
                _ => 4,
            };
            let (bw, bh) = if token >= 0x93b0 {
                ASTC[(token & 15) as usize]
            } else {
                (4, 4)
            };
            assert_eq!(r["block_size"], json!([bw, bh]));
            assert_eq!(r["mip_levels"], 7);
            let mut raw = 0;
            let mut decoded = 0;
            let mut native = 320;
            let mut fallback = 320;
            for (w, h) in [
                (67u32, 61u32),
                (33, 30),
                (16, 15),
                (8, 7),
                (4, 3),
                (2, 1),
                (1, 1),
            ] {
                let row = w.div_ceil(u32::from(bw)) * unit;
                let rows = h.div_ceil(u32::from(bh));
                raw += row * rows;
                decoded += w * h * cpp;
                native += row.next_multiple_of(64) * rows;
                fallback += (w * cpp).next_multiple_of(64) * h;
            }
            // Lookups can read behind the last row of such blocks.
            if matches!(bh, 5 | 6 | 10) {
                native += 64;
            }
            assert_eq!(r["raw_bytes"], raw);
            assert_eq!(r["decoded_bytes"], decoded);
            assert_eq!(r["native_upload_bytes"], native);
            assert_eq!(r["fallback_upload_bytes"], fallback);
            let samples = r["decode_ns"]["raw_ns"].as_array().unwrap();
            assert_eq!(samples.len(), 2);
            assert!(samples.iter().all(|x| x.as_f64().unwrap() > 0.));
            assert_eq!(
                r["decode_ns"]["worst"],
                samples[r["decode_ns"]["worst_index"].as_u64().unwrap() as usize]
            );
        }
    }

    #[test]
    fn blocks_carry_gradients_and_use_real_endpoints() {
        for Case { block, srgb, .. } in cases() {
            let l = data(block, 0).unwrap();
            let [bw, bh] = block.dimensions();
            assert!(!BASE[0].is_multiple_of(bw) && !BASE[1].is_multiple_of(bh));
            assert_eq!(
                data(block, 6).unwrap().raw.len(),
                block.block_bytes() as usize
            );
            let bytes = block.block_bytes() as usize;
            assert_ne!(l.raw[..bytes], l.raw[bytes..2 * bytes]);
            let mut result = vec![
                0;
                decoded_format(block, srgb)
                    .unwrap()
                    .level_bytes(BASE)
                    .unwrap()
            ];
            decode(block, srgb, BASE, &l.raw, &mut result).unwrap();
            match block {
                Astc { .. } => {
                    assert_eq!(
                        u16::from_le_bytes(l.raw[..2].try_into().unwrap()) & 2047,
                        0x42
                    );
                    if srgb {
                        assert_eq!(result[..4], [32, 64, 90, 230]);
                        assert_eq!(
                            result[(bw as usize - 1) * 4..bw as usize * 4],
                            [224, 194, 186, 44]
                        );
                    } else {
                        assert_eq!(u16::from_le_bytes(result[..2].try_into().unwrap()), 0x3004);
                    }
                }
                Etc2Rgb8 => assert_eq!(result[..4], [36, 53, 70, 255]),
                Etc2Rgba8 => assert_eq!(result[..4], [36, 53, 70, 72]),
                Etc2Rgb8A1 => assert_eq!(result[2 * 67 * 4 + 3], 0),
                Bc4 | Bc5 => assert_eq!(result[..2], [214, 214]),
                Bc4Snorm | Bc5Snorm => {
                    assert!(i16::from_le_bytes(result[..2].try_into().unwrap()) > 0)
                }
                EacR11Snorm | EacRg11Snorm => {
                    assert!(i16::from_le_bytes(result[..2].try_into().unwrap()) < 0)
                }
                EacR11 | EacRg11 => {
                    assert_eq!(u16::from_le_bytes(result[..2].try_into().unwrap()), 18569)
                }
                _ => unreachable!(),
            }
        }
    }
}
