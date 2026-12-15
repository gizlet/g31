use super::*;

fn level(token: u32, size: [u32; 2], reserved: usize) -> (Arc<Level>, Arc<AtomicUsize>) {
    let budget = Arc::new(AtomicUsize::new(reserved));
    let len = spec(token).unwrap().bytes(size).unwrap();
    let data = Pixels::allocate(&budget, len).unwrap();
    (
        Arc::new(Level::new(size, token, Source::Blocks(data))),
        budget,
    )
}
fn raw(l: &Level) -> &[u8] {
    let Source::Blocks(data) = &l.source else {
        unreachable!()
    };
    &data.bytes
}
fn modify(l: &mut Arc<Level>) -> &mut [u8] {
    let Source::Blocks(data) = &mut Arc::get_mut(l).unwrap().source else {
        unreachable!()
    };
    &mut data.bytes
}
fn patch_data(budget: &Arc<AtomicUsize>, size: [u32; 2], rg: [u8; 2]) -> Pixels {
    let mut pixels = Pixels::new(budget, size).unwrap();
    for pixel in pixels.bytes.as_chunks_mut::<4>().0 {
        pixel[..2].copy_from_slice(&rg);
    }
    pixels
}

#[test]
fn one_texel_update_needs_only_the_touched_block_on_a_unique_4096_level() {
    let size = [4096, 4096];
    let bytes = 8 << 20;
    // Simulate other retained levels without allocating another 88 MiB.
    let baseline = MAX_STORAGE - bytes - 4 - 8;
    let (mut source, budget) = level(0x8dbb, size, baseline);
    modify(&mut source).fill(17);
    let before = source.clone();
    let pixel = || patch_data(&budget, [1, 1], [200, 0]);
    // The old generation must survive if a queued draw requires a copy.
    assert_eq!(
        update(&mut source, [0, 0], [1, 1], pixel(), false),
        Err(OUT_OF_MEMORY)
    );
    assert!(Arc::ptr_eq(&before, &source));
    assert_eq!(budget.load(Ordering::Acquire), baseline + bytes);
    assert!(raw(&before).iter().all(|&v| v == 17));
    drop(before);
    let allocation = raw(&source).as_ptr();
    update(&mut source, [0, 0], [1, 1], pixel(), false).unwrap();
    assert_eq!(allocation, raw(&source).as_ptr());
    assert_eq!(&raw(&source)[..2], &[200, 17]);
    assert!(raw(&source)[8..].iter().all(|&v| v == 17));
    assert_eq!(budget.load(Ordering::Acquire), baseline + bytes);
    drop(source);
    assert_eq!(budget.load(Ordering::Acquire), baseline);
}

#[test]
fn tail_patch_clamps_edge_samples_and_leaves_all_previous_blocks_and_snapshots_intact() {
    let (mut l, budget) = level(0x8dbe, [1023, 1021], 0);
    let old = l.clone();
    let data = patch_data(&budget, [3, 1], [(-45i8) as u8, 72]);
    update(&mut l, [1020, 1020], [3, 1], data, true).unwrap();
    let len = raw(&old).len();
    assert_eq!(raw(&l)[..len - 16], raw(&old)[..len - 16]);
    assert!(raw(&old).iter().all(|&v| v == 0));
    let block = &raw(&l)[len - 16..];
    assert_eq!(block[..2], [(-45i8) as u8; 2]);
    assert_eq!(block[8..10], [72; 2]);
    assert_eq!(budget.load(Ordering::Acquire), 2 * len);
    drop(old);
    assert_eq!(budget.load(Ordering::Acquire), len);
}

#[test]
fn partial_origin_reconstructs_the_uncovered_rows_and_columns_with_the_original_pitch() {
    let (mut l, budget) = level(0x8dbe, [11, 10], 0);
    for (i, block) in modify(&mut l)
        .as_chunks_mut::<16>()
        .0
        .iter_mut()
        .enumerate()
    {
        block[..2].fill((-80 + i as i8) as u8);
        block[8..10].fill(10 + i as u8);
    }
    let before = l.clone();
    let data = patch_data(&budget, [5, 6], [42, (-52i8) as u8]);
    update(&mut l, [0, 0], [5, 6], data, true).unwrap();
    for i in [2, 5, 6, 7, 8] {
        assert_eq!(
            raw(&l)[16 * i..16 * (i + 1)],
            raw(&before)[16 * i..16 * (i + 1)]
        );
    }
    let mut dst = vec![0; 11 * 10 * 4];
    g31_blocks::decode(BlockFormat::Bc5Snorm, false, l.size, raw(&l), &mut dst).unwrap();
    for (i, texel) in dst.as_chunks::<4>().0.iter().enumerate() {
        let (x, y) = (i % 11, i / 11);
        let block = (x / 4 + 3 * (y / 4)) as i32;
        let expected = if x < 5 && y < 6 {
            [42, -52]
        } else {
            [-80 + block, 10 + block]
        };
        for (lane, n) in texel.as_chunks::<2>().0.iter().zip(expected) {
            assert_eq!(
                (f64::from(i16::from_le_bytes(*lane)) * 127. / 32767.).round() as i32,
                n
            );
        }
    }
}

#[test]
fn signed_and_unsigned_mips_do_not_round_to_eight_bits_before_averaging() {
    for token in [0x8dbb, 0x8dbc] {
        let (mut l, _) = level(token, [2, 2], 0);
        // Three 3/5 texels and zero average to 9/20, below the
        // quantization threshold. Premature rounding would produce 3/4.
        let (a, b, index, other) = if token == 0x8dbb {
            (0u64, 1u64, 4u64, 0u64)
        } else {
            (255, 0, 3, 1)
        };
        let selectors = index | (index << 3) | (index << 12) | (other << 15);
        modify(&mut l).copy_from_slice(&(a | (b << 8) | (selectors << 16)).to_le_bytes());
        let next = mip(&l).unwrap();
        assert_eq!(next.size, [1, 1]);
        assert_eq!(raw(&next), [0; 8]);
    }
}

// Slow whole-image oracle: enumerate every possible contributing pixel
// independently of the production tile window, then quantize once.
fn reference(l: &Level) -> Vec<u8> {
    let fmt = l.block().unwrap();
    let [w, h] = l.size.map(|v| v as usize);
    let next = mip_extent(l.size, 1);
    let [nw, nh] = next.map(|v| v as usize);
    let channels = fmt.channels() as usize;
    let mut words = vec![0; w * h * channels * 2];
    g31_blocks::decode(fmt.format, false, l.size, raw(l), &mut words).unwrap();
    let mut result = vec![0; 4 * nw * nh];
    let overlap = |d: usize, s: usize, dst: usize, src: usize| {
        ((d + 1) * src)
            .min((s + 1) * dst)
            .saturating_sub((d * src).max(s * dst))
    };
    for y in 0..nh {
        for x in 0..nw {
            let mut sums = [0.; 2];
            for (i, pixel) in words.chunks_exact(2 * channels).enumerate() {
                let area = overlap(x, i % w, nw, w) * overlap(y, i / w, nh, h);
                for (sum, &word) in sums.iter_mut().zip(pixel.as_chunks::<2>().0) {
                    let value = if fmt.signed() {
                        f64::from(i16::from_le_bytes(word))
                    } else {
                        f64::from(u16::from_le_bytes(word))
                    };
                    *sum += value * area as f64;
                }
            }
            for c in 0..channels {
                let scale = if fmt.signed() {
                    127. / 32767.
                } else {
                    255. / 65535.
                };
                result[4 * (x + y * nw) + c] =
                    (sums[c] * scale / (w * h) as f64).round() as i32 as u8;
            }
        }
    }
    let mut encoded = vec![0; fmt.bytes(next).unwrap()];
    g31_blocks::encode_rgtc(fmt.format, next, &result, &mut encoded).unwrap();
    encoded
}

#[test]
fn odd_windows_single_axis_mips_and_budget_failure_match_whole_image_oracle() {
    for token in 0x8dbb..=0x8dbe {
        for size in [
            [1, 17],
            [19, 1],
            [3, 3],
            [5, 9],
            [9, 5],
            [12, 17],
            [23, 31],
            [32, 16],
        ] {
            let (mut input, budget) = level(token, size, 0);
            for (i, n) in modify(&mut input).iter_mut().enumerate() {
                *n = ((i * 43 + 5) % 255) as u8;
            }
            let snapshot = raw(&input).to_owned();
            let expected = reference(&input);
            let reserved = MAX_STORAGE - expected.len() - snapshot.len();
            budget.store(reserved + snapshot.len() + 1, Ordering::Release);
            assert_eq!(mip(&input).err(), Some(OUT_OF_MEMORY));
            assert_eq!(raw(&input), snapshot);
            budget.store(reserved + snapshot.len(), Ordering::Release);
            let output = mip(&input).unwrap();
            assert_eq!(budget.load(Ordering::Acquire), MAX_STORAGE);
            assert_eq!(output.internal, token);
            assert_eq!(raw(&output), expected, "token={token:x} size={size:?}");
            assert_eq!(raw(&input), snapshot);
            drop((input, output));
            assert_eq!(budget.load(Ordering::Acquire), reserved);
        }
    }
}
