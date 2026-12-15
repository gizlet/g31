use g31_bifrost::*;

#[test]
fn all_shapes_and_pressure_limit() {
    for (bytes, shape) in [
        (1, (16, 16)),
        (2, (16, 8)),
        (4, (8, 8)),
        (8, (8, 4)),
        (16, (4, 4)),
    ] {
        let layout = TileLayout::select(&[bytes; 4], Samples::Four).unwrap();
        assert!(layout.pipelined);
        assert_eq!((layout.width, layout.height), shape);
        assert_eq!(layout.color_bytes, 4096);
    }
    let layout = TileLayout::select(&[16; 8], Samples::Four).unwrap();
    assert_eq!((layout.width, layout.height), (4, 4));
    assert_eq!((layout.color_bytes, layout.depth_bytes), (8192, 256));
    assert_eq!(layout.offset, [0, 1024, 2048, 3072, 4096, 5120, 6144, 7168]);
    assert!(!layout.pipelined);
    assert_eq!(
        TileLayout::select(&[16; 8], Samples::Eight),
        Err(Error::TileOverflow)
    );
    assert_eq!(
        TileLayout::select(&[16; 9], Samples::One),
        Err(Error::InvalidTarget)
    );
    assert_eq!(
        TileLayout::select(&[3], Samples::One),
        Err(Error::InvalidTarget)
    );
}

#[test]
fn unequal_targets_and_empty_slots() {
    let layout = TileLayout::select(&[1, 2, 4, 0, 8, 4], Samples::One).unwrap();
    assert_eq!((layout.width, layout.height), (16, 8));
    assert_eq!(layout.offset[..6], [0, 128, 384, 896, 896, 1920]);
    assert_eq!(layout.color_bytes, 3072);
    let layout = TileLayout::select(&[], Samples::Sixteen).unwrap();
    assert_eq!((layout.width, layout.height), (8, 8));
    assert_eq!(layout.color_bytes, 0);
    assert_eq!(layout.depth_bytes, 4096);
}

#[test]
fn compare_capacity_by_per_pixel_accounting() {
    // Exhaustively exercise sums across 0..8 slots of two different widths.
    for samples in [
        Samples::One,
        Samples::Four,
        Samples::Eight,
        Samples::Sixteen,
    ] {
        for lhs in [0u8, 1, 2, 4, 8, 16] {
            for rhs in [0u8, 1, 2, 4, 8, 16] {
                for split in 0..=8 {
                    let mut sizes = [rhs; 8];
                    sizes[..split].fill(lhs);
                    let layout = TileLayout::select(&sizes, samples);
                    let sum = u32::from(lhs) * split as u32 + u32::from(rhs) * (8 - split as u32);
                    let max_area =
                        |cap: u32| cap / (sum.max(4) * samples as u32).next_power_of_two();
                    if max_area(8192) < 16 {
                        assert_eq!(layout, Err(Error::TileOverflow));
                    } else {
                        let t = layout.unwrap();
                        assert_eq!(t.pipelined, max_area(4096) >= 16);
                        let budget = if t.pipelined { 4096 } else { 8192 };
                        assert_eq!(t.width * t.height, max_area(budget).min(256));
                        assert!(t.color_bytes <= budget && t.depth_bytes <= budget);
                        assert_eq!(t.color_bytes % 1024, 0);
                        assert!(t.offset.iter().all(|o| o % 16 == 0));
                    }
                }
            }
        }
    }
}

#[test]
fn sample_lut_and_pattern_match() {
    for (count, pattern) in [(1, 0), (4, 2), (8, 3), (16, 4)] {
        let set = Samples::try_from(count).unwrap();
        let table = set.locations();
        let coords: Vec<_> = table
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect();
        assert_eq!(pattern, set.pattern());
        assert_eq!(coords[32], 0x0080_0080);
        for i in 0..count as usize {
            assert!(!coords[..i].contains(&coords[i]));
            assert_eq!(coords[i] & 0xff0f_ff0f, 0);
        }
        assert!(coords[count as usize..32].iter().all(|&n| n == 0));
        assert!(coords[33..].iter().all(|&n| n == 0));
        if count == 4 {
            assert_eq!(
                coords[..4],
                [0x00200060, 0x006000e0, 0x00a00020, 0x00e000a0]
            );
        }
    }
    assert_eq!(Samples::try_from(2), Err(Error::InvalidSamples));
}
