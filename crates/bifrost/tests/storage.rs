use g31_bifrost::*;
fn read(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}

const TILER: Tiler = Tiler {
    extent: [640, 480],
    samples: Samples::Four,
    features: 0x809,
    heap_gpu: 0x3000_0000,
    heap_bytes: 2 << 20,
};

#[test]
fn private_tiler_context_and_heap_cursor() {
    let (mask, bytes) = TILER.hierarchy().unwrap();
    assert_eq!(mask, 0xff);
    // 40*30 + 20*15 + 10*8 + 5*4 + 3*2 + 2*1 + 1*1 + 1*1
    assert_eq!(bytes, 12928);
    let b = TILER.encode(0x2000_0000).unwrap();
    assert_eq!(read(&b, 8), 0x40ff);
    assert_eq!(read(&b, 12), 0x01df_027f);
    assert_eq!(read(&b, 24), 0x2000_00c0);
    assert_eq!(read(&b, 196), 0x0020_0000);
    assert_eq!(read(&b, 200), 0x3000_0000);
    assert_eq!(read(&b, 208), 0x3000_0000);
    assert_eq!(read(&b, 216), 0x3020_0000);
    assert!(b[32..196].iter().all(|&x| x == 0));
    assert!(b[224..].iter().all(|&x| x == 0));
    let b2 = Tiler {
        heap_gpu: 0x3040_0000,
        ..TILER
    }
    .encode(0x2000_0100)
    .unwrap();
    assert_ne!(read(&b2, 24), read(&b, 24));
    assert_ne!(read(&b2, 208), read(&b, 208));
}

#[test]
fn a_pass_can_have_a_part_of_a_heap() {
    let whole = TILER.encode(0x2000_0000).unwrap();
    let mut part = whole;
    use_part_of_heap(&mut part, 0x3004_f000, 0x2_9000).unwrap();
    assert_eq!(read(&part, 196), 0x2_9000);
    assert_eq!([200, 208].map(|at| read(&part, at)), [0x3004_f000; 2]);
    assert_eq!(read(&part, 216), 0x3007_8000);
    assert_eq!((&part[..196], &part[224..]), (&whole[..196], &whole[224..]));
    for (start, bytes) in [(0x3004_f000, 0x800), (0x3004_f800, 0x1000), (0, 0x1000)] {
        assert!(use_part_of_heap(&mut part, start, bytes).is_err());
    }
    assert!(use_part_of_heap(&mut part[..64], 0x3004_f000, 0x1000).is_err());
}

#[test]
fn hierarchy_budget_and_limits() {
    for levels in 2..=13 {
        let large = Tiler {
            features: levels << 8,
            extent: [65536, 65536],
            ..TILER
        };
        let (mask, bytes) = large.hierarchy().unwrap();
        assert!(mask.count_ones() <= levels as u32);
        assert_eq!(mask >> 12, 1);
        assert!(bytes < large.heap_bytes && bytes % 64 == 0);
    }
    for bad in [
        Tiler {
            features: 0,
            ..TILER
        },
        Tiler {
            extent: [0, 16],
            ..TILER
        },
        Tiler {
            extent: [16, 65537],
            ..TILER
        },
        Tiler {
            heap_bytes: 64,
            ..TILER
        },
        Tiler {
            heap_gpu: 0x3000_1000,
            ..TILER
        },
        Tiler {
            heap_gpu: 0x2000_0000,
            ..TILER
        },
        Tiler {
            heap_gpu: 0xffe0_0000,
            heap_bytes: 4 << 20,
            ..TILER
        },
    ] {
        assert!(bad.encode(0x2000_0000).is_err());
    }
}

const GROUPS: Workgroups = Workgroups {
    bytes_per_group: 170,
    resident_per_core: 32,
    counts: Some([3, 5, 1]),
};

#[test]
fn sparse_core_range_and_workgroup_padding() {
    let plan = Scratch::plan(0b1001, 512, 33, Some(GROUPS)).unwrap();
    assert_eq!(plan.sizes(), [64 * 512 * 4, 256 * 4 * 8 * 4]);
    let descriptor = plan.encode(0x2000_0000, 0x3000_0000).unwrap();
    assert_eq!(read(&descriptor, 0), 2);
    assert_eq!(read(&descriptor, 4), 0x905);
    assert_eq!(read(&descriptor, 8), 0x2000_0000);
    assert_eq!(read(&descriptor, 16), 0x3000_0000);
    assert_eq!(plan.encode(0x2000_0000, 0x2000_1000), Err(Error::Overlap));
    let unused = Scratch::plan(1, 512, 0, None).unwrap();
    assert_eq!(unused.sizes(), [0, 0]);
    assert_eq!(read(&unused.encode(0, 0).unwrap(), 4), 31);
    assert_eq!(unused.encode(0, 0x3000_0000), Err(Error::InvalidScratch));
}

#[test]
fn bound_indirect_and_oversized_dispatches() {
    for counts in [None, Some([65535; 3]), Some([u32::MAX; 3])] {
        let plan = Scratch::plan(
            0x8000_0000_0000_0001,
            512,
            0,
            Some(Workgroups { counts, ..GROUPS }),
        )
        .unwrap();
        assert_eq!(plan.sizes(), [0, 256 * 32 * 64]);
        assert!(plan.encode(0, 0x1000_0000).is_ok());
        assert!(plan.encode(0, 0xffff_f000).is_err());
    }
    assert!(
        Scratch::plan(
            1,
            512,
            0,
            Some(Workgroups {
                counts: Some([0, 1, 1]),
                ..GROUPS
            })
        )
        .is_err()
    );
    assert!(Scratch::plan(0, 512, 32, None).is_err());
    assert!(Scratch::plan(0xff, 512, u32::MAX, None).is_err());
    assert!(Scratch::plan(0xff, 512, 1 << 30, None).is_err());
}
