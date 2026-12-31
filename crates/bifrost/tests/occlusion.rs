//! Decode Tiler +128 and Draw +26 words independently from v7.xml.
//! Synthetic report contents exercise retirement arithmetic, not rendering.
use g31_bifrost::{
    Error, isa,
    occlusion::{Counter, bytes, validate},
    raster::{Primitive, RasterState},
    triangle::{Addresses, GEOMETRY_BYTES, SampleMode, Stages, StoreOrder, Triangle},
};

const A: Addresses = Addresses {
    geometry: 0x0800_0000,
    fragment: 0x0300_0000,
    code: 0x0400_0000,
    heap: 0x0500_0000,
    target: 0x0600_0000,
};
const REPORT: u64 = 0x0a00_0000;
const DRAW: Triangle = Triangle {
    points: [[-1., -1.], [1., -1.], [-1., 1.]],
    size: [32, 32],
    stride: 128,
    color: [0; 4],
    clear: g31_bifrost::ClearColor::unorm([0; 4]),
};

fn read(b: &[u8; GEOMETRY_BYTES]) -> (u32, u64) {
    let draw = 192 + 128;
    let flags = u32::from_le_bytes(b[draw..draw + 4].try_into().unwrap());
    let ptr = draw + 4 * 26;
    (
        (flags >> 3) & 3,
        u64::from_le_bytes(b[ptr..ptr + 8].try_into().unwrap()),
    )
}

#[test]
fn sparse_counter_span_and_top_address_keep_all_physical_core_slots() {
    const LIMIT: u64 = 1 << 32;
    assert_eq!(bytes(0), Err(Error::InvalidExtent));
    for span in 1..=64 {
        let present = (1u64 << (span - 1)) | 1;
        let len = span * 8;
        let base = LIMIT - len as u64;
        let counter = Counter::new(base, present).unwrap();
        assert_eq!(counter.bytes(), len as u64);
        assert_eq!(counter.gpu(), base);
        assert!(Counter::new(base + 8, present).is_err());
        for invalid in [0, 0x01ff_fff8, REPORT + 4, u64::MAX - 7] {
            assert!(Counter::new(invalid, present).is_err());
        }
        let mut data = vec![0u8; len + 1];
        assert_eq!(counter.sum(&data[..len]), Ok(0));
        assert!(counter.sum(&data[..len - 1]).is_err());
        assert!(counter.sum(&data).is_err());
        let high = 0x0102_0304_0506_0708u64;
        data[len - 8..len].copy_from_slice(&high.to_le_bytes());
        assert_eq!(counter.sum(&data[..len]), Ok(high));
        if span > 1 {
            data[..8].copy_from_slice(&4u64.to_le_bytes());
            assert_eq!(counter.sum(&data[..len]), Ok(high + 4));
            data[..8].fill(0xff);
            assert!(counter.sum(&data[..len]).is_err());
        }
    }
}

#[test]
fn sample_mask_discard_depth_stencil_and_primitive_bits_survive_counting() {
    let code = isa::flat_shaders();
    let report = Counter::new(REPORT, 0b1001).unwrap();
    for samples in [
        SampleMode::Single,
        SampleMode::Resolve4,
        SampleMode::Layered4,
    ] {
        for primitive in [Primitive::Points, Primitive::Lines, Primitive::Triangles] {
            for bits in 0..32 {
                let state = RasterState {
                    primitive,
                    front_ccw: bits & 1 != 0,
                    cull_front: bits & 2 != 0,
                    cull_back: bits & 4 != 0,
                    first_provoking: bits & 2 != 0,
                    sample_mask: 0x5,
                    alpha_to_coverage: bits & 8 != 0,
                    // No color writes, but samples still participate in Z/S.
                    ..RasterState::depth_restore()
                };
                let discard = bits & 16 != 0;
                let mut jobs = DRAW
                    .encode_linked_with_samples(
                        A,
                        0x809,
                        Stages {
                            code: &code,
                            fragment_entry: isa::FRAGMENT_ENTRY,
                            vertex_push: &[0; 6],
                            fragment_push: &[0; 4],
                            varying: false,
                        },
                        StoreOrder::Bgra,
                        samples,
                    )
                    .unwrap();
                if discard {
                    jobs.apply_discard();
                }
                let b = &mut jobs.geometry;
                state.apply(b, DRAW.size, true).unwrap();
                let mut expected = *b;
                validate(b, None).unwrap();
                assert_eq!(read(b), (0, 0));
                report.apply(b).unwrap();
                expected[320] |= 0x18;
                expected[424..432].copy_from_slice(&REPORT.to_le_bytes());
                assert_eq!(*b, expected);
                assert_eq!(read(b), (3, REPORT));
                validate(b, Some(report)).unwrap();
                assert!(validate(b, None).is_err());
                state.validate_primitive(b, DRAW.size, false).unwrap();
                state.validate_samples(b, samples).unwrap();
                state
                    .validate_fragment_properties(b, samples, discard, false)
                    .unwrap();
                if discard || state.alpha_to_coverage && samples != SampleMode::Single {
                    let mut early = *b;
                    early[530] &= 0x1f;
                    assert!(validate(&early, Some(report)).is_err());
                }
            }
        }
    }
}

#[test]
fn disabled_slots_and_fresh_headers_are_mandatory_and_the_pointer_cannot_alias_geometry() {
    let report = Counter::new(REPORT, 0b101).unwrap();
    let original = DRAW.encode(A, 0x809).unwrap().geometry;
    let reject = |counter: Counter, mut bad: [u8; GEOMETRY_BYTES]| {
        let before = bad;
        assert!(counter.apply(&mut bad).is_err());
        assert_eq!(bad, before);
    };
    for gpu in [
        A.geometry - 8,
        A.geometry,
        A.geometry + GEOMETRY_BYTES as u64 - 8,
    ] {
        reject(Counter::new(gpu, 0b101).unwrap(), original);
    }
    for (at, mask) in [
        (0, 1),
        (16, 8),
        (192, 1),
        (208, 12),
        (320, 8),
        (424, 1),
        (64, 8),
        (168, 1),
    ] {
        let mut bad = original;
        bad[at] ^= mask;
        reject(report, bad);
    }
    let mut restore = original;
    RasterState::apply_depth_restore(&mut restore);
    validate(&restore, None).unwrap();
    reject(report, restore);
    let mut enabled = original;
    report.apply(&mut enabled).unwrap();
    reject(report, enabled);
    assert!(validate(&enabled, Some(Counter::new(REPORT + 8, 0b101).unwrap())).is_err());
    for bit in 0..64 {
        let mut corrupt = enabled;
        corrupt[424 + bit / 8] ^= 1 << (bit % 8);
        assert!(validate(&corrupt, Some(report)).is_err());
    }
    for mode in 0u8..=3 {
        for pointer in [0u64, REPORT] {
            let mut current = original;
            current[320] |= mode << 3;
            current[424..432].copy_from_slice(&pointer.to_le_bytes());
            assert_eq!(validate(&current, None).is_ok(), mode == 0 && pointer == 0);
            assert_eq!(
                validate(&current, Some(report)).is_ok(),
                mode == 3 && pointer == REPORT
            );
        }
    }
}
