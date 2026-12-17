use super::*;
use g31_abi::{self as abi, Api, Graphics};
use std::{
    ptr,
    sync::atomic::{AtomicUsize, Ordering},
};

fn input() -> (GraphicsDraw, IndirectDraw) {
    let vertex = ptr::without_provenance_mut(0x1000);
    (
        GraphicsDraw {
            vertices: vertex,
            vertex_offset: 128,
            vertex_stride: 12,
            vertex_count: 0,
            target: ptr::without_provenance_mut(0x2000),
            target_offset: 1280,
            row_pitch: 64,
            width: 16,
            height: 8,
            bgra: 1,
            clear: ptr::null(),
        },
        IndirectDraw {
            arguments: vertex,
            argument_offset: 32,
            indices: vertex,
            index_offset: 8,
            index_bytes: 256,
            vertex_bytes: 1152,
            attribute: 4,
            index_width: 2,
            draw_index: 0,
            robust: 0,
            first_instance: 1,
            samples: 1,
            sample_mask: 1,
            alpha_to_coverage: 0,
            first_lane: 0,
            count: 3066,
            instance: 0,
            reserved: 0,
        },
    )
}

#[test]
fn table_requires_all_preceding_features_and_the_full_root() {
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    extern "C" fn absent() -> *const Graphics {
        CALLS.fetch_add(1, Ordering::Relaxed);
        ptr::null()
    }
    extern "C" fn shifted() -> *const Graphics {
        crate::graphics::table().wrapping_byte_add(1)
    }
    // SAFETY: the real table is static. Truncated headers have no access
    // to any callback and malformed pointers are rejected before use.
    unsafe {
        let root = abi::resolve(crate::g31_get_api_v1, abi::GRAPHICS_INDIRECT_FEATURES).unwrap();
        let counted = root.graphics_count().unwrap();
        let clear = root.graphics_clear().unwrap();
        let scissors = root.graphics_scissor().unwrap();
        assert!(ptr::eq(&scissors.base, clear));
        assert!(
            (scissors.submit_scissored)(
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null(),
                ptr::null(),
                ptr::null()
            )
            .is_null()
        );
        assert!(ptr::eq(&clear.base, counted));
        assert!((clear.clear_attachment)(ptr::null_mut(), ptr::null(), ptr::null()).is_null());
        let full = root.graphics_indirect().unwrap();
        assert!(ptr::eq(&counted.base, full));
        assert!(ptr::eq(&full.base, root.graphics_indexed().unwrap()));
        assert!(ptr::eq(
            &full.base.base,
            root.graphics_parameters().unwrap()
        ));
        assert!(ptr::eq(&full.base.base.base, (root.graphics)()));
        let mut old = Api { ..*root };
        old.header.features = abi::GRAPHICS_INDEXED_FEATURES;
        assert!(old.graphics_indexed().is_some());
        assert!(old.graphics_indirect().is_none());
        old.header.features = abi::GRAPHICS_INDIRECT_FEATURES;
        assert!(old.graphics_indirect().is_some());
        assert!(old.graphics_count().is_none());
        old.header.features = abi::GRAPHICS_COUNT_FEATURES;
        assert!(old.graphics_count().is_some());
        assert!(old.graphics_clear().is_none());
        old.header.features = abi::GRAPHICS_CLEAR_FEATURES;
        assert!(old.graphics_clear().is_some());
        assert!(old.graphics_scissor().is_none());
        old.graphics = absent;
        let mut clip_bits = abi::GRAPHICS_SCISSOR_FEATURES;
        while clip_bits != 0 {
            old.header.features = root.header.features & !(1u64 << clip_bits.trailing_zeros());
            assert!(old.graphics_scissor().is_none());
            clip_bits &= clip_bits - 1;
        }
        let mut clear_bits = abi::GRAPHICS_CLEAR_FEATURES;
        while clear_bits != 0 {
            old.header.features = root.header.features & !(1u64 << clear_bits.trailing_zeros());
            assert!(old.graphics_clear().is_none());
            clear_bits &= clear_bits - 1;
        }
        let mut bits = abi::GRAPHICS_COUNT_FEATURES;
        while bits != 0 {
            old.header.features = root.header.features & !(1u64 << bits.trailing_zeros());
            assert!(old.graphics_count().is_none());
            bits &= bits - 1;
        }
        let mut required = abi::GRAPHICS_INDIRECT_FEATURES;
        while required != 0 {
            old.header.features = root.header.features & !(1u64 << required.trailing_zeros());
            assert!(old.graphics_indirect().is_none());
            required &= required - 1;
        }
        old.header = root.header;
        old.header.bytes -= 1;
        assert!(old.graphics_scissor().is_none());
        assert!(old.graphics_clear().is_none());
        assert!(old.graphics_indirect().is_none());
        assert!(old.graphics_count().is_none());
        assert_eq!(CALLS.load(Ordering::Relaxed), 0);
        old.header = root.header;
        assert!(old.graphics_indirect().is_none());
        assert_eq!(CALLS.load(Ordering::Relaxed), 1);
        assert!(old.graphics_count().is_none());
        assert_eq!(CALLS.load(Ordering::Relaxed), 2);
        old.graphics = shifted;
        assert!(old.graphics_scissor().is_none());
        assert!(old.graphics_clear().is_none());
        assert!(old.graphics_count().is_none());
        assert!(
            (counted.submit_count)(
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null(),
                ptr::null(),
                ptr::null()
            )
            .is_null()
        );
        assert!(old.graphics_indirect().is_none());
        let p = ptr::null_mut();
        let (d, r) = input();
        assert!((full.submit_indirect)(p, p, &d, &r, ptr::null()).is_null());
    }
}

#[test]
fn count_word_is_checked_without_reading_either_command_or_count() {
    let (d, r) = input();
    let end = checked(&d, &r).unwrap().target_end;
    for token in [r.arguments, r.indices, d.vertices] {
        assert_eq!(count_end(&d, end, token, 32), Some(36));
        assert_eq!(
            count_end(&d, end, token, u32::MAX as u64 - 7),
            Some(u32::MAX as u64 - 3)
        );
        for bad in [1, 2, u32::MAX as u64 - 3, u64::MAX - 3] {
            assert_eq!(count_end(&d, end, token, bad), None);
        }
    }
    assert_eq!(count_end(&d, end, ptr::null_mut(), 0), None);
    assert_eq!(count_end(&d, end, d.target.wrapping_byte_add(1), 0), None);
    assert_eq!(
        count_end(&d, end, d.target, d.target_offset - 4),
        Some(d.target_offset)
    );
    assert_eq!(count_end(&d, end, d.target, d.target_offset), None);
    assert_eq!(count_end(&d, end, d.target, end - 4), None);
    assert_eq!(count_end(&d, end, d.target, end), Some(end + 4));
}

#[test]
fn schedule_and_exact_byte_extents_match_every_supported_command_shape() {
    let (d, base) = input();
    for samples in [1, 4] {
        let cut = if samples == 1 { 3066 } else { 3048 };
        for instance in 0..INDIRECT_INSTANCES {
            for (first_lane, count) in [(0, cut), (cut, 3072 - cut)] {
                for width in [0, 2, 4] {
                    let mut r = IndirectDraw {
                        samples,
                        instance,
                        first_lane,
                        count,
                        index_width: width,
                        draw_index: 63,
                        ..base
                    };
                    if width == 0 {
                        r.indices = null_mut();
                        r.index_offset = 0;
                        r.index_bytes = 0;
                    }
                    for (mask, alpha) in [(1, 0), (7, 1), (15, 0)] {
                        r.sample_mask = mask;
                        r.alpha_to_coverage = alpha;
                        if samples == 1 && mask != 1 {
                            assert!(checked(&d, &r).is_none());
                            continue;
                        }
                        let c = checked(&d, &r).unwrap();
                        assert_eq!(c.arguments_end, if width == 0 { 48 } else { 52 });
                        assert_eq!(c.vertex_end, 1280);
                        assert_eq!(c.index_end, (width != 0).then_some(264));
                        assert_eq!(c.target_end, 1280 + 512 * u64::from(samples));
                        assert_eq!(
                            c.coverage,
                            (samples == 4).then_some((mask as u16, alpha == 1))
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn overlap_checks_use_full_input_spans_and_all_planes_even_for_empty_draws() {
    let (mut d, mut r) = input();
    d.target = d.vertices;
    assert!(checked(&d, &r).is_some());
    r.vertex_bytes += 1;
    assert!(checked(&d, &r).is_none());
    r.vertex_bytes = 0;
    // An empty ordinary draw performs no read. The helper alone knows
    // whether this execution actually requires a complete attribute.
    assert!(checked(&d, &r).is_some());
    d.vertex_offset += 1;
    assert!(checked(&d, &r).is_some());
    r.robust = 1;
    d.vertex_offset = d.target_offset;
    assert!(checked(&d, &r).is_some());
    r.samples = 4;
    // Four-sample batches reserve eight restore slots and need a
    // different capacity even though the command record is unchanged.
    assert!(checked(&d, &r).is_none());
    r.count = 3048;
    for arg in [1264, 1280, 1792, 3324] {
        r.argument_offset = arg;
        assert!(checked(&d, &r).is_none());
    }
    r.argument_offset = 3328;
    assert!(checked(&d, &r).is_some());
    r.index_offset = 3326;
    assert!(checked(&d, &r).is_none());
    r.index_offset = 3328;
    assert!(checked(&d, &r).is_some());
}

#[test]
fn reject_noncanonical_metadata_before_borrowing_handles() {
    let (d, r) = input();
    macro_rules! reject {
        ($($field:ident=$value:expr),+ $(,)?)=>{$(
            assert!(checked(&d,&IndirectDraw{$field:$value,..r}).is_none(),stringify!($field));
        )+};
    }
    reject!(
        arguments = null_mut(),
        argument_offset = 2,
        argument_offset = u64::MAX - 3,
        index_width = 0,
        index_width = 8,
        index_offset = 1,
        index_bytes = u64::MAX,
        indices = null_mut(),
        index_bytes = 0,
        vertex_bytes = u64::MAX,
        robust = 2,
        first_instance = 2,
        attribute = 2048,
        attribute = 3,
        draw_index = 64,
        samples = 2,
        sample_mask = 0,
        alpha_to_coverage = 1,
        first_lane = 3,
        count = 3065,
        count = 3069,
        instance = 4,
        reserved = 1
    );
    for bad in [
        GraphicsDraw {
            vertex_offset: u64::MAX - 3,
            ..d
        },
        GraphicsDraw {
            vertex_stride: 2052,
            ..d
        },
        GraphicsDraw {
            vertex_stride: 2,
            ..d
        },
        GraphicsDraw {
            vertex_count: 3,
            ..d
        },
        GraphicsDraw {
            vertices: null_mut(),
            ..d
        },
        GraphicsDraw {
            target: null_mut(),
            ..d
        },
        GraphicsDraw {
            target_offset: 1,
            ..d
        },
        GraphicsDraw { width: 17, ..d },
    ] {
        assert!(checked(&bad, &r).is_none());
    }
    let color = [0u8; 4];
    let first = GraphicsDraw {
        clear: color.as_ptr(),
        ..d
    };
    assert!(checked(&first, &r).is_some());
    for bad in [
        IndirectDraw { instance: 1, ..r },
        IndirectDraw { draw_index: 1, ..r },
        IndirectDraw {
            first_lane: 3066,
            count: 6,
            ..r
        },
    ] {
        assert!(checked(&first, &bad).is_none());
    }
}
