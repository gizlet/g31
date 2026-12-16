use super::*;
use g31_abi::{self as abi, Api, Graphics};
use std::{
    ptr,
    sync::atomic::{AtomicUsize, Ordering},
};

fn request() -> VertexGather {
    VertexGather {
        index_offset: 10,
        vertex_offset: 61,
        vertex_bytes: 211,
        width: 2,
        count: 12,
        base: -15,
        attribute: 3,
        stride: 20,
        robust: 1,
    }
}

#[test]
fn combined_prefix_and_feature_checks_precede_the_first_table_access() {
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    extern "C" fn absent() -> *const Graphics {
        CALLS.fetch_add(1, Ordering::Relaxed);
        ptr::null()
    }
    extern "C" fn shifted() -> *const Graphics {
        crate::graphics::table().wrapping_byte_add(1)
    }
    // SAFETY: the original immutable table is live throughout both views.
    // Each shortened test header can only return a null table.
    unsafe {
        let root = abi::resolve(crate::g31_get_api_v1, abi::GRAPHICS_INDEXED_FEATURES).unwrap();
        let full = root.graphics_indexed().unwrap();
        assert!(ptr::eq(&full.base, root.graphics_parameters().unwrap()));
        assert!(ptr::eq(&full.base.base, (root.graphics)()));
        let mut old = Api { ..*root };
        old.header.features = abi::GRAPHICS_PARAMETERS_FEATURES;
        assert!(old.graphics_parameters().is_some());
        assert!(old.graphics_indexed().is_none());
        old.graphics = absent;
        let mut required = abi::GRAPHICS_INDEXED_FEATURES;
        while required != 0 {
            old.header.features = root.header.features & !(1u64 << required.trailing_zeros());
            assert!(old.graphics_indexed().is_none());
            required &= required - 1;
        }
        old.header = root.header;
        old.header.bytes -= 1;
        assert!(old.graphics_indexed().is_none());
        assert_eq!(CALLS.load(Ordering::Relaxed), 0);
        old.header = root.header;
        assert!(old.graphics_indexed().is_none());
        assert_eq!(CALLS.load(Ordering::Relaxed), 1);
        old.graphics = shifted;
        assert!(old.graphics_indexed().is_none());
        let p = ptr::null_mut();
        for info in [ptr::null(), ptr::from_ref(&request())] {
            assert!((full.gather)(p, p, p, p, info).is_null());
        }
    }
}

#[test]
fn index_width_base_and_vertex_binding_are_not_reconstructed_from_one_another() {
    for width in [2, 4] {
        for count in [3, 3048, 3066] {
            for base in [i32::MIN, -15, 0, 17, i32::MAX] {
                for robust in [0, 1] {
                    let r = VertexGather {
                        width,
                        count,
                        base,
                        robust,
                        index_offset: 32 + u64::from(width),
                        ..request()
                    };
                    let v = translate(r).unwrap();
                    assert_eq!(
                        (v.width, v.count, v.base, v.robust),
                        (width, count, base, robust == 1)
                    );
                    assert_eq!(
                        (v.vertex_offset, v.vertex_bytes, v.attribute, v.stride),
                        (61, 211, 3, 20)
                    );
                    assert_eq!(v.index_offset, r.index_offset);
                    let end = r.index_offset + u64::from(width) * u64::from(count);
                    assert!(spans(&v, end, 272, GATHER_BYTES));
                    assert!(!spans(&v, end - 1, 272, GATHER_BYTES));
                    assert!(!spans(&v, end, 271, GATHER_BYTES));
                    assert!(!spans(&v, end, 272, GATHER_BYTES - 1));
                }
            }
        }
    }
    for stride in [0, 4, 2048] {
        assert!(
            translate(VertexGather {
                stride,
                ..request()
            })
            .is_some()
        );
    }
}

#[test]
fn malformed_indexed_requests_fail_without_touching_any_bo() {
    let r = request();
    for bad in [
        VertexGather { width: 1, ..r },
        VertexGather { width: 4, ..r },
        VertexGather {
            index_offset: 3,
            ..r
        },
        VertexGather { count: 0, ..r },
        VertexGather { count: 5, ..r },
        VertexGather { count: 3069, ..r },
        VertexGather { attribute: 4, ..r },
        VertexGather {
            attribute: 2051,
            ..r
        },
        VertexGather { stride: 7, ..r },
        VertexGather { stride: 2052, ..r },
        VertexGather { robust: 2, ..r },
        VertexGather {
            vertex_offset: u64::MAX,
            ..r
        },
    ] {
        assert!(translate(bad).is_none(), "{bad:?}");
    }
    for bad in [
        VertexGather {
            vertex_bytes: 0,
            ..r
        },
        VertexGather {
            index_offset: u64::MAX - 1,
            ..r
        },
        VertexGather {
            vertex_bytes: u64::MAX,
            ..r
        },
    ] {
        assert!(!spans(
            &translate(bad).unwrap(),
            u64::MAX,
            u64::MAX,
            u64::MAX
        ));
    }
}
