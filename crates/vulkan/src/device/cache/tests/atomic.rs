use super::*;
use g31_abi::{
    ATOMIC_FEATURES, Api, AtomicInfo, COMPUTE_ATOMIC, Compute, Header, INDIRECT_FEATURES,
};

const ADD: &[u8] =
    include_bytes!("../../../../../compiler/tests/shaders/atomic/uint-add-return.spv");
const CAS: &[u8] =
    include_bytes!("../../../../../compiler/tests/shaders/atomic/int-cas-discard.spv");

#[test]
fn short_providers_are_filtered_before_fetching_the_atomic_table() {
    static READS: AtomicUsize = AtomicUsize::new(0);
    extern "C" fn absent() -> *const Compute {
        READS.fetch_add(1, Ordering::SeqCst);
        ptr::null()
    }
    extern "C" fn misaligned() -> *const Compute {
        ptr::without_provenance(1)
    }
    // SAFETY: the immutable table consists solely of a header and callbacks.
    // Neither absent nor unaligned pointers may be borrowed as tables.
    unsafe {
        let core = g31_abi::resolve(g31_core::g31_get_api_v1, ATOMIC_FEATURES).unwrap();
        let mut api = Api {
            compute: absent,
            ..ptr::read(core)
        };
        for features in [
            INDIRECT_FEATURES,
            COMPUTE_ATOMIC,
            ATOMIC_FEATURES & !g31_abi::COMPUTE_INDIRECT,
        ] {
            api.header = Header::new(features);
            assert!(api.compute_atomic().is_none());
        }
        api.header = Header::new(ATOMIC_FEATURES);
        api.header.bytes -= 1;
        assert!(api.compute_atomic().is_none());
        assert_eq!(READS.load(Ordering::SeqCst), 0);
        api.header = core.header;
        assert!(api.compute_atomic().is_none());
        assert_eq!(READS.load(Ordering::SeqCst), 1);
        api.compute = misaligned;
        assert!(api.compute_atomic().is_none());
        assert_eq!(
            ptr::from_ref(core.compute_atomic().unwrap()).cast::<Compute>(),
            (core.compute)()
        );
    }
}

#[test]
fn atomic_cache_revalidates_reflection_and_filters_the_old_compute_prefix() {
    let device = || pipeline::creation::tests::fixture(true, true, |l, _| l.gpu_id = 0x7003);
    let d = device();
    let c = open(&d, &[]);
    let samples = [(ADD, 4, 1), (CAS, 8, 0)];
    // SAFETY: all devices and caches are owned by this test and the
    // compiler's static callbacks outlive the imported tokens.
    unsafe {
        let compiler = Compiler::from_device(d.handle().get().unwrap());
        let counter = AtomicInfo {
            local_x: 64,
            push_bytes: 248,
            ..Default::default()
        };
        compiler.check(Profile::Atomic(counter)).unwrap();
        for bad in [
            AtomicInfo {
                reserved: 1,
                ..counter
            },
            AtomicInfo {
                push_mask: 1 << 62,
                ..counter
            },
            AtomicInfo {
                push_mask: 1,
                push_bytes: 0,
                ..counter
            },
            AtomicInfo {
                local_x: 0,
                ..counter
            },
            AtomicInfo {
                local_x: 65,
                ..counter
            },
            AtomicInfo { set: 8, ..counter },
            AtomicInfo {
                push_bytes: 3,
                ..counter
            },
            AtomicInfo {
                push_bytes: 252,
                ..counter
            },
            AtomicInfo {
                return_values: 2,
                ..counter
            },
        ] {
            assert!(matches!(compiler.check(Profile::Atomic(bad)), Err(INVALID)));
        }
        for (module, push_bytes, return_values) in samples {
            let (program, cached) = hit(&d, c, key(module), false).unwrap();
            assert!(!cached);
            let Profile::Atomic(info) = program.profile else {
                panic!()
            };
            assert_eq!(
                info,
                AtomicInfo {
                    set: 0,
                    binding: 0,
                    local_x: 7,
                    push_bytes,
                    return_values,
                    reserved: 0,
                    push_mask: (1u64 << (push_bytes / 4)) - 1,
                }
            );
            let (warm, cached) = hit(&d, c, key(module), true).unwrap();
            assert!(cached && Arc::ptr_eq(&program, &warm));
        }
        hit(&d, c, key(INDEXED), false).unwrap();
        let blob = d.get_pipeline_cache_data(c).unwrap();
        d.destroy_pipeline_cache(c, None);
        d.destroy_device(None);
        for old in [false, true] {
            let d = if old { host(true) } else { device() };
            let c = open(&d, &blob);
            assert!(hit(&d, c, key(INDEXED), true).unwrap().1);
            for (module, _, _) in samples {
                let result = hit(&d, c, key(module), true);
                if old {
                    assert!(matches!(result, Err(UNSUPPORTED)));
                } else {
                    let (program, cached) = result.unwrap();
                    assert!(cached && matches!(program.profile, Profile::Atomic(_)));
                }
            }
            if old {
                let data = d.get_pipeline_cache_data(c).unwrap();
                let keys = blob::parse(0x7003, 0, &data).unwrap();
                assert!(keys.len() == 1 && keys[0] == key(INDEXED));
            }
            d.destroy_pipeline_cache(c, None);
            d.destroy_device(None);
        }
    }
}
