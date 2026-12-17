use super::*;
use g31_abi::{Api, Compute, Header, SCATTER_FEATURES, ScatterInfo};

const DRAW: &[u8] = include_bytes!("../../../../../compiler/tests/shaders/draw/indirect.comp.spv");

#[test]
fn only_full_providers_may_publish_the_scatter_suffix() {
    static READS: AtomicUsize = AtomicUsize::new(0);
    extern "C" fn absent() -> *const Compute {
        READS.fetch_add(1, Ordering::SeqCst);
        ptr::null()
    }
    // SAFETY: only static callbacks, including the deliberately absent
    // provider. No truncated pointer may be borrowed as a complete table.
    unsafe {
        let real = g31_abi::resolve(g31_core::g31_get_api_v1, SCATTER_FEATURES).unwrap();
        let mut api = Api {
            compute: absent,
            ..ptr::read(real)
        };
        for bit in 0..64 {
            if SCATTER_FEATURES & (1 << bit) != 0 {
                api.header = Header::new(SCATTER_FEATURES & !(1 << bit));
                assert!(api.compute_scatter().is_none());
            }
        }
        api.header = real.header;
        api.header.bytes -= 1;
        assert!(api.compute_scatter().is_none());
        assert_eq!(READS.load(Ordering::SeqCst), 0);
        api.header = real.header;
        assert!(api.compute_scatter().is_none());
        assert_eq!(READS.load(Ordering::SeqCst), 1);
        assert_eq!(
            ptr::from_ref(real.compute_scatter().unwrap()).cast::<Compute>(),
            (real.compute)()
        );
    }
}

#[test]
fn scatter_validates_reflection_and_imports_only_on_supporting_devices() {
    let device = || pipeline::creation::tests::fixture(true, true, |l, _| l.gpu_id = 0x7003);
    let d = device();
    let c = open(&d, &[]);
    // SAFETY: every device and cache is local and all tables live for the test.
    unsafe {
        let compiler = Compiler::from_device(d.handle().get().unwrap());
        let (program, cached) = hit(&d, c, key(DRAW), false).unwrap();
        assert!(!cached);
        let Profile::Scatter(info) = program.profile else {
            panic!()
        };
        assert_eq!(
            info,
            ScatterInfo {
                push_bytes: 8,
                push_mask: 3,
                required_bytes: 292,
                ..Default::default()
            }
        );
        for bad in [
            ScatterInfo {
                set: pipeline::MAX_SETS as u32,
                ..info
            },
            ScatterInfo {
                push_bytes: 7,
                ..info
            },
            ScatterInfo {
                push_bytes: 68,
                ..info
            },
            ScatterInfo {
                push_mask: 4,
                ..info
            },
            ScatterInfo {
                maintenance4: 2,
                ..info
            },
            ScatterInfo {
                required_bytes: 0,
                ..info
            },
            ScatterInfo {
                required_bytes: 4097,
                ..info
            },
            ScatterInfo {
                required_bytes: 291,
                ..info
            },
        ] {
            assert!(matches!(
                compiler.check(Profile::Scatter(bad)),
                Err(INVALID)
            ));
        }
        let earlier = Compiler {
            maintenance4: false,
            ..compiler
        };
        assert!(matches!(
            earlier.check(Profile::Scatter(ScatterInfo {
                maintenance4: 1,
                ..info
            })),
            Err(UNSUPPORTED)
        ));
        let (warm, cached) = hit(&d, c, key(DRAW), true).unwrap();
        assert!(cached && Arc::ptr_eq(&program, &warm));
        hit(&d, c, key(INDEXED), false).unwrap();
        let blob = d.get_pipeline_cache_data(c).unwrap();
        d.destroy_pipeline_cache(c, None);
        d.destroy_device(None);
        for old in [false, true] {
            let d = if old { host(true) } else { device() };
            let c = open(&d, &blob);
            assert!(hit(&d, c, key(INDEXED), true).unwrap().1);
            let result = hit(&d, c, key(DRAW), true);
            if old {
                assert!(matches!(result, Err(UNSUPPORTED)));
            } else {
                let (program, cached) = result.unwrap();
                assert!(cached && matches!(program.profile,Profile::Scatter(i) if i == info));
            }
            d.destroy_pipeline_cache(c, None);
            d.destroy_device(None);
        }
    }
}
