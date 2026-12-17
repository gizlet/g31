use super::*;
use g31_abi::{Api, Compute, Header, SCATTER_FEATURES, ScatterInfo};

const DRAW: &[u8] = include_bytes!("../../../../../compiler/tests/shaders/draw/indirect.comp.spv");

// One unbranched storage read and one write, b.x[2] = b.x[0]. Neither
// counting stores nor looking for structured control flow identifies it.
fn copy_word() -> Key {
    let mut words = vec![0x07230203, 0x10300, 0, 20, 0];
    let mut op = |code, operands: &[u32]| {
        words.push(((operands.len() as u32 + 1) << 16) | code);
        words.extend_from_slice(operands);
    };
    op(17, &[1]);
    op(14, &[0, 1]);
    op(15, &[5, 14, 0x6e69616d, 0]);
    op(16, &[14, 17, 1, 1, 1]);
    op(71, &[5, 6, 4]);
    op(71, &[6, 2]);
    op(72, &[6, 0, 35, 0]);
    op(71, &[8, 33, 0]);
    op(71, &[8, 34, 0]);
    op(19, &[1]);
    op(33, &[2, 1]);
    op(21, &[3, 32, 0]);
    op(29, &[5, 3]);
    op(30, &[6, 5]);
    op(32, &[7, 12, 6]);
    op(59, &[7, 8, 12]);
    op(32, &[9, 12, 3]);
    op(43, &[3, 10, 0]);
    op(43, &[3, 12, 2]);
    op(54, &[1, 14, 0, 2]);
    op(248, &[15]);
    op(65, &[9, 16, 8, 10, 10]);
    op(61, &[3, 17, 16]);
    op(65, &[9, 19, 8, 10, 12]);
    op(62, &[19, 17]);
    op(253, &[]);
    op(56, &[]);
    Key::compute(&words, c"main", &[]).unwrap()
}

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
        let (copy, _) = hit(&d, c, copy_word(), false).unwrap();
        assert!(matches!(copy.profile, Profile::Scatter(i) if i.required_bytes == 12));
        hit(&d, c, key(INDEXED), false).unwrap();
        let blob = d.get_pipeline_cache_data(c).unwrap();
        d.destroy_pipeline_cache(c, None);
        d.destroy_device(None);
        for old in [false, true] {
            let d = if old { host(true) } else { device() };
            let c = open(&d, &blob);
            assert!(hit(&d, c, key(INDEXED), true).unwrap().1);
            let copy = hit(&d, c, copy_word(), true);
            let result = hit(&d, c, key(DRAW), true);
            if old {
                assert!(matches!(copy, Err(vk::Result::PIPELINE_COMPILE_REQUIRED)));
                let data = d.get_pipeline_cache_data(c).unwrap();
                assert!(blob::parse(0x7003, 0, &data).unwrap() == [key(INDEXED)]);
                assert!(matches!(result, Err(UNSUPPORTED)));
            } else {
                let (copied, cached) = copy.unwrap();
                assert!(
                    cached
                        && matches!(copied.profile, Profile::Scatter(i) if i.required_bytes == 12)
                );
                let (program, cached) = result.unwrap();
                assert!(cached && matches!(program.profile,Profile::Scatter(i) if i == info));
            }
            d.destroy_pipeline_cache(c, None);
            d.destroy_device(None);
        }
    }
}
