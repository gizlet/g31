use super::*;
use std::{
    ptr,
    sync::atomic::{AtomicBool, Ordering},
};

const PREFIX: u64 = g31_abi::COMPUTE | g31_abi::COMPUTE_1D;

#[test]
fn old_clients_keep_the_same_prefix_and_old_providers_never_expose_the_tail() {
    static CALLED: AtomicBool = AtomicBool::new(false);
    extern "C" fn old() -> *const Compute {
        CALLED.store(true, Ordering::Relaxed);
        ptr::null()
    }
    // SAFETY: these are static core tables with a copied root of function
    // pointers. The stand-in does not expose storage for the new subtable.
    unsafe {
        let api =
            g31_abi::resolve(crate::g31_get_api_v1, PREFIX | g31_abi::COMPUTE_UNIFORMS).unwrap();
        let prefix = g31_abi::resolve(crate::g31_get_api_v1, PREFIX).unwrap();
        let ext = api.compute_uniforms().unwrap();
        assert!(ptr::eq((prefix.compute)(), &ext.base));
        let mut prior = ptr::read(api);
        prior.compute = old;
        prior.header.features &= !g31_abi::COMPUTE_UNIFORMS;
        assert!(prior.compute_uniforms().is_none());
        assert!(!CALLED.load(Ordering::Relaxed));
        prior.header.features |= g31_abi::COMPUTE_UNIFORMS;
        assert!(prior.compute_uniforms().is_none());
        assert!(CALLED.load(Ordering::Relaxed));
        let mut sentinel = 0xcafe_u32;
        assert!(!(ext.read_uniform)(
            null_mut(),
            null_mut(),
            0,
            &mut sentinel
        ));
        assert_eq!(sentinel, 0xcafe);
    }
}

#[test]
fn uniform_packing_respects_declared_push_size_and_never_truncates_an_overflow() {
    let mut m = compile_spirv(
        include_bytes!("../../../compiler/tests/shaders/mad.spv"),
        "main",
        &[],
    )
    .unwrap();
    let words = [0x9977_8855u32, 7, 9];
    let src = words.map(u32::to_le_bytes);
    let bytes = src.as_flattened();
    let mut result = Uniforms {
        count: 99,
        ..Default::default()
    };
    let handle = ptr::from_ref(&m).cast_mut().cast();
    // SAFETY: reflection only borrows the module through each individual call.
    unsafe {
        assert!(!uniforms(null_mut(), &mut result));
        assert_eq!(result.count, 99);
        assert!(!uniforms(handle, null_mut()));
        assert!(uniforms(handle, &mut result));
        assert_eq!(result, Uniforms::default());
    }
    assert_eq!(input_bytes(&m), Some(12));
    assert_eq!(&constants(&m, bytes).unwrap().0[..3], &words);
    m.push_bytes = 4;
    let field = |offset| g31_compiler::spirv::UniformWord {
        set: 1,
        binding: 5,
        offset,
    };
    m.uniforms = vec![field(4), field(252)];
    let handle = ptr::from_ref(&m).cast_mut().cast();
    assert!(unsafe { uniforms(handle, &mut result) });
    assert_eq!(result.count, 2);
    assert_eq!(
        result.words[1],
        UniformWord {
            set: 1,
            binding: 5,
            offset: 252
        }
    );
    let (values, count) = constants(&m, bytes).unwrap();
    assert_eq!(count, 3);
    assert_eq!(&values[..count], &words);
    assert!(constants(&m, &bytes[..4]).is_none());
    assert!(constants(&m, &[0; 16]).is_none());
    m.uniforms[1].offset = 5;
    assert!(!unsafe { uniforms(ptr::from_ref(&m).cast_mut().cast(), &mut result) });
    assert_eq!(result.words[1].offset, 252);
    m.uniforms = vec![field(0); 61];
    assert_eq!(input_bytes(&m), Some(248));
    m.uniforms.push(field(4));
    assert!(input_bytes(&m).is_none());
    assert!(!unsafe { uniforms(ptr::from_ref(&m).cast_mut().cast(), &mut result) });
    m.uniforms.clear();
    assert!(constants(&m, &bytes[..4]).is_none());
}

#[test]
fn real_spirv_reflection_keeps_descriptor_offsets_separate_from_push_bytes() {
    const MIXED: &[u8] = include_bytes!("../../../compiler/tests/shaders/uniform-vk-mixed.spv");
    const SET1: &[u8] = include_bytes!("../../../compiler/tests/shaders/uniform-vk-set1.spv");
    const FLOAT: &[u8] = include_bytes!("../../../compiler/tests/shaders/uniform-vk-float.spv");
    let word = |set, binding, offset| UniformWord {
        set,
        binding,
        offset,
    };
    let mixed = [
        word(0, 3, 4),
        word(0, 3, 252),
        word(0, 4, 16380),
        word(1, 3, 16),
    ];
    let set1 = [word(1, 3, 4), word(1, 3, 252)];
    let float = [word(1, 2, 0), word(1, 2, 16384)];
    // SAFETY: borrow only the process-resident table, owned compiled
    // modules and stack outputs. No device handle is required.
    unsafe {
        let ext = crate::TABLE.compute_uniforms().unwrap();
        for (spv, prefix, descriptors) in [
            (MIXED, 8, &mixed[..]),
            (SET1, 0, &set1[..]),
            (FLOAT, 0, &float[..]),
        ] {
            let mut words: Vec<_> = spv
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_le_bytes)
                .collect();
            let raw = (ext.base.compile)(
                words.as_ptr(),
                words.len(),
                c"main".as_ptr(),
                ptr::null(),
                0,
            );
            assert!(!raw.is_null());
            words.fill(0);
            let (mut set, mut binding, mut bytes) = (99, 99, 99);
            assert!((ext.base.reflect)(raw, &mut set, &mut binding, &mut bytes));
            assert_eq!(bytes, prefix);
            let mut reflected = std::mem::MaybeUninit::uninit();
            assert!((ext.uniforms)(raw, reflected.as_mut_ptr()));
            let reflected = reflected.assume_init();
            assert_eq!(reflected.count as usize, descriptors.len());
            assert_eq!(&reflected.words[..descriptors.len()], descriptors);
            assert!(
                reflected.words[descriptors.len()..]
                    .iter()
                    .all(|w| *w == UniformWord::default())
            );
            let m = &*raw.cast::<Module>();
            let supplied = prefix as usize / 4 + descriptors.len();
            let data = [19u32, 7, 0xffff_fffb, 0xabc0_0123, 31, 0x7abc_5f09];
            let packed = data.map(u32::to_le_bytes);
            let block = &packed.as_flattened()[..4 * supplied];
            let (constants_used, count) = constants(m, block).unwrap();
            assert_eq!(count, supplied);
            assert_eq!(&constants_used[..count], &data[..count]);
            assert!(constants(m, &block[..prefix as usize]).is_none());
            if m.kernel.indexed() {
                let job = m
                    .kernel
                    .job_1d(
                        0x200_0000,
                        0x300_0000,
                        0x400_0200,
                        &constants_used[..count],
                        3,
                        m.local_size[0],
                    )
                    .unwrap();
                assert_eq!(&job[328..328 + block.len()], block);
            }
            (ext.base.destroy)(raw);
        }
    }
}
