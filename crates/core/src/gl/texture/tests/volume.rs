use super::*;
use g31_compiler::graphics::SamplerKind;

fn sample(kind: SamplerKind) -> Sample {
    current(|c| c.textures.capture_kind(0, kind).map(Some)).unwrap()
}

fn layer(s: &Sample, index: usize) -> &[u8] {
    let Source::Owned(p) = &s.array.as_ref().unwrap().layers[index].source else {
        panic!()
    };
    &p.bytes
}

#[test]
fn volume_capture_preserves_slice_stride_and_copy_on_write() {
    let _session = Session::open();
    let mut names = [0; 2];
    // SAFETY: two writable names.
    unsafe { generate(2, names.as_mut_ptr()) };
    bind(TEXTURE_2D_ARRAY, names[0]);
    bind(TEXTURE_3D, names[1]);
    assert_eq!(current(|c| integer(c, 0x806a)), names[1] as i32);
    assert_eq!(current(|c| integer(c, 0x8c1d)), names[0] as i32);
    param(TEXTURE_3D, MIN_FILTER, LINEAR);
    param(TEXTURE_3D, parameter::WRAP_R, MIRRORED);
    pixel_store(0x806d, 1);
    pixel_store(0x806e, 3);
    let bytes: Vec<_> = (0..17u8).flat_map(|z| [z; 24]).collect();
    // SAFETY: each 2x2 RGBA8 slice has three rows of storage and slice zero is skipped.
    unsafe {
        image_3d(
            TEXTURE_3D,
            0,
            RGBA8 as i32,
            2,
            2,
            16,
            0,
            RGBA,
            U8,
            bytes.as_ptr().cast(),
        )
    };
    let first = sample(SamplerKind::Tex3D);
    assert!(first.array.as_ref().unwrap().volume);
    assert_eq!(first.params.wrap_r, Wrap::Mirrored);
    assert_eq!(layer(&first, 0), [1; 16]);
    assert_eq!(layer(&first, 15), [16; 16]);
    pixel_store(0x806d, 0);
    pixel_store(0x806e, 0);
    let rgba = [44u8; 4];
    // SAFETY: one RGBA8 texel, no padding.
    unsafe {
        sub_3d(
            TEXTURE_3D,
            0,
            1,
            1,
            15,
            1,
            1,
            1,
            RGBA,
            U8,
            rgba.as_ptr().cast(),
        )
    };
    let second = sample(SamplerKind::Tex3D);
    assert_eq!(&layer(&second, 15)[12..], &rgba);
    assert_eq!(layer(&first, 15), [16; 16]);
    assert_eq!(layer(&second, 14), [15; 16]);
    // SAFETY: two live names.
    unsafe { delete(2, names.as_ptr()) };
    assert_eq!(current(|c| integer(c, 0x806a)), 0);
}

#[test]
fn immutable_volume_and_depth_comparison_are_distinct_sampler_types() {
    let _session = Session::open();
    let mut id = 0;
    // SAFETY: one writable name.
    unsafe { generate(1, &mut id) };
    bind(TEXTURE_3D, id);
    upload::storage_3d(TEXTURE_3D, 1, RGBA8, 2, 2, 24);
    let volume = sample(SamplerKind::Tex3D);
    assert_eq!(volume.array.unwrap().layers.len(), 24);
    named_texture();
    param(TARGET, MIN_FILTER, LINEAR);
    let z = [0x8000u16; 4];
    // SAFETY: two 4-byte-aligned rows of two unsigned depth components.
    unsafe {
        image(
            TARGET,
            0,
            DEPTH16 as i32,
            2,
            2,
            0,
            DEPTH_COMPONENT,
            U16,
            z.as_ptr().cast(),
        )
    };
    current(|c| {
        assert!(matches!(
            c.textures.capture_kind(0, SamplerKind::Tex2DShadow),
            Err(INVALID_OPERATION)
        ));
        Ok(())
    });
    param(TARGET, parameter::COMPARE_MODE, 0x884e);
    let shadow = sample(SamplerKind::Tex2DShadow);
    assert_eq!(shadow.params.compare, Some(g31_linux::Compare::LessEqual));
    assert_eq!(shadow.sampler.min, Filter::Linear);
    param(TARGET, parameter::COMPARE_FUNC, 0x204);
    let changed = sample(SamplerKind::Tex2DShadow);
    assert_eq!(changed.params.compare, Some(g31_linux::Compare::Greater));
    assert!(Arc::ptr_eq(&shadow.level, &changed.level));
    assert!(!changed.same_host_key(&shadow));
    current(|c| {
        assert!(matches!(
            c.textures.capture_kind(0, SamplerKind::Tex2D),
            Err(INVALID_OPERATION)
        ));
        Ok(())
    });
}
