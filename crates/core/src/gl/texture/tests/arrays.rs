//! Arrays and volumes with all of their levels.
use super::*;
use g31_compiler::graphics::SamplerKind;
use g31_linux::Layers;

fn expect(code: u32) {
    assert_eq!(gl_error(), code);
}
fn texture(target: u32) -> u32 {
    let mut id = 0;
    // SAFETY: one writable name.
    unsafe { generate(1, &mut id) };
    bind(target, id);
    param(target, MIN_FILTER, LINEAR);
    expect(0);
    id
}
/// Each layer or slice has its own value.
fn define(target: u32, level: i32, size: [i32; 3], first: u8) {
    let [w, h, d] = size;
    let texels: Vec<u8> = (0..d)
        .flat_map(|z| vec![first + z as u8; (4 * w * h) as usize])
        .collect();
    let src = texels.as_ptr().cast();
    // SAFETY: tightly packed RGBA8 texels, no unpack buffer.
    unsafe { layers::image(target, level, RGBA8 as i32, w, h, d, 0, RGBA, U8, src) };
}
fn sample(kind: SamplerKind) -> Sample {
    current(|c| {
        c.textures
            .capture_kind(0, kind, TexelClass::Float)
            .map(Some)
    })
    .unwrap()
}
fn values(sample: &Sample) -> Vec<u8> {
    let images = sample.stack.as_ref().unwrap().images.iter();
    let first = |image: &Arc<Level>| match &image.source {
        Source::Owned(p) | Source::Blocks(p) => p.bytes[0],
        _ => panic!("expected a host level"),
    };
    images.map(first).collect()
}
fn depth_of(target: u32, level: i32) -> i32 {
    let mut out = -1;
    let name = c"glGetTexLevelParameteriv";
    // SAFETY: the PFN has this signature, and writes one integer.
    unsafe {
        let get = ((*table()).get_proc)(name.as_ptr());
        type Get = unsafe extern "C" fn(u32, i32, u32, *mut i32);
        std::mem::transmute::<*const c_void, Get>(get)(target, level, 0x8071, &mut out);
    }
    out
}

#[test]
fn an_array_can_have_many_layers_with_levels() {
    let _session = Session::open();
    texture(TEXTURE_2D_ARRAY);
    define(TEXTURE_2D_ARRAY, 0, [4, 2, 200], 0);
    define(TEXTURE_2D_ARRAY, 1, [2, 1, 200], 50);
    define(TEXTURE_2D_ARRAY, 2, [1, 1, 200], 55);
    expect(0);
    let flat = sample(SamplerKind::Tex2DArray);
    let stack = flat.stack.as_ref().unwrap();
    assert_eq!((stack.layers, stack.size), (Layers::Array(200), [4, 2]));
    assert_eq!(values(&flat), Vec::from_iter(0..200));
    param(TEXTURE_2D_ARRAY, MIN_FILTER, 0x2703);
    let mipmapped = values(&sample(SamplerKind::Tex2DArray));
    let all: Vec<u8> = (0..200).flat_map(|z| [z, 50 + z, 55 + z]).collect();
    assert_eq!(mipmapped, all);
    assert_eq!(
        [0, 1, 2, 3].map(|l| depth_of(TEXTURE_2D_ARRAY, l)),
        [200, 200, 200, 0]
    );

    // A level with fewer layers does not belong to the others.
    define(TEXTURE_2D_ARRAY, 2, [1, 1, 199], 0);
    assert_eq!(
        sample(SamplerKind::Tex2DArray).stack.as_ref().unwrap().size,
        [1, 1]
    );
    define(TEXTURE_2D_ARRAY, 0, [4, 2, 257], 0);
    expect(INVALID_VALUE);
}

#[test]
fn framebuffers_can_have_every_level_that_lookups_use() {
    let _session = Session::open();
    for target in [TEXTURE_2D_ARRAY, TEXTURE_CUBE_MAP] {
        texture(target);
        for level in 0..3 {
            let side = 16 >> level;
            if target == TEXTURE_2D_ARRAY {
                define(target, level, [side, side, 2], 0);
                continue;
            }
            for face in TEXTURE_CUBE_MAP_POSITIVE_X..TEXTURE_CUBE_MAP_POSITIVE_X + 6 {
                let none = std::ptr::null();
                // SAFETY: a level without data.
                unsafe { image(face, level, RGBA8 as i32, side, side, 0, RGBA, U8, none) };
            }
        }
        expect(0);
        let complete = || {
            current(|c| {
                let images = lock(c.textures.active(target)?).images.clone().unwrap();
                let last = images.last().unwrap();
                Ok(Some([0, 1, 2, 3].map(|n| es_attachment_complete(last, n))))
            })
            .unwrap()
        };
        // There are two more levels down to a single texel.
        assert_eq!(complete(), [true, false, false, false]);
        param(target, MAX_LEVEL, 2);
        assert_eq!(complete(), [true, true, true, false]);
        param(target, BASE_LEVEL, 1);
        assert_eq!(complete(), [false, true, true, false]);
    }
}

#[test]
fn a_part_of_a_level_changes_only_its_layers() {
    let _session = Session::open();
    texture(TEXTURE_2D_ARRAY);
    layers::storage(TEXTURE_2D_ARRAY, 3, RGBA8, 4, 4, 5);
    expect(0);
    param(TEXTURE_2D_ARRAY, MIN_FILTER, 0x2703);
    let before = sample(SamplerKind::Tex2DArray);
    assert_eq!(before.stack.as_ref().unwrap().images.len(), 15);
    // Two layers, with a row between each two and a whole image in front.
    pixel_store(0x806d, 1);
    pixel_store(0x806e, 2);
    let rows: Vec<u8> = (0..6u8).flat_map(|row| [10 * row; 8]).collect();
    let src = rows.as_ptr().cast();
    // SAFETY: six rows of two texels.
    unsafe { layers::sub(TEXTURE_2D_ARRAY, 1, 0, 1, 2, 2, 1, 2, RGBA, U8, src) };
    expect(0);
    pixel_store(0x806d, 0);
    pixel_store(0x806e, 0);
    let after = sample(SamplerKind::Tex2DArray);
    let images = |s: &Sample| s.stack.as_ref().unwrap().images.clone();
    for (i, (old, new)) in images(&before).iter().zip(images(&after)).enumerate() {
        let changed = [2 * 3 + 1, 3 * 3 + 1].contains(&i);
        assert_eq!(!Arc::ptr_eq(old, &new), changed, "{i}");
        if let (true, Source::Owned(p)) = (changed, &new.source) {
            assert_eq!(p.bytes[..8], [0; 8]);
            let row = if i < 9 { 20 } else { 40 };
            assert_eq!(p.bytes[8..], [row; 8]);
        }
    }
    for (level, z, count, code) in [
        (1, 4, 2, INVALID_VALUE),
        (1, -1, 1, INVALID_VALUE),
        (3, 0, 1, INVALID_OPERATION),
    ] {
        // SAFETY: as above.
        unsafe { layers::sub(TEXTURE_2D_ARRAY, level, 0, 0, z, 1, 1, count, RGBA, U8, src) };
        expect(code);
    }
    define(TEXTURE_2D_ARRAY, 0, [4, 4, 5], 0);
    expect(INVALID_OPERATION);
}

#[test]
fn a_volume_loses_half_of_its_slices_with_each_level() {
    let _session = Session::open();
    texture(TEXTURE_3D);
    param(TEXTURE_3D, MIN_FILTER, 0x2703);
    define(TEXTURE_3D, 0, [4, 4, 5], 0);
    assert_eq!(
        sample(SamplerKind::Tex3D).stack.as_ref().unwrap().size,
        [1, 1]
    );
    generate_mipmap(TEXTURE_3D);
    expect(0);
    assert_eq!([0, 1, 2, 3].map(|l| depth_of(TEXTURE_3D, l)), [5, 2, 1, 0]);
    let all = sample(SamplerKind::Tex3D);
    // Slices 0 and 1 with half of 2, the other half with 3 and 4.
    assert_eq!(values(&all), [0, 1, 2, 3, 4, 1, 3, 2]);
    assert_eq!(all.sampler.mip, Some(Filter::Linear));

    texture(TEXTURE_3D);
    layers::storage(TEXTURE_3D, 4, R8, 2, 2, 8);
    expect(0);
    assert_eq!([0, 1, 2, 3].map(|l| depth_of(TEXTURE_3D, l)), [8, 4, 2, 1]);
    for (levels, format, code) in [
        (5, R8, INVALID_OPERATION),
        (1, DEPTH24, INVALID_OPERATION),
        (1, 0x9274, INVALID_OPERATION),
        (0, R8, INVALID_VALUE),
    ] {
        texture(TEXTURE_3D);
        layers::storage(TEXTURE_3D, levels, format, 4, 4, 8);
        expect(code);
    }
}

#[test]
fn layers_get_mipmaps_blocks_and_depths() {
    let _session = Session::open();
    texture(TEXTURE_2D_ARRAY);
    param(TEXTURE_2D_ARRAY, MIN_FILTER, 0x2703);
    define(TEXTURE_2D_ARRAY, 0, [4, 4, 3], 7);
    generate_mipmap(TEXTURE_2D_ARRAY);
    expect(0);
    let all = values(&sample(SamplerKind::Tex2DArray));
    assert_eq!(all, [7, 7, 7, 8, 8, 8, 9, 9, 9]);

    // ETC2 has eight bytes for each block of 4x4 texels.
    const ETC2: u32 = 0x9274;
    texture(TEXTURE_2D_ARRAY);
    let blocks: Vec<u8> = (0..3u8).flat_map(|z| [z; 16]).collect();
    let src = blocks.as_ptr().cast();
    // SAFETY: three layers with two blocks each.
    unsafe { layers::compressed(TEXTURE_2D_ARRAY, 0, ETC2, 8, 4, 3, 0, 48, src) };
    expect(0);
    assert_eq!(values(&sample(SamplerKind::Tex2DArray)), [0, 1, 2]);
    let one = [99u8; 16];
    let src = one.as_ptr().cast();
    // SAFETY: a block for each of two layers.
    unsafe { layers::compressed_sub(TEXTURE_2D_ARRAY, 0, 0, 0, 1, 4, 4, 2, ETC2, 16, src) };
    expect(0);
    assert_eq!(values(&sample(SamplerKind::Tex2DArray)), [0, 99, 99]);
    // SAFETY: the calls fail before they read anything.
    unsafe {
        layers::compressed(TEXTURE_2D_ARRAY, 0, ETC2, 8, 4, 3, 0, 47, src);
        expect(INVALID_VALUE);
        layers::compressed_sub(TEXTURE_2D_ARRAY, 0, 1, 0, 1, 4, 4, 1, ETC2, 8, src);
        assert_ne!(gl_error(), 0);
        layers::compressed(TEXTURE_3D, 0, ETC2, 4, 4, 1, 0, 8, src);
        assert_ne!(gl_error(), 0);
        layers::compressed(TARGET, 0, ETC2, 4, 4, 1, 0, 8, src);
        expect(INVALID_ENUM);
    }

    texture(TEXTURE_2D_ARRAY);
    let z = [0x8000u16; 8];
    // SAFETY: two layers of 2x2 depths.
    unsafe {
        layers::image(
            TEXTURE_2D_ARRAY,
            0,
            DEPTH16 as i32,
            2,
            2,
            2,
            0,
            DEPTH_COMPONENT,
            U16,
            z.as_ptr().cast(),
        )
    };
    expect(0);
    let shadow = sample(SamplerKind::Tex2DArrayShadow);
    assert!(shadow.params.compare.is_some());
    assert_eq!(values(&shadow), [0x80; 2]);
    // Without a texture there is a depth of zero.
    let none = sample(SamplerKind::CubeShadow);
    assert_eq!(none.stack.as_ref().unwrap().layers, Layers::Cube);
    assert!(is_depth_format(none.level.internal));
}
