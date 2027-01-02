//! A cube map has six images. Every image target has to reach its own one and
//! leave alone the 2D texture that is bound at the same time.
use super::*;
use g31_compiler::graphics::SamplerKind;

const FACES: std::ops::Range<u32> = 0..6;

fn face(i: u32) -> u32 {
    TEXTURE_CUBE_MAP_POSITIVE_X + i
}
fn expect(code: u32) {
    // SAFETY: the PFN has the signature of glGetError.
    let get = unsafe {
        let p = ((*table()).get_proc)(c"glGetError".as_ptr());
        std::mem::transmute::<*const c_void, extern "C" fn() -> u32>(p)
    };
    assert_eq!(get(), code);
}
fn cube() -> u32 {
    let mut id = 0;
    // SAFETY: one writable name.
    unsafe { generate(1, &mut id) };
    bind(TEXTURE_CUBE_MAP, id);
    expect(0);
    id
}
fn define(target: u32, level: i32, size: i32, value: u8) {
    let texels = vec![value; (4 * size * size) as usize];
    // SAFETY: tightly packed RGBA8 texels, no unpack buffer.
    unsafe {
        image(
            target,
            level,
            RGBA8 as i32,
            size,
            size,
            0,
            RGBA,
            U8,
            texels.as_ptr().cast(),
        );
    }
}
fn image_of(target: u32, level: usize) -> Option<Arc<Level>> {
    current(|c| Ok(lock(c.textures.active(target)?).at(level).cloned()))
}
fn texels(target: u32, level: usize) -> Vec<u8> {
    let image = image_of(target, level).expect("a defined level");
    let (Source::Owned(p) | Source::Blocks(p)) = &image.source else {
        panic!("expected a host level");
    };
    p.bytes.to_vec()
}
fn capture() -> Sample {
    current(|c| {
        c.textures
            .capture_kind(0, SamplerKind::Cube, TexelClass::Float)
            .map(Some)
    })
    .unwrap()
}

#[test]
fn uploads_reach_one_face_and_spare_the_2d_texture() {
    let _session = Session::open();
    named_texture();
    define(TARGET, 0, 4, 9);
    cube();
    for i in FACES {
        define(face(i), 0, 4, 1 + i as u8);
        define(face(i), 1, 2, 11 + i as u8);
    }
    expect(0);
    // SAFETY: two tightly packed texels, no unpack buffer.
    unsafe { sub(face(3), 0, 1, 2, 2, 1, RGBA, U8, [77u8; 8].as_ptr().cast()) };
    // SAFETY: as above, one texel.
    unsafe { sub(face(5), 1, 1, 1, 1, 1, RGBA, U8, [88u8; 4].as_ptr().cast()) };
    expect(0);
    assert_eq!(texels(TARGET, 0), [9; 64]);
    assert!(image_of(TARGET, 1).is_none());
    for i in FACES {
        let mut large = [1 + i as u8; 64];
        let mut small = [11 + i as u8; 16];
        if i == 3 {
            large[36..44].fill(77);
        }
        if i == 5 {
            small[12..].fill(88);
        }
        assert_eq!(texels(face(i), 0), large, "face {i}");
        assert_eq!(texels(face(i), 1), small, "face {i}");
    }

    // One ETC2 block per face, then a new one for a single face.
    const ETC2: u32 = 0x9274;
    cube();
    for i in FACES {
        // SAFETY: one block of eight bytes.
        unsafe { blocks::image(face(i), 0, ETC2, 4, 4, 0, 8, [i as u8; 8].as_ptr().cast()) };
    }
    // SAFETY: as above.
    unsafe { blocks::sub(face(2), 0, 0, 0, 4, 4, ETC2, 8, [55u8; 8].as_ptr().cast()) };
    expect(0);
    assert_eq!(texels(TARGET, 0), [9; 64]);
    for i in FACES {
        let value = if i == 2 { 55 } else { i as u8 };
        assert_eq!(texels(face(i), 0), [value; 8], "face {i}");
    }

    // A face has to be square, and the whole cube is not an image.
    define(face(0), 0, 4, 1);
    // SAFETY: null requests undefined texels.
    unsafe { image(face(0), 0, RGBA8 as i32, 4, 2, 0, RGBA, U8, null()) };
    expect(INVALID_VALUE);
    define(TEXTURE_CUBE_MAP, 0, 4, 1);
    expect(INVALID_ENUM);
    param(face(0), MIN_FILTER, LINEAR);
    expect(INVALID_ENUM);
}

#[test]
fn storage_defines_every_level_of_all_faces() {
    let _session = Session::open();
    // No named 2D texture is bound.
    storage(TEXTURE_CUBE_MAP, 1, RGBA8, 4, 4);
    expect(INVALID_OPERATION);
    cube();
    storage(face(0), 1, RGBA8, 4, 4);
    expect(INVALID_ENUM);
    storage(TEXTURE_CUBE_MAP, 1, RGBA8, 4, 2);
    expect(INVALID_VALUE);
    storage(TEXTURE_CUBE_MAP, 3, RGB565, 4, 4);
    expect(0);
    for i in FACES {
        for (level, size) in [(0, 4), (1, 2), (2, 1)] {
            let image = image_of(face(i), level).unwrap();
            assert_eq!((image.size, image.internal), ([size; 2], RGB565));
        }
        assert!(image_of(face(i), 3).is_none());
    }
    storage(TEXTURE_CUBE_MAP, 3, RGB565, 4, 4);
    expect(INVALID_OPERATION);
    define(face(1), 0, 4, 1);
    expect(INVALID_OPERATION);
    // SAFETY: one texel of three bytes, no unpack buffer.
    unsafe {
        sub(
            face(4),
            2,
            0,
            0,
            1,
            1,
            RGB,
            U8,
            [255u8, 0, 255].as_ptr().cast(),
        )
    };
    expect(0);
    assert_eq!(texels(face(4), 2), [255, 0, 255, 255]);
    assert_eq!(texels(face(3), 2), [0, 0, 0, 255]);
}

#[test]
fn sampling_uses_the_six_faces_and_their_latest_texels() {
    let _session = Session::open();
    cube();
    param(TEXTURE_CUBE_MAP, MIN_FILTER, LINEAR);
    for i in 0..5 {
        define(face(i), 0, 2, 1 + i as u8);
    }
    assert_eq!(capture().stack.as_ref().unwrap().size, [1, 1]);
    define(face(5), 0, 2, 6);
    let first = capture();
    let layers = |s: &Sample| s.stack.as_ref().unwrap().images.clone();
    assert_eq!(first.stack.as_ref().unwrap().size, [2, 2]);
    for (i, layer) in layers(&first).iter().enumerate() {
        let Source::Owned(p) = &layer.source else {
            panic!("expected a host level");
        };
        assert_eq!(p.bytes, [1 + i as u8; 16]);
    }
    // Without a change, the uploaded image is used again.
    assert!(Arc::ptr_eq(
        first.stack.as_ref().unwrap(),
        capture().stack.as_ref().unwrap()
    ));
    define(face(4), 0, 2, 44);
    let second = capture();
    for (i, (a, b)) in layers(&first).iter().zip(&layers(&second)).enumerate() {
        assert_eq!(Arc::ptr_eq(a, b), i != 4, "face {i}");
    }
    // A face of another size makes the cube incomplete.
    define(face(0), 0, 4, 1);
    assert_eq!(capture().stack.as_ref().unwrap().size, [1, 1]);
}

#[test]
fn a_cube_needs_all_levels_only_for_mipmaps() {
    let _session = Session::open();
    cube();
    for i in FACES {
        define(face(i), 0, 4, 1 + i as u8);
        define(face(i), 1, 2, 11 + i as u8);
    }
    param(TEXTURE_CUBE_MAP, MIN_FILTER, 0x2703);
    assert_eq!(capture().stack.as_ref().unwrap().size, [1, 1]);
    param(TEXTURE_CUBE_MAP, MAX_LEVEL, 1);
    let mipmapped = capture();
    let stack = mipmapped.stack.as_ref().unwrap();
    assert_eq!((stack.size, stack.images.len()), ([4, 4], 12));
    assert_eq!(mipmapped.sampler.mip, Some(Filter::Linear));
    for (i, image) in stack.images.iter().enumerate() {
        let Source::Owned(p) = &image.source else {
            panic!("expected a host level");
        };
        let value = 1 + 10 * (i % 2) + i / 2;
        assert!(p.bytes.iter().all(|&v| usize::from(v) == value), "{i}");
    }
    // A sampler without them can use the same upload.
    param(TEXTURE_CUBE_MAP, MIN_FILTER, LINEAR);
    let flat = capture();
    assert_eq!(flat.sampler.mip, None);
    assert!(Arc::ptr_eq(stack, flat.stack.as_ref().unwrap()));
    // Only the levels from the base on belong to it.
    param(TEXTURE_CUBE_MAP, BASE_LEVEL, 1);
    assert_eq!(capture().stack.as_ref().unwrap().size, [2, 2]);
}

#[test]
fn mipmaps_are_made_for_every_face() {
    let _session = Session::open();
    cube();
    for i in FACES {
        define(face(i), 0, 4, 10 * (1 + i as u8));
    }
    generate_mipmap(TEXTURE_CUBE_MAP);
    expect(0);
    for i in FACES {
        let value = 10 * (1 + i as u8);
        assert_eq!(texels(face(i), 1), [value; 16], "face {i}");
        assert_eq!(texels(face(i), 2), [value; 4], "face {i}");
    }
    generate_mipmap(face(0));
    expect(INVALID_ENUM);
}
