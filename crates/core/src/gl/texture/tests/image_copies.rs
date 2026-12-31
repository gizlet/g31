//! glCopyImageSubData with images in host memory.
use super::*;

const RGB8UI: u32 = 0x8d7d;
const RGBA32UI: u32 = 0x8d70;
const RG32UI: u32 = 0x823c;
const ETC2_RGBA: u32 = 0x9278;
const EAC_R11: u32 = 0x9270;
const EAC_R11_SIGNED: u32 = 0x9271;
const ASTC_5X5: u32 = 0x93b2;
const ASTC_5X5_SRGB: u32 = 0x93d2;

/// An object, its target, a level and the first texel.
type At = (u32, u32, i32, [i32; 3]);

fn copy(src: At, dst: At, [w, h, d]: [i32; 3]) -> u32 {
    let name = c"glCopyImageSubData";
    type Copy =
        extern "C" fn(u32, u32, i32, i32, i32, i32, u32, u32, i32, i32, i32, i32, i32, i32, i32);
    // SAFETY: the function has this signature.
    let call = unsafe {
        let get = ((*table()).get_proc)(name.as_ptr());
        std::mem::transmute::<*const c_void, Copy>(get)
    };
    let (a, a_target, a_level, [ax, ay, az]) = src;
    let (b, b_target, b_level, [bx, by, bz]) = dst;
    call(
        a, a_target, a_level, ax, ay, az, b, b_target, b_level, bx, by, bz, w, h, d,
    );
    gl_error()
}
/// The slots of the images of a level.
fn slots(name: u32, target: u32, level: i32) -> Vec<Slot> {
    let mut found = Vec::new();
    current(|c| {
        let slot = lock(&c.objects).textures.lookup(name)?;
        let depth = match target {
            TARGET => 1,
            TEXTURE_CUBE_MAP => 6,
            _ => lock(&slot).depth(level as usize) as i32,
        };
        found = given::images(&slot, target, level, [0, depth], false)?.slots;
        Ok(Some(()))
    });
    found
}
fn texels(name: u32, target: u32, level: i32) -> Vec<Vec<u8>> {
    let read = |slot: &Slot| {
        let (size, _) = info(slot, level).unwrap();
        given::read(slot, level, [0; 2], size).unwrap()
    };
    slots(name, target, level).iter().map(read).collect()
}
/// A texture with storage for all levels, where each texel of the first two has bytes of
/// its own.
fn texture(target: u32, format: u32, size: [i32; 3], first: u8) -> u32 {
    let mut name = 0;
    // SAFETY: one writable name.
    unsafe { generate(1, &mut name) };
    bind(target, name);
    let [w, h, d] = size;
    match target {
        TARGET | TEXTURE_CUBE_MAP => storage(target, 2, format, w, h),
        _ => layers::storage(target, 2, format, w, h, d),
    }
    assert_eq!(gl_error(), 0);
    for level in 0..2 {
        for (z, slot) in slots(name, target, level).iter().enumerate() {
            let (size, _) = info(slot, level).unwrap();
            let bytes = given::read(slot, level, [0; 2], size).unwrap().len();
            let byte = |i: usize| (i as u8).wrapping_mul(7) ^ first ^ (z as u8) << 5;
            let data: Vec<u8> = (0..bytes).map(byte).collect();
            current(|c| given::write(c, slot, level, [0; 2], size, &data).map(Some));
            assert_eq!(gl_error(), 0);
        }
    }
    name
}

#[test]
fn formats_with_texels_or_blocks_of_one_size_are_alike() {
    for (a, b, expected) in [
        (RGBA8, RGBA8, true),
        (RGBA8, SRGB8_ALPHA8, true),
        (RGBA8, R32UI, true),
        (RGBA8, RGB10_A2, true),
        (RGBA8, RG16F, true),
        (RGB9_E5, R11F_G11F_B10F, true),
        (RGBA16F, RG32UI, true),
        (RGB8, SRGB8, true),
        (RGB8, RGB8UI, true),
        (RGBA8, RGB8UI, false),
        (RGB565, RGB565, true),
        (RGB8, RGBA8, false),
        (RGB565, RG8, false),
        (RGB565, RGBA4, false),
        (R8, RG8, false),
        (ETC2_RGBA, RGBA32UI, true),
        (ETC2_RGBA, RG32UI, false),
        (EAC_R11, RG32UI, true),
        (EAC_R11, EAC_R11_SIGNED, true),
        (EAC_R11, 0x9274, false),
        (ASTC_5X5, ASTC_5X5_SRGB, true),
        (ASTC_5X5, 0x93b1, false),
        (ASTC_5X5, ETC2_RGBA, false),
        (ALPHA, R8, false),
    ] {
        assert_eq!(given::are_alike(a, b), expected, "{a:#x} -> {b:#x}");
        assert_eq!(given::are_alike(b, a), expected, "{b:#x} -> {a:#x}");
    }
}

#[test]
fn copies_go_between_all_kinds_of_textures() {
    let _session = Session::open();
    let kinds = [
        (TARGET, [12, 12, 1]),
        (TEXTURE_2D_ARRAY, [12, 12, 4]),
        (TEXTURE_CUBE_MAP, [12, 12, 6]),
        (TEXTURE_3D, [12, 12, 8]),
    ];
    for (from, size) in kinds {
        for (to, to_size) in kinds {
            let src = texture(from, RGBA8, size, 1);
            let dst = texture(to, R32UI, to_size, 99);
            // The second level of a volume has half of the slices.
            let room = to_size[2] >> i32::from(to == TEXTURE_3D);
            let count = size[2].min(room).min(2);
            let z = [size[2] - count, room - count].map(|z| z / 2);
            let (before, all) = (texels(dst, to, 1), texels(src, from, 0));
            let code = copy(
                (src, from, 0, [3, 4, z[0]]),
                (dst, to, 1, [1, 2, z[1]]),
                [5, 3, count],
            );
            assert_eq!(code, 0, "{from:#x} -> {to:#x}");
            let after = texels(dst, to, 1);
            for (i, (old, new)) in before.iter().zip(&after).enumerate() {
                for (at, texel) in new.as_chunks::<4>().0.iter().enumerate() {
                    let [x, y] = [at as i32 % 6, at as i32 / 6];
                    let slice = i as i32 - z[1];
                    let copied =
                        (0..count).contains(&slice) && (1..6).contains(&x) && (2..5).contains(&y);
                    let want = match copied {
                        true => {
                            let source = 4 * ((y + 2) * 12 + x + 2) as usize;
                            &all[(slice + z[0]) as usize][source..source + 4]
                        }
                        false => &old[4 * at..4 * at + 4],
                    };
                    assert_eq!(texel, want, "{from:#x} -> {to:#x}: {x}, {y}, {i}");
                }
            }
        }
    }
}

#[test]
fn copies_keep_the_bits_of_all_formats() {
    let _session = Session::open();
    for (from, to) in [
        (RGB8, RGB8UI),
        (RGB8UI, SRGB8),
        (R8, 0x8232),
        (0x8229, R8),
        (R32UI, RGB9_E5),
        (RGB9_E5, R11F_G11F_B10F),
        (RGB16F, 0x8d77),
        (RGB565, RGB565),
        (RGBA4, RGBA4),
        (RG16F, RGBA8),
        (0x8230, RG32UI),
    ] {
        // One is R8UI, the numbers without a name are RGB16UI and RG32F.
        let src = texture(TARGET, from, [6, 5, 1], 0x35);
        let dst = texture(TARGET, to, [6, 5, 1], 0);
        let at = |name| (name, TARGET, 0, [0; 3]);
        assert_eq!(copy(at(src), at(dst), [6, 5, 1]), 0);
        assert_eq!(
            texels(src, TARGET, 0),
            texels(dst, TARGET, 0),
            "{from:#x} -> {to:#x}"
        );
    }
}

#[test]
fn a_block_becomes_a_texel_and_a_texel_a_block() {
    let _session = Session::open();
    let blocks = texture(TEXTURE_2D_ARRAY, ETC2_RGBA, [14, 10, 2], 3);
    let numbers = texture(TARGET, RGBA32UI, [5, 4, 1], 8);
    let line = |data: &[u8], pitch: usize, x: usize, y: usize, n: usize| {
        data[16 * (y * pitch + x)..][..16 * n].to_vec()
    };
    let source = texels(blocks, TEXTURE_2D_ARRAY, 0);
    // The last blocks of a row and of the image are cut off.
    let code = copy(
        (blocks, TEXTURE_2D_ARRAY, 0, [4, 4, 1]),
        (numbers, TARGET, 0, [1, 2, 0]),
        [10, 6, 1],
    );
    assert_eq!(code, 0);
    let after = texels(numbers, TARGET, 0);
    for y in 0..2 {
        let want = line(&source[1], 4, 1, 1 + y, 3);
        assert_eq!(line(&after[0], 5, 1, 2 + y, 3), want);
    }
    let code = copy(
        (numbers, TARGET, 0, [0, 0, 0]),
        (blocks, TEXTURE_2D_ARRAY, 0, [8, 8, 0]),
        [2, 1, 1],
    );
    assert_eq!(code, 0);
    let changed = texels(blocks, TEXTURE_2D_ARRAY, 0);
    assert_eq!(line(&changed[0], 4, 2, 2, 2), line(&after[0], 5, 0, 0, 2));
    assert_eq!(
        line(&changed[0], 4, 0, 0, 10),
        line(&source[0], 4, 0, 0, 10)
    );
    assert_eq!(changed[1], source[1]);

    // Not at a block, a part of a block, and too many blocks.
    let to = (blocks, TEXTURE_2D_ARRAY, 0, [4, 4, 0]);
    let from = |at| (blocks, TEXTURE_2D_ARRAY, 0, at);
    let texel = (numbers, TARGET, 0, [0; 3]);
    assert_eq!(copy(from([2, 0, 0]), texel, [4, 4, 1]), INVALID_VALUE);
    assert_eq!(copy(from([0, 0, 0]), texel, [6, 4, 1]), INVALID_VALUE);
    assert_eq!(copy(texel, to, [4, 1, 1]), INVALID_VALUE);
    assert_eq!(copy(texel, from([4, 2, 0]), [1, 1, 1]), INVALID_VALUE);
    assert_eq!(copy(texel, to, [3, 2, 1]), 0);
}

#[test]
fn what_a_copy_between_images_refuses() {
    let _session = Session::open();
    let flat = texture(TARGET, RGBA8, [8, 8, 1], 0);
    let cube = texture(TEXTURE_CUBE_MAP, RGBA8, [8, 8, 6], 0);
    let other = texture(TARGET, RG8, [8, 8, 1], 0);
    let at = |x, y, z| (flat, TARGET, 0, [x, y, z]);
    let side = |z| (cube, TEXTURE_CUBE_MAP, 0, [0, 0, z]);
    assert_eq!(copy(at(0, 0, 0), side(5), [8, 8, 1]), 0);
    assert_eq!(copy(side(2), side(4), [8, 8, 2]), 0);
    assert_eq!(copy(side(2), side(5), [8, 8, 2]), INVALID_VALUE);
    assert_eq!(copy(at(1, 0, 0), side(0), [8, 8, 1]), INVALID_VALUE);
    assert_eq!(copy(at(-1, 0, 0), side(0), [2, 2, 1]), INVALID_VALUE);
    assert_eq!(copy(at(0, 0, 1), side(0), [2, 2, 1]), INVALID_VALUE);
    assert_eq!(copy(at(0, 0, 0), side(0), [2, -2, 1]), INVALID_VALUE);
    assert_eq!(copy(at(0, 0, 0), side(0), [0, 2, 1]), 0);
    let wrong = (cube, TARGET, 0, [0; 3]);
    assert_eq!(copy(at(0, 0, 0), wrong, [1; 3]), INVALID_ENUM);
    let face = (cube, TEXTURE_CUBE_MAP_POSITIVE_X, 0, [0; 3]);
    assert_eq!(copy(at(0, 0, 0), face, [1; 3]), INVALID_ENUM);
    let nobody = (999, TARGET, 0, [0; 3]);
    assert_eq!(copy(at(0, 0, 0), nobody, [1; 3]), INVALID_VALUE);
    let level = (flat, TARGET, 2, [0; 3]);
    assert_eq!(copy(level, side(0), [1; 3]), INVALID_VALUE);
    let small = (other, TARGET, 0, [0; 3]);
    assert_eq!(copy(at(0, 0, 0), small, [1; 3]), INVALID_OPERATION);

    // A texture without the levels that its filter asks for is not complete.
    let mut name = 0;
    // SAFETY: one writable name, and no texels.
    unsafe {
        generate(1, &mut name);
        bind(TARGET, name);
        image(TARGET, 0, RGBA8 as i32, 8, 8, 0, RGBA, U8, null());
    }
    let part = (name, TARGET, 0, [0; 3]);
    assert_eq!(copy(at(0, 0, 0), part, [1; 3]), INVALID_OPERATION);
    param(TARGET, MIN_FILTER, LINEAR);
    assert_eq!(copy(at(0, 0, 0), part, [1; 3]), 0);
}
