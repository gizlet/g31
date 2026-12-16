//! Expected widths are explicit, independent of both GL and v7 decoders.
use super::*;
use TexelClass::{Float, Sint, Uint};

const FORMATS: [(u32, TexelFormat, TexelClass, usize); 20] = [
    (0x8231, TexelFormat::R8Sint, Sint, 1),
    (0x8232, TexelFormat::R8Uint, Uint, 1),
    (0x8233, TexelFormat::R16Sint, Sint, 2),
    (0x8234, TexelFormat::R16Uint, Uint, 2),
    (0x8235, TexelFormat::R32Sint, Sint, 4),
    (0x8236, TexelFormat::R32Uint, Uint, 4),
    (0x8237, TexelFormat::Rg8Sint, Sint, 2),
    (0x8238, TexelFormat::Rg8Uint, Uint, 2),
    (0x8239, TexelFormat::Rg16Sint, Sint, 4),
    (0x823a, TexelFormat::Rg16Uint, Uint, 4),
    (0x823b, TexelFormat::Rg32Sint, Sint, 8),
    (0x823c, TexelFormat::Rg32Uint, Uint, 8),
    (0x8d8e, TexelFormat::Rgba8Sint, Sint, 4),
    (0x8d7c, TexelFormat::Rgba8Uint, Uint, 4),
    (0x8d88, TexelFormat::Rgba16Sint, Sint, 8),
    (0x8d76, TexelFormat::Rgba16Uint, Uint, 8),
    (0x8d82, TexelFormat::Rgba32Sint, Sint, 16),
    (0x8d70, TexelFormat::Rgba32Uint, Uint, 16),
    (0x8d83, TexelFormat::Rgb32Sint, Sint, 12),
    (0x8d71, TexelFormat::Rgb32Uint, Uint, 12),
];

fn image(class: TexelClass) -> Result<Sample> {
    current(|c| Ok(Some(capture_texels(c, 0, class)))).unwrap()
}
fn extent(class: TexelClass) -> Result<u32> {
    current(|c| Ok(Some(texel_extent(c, 0, class)))).unwrap()
}

#[test]
fn every_integer_view_preserves_exact_bytes_and_rejects_the_other_two_classes() {
    for profile in [CORE, COMPAT, ES] {
        context(profile, |_| {
            let offset = if profile == ES { 64 } else { 0 };
            let a = storage(offset + 79);
            texture();
            let src = std::array::from_fn::<_, 79, _>(|i| (i * 73 + 0x80) as u8);
            write(offset, &src);
            for (token, format, class, stride) in FORMATS {
                if profile == ES {
                    range(TARGET, token, a, offset, 79);
                } else {
                    attach(TARGET, token, a);
                    if stride == 12 {
                        expect(INVALID_ENUM);
                        continue;
                    }
                }
                expect(0);
                let count = (79 / stride) as u32;
                assert_eq!(query(WIDTH), count as i32);
                assert_eq!(extent(class), Ok(count));
                let sample = image(class).unwrap();
                assert_eq!(sample.texels, Some(format));
                assert_eq!(sample.level.size, [count, 1]);
                assert_eq!(bytes(&sample), &src[..stride * count as usize]);
                for wrong in [Float, Sint, Uint].into_iter().filter(|c| *c != class) {
                    assert_eq!(extent(wrong), Err(INVALID_OPERATION));
                    assert_eq!(image(wrong).err(), Some(INVALID_OPERATION));
                }
            }
        });
    }
}

#[test]
fn signed_and_unsigned_reinterpretation_cannot_share_a_descriptor_or_change_a_record() {
    context(ES, |_| {
        let a = storage(192);
        texture();
        let src = [0x8000_0000u32, 0x7f80_0001, 0xffff_ffff, 0x0100_0001].map(u32::to_ne_bytes);
        write(64, src.as_flattened());
        range(TARGET, 0x8235, a, 64, 19);
        let signed = image(Sint).unwrap();
        assert!(Arc::ptr_eq(&signed.level, &image(Sint).unwrap().level));
        range(TARGET, 0x8236, a, 64, 19);
        let unsigned = image(Uint).unwrap();
        assert!(!Arc::ptr_eq(&signed.level, &unsigned.level));
        assert_eq!(bytes(&signed), src.as_flattened());
        assert_eq!(bytes(&unsigned), src.as_flattened());
        range(TARGET, 0x8235, a, 16, 19);
        expect(INVALID_VALUE);
        assert_eq!(query(OFFSET), 64);
        assert_eq!(extent(Uint), Ok(4));
        resize(82);
        assert_eq!(query(WIDTH), 4);
        assert_eq!(extent(Uint), Err(INVALID_OPERATION));
        assert_eq!(image(Uint).err(), Some(INVALID_OPERATION));
        resize(83);
        write(64, &[0x35; 16]);
        assert_eq!(bytes(&image(Uint).unwrap()), [0x35; 16]);
        assert_eq!(bytes(&signed), src.as_flattened());
        assert_eq!(bytes(&unsigned), src.as_flattened());
    });
}

#[test]
fn integer_extent_uses_no_upload_budget_and_bounds_the_longest_view() {
    context(ES, |_| {
        let budget = current(|c| Ok(Some(lock(&c.objects).textures.budget.clone()))).unwrap();
        let a = storage((64 + 16 * (TEXELS + 1)) as isize);
        texture();
        for (token, _, class, stride) in FORMATS {
            range(TARGET, token, a, 64, (stride * (TEXELS + 1)) as isize);
            assert_eq!(budget.swap(MAX_STORAGE, Ordering::AcqRel), 0);
            assert_eq!(extent(class), Ok(TEXELS as u32));
            assert_eq!(image(class).err(), Some(OUT_OF_MEMORY));
            assert_eq!(image(Float).err(), Some(INVALID_OPERATION));
            assert_eq!(budget.swap(0, Ordering::AcqRel), MAX_STORAGE);
            let frozen = image(class).unwrap();
            assert_eq!(bytes(&frozen).len(), stride * TEXELS);
        }
        assert_eq!(budget.load(Ordering::Acquire), 0);
    });
}
