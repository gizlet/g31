use super::decode::invoke;
use super::*;
use g31_bifrost::blit::WordConversion::*;

#[test]
fn exact_integer_clamps_at_full_precision_with_the_original_dispatches() {
    let values = [
        0,
        1,
        0x0100_0001,
        0x7f80_0000,
        0x7fc1_2345,
        0x7fff_fffe,
        0x7fff_ffff,
        0x8000_0000,
        0x8000_0001,
        0x8000_000d,
        0xffff_fff9,
        u32::MAX,
    ];
    for count in [1u64, 5, 63, 64, 65, 127, 128, 129, 16384] {
        let src = (1u64 << 32) - count * 4;
        let raw = Blit::new(Copy(src), DST + 4, count * 4).unwrap();
        let jobs = image(raw);
        for direction in [SignedToUnsigned, UnsignedToSigned] {
            let b = raw.clamped(direction).unwrap();
            assert_eq!(image(b), jobs);
            let code = b.code();
            let mut i = 0;
            for j in &jobs {
                let (lanes, width) = dispatch(j);
                assert_eq!(width, 4);
                for lane in 0..lanes {
                    let old = values[i % values.len()];
                    let expected = match direction {
                        SignedToUnsigned => u32::try_from(old as i32).unwrap_or(0),
                        UnsignedToSigned => i32::try_from(old).unwrap_or(i32::MAX) as u32,
                    };
                    let a = src + 4 * i as u64;
                    let d = DST + 4 + 4 * i as u64;
                    assert_eq!(invoke(j, &code, lane as u32, old), (a, d, expected));
                    assert_eq!(invoke(j, &raw.code(), lane as u32, old), (a, d, old));
                    i += 1;
                }
            }
            assert_eq!(i as u64, count);
        }
    }
}

#[test]
fn byte_copies_and_fills_never_select_integer_conversion() {
    for b in [
        Blit::new(Copy(SRC + 1), DST, 4).unwrap(),
        Blit::new(Copy(SRC), DST + 1, 4).unwrap(),
        Blit::new(Copy(SRC), DST, 5).unwrap(),
        Blit::new(Fill(99), DST, 4).unwrap(),
        Blit::new(Copy(SRC), DST, 4)
            .unwrap()
            .clamped(UnsignedToSigned)
            .unwrap(),
    ] {
        assert!(b.clamped(SignedToUnsigned).is_err());
        assert!(b.clamped(UnsignedToSigned).is_err());
    }
}
