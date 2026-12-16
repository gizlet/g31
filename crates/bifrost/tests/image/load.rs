use super::*;
use decode::with_source;
use g31_bifrost::image::{SOURCE_OFFSET, Span};

fn source() -> Target {
    // The final pixel ends exactly at the 4 GiB boundary.
    Target {
        gpu: 0xffff_ffa8,
        bytes: 88,
        size: [6, 3],
        stride: 32,
    }
}
fn copy() -> Kernel {
    Kernel::new(&[Load(0), Load(1), Load(2), Load(3)], [0, 1, 2, 3]).unwrap()
}

#[test]
fn one_guarded_load_for_all_four_channels_and_exact_unorm() {
    let k = copy();
    assert!(k.reads_image());
    let g = Grid::new([4, 4], [4, 2]).unwrap();
    let out = target([13, 7]);
    let src = source();
    let p = k
        .prepare_with_source(g, Some(src), out, addresses(g, out.size), &[])
        .unwrap();
    assert_eq!(p.code(), k.code());
    assert_eq!(ptr(p.job(), SOURCE_OFFSET), src.gpu);
    assert_eq!(
        p.refs().source,
        Some(Span {
            va: src.gpu,
            bytes: 88
        })
    );
    let (groups, local) = dimensions(p.job());
    for y in 0..groups[1] * local[1] {
        for x in 0..groups[0] * local[0] {
            let valid = x < 6 && y < 3;
            let pixel = [37, 128, 192, 255];
            let mut reads = 0;
            let (addr, rgba) = with_source(
                p.job(),
                p.code(),
                x,
                y,
                |va| {
                    assert_eq!(
                        va,
                        src.gpu + if valid { u64::from(y * 32 + x * 4) } else { 0 }
                    );
                    reads += 1;
                    u32::from_le_bytes(pixel)
                },
                |_, _| {},
            );
            assert_eq!(reads, 1);
            assert_eq!(rgba, if valid { pixel } else { [0; 4] });
            if x < 13 && y < 7 {
                assert_eq!(addr, PIXELS + u64::from(y * 64 + x * 4));
            } else {
                assert!((SINK..SINK + 148).contains(&addr));
            }
        }
    }
    for n in 0..=255u8 {
        let pixel = [n, !n, n.rotate_left(3), n.wrapping_add(93)];
        let mut converted = [None; 4];
        let (_, rgba) = with_source(
            p.job(),
            p.code(),
            5,
            2,
            |va| {
                assert_eq!(va, 0xffff_fffc);
                u32::from_le_bytes(pixel)
            },
            |r, v| {
                if r >= 12 {
                    assert!(converted[r - 12].replace(v).is_none());
                }
            },
        );
        assert_eq!(
            converted,
            pixel.map(|c| Some((f32::from(c) / 255.).to_bits()))
        );
        assert_eq!(rgba, pixel);
    }
}

#[test]
fn duplicate_loads_share_one_message_and_unbound_reads_issue_none() {
    let k = Kernel::new(
        &[
            Load(0),
            Load(1),
            Load(2),
            Uniform(0),
            Mul(2, 3),
            Mul(1, 3),
            Mul(0, 3),
            Load(0),
            Literal(0.25f32.to_bits()),
            Fma(7, 8, 8),
        ],
        [4, 5, 6, 9],
    )
    .unwrap();
    let g = Grid::new([2, 1], [2, 2]).unwrap();
    let out = target([4, 2]);
    let a = addresses(g, out.size);
    let input = [70, 127, 241, 255];
    let src = source();
    for gain in [0.5f32, 1., 2., -1.] {
        let words = [gain.to_bits()];
        let p = k.prepare_with_source(g, Some(src), out, a, &words).unwrap();
        assert_eq!(
            p.refs().source,
            Some(Span {
                va: src.gpu,
                bytes: 48
            })
        );
        let mut reads = 0;
        let (_, rgba) = with_source(
            p.job(),
            p.code(),
            3,
            1,
            |va| {
                assert_eq!(va, src.gpu + 44);
                reads += 1;
                u32::from_le_bytes(input)
            },
            |_, _| {},
        );
        assert_eq!(reads, 1);
        let [r, g0, b, _] = input.map(|n| f32::from(n) / 255.);
        let want = [b * gain, g0 * gain, r * gain, r.mul_add(0.25, 0.25)];
        assert_eq!(
            rgba,
            want.map(|n| (n.clamp(0., 1.) * 255.).round_ties_even() as u8)
        );
        let zero = k.prepare(g, out, a, &words).unwrap();
        assert_eq!(zero.refs().source, None);
        assert_eq!(zero.code(), k.code_for_source(false));
        assert!(zero.code().len() < k.code().len());
        assert_eq!(ptr(zero.job(), SOURCE_OFFSET), 0);
        assert_eq!(
            invoke(zero.job(), zero.code(), 3, 1),
            (PIXELS + 76, [0, 0, 0, 64])
        );
        assert!(p.validate(p.job(), zero.code()).is_err());
        assert!(zero.validate(p.job(), zero.code()).is_err());
    }
}

#[test]
fn source_range_and_shader_resource_guards() {
    let src = source();
    let g = Grid::new([4, 4], [4, 2]).unwrap();
    let out = target([13, 7]);
    let a = addresses(g, out.size);
    let k = copy();
    for bad in [
        Target { gpu: 0, ..src },
        Target {
            gpu: src.gpu - 1,
            ..src
        },
        Target {
            gpu: src.gpu + 4,
            ..src
        },
        Target {
            size: [0, 3],
            ..src
        },
        Target {
            size: [6, 4097],
            ..src
        },
        Target { bytes: 0, ..src },
        Target { bytes: 87, ..src },
        Target { stride: 20, ..src },
        Target { stride: 30, ..src },
        Target { gpu: JOB, ..src },
        Target { gpu: CODE, ..src },
        Target { gpu: SINK, ..src },
        Target {
            gpu: PIXELS + 4,
            ..src
        },
    ] {
        assert!(
            k.prepare_with_source(g, Some(bad), out, a, &[]).is_err(),
            "{bad:?}"
        );
    }
    let p = k.prepare_with_source(g, Some(src), out, a, &[]).unwrap();
    for i in SOURCE_OFFSET..SOURCE_OFFSET + 32 {
        let mut job = *p.job();
        job[i] ^= 1;
        assert!(p.validate(&job, p.code()).is_err());
    }
    assert!(Kernel::new(&[Load(4)], [0; 4]).is_err());
    assert!(Kernel::new(&[Load(0), Uniform(40)], [0, 0, 0, 1]).is_err());
    assert!(
        Kernel::new(
            &[Load(0), Uniform(39), Literal(0.7f32.to_bits())],
            [0, 0, 1, 2]
        )
        .is_err()
    );
    let high = Kernel::new(&[Load(3), Uniform(39)], [0, 1, 0, 1]).unwrap();
    let h = high
        .prepare_with_source(g, Some(src), out, a, &[0.25f32.to_bits(); 40])
        .unwrap();
    let (_, channels) = with_source(h.job(), h.code(), 0, 0, |_| 0xaaff_ccdd, |_, _| {});
    assert_eq!(channels, [170, 64, 170, 64]);
    let dead = Kernel::new(&[Load(0), Uniform(47)], [1; 4]).unwrap();
    assert!(!dead.reads_image());
    assert_eq!(
        dead.code(),
        Kernel::new(&[Uniform(47)], [0; 4]).unwrap().code()
    );
    assert!(
        dead.prepare_with_source(g, Some(src), out, a, &[0; 48])
            .is_err()
    );
}

#[test]
fn overflow_in_discarded_source_offset_cannot_escape_pixel_zero() {
    let g = Grid::new([1, 65535], [1, 64]).unwrap();
    let out = target([1, 1]);
    let src = Target {
        gpu: 0xffff_fffc,
        bytes: 4,
        size: [1, 1],
        stride: 0xffff_fffc,
    };
    let p = copy()
        .prepare_with_source(g, Some(src), out, addresses(g, out.size), &[])
        .unwrap();
    for y in [1, 2, 65535, 65535 * 64 - 1] {
        let (dst, rgba) = with_source(
            p.job(),
            p.code(),
            0,
            y,
            |va| {
                assert_eq!(va, src.gpu);
                u32::MAX
            },
            |_, _| {},
        );
        assert_eq!(dst, SINK + u64::from(y - 1) * 4);
        assert_eq!(rgba, [0; 4]);
    }
}
