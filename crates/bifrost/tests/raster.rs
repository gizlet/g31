use g31_bifrost::{
    Error,
    raster::*,
    triangle::{GEOMETRY_BYTES, VS_PUSH},
};
fn wd(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
fn state(s: RasterState) -> [u8; GEOMETRY_BYTES] {
    let mut b = [0; GEOMETRY_BYTES];
    s.apply(&mut b, [640, 480], true).unwrap();
    b
}

#[test]
fn tiler_winding_and_cull_mask_preserve_other_draw_flags() {
    let mut b = [0; GEOMETRY_BYTES];
    b[320..324].copy_from_slice(&0x1040_0003u32.to_le_bytes());
    for flags in 0..8 {
        let raster = RasterState {
            front_ccw: flags & 1 != 0,
            cull_front: flags & 2 != 0,
            cull_back: flags & 4 != 0,
            ..Default::default()
        };
        raster.apply(&mut b, [32, 32], false).unwrap();
        assert_eq!(wd(&b, 320), 0x1040_0003 | flags << 5);
        let empty = RasterState {
            scissor: Some([0, 0, 0, 5]),
            ..raster
        };
        empty.apply(&mut b, [32, 32], false).unwrap();
        assert_eq!(wd(&b, 320), 0x1040_00c3 | flags << 5);
    }
}

#[test]
fn viewport_intersection_and_reversed_depth() {
    let b = state(RasterState {
        viewport: Some([-40, 20, 400, 300]),
        scissor: Some([270, 4, 170, 60]),
        depth_range: [0.75, 0.25],
        ..Default::default()
    });
    assert_eq!(wd(&b, 728), 270 | (20 << 16));
    assert_eq!(wd(&b, 732), 359 | (63 << 16));
    for (i, x) in [200f32, 160., 150., 170., -0.25, 0.5]
        .into_iter()
        .enumerate()
    {
        assert_eq!(wd(&b, VS_PUSH + 4 * i), x.to_bits());
    }
    assert_eq!(wd(&b, 720), 0.25f32.to_bits());
    assert_eq!(wd(&b, 724), 0.75f32.to_bits());
    for scissor in [[-80, -20, 5, 5], [0, 0, 0, 64], [i32::MAX, 6, 12, 44]] {
        let b = state(RasterState {
            scissor: Some(scissor),
            ..Default::default()
        });
        assert_eq!(wd(&b, 320) & 0xc0, 0xc0);
    }
}
#[test]
fn compare_stencil_operations_and_masks() {
    let s = RasterState {
        depth: Some(DepthTest {
            compare: Compare::LessEqual,
            write: true,
        }),
        stencil: Some(StencilTest {
            compare: Compare::Equal,
            reference: 5,
            compare_mask: 0x33,
            write_mask: 0xe0,
            fail: StencilOp::Zero,
            depth_fail: StencilOp::IncrementWrap,
            pass: StencilOp::Replace,
        }),
        ..Default::default()
    };
    let b = state(s);
    assert_eq!(wd(&b, 544), 0x3b18_ffff);
    assert_eq!(wd(&b, 548), 0x0001_e0e0);
    for face in [552, 556] {
        assert_eq!(wd(&b, face), 0x0312_3305);
    }
    assert_eq!(
        s.apply(&mut [0; GEOMETRY_BYTES], [32, 32], false),
        Err(Error::InvalidTarget)
    );
}

#[test]
fn fixed_function_blend_matches_factor_equations() {
    use BlendMode::*;
    for blend in [
        Replace,
        SrcAlpha,
        SrcOver,
        Premultiplied,
        Additive,
        AdditiveAlpha,
        AdditiveOver,
        SrcAlphaOpaque,
        AdditiveOpaque,
        ReplaceAdditiveAlpha,
    ] {
        let b = state(RasterState {
            blend,
            ..Default::default()
        });
        let eq = wd(&b, 580);
        assert_eq!(eq >> 28, 15);
        assert_eq!(wd(&b, 576) & 1, u32::from(blend != Replace));
        for alpha in [0f32, 0.25, 0.5, 1.] {
            for (src, dst, shift) in [(0.125, 0.625, 0), (alpha, 0.75, 12)] {
                let field = (eq >> shift) & 4095;
                let a = match field & 3 {
                    2 => src,
                    3 => dst,
                    _ => panic!(),
                };
                let factor = match (field >> 8) & 7 {
                    1 => 0.,
                    5 => alpha,
                    _ => panic!(),
                };
                let c = if field & 2048 == 0 {
                    factor
                } else {
                    1. - factor
                };
                let b = match (field >> 4) & 3 {
                    0 => src - dst,
                    2 => src,
                    3 => dst,
                    _ => panic!(),
                };
                let expected = match blend {
                    Replace => src,
                    SrcAlpha => src * alpha + dst * (1. - alpha),
                    SrcOver if shift == 0 => src * alpha + dst * (1. - alpha),
                    SrcOver | Premultiplied => src + dst * (1. - alpha),
                    Additive => src + dst,
                    AdditiveAlpha => src * alpha + dst,
                    AdditiveOver if shift == 0 => src * alpha + dst,
                    AdditiveOver => src + dst,
                    SrcAlphaOpaque if shift == 0 => src * alpha + dst * (1. - alpha),
                    SrcAlphaOpaque => src,
                    AdditiveOpaque if shift == 0 => src + dst,
                    AdditiveOpaque => src,
                    ReplaceAdditiveAlpha if shift == 0 => src,
                    ReplaceAdditiveAlpha => src + dst,
                    Fixed(..) | FixedConst(..) => unreachable!("named fixed-function cases only"),
                    Logic(_) | Arithmetic(_) | Advanced(_) => {
                        unreachable!("fixed-function cases only")
                    }
                };
                assert_eq!(a + b * c, expected);
            }
        }
    }
    let b = state(RasterState {
        color_mask: 0,
        ..Default::default()
    });
    assert_eq!(wd(&b, 584) & 3, 3);
    let b = state(RasterState {
        color_mask: 5,
        ..Default::default()
    });
    assert_eq!(
        (wd(&b, 576) & 1, wd(&b, 580) >> 28, wd(&b, 584) & 3),
        (1, 5, 2)
    );
}

#[test]
fn onscreen_inversion_changes_only_y_scale() {
    let opts = RasterState {
        viewport: Some([7, 19, 120, 80]),
        scissor: Some([13, 22, 75, 30]),
        ..Default::default()
    };
    let a = state(opts);
    let mut b = state(RasterState {
        flip_y: true,
        ..opts
    });
    assert_eq!(wd(&b, VS_PUSH + 8), (-40f32).to_bits());
    assert_eq!(wd(&b, VS_PUSH + 12), 59f32.to_bits());
    b[VS_PUSH + 11] ^= 0x80;
    assert_eq!(a, b);
}
