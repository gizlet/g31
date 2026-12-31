//! ES 3.2 §15.1.5.3, tables 15.3–15.4. Feed the real encoded v7 program
//! to the test instruction decoder. Compare with a double-precision model
//! operating on straight RGB, never the emitter's premultiplied registers.
#[path = "blend_isa/decode.rs"]
mod decode;
use decode::Inputs;
use g31_bifrost::{
    Error,
    blend::Advanced,
    isa::blend::compile,
    raster::{BlendMode, ColorState, TargetFormat},
};

type Rgb = [f64; 3];
type Rgba = [f64; 4];
fn luminosity([r, g, b]: Rgb) -> f64 {
    (30. * r + 59. * g + 11. * b) / 100.
}

fn chroma(v: Rgb) -> f64 {
    v.into_iter().reduce(f64::max).unwrap() - v.into_iter().reduce(f64::min).unwrap()
}

fn tint(hue: Rgb, saturation: Option<Rgb>, light: Rgb) -> Rgb {
    // Reconstruct the middle channel from the hue ordering. Equal
    // endpoints have no hue, so only the requested luminosity remains.
    let mut base = hue;
    if let Some(s) = saturation {
        let mut order = [0, 1, 2];
        order.sort_by(|&i, &j| hue[i].total_cmp(&hue[j]));
        let [low, mid, high] = order;
        let width = hue[high] - hue[low];
        base = [0.; 3];
        if width > 0. {
            base[high] = chroma(s);
            base[mid] = base[high] * ((hue[mid] - hue[low]) / width);
        }
    }
    // Intersect the ray from neutral gray toward the colored pixel with
    // the unit RGB cube. This preserves luminance while clipping the
    // entire vector together instead of saturating individual channels.
    let target = luminosity(light);
    let delta = base.map(|x| x - luminosity(base));
    let gain = delta.iter().fold(1.0_f64, |scale, &d| {
        if d < 0. {
            scale.min(-target / d)
        } else if d > 0. {
            scale.min((1. - target) / d)
        } else {
            scale
        }
    });
    delta.map(|d| target + d * gain)
}

fn shade(mode: Advanced, s: Rgb, d: Rgb) -> Rgb {
    use Advanced::*;
    match mode {
        HslHue => return tint(s, Some(d), d),
        HslSaturation => return tint(d, Some(s), d),
        HslColor => return tint(s, None, d),
        HslLuminosity => return tint(d, None, s),
        _ => (),
    }
    let hard = |a: f64, b: f64| {
        if a <= 0.5 {
            2. * a * b
        } else {
            1. - 2. * (1. - a) * (1. - b)
        }
    };
    std::array::from_fn(|i| {
        let (x, y) = (s[i], d[i]);
        match mode {
            Multiply => x * y,
            Screen => 1. - (1. - x) * (1. - y),
            Overlay => hard(y, x),
            Darken => x.min(y),
            Lighten => x.max(y),
            ColorDodge if y <= 0. => 0.,
            ColorDodge if x >= 1. => 1.,
            ColorDodge => (y / (1. - x)).min(1.),
            ColorBurn if y >= 1. => 1.,
            ColorBurn if x <= 0. => 0.,
            ColorBurn => 1. - ((1. - y) / x).min(1.),
            HardLight => hard(x, y),
            SoftLight if x <= 0.5 => y * y * (1. - 2. * x) + 2. * x * y,
            SoftLight => {
                let highlight = if y <= 0.25 {
                    ((16. * y - 12.) * y + 4.) * y
                } else {
                    y.sqrt()
                };
                (2. - 2. * x) * y + (2. * x - 1.) * highlight
            }
            Difference => (x - y).abs(),
            Exclusion => x * (1. - y) + y * (1. - x),
            _ => unreachable!(),
        }
    })
}

fn straight([r, g, b, a]: Rgba) -> Rgb {
    if a == 0. {
        assert_eq!(
            [r, g, b],
            [0.; 3],
            "undefined unassociated RGB at zero alpha"
        );
        [0.; 3]
    } else {
        [r / a, g / a, b / a]
    }
}

fn reference(mode: Advanced, source: Rgba, dest: Rgba) -> Rgba {
    let a = source[3];
    let b = dest[3];
    let common = shade(mode, straight(source), straight(dest));
    std::array::from_fn(|i| {
        if i == 3 {
            1. - (1. - a) * (1. - b)
        } else {
            a * b * common[i] + (1. - b) * source[i] + (1. - a) * dest[i]
        }
    })
}

fn check(mode: Advanced, bytes: &[u8], input: Inputs, mask: u8, one: bool) {
    let mut source = input.src.map(|x| f64::from(x.clamp(0., 1.)));
    if one && input.sample.is_some() {
        source[3] = 1.;
    }
    let dest = input.dst.map(|x| f64::from(x) / 255.);
    let wanted = reference(mode, source, dest);
    let actual = input.run(bytes);
    let unorm = |x: f64| (x.clamp(0., 1.) * 255.).round_ties_even() as u8;
    for i in 0..4 {
        let enabled = mask & (1 << i) != 0;
        let expected = if enabled { wanted[i] } else { dest[i] };
        let got = f64::from(actual[i]);
        let diff = (got - expected).abs();
        assert!(
            got.is_finite() && diff <= 2e-5 && unorm(got).abs_diff(unorm(expected)) <= 1,
            "{mode:?} mask={mask:#x} alpha_to_one={one} lane={i}: {input:?} got={actual:?} expected={expected} diff={diff}"
        );
        if !enabled {
            assert_eq!(
                actual[i].to_bits(),
                (f32::from(input.dst[i]) / 255.).to_bits(),
                "masked channel must be the unmodified destination"
            );
        }
    }
}
fn shader(mode: Advanced, mask: u8, aa: bool, one: bool) -> Vec<u8> {
    compile(
        0,
        ColorState {
            blend: BlendMode::Advanced(mode),
            mask,
        },
        TargetFormat::Rgba8,
        one,
        aa,
    )
    .unwrap()
}

fn pair(src: [f32; 4], dst: [u8; 4]) -> Inputs {
    Inputs {
        src,
        secondary: [f32::NAN; 4],
        dst,
        rt: 0,
        sample: None,
        link: 0,
        conversion: 237 << 12 | 1 << 24,
        tile: None,
        alone: true,
    }
}

#[test]
fn hand_computed_anchors_cover_noncommutative_modes_and_singular_endpoints() {
    use Advanced::*;
    assert_eq!(
        shade(ColorDodge, [1., 1., 0.5], [0., 0.25, 0.125]),
        [0., 1., 0.25]
    );
    assert_eq!(
        shade(ColorBurn, [0., 0., 0.5], [1., 0.25, 0.75]),
        [1., 0., 0.5]
    );
    assert_eq!(shade(Overlay, [0.125; 3], [0.75; 3]), [0.5625; 3]);
    assert_eq!(shade(HardLight, [0.125; 3], [0.75; 3]), [0.1875; 3]);
    assert_eq!(
        shade(SoftLight, [0., 1., 1.], [0.5, 0.25, 0.5625]),
        [0.25, 0.5, 0.75]
    );
    assert_eq!(shade(HslColor, [1., 0., 0.], [1.; 3]), [1.; 3]);
    assert_eq!(shade(HslHue, [0.75; 3], [0., 1., 0.]), [0.59; 3]);
    assert_eq!(
        reference(Multiply, [0.5, 0., 0., 0.5], [0., 0.25, 0., 0.25]),
        [0.375, 0.125, 0., 0.625]
    );
}

#[test]
fn all_equations_cover_transparent_and_partial_alpha_masks_and_each_sample() {
    let pixels = [
        pair([0.; 4], [0; 4]),
        pair([0.; 4], [45, 1, 119, 119]),
        pair([0.125, 0.25, 0.375, 0.5], [0; 4]),
        pair([1., 0., 1., 1.], [0, 255, 255, 255]),
        pair([0., 1., 0.5, 1.], [255, 0, 127, 255]),
        pair([0.125, 0.49, 0.5, 0.5], [32, 64, 96, 128]),
        pair([0.5, 0.5, 0.5, 1.], [31, 32, 33, 128]),
        pair([1., 1., 1., 1.], [31, 32, 33, 128]),
        pair([0.49999997, 0.5, 0.50000006, 1.], [31, 32, 33, 128]),
        pair([0., 0., 0., -1.], [41, 196, 3, 220]),
        pair([-0.5, 0.125, 2., 1.25], [0, 95, 48, 95]),
        pair([0.0625, 0.5, 0.0625, 0.75], [144, 1, 143, 187]),
        pair([0.5, 0.1, 0.3125, 0.625], [0, 63, 24, 99]),
        pair([0.003, 0., 0.001, 0.003], [1, 1, 0, 1]),
        pair([0., 0.25, 0.5, 0.5], [17, 17, 17, 18]),
    ];
    for mode in Advanced::ALL {
        for mask in 1..=15 {
            for (aa, one) in [(false, false), (true, false), (true, true)] {
                let bytes = shader(mode, mask, aa, one);
                for (i, mut data) in pixels.into_iter().enumerate() {
                    data.sample = aa.then_some((i % 4) as u8);
                    data.link = if i % 2 == 0 { 0 } else { 0x0210_4110 };
                    check(mode, &bytes, data, mask, one);
                }
            }
        }
    }
}

#[test]
fn near_gray_hsl_and_luminosity_clipping_preserve_order_and_chroma() {
    use Advanced::*;
    let above = f32::from_bits(0.5f32.to_bits() + 1);
    let below = f32::from_bits(0.5f32.to_bits() - 1);
    for mode in [HslHue, HslSaturation, HslColor, HslLuminosity] {
        let bytes = shader(mode, 15, false, false);
        for src in [
            [0.5; 4],
            [0.5, 0.5, 0.5, 1.],
            [below, 0.5, above, 1.],
            [1e-30, 0., 0., 1.],
            [1e-30, 4e-30, 2e-30, 1.],
            [f32::MIN_POSITIVE, 0., 0., 1.],
            [1., 0., 0., 1.],
            [0., 0., 1., 1.],
            [0., 1., 0., 1.],
            [0.125, 0.375, 0.5, 0.5],
            [0.00001, 0.00002, 0., 0.00002],
        ] {
            for dst in [
                [0; 4],
                [255, 0, 0, 255],
                [255; 4],
                [0, 1, 2, 255],
                [253, 254, 255, 255],
                [127, 127, 127, 255],
                [1, 1, 1, 2],
                [0, 190, 175, 191],
                [170, 35, 3, 211],
            ] {
                check(mode, &bytes, pair(src, dst), 15, false);
            }
        }
    }
}

#[test]
fn varied_premultiplied_rgba8_inputs_match_straight_color_reference() {
    let mut state = 0x31bc_1782u32;
    let mut value = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for mode in Advanced::ALL {
        let bytes = shader(mode, 15, true, false);
        for i in 0..256 {
            let a = (value() & 255) as u8;
            let b = (value() & 255) as u8;
            let mut color = |alpha: u8| {
                [0, 1, 2, 3].map(|j| {
                    if j == 3 {
                        alpha
                    } else {
                        (value() % (u32::from(alpha) + 1)) as u8
                    }
                })
            };
            let mut data = pair(color(a).map(|x| f32::from(x) / 255.), color(b));
            data.sample = Some((i % 4) as u8);
            check(mode, &bytes, data, 15, false);
        }
    }
}

#[test]
fn advanced_is_rejected_for_nonzero_color_output_or_invalid_mask() {
    for mode in Advanced::ALL {
        for (target, mask) in [(0, 0), (0, 16), (1, 15), (7, 5)] {
            let color = ColorState {
                blend: BlendMode::Advanced(mode),
                mask,
            };
            assert_eq!(
                compile(target, color, TargetFormat::Rgba8, false, false),
                Err(Error::InvalidTarget)
            );
        }
    }
}
