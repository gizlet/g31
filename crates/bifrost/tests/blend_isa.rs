//! Hand-checked v7 words and independent tests of the emitted ALU clauses.
#[path = "blend_isa/decode.rs"]
mod decode;
use decode::Inputs;
use g31_bifrost::{
    Error,
    blend::{Arithmetic, Channel, Equation, Factor, LogicOp},
    isa::blend::{TileOp, compile},
    raster::{BlendMode, ColorState, RawFormat, TargetFormat},
};

/// v7.xml has the numbers of the formats. Bits 12 to 19 of a conversion take
/// one of them, bit 20 stands for sRGB, and 1 in bits 24 to 26 for f32.
const RGBA8: u32 = 237 << 12 | 1 << 24;
const RGBA16F: u32 = 223 << 12 | 1 << 24;
const RGBA8_SNORM: u32 = 123 << 12 | 1 << 24;

const DATA: Inputs = Inputs {
    conversion: RGBA8,
    tile: None,
    alone: false,
    src: [0.125, 0.28125, 0.6875, 0.625],
    secondary: [0.25, 0.5625, 0.875, 0.375],
    dst: [216, 33, 153, 121],
    rt: 0,
    sample: Some(2),
    link: 0x0280_0050,
};

fn quad(b: &[u8]) -> u128 {
    u128::from_le_bytes(b[..16].try_into().unwrap())
}

#[test]
#[should_panic(expected = "reserved CSEL comparison")]
fn reject_reserved_compare_in_an_advanced_blend_instruction() {
    use g31_bifrost::blend::Advanced;
    let state = ColorState {
        blend: BlendMode::Advanced(Advanced::SoftLight),
        mask: 15,
    };
    let mut code = compile(0, state, TargetFormat::Rgba8, false, true).unwrap();
    let mut start = 0;
    while start < code.len() - 112 {
        let tuple = quad(&code[start..]);
        if (tuple >> 43) & 0x7fc000 == 0x2e0000 {
            // cmpf=3 is reserved. GT and GE must not silently decode it.
            let corrupted = tuple | (3u128 << (43 + 12));
            code[start..start + 16].copy_from_slice(&corrupted.to_le_bytes());
            let data = Inputs {
                alone: true,
                ..DATA
            };
            data.run(&code);
            return;
        }
        start += if tuple & 64 == 0 { 32 } else { 16 };
    }
    panic!("missing expected CSEL.f32 clause");
}

#[test]
fn v7_tile_access_and_return_words() {
    // ISA.xml: LD_TILE.v4/ST_TILE.v4 read ports 0,1 and EC0.lo.
    // The second quad carries the v7 RGBA8_TB f32 conversion word.
    let load = TileOp::Load.encode(TargetFormat::Rgba8);
    let store = TileOp::Store.encode(TargetFormat::Rgba8);
    assert_eq!(quad(&load), 0x0280_0908_c002_dc23_80cb_1c1a_c000_400e);
    assert_eq!(quad(&store), 0x0280_0818_c002_fc23_80cb_1c1a_c000_400e);
    for bytes in [load, store] {
        assert_eq!(quad(&bytes[16..]), 0x10ed_0070);
    }
    let state = ColorState {
        blend: BlendMode::Logic(LogicOp::Xor),
        mask: 15,
    };
    let shader = compile(7, state, TargetFormat::Rgba8, false, true).unwrap();
    assert_eq!(shader[96..128], load);
    // Last three quads: OPAQUE BLEND with a scratch link destination,
    // EC0 = [RGBA8 f32 conversion : slot seven, four lanes, opaque],
    // then JUMP r48. The original caller link must survive this write.
    let tail = &shader[shader.len() - 112 - 48..];
    assert_eq!(quad(tail), 0x0240_0818_c002_a583_80cb_186b_c3cf_490e);
    assert_eq!(quad(&tail[16..]), 0x10ed_0000_0070_0170);
    assert_eq!(quad(&tail[32..]), 0x0000_0000_0003_f8d3_80cb_1843_0000_004b);
}

fn unorm(v: f32) -> u8 {
    (v.clamp(0., 1.) * 255.).round_ties_even() as u8
}

#[test]
fn all_logic_tables_preserve_masks_and_address_the_current_sample() {
    for op in LogicOp::ALL {
        for mask in 1..=15 {
            for rt in 0..8 {
                let state = ColorState {
                    blend: BlendMode::Logic(op),
                    mask,
                };
                let aa = rt % 2 == 1;
                let alpha_one = mask % 3 == 0;
                let bytes = compile(rt, state, TargetFormat::Rgba8, alpha_one, aa).unwrap();
                let data = Inputs {
                    src: [-0.1, 1.5, 0.5, 0.375],
                    rt,
                    sample: aa.then_some(mask % 4),
                    link: if rt == 7 { 0 } else { DATA.link },
                    ..DATA
                };
                let actual = data.run(&bytes).map(unorm);
                for (i, got) in actual.into_iter().enumerate() {
                    let dst = data.dst[i];
                    let src = if i == 3 && alpha_one && aa {
                        255
                    } else {
                        unorm(data.src[i])
                    };
                    // GL logic op numbers encode the truth table, from 11
                    // in bit 0 to 00 in bit 3. Evaluate it bit by bit.
                    let mut expected = 0;
                    for bit in 0..8 {
                        let index = 3 - 2 * ((src >> bit) & 1) - ((dst >> bit) & 1);
                        expected |= ((op as u8 >> index) & 1) << bit;
                    }
                    if mask & (1 << i) == 0 {
                        expected = dst;
                    }
                    assert_eq!(got, expected, "{op:?} lane {i} target {rt}");
                }
            }
        }
    }
}

#[test]
fn logic_operations_work_with_all_bits_of_a_tile_with_ten() {
    let most = [1023u16, 1023, 1023, 3];
    let old = [0x2a5u16, 0x133, 0, 2];
    let src = [0x0f3u16, 1023, 0x15a, 1];
    for op in LogicOp::ALL {
        let state = ColorState {
            blend: BlendMode::Logic(op),
            mask: 15,
        };
        let data = Inputs {
            src: std::array::from_fn(|i| f32::from(src[i]) / f32::from(most[i])),
            sample: None,
            conversion: 238 << 12 | 1 << 24,
            tile: Some(std::array::from_fn(|i| {
                f32::from(old[i]) / f32::from(most[i])
            })),
            ..DATA
        };
        let got = data.run(&compile(0, state, TargetFormat::Rgb10A2, false, false).unwrap());
        for i in 0..4 {
            // The truth table from 11 in bit 0 to 00 in bit 3.
            let bit = |at| 3 - 2 * ((src[i] >> at) & 1) - ((old[i] >> at) & 1);
            let all = |sum: u16, at: u16| sum | ((op as u16 >> bit(at)) & 1) << at;
            let expected = (0..10).fold(0, all) & most[i];
            let got = (got[i] * f32::from(most[i])).round_ties_even() as u16;
            assert_eq!(got, expected, "{op:?} lane {i}");
        }
    }
}

#[test]
fn a_blend_shader_reads_and_writes_what_is_in_the_tile() {
    let largest = Channel {
        equation: Equation::Max,
        ..Channel::default()
    };
    let arithmetic = BlendMode::Arithmetic(Arithmetic {
        rgb: largest,
        alpha: largest,
        constant: [0; 4],
    });
    let logic = BlendMode::Logic(LogicOp::Xor);
    use TargetFormat::*;
    for (format, blend, conversion) in [
        (Rgba8, arithmetic, RGBA8),
        (R8, arithmetic, RGBA8),
        (Rg8, arithmetic, RGBA8),
        (Rgb565, arithmetic, 227 << 12 | 1 << 24),
        (Rgb10A2, arithmetic, 238 << 12 | 1 << 24),
        // Equations have linear colors, while logic operations have the bits.
        (Srgb8Alpha8, arithmetic, RGBA8 | 1 << 20),
        (Srgb8Alpha8, logic, RGBA8),
        (Rg16Float, arithmetic, 207 << 12 | 1 << 24),
        (Rgba16Float, arithmetic, RGBA16F),
        (Raw(RawFormat::Rgba8Snorm), arithmetic, RGBA8_SNORM),
    ] {
        let state = ColorState { blend, mask: 15 };
        let data = Inputs {
            conversion,
            sample: None,
            ..DATA
        };
        data.run(&compile(0, state, format, false, false).unwrap());
    }
}

#[test]
fn quantization_round_trips_every_unorm_byte() {
    let state = ColorState {
        blend: BlendMode::Logic(LogicOp::Copy),
        mask: 15,
    };
    let bytes = compile(0, state, TargetFormat::Rgba8, false, false).unwrap();
    for i in (0..=252).step_by(4) {
        let expected = [i, i + 1, i + 2, i + 3];
        let data = Inputs {
            src: expected.map(|x| f32::from(x) / 255.),
            sample: None,
            ..DATA
        };
        assert_eq!(data.run(&bytes).map(unorm), expected);
    }
}

const FACTORS: [Factor; 19] = {
    use Factor::*;
    [
        Zero,
        One,
        SrcColor,
        OneMinusSrcColor,
        DstColor,
        OneMinusDstColor,
        SrcAlpha,
        OneMinusSrcAlpha,
        DstAlpha,
        OneMinusDstAlpha,
        ConstantColor,
        OneMinusConstantColor,
        ConstantAlpha,
        OneMinusConstantAlpha,
        SrcAlphaSaturate,
        Src1Color,
        OneMinusSrc1Color,
        Src1Alpha,
        OneMinusSrc1Alpha,
    ]
};

fn expected(a: Arithmetic, data: Inputs, alpha_to_one: bool, mask: u8) -> [f32; 4] {
    let dst = data.previous();
    // Only half floats keep what is less than −1 or more than one.
    let stored = |v: f32| match data.conversion {
        RGBA8 => v.clamp(0., 1.),
        RGBA8_SNORM => v.clamp(-1., 1.),
        _ => v,
    };
    let mut src = data.src.map(stored);
    let mut second = data.secondary.map(stored);
    if alpha_to_one {
        src[3] = 1.;
        second[3] = 1.;
    }
    let constant = a.constant.map(f32::from_bits);
    std::array::from_fn(|i| {
        if mask & (1 << i) == 0 {
            return dst[i];
        }
        let ch = if i == 3 { a.alpha } else { a.rgb };
        let factors = [
            src[i],
            dst[i],
            src[3],
            dst[3],
            constant[i],
            constant[3],
            second[i],
            second[3],
        ];
        let factor = |f: Factor| match f {
            Factor::Zero => 0.,
            Factor::One => 1.,
            Factor::SrcAlphaSaturate => {
                if i == 3 {
                    1.
                } else {
                    src[3].min(1. - dst[3])
                }
            }
            _ => {
                let n = if f.uses_src1() {
                    f as usize - 3
                } else {
                    f as usize - 2
                };
                if n % 2 == 0 {
                    factors[n / 2]
                } else {
                    1. - factors[n / 2]
                }
            }
        };
        let x = src[i] * factor(ch.src);
        let y = dst[i] * factor(ch.dst);
        use Equation::*;
        stored(match ch.equation {
            Add => x + y,
            Subtract => x - y,
            ReverseSubtract => y - x,
            Min => src[i].min(dst[i]),
            Max => src[i].max(dst[i]),
        })
    })
}

#[test]
fn blending_into_raw_targets_has_the_limits_of_their_numbers() {
    use Equation::*;
    let signed = TargetFormat::Raw(RawFormat::Rgba8Snorm);
    let targets = [
        (
            TargetFormat::Rgba16Float,
            RGBA16F,
            [2.5f32, -1.25, 0.5, 3.],
            [4.5, -3.25, 0.125, 2.],
        ),
        // The program limits colors, while constants have limits already.
        (
            signed,
            RGBA8_SNORM,
            [0.75, -1., 0.5, -0.25],
            [0.25, -0.75, 1., -0.5],
        ),
    ];
    for (format, conversion, constant, tile) in targets {
        for (i, src) in FACTORS.into_iter().enumerate() {
            for (j, dst) in FACTORS.into_iter().enumerate() {
                let equation = [Add, Subtract, ReverseSubtract, Min, Max][(i + j) % 5];
                let a = Arithmetic {
                    rgb: Channel { src, dst, equation },
                    alpha: Channel {
                        src: dst,
                        dst: src,
                        equation: Add,
                    },
                    constant: constant.map(f32::to_bits),
                };
                for mask in [15, 1 + (i * 19 + j) as u8 % 15] {
                    let data = Inputs {
                        src: [1.75, -0.5, 6.25, 1.5],
                        secondary: [-2., 0.25, 3.5, -0.75],
                        tile: Some(tile),
                        conversion,
                        sample: None,
                        alone: a.uses_src1(),
                        ..DATA
                    };
                    let state = ColorState {
                        blend: BlendMode::Arithmetic(a),
                        mask,
                    };
                    let code = compile(0, state, format, false, false);
                    let (got, want) = (data.run(&code.unwrap()), expected(a, data, false, mask));
                    for (got, want) in got.into_iter().zip(want) {
                        // One rounding instead of two where a shader has a constant.
                        assert!((got - want).abs() < 1e-5, "{got} instead of {want}: {a:?}");
                    }
                }
            }
        }
    }
}

#[test]
fn only_a_whole_color_replaces_half_floats_without_a_shader() {
    use TargetFormat::{Rg16Float, Rgba16Float};
    let state =
        |format: TargetFormat, blend, mask| ColorState::for_raw(format.raw().unwrap(), blend, mask);
    let whole = ColorState::default();
    assert_eq!(state(Rgba16Float, None, 15), whole);
    // These two channels are all that the target has.
    assert_eq!(state(Rg16Float, None, 3), whole);
    assert_eq!(state(Rg16Float, None, 12).mask, 0);
    for (format, mask, written) in [(Rgba16Float, 7, 7), (Rg16Float, 1, 13), (Rg16Float, 6, 14)] {
        let partial = state(format, None, mask);
        assert!(partial.needs_shader());
        assert_eq!(partial.mask, written);
    }
    // Constants that nothing uses do not lead to another shader.
    let mut a = Arithmetic {
        constant: [f32::INFINITY.to_bits(); 4],
        ..Arithmetic::REPLACE
    };
    assert_eq!(state(Rgba16Float, Some(a), 15), whole);
    a.rgb.dst = Factor::ConstantColor;
    let BlendMode::Arithmetic(limited) = state(Rgba16Float, Some(a), 15).blend else {
        panic!("a constant needs a shader")
    };
    assert_eq!(limited.constant, [f32::MAX.to_bits(); 4]);
    let signed = TargetFormat::Raw(RawFormat::Rgba8Snorm);
    let BlendMode::Arithmetic(limited) = state(signed, Some(a), 15).blend else {
        panic!("a constant needs a shader")
    };
    assert_eq!(limited.constant, [1f32.to_bits(); 4]);
    // The alpha of red and green is one.
    a.rgb.dst = Factor::OneMinusDstAlpha;
    assert_eq!(state(Rg16Float, Some(a), 15), whole);
    assert!(state(Rgba16Float, Some(a), 15).needs_shader());
    // The smaller one of a negative alpha and zero.
    a.rgb = Channel {
        src: Factor::SrcAlphaSaturate,
        dst: Factor::One,
        ..Channel::REPLACE
    };
    let data = Inputs {
        src: [2., 4., 0., -0.5],
        tile: Some([10., 20., 0., 7.]),
        conversion: 207 << 12 | 1 << 24,
        sample: None,
        ..DATA
    };
    let pair = state(Rg16Float, Some(a), 15);
    let got = data.run(&compile(0, pair, Rg16Float, false, false).unwrap());
    assert_eq!(got[..2], [9., 18.]);
}

#[test]
fn a_shader_leaves_out_channels_of_integers() {
    let format = TargetFormat::Raw(RawFormat::Rgba16Sint);
    let raw = format.raw().unwrap();
    // Integers never blend.
    let a = Arithmetic {
        rgb: Channel {
            src: Factor::SrcAlpha,
            dst: Factor::One,
            ..Channel::REPLACE
        },
        ..Arithmetic::REPLACE
    };
    assert_eq!(ColorState::for_raw(raw, Some(a), 15), ColorState::default());
    let words = |v: [i32; 4]| v.map(|v| f32::from_bits(v as u32));
    let data = Inputs {
        src: words([-3, 4, -5, i32::MIN]),
        tile: Some(words([100, -200, 300, 1])),
        conversion: 220 << 12 | 2 << 24,
        sample: None,
        ..DATA
    };
    for mask in 1..15 {
        let state = ColorState::for_raw(raw, Some(a), mask);
        let got = data.run(&compile(0, state, format, false, false).unwrap());
        let want: [u32; 4] = std::array::from_fn(|i| {
            let from = if mask >> i & 1 != 0 {
                data.src
            } else {
                data.tile.unwrap()
            };
            from[i].to_bits()
        });
        assert_eq!(got.map(f32::to_bits), want, "{mask}");
    }
}

#[test]
fn raw_formats_keep_their_number() {
    use g31_bifrost::texel::Class;
    let formats = (0..=u8::MAX).map(TargetFormat::from_u8);
    let known: Vec<_> = formats.take(8 + RawFormat::ALL.len()).collect();
    for (number, format) in known.iter().enumerate() {
        assert_eq!(usize::from(format.to_u8()), number, "{format:?}");
    }
    assert_eq!(TargetFormat::from_u8(255), TargetFormat::Rgba8);
    for format in RawFormat::ALL {
        let raw = TargetFormat::Raw(format);
        let (tile, memory) = raw.tile();
        let expected = match raw.bytes_per_pixel() {
            1 => (32, 0),
            2 => (33, 1),
            4 => (34, 3),
            8 => (35, 5),
            16 => (36, 7),
            other => panic!("{other} bytes"),
        };
        assert_eq!((tile, memory), expected, "{format:?}");
        let words = ColorState::default().target_descriptor(raw).unwrap();
        let registers = match format.class() {
            Class::Float => 1,
            Class::Sint => 2,
            Class::Uint => 3,
        };
        assert_eq!(words[3] >> 24, registers, "{format:?}");
    }
}

#[test]
fn indexed_rgb_and_alpha_equations_with_secondary_sources_and_constants() {
    use Equation::*;
    let equations = [Add, Subtract, ReverseSubtract, Min, Max];
    let constant = [0x3eab_1237, 0x3e57_802f, 0x3f24_9f69, 0x3e23_4563];
    for (i, src) in FACTORS.into_iter().enumerate() {
        for (j, dst) in FACTORS.into_iter().enumerate() {
            for (k, &equation) in equations.iter().enumerate() {
                let a = Arithmetic {
                    rgb: Channel { src, dst, equation },
                    alpha: Channel {
                        src: dst,
                        dst: src,
                        equation: equations[(k + 2) % 5],
                    },
                    constant,
                };
                let state = ColorState {
                    blend: BlendMode::Arithmetic(a),
                    mask: 15,
                };
                let data = Inputs {
                    rt: if a.uses_src1() {
                        0
                    } else {
                        ((i + j) % 8) as u8
                    },
                    alone: a.uses_src1(),
                    ..DATA
                };
                let actual =
                    data.run(&compile(data.rt, state, TargetFormat::Rgba8, false, true).unwrap());
                assert_eq!(actual, expected(a, data, false, 15), "{a:?}");
            }
        }
    }
    let a = Arithmetic {
        rgb: Channel {
            src: Factor::Src1Alpha,
            dst: Factor::OneMinusSrcAlpha,
            equation: Add,
        },
        alpha: Channel {
            src: Factor::ConstantAlpha,
            dst: Factor::Src1Color,
            equation: ReverseSubtract,
        },
        constant,
    };
    let data = Inputs {
        src: [-1., 2., 0.3, 0.7],
        secondary: [2., -1., 0.5, 0.1],
        alone: true,
        ..DATA
    };
    for mask in 1..=15 {
        for alpha in [false, true] {
            let state = ColorState {
                blend: BlendMode::Arithmetic(a),
                mask,
            };
            assert_eq!(
                data.run(&compile(0, state, TargetFormat::Rgba8, alpha, true).unwrap()),
                expected(a, data, alpha, mask)
            );
        }
    }
}

#[test]
fn immediate_blend_constants_preserve_f32_rounding_and_normalized_alpha() {
    for channel in [
        Channel::default(),
        Channel {
            src: Factor::Zero,
            dst: Factor::One,
            equation: Equation::Add,
        },
    ] {
        for values in [[0., 1., 0.5, 0.25], [0.1234567, 0.99999994, 0.000001, 0.3]] {
            let a = Arithmetic {
                rgb: Channel {
                    src: Factor::ConstantColor,
                    dst: Factor::OneMinusConstantColor,
                    equation: Equation::Add,
                },
                alpha: channel,
                constant: values.map(f32::to_bits),
            };
            let data = Inputs {
                src: [-0.5, 1.2, 0.15, 1.4],
                sample: None,
                ..DATA
            };
            let code = compile(
                0,
                ColorState {
                    blend: BlendMode::Arithmetic(a),
                    mask: 15,
                },
                TargetFormat::Rgba8,
                false,
                false,
            )
            .unwrap();
            assert_eq!(data.run(&code), expected(a, data, false, 15));
            // Three pairs of immediate multiplies and three saturated adds,
            // with at most one MOV for alpha. Includes load, return and padding.
            assert!(code.len() <= 576);
        }
    }
}

#[test]
fn invalid_shader_requests_fail_before_code_is_published() {
    let state = ColorState {
        blend: BlendMode::Logic(LogicOp::Or),
        mask: 15,
    };
    for (target, c) in [
        (8, state),
        (255, state),
        (0, ColorState::default()),
        (0, ColorState { mask: 0, ..state }),
        (0, ColorState { mask: 16, ..state }),
    ] {
        assert_eq!(
            compile(target, c, TargetFormat::Rgba8, false, false),
            Err(Error::InvalidTarget)
        );
    }
    let mut a = Arithmetic::default();
    a.rgb.src = Factor::Src1Alpha;
    let indexed = |v| ColorState {
        blend: BlendMode::Arithmetic(v),
        mask: 15,
    };
    assert_eq!(
        compile(1, indexed(a), TargetFormat::Rgba8, false, false),
        Err(Error::InvalidTarget)
    );
    for value in [f32::NAN, f32::NEG_INFINITY, -0.01, 1.01, f32::INFINITY] {
        a.constant[2] = value.to_bits();
        assert_eq!(
            compile(0, indexed(a), TargetFormat::Rgba8, false, true),
            Err(Error::InvalidUniform)
        );
    }
}
