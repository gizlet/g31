//! Hand-checked v7 words and independent tests of the emitted ALU clauses.
#[path = "blend_isa/decode.rs"]
mod decode;
use decode::Inputs;
use g31_bifrost::{
    Error,
    blend::{Arithmetic, Channel, Equation, Factor, LogicOp},
    isa::blend::{TileOp, compile},
    raster::{BlendMode, ColorState},
};

const DATA: Inputs = Inputs {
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
    let mut code = compile(0, state, false, true).unwrap();
    let mut start = 0;
    while start < code.len() - 112 {
        let tuple = quad(&code[start..]);
        if (tuple >> 43) & 0x7fc000 == 0x2e0000 {
            // cmpf=3 is reserved. GT and GE must not silently decode it.
            let corrupted = tuple | (3u128 << (43 + 12));
            code[start..start + 16].copy_from_slice(&corrupted.to_le_bytes());
            DATA.run(&code);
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
    let load = TileOp::Load.encode();
    let store = TileOp::Store.encode();
    assert_eq!(quad(&load), 0x0280_0908_c002_dc23_80cb_1c1a_c000_400e);
    assert_eq!(quad(&store), 0x0280_0818_c002_fc23_80cb_1c1a_c000_400e);
    for bytes in [load, store] {
        assert_eq!(quad(&bytes[16..]), 0x10ed_0070);
    }
    let state = ColorState {
        blend: BlendMode::Logic(LogicOp::Xor),
        mask: 15,
    };
    let shader = compile(7, state, false, true).unwrap();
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
                let bytes = compile(rt, state, alpha_one, aa).unwrap();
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
fn quantization_round_trips_every_unorm_byte() {
    let state = ColorState {
        blend: BlendMode::Logic(LogicOp::Copy),
        mask: 15,
    };
    let bytes = compile(0, state, false, false).unwrap();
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
    let dst = data.dst.map(|v| f32::from(v) / 255.);
    let mut src = data.src.map(|v| v.clamp(0., 1.));
    let mut second = data.secondary.map(|v| v.clamp(0., 1.));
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
        match ch.equation {
            Add => x + y,
            Subtract => x - y,
            ReverseSubtract => y - x,
            Min => src[i].min(dst[i]),
            Max => src[i].max(dst[i]),
        }
        .clamp(0., 1.)
    })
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
                    ..DATA
                };
                let actual = data.run(&compile(data.rt, state, false, true).unwrap());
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
        ..DATA
    };
    for mask in 1..=15 {
        for alpha in [false, true] {
            let state = ColorState {
                blend: BlendMode::Arithmetic(a),
                mask,
            };
            assert_eq!(
                data.run(&compile(0, state, alpha, true).unwrap()),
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
        assert_eq!(compile(target, c, false, false), Err(Error::InvalidTarget));
    }
    let mut a = Arithmetic::default();
    a.rgb.src = Factor::Src1Alpha;
    let indexed = |v| ColorState {
        blend: BlendMode::Arithmetic(v),
        mask: 15,
    };
    assert_eq!(
        compile(1, indexed(a), false, false),
        Err(Error::InvalidTarget)
    );
    for value in [f32::NAN, f32::NEG_INFINITY, -0.01, 1.01, f32::INFINITY] {
        a.constant[2] = value.to_bits();
        assert_eq!(
            compile(0, indexed(a), false, true),
            Err(Error::InvalidUniform)
        );
    }
}
