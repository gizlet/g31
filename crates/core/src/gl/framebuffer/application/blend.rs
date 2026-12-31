//! Device-less API captures of the blend state consumed by each shader.
use super::*;
use g31_linux::{Arithmetic, Channel, Equation, Factor, LogicOp};

const LOGIC: u32 = 0xbf2;
const COLOR: u32 = 0x8005;
const SRC1: u32 = 0x88f9;
type Separate = extern "C" fn(u32, u32, u32, u32);
type ColorFn = extern "C" fn(f32, f32, f32, f32);
type Mask = extern "C" fn(u32, u8, u8, u8, u8);
fn active(i: usize) -> BlendMode {
    current(|c| Ok(Some(c.inputs.pending[i].blend0()))).unwrap()
}
fn get_color() -> [f32; 4] {
    let get = gl!(c"glGetFloatv", unsafe extern "C" fn(u32, *mut f32));
    let mut dst = [23.; 6];
    // SAFETY: four components with sentinels on both sides.
    unsafe { get(COLOR, dst.as_mut_ptr().add(1)) }
    assert_eq!((dst[0], dst[5]), (23., 23.));
    expect(0);
    dst[1..5].try_into().unwrap()
}

#[test]
fn packaged_shader_pairs_link_and_capture_each_tile_route() {
    const APP: &str = include_str!("../../../../../egl/tests/blend.c");
    for es in [false, true] {
        let _scene = targets8(es);
        let program = link_program(stages(APP, es, "fragment"));
        routes(&ALL);
        gl!(c"glUseProgram", Cap)(program);
        gl!(c"glEnable", Cap)(BLEND);
        gl!(c"glBlendFuncSeparate", Separate)(0x8001, 0x8002, 1, 0);
        gl!(c"glBlendColor", ColorFn)(0.125, 0.625, 0.375, 0.875);
        draw(6);
        current(|c| {
            let packet = &c.inputs.pending[0];
            assert_eq!(packet.state.program.output_mask(), 255);
            assert_eq!(packet.raster.written(), 255);
            for (i, blend) in packet.blends().iter().enumerate() {
                let BlendMode::Arithmetic(eq) = blend else {
                    panic!("slot {i}")
                };
                assert_eq!(eq.constant, [0.125, 0.625, 0.375, 0.875].map(f32::to_bits));
                assert_eq!(packet.state.program.blend_return(i) == 0, i == 7);
            }
            Ok(())
        });
        if es {
            continue;
        }
        routes(&[COLOR0]);
        gl!(c"glBlendFuncSeparate", Separate)(SRC1, 0x88fa, 0x8589, 0x88fb);
        for (i, name) in ["dual", "bound"].into_iter().enumerate() {
            let primary = gl!(
                c"glBindFragDataLocation",
                unsafe extern "C" fn(u32, u32, *const c_char)
            );
            let secondary = gl!(
                c"glBindFragDataLocationIndexed",
                unsafe extern "C" fn(u32, u32, u32, *const c_char)
            );
            let p = link_with_bindings(stages(APP, false, name), |p| {
                if name == "bound" {
                    // SAFETY: both output names are static terminated strings.
                    unsafe {
                        primary(p, 0, c"primary".as_ptr());
                        secondary(p, 0, 1, c"secondary".as_ptr())
                    }
                }
            });
            gl!(c"glUseProgram", Cap)(p);
            draw(6);
            current(|c| {
                let packet = &c.inputs.pending[i + 1];
                assert!(packet.blend0().uses_src1());
                assert!(packet.state.program.dual_source());
                assert_eq!(packet.raster.written(), 1);
                assert_eq!(packet.state.program.blend_return(0), 0);
                assert_eq!(
                    packet.state.program.indexed_targets().collect::<Vec<_>>(),
                    [(0, 0, "primary"), (0, 1, "secondary")]
                );
                Ok(())
            });
        }
    }
}

#[test]
fn all_logic_ops_override_blending_without_altering_blend_state() {
    let scene = targets8(false);
    let op = gl!(c"glLogicOp", Cap);
    assert_eq!((query(LOGIC), query(0xbf0)), (0, 0x1503));
    gl!(c"glEnable", Cap)(BLEND);
    gl!(c"glBlendFunc", Bind)(1, 1);
    gl!(c"glEnable", Cap)(LOGIC);
    gl!(c"glColorMaski", Mask)(0, 1, 0, 1, 0);
    for index in 0..16 {
        op(0x1500 + index);
        scene.paint("diagonal", 3);
        assert_eq!((query(LOGIC), query(0xbf0)), (1, 0x1500 + index));
    }
    op(0x1510);
    expect(INVALID_ENUM);
    assert_eq!(query(0xbf0), 0x150f);
    gl!(c"glDisable", Cap)(LOGIC);
    scene.paint("diagonal", 3);
    assert_eq!(active(16), BlendMode::Additive);
    current(|c| {
        for (i, p) in c.inputs.pending[..16].iter().enumerate() {
            let expected = if i == 3 {
                BlendMode::Replace
            } else {
                BlendMode::Logic(LogicOp::ALL[i])
            };
            assert_eq!(p.blend0(), expected);
            assert_eq!(p.raster.resolve(SIDE as u32, false, true)?.blend, expected);
            assert_eq!(p.raster.masks(), [5, 0, 0, 0, 0, 0, 0, 0]);
        }
        Ok(())
    });
}
#[test]
fn separate_equations_and_constant_bits_are_frozen_at_draw_time() {
    for es in [true, false] {
        let scene = targets8(es);
        let constant = gl!(c"glBlendColor", ColorFn);
        let functions = gl!(c"glBlendFuncSeparate", Separate);
        let eq = gl!(c"glBlendEquationSeparate", Bind);
        assert_eq!(get_color(), [0.; 4]);
        constant(-2., 0.25, 0.5, 2.);
        assert_eq!(get_color(), [-2., 0.25, 0.5, 2.]);
        gl!(c"glEnable", Cap)(BLEND);
        functions(0x8001, 0x8002, 0x8003, 0x8004);
        eq(0x800a, 0x800b);
        scene.paint("diagonal", 3);
        functions(1, 0, 1, 0xffff);
        expect(INVALID_ENUM);
        eq(0x8006, 0);
        expect(INVALID_ENUM);
        assert_eq!((query(0x8009), query(0x883d)), (0x800a, 0x800b));
        assert_eq!((query(0x80c9), query(0x80ca)), (0x8001, 0x8004));
        constant(1., 1., 1., 1.);
        eq(0x8007, 0x8008);
        scene.paint("diagonal", 3);
        assert_eq!(
            active(0),
            BlendMode::Arithmetic(Arithmetic {
                rgb: Channel {
                    src: Factor::ConstantColor,
                    dst: Factor::OneMinusConstantColor,
                    equation: Equation::Subtract
                },
                alpha: Channel {
                    src: Factor::ConstantAlpha,
                    dst: Factor::OneMinusConstantAlpha,
                    equation: Equation::ReverseSubtract
                },
                constant: [0., 0.25, 0.5, 1.].map(f32::to_bits),
            })
        );
        let BlendMode::Arithmetic(second) = active(1) else {
            panic!()
        };
        assert_eq!(
            (second.rgb.equation, second.alpha.equation),
            (Equation::Min, Equation::Max)
        );
        assert_eq!(second.constant, [1f32.to_bits(); 4]);
        if es {
            gl!(c"glLogicOp", Cap)(0x1500);
            expect(INVALID_ENUM);
            gl!(c"glEnable", Cap)(LOGIC);
            expect(INVALID_ENUM);
            functions(SRC1, 0, 1, 0);
            expect(0);
            assert_eq!(query(0x88fc), 1);
            gl!(c"glBlendEquationSeparatei", extern "C" fn(u32, u32, u32))(7, 0x800b, 0x8006);
            let get = gl!(c"glGetIntegeri_v", unsafe extern "C" fn(u32, u32, *mut i32));
            let mut value = [-1; 2];
            // SAFETY: the equation query returns one GLenum.
            unsafe { get(0x8009, 7, value.as_mut_ptr()) }
            assert_eq!(value, [0x800b, -1]);
            assert_eq!(query(0x8009), 0x8007);
        }
    }
}

#[test]
fn a_shader_blends_half_floats_without_limits_beside_other_targets() {
    const APP: &str = include_str!("../../../../../egl/tests/blend.c");
    let _scene = Scene::open(false);
    let [fbo] = names::<1>(gl!(c"glGenFramebuffers", Generate));
    gl!(c"glBindFramebuffer", Bind)(FBO, fbo);
    let images = names::<3>(gl!(c"glGenRenderbuffers", Generate));
    let formats = [RGBA8, 0x881a, 0x822f]; // the last two are RGBA16F and RG16F
    for (i, (name, format)) in images.into_iter().zip(formats).enumerate() {
        gl!(c"glBindRenderbuffer", Bind)(RBO, name);
        let storage = gl!(c"glRenderbufferStorage", extern "C" fn(u32, u32, i32, i32));
        storage(RBO, format, SIDE, SIDE);
        gl!(
            c"glFramebufferRenderbuffer",
            extern "C" fn(u32, u32, u32, u32)
        )(FBO, ALL[i], RBO, name);
    }
    // The bytes come last.
    routes(&[ALL[1], ALL[2], ALL[0]]);
    gl!(c"glUseProgram", Cap)(link_program(stages(APP, false, "fragment")));
    draw(6);
    gl!(c"glEnable", Cap)(BLEND);
    gl!(c"glBlendFuncSeparate", Separate)(0x8001, 1, 0x304, 0x305);
    gl!(c"glBlendColor", ColorFn)(2., -1., 0.5, 4.);
    gl!(c"glColorMask", extern "C" fn(u8, u8, u8, u8))(1, 1, 0, 1);
    draw(6);
    let clear = gl!(
        c"glClearBufferfv",
        unsafe extern "C" fn(u32, i32, *const f32)
    );
    for index in [1, 0] {
        // SAFETY: a color has four components.
        unsafe { clear(0x1800, index, [1f32; 4].as_ptr()) }
    }
    expect(0);
    current(|c| {
        let [plain, blended] = &c.inputs.pending[..] else {
            panic!("two draws")
        };
        assert_eq!(plain.blends()[..3], [BlendMode::Replace; 3]);
        assert_eq!(plain.raster.masks()[..3], [15; 3]);
        let rgb = Channel {
            src: Factor::ConstantColor,
            dst: Factor::One,
            equation: Equation::Add,
        };
        let alpha = Channel {
            src: Factor::DstAlpha,
            dst: Factor::OneMinusDstAlpha,
            equation: Equation::Add,
        };
        let mode = |alpha, constant: [f32; 4]| {
            let constant = constant.map(f32::to_bits);
            BlendMode::Arithmetic(Arithmetic {
                rgb,
                alpha,
                constant,
            })
        };
        let expected = [
            mode(alpha, [2., -1., 0.5, 4.]),
            mode(Channel::REPLACE, [2., -1., 0.5, 4.]),
            mode(alpha, [1., 0., 0.5, 1.]),
        ];
        assert_eq!(blended.blends()[..3], expected);
        // Two channels are all that the second target has.
        assert_eq!(blended.raster.masks()[..3], [11, 15, 11]);
        assert!(!blended.state.program.fragment_config().fp16_blend);
        let [.., (_, pair, ..), (_, four, mask, color)] = &c.inputs.clears[..] else {
            panic!("two clears")
        };
        assert_eq!(pair.masks()[..3], [0, 15, 0]);
        assert_eq!(four.masks()[..3], [11, 0, 0]);
        let clear = four.rect_clear(SIDE as u32, false, false, *mask, *color)?;
        assert_eq!(clear.half_floats & 0b111, 0b011);
        Ok(())
    });
}

#[test]
fn dual_source_validates_draw_buffers_before_touching_indices_or_capturing_geometry() {
    let _scene = targets8(false);
    assert_eq!(query(0x88fc), 1);
    let program=link_program([
        "layout(location=0) in vec2 p;void main(){gl_Position=vec4(p,0.0,1.0);}",
        "layout(location=0,index=0) out vec4 a;layout(location=0,index=1) out vec4 b;void main(){a=vec4(0.0,1.0,0.25,0.5);b=vec4(1.0,0.0,0.75,0.25);}"
    ].map(|src|[CString::new("#version 330 core\n").unwrap(),CString::new(src).unwrap()]));
    gl!(c"glUseProgram", Cap)(program);
    gl!(c"glBlendFuncSeparate", Separate)(SRC1, 0x88fa, 0x8589, 0x88fb);
    gl!(c"glEnable", Cap)(BLEND);
    routes(&ALL);
    let arrays = gl!(c"glDrawArrays", unsafe extern "C" fn(u32, i32, i32));
    // SAFETY: the VAO covers at least one triangle.
    unsafe { arrays(TRIANGLES, 0, 3) }
    expect(INVALID_OPERATION);
    assert!(!pending());
    routes(&[ALL[7]]);
    draw(3);
    assert!(active(0).uses_src1());
    assert_eq!(query(0x80c9), SRC1);
    assert_eq!(query(0x80cb), 0x8589);
    current(|c| {
        let program = &c.inputs.pending[0].state.program;
        assert!(program.dual_source());
        assert_eq!(program.output_mask(), 1);
        assert_eq!(program.blend_return(0), 0);
        Ok(())
    });
}
