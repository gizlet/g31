//! Exercise the public ES commands with no DRM file. A blend barrier seals
//! the already recorded work, including clear packets and multisample data.
use super::*;
use g31_linux::Advanced;

const MODES: [u32; 15] = [
    0x9294, 0x9295, 0x9296, 0x9297, 0x9298, 0x9299, 0x929a, 0x929b, 0x929c, 0x929e, 0x92a0, 0x92ad,
    0x92ae, 0x92af, 0x92b0,
];
const RGB: u32 = 0x8009;
const ALPHA: u32 = 0x883d;
const ADD: u32 = 0x8006;
fn equation(mode: u32) {
    gl!(c"glBlendEquation", Cap)(mode)
}
fn enable() {
    gl!(c"glEnable", Cap)(BLEND)
}
fn barrier() {
    gl!(c"glBlendBarrier", extern "C" fn())()
}
fn use_shader(declaration: &str) -> u32 {
    let header = CString::new("#version 320 es\nprecision highp float;\n").unwrap();
    let fs = format!(
        "{declaration}\nlayout(location=0) out vec4 color;uniform vec4 src;void main(){{color=src;}}"
    );
    let p = link_program([
        [
            header.clone(),
            CString::new(
                "layout(location=0) in vec2 pos;void main(){gl_Position=vec4(pos,0.0,1.0);}",
            )
            .unwrap(),
        ],
        [header, CString::new(fs).unwrap()],
    ]);
    gl!(c"glUseProgram", Cap)(p);
    expect(0);
    p
}
fn indexed(name: u32, slot: u32) -> u32 {
    let get = gl!(c"glGetIntegeri_v", unsafe extern "C" fn(u32, u32, *mut i32));
    let mut words = [-7; 2];
    // SAFETY: all queries below have a single GLint result.
    unsafe { get(name, slot, words.as_mut_ptr()) }
    expect(0);
    assert_eq!(words[1], -7);
    words[0] as u32
}
fn reject() {
    let arrays = gl!(c"glDrawArrays", unsafe extern "C" fn(u32, i32, i32));
    let count = current(|c| Ok(c.inputs.operation_count()));
    // SAFETY: geometry() installed a six-entry position VBO.
    unsafe { arrays(TRIANGLES, 0, 3) }
    expect(INVALID_OPERATION);
    assert_eq!(current(|c| Ok(c.inputs.operation_count())), count);
}

const APP: &str = include_str!("../../../../../egl/tests/advanced.c");

fn app_program(name: &str) -> (u32, i32) {
    let version = APP
        .split_once("const char *parts[] = {")
        .unwrap()
        .1
        .split_once(',')
        .unwrap()
        .0;
    let p = link_program(literal_stages(APP, version, name));
    let uniform = gl!(
        c"glGetUniformLocation",
        unsafe extern "C" fn(u32, *const c_char) -> i32
    );
    let output = gl!(
        c"glGetFragDataLocation",
        unsafe extern "C" fn(u32, *const c_char) -> i32
    );
    // SAFETY: these names appear in both compiled programs.
    unsafe {
        assert_eq!(output(p, c"color".as_ptr()), 0);
        let slot = uniform(p, c"src".as_ptr());
        assert!(slot >= 0);
        (p, slot)
    }
}
fn numbers<const N: usize>(marker: &str) -> [i32; N] {
    APP.split_once(marker)
        .unwrap()
        .1
        .split_once("};")
        .unwrap()
        .0
        .split(['{', '}', ','])
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(|v| v.parse().unwrap())
        .collect::<Vec<_>>()
        .try_into()
        .unwrap()
}

#[test]
fn staged_application_freezes_sample_coverage_and_inputs_across_each_overlap() {
    let scene = Scene::open(true);
    gl!(c"glBindFramebuffer", Bind)(FBO, scene.fb[MS]);
    let position = numbers::<12>("const GLfloat positions[][2] = {").map(|x| x as f32);
    let data = gl!(
        c"glBufferData",
        unsafe extern "C" fn(u32, isize, *const c_void, u32)
    );
    let pointer = gl!(
        c"glVertexAttribPointer",
        unsafe extern "C" fn(u32, i32, u32, u8, i32, *const c_void)
    );
    // SAFETY: replace the scene's VBO with the application positions.
    unsafe {
        data(
            ARRAY,
            size_of_val(&position) as isize,
            position.as_ptr().cast(),
            0x88e4,
        );
        pointer(0, 2, 0x1406, 0, 8, null());
    }
    gl!(c"glDisableVertexAttribArray", Cap)(1);
    let pairs = numbers::<64>("pairs[] = {").map(|i| i as f32 / 255.);
    let top = numbers::<4>("static const Color overlay = ").map(|i| i as f32 / 255.);
    let (all, slot) = app_program("fragment");
    let (single, last) = app_program("multiply");
    let emit = |index, rgba: &[f32], x, y, w, h| {
        gl!(c"glViewport", Rectangle)(x, y, w, h);
        gl!(c"glUniform4f", extern "C" fn(i32, f32, f32, f32, f32))(
            index, rgba[0], rgba[1], rgba[2], rgba[3],
        );
        draw(6);
    };
    gl!(c"glUseProgram", Cap)(all);
    for (i, pair) in pairs.as_chunks::<8>().0.iter().enumerate() {
        emit(slot, &pair[4..], 0, 2 * i as i32, 16, 2)
    }
    barrier();
    enable();
    gl!(c"glBlendFunc", Bind)(0, 0);
    gl!(c"glEnable", Cap)(SAMPLE_MASK);
    gl!(c"glSampleMaski", Bind)(0, 5);
    for (x, mode) in MODES.into_iter().enumerate() {
        gl!(c"glBlendEquationi", Bind)(0, mode);
        for (i, pair) in pairs.as_chunks::<8>().0.iter().enumerate() {
            emit(slot, &pair[..4], x as i32, 2 * i as i32, 1, 2)
        }
    }
    barrier();
    gl!(c"glDisable", Cap)(SAMPLE_MASK);
    gl!(c"glUseProgram", Cap)(single);
    equation(MODES[0]);
    for y in (1..16).step_by(2) {
        emit(last, &top, 0, y, 15, 1)
    }
    barrier();
    gl!(c"glDisable", Cap)(BLEND);
    equation(ADD);
    current(|c| {
        assert_eq!(c.inputs.pending.len(), 136);
        assert_eq!(c.inputs.barriers, [16, 256, 272]);
        for (i, p) in c.inputs.pending.iter().enumerate() {
            let row = (i % 8) * 8;
            let (expect, values, coverage) = if i < 8 {
                (BlendMode::Replace, &pairs[row + 4..row + 8], 15)
            } else if i < 128 {
                (
                    BlendMode::Advanced(Advanced::ALL[i / 8 - 1]),
                    &pairs[row..row + 4],
                    5,
                )
            } else {
                (BlendMode::Advanced(Advanced::Multiply), &top[..], 15)
            };
            assert_eq!(p.state.values, values);
            assert_eq!(p.blend0(), expect);
            assert_eq!(p.vertices.len(), 2);
            let mut native = p.raster.resolve(16, false, true)?;
            p.raster.samples.apply(&mut native, 4);
            assert_eq!(native.sample_mask, coverage);
        }
        Ok(())
    });
    expect(0);
}

#[test]
fn each_equation_is_captured_and_indexed_queries_change_both_channels() {
    let _scene = targets8(true);
    use_shader("layout(blend_support_all_equations) out;");
    enable();
    let separate = gl!(c"glBlendEquationSeparate", Bind);
    let one = gl!(c"glBlendEquationi", Bind);
    let pair = gl!(c"glBlendEquationSeparatei", extern "C" fn(u32, u32, u32));
    for (i, mode) in MODES.into_iter().enumerate() {
        equation(mode);
        expect(0);
        assert_eq!((query(RGB), query(ALPHA)), (mode, mode));
        assert_eq!((indexed(RGB, 7), indexed(ALPHA, 7)), (mode, mode));
        separate(mode, mode);
        expect(INVALID_ENUM);
        pair(7, mode, ADD);
        expect(INVALID_ENUM);
        assert_eq!(indexed(ALPHA, 7), mode);
        one(7, ADD);
        expect(0);
        assert_eq!((indexed(RGB, 7), indexed(ALPHA, 7)), (ADD, ADD));
        assert_eq!(query(RGB), mode);
        draw(3);
        barrier();
        current(|c| {
            let packet = &c.inputs.pending[i];
            assert_eq!(packet.blend0(), BlendMode::Advanced(Advanced::ALL[i]));
            assert_eq!(packet.raster.written(), 1);
            assert_eq!(c.inputs.barriers.last(), Some(&(i + 1)));
            Ok(())
        });
    }
    for invalid in [0, 0x929d, 0x929f, 0x92a1, 0x92b1] {
        equation(invalid);
        expect(INVALID_ENUM);
        assert_eq!(query(RGB), MODES[14]);
    }
    one(8, MODES[0]);
    expect(INVALID_VALUE);
    separate(0x8007, 0x8008);
    assert_eq!((query(RGB), query(ALPHA)), (0x8007, 0x8008));
}
#[test]
fn validate_selectors_and_qualifiers_before_capturing_the_draw() {
    let scene = Scene::open(true);
    gl!(c"glBindFramebuffer", Bind)(FBO, scene.fb[MS]);
    enable();
    equation(MODES[0]);
    reject();
    let program = use_shader("layout(blend_support_multiply) out;");
    draw(3);
    barrier();
    equation(MODES[1]);
    reject();
    gl!(c"glDisable", Cap)(BLEND);
    draw(3);
    enable();
    equation(MODES[0]);
    // COLOR1 is selected but unattached, not a GL_NONE selector.
    routes(&ALL[..2]);
    gl!(c"glColorMaski", extern "C" fn(u32, u8, u8, u8, u8))(1, 0, 0, 0, 0);
    assert_eq!(current(|c| Ok(c.frames.draw_slots())), 1);
    reject();
    gl!(c"glBlendEquationi", Bind)(0, ADD);
    reject();
    routes(&[COLOR0]);
    draw(3);
    gl!(c"glDeleteProgram", Cap)(program);
    equation(MODES[0]);
    draw(3);
    current(|c| {
        assert_eq!(c.inputs.pending.len(), 4);
        assert_eq!(
            c.inputs.pending[0].blend0(),
            BlendMode::Advanced(Advanced::Multiply)
        );
        assert_eq!(c.inputs.pending[1].blend0(), BlendMode::Replace);
        assert_eq!(c.inputs.pending[2].blend0(), BlendMode::Replace);
        assert_eq!(
            c.inputs.pending[3].blend0(),
            BlendMode::Advanced(Advanced::Multiply)
        );
        assert_eq!(c.inputs.barriers, [1]);
        Ok(())
    });
}
#[test]
fn barriers_survive_failed_flush_and_follow_load_clear_and_rect_clear_positions() {
    let scene = Scene::open(true);
    gl!(c"glBindFramebuffer", Bind)(FBO, scene.fb[MS]);
    barrier();
    assert!(!pending());
    assert_eq!(clear_mask(0x4500, 0xa0b0c0d0), 0);
    barrier();
    barrier();
    scene.paint("diagonal", 6);
    barrier();
    gl!(c"glEnable", Cap)(0xc11);
    gl!(c"glScissor", Rectangle)(1, 1, 3, 3);
    assert_eq!(clear_mask(0x4000, 1), 0);
    barrier();
    gl!(c"glDisable", Cap)(0xc11);
    use_shader("layout(blend_support_screen) out;");
    equation(MODES[1]);
    enable();
    draw(6);
    barrier();
    barrier();
    current(|c| {
        assert_eq!(c.inputs.operation_count(), 5);
        assert_eq!(c.inputs.barriers, [0, 2, 3, 5]);
        Ok(())
    });
    // SAFETY: the resident GL table retains its framebuffer callbacks.
    assert_eq!(
        unsafe { ((*((api().framebuffer)())).flush)() },
        g31_abi::INVALID_LAYOUT
    );
    expect(INVALID_OPERATION);
    assert_eq!(current(|c| Ok(c.inputs.barriers.clone())), [0, 2, 3, 5]);
    assert_eq!(clear_mask(0x4500, 2), 0);
    current(|c| {
        assert!(c.inputs.barriers.is_empty());
        assert_eq!(c.inputs.operation_count(), 0);
        assert_eq!(c.inputs.clear, Some([2, 0, 0, 0].into()));
        Ok(())
    });
}

#[test]
fn desktop_advanced_commands_cannot_change_an_ordinary_equation() {
    let _scene = targets8(false);
    equation(MODES[0]);
    expect(INVALID_ENUM);
    assert_eq!(query(RGB), ADD);
    barrier();
    expect(INVALID_OPERATION);
    assert!(!pending());
}
