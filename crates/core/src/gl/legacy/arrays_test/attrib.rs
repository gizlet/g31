use super::*;
use crate::gl::legacy::alpha::TEST;

const CURRENT: u32 = 1;
const ENABLE: u32 = 0x2000;
const DEPTH: u32 = 0x0bb0;
type Pop = extern "C" fn();
type Four = extern "C" fn(f32, f32, f32, f32);
type Alpha = extern "C" fn(u32, f32);
#[test]
fn server_stack_is_bounded_context_local_and_never_records_client_pointers() {
    for client in [0x30a0, 0x30a2] {
        let _ctx = Context::new(client);
        gl!(c"glPushAttrib", State)(0);
        expect_error(INVALID_OPERATION);
        gl!(c"glPopAttrib", Pop)();
        expect_error(INVALID_OPERATION);
    }
    let _ctx = Context::new(DESKTOP_COMPAT);
    let push = gl!(c"glPushAttrib", State);
    let pop = gl!(c"glPopAttrib", Pop);
    assert_eq!(integer(DEPTH), 0);
    let limit = integer(0x0d35);
    assert_eq!(limit, 16);
    for _ in 0..limit {
        push(0);
    }
    push(ENABLE);
    expect_error(0x503);
    assert_eq!(integer(DEPTH), limit);
    for _ in 0..limit {
        pop();
    }
    pop();
    expect_error(0x504);
    push(ENABLE | 0x8000);
    expect_error(INVALID_OPERATION);
    gl!(c"glBegin", State)(TRIANGLES);
    push(CURRENT);
    gl!(c"glEnd", Pop)();
    expect_error(INVALID_OPERATION);
    assert_eq!(integer(DEPTH), 0);
}

#[test]
fn grouped_current_values_and_enables_restore_without_resetting_parameters() {
    let _ctx = Context::new(DESKTOP_COMPAT);
    let push = gl!(c"glPushAttrib", State);
    let pop = gl!(c"glPopAttrib", Pop);
    let on = gl!(c"glEnable", State);
    let off = gl!(c"glDisable", State);
    let active = gl!(c"glActiveTexture", State);
    let alpha = gl!(c"glAlphaFunc", Alpha);
    let color = gl!(c"glColor4f", Four);
    let coord = gl!(c"glMultiTexCoord2f", extern "C" fn(u32, f32, f32));
    let attr = gl!(
        c"glVertexAttribI4ui",
        extern "C" fn(u32, u32, u32, u32, u32)
    );
    let get = gl!(
        c"glGetVertexAttribIuiv",
        unsafe extern "C" fn(u32, u32, *mut u32)
    );
    let tex = 0xde1;
    let flags = [
        TEST, tex, 0x8037, 0x8642, 0x3005, 0x0be2, 0xb44, 0xb71, 0xb90, 0xc11, 0x809e,
    ];
    color(1., 0., 0., 0.25);
    attr(2, u32::MAX, 0, 1, 2);
    coord(TEXTURE0 + 1, 0.5, 0.75);
    alpha(0x204, 0.5);
    for cap in flags {
        on(cap);
    }
    push(ENABLE | CURRENT);
    for cap in flags {
        off(cap);
    }
    active(TEXTURE0 + 1);
    on(tex);
    coord(TEXTURE0 + 1, 0., 0.);
    attr(2, 0, 0, 0, 0);
    color(0., 1., 0., 1.);
    alpha(0x203, 0.75);
    gl!(c"glEnableClientState", State)(VERTEX);
    push(CURRENT);
    color(0., 0., 1., 1.);
    pop();
    assert_eq!(current(0xb00), [0., 1., 0., 1.]);
    pop();
    assert_eq!(current(0xb00), [1., 0., 0., 0.25]);
    assert_eq!(current(0xb03), [0.5, 0.75, 0., 1.]);
    assert!(!enabled(tex));
    assert_eq!(integer(0xbc1), 0x203);
    assert_eq!(current(0xbc2)[0], 0.75);
    assert!(enabled(VERTEX));
    let mut values = [0; 4];
    // SAFETY: CURRENT_VERTEX_ATTRIB writes exactly four values.
    unsafe { get(2, 0x8626, values.as_mut_ptr()) };
    assert_eq!(values, [u32::MAX, 0, 1, 2]);
    active(TEXTURE0);
    for cap in flags {
        assert!(enabled(cap), "cap {cap:x}");
    }
    expect_error(0);
}

#[test]
fn compiled_stack_transitions_run_at_call_time_including_nested_lists() {
    let _ctx = Context::new(DESKTOP_COMPAT);
    let compile = gl!(c"glNewList", Bind);
    let end = gl!(c"glEndList", Pop);
    let call = gl!(c"glCallList", State);
    let on = gl!(c"glEnable", State);
    compile(1, 0x1300);
    gl!(c"glPushAttrib", State)(ENABLE);
    on(TEST);
    on(0xb71);
    end();
    compile(2, 0x1300);
    call(1);
    gl!(c"glPopAttrib", Pop)();
    end();
    assert_eq!(integer(DEPTH), 0);
    assert!(!enabled(0xb71));
    assert!(!enabled(TEST));
    call(2);
    assert_eq!(integer(DEPTH), 0);
    assert!(!enabled(TEST));
    assert!(!enabled(0xb71));
    on(TEST);
    call(1);
    assert!(enabled(0xb71));
    assert_eq!(integer(DEPTH), 1);
    gl!(c"glPopAttrib", Pop)();
    assert!(enabled(TEST));
    assert!(!enabled(0xb71));
    expect_error(0);
}

#[test]
fn floating_current_values_in_lists_capture_bytes_then_restore_for_the_caller() {
    let _ctx = Context::new(DESKTOP_COMPAT);
    let scalar = gl!(c"glVertexAttrib3f", extern "C" fn(u32, f32, f32, f32));
    let vector = gl!(c"glVertexAttrib4fv", unsafe extern "C" fn(u32, *const f32));
    let get = gl!(
        c"glGetVertexAttribfv",
        unsafe extern "C" fn(u32, u32, *mut f32)
    );
    let value = || {
        let mut out = [-1.; 4];
        // SAFETY: CURRENT_VERTEX_ATTRIB returns four components.
        unsafe { get(2, 0x8626, out.as_mut_ptr()) };
        out
    };
    let mut data = [0.5, 0.25, -2., -1.];
    scalar(2, 0., 1., 1.);
    gl!(c"glNewList", Bind)(1, 0x1300);
    gl!(c"glPushAttrib", State)(CURRENT);
    // SAFETY: this array remains valid through the setter.
    unsafe { vector(2, data.as_ptr()) };
    gl!(c"glEndList", Pop)();
    assert_eq!(value(), [0., 1., 1., 1.]);
    data.fill(-8.);
    scalar(2, -3., 4., 5.);
    gl!(c"glCallList", State)(1);
    assert_eq!(value(), [0.5, 0.25, -2., -1.]);
    gl!(c"glPopAttrib", Pop)();
    assert_eq!(value(), [-3., 4., 5., 1.]);
    expect_error(0);
}

#[test]
fn all_generic_float_widths_compile_execute_and_fail_before_mutating_prior_values() {
    type Set = unsafe extern "C" fn(u32, *const f32);
    for client in [0x30a0, 0x30a2, DESKTOP_COMPAT] {
        let _ctx = Context::new(client);
        let source = [-1., 0.25, 2., -0.5];
        let get = gl!(
            c"glGetVertexAttribfv",
            unsafe extern "C" fn(u32, u32, *mut f32)
        );
        let check = || {
            for width in 1..=4 {
                let mut expected = [0., 0., 0., 1.];
                expected[..width].copy_from_slice(&source[..width]);
                let mut read = [-5.; 5];
                for index in [width, 4 + width] {
                    // SAFETY: four writable floats plus an untouched guard.
                    unsafe { get(index as u32, 0x8626, read.as_mut_ptr()) };
                    assert_eq!(&read[..4], &expected);
                    assert_eq!(read[4], -5.);
                }
            }
            expect_error(0);
        };
        if client == DESKTOP_COMPAT {
            gl!(c"glNewList", Bind)(1, 0x1301);
        }
        gl!(c"glVertexAttrib1f", extern "C" fn(u32, f32))(1, source[0]);
        gl!(c"glVertexAttrib2f", extern "C" fn(u32, f32, f32))(2, source[0], source[1]);
        gl!(c"glVertexAttrib3f", extern "C" fn(u32, f32, f32, f32))(
            3, source[0], source[1], source[2],
        );
        let four = gl!(c"glVertexAttrib4f", extern "C" fn(u32, f32, f32, f32, f32));
        four(4, source[0], source[1], source[2], source[3]);
        let vectors = [
            gl!(c"glVertexAttrib1fv", Set),
            gl!(c"glVertexAttrib2fv", Set),
            gl!(c"glVertexAttrib3fv", Set),
            gl!(c"glVertexAttrib4fv", Set),
        ];
        for (i, set) in vectors.iter().enumerate() {
            // SAFETY: all four floats remain live through the call.
            unsafe { set(i as u32 + 5, source.as_ptr()) };
        }
        if client == DESKTOP_COMPAT {
            gl!(c"glEndList", Pop)();
            check();
            for i in 1..=8 {
                four(i, -4., -4., -4., -4.);
            }
            gl!(c"glCallList", State)(1);
        }
        check();
        for set in vectors {
            // SAFETY: invalid index and null are rejected before the read.
            unsafe { set(u32::MAX, source.as_ptr()) };
            expect_error(INVALID_VALUE);
            unsafe { set(2, ptr::null()) };
            expect_error(INVALID_VALUE);
        }
        four(u32::MAX, 0., 0., 0., 0.);
        expect_error(INVALID_VALUE);
        check();
        if client == DESKTOP_COMPAT {
            let begin = gl!(c"glBegin", State);
            let end = gl!(c"glEnd", Pop);
            begin(TRIANGLES);
            four(1, -1., 0., 0., 1.);
            end();
            expect_error(0);
            begin(TRIANGLES);
            four(0, 1., 1., 1., 1.);
            end();
            expect_error(INVALID_OPERATION);
            check();
        }
    }
}
