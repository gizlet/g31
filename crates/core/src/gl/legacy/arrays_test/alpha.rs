//! Alpha comparisons through compatibility dispatch and real replay.
use super::*;
use crate::gl::legacy::alpha::{REFERENCE, TEST};
const FUNC: u32 = 0x0bc1;
type Alpha = extern "C" fn(u32, f32);
fn get_f() -> f32 {
    current(REFERENCE)[0]
}

#[test]
fn alpha_rejects_noncompatibility_bindings_and_preserves_state_on_error() {
    for client in [0x30a0, 0x30a2] {
        let _ctx = Context::new(client);
        gl!(c"glAlphaFunc", Alpha)(0x204, 0.5);
        expect_error(INVALID_OPERATION);
        for set in [gl!(c"glEnable", State), gl!(c"glDisable", State)] {
            set(TEST);
            expect_error(INVALID_ENUM);
        }
        let get = gl!(c"glGetIntegerv", unsafe extern "C" fn(u32, *mut i32));
        for name in [TEST, FUNC, REFERENCE] {
            let mut dst = -77;
            unsafe { get(name, &mut dst) };
            expect_error(INVALID_ENUM);
            assert_eq!(dst, -77);
        }
    }
    let _ctx = Context::new(DESKTOP_COMPAT);
    assert!(!enabled(TEST));
    assert_eq!((integer(FUNC), get_f()), (0x207, 0.));
    let set = gl!(c"glAlphaFunc", Alpha);
    set(0x201, -100.);
    assert_eq!(get_f(), 0.);
    set(0x205, 1.1);
    assert_eq!(integer(REFERENCE), i32::MAX);
    set(0x204, 0.5);
    assert_eq!(integer(REFERENCE), 1 << 30);
    let mut r = -1.;
    let get_double = gl!(c"glGetDoublev", unsafe extern "C" fn(u32, *mut f64));
    unsafe { get_double(REFERENCE, &mut r) };
    assert_eq!(r, 0.5);
    let mut yes = 0;
    set(0x204, f32::from_bits(1));
    let get_bool = gl!(c"glGetBooleanv", unsafe extern "C" fn(u32, *mut u8));
    unsafe { get_bool(REFERENCE, &mut yes) };
    assert_eq!(yes, 1);
    set(0x208, 1.0);
    expect_error(INVALID_ENUM);
    assert_eq!((integer(FUNC), get_f().to_bits()), (0x204, 1));
    gl!(c"glBegin", State)(4);
    set(0x201, 0.);
    gl!(c"glEnd", extern "C" fn())();
    expect_error(INVALID_OPERATION);
    assert_eq!((integer(FUNC), get_f().to_bits()), (0x204, 1));
    set(0x202, f32::NAN);
    assert!(get_f().is_nan());
}

#[test]
fn alpha_variant_preserves_the_installed_transform_feedback_program() {
    let _ctx = Context::new(DESKTOP_COMPAT);
    install_ftransform();
    let id = integer(0x8b8d) as u32;
    let request = gl!(
        c"glTransformFeedbackVaryings",
        unsafe extern "C" fn(u32, i32, *const *const c_char, u32)
    );
    // SAFETY: one valid name in an array of one for this call.
    unsafe { request(id, 1, &c"gl_Position".as_ptr(), 0x8c8c) };
    gl!(c"glLinkProgram", State)(id);
    let snapshot = || dispatch::current(|c| c.record().map(Some)).unwrap();
    let original = snapshot();
    gl!(c"glEnable", State)(TEST);
    gl!(c"glAlphaFunc", Alpha)(0x202, 0.75);
    let tested = snapshot();
    let first = original.program.feedback().unwrap();
    let second = tested.program.feedback().unwrap();
    assert_eq!(first.code(), second.code());
    assert_eq!(
        first.push(&original.values).unwrap(),
        second.push(&tested.values).unwrap()
    );
    assert!(tested.program.may_discard());
    expect_error(0);
}

#[test]
fn alpha_shader_variants_update_only_the_hidden_word() {
    let _ctx = Context::new(DESKTOP_COMPAT);
    install_ftransform();
    let snapshot = || dispatch::current(|c| c.record().map(Some)).unwrap();
    let off = snapshot();
    gl!(c"glEnable", State)(TEST);
    let op = gl!(c"glAlphaFunc", Alpha);
    op(0x204, 0.1);
    let first = snapshot();
    op(0x204, 0.2);
    let second = snapshot();
    assert!(std::sync::Arc::ptr_eq(&first.program, &second.program));
    assert!(first.program.may_discard());
    assert_eq!(first.program.uniforms(), off.program.uniforms());
    assert_eq!(first.values.len(), off.values.len() + 1);
    assert_eq!(&first.values[..off.values.len()], &off.values);
    assert_eq!(first.values.last(), Some(&0.1));
    assert_eq!(second.values.last(), Some(&0.2));
    gl!(c"glDisable", State)(TEST);
    assert!(std::sync::Arc::ptr_eq(&off.program, &snapshot().program));
    expect_error(0);
}
