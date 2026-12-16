use super::*;
use g31_abi::{DESKTOP_COMPAT, GlApi, Handle};
use std::{
    cell::{Cell, RefCell},
    ptr::null_mut,
};

thread_local! {
    static NEXT:Cell<Handle>=const{Cell::new(null_mut())};
    static APPLIED:RefCell<Vec<i32>>=const{RefCell::new(Vec::new())};
}

fn api() -> &'static GlApi {
    // SAFETY: resident core table.
    unsafe { &*dispatch::table() }
}

struct Pair(Handle, Handle);
impl Pair {
    fn new() -> Self {
        APPLIED.with_borrow_mut(Vec::clear);
        // SAFETY: the first handle is retained until both contexts are released.
        unsafe {
            let a = (api().create)(DESKTOP_COMPAT, null_mut());
            let b = (api().create)(DESKTOP_COMPAT, a);
            assert!(!a.is_null() && !b.is_null() && (api().bind)(a));
            Self(a, b)
        }
    }
}
impl Drop for Pair {
    fn drop(&mut self) {
        NEXT.set(null_mut());
        // SAFETY: both handles are still live. Release TLS first.
        unsafe {
            (api().bind)(null_mut());
            (api().destroy)(self.0);
            (api().destroy)(self.1);
        }
    }
}
fn image(x: i32) {
    copy(
        Request {
            target: 0xde1,
            level: 0,
            internal: 0x8058,
            rect: [x, 1, 2, 2],
            dst: [0; 2],
            border: 0,
            sub: false,
        },
        apply,
    );
}
extern "C" fn apply(request: Request) {
    // Re-enter the original context to record a callback error, then
    // optionally switch the vendor binding before returning to the list.
    APPLIED.with_borrow_mut(|v| v.push(request.rect[0]));
    (api().record_error)(INVALID_OPERATION);
    let next = NEXT.replace(null_mut());
    if !next.is_null() {
        // SAFETY: supplied by the live Pair on this same thread.
        unsafe {
            (api().bind)(next);
        }
    }
}
fn error() -> u32 {
    // SAFETY: read-only error function with the named GL signature.
    unsafe {
        let p = (api().get_proc)(c"glGetError".as_ptr());
        std::mem::transmute::<*const c_void, extern "C" fn() -> u32>(p)()
    }
}
fn start(name: u32, mode: u32) {
    current(|c| c.legacy.start_list(&c.objects, name, mode))
}
fn finish() {
    current(|c| c.legacy.finish_list(&c.objects))
}

#[test]
fn callback_does_not_steal_an_earlier_error_and_cannot_redirect_the_rest_of_a_list() {
    let pair = Pair::new();
    start(4, COMPILE);
    emit(Op::Call(0));
    image(7);
    image(8);
    finish();
    start(5, COMPILE);
    call(4, apply);
    emit(Op::Base(19));
    image(9);
    finish();
    assert_eq!(error(), 0);
    NEXT.set(pair.1);
    call(5, apply);
    assert_eq!(APPLIED.take(), [7]);
    assert_eq!(error(), 0);
    assert_eq!(current(|c| Ok(c.legacy.base)), 0);
    // SAFETY: the retained original session can be claimed again.
    unsafe {
        assert!((api().bind)(pair.0));
    }
    assert_eq!(error(), INVALID_VALUE);
    assert_eq!(error(), 0);
    assert_eq!(current(|c| Ok(c.legacy.base)), 0);
    call(5, apply);
    assert_eq!(error(), INVALID_VALUE);
    assert_eq!(APPLIED.take(), [7, 8, 9]);
    assert_eq!(current(|c| Ok(c.legacy.base)), 19);
}

#[test]
fn argument_errors_belong_to_each_execution_without_acquiring_a_surface() {
    let _pair = Pair::new();
    for mode in [COMPILE, COMPILE_AND_EXECUTE] {
        start(12, mode);
        copy(
            Request {
                target: 0xde1,
                level: 0,
                internal: 0x8058,
                rect: [0, 0, -1, 1],
                dst: [0; 2],
                border: 0,
                sub: false,
            },
            apply,
        );
        finish();
        assert_eq!(error(), if mode == COMPILE { 0 } else { INVALID_VALUE });
        for _ in 0..2 {
            call(12, apply);
            assert_eq!(error(), INVALID_VALUE);
        }
        assert!(APPLIED.take().is_empty());
    }
}

#[test]
fn nested_lists_resolve_the_current_body_and_never_capture_a_provider() {
    let pair = Pair::new();
    start(3, COMPILE);
    image(11);
    finish();
    let mut offsets = [3u32, 3];
    start(7, COMPILE);
    // SAFETY: exactly two live uints, consumed during compilation.
    unsafe {
        calls(2, 0x1405, offsets.as_ptr().cast(), apply);
    }
    offsets.fill(0);
    finish();
    assert!(APPLIED.take().is_empty());
    // SAFETY: shared list names and independent context state.
    unsafe {
        assert!((api().bind)(pair.1));
    }
    start(3, COMPILE_AND_EXECUTE);
    image(12);
    finish();
    assert_eq!(APPLIED.take(), [12]);
    assert_eq!(error(), INVALID_OPERATION);
    extern "C" fn other(req: Request) {
        APPLIED.with_borrow_mut(|v| v.push(-req.rect[0]));
    }
    call(7, other);
    assert_eq!(APPLIED.take(), [-12, -12]);
    assert_eq!(error(), 0);
}
