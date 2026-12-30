//! Exercise source selection and lock lifetimes without opening X11.
use super::*;
use g31_abi::{FrameApi, GL_COPY_TEX, GlApi};
use std::{cell::Cell, sync::OnceLock};
mod lists;

thread_local! {
    static READ:Mutex<()> = const {Mutex::new(())};
    static FBO:Cell<bool>=const {Cell::new(false)};
    static LOG:RefCell<Vec<(Request,Option<usize>,bool)>>=RefCell::default();
    static OLD_CALLS:Cell<u32>=const {Cell::new(0)};
}

fn core() -> &'static Api {
    // SAFETY: the linked test core keeps the table alive.
    unsafe { g31_abi::resolve(g31_core::g31_get_api_v1, crate::REQUIRED) }.unwrap()
}
extern "C" fn bound(read: bool) -> bool {
    read == FBO.get()
}
unsafe extern "C" fn copy(request: Request, target: *const Target) -> u32 {
    // SAFETY: route retains the supplied test descriptor until return.
    let image = unsafe { target.as_ref() }.map(|s| s.storage.addr());
    LOG.with_borrow_mut(|v| v.push((request, image, READ.with(|m| m.try_lock().is_err()))));
    if request.level == 1 { 0x505 } else { 0 }
}
fn frame() -> &'static FrameCopy {
    static TABLE: OnceLock<FrameCopy> = OnceLock::new();
    TABLE.get_or_init(|| {
        // SAFETY: the negotiated core owns both prefixes.
        let base = unsafe { &*((*((core().gl)())).framebuffer)() };
        FrameCopy {
            base: FrameApi { bound, ..*base },
            copy_tex: copy,
        }
    })
}
extern "C" fn framebuffer() -> *const FrameApi {
    &frame().base
}
extern "C" fn gl() -> *const GlApi {
    static GL: OnceLock<GlApi> = OnceLock::new();
    GL.get_or_init(|| GlApi {
        framebuffer,
        // SAFETY: the linked core table has the complete GL prefix.
        ..*unsafe { &*(core().gl)() }
    })
}
extern "C" fn old() -> *const GlApi {
    OLD_CALLS.set(OLD_CALLS.get() + 1);
    null()
}

#[test]
fn optional_names_require_the_complete_prefix_and_a_current_glx_owner() {
    let mut api = Api { gl: old, ..*core() };
    api.header.features &= !(GL_COPY_TEX | g31_abi::GL_COPY_LIST);
    let names = [
        b"glCopyTexImage2D".as_slice(),
        b"glCopyTexSubImage2D".as_slice(),
    ];
    for name in names {
        assert_eq!(lookup(name, || None), Some(null()));
        assert_eq!(lookup(name, || Some(&api)), Some(null()));
    }
    for name in [b"glCallList".as_slice(), b"glCallLists".as_slice()] {
        assert_eq!(lookup(name, || None), None);
        assert_eq!(lookup(name, || Some(&api)), None);
    }
    assert_eq!(OLD_CALLS.get(), 0);
    api.header.features |= GL_COPY_TEX;
    api.gl = gl;
    for name in [b"glCallList".as_slice(), b"glCallLists".as_slice()] {
        assert_eq!(lookup(name, || Some(&api)), None);
    }
    let [a, b] = names.map(|n| lookup(n, || Some(&api)).unwrap());
    assert!(!a.is_null() && !b.is_null());
    assert!(lookup(b"glReadPixels", || panic!()).is_none());
    type Image = extern "C" fn(u32, i32, u32, i32, i32, i32, i32, i32);
    type Sub = extern "C" fn(u32, i32, i32, i32, i32, i32, i32, i32);
    // SAFETY: use the public GL signatures. A foreign EGL core session
    // cannot become a GLX owner merely because lookup succeeded.
    unsafe {
        let table = &*gl();
        let other = (table.create)(0x30a2, null_mut());
        assert!(!other.is_null() && (table.bind)(other));
        std::mem::transmute::<Proc, Image>(a)(0, 0, 0, 0, 0, 1, 1, 0);
        std::mem::transmute::<Proc, Sub>(b)(0, 0, 0, 0, 0, 0, 1, 1);
        let error = std::mem::transmute::<Proc, extern "C" fn() -> u32>((table.get_proc)(
            c"glGetError".as_ptr(),
        ));
        assert_eq!(error(), 0);
        assert!((table.unbind)(other));
        (table.destroy)(other);
    }
    LOG.with_borrow(|v| assert!(v.is_empty()));
}

#[test]
fn default_copy_pins_the_read_image_but_a_user_fbo_never_acquires_it() {
    let req = Request {
        target: 0xde1,
        level: 0,
        internal: 0x8058,
        border: 0,
        rect: [-2, 5, 4, 8],
        dst: [0, 0],
        sub: false,
        layer: 0,
    };
    let sub = Request {
        internal: 0,
        dst: [1, 7],
        sub: true,
        ..req
    };
    let mut drained = 0;
    let mut flushed = 0;
    extern "C" fn ignore(_: u32) {}
    let mut state = State {
        poll_draw: None,
        color: [0; 4],
        lost: false,
        record_error: ignore,
    };
    READ.with(|read| {
        // SAFETY: our synchronous callback observes only the opaque key.
        unsafe {
            route(
                frame(),
                req,
                || {
                    assert!(read.try_lock().is_ok());
                    state.submit(
                        SyncPoint::Flush,
                        true,
                        || {
                            drained += 1;
                            0
                        },
                        || {
                            flushed += 1;
                            Ok(())
                        },
                    )
                },
                read,
                |_| {
                    Ok(Target {
                        storage: std::ptr::without_provenance_mut(41),
                        depth: null_mut(),
                        size: [32, 16],
                        stride: 128,
                        format: u32::from_le_bytes(*b"XR24"),
                    })
                },
            )
            .unwrap();
            FBO.set(true);
            route(
                frame(),
                sub,
                || state.submit(SyncPoint::Flush, false, || panic!(), || panic!()),
                read,
                |_| panic!(),
            )
            .unwrap();
            assert_eq!(
                route(
                    frame(),
                    Request { level: 1, ..sub },
                    || true,
                    read,
                    |_| panic!()
                ),
                Err(0x505)
            );
            FBO.set(false);
            assert_eq!(
                route(frame(), req, || true, read, |_| Err(0x502)),
                Err(0x502)
            );
            assert_eq!(
                route(
                    frame(),
                    Request { border: 1, ..req },
                    || panic!(),
                    read,
                    |_| panic!()
                ),
                Err(0x501)
            );
            route(frame(), req, || false, read, |_| panic!()).unwrap();
        }
    });
    assert_eq!((drained, flushed), (1, 1));
    LOG.with_borrow(|v| {
        assert_eq!(
            v.as_slice(),
            [
                (req, Some(41), true),
                (sub, None, false),
                (Request { level: 1, ..sub }, None, false)
            ]
        )
    });
}
