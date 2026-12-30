//! Run the actual list interpreter against the GLX read-guard path.
use super::*;

thread_local! {
    static KEY: Cell<usize>=const {Cell::new(0)};
    static DRAINS:Cell<usize>=const {Cell::new(0)};
    static ERROR:Cell<u32>=const {Cell::new(0)};
}
extern "C" fn terminal(req: Request) {
    // SAFETY: the inert default descriptor is valid through the route's
    // read guard. The fixture callback only records the key and lock.
    let result = READ.with(|read| unsafe {
        route(
            frame(),
            req,
            || {
                DRAINS.set(DRAINS.get() + 1);
                true
            },
            read,
            |_| {
                Ok(Target {
                    storage: std::ptr::without_provenance_mut(KEY.get()),
                    depth: null_mut(),
                    size: [32, 16],
                    stride: 128,
                    format: u32::from_le_bytes(*b"XR24"),
                })
            },
        )
    });
    if let Err(e) = result {
        ERROR.set(e);
    }
}

#[test]
fn only_a_replayed_copy_acquires_the_current_read_drawable() {
    LOG.with_borrow_mut(Vec::clear);
    FBO.set(false);
    KEY.set(0);
    DRAINS.set(0);
    ERROR.set(0);
    // SAFETY: every PFN has the named signature. A live unshared desktop
    // session is retained through both calls and released before return.
    unsafe {
        let replay = core().frame_replay().unwrap();
        let gl = &*(core().gl)();
        let session = (gl.create)(g31_abi::DESKTOP_COMPAT, null_mut());
        assert!(!session.is_null() && (gl.bind)(session));
        let open = std::mem::transmute::<Proc, extern "C" fn(u32, u32)>((gl.get_proc)(
            c"glNewList".as_ptr(),
        ));
        let close =
            std::mem::transmute::<Proc, extern "C" fn()>((gl.get_proc)(c"glEndList".as_ptr()));
        let req = Request {
            target: 0xde1,
            level: 0,
            internal: 0x8058,
            border: 0,
            rect: [0, 0, 4, 4],
            dst: [0; 2],
            sub: false,
            layer: 0,
        };
        open(7, 0x1300);
        (replay.copy)(req, terminal);
        close();
        open(8, 0x1300);
        (replay.calls)(1, 0x1401, [7u8].as_ptr().cast(), terminal);
        close();
        assert_eq!(DRAINS.get(), 0);
        KEY.set(21);
        (replay.call)(8, terminal);
        KEY.set(23);
        (replay.call)(8, terminal);
        FBO.set(true);
        (replay.call)(8, terminal);
        assert_eq!(DRAINS.get(), 3);
        assert_eq!(ERROR.get(), 0);
        LOG.with_borrow(|v| {
            assert_eq!(
                v.as_slice(),
                [
                    (req, Some(21), true),
                    (req, Some(23), true),
                    (req, None, false)
                ]
            )
        });
        assert!((gl.unbind)(session));
        (gl.destroy)(session);
    }
}

#[test]
fn replay_symbols_wrap_both_commands_but_cannot_borrow_an_egl_owner() {
    // SAFETY: the two wrappers receive exact public signatures. No GLX
    // context or X connection exists on this thread.
    unsafe {
        let gl = &*(core().gl)();
        let owner = (gl.create)(g31_abi::DESKTOP_COMPAT, null_mut());
        assert!(!owner.is_null() && (gl.bind)(owner));
        let [one, many] = [c"glCallList", c"glCallLists"].map(|name| {
            let entry = lookup(name.to_bytes(), || Some(core())).unwrap();
            assert!(!entry.is_null());
            assert_ne!(entry, (gl.get_proc)(name.as_ptr()));
            entry
        });
        std::mem::transmute::<Proc, extern "C" fn(u32)>(one)(0);
        std::mem::transmute::<Proc, unsafe extern "C" fn(i32, u32, Proc)>(many)(-1, 0, null());
        let error = std::mem::transmute::<Proc, extern "C" fn() -> u32>((gl.get_proc)(
            c"glGetError".as_ptr(),
        ));
        assert_eq!(error(), 0);
        assert!((gl.unbind)(owner));
        (gl.destroy)(owner);
    }
}
