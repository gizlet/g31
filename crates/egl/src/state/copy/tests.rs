//! Real EGL symbol routing and TLS ownership, with inert pbuffer handles.
use super::*;
use g31_abi::{Api, FrameApi, GL_COPY_TEX, GlApi, blit::Target};
use std::sync::OnceLock;
mod lists;
mod ownership;

#[derive(Debug, PartialEq)]
enum Step {
    Drain,
    Flush,
    Copy(Request, Option<(usize, [u32; 2], u32, u32, bool)>),
}
use Step::*;

#[derive(Default)]
struct Trace {
    steps: Vec<Step>,
    pending: bool,
    read_fbo: bool,
    flush_failure: i32,
    error: u32,
    read_locked: bool,
    context_free: bool,
    tls_free: bool,
    rebind: Option<P>,
    restore: Option<P>,
    old_calls: u32,
}

thread_local! {
    pub(super) static PROVIDER:Cell<Option<&'static Api>>=const {Cell::new(None)};
    static LOG:RefCell<Trace>=RefCell::default();
}

fn core() -> &'static Api {
    // SAFETY: the linked core owns this permanent test table.
    unsafe { g31_abi::resolve(g31_core::g31_get_api_v1, CAP) }.unwrap()
}

fn real() -> &'static GlApi {
    // SAFETY: the negotiated core contains the GL API.
    unsafe { &*(core().gl)() }
}

extern "C" fn pending() -> bool {
    LOG.with_borrow(|t| t.pending)
}
extern "C" fn drain() -> u32 {
    LOG.with_borrow_mut(|t| t.steps.push(Drain));
    0
}
extern "C" fn bound(read: bool) -> bool {
    LOG.with_borrow(|t| if read { t.read_fbo } else { !t.read_fbo })
}
extern "C" fn flush() -> i32 {
    LOG.with_borrow_mut(|t| {
        if !t.pending {
            return 0;
        }
        t.steps.push(Flush);
        if let Some(next) = t.rebind.take() {
            // SAFETY: the test keeps both core sessions alive.
            unsafe {
                (table().bind)(next);
                if let Some(original) = t.restore.take() {
                    (table().bind)(original);
                }
            }
        }
        let rc = std::mem::take(&mut t.flush_failure);
        t.pending = rc != 0;
        rc
    })
}
unsafe extern "C" fn flush_default(_: P, _: P, _: u32, _: u32, _: u32, _: u32) -> i32 {
    flush()
}

unsafe extern "C" fn copy_tex(request: Request, source: *const Target) -> u32 {
    // SAFETY: the EGL wrapper retains the read image for this call.
    let src = unsafe { source.as_ref() }.map(|s| {
        (
            s.storage.addr(),
            s.size,
            s.stride,
            s.format,
            s.depth.is_null(),
        )
    });
    LOG.with_borrow_mut(|t| {
        t.steps.push(Copy(request, src));
        t.tls_free = CURRENT.with(|tls| tls.try_borrow_mut().is_ok());
        CURRENT.with_borrow(|slot| {
            if let Some(owner) = slot {
                t.context_free = owner.context.try_lock().is_ok();
                t.read_locked = owner.read.as_ref().is_some_and(|s| s.try_lock().is_err());
            }
        });
        t.error
    })
}

extern "C" fn frame() -> *const FrameApi {
    static FRAME: OnceLock<FrameCopy> = OnceLock::new();
    &FRAME
        .get_or_init(|| FrameCopy {
            // SAFETY: the linked table pins its framebuffer prefix.
            base: FrameApi {
                bound,
                flush,
                ..*unsafe { &*(real().framebuffer)() }
            },
            copy_tex,
        })
        .base
}
fn table() -> &'static GlApi {
    static TABLE: OnceLock<GlApi> = OnceLock::new();
    TABLE.get_or_init(|| GlApi {
        pending,
        flush: flush_default,
        finish_compute: drain,
        framebuffer: frame,
        ..*real()
    })
}
extern "C" fn gl_table() -> *const GlApi {
    table()
}
extern "C" fn short_gl() -> *const GlApi {
    LOG.with_borrow_mut(|t| t.old_calls += 1);
    null()
}
fn provider(copy: bool) -> &'static Api {
    unsafe extern "C" fn create(handle: P, _: u32) -> P {
        handle
    }
    unsafe extern "C" fn release(_: P) {}
    static FULL: OnceLock<Api> = OnceLock::new();
    static OLD: OnceLock<Api> = OnceLock::new();
    let slot = if copy { &FULL } else { &OLD };
    slot.get_or_init(|| {
        let mut api = Api {
            create,
            close: release,
            destroy: release,
            gl: gl_table,
            ..*core()
        };
        // This provider stops exactly after the FrameCopy prefix.
        api.header.features &= !g31_abi::GL_COPY_LIST;
        if copy {
            api.header.features |= GL_COPY_TEX;
        } else {
            api.header.features &= !GL_COPY_TEX;
            api.gl = short_gl;
        }
        api
    })
}

fn surface(key: usize, opaque: bool) -> Arc<Mutex<Surface>> {
    let render = Arc::new(Render {
        api: provider(true),
        handle: std::ptr::without_provenance_mut(key),
    });
    let mut s = Surface::pbuffer(render, [key as u32, 7], opaque).unwrap();
    s.depth_stencil = opaque;
    Arc::new(Mutex::new(s))
}
struct Owner(Arc<Mutex<Context>>);
impl Owner {
    fn new(read: bool) -> Self {
        Self::open(read, 0x30a0, provider(true), table())
    }
    fn open(read: bool, client: u32, provider: &'static Api, table: &'static GlApi) -> Self {
        LOG.with_borrow_mut(|t| *t = Trace::default());
        PROVIDER.set(Some(provider));
        // SAFETY: this test owns the context through unbind.
        let handle = unsafe { (table.create)(client, null_mut()) };
        assert!(!handle.is_null() && unsafe { (table.bind)(handle) });
        let context = Arc::new(Mutex::new(Context {
            client: if client == g31_abi::DESKTOP_COMPAT {
                0x30a2
            } else {
                client
            },
            shader: Some(Shader { table, handle }),
            ..Default::default()
        }));
        CURRENT.with_borrow_mut(|slot| {
            assert!(slot.is_none());
            *slot = Some(Current {
                context: context.clone(),
                display: 0,
                read: read.then(|| surface(17, true)),
                draw: Some(surface(11, false)),
            });
        });
        Self(context)
    }
}
impl Drop for Owner {
    fn drop(&mut self) {
        unbind();
        PROVIDER.set(None);
    }
}
type Image = extern "C" fn(u32, i32, u32, i32, i32, i32, i32, i32);
type Sub = extern "C" fn(u32, i32, i32, i32, i32, i32, i32, i32);
fn entries() -> (Image, Sub) {
    let a = crate::gl::proc(c"glCopyTexImage2D");
    let b = crate::gl::proc(c"glCopyTexSubImage2D");
    assert!(!a.is_null() && !b.is_null());
    // SAFETY: these are the actual GL copy entry signatures.
    unsafe {
        (
            std::mem::transmute::<Proc, Image>(a),
            std::mem::transmute::<Proc, Sub>(b),
        )
    }
}
fn error() -> u32 {
    // SAFETY: this thread owns a live core context.
    unsafe {
        std::mem::transmute::<Proc, extern "C" fn() -> u32>((table().get_proc)(
            c"glGetError".as_ptr(),
        ))()
    }
}
fn steps() -> Vec<Step> {
    LOG.with_borrow_mut(|t| std::mem::take(&mut t.steps))
}

#[test]
fn copies_route_the_read_side_after_flush_without_a_pack_or_depth_target() {
    let _owner = Owner::new(true);
    let (image, sub) = entries();
    LOG.with_borrow_mut(|t| t.pending = true);
    image(0xde1, 2, 0x8058, -3, 4, 8, 6, 0);
    assert_eq!(error(), 0);
    let request = Request {
        target: 0xde1,
        level: 2,
        internal: 0x8058,
        border: 0,
        rect: [-3, 4, 8, 6],
        dst: [0, 0],
        sub: false,
        layer: 0,
    };
    assert_eq!(
        steps(),
        [
            Drain,
            Flush,
            Copy(
                request,
                Some((17, [17, 7], 128, u32::from_le_bytes(*b"XB24"), true))
            )
        ]
    );
    LOG.with_borrow_mut(|t| {
        assert!(t.read_locked && t.context_free && t.tls_free);
        t.read_fbo = true;
    });
    sub(0xde1, 2, 5, 1, -3, 4, 8, 6);
    assert_eq!(error(), 0);
    assert_eq!(
        steps(),
        [Copy(
            Request {
                internal: 0,
                dst: [5, 1],
                sub: true,
                ..request
            },
            None
        )]
    );
    LOG.with_borrow(|t| assert!(!t.read_locked && t.context_free && t.tls_free));
}

#[test]
fn malformed_or_unavailable_source_and_failed_flush_do_not_copy() {
    let owner = Owner::new(false);
    let (image, sub) = entries();
    LOG.with_borrow_mut(|t| {
        t.pending = true;
        t.flush_failure = g31_abi::NO_MEMORY;
    });
    image(0xde1, 0, 0x8058, 0, 0, 2, 1, 1);
    assert_eq!(error(), 0x501);
    sub(0xde1, 0, -1, 0, 0, 0, 1, 1);
    assert_eq!(error(), 0x501);
    assert!(steps().is_empty());
    image(0xde1, 0, 0x8058, 0, 0, 1, 1, 0);
    assert_eq!(error(), 0x505);
    assert_eq!(steps(), [Drain, Flush]);
    image(0xde1, 0, 0x8058, 0, 0, 1, 1, 0);
    assert_eq!(error(), 0x506);
    assert_eq!(steps(), [Drain, Flush]);
    LOG.with_borrow_mut(|t| {
        t.read_fbo = true;
        t.error = 0x507
    });
    sub(0xde1, 0, 0, 0, 0, 0, 1, 1);
    assert_eq!(error(), 0x507);
    assert!(lock(&owner.0).lost);
    assert_eq!(steps().len(), 1);
    image(0xde1, 0, 0x8058, 0, 0, 1, 1, 0);
    assert_eq!(error(), 0x507);
    assert!(steps().is_empty());
}

#[test]
fn old_abi_or_a_foreign_core_session_cannot_consume_a_copy() {
    let owner = Owner::new(true);
    let (image, sub) = entries();
    PROVIDER.set(Some(provider(false)));
    assert!(crate::gl::proc(c"glCopyTexImage2D").is_null());
    assert!(crate::gl::proc(c"glCopyTexSubImage2D").is_null());
    LOG.with_borrow(|t| assert_eq!(t.old_calls, 0));
    PROVIDER.set(Some(provider(true)));
    let gl = table();
    // SAFETY: keep the old and new context tokens alive until rebind.
    unsafe {
        let other = (gl.create)(0x30a2, null_mut());
        assert!(!other.is_null() && (gl.bind)(other));
        image(0xde1, 0, 0x8058, 0, 0, 1, 1, 0);
        sub(0xde1, 0, -1, 0, 0, 0, 1, 1);
        assert_eq!(error(), 0);
        assert!((gl.bind)(lock(&owner.0).shader.as_ref().unwrap().handle));
        (gl.destroy)(other);
    }
    assert!(steps().is_empty());
}

#[test]
fn failed_server_wait_blocks_the_copy_before_acquiring_a_back_buffer() {
    let owner = Owner::new(true);
    let (image, _) = entries();
    // SAFETY: the negotiated INTEROP table is resident.
    let interop = unsafe { &*(core().interop)() };
    lock(&owner.0)
        .dependencies
        .push(crate::sync::failed_dependency(interop));
    image(0xde1, 0, 0x8058, 0, 0, 1, 1, 0);
    assert_eq!(error(), 0x507);
    assert!(lock(&owner.0).lost);
    assert!(steps().is_empty());
}

#[test]
fn a_rebind_during_flush_cannot_redirect_the_pending_read() {
    let owner = Owner::new(true);
    let (_, sub) = entries();
    let gl = table();
    // SAFETY: both handles remain valid throughout the simulated handoff.
    unsafe {
        let other = (gl.create)(0x30a2, null_mut());
        assert!(!other.is_null());
        LOG.with_borrow_mut(|t| {
            t.rebind = Some(other);
            t.pending = true;
        });
        sub(0xde1, 0, 0, 0, 0, 0, 1, 1);
        assert!((gl.is_current)(other));
        assert_eq!(error(), 0);
        assert_eq!(steps(), [Drain, Flush]);
        assert!((gl.bind)(lock(&owner.0).shader.as_ref().unwrap().handle));
        (gl.destroy)(other);
    }
    assert_eq!(error(), 0);
}
