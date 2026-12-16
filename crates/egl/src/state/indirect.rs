//! Exercise the real EGL dispatch and context ownership checks. The
//! submission callbacks record ordering without a DRM file or GPU.
use super::*;
use crate::gl;
use g31_abi::{Api, FrameApi, GlApi};
use std::ffi::{CStr, c_char};

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
enum Step {
    Clear,
    Arrays(u32, usize),
    Elements(u32, u32, usize),
    Drain,
    Fbo,
    Color,
    Depth,
}
use Step::*;

#[derive(Default)]
struct Trace {
    bound: bool,
    pending: bool,
    failure: i32,
    steps: Vec<Step>,
}
thread_local! {
    static LOG:RefCell<Trace> = RefCell::default();
}

fn log(step: Step) {
    LOG.with_borrow_mut(|t| {
        t.steps.push(step);
        t.pending = true;
    });
}
extern "C" fn array(mode: u32, offset: Proc) {
    log(Arrays(mode, offset.addr()));
}
extern "C" fn elements(mode: u32, ty: u32, offset: Proc) {
    log(Elements(mode, ty, offset.addr()));
}
extern "C" fn clear(_: u32, _: u32) -> u32 {
    log(Clear);
    0
}
extern "C" fn pending() -> bool {
    LOG.with_borrow(|t| t.pending)
}
extern "C" fn drain() -> u32 {
    LOG.with_borrow_mut(|t| t.steps.push(Drain));
    0
}
extern "C" fn bound(_: bool) -> bool {
    LOG.with_borrow(|t| t.bound)
}
fn submit(step: Step) -> i32 {
    LOG.with_borrow_mut(|t| {
        if !t.pending {
            return 0;
        }
        t.steps.push(step);
        let rc = std::mem::take(&mut t.failure);
        t.pending = rc != 0;
        rc
    })
}
extern "C" fn flush_fbo() -> i32 {
    submit(Fbo)
}
unsafe extern "C" fn flush_color(_: P, _: P, _: u32, _: u32, _: u32, _: u32) -> i32 {
    submit(Color)
}
unsafe extern "C" fn flush_depth(_: P, _: P, _: u32, _: u32, _: u32, _: u32, _: P, _: bool) -> i32 {
    submit(Depth)
}

fn core() -> &'static Api {
    // SAFETY: the linked core owns this immutable table.
    unsafe { g31_abi::resolve(g31_core::g31_get_api_v1, CAP) }.unwrap()
}
fn real() -> &'static GlApi {
    // SAFETY: CAP includes the shared GL session API.
    unsafe { &*(core().gl)() }
}
extern "C" fn frame() -> *const FrameApi {
    static TABLE: std::sync::OnceLock<FrameApi> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| FrameApi {
        bound,
        flush: flush_fbo,
        flush_depth,
        // SAFETY: the real framebuffer table is permanently resident.
        ..*unsafe { &*(real().framebuffer)() }
    })
}
unsafe extern "C" fn lookup(name: *const c_char) -> Proc {
    // SAFETY: the wrapper passes a static NUL-terminated name.
    match unsafe { CStr::from_ptr(name) }.to_bytes() {
        b"glDrawArraysIndirect" => array as Proc,
        b"glDrawElementsIndirect" => elements as Proc,
        _ => null(),
    }
}
fn table() -> &'static GlApi {
    static GL: std::sync::OnceLock<GlApi> = std::sync::OnceLock::new();
    GL.get_or_init(|| GlApi {
        get_proc: lookup,
        pending,
        flush: flush_color,
        clear_mask: clear,
        finish_compute: drain,
        framebuffer: frame,
        ..*real()
    })
}

fn pbuffer() -> Surface {
    // Offscreen storage remains opaque to the recorder. The null device
    // forbids real allocation, including accidental depth allocation.
    unsafe extern "C" fn create(_: P, _: u32) -> P {
        std::ptr::dangling_mut::<u8>().cast()
    }
    unsafe extern "C" fn destroy(_: P) {}
    static API: std::sync::OnceLock<Api> = std::sync::OnceLock::new();
    let api = API.get_or_init(|| Api {
        create,
        destroy,
        close: destroy,
        ..*core()
    });
    let render = Arc::new(Render {
        api,
        handle: null_mut(),
    });
    let mut surface = Surface::pbuffer(render, [16, 16], false).unwrap();
    surface.depth_stencil = true;
    surface
}

struct Owner(Arc<Mutex<Context>>);
impl Owner {
    fn new(client: u32, draw: Option<Surface>, fbo: bool) -> Self {
        LOG.with_borrow_mut(|t| {
            *t = Trace {
                bound: fbo,
                ..Default::default()
            }
        });
        let table = table();
        // SAFETY: use an unshared host-only context until Drop.
        let handle = unsafe { (table.create)(client, null_mut()) };
        assert!(!handle.is_null() && unsafe { (table.bind)(handle) });
        let context = Arc::new(Mutex::new(Context {
            client,
            shader: Some(Shader { table, handle }),
            ..Default::default()
        }));
        CURRENT.with_borrow_mut(|slot| {
            assert!(slot.is_none());
            *slot = Some(Current {
                display: 0,
                context: context.clone(),
                draw: draw.map(|s| Arc::new(Mutex::new(s))),
                read: None,
            });
        });
        Self(context)
    }
}
impl Drop for Owner {
    fn drop(&mut self) {
        unbind();
    }
}

type ArraysFn = extern "C" fn(u32, Proc);
type ElementsFn = extern "C" fn(u32, u32, Proc);
fn entries() -> (ArraysFn, ElementsFn) {
    let a = gl::wrapped(table(), c"glDrawArraysIndirect");
    let e = gl::wrapped(table(), c"glDrawElementsIndirect");
    assert!(!a.is_null() && a != array as Proc);
    assert!(!e.is_null() && e != elements as Proc);
    // SAFETY: the two unmodified public ABI signatures.
    unsafe {
        (
            std::mem::transmute::<Proc, ArraysFn>(a),
            std::mem::transmute::<Proc, ElementsFn>(e),
        )
    }
}
fn error() -> u32 {
    // SAFETY: the core session owns its real error slot.
    unsafe {
        std::mem::transmute::<Proc, extern "C" fn() -> u32>((real().get_proc)(
            c"glGetError".as_ptr(),
        ))()
    }
}
fn steps() -> Vec<Step> {
    LOG.with_borrow_mut(|t| std::mem::take(&mut t.steps))
}

#[test]
fn indirect_orders_prior_packets_and_both_abis_in_a_surfaceless_fbo() {
    let owner = Owner::new(0x30a0, None, true);
    let (arrays, indexed) = entries();
    log(Clear);
    arrays(4, null());
    indexed(4, 0x1403, std::ptr::without_provenance(512));
    assert_eq!(error(), 0);
    assert_eq!(
        steps(),
        [
            Clear,
            Drain,
            Fbo,
            Arrays(4, 0),
            Drain,
            Fbo,
            Elements(4, 0x1403, 512),
            Drain,
            Fbo
        ]
    );
    assert!(!pending() && !lock(&owner.0).indirect_pending);
}

#[test]
fn same_dispatch_table_does_not_authorize_a_new_owner_after_a_wait() {
    let original = Owner::new(0x30a0, None, true);
    let mut replacement = None;
    let mut invoked = false;
    gl::indirect_draw(
        c"glDrawArraysIndirect",
        || {
            flush_current().unwrap();
            unbind();
            let next = Owner::new(0x30a0, None, true);
            assert!(!Arc::ptr_eq(&original.0, &next.0));
            assert!(std::ptr::eq(
                lock(&original.0).gl().unwrap(),
                lock(&next.0).gl().unwrap()
            ));
            log(Clear);
            replacement = Some(next);
            true
        },
        |_| invoked = true,
    );
    assert!(!invoked);
    assert_eq!(steps(), [Clear]);
    assert!(pending());
    assert_eq!(error(), 0);
    drop(replacement);
}

#[test]
fn desktop_stale_or_missing_surface_cannot_flush_or_consume_old_packets() {
    let (arrays, indexed) = entries();
    for client in [0x30a2, g31_abi::DESKTOP_COMPAT, 0x30a0] {
        let owner = Owner::new(client, None, client != 0x30a0);
        log(Clear);
        arrays(4, null());
        assert_eq!(error(), if client == 0x30a0 { 0x506 } else { 0x502 });
        let table = real();
        // SAFETY: switch the thread to a new owner, as a GLX bind would.
        unsafe {
            let foreign = (table.create)(0x30a2, null_mut());
            assert!(!foreign.is_null() && (table.bind)(foreign));
            indexed(4, 0x1405, null());
            assert_eq!(error(), 0);
            let handle = lock(&owner.0).shader.as_ref().unwrap().handle;
            assert!((table.bind)(handle));
            (table.destroy)(foreign);
        }
        assert_eq!(error(), 0);
        assert!(pending());
        assert_eq!(steps(), [Clear]);
    }
    arrays(4, null());
    assert!(steps().is_empty());
}

#[test]
fn indirect_retries_a_color_only_default_surface_without_allocating_depth() {
    let owner = Owner::new(0x30a0, Some(pbuffer()), false);
    let (arrays, _) = entries();
    LOG.with_borrow_mut(|t| t.failure = g31_abi::NO_MEMORY);
    arrays(4, null());
    assert_eq!(error(), 0x505);
    assert!(pending() && lock(&owner.0).indirect_pending);
    assert_eq!(steps(), [Arrays(4, 0), Drain, Color]);
    // A clear is a new pass. Retry the original color-only packet first.
    let entry = gl::proc(c"glClear");
    assert!(!entry.is_null());
    // SAFETY: EGL's public glClear signature.
    let clear = unsafe { std::mem::transmute::<Proc, extern "C" fn(u32)>(entry) };
    clear(0x4000);
    assert_eq!(steps(), [Drain, Color, Clear]);
    assert_eq!(error(), 0);
    assert!(!lock(&owner.0).indirect_pending);
}

#[test]
fn missing_core_symbols_stay_absent_and_a_lost_submission_is_never_replayed() {
    unsafe extern "C" fn absent(_: *const c_char) -> Proc {
        null()
    }
    let short = GlApi {
        get_proc: absent,
        ..*real()
    };
    for name in [c"glDrawArraysIndirect", c"glDrawElementsIndirect"] {
        assert!(gl::wrapped(&short, name).is_null());
    }
    let owner = Owner::new(0x30a0, None, true);
    let (array, indexed) = entries();
    LOG.with_borrow_mut(|t| t.failure = -1);
    indexed(4, 0x1405, std::ptr::without_provenance(256));
    assert_eq!(error(), 0x507);
    assert_eq!(steps(), [Elements(4, 0x1405, 256), Drain, Fbo]);
    assert!(lock(&owner.0).lost);
    array(4, null());
    assert_eq!(error(), 0x507);
    assert_eq!(finish_current(), Err(CONTEXT_LOST));
    assert!(steps().is_empty());
}

#[test]
fn failed_prior_flush_and_server_wait_never_reach_the_indirect_callback() {
    let owner = Owner::new(0x30a0, None, true);
    let (arrays, indexed) = entries();
    log(Clear);
    LOG.with_borrow_mut(|t| t.failure = g31_abi::NO_MEMORY);
    indexed(4, 0x1401, null());
    assert_eq!(error(), 0x505);
    assert_eq!(steps(), [Clear, Drain, Fbo]);
    assert!(pending());
    // SAFETY: only the failed software dependency is observed.
    let dependency = unsafe { sync::failed_dependency(&*(core().interop)()) };
    lock(&owner.0).dependencies.push(dependency);
    arrays(4, null());
    assert_eq!(error(), 0x507);
    assert!(steps().is_empty());
    assert!(pending() && lock(&owner.0).lost);
    assert!(lock(&owner.0).dependencies.is_empty());
}
