//! Exercise the real EGL dispatch and context ownership checks. The
//! submission callbacks record ordering without a DRM file or GPU.
use super::*;
use crate::gl;
use g31_abi::{Api, FrameApi, GlApi};
use std::ffi::{CStr, c_char};

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
enum Step {
    Clear,
    Configure,
    Arrays(u32, usize),
    Elements(u32, u32, usize),
    Drain,
    Fbo,
    Color,
    Depth(bool),
    Poll(bool, bool, bool),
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
unsafe extern "C" fn flush_depth(
    _: P,
    _: P,
    _: u32,
    _: u32,
    _: u32,
    _: u32,
    _: P,
    preserve: bool,
) -> i32 {
    submit(Depth(preserve))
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
    unsafe extern "C" fn associate(_: P, device: P) -> bool {
        device.is_null()
    }
    static TABLE: std::sync::OnceLock<FrameApi> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| FrameApi {
        associate,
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
    &queries().base
}
fn queries() -> &'static g31_abi::GlOcclusion {
    extern "C" fn configure(_: u32, _: u32, _: bool) {
        LOG.with_borrow_mut(|t| t.steps.push(Configure));
    }
    extern "C" fn need(_: u32, _: bool, _: bool) -> bool {
        pending()
    }
    unsafe extern "C" fn poll(
        _: P,
        storage: P,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
        depth: P,
        preserve: bool,
    ) -> i32 {
        submit(Poll(storage.is_null(), !depth.is_null(), preserve))
    }
    static GL: std::sync::OnceLock<g31_abi::GlOcclusion> = std::sync::OnceLock::new();
    GL.get_or_init(|| g31_abi::GlOcclusion {
        pending: need,
        poll,
        base: GlApi {
            configure,
            get_proc: lookup,
            pending,
            flush: flush_color,
            clear_mask: clear,
            finish_compute: drain,
            framebuffer: frame,
            ..*real()
        },
    })
}

fn pbuffer() -> Surface {
    // Offscreen and depth tokens remain opaque to the recorder.
    // No physical render device or attachment is required.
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

#[test]
fn polling_selects_attachments_without_finishing_the_context() {
    for (fbo, color_only) in [(true, false), (false, true), (false, false)] {
        let owner = Owner::new(0x30a0, (!fbo).then(pbuffer), fbo);
        lock(&owner.0).indirect_pending = color_only;
        log(Clear);
        assert_eq!(steps(), [Clear]);
        for (code, preserved) in [
            (g31_abi::OCCLUSION_RETRY, false),
            (g31_abi::OCCLUSION_PENDING, false),
            (g31_abi::OCCLUSION_RETRY, true),
            (0, true),
        ] {
            LOG.with_borrow_mut(|t| t.failure = code);
            poll_query_using(queries()).unwrap();
            let has_depth = !fbo && !color_only;
            assert_eq!(steps(), [Poll(fbo, has_depth, preserved && has_depth)]);
            assert_eq!(pending(), code != 0);
            assert_eq!(lock(&owner.0).indirect_pending, color_only && code != 0);
        }
    }
}
#[test]
fn a_busy_surface_defers_polling_and_regular_flush_preserves_accepted_depth() {
    let _owner = Owner::new(0x30a0, Some(pbuffer()), false);
    log(Clear);
    let draw = CURRENT.with_borrow(|c| c.as_ref().unwrap().draw.clone().unwrap());
    {
        let _busy = lock(&draw);
        poll_query_using(queries()).unwrap();
        assert_eq!(steps(), [Clear]);
    }
    LOG.with_borrow_mut(|t| t.failure = g31_abi::OCCLUSION_PENDING);
    poll_query_using(queries()).unwrap();
    assert_eq!(steps(), [Poll(false, true, false)]);
    flush_current().unwrap();
    assert_eq!(steps(), [Drain, Depth(true)]);
    assert!(!pending());
}
#[test]
fn recoverable_poll_failure_keeps_a_retryable_pass_and_loss_stays_terminal() {
    let owner = Owner::new(0x30a0, None, true);
    log(Clear);
    LOG.with_borrow_mut(|t| t.failure = g31_abi::NO_MEMORY);
    assert_eq!(poll_query_using(queries()), Err(BAD_ALLOC));
    assert!(pending() && !lock(&owner.0).lost);
    LOG.with_borrow_mut(|t| t.failure = -1);
    assert_eq!(poll_query_using(queries()), Err(CONTEXT_LOST));
    assert!(lock(&owner.0).lost);
    assert_eq!(poll_query_using(queries()), Err(CONTEXT_LOST));
    assert_eq!(
        steps(),
        [Clear, Poll(true, false, false), Poll(true, false, false)]
    );
}

#[test]
fn a_thread_exit_cannot_reassign_a_submitted_default_surface() {
    for destroy in [None, Some(true), Some(false)] {
        let key = id().unwrap();
        let [a, b, s, t] = std::array::from_fn(|_| id().unwrap());
        let mut display = Display {
            platform: GBM,
            native: key,
            generation: 1,
            render: Some(Arc::new(Render {
                api: core(),
                handle: null_mut(),
            })),
            configs: Config::all().unwrap(),
            diagnostic: false,
            wayland: None,
            images: HashMap::new(),
            syncs: HashMap::new(),
            contexts: HashMap::new(),
            surfaces: HashMap::new(),
            windows: HashMap::new(),
        };
        for name in [a, b] {
            let table = table();
            // SAFETY: one owned host-only Core handle per logical context.
            let handle = unsafe { (table.create)(0x30a0, null_mut()) };
            assert!(!handle.is_null());
            display.contexts.insert(
                name,
                Arc::new(Mutex::new(Context {
                    client: 0x30a0,
                    shader: Some(Shader { table, handle }),
                    ..Default::default()
                })),
            );
        }
        for name in [s, t] {
            display
                .surfaces
                .insert(name, Arc::new(Mutex::new(pbuffer())));
        }
        let ctx = Arc::downgrade(&display.contexts[&a]);
        let target = Arc::downgrade(&display.surfaces[&s]);
        lock(&DISPLAYS).insert(key, display);
        let bind = move |id: usize, draw: usize, read: usize| {
            make_current(key as P, draw as P, read as P, id as P)
        };
        std::thread::spawn(move || {
            bind(a, s, s).unwrap();
            log(Clear);
            LOG.with_borrow_mut(|t| t.failure = g31_abi::OCCLUSION_PENDING);
            poll_query_using(queries()).unwrap();
            // Deliberately leave without eglReleaseThread.
        })
        .join()
        .unwrap();
        assert_eq!(bind(b, s, s), Err(BAD_ACCESS));
        assert_eq!(bind(b, t, s), Err(BAD_ACCESS));
        assert_eq!(bind(a, t, t), Err(BAD_ACCESS));
        assert_eq!(bind(a, 0, 0), Err(BAD_ACCESS));
        if let Some(context) = destroy {
            let mut displays = lock(&DISPLAYS);
            let display = displays.get_mut(&key).unwrap();
            if context {
                display.contexts.remove(&a);
            } else {
                display.surfaces.remove(&s);
            }
            drop(displays);
            if context {
                assert!(ctx.upgrade().is_none());
                assert_eq!(bind(b, s, s), Err(BAD_ACCESS));
            } else {
                assert!(target.upgrade().is_none());
                assert_eq!(bind(a, t, t), Err(BAD_ACCESS));
            }
        } else {
            LOG.with_borrow_mut(|t| {
                *t = Trace {
                    pending: true,
                    ..Default::default()
                }
            });
            bind(a, s, s).unwrap();
            assert!(steps().is_empty()); // Never reconfigure a busy Core session.
            bind(b, s, s).unwrap();
            assert_eq!(steps(), [Drain, Depth(true), Configure]);
            bind(0, 0, 0).unwrap();
        }
        lock(&DISPLAYS).remove(&key);
        assert!(ctx.upgrade().is_none() && target.upgrade().is_none());
    }
}
