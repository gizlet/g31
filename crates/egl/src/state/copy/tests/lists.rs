//! Use the linked compatibility interpreter with the vendor's existing
//! mock framebuffer. The terminal copy observes the active read owner.
use super::*;

extern "C" fn playback_frame() -> *const FrameApi {
    static TABLE: OnceLock<FrameReplay> = OnceLock::new();
    &TABLE
        .get_or_init(|| {
            // SAFETY: the linked provider owns the complete replay table.
            let r = unsafe { core().frame_replay() }.unwrap();
            FrameReplay {
                base: FrameCopy {
                    base: FrameApi {
                        bound,
                        flush,
                        ..r.base.base
                    },
                    copy_tex,
                },
                copy: r.copy,
                call: r.call,
                calls: r.calls,
            }
        })
        .base
        .base
}
fn playback_gl() -> &'static GlApi {
    static GL: OnceLock<GlApi> = OnceLock::new();
    GL.get_or_init(|| GlApi {
        framebuffer: playback_frame,
        ..*table()
    })
}
extern "C" fn playback_table() -> *const GlApi {
    playback_gl()
}
fn owner(read: bool, client: u32) -> Owner {
    static API: OnceLock<Api> = OnceLock::new();
    let api = API.get_or_init(|| Api {
        gl: playback_table,
        ..*core()
    });
    Owner::open(read, client, api, playback_gl())
}
pub(super) fn compatibility(read: bool) -> Owner {
    owner(read, g31_abi::DESKTOP_COMPAT)
}

const COMPILE: u32 = 0x1300;
const EXECUTE: u32 = 0x1301;
type Lists = unsafe extern "C" fn(i32, u32, Proc);
struct Commands {
    open: extern "C" fn(u32, u32),
    end: extern "C" fn(),
    base: extern "C" fn(u32),
    call: extern "C" fn(u32),
    calls: Lists,
}
impl Commands {
    fn load() -> Self {
        // SAFETY: use the vendor entry for replay and the core PFNs for
        // the commands that never acquire a drawable themselves.
        unsafe {
            let raw = |s: &std::ffi::CStr| (real().get_proc)(s.as_ptr());
            let call = crate::gl::proc(c"glCallList");
            let calls = crate::gl::proc(c"glCallLists");
            assert!(!call.is_null() && call != raw(c"glCallList"));
            assert!(!calls.is_null() && calls != raw(c"glCallLists"));
            Self {
                open: std::mem::transmute::<Proc, extern "C" fn(u32, u32)>(raw(c"glNewList")),
                end: std::mem::transmute::<Proc, extern "C" fn()>(raw(c"glEndList")),
                base: std::mem::transmute::<Proc, extern "C" fn(u32)>(raw(c"glListBase")),
                call: std::mem::transmute::<Proc, extern "C" fn(u32)>(call),
                calls: std::mem::transmute::<Proc, Lists>(calls),
            }
        }
    }
}

fn definition() -> Request {
    Request {
        target: 0xde1,
        level: 1,
        internal: 0x8058,
        border: 0,
        rect: [2, 3, 4, 5],
        dst: [0, 0],
        sub: false,
        layer: 0,
    }
}
fn patch() -> Request {
    Request {
        internal: 0,
        dst: [1, 2],
        sub: true,
        ..definition()
    }
}

#[test]
fn core_and_es_copies_stay_immediate_and_reject_list_execution() {
    for client in [0x30a0, 0x30a2] {
        let _owner = owner(true, client);
        let list = Commands::load();
        let (image, _) = entries();
        LOG.with_borrow_mut(|t| {
            t.pending = true;
            t.read_fbo = true;
        });
        (list.call)(3);
        assert_eq!(error(), 0x502);
        assert!(pending() && steps().is_empty());
        image(0xde1, 1, 0x8058, 2, 3, 4, 5, 0);
        assert_eq!(error(), 0);
        assert_eq!(steps(), [Drain, Flush, Copy(definition(), None)]);
    }
}

#[test]
fn nested_copy_resolves_current_surface_and_redefined_lists_only_at_replay() {
    let _owner = compatibility(false);
    let list = Commands::load();
    let (image, sub) = entries();
    LOG.with_borrow_mut(|t| t.pending = true);
    (list.open)(11, COMPILE);
    image(0xde1, 1, 0x8058, 2, 3, 4, 5, 0);
    (list.end)();
    (list.open)(10, COMPILE);
    (list.call)(11);
    (list.end)();
    (list.open)(12, COMPILE);
    sub(0xde1, 1, 1, 2, 2, 3, 4, 5);
    (list.end)();
    (list.open)(20, COMPILE);
    (list.base)(10);
    let mut offsets = [0u8, 2];
    // SAFETY: the two live offsets are consumed before the call returns.
    unsafe {
        (list.calls)(2, 0x1401, offsets.as_ptr().cast());
    }
    (list.end)();
    offsets.fill(255);
    std::hint::black_box(offsets);
    assert_eq!(error(), 0);
    assert!(steps().is_empty() && pending());

    CURRENT.with_borrow_mut(|slot| slot.as_mut().unwrap().read = Some(surface(17, true)));
    (list.call)(20);
    assert_eq!(error(), 0);
    let expected = Some((17, [17, 7], 128, u32::from_le_bytes(*b"XB24"), true));
    assert_eq!(
        steps(),
        [
            Drain,
            Flush,
            Copy(definition(), expected),
            Copy(patch(), expected)
        ]
    );
    LOG.with_borrow_mut(|t| {
        assert!(t.context_free && t.tls_free && t.read_locked);
        t.read_fbo = true;
    });
    (list.open)(11, COMPILE);
    sub(0xde1, 1, 1, 2, 2, 3, 4, 5);
    (list.end)();
    (list.call)(20);
    assert_eq!(error(), 0);
    assert_eq!(steps(), [Copy(patch(), None), Copy(patch(), None)]);
}

#[test]
fn compile_and_execute_records_once_and_ordinary_lists_leave_server_wait_pending() {
    let owner = compatibility(true);
    let list = Commands::load();
    let (image, _) = entries();
    (list.open)(21, EXECUTE);
    image(0xde1, 1, 0x8058, 2, 3, 4, 5, 0);
    (list.end)();
    assert_eq!(error(), 0);
    assert!(matches!(steps().as_slice(), [Copy(_, Some(_))]));
    (list.call)(21);
    assert!(matches!(steps().as_slice(), [Copy(_, Some(_))]));
    // SAFETY: this fixture owns a failed software sync, with no DRM fd.
    let producer = unsafe { crate::sync::failed_dependency(&*(core().interop)()) };
    lock(&owner.0).dependencies.push(producer);
    LOG.with_borrow_mut(|t| t.pending = true);
    (list.open)(22, COMPILE);
    (list.base)(77);
    (list.end)();
    (list.call)(22);
    assert_eq!(error(), 0);
    assert_eq!(lock(&owner.0).dependencies.len(), 1);
    assert!(steps().is_empty() && pending());
    (list.call)(21);
    assert_eq!(error(), 0x507);
    assert!(lock(&owner.0).lost);
    assert!(steps().is_empty());
}

#[test]
fn foreign_tls_must_not_replay_or_even_parse_a_list_array() {
    let owner = compatibility(true);
    let list = Commands::load();
    let (image, _) = entries();
    (list.open)(1, COMPILE);
    image(0xde1, 1, 0x8058, 2, 3, 4, 5, 0);
    (list.end)();
    let gl = real();
    // SAFETY: keep the replacement core context alive until switching back.
    unsafe {
        let other = (gl.create)(g31_abi::DESKTOP_COMPAT, null_mut());
        assert!(!other.is_null() && (gl.bind)(other));
        (list.call)(0);
        (list.calls)(-1, 0, null());
        (list.call)(1);
        assert_eq!(error(), 0);
        assert!((gl.bind)(lock(&owner.0).shader.as_ref().unwrap().handle));
        (gl.destroy)(other);
    }
    assert_eq!(error(), 0);
    assert!(steps().is_empty());
}

#[test]
fn a_switch_inside_a_nested_copy_stops_the_entire_original_list() {
    let owner = compatibility(true);
    let list = Commands::load();
    let (image, _) = entries();
    (list.open)(5, COMPILE);
    image(0xde1, 1, 0x8058, 2, 3, 4, 5, 0);
    (list.base)(99);
    (list.end)();
    (list.open)(6, COMPILE);
    (list.call)(5);
    (list.base)(100);
    (list.end)();
    (list.base)(17);
    let gl = real();
    // SAFETY: hold both tokens through the simulated native handoff.
    unsafe {
        let other = (gl.create)(g31_abi::DESKTOP_COMPAT, null_mut());
        assert!(!other.is_null());
        LOG.with_borrow_mut(|t| {
            t.rebind = Some(other);
            t.pending = true;
        });
        (list.call)(6);
        assert!((gl.is_current)(other));
        assert_eq!(error(), 0);
        assert_eq!(steps(), [Drain, Flush]);
        assert!((gl.bind)(lock(&owner.0).shader.as_ref().unwrap().handle));
        (gl.destroy)(other);
        let get = std::mem::transmute::<Proc, unsafe extern "C" fn(u32, *mut i32)>((gl.get_proc)(
            c"glGetIntegerv".as_ptr(),
        ));
        let mut base = 0;
        get(0x0b32, &mut base);
        assert_eq!(base, 17);
        assert_eq!(error(), 0);
    }
}

#[test]
fn invalid_arguments_wait_for_execution_without_flushing_or_acquiring_a_read_surface() {
    let _owner = compatibility(false);
    let list = Commands::load();
    let (image, sub) = entries();
    LOG.with_borrow_mut(|t| t.pending = true);
    // Without a read surface a valid copy would fail with 0x506. Invalid
    // requests must stop before any vendor flush or surface selection.
    (list.open)(7, COMPILE);
    sub(0xde1, 1, -1, 0, 2, 3, 4, 5);
    image(0x806f, 1, 0x8058, 2, 3, 4, 5, 0);
    (list.end)();
    assert_eq!(error(), 0);
    assert!(steps().is_empty() && pending());
    (list.call)(7);
    assert_eq!(error(), 0x501);
    assert_eq!(error(), 0);
    assert!(steps().is_empty() && pending());
    (list.open)(8, EXECUTE);
    image(0x806f, 0, 0x8058, 0, 0, 2, 2, 0);
    (list.end)();
    assert_eq!(error(), 0x500);
    (list.call)(8);
    assert_eq!(error(), 0x500);
    assert!(steps().is_empty() && pending());
    // A valid request is still illegal inside a replayed Begin/End.
    // SAFETY: named desktop entry points use the standard GL signatures.
    let (begin, end) = unsafe {
        (
            std::mem::transmute::<Proc, extern "C" fn(u32)>((real().get_proc)(c"glBegin".as_ptr())),
            std::mem::transmute::<Proc, extern "C" fn()>((real().get_proc)(c"glEnd".as_ptr())),
        )
    };
    (list.open)(9, COMPILE);
    begin(4);
    image(0xde1, 0, 0x8058, 0, 0, 2, 2, 0);
    end();
    (list.end)();
    assert_eq!(error(), 0);
    (list.call)(9);
    assert_eq!(error(), 0x502);
    assert!(steps().is_empty() && pending());
}

#[test]
fn short_copy_table_falls_through_for_original_list_entry_points() {
    let _owner = Owner::new(true);
    for name in [b"glCallList".as_slice(), b"glCallLists".as_slice()] {
        assert_eq!(lookup(name), None);
    }
    assert!(lookup(b"glCopyTexImage2D").is_some_and(|p| !p.is_null()));
}
