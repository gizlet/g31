//! Native read acquisition happens outside the EGL TLS borrow. Inject
//! handoffs at that point while retaining only inert surface handles.
use super::*;
use g31_abi::surface::{Image as NativeImage, SurfaceInfo, SurfaceRegistry};

#[derive(Clone, Copy)]
enum Change {
    Read,
    Draw,
    RoundTrip,
    Core(P, P),
    Nested,
}
thread_local! {
    static INJECT:Cell<Change>= const{Cell::new(Change::Read)};
    static NESTED:Cell<(bool,u32,i32)>=const{Cell::new((false,1,0))};
}
fn key(n: usize) -> P {
    std::ptr::without_provenance_mut(n)
}
unsafe extern "C" fn describe(_: P, dst: *mut SurfaceInfo) -> bool {
    // SAFETY: window() passes one writable descriptor.
    unsafe {
        dst.write(SurfaceInfo {
            generation: 1,
            device: key(21),
            width: 17,
            height: 7,
            format: AR24,
            flags: 4,
        });
    }
    true
}
extern "C" fn generation(_: P) -> u64 {
    1
}
extern "C" fn cancel(_: P, _: u64, _: u64) -> bool {
    true
}
unsafe extern "C" fn acquire(_: P, _: u64, dst: *mut NativeImage) -> bool {
    match INJECT.get() {
        Change::Core(second, first) => {
            // SAFETY: the test retains both live tokens until return.
            unsafe {
                (table().bind)(second);
                (table().bind)(first);
            }
        }
        Change::Nested => {
            let none = null_mut();
            let rejected = make_current(none, none, none, none) == Err(BAD_ACCESS);
            NESTED.set((rejected, crate::release_thread(), crate::get_error()));
        }
        change => CURRENT.with_borrow_mut(|slot| {
            // A forced handoff bypasses the public re-entrancy guard to
            // test identity and epoch checks independently of each other.
            let current = slot.as_mut().unwrap();
            let side = if matches!(change, Change::Draw) {
                &mut current.draw
            } else {
                &mut current.read
            };
            let old = side.replace(surface(27, false));
            if matches!(change, Change::RoundTrip) {
                rebound();
                *side = old;
                rebound();
            }
        }),
    }
    // SAFETY: the owner supplied one writable, inert native image.
    unsafe {
        dst.write(NativeImage {
            ticket: 7,
            render: key(21),
            storage: key(37),
            offset: 0,
            stride: 128,
        });
    }
    true
}
extern "C" fn registry() -> *const SurfaceRegistry {
    static TABLE: OnceLock<SurfaceRegistry> = OnceLock::new();
    TABLE.get_or_init(|| SurfaceRegistry {
        describe,
        acquire,
        cancel,
        device_generation: generation,
        // SAFETY: the fixture pins its negotiated registry prefix.
        ..*unsafe { &*(core().surfaces)() }
    })
}
fn native_read() {
    static API: OnceLock<Api> = OnceLock::new();
    let api = API.get_or_init(|| Api {
        surfaces: registry,
        ..*provider(true)
    });
    let surface = Surface::window(api, key(21), 1, key(22), AR24).unwrap();
    CURRENT.with_borrow_mut(|s| s.as_mut().unwrap().read = Some(Arc::new(Mutex::new(surface))));
}
fn copy() {
    let (image, _) = entries();
    image(0xde1, 1, 0x8058, 2, 3, 4, 5, 0);
}

#[test]
fn a_core_round_trip_invalidates_the_copy_inside_flush_or_window_acquisition() {
    for during_flush in [true, false] {
        let original = lists::compatibility(true);
        let first = lock(&original.0).shader.as_ref().unwrap().handle;
        // SAFETY: hold the other session until after the synchronous
        // application callback. The fixture switches back to the first.
        unsafe {
            let second = (real().create)(g31_abi::DESKTOP_COMPAT, null_mut());
            assert!(!second.is_null());
            if during_flush {
                LOG.with_borrow_mut(|t| {
                    t.pending = true;
                    t.rebind = Some(second);
                    t.restore = Some(first);
                });
            } else {
                native_read();
                INJECT.set(Change::Core(second, first));
            }
            copy();
            assert!((real().is_current)(first));
            assert_eq!(error(), 0);
            assert_eq!(
                steps(),
                if during_flush {
                    vec![Drain, Flush]
                } else {
                    vec![]
                }
            );
            (real().destroy)(second);
        }
        // The interrupted callback must not poison the next GL command.
        copy();
        assert!(matches!(steps().as_slice(), [Copy(_, Some(_))]));
        assert_eq!(error(), 0);
    }
}

#[test]
fn same_context_cannot_redirect_a_copy_after_read_or_draw_surface_replacement() {
    for change in [Change::Read, Change::Draw, Change::RoundTrip] {
        let _owner = lists::compatibility(true);
        native_read();
        INJECT.set(change);
        copy();
        assert!(steps().is_empty());
        assert_eq!(error(), 0);
        copy();
        let key = if matches!(change, Change::Read) {
            27
        } else {
            37
        };
        assert!(matches!(steps().as_slice(),[Copy(_,Some((id,..)))] if *id==key));
    }
}
#[test]
fn recursive_detach_cannot_flush_its_own_locked_surface() {
    let _owner = lists::compatibility(true);
    native_read();
    INJECT.set(Change::Nested);
    copy();
    assert_eq!(NESTED.get(), (true, 0, BAD_ACCESS));
    assert!(matches!(steps().as_slice(), [Copy(_, Some((37, ..)))]));
    assert!(!locked());
    assert_eq!(crate::release_thread(), 1);
    assert_eq!(crate::get_error(), SUCCESS);
}
