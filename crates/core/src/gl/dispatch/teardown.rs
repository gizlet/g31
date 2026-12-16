//! The last owner can be the external handle or a thread's TLS slot.
//! Observe ownership with Weak so the test never keeps the context alive.
use super::*;

unsafe fn session(handle: Handle) -> std::sync::Weak<Session> {
    // SAFETY: the vendor has not released this handle yet.
    Arc::downgrade(unsafe { &*handle.cast::<Arc<Session>>() })
}

#[test]
fn ordinary_unbind_and_rebind_do_not_retire_a_live_handle() {
    // SAFETY: each external handle stays live until its explicit release.
    unsafe {
        let a = create(0x30a0, null_mut());
        let b = create(0x30a0, a);
        assert!(!a.is_null() && !b.is_null());
        let owner = session(a);
        assert!(bind(a) && unbind(a) && owner.upgrade().is_some());
        assert!(bind(a) && bind(b) && owner.upgrade().is_some());
        destroy(a);
        assert!(owner.upgrade().is_none());
        assert!(is_current(b) && unbind(b));
        destroy(b);
    }
}

#[test]
fn destroy_while_bound_defers_retirement_through_switch_or_thread_exit() {
    for switch in [false, true] {
        let owner = std::thread::spawn(move || {
            // SAFETY: no call uses the released handle. TLS independently
            // owns the binding until a switch or this worker's exit.
            unsafe {
                let a = create(0x30a0, null_mut());
                assert!(!a.is_null() && bind(a));
                let owner = session(a);
                destroy(a);
                assert!(owner.upgrade().is_some());
                if switch {
                    assert!(bind(null_mut()));
                    assert!(owner.upgrade().is_none());
                }
                owner
            }
        })
        .join()
        .unwrap();
        assert!(owner.upgrade().is_none());
    }
}

#[test]
fn a_poisoned_state_does_not_panic_on_final_release() {
    // SAFETY: the external handle is held while the synthetic failure
    // poisons the state mutex. No other binding owns this session.
    unsafe {
        let a = create(0x30a0, null_mut());
        assert!(!a.is_null());
        let owner = session(a);
        let retained = owner.upgrade().unwrap();
        let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _state = lock(&retained.state);
            panic!("injected failure with a live context");
        }));
        assert!(failed.is_err() && retained.state.is_poisoned());
        drop(retained);
        destroy(a);
        assert!(owner.upgrade().is_none());
    }
}
