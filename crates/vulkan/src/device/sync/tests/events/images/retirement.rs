//! Park a real worker poll immediately before the last mip's store.
//! Trigger cancellation or retry only after the worker has yielded.
use super::*;
use std::{sync::mpsc, time::Duration};

fn poll(s: &Session, cmd: vk::CommandBuffer) -> g31_execution::Poll {
    // SAFETY: the session owns the command pool and logical device.
    unsafe {
        let cancel = s.d.get().unwrap().queue.backend.sync().cancellation();
        queue::layout_poll_fixture(&cmd.get().unwrap().stream, cancel).unwrap()
    }
}

fn pair(s: &Session, a: &Image, b: &Image, e: &Event) -> vk::CommandBuffer {
    s.record_with(OK, |cmd| unsafe {
        let barriers = [
            a.barrier(L::UNDEFINED, READ),
            b.barrier(L::UNDEFINED, WRITE),
        ];
        let dep = vk::DependencyInfo::default().image_memory_barriers(&barriers);
        a.d.cmd_set_event2(cmd, e.1, &dep);
        a.d.cmd_wait_events2(cmd, &[e.1], &[dep]);
    })
}

#[test]
fn a_contended_last_mip_never_publishes_a_prefix_or_a_cancelled_wait() {
    for cancel in [false, true] {
        let s = Session::configured(true, true);
        let a = Image::new(&s);
        let b = Image::new(&s);
        let e = Event::new(s.d, false);
        let mut first = poll(&s, pair(&s, &a, &b, &e));
        // A layout-only successor depends on the wait's projected value.
        let mut second = poll(&s, layout(&s, a.barrier(READ, L::GENERAL)));
        let last = if Arc::as_ptr(&a.pin) > Arc::as_ptr(&b.pin) {
            &a
        } else {
            &b
        };
        let hold = last.pin.layout_at(2).unwrap().lock().unwrap();
        let (tx, rx) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let progress = first();
            tx.send((progress, first)).unwrap();
        });
        let returned = rx.recv_timeout(Duration::from_secs(5));
        // Release the fixture lock on timeout before asserting. A blocking
        // implementation cannot turn a regression into a hung test process.
        if returned.is_err() {
            drop(hold);
            worker.join().unwrap();
            panic!("contended layout commit did not yield");
        }
        let (progress, mut first) = returned.unwrap();
        worker.join().unwrap();
        assert_eq!(progress, Ok(false));
        assert_eq!(e.get(), R::EVENT_SET);
        for image in [&a, &b] {
            let value = image.pin.layout_at(1).unwrap().try_lock().unwrap();
            assert_eq!(value.as_raw(), L::UNDEFINED.as_raw());
        }
        if cancel {
            unsafe {
                s.d.get().unwrap().queue.backend.sync().lose();
            }
        }
        drop(hold);
        if cancel {
            // Keep both callbacks alive. The cancelled tail disappears
            // immediately, before either reservation's destructor runs.
            a.check(L::UNDEFINED, L::UNDEFINED);
            b.check(L::UNDEFINED, L::UNDEFINED);
            assert!(matches!(first(), Err(Error::DeviceLost)));
            assert!(matches!(second(), Err(Error::DeviceLost)));
        } else {
            a.check(L::UNDEFINED, L::GENERAL);
            b.check(L::UNDEFINED, WRITE);
            assert_eq!(first(), Ok(true));
            a.check(READ, L::GENERAL);
            b.check(WRITE, WRITE);
            assert_eq!(second(), Ok(true));
            a.check(L::GENERAL, L::GENERAL);
        }
    }
}

#[test]
fn dropping_a_predecessor_invalidates_every_mip_of_a_dependent_projection() {
    let s = Session::configured(true, true);
    let a = Image::new(&s);
    let b = Image::new(&s);
    let e = Event::new(s.d, false);
    let earlier = poll(&s, pair(&s, &a, &b, &e));
    let later = s.record_with(OK, |cmd| unsafe {
        let images = [a.barrier(READ, L::GENERAL), b.barrier(WRITE, L::GENERAL)];
        a.d.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().image_memory_barriers(&images),
        );
    });
    let mut later = poll(&s, later);
    drop(earlier);
    a.check(L::UNDEFINED, L::UNDEFINED);
    b.check(L::UNDEFINED, L::UNDEFINED);
    assert!(matches!(later(), Err(Error::DeviceLost)));
    drop(later);
    a.check(L::UNDEFINED, L::UNDEFINED);
    b.check(L::UNDEFINED, L::UNDEFINED);
}
