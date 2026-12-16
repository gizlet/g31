//! The ordinary per-device service runs the real continuation. A synthetic
//! fragment fence controls each completion without any GPU or host mapping.
use super::*;
use std::sync::mpsc;

#[test]
fn the_retirement_service_owns_the_group_when_the_client_never_polls() {
    let timeout = Duration::from_secs(5);
    for four in [false, true] {
        for failure in [None, Some(0), Some(4), Some(7)] {
            let d = fixture();
            let p = Arc::new(shader());
            let target = Buffer::retirement_fixture_at(&d, 1);
            let source = Buffer::retirement_fixture_at(&d, 2);
            let w = Arc::downgrade(&p);
            let initial = test_fence(&d, Status::Success);
            let mut prior = initial.id();
            let clear = Some([0x81, 0xc5, 0x9f, 0xff]);
            let group = d
                .prepare_indirect_group_at(
                    color(&target, false),
                    0,
                    clear,
                    request(&p, &source),
                    p.clone(),
                    four,
                    &[&initial],
                    RasterState::default(),
                )
                .unwrap()
                .reserve_progress()
                .unwrap();
            drop(p);
            let (notify, done) = mpsc::channel();
            let (tx, rx) = mpsc::channel();
            let mut at = 0;
            group
                .start_with(
                    timeout,
                    move |a, slice, load, waits| {
                        assert_eq!(slice.instance, at / 2);
                        assert_eq!(
                            slice.first_lane,
                            if at % 2 == 0 {
                                0
                            } else if four {
                                3048
                            } else {
                                3066
                            }
                        );
                        assert_eq!(load, if at == 0 { clear } else { None });
                        assert_eq!(waits.len(), 1);
                        assert_eq!(waits[0].id(), prior);
                        assert_eq!(waits[0].status(), Status::Success);
                        let (f, signal) = group_fragment(&a.device, &a.writer);
                        prior = f.id();
                        tx.send((at, signal)).unwrap();
                        at += 1;
                        Ok(f)
                    },
                    move |ok| notify.send((ok, w.upgrade().is_none())).unwrap(),
                )
                .unwrap();
            for expected in 0..8 {
                let (got, retire) = rx.recv_timeout(timeout).unwrap();
                assert_eq!(got, expected);
                assert!(done.try_recv().is_err());
                assert!(target.image_read().is_err());
                assert!(source.begin_image_write(None).is_err());
                if failure == Some(got) {
                    retire(Status::Failed(libc::ECANCELED));
                    break;
                }
                retire(Status::Success);
            }
            assert_eq!(
                done.recv_timeout(timeout).unwrap(),
                (failure.is_none(), true)
            );
            assert!(rx.try_recv().is_err());
            assert_eq!(target.image_failed(), failure.is_some());
            assert_eq!(target.image_read().is_ok(), failure.is_none());
            source.begin_image_write(None).unwrap().complete();
        }
    }
}
