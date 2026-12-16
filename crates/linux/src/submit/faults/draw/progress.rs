//! Exercise the real retirement thread on pre-observed, inert jobs.
//! All capacity belongs to existing jobs or pre-reserved graphics work.
use super::*;

#[test]
fn indirect_retirement_reenters_a_full_progress_queue() {
    let d = fixture();
    let p = d.progress().unwrap();
    let held: [Permit; MAX_PENDING - 3] = Permit::take_many(&p.count).unwrap();
    let target = Buffer::retirement_fixture_at(&d, 12);
    let scratch = Buffer::retirement_fixture_at(&d, 13);
    let source = Buffer::retirement_fixture_at(&d, 14);
    for _ in 0..MAX_PENDING {
        let [h, v, f] = Permit::take_many(&p.count).unwrap();
        let mut helper = pending(&d, vec![]);
        let mut vt = pending(&d, vec![]);
        let mut fs = pending(&d, vec![]);
        helper._permit = h;
        vt._permit = v;
        fs._permit = f;
        helper.observed = Status::Success;
        vt.observed = Status::Success;
        fs.observed = Status::Success;
        let writer = RenderWrite::reserve(&target).unwrap();
        let intermediate = RenderWrite::intermediate(&scratch, writer.clone()).unwrap();
        let result = fs.fence.clone();
        result.0.deferred.store(true, Ordering::Release);
        let active = p.clone();
        let d2 = d.clone();
        let draw = Continuation::new(&result, move |ready| {
            assert_eq!(active.count.load(Ordering::Acquire), MAX_PENDING);
            assert!(Permit::take(&active.count).is_err());
            assert!(Arc::ptr_eq(&d2.progress().unwrap(), &active));
            resume_graphics(
                ready,
                writer,
                SampleReads::default(),
                |dep, usage| {
                    vt.leases = usage.reserve()?;
                    vt.deps.push(dep.clone());
                    let signal = vt.fence.clone();
                    active.enqueue(vt)?;
                    Ok(signal)
                },
                |dep, usage| {
                    fs.leases = usage.reserve()?;
                    fs.deps.push(dep.clone());
                    fs.fence.0.deferred.store(false, Ordering::Release);
                    let signal = fs.fence.clone();
                    active.enqueue(fs)?;
                    Ok(signal)
                },
            )
        });
        helper.leases = ImageUse::PrepareDraw(
            SampleReads::acquire(&[&source]).unwrap(),
            intermediate,
            draw,
        )
        .reserve()
        .unwrap();
        helper.leases.check = Some(Box::new(|| Ok(())));
        p.enqueue(helper).unwrap();
        result.wait(Duration::from_secs(5)).unwrap();
        drop(target.image_read().unwrap());
        drop(scratch.image_read().unwrap());
        source.begin_image_write(None).unwrap().complete();
        let deadline = Instant::now() + Duration::from_secs(5);
        while p.count.load(Ordering::Acquire) != held.len() {
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        assert!(!d.is_lost());
    }
    drop(held);
    assert_eq!(p.count.load(Ordering::Acquire), 0);
    assert!(p.quarantine.0.lock().unwrap().is_empty());
}

#[cfg(panic = "unwind")]
#[test]
fn indirect_panic_and_disconnection_quarantine_the_accepted_helper() {
    for panic_check in [true, false] {
        let mut case = prepare(Fault::None);
        let (service, rx) = manual_service(&case.d);
        case.prior.finish(Status::Success);
        case.helper.observed = Status::Success;
        if panic_check {
            case.helper.leases.check = Some(Box::new(|| panic!("forced postflight panic")));
            service.enqueue(case.helper).unwrap();
            let mut accepted = rx.recv().unwrap();
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || accepted.advance()))
                    .is_err()
            );
        } else {
            drop(rx);
            assert!(service.enqueue(case.helper).is_err());
        }
        assert_eq!(case.result.status(), Status::Unknown);
        assert!(case.d.is_lost());
        assert!(case.target.image_read().is_err());
        assert!(case.scratch.image_read().is_err());
        assert!(case.source.begin_image_write(None).is_err());
        assert_eq!(service.quarantine.0.lock().unwrap().len(), 1);
        service.quarantine.0.lock().unwrap().clear();
        assert!(case.target.image_read().is_ok());
        assert!(case.scratch.image_failed());
        case.source.begin_image_write(None).unwrap().complete();
    }
}
