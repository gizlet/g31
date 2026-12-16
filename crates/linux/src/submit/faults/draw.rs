//! Exercise the same retirement callback, binary-fence gates and image
//! ownership transitions as JS1 helper → JS1 geometry → JS0 fragment.
use super::*;

mod progress;

#[test]
fn a_rejected_fragment_ioctl_only_rolls_back_its_own_color_write() {
    for prefix in [false, true] {
        let d = fixture();
        let target = Buffer::retirement_fixture_at(&d, 1);
        let writer = RenderWrite::group(&target).unwrap();
        if prefix {
            let (_fence, retire) = group_fragment(&d, &writer);
            retire(Status::Success);
        }
        let mut pin = Some(writer.clone());
        let leases = ImageUse::Fragment {
            samples: SampleReads::default(),
            writer: Some(&mut pin),
        }
        .reserve()
        .unwrap();
        // SUBMIT rejects this JS0. Its own lease is cancelled without
        // accepting the write, as it would be in submit_checked.
        leases.release(true);
        drop(writer);
        assert_eq!(target.image_failed(), prefix);
        assert_eq!(target.image_read().is_ok(), !prefix);
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Fault {
    None,
    Audit,
    Vertex,
    Fragment,
}
struct Draw {
    d: Device,
    prior: Fence,
    helper: Pending,
    result: Fence,
    scratch: Buffer,
    target: Buffer,
    source: Buffer,
    count: Buffer,
    audits: Arc<AtomicUsize>,
    resumed: Arc<Mutex<Vec<Pending>>>,
}

fn prepare(fault: Fault) -> Draw {
    let d = fixture();
    let source = Buffer::retirement_fixture_at(&d, 1);
    let scratch = Buffer::retirement_fixture_at(&d, 2);
    let target = Buffer::retirement_fixture_at(&d, 3);
    let count = Buffer::retirement_fixture_at(&d, 4);
    let writer = RenderWrite::reserve(&target).unwrap();
    let intermediate = RenderWrite::intermediate(&scratch, writer.clone()).unwrap();
    let prior = test_fence(&d, Status::Active);
    let mut helper = pending(&d, vec![prior.clone()]);
    let mut vt = pending(&d, vec![]);
    let mut fs = pending(&d, vec![]);
    let result = fs.fence.clone();
    result.0.deferred.store(true, Ordering::Release);
    let resumed = Arc::new(Mutex::new(Vec::new()));
    let queue = resumed.clone();
    let stream = scratch.clone();
    let resume = Continuation::new(&result, move |ready| {
        // The helper has released its private writer before this point.
        drop(stream.image_read()?);
        resume_graphics(
            ready,
            writer,
            SampleReads::default(),
            |dep, usage| {
                let leases = usage.reserve()?;
                if fault == Fault::Vertex {
                    leases.release(true);
                    return Err(io::Error::from_raw_os_error(libc::ENOSPC));
                }
                vt.leases = leases;
                vt.deps.push(dep.clone());
                let ready = vt.fence.clone();
                queue.lock().unwrap().push(vt);
                Ok(ready)
            },
            |dep, usage| {
                let leases = usage.reserve()?;
                if fault == Fault::Fragment {
                    leases.release(true);
                    return Err(io::Error::from_raw_os_error(libc::ENOMEM));
                }
                fs.leases = leases;
                fs.deps.push(dep.clone());
                fs.fence.0.deferred.store(false, Ordering::Release);
                let ready = fs.fence.clone();
                queue.lock().unwrap().push(fs);
                Ok(ready)
            },
        )
    });
    helper.leases = ImageUse::PrepareDraw(
        SampleReads::acquire(&[&source, &count]).unwrap(),
        intermediate.clone(),
        resume,
    )
    .reserve()
    .unwrap();
    let audits = Arc::new(AtomicUsize::new(0));
    let counter = audits.clone();
    let private = scratch.clone();
    helper.leases.check = Some(Box::new(move || {
        counter.fetch_add(1, Ordering::AcqRel);
        assert!(private.image_read().is_err());
        private.read_with(0, &mut [], Some(intermediate.guard()?))?;
        if fault == Fault::Audit {
            return Err(invalid("indirect guard mismatch"));
        }
        Ok(())
    }));
    helper.leases.accepted();
    Draw {
        d,
        prior,
        helper,
        result,
        scratch,
        target,
        source,
        count,
        audits,
        resumed,
    }
}

#[test]
fn indirect_prior_and_audit_must_complete_before_either_consumer_runs() {
    for failed in [false, true] {
        let mut draw = prepare(Fault::None);
        assert!(
            !draw
                .helper
                .advance_with(export, |_| Ok(Status::Success), ready)
        );
        assert_eq!(draw.result.status(), Status::Active);
        assert_eq!(
            draw.result.export().unwrap_err().kind(),
            io::ErrorKind::WouldBlock
        );
        assert_eq!(
            dependencies(draw.d.id(), &[&draw.result])
                .unwrap_err()
                .kind(),
            io::ErrorKind::WouldBlock
        );
        assert!(draw.resumed.lock().unwrap().is_empty());
        assert!(draw.target.image_read().is_err());
        assert!(draw.scratch.image_read().is_err());
        assert!(draw.source.begin_image_write(None).is_err());
        assert!(draw.count.begin_image_write(None).is_err());
        assert_eq!(draw.audits.load(Ordering::Acquire), 0);
        draw.prior.finish(Status::Success);
        assert!(
            draw.helper
                .advance_with(export, |_| panic!("already observed"), ready)
        );
        assert_eq!(draw.audits.load(Ordering::Acquire), 1);
        draw.source.begin_image_write(None).unwrap().complete();
        draw.count.begin_image_write(None).unwrap().complete();
        assert_eq!(draw.result.status(), Status::Active);
        let mut queue = draw.resumed.lock().unwrap();
        let [vt, fs] = queue.as_mut_slice() else {
            panic!("two required slots")
        };
        assert_eq!(vt.deps[0].id(), draw.helper.fence.id());
        assert_eq!(fs.deps[0].id(), vt.fence.id());
        assert_eq!(draw.result.id(), fs.fence.id());
        dependencies(draw.d.id(), &[&draw.result]).unwrap();
        // Observation order cannot invent success for a failed predecessor.
        assert!(!fs.advance_with(export, |_| Ok(Status::Success), ready));
        assert!(draw.target.image_read().is_err());
        let expected = if failed {
            Status::Failed(libc::EINVAL)
        } else {
            Status::Success
        };
        assert!(vt.advance_with(export, |_| Ok(expected), ready));
        assert!(draw.target.image_read().is_err());
        assert!(fs.advance_with(export, |_| panic!("already observed"), ready));
        assert_eq!(draw.result.status(), expected);
        assert_eq!(draw.target.image_failed(), failed);
        assert_eq!(draw.target.image_read().is_ok(), !failed);
    }
}

#[test]
fn indirect_negative_unknown_lost_or_missing_audit_never_launches_raster() {
    for (prior, helper, lost, audit, expected) in [
        (
            Status::Failed(libc::EINVAL),
            Status::Success,
            false,
            false,
            Status::Failed(libc::EINVAL),
        ),
        (
            Status::Success,
            Status::Failed(libc::EIO),
            false,
            false,
            Status::Failed(libc::EIO),
        ),
        (
            Status::Success,
            Status::Success,
            false,
            true,
            Status::Failed(libc::EIO),
        ),
        (
            Status::Success,
            Status::Success,
            true,
            false,
            Status::Failed(libc::ENODEV),
        ),
        (
            Status::Success,
            Status::Unknown,
            false,
            false,
            Status::Unknown,
        ),
        (
            Status::Unknown,
            Status::Success,
            false,
            false,
            Status::Unknown,
        ),
    ] {
        let mut draw = prepare(if audit { Fault::Audit } else { Fault::None });
        draw.prior.finish(prior);
        draw.d.0.lost.store(lost, Ordering::Release);
        if helper == Status::Unknown {
            assert!(!draw.helper.advance_with(export, |_| Ok(helper), |_| false));
            assert_eq!(draw.result.status(), Status::Unknown);
            assert!(draw.scratch.image_read().is_err());
            assert!(draw.target.image_read().is_err());
            assert!(draw.count.begin_image_write(None).is_err());
        }
        assert!(draw.helper.advance_with(export, |_| Ok(helper), ready));
        assert!(draw.resumed.lock().unwrap().is_empty());
        assert_eq!(draw.result.status(), expected);
        assert_eq!(draw.audits.load(Ordering::Acquire), usize::from(audit));
        assert!(draw.scratch.image_failed());
        draw.count.begin_image_write(None).unwrap().complete();
        assert!(draw.target.image_read().is_ok());
        assert_eq!(
            draw.d.is_lost(),
            lost || audit || helper == Status::Failed(libc::EIO)
        );
    }
}

#[test]
fn indirect_lost_audit_is_an_io_failure_even_with_successful_kernel_fences() {
    let mut case = prepare(Fault::None);
    case.prior.finish(Status::Success);
    drop(case.helper.leases.check.take().unwrap());
    assert!(
        case.helper
            .advance_with(export, |_| Ok(Status::Success), ready)
    );
    assert_eq!(case.helper.fence.status(), Status::Failed(libc::EIO));
    assert_eq!(case.result.status(), Status::Failed(libc::EIO));
    assert_eq!(case.audits.load(Ordering::Acquire), 0);
    assert!(case.resumed.lock().unwrap().is_empty());
    assert!(case.d.is_lost());
    assert!(case.target.image_read().is_ok());
    assert!(case.scratch.image_failed());
    case.source.begin_image_write(None).unwrap().complete();
}

#[test]
fn indirect_rejected_suffix_holds_only_the_already_accepted_prefix() {
    for fault in [Fault::Vertex, Fault::Fragment] {
        let mut draw = prepare(fault);
        draw.prior.finish(Status::Success);
        assert!(
            draw.helper
                .advance_with(export, |_| Ok(Status::Success), ready)
        );
        let mut queue = draw.resumed.lock().unwrap();
        assert_eq!(queue.len(), usize::from(fault == Fault::Fragment));
        let errno = if fault == Fault::Fragment {
            libc::ENOMEM
        } else {
            libc::ENOSPC
        };
        assert_eq!(draw.result.status(), Status::Failed(errno));
        assert_eq!(
            draw.result.export().unwrap_err().raw_os_error(),
            Some(errno)
        );
        if let Some(vt) = queue.first_mut() {
            assert!(draw.target.image_read().is_err());
            assert!(vt.advance_with(export, |_| Ok(Status::Success), ready));
        }
        draw.target.begin_image_write(None).unwrap().complete();
        assert!(!draw.d.is_lost());
    }
}
