//! Image dispatch uses the same multi-output reservation as vertex
//! feedback. Fault injection uses inert file descriptors exclusively.
use super::*;
mod indirect;
mod read;
mod word;

#[test]
fn image_store_releases_both_output_leases_only_after_confirmed_success() {
    for sink in [false, true] {
        for outcome in [
            Status::Success,
            Status::Failed(libc::ECANCELED),
            Status::Unknown,
        ] {
            let d = fixture();
            let mut dep = pending(&d, vec![]);
            let mut job = pending(&d, vec![dep.fence.clone()]);
            let buffers: [Buffer; 4] =
                std::array::from_fn(|i| Buffer::retirement_fixture_at(&d, i as u32 + 1));
            let n = 3 + usize::from(sink);
            let outputs = &buffers.each_ref()[2..n];
            let dst = buffers[2].clone();
            job.buffers = buffers[..n].to_vec();
            job.leases = ImageUse::Feedback(outputs).reserve().unwrap();
            job.leases.accepted();
            let pins = buffers.each_ref().map(|b| Arc::downgrade(&b.0));
            let observer = job.fence.clone();
            drop(observer);
            drop(buffers);
            assert!(!job.advance_with(export, |_| Ok(Status::Active), ready));
            assert!(!job.advance_with(export, |_| Ok(Status::Success), ready));
            for b in &job.buffers[2..] {
                assert!(b.image_read().is_err());
                assert!(b.begin_image_write(None).is_err());
            }
            // Terminal retirement drops all the queue's own BO pins
            // before publishing the fence. Observe separate client pins.
            let observed = job.buffers[2..].to_vec();
            if outcome == Status::Unknown {
                assert!(!dep.advance_with(export, |_| Ok(outcome), |_| false));
                assert!(dst.image_read().is_err());
                assert!(dep.advance_with(export, |_| unreachable!(), ready));
            } else {
                assert!(dep.advance_with(export, |_| Ok(outcome), ready));
            }
            assert!(job.advance_with(export, |_| unreachable!(), ready));
            assert_eq!(job.fence.status(), outcome);
            assert!(job.buffers.is_empty());
            for b in &observed {
                assert_eq!(b.image_failed(), outcome != Status::Success);
                assert_eq!(b.image_read().is_ok(), outcome == Status::Success);
            }
            drop(observed);
            drop(job);
            assert!(pins[0].upgrade().is_none());
            assert!(pins[1].upgrade().is_none());
            assert!(pins[3].upgrade().is_none());
        }
    }
}

#[test]
fn an_unobservable_image_job_still_pins_the_sink_and_destination() {
    let d = fixture();
    let dst = Buffer::retirement_fixture_at(&d, 1);
    let sink = Buffer::retirement_fixture_at(&d, 2);
    let pin = Arc::downgrade(&sink.0);
    let mut job = pending(&d, vec![]);
    job.buffers = vec![dst.clone(), sink.clone()];
    job.leases = ImageUse::Feedback(&[&dst, &sink]).reserve().unwrap();
    job.leases.accepted();
    drop(sink);
    assert!(!job.advance_with(export, |_| Ok(Status::Unknown), |_| false));
    assert!(pin.upgrade().is_some());
    assert!(dst.image_read().is_err());
    assert!(!dst.image_failed());
    assert!(job.advance_with(export, |_| unreachable!(), ready));
    assert!(dst.image_failed());
    drop(job);
    assert!(pin.upgrade().is_none());
}

#[test]
fn rejected_admission_and_busy_private_storage_leave_the_destination_untouched() {
    let d = fixture();
    let dst = Buffer::retirement_fixture_at(&d, 1);
    let sink = Buffer::retirement_fixture_at(&d, 2);
    let reader = sink.image_read().unwrap();
    assert!(ImageUse::Feedback(&[&dst, &sink]).reserve().is_err());
    dst.begin_image_write(None).unwrap().complete();
    drop(reader);
    let mut job = pending(&d, vec![]);
    job.leases = ImageUse::Feedback(&[&dst, &sink]).reserve().unwrap();
    std::mem::take(&mut job.leases).release(true);
    drop(job);
    dst.begin_image_write(None).unwrap().complete();
    sink.begin_image_write(None).unwrap().complete();
}

#[test]
fn sink_pages_share_the_texture_budget_until_terminal_retirement() {
    for outcome in [
        None,
        Some(Status::Success),
        Some(Status::Failed(libc::ECANCELED)),
        Some(Status::Unknown),
    ] {
        let d = fixture();
        let budget = Arc::new(AtomicUsize::new(0));
        let used = || budget.load(Ordering::Acquire);
        let mut dst = Buffer::retirement_fixture_at(&d, 2);
        dst.charge_texture(
            &crate::TextureCharge::reserve(&budget, 8192, 436, 4096).unwrap(),
            None,
        )
        .unwrap();
        assert_eq!(used(), 4096);
        assert!(dst.image_scratch_charge(0).unwrap().is_none());
        assert!(dst.image_scratch_charge(4097).is_err());
        assert_eq!(used(), 4096);
        let (bytes, token) = dst.image_scratch_charge(148).unwrap().unwrap();
        assert_eq!((bytes, used()), (4096, 8192));
        assert_eq!(d.0.image_scratch.load(Ordering::Acquire), 0);
        let mut sink = Buffer::retirement_fixture_at(&d, 3);
        sink.charge_texture(&token, None).unwrap();
        drop(token);
        let pin = Arc::downgrade(&sink.0);
        let mut job = pending(&d, vec![]);
        job.buffers.extend([dst.clone(), sink.clone()]);
        job.leases = ImageUse::Feedback(&[&dst, &sink]).reserve().unwrap();
        drop(sink);
        if let Some(status) = outcome {
            job.leases.accepted();
            assert!(!job.advance_with(export, |_| Ok(Status::Active), ready));
            if status == Status::Unknown {
                assert!(!job.advance_with(export, |_| Ok(Status::Unknown), |_| false));
            }
            assert_eq!(used(), 8192);
            assert!(dst.image_scratch_charge(1).is_err());
            assert!(dst.image_scratch_charge(0).unwrap().is_none());
            assert!(job.advance_with(export, |_| Ok(status), ready));
            assert_eq!(job.fence.status(), status);
        } else {
            std::mem::take(&mut job.leases).release(true);
        }
        drop(job);
        assert_eq!(used(), 4096);
        assert!(pin.upgrade().is_none());
        assert_eq!(
            dst.image_read().is_ok(),
            matches!(outcome, None | Some(Status::Success))
        );
        drop(dst);
        assert_eq!(used(), 0);
    }
}

#[test]
fn uncharged_image_sinks_share_a_page_rounded_file_limit() {
    const LIMIT: usize = 96 << 20;
    for page in [4096, 16384, 65536] {
        let mut d = fixture();
        Arc::get_mut(&mut d.0).unwrap().info.page_size = page;
        let a = Buffer::retirement_fixture_at(&d, 1);
        let b = Buffer::retirement_fixture_at(&d.clone(), 2);
        let used = || d.0.image_scratch.load(Ordering::Acquire);
        let (bytes, first) = a
            .image_scratch_charge(u64::from(page) + 1)
            .unwrap()
            .unwrap();
        assert_eq!(bytes, page * 2);
        assert_eq!(used(), bytes as usize);
        let (_, rest) = b
            .image_scratch_charge((LIMIT - 1 - bytes as usize) as u64)
            .unwrap()
            .unwrap();
        assert_eq!(used(), LIMIT);
        assert!(b.image_scratch_charge(0).unwrap().is_none());
        assert!(a.image_scratch_charge(1).is_err());
        assert!(b.image_scratch_charge(1).is_err());
        let separate = fixture();
        let c = Buffer::retirement_fixture_at(&separate, 1);
        assert!(c.image_scratch_charge(1).is_ok());
        drop((first, rest));
        assert_eq!(used(), 0);
        for size in [(LIMIT + 1) as u64, u64::from(u32::MAX), u64::MAX] {
            assert_eq!(
                a.image_scratch_charge(size).unwrap_err().kind(),
                io::ErrorKind::OutOfMemory
            );
            assert_eq!(used(), 0);
        }
    }
}

#[test]
fn rejected_allocation_refunds_reserved_pages_before_returning() {
    use crate::{ImageStoreGrid, ImageStoreKernel};
    use g31_bifrost::image::Expr;
    let d = fixture();
    let mut dst = Buffer::retirement_fixture_at(&d, 1);
    let budget = Arc::new(AtomicUsize::new(0));
    dst.charge_texture(
        &crate::TextureCharge::reserve(&budget, 256 << 20, 4, 4096).unwrap(),
        None,
    )
    .unwrap();
    let kernel = ImageStoreKernel::new(&[Expr::X], [0; 4]).unwrap();
    let submit = |groups| {
        d.dispatch_image(
            &kernel,
            ImageStoreGrid::new(groups, [4, 2]).unwrap(),
            &[],
            &dst,
            0,
            [1, 1],
            4,
            &[],
        )
    };
    // Over the per-dispatch limit despite an unusually large custom
    // texture budget. No call to the inert file can succeed.
    assert_eq!(
        submit([4096, 1024]).unwrap_err().kind(),
        io::ErrorKind::OutOfMemory
    );
    assert_eq!(budget.load(Ordering::Acquire), 4096);
    assert!(submit([1, 1]).is_err());
    assert_eq!(budget.load(Ordering::Acquire), 4096);
    assert!(dst.image_read().is_ok());
    drop(dst);
    assert_eq!(budget.load(Ordering::Acquire), 0);
}

#[test]
fn recycled_texture_requires_the_original_charge_and_exclusive_idle_storage() {
    let d = fixture();
    let foreign = fixture();
    let budget = Arc::new(AtomicUsize::new(0));
    let mut b = Buffer::batch_fixture(&d, 10, crate::MemoryKind::Data, 4096);
    assert!(!b.reusable_image_store(&d, 4096, &budget));
    let charge = crate::TextureCharge::reserve(&budget, 8192, 4096, 4096).unwrap();
    b.charge_texture(&charge, None).unwrap();
    assert!(!b.reusable_image_store(&d, 4096, &budget));
    drop(charge);
    assert!(b.reusable_image_store(&d, 4096, &budget));
    assert!(!b.private_batch_storage(&d, 4096, crate::MemoryKind::Data));
    assert!(!b.reusable_image_store(&foreign, 4096, &budget));
    assert!(!b.reusable_image_store(&d, 4096, &Arc::default()));
    assert!(!b.reusable_image_store(&d, 8192, &budget));
    let reader = b.image_read().unwrap();
    assert!(!b.reusable_image_store(&d, 4096, &budget));
    drop(reader);
    let writer = b.begin_image_write(None).unwrap();
    assert!(!b.reusable_image_store(&d, 4096, &budget));
    writer.complete();
    let snapshot = b.clone();
    assert!(!b.reusable_image_store(&d, 4096, &budget));
    drop(snapshot);
    let weak = Arc::downgrade(&b.0);
    assert!(!b.reusable_image_store(&d, 4096, &budget));
    drop(weak);
    b.set_utiled(true);
    assert!(!b.reusable_image_store(&d, 4096, &budget));
    b.set_utiled(false);
    assert!(b.reusable_image_store(&d, 4096, &budget));
    assert_eq!(budget.load(Ordering::Acquire), 4096);
    drop(b.begin_image_write(None).unwrap());
    assert!(!b.reusable_image_store(&d, 4096, &budget));
    drop(b);
    assert_eq!(budget.load(Ordering::Acquire), 0);
}
