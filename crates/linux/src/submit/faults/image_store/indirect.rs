//! Exercise the observer with multiple readers and outputs while
//! replacing only kernel admission, terminal status, and JM bytes.
use super::*;
use crate::{ImageStoreKernel, ImageStoreSource, IndirectImageResult};
use g31_bifrost::image::Expr;
use std::sync::OnceLock;

fn usage<'a>(
    outputs: &'a [&'a Buffer],
    args: &'a Buffer,
    source: Option<&'a Buffer>,
) -> ImageUse<'a> {
    ImageUse::IndirectImage {
        outputs,
        args,
        source,
    }
}

#[test]
fn busy_reads_and_writes_rollback_every_earlier_reservation() {
    let d = fixture();
    let [a, s, dst, sink] =
        std::array::from_fn(|i| Buffer::retirement_fixture_at(&d, i as u32 + 1));
    let outputs = [&dst, &sink];
    let reserve = || usage(&outputs, &a, Some(&s)).reserve();
    for busy in [&a, &s, &dst, &sink] {
        let write = busy.begin_image_write(None).unwrap();
        assert!(matches!(reserve(),Err(e) if e.kind()==io::ErrorKind::WouldBlock));
        write.complete();
        for b in [&a, &s, &dst, &sink] {
            b.begin_image_write(None).unwrap().complete();
        }
    }
    // Rejected ioctl leaves both outputs valid.
    reserve().unwrap().release(true);
    let alias = a.retirement_alias(&d, 5);
    for source in [Some(&a), Some(&alias), None] {
        let leases = usage(&outputs, &a, source).reserve().unwrap();
        assert!(a.image_read().is_ok() && alias.begin_image_write(None).is_err());
        assert!(dst.image_read().is_err() && sink.image_read().is_err());
        leases.release(true);
        alias.begin_image_write(None).unwrap().complete();
        for b in outputs {
            b.begin_image_write(None).unwrap().complete();
        }
    }
}

#[test]
fn admission_rejects_invalid_command_spans_and_writer_aliases_before_gem_allocation() {
    let d = fixture();
    let dst = Buffer::retirement_fixture_at(&d, 1);
    let args = Buffer::retirement_fixture_at(&d, 2);
    let alias = dst.retirement_alias(&d, 3);
    let foreign = Buffer::retirement_fixture_at(&fixture(), 4);
    let failed = Buffer::retirement_fixture_at(&d, 5);
    drop(failed.begin_image_write(None).unwrap());
    let kernel = ImageStoreKernel::new(&[Expr::Load(0)], [0; 4]).unwrap();
    let invoke = |a: &Buffer, off, s: &Buffer| {
        d.dispatch_image_indirect(
            &kernel,
            [4, 2],
            &[],
            Some(ImageStoreSource {
                buffer: s,
                offset: 0,
                size: [1, 1],
                stride: 4,
            }),
            &dst,
            0,
            [13, 7],
            64,
            a,
            off,
            &[],
        )
    };
    for (a, off, s) in [
        (&dst, 0, &args),
        (&alias, 0, &args),
        (&foreign, 0, &args),
        (&failed, 0, &args),
        (&args, 1, &args),
        (&args, 4088, &args),
        (&args, u64::MAX - 3, &args),
        (&args, 0, &alias),
    ] {
        assert!(matches!(invoke(a,off,s),Err(e) if e.kind()==io::ErrorKind::InvalidInput));
        assert_eq!(d.0.image_scratch.load(Ordering::Acquire), 0);
        dst.begin_image_write(None).unwrap().complete();
        args.begin_image_write(None).unwrap().complete();
    }
    d.0.lost.store(true, Ordering::Release);
    assert!(matches!(invoke(&args,0,&args),Err(e) if e.raw_os_error()==Some(libc::ENODEV)));
}

#[test]
fn publication_requires_successful_predecessor_fence_and_private_audit() {
    for outcome in [
        Status::Success,
        Status::Unknown,
        Status::Failed(libc::ECANCELED),
    ] {
        for observed in [Some(true), Some(false), None] {
            let d = fixture();
            let mut first = pending(&d, vec![]);
            let mut job = pending(&d, vec![first.fence.clone()]);
            let bo: [Buffer; 8] =
                std::array::from_fn(|i| Buffer::retirement_fixture_at(&d, i as u32 + 1));
            let [_, _, _, _, dst, sink, args, src] = &bo;
            let outputs = [dst, sink];
            job.buffers = bo.to_vec();
            job.leases = usage(&outputs, args, Some(src)).reserve().unwrap();
            job.leases.accepted();
            let state = Arc::new(OnceLock::new());
            let token = IndirectImageResult::new(&job.fence, state.clone());
            let returned = state.clone();
            let during = IndirectImageResult::new(&job.fence, state.clone());
            let pins = [args.clone(), src.clone(), dst.clone(), sink.clone()];
            job.leases.check = Some(Box::new(move || {
                assert_eq!(outcome, Status::Success);
                for reader in &pins[..2] {
                    assert!(reader.image_read().is_ok() && reader.begin_image_write(None).is_err());
                }
                for writer in &pins[2..] {
                    assert!(writer.image_read().is_err());
                }
                returned
                    .set(observed.ok_or_else(|| invalid("bad job header"))?)
                    .unwrap();
                assert_eq!(
                    during.executed().unwrap_err().kind(),
                    io::ErrorKind::WouldBlock
                );
                Ok(())
            }));
            let weak = bo.each_ref().map(|b| Arc::downgrade(&b.0));
            assert!(!job.advance_with(export, |_| Ok(Status::Success), ready));
            assert!(state.get().is_none());
            for reader in [args, src] {
                assert!(reader.begin_image_write(None).is_err());
            }
            for writer in outputs {
                assert!(writer.image_read().is_err());
            }
            assert!(first.advance_with(export, |_| Ok(outcome), ready));
            assert!(job.advance_with(export, |_| unreachable!(), ready));
            let ok = outcome == Status::Success && observed.is_some();
            assert_eq!(job.fence.wait(Duration::ZERO).is_ok(), ok);
            assert_eq!(token.executed().ok(), if ok { observed } else { None });
            assert_eq!(
                d.is_lost(),
                outcome == Status::Success && observed.is_none()
            );
            for writer in outputs {
                assert_eq!(writer.image_failed(), !ok);
            }
            for reader in [args, src] {
                reader.begin_image_write(None).unwrap().complete();
            }
            drop(bo);
            assert!(weak.iter().all(|b| b.upgrade().is_none()));
        }
    }
}

#[test]
fn late_device_loss_overrides_an_already_decoded_result() {
    let d = fixture();
    let [args, src, dst] = std::array::from_fn(|i| Buffer::retirement_fixture_at(&d, i as u32 + 1));
    let mut job = pending(&d, vec![]);
    job.leases = usage(&[&dst], &args, Some(&src)).reserve().unwrap();
    job.leases.accepted();
    let state = Arc::new(OnceLock::new());
    let token = IndirectImageResult::new(&job.fence, state.clone());
    let lost = d.clone();
    job.leases.check = Some(Box::new(move || {
        state.set(true).unwrap();
        lost.0.lost.store(true, Ordering::Release);
        Ok(())
    }));
    assert!(job.advance_with(export, |_| Ok(Status::Success), ready));
    assert_eq!(
        token.executed().unwrap_err().raw_os_error(),
        Some(libc::ENODEV)
    );
    assert!(dst.image_failed());
    for b in [&args, &src] {
        b.begin_image_write(None).unwrap().complete();
    }
}

#[test]
fn unobservable_job_keeps_all_pins_until_the_kernel_reports_stopped() {
    let d = fixture();
    let mut job = pending(&d, vec![]);
    let bo: [Buffer; 4] = std::array::from_fn(|i| Buffer::retirement_fixture_at(&d, i as u32 + 1));
    let [args, src, dst, sink] = &bo;
    job.buffers = bo.to_vec();
    job.leases = usage(&[dst, sink], args, Some(src)).reserve().unwrap();
    job.leases.accepted();
    job.leases.check = Some(Box::new(|| panic!("unknown job must skip audit")));
    let weak = bo.each_ref().map(|b| Arc::downgrade(&b.0));
    drop(bo);
    assert!(!job.advance_with(export, |_| Ok(Status::Unknown), |_| false));
    assert!(weak.iter().all(|b| b.upgrade().is_some()));
    assert!(job.advance_with(export, |_| unreachable!(), ready));
    assert!(weak.iter().all(|b| b.upgrade().is_none()));
}
