//! Validate publication order using the real retirement state machine and
//! private inert BOs. No kernel or physical device participates.
use super::*;
use crate::visibility::Phase;

#[test]
fn rejected_single_consumer_keeps_its_source_pinned_until_the_snapshot_stops() {
    for accepted_by_lease in [false, true] {
        let d = fixture();
        let shared = Buffer::retirement_fixture_at(&d, 1);
        let snapshot = Buffer::retirement_fixture_at(&d, 2);
        let writer = RenderWrite::resolve(&shared, &shared, true).unwrap();
        let mut copy = pending(&d, vec![]);
        copy.buffers = vec![shared.clone(), snapshot.clone()];
        copy.leases = ImageUse::Snapshot(&snapshot, Some(writer.clone()))
            .reserve()
            .unwrap();
        copy.leases.accepted();
        if accepted_by_lease {
            // Consumer ioctl rejection before Leases::accepted.
            ImageUse::Visibility(writer, Phase::Final)
                .reserve()
                .unwrap()
                .release(true);
        } else {
            // Failure while preparing a private descriptor.
            drop(writer);
        }
        assert!(!copy.advance_with(export, |_| Ok(Status::Unknown), |_| false));
        assert!(shared.image_read().is_err());
        assert!(copy.advance_with(export, |_| unreachable!(), ready));
        assert!(snapshot.image_failed());
        assert!(shared.image_read().is_ok());
        shared.begin_image_write(None).unwrap().complete();
    }
}

#[test]
fn a_single_aliased_consumer_waits_for_its_private_command_and_its_own_writeback() {
    for outcome in [
        Status::Success,
        Status::Failed(libc::ECANCELED),
        Status::Unknown,
    ] {
        let d = fixture();
        let shared = Buffer::retirement_fixture_at(&d, 1);
        let private = Buffer::retirement_fixture_at(&d, 2);
        let writer = RenderWrite::resolve(&shared, &shared, true).unwrap();
        let mut copy = pending(&d, vec![]);
        copy.buffers = vec![shared.clone(), private.clone()];
        copy.leases = ImageUse::Snapshot(&private, Some(writer.clone()))
            .reserve()
            .unwrap();
        copy.leases.accepted();
        let mut job = pending(&d, vec![copy.fence.clone()]);
        job.buffers = vec![shared.clone(), private.clone()];
        let pin = Arc::downgrade(&private.0);
        drop(private);
        job.leases = ImageUse::Visibility(writer, Phase::Final)
            .reserve()
            .unwrap();
        job.leases.check = Some(Box::new(move || {
            assert_eq!(outcome, Status::Success);
            Ok(())
        }));
        job.leases.accepted();
        assert!(!job.advance_with(export, |_| Ok(Status::Success), ready));
        if outcome == Status::Unknown {
            assert!(!copy.advance_with(export, |_| Ok(Status::Unknown), |_| false));
            assert!(shared.image_read().is_err());
        }
        assert!(copy.advance_with(export, |_| Ok(outcome), ready));
        assert_eq!(pin.strong_count(), 1);
        assert!(shared.image_read().is_err());
        assert!(job.advance_with(export, |_| unreachable!(), ready));
        assert_eq!(job.fence.status(), outcome);
        assert_eq!(pin.strong_count(), 0);
        assert_eq!(shared.image_failed(), outcome != Status::Success);
    }
}

#[test]
fn a_successful_sync_file_cannot_release_the_output_before_both_job_headers_pass() {
    for valid in [true, false] {
        let d = fixture();
        let source = Buffer::retirement_fixture_at(&d, 1);
        let target = Buffer::retirement_fixture_at(&d, 2);
        let previous = test_fence(&d, Status::Active);
        let mut job = pending(&d, vec![previous.clone()]);
        let done = job.fence.clone();
        job.buffers = (3..=7)
            .map(|n| Buffer::retirement_fixture_at(&d, n))
            .collect();
        let pinned = job
            .buffers
            .iter()
            .map(|b| Arc::downgrade(&b.0))
            .collect::<Vec<_>>();
        job.buffers.extend([source.clone(), target.clone()]);
        job.leases = ImageUse::Transfer(&target, Some(&source))
            .reserve()
            .unwrap();
        let observed = Arc::new(AtomicBool::new(false));
        job.leases.check = Some(Box::new({
            let flag = observed.clone();
            let dst = target.clone();
            let src = source.clone();
            let signal = done.clone();
            move || {
                assert_eq!(signal.status(), Status::Active);
                assert!(dst.image_read().is_err());
                assert!(src.begin_image_write(None).is_err());
                assert!(!flag.swap(true, Ordering::SeqCst));
                if valid {
                    Ok(())
                } else {
                    Err(invalid("malformed consumer writeback"))
                }
            }
        }));
        job.leases.accepted();
        assert!(!job.advance_with(export, |_| Ok(Status::Success), ready));
        assert!(!observed.load(Ordering::SeqCst));
        assert!(pinned.iter().all(|b| b.strong_count() == 1));
        previous.finish(Status::Success);
        assert!(job.advance_with(export, |_| unreachable!(), ready));
        assert!(observed.load(Ordering::SeqCst));
        assert!(pinned.iter().all(|b| b.strong_count() == 0));
        assert_eq!(d.is_lost(), !valid);
        assert_eq!(target.image_failed(), !valid);
        assert_eq!(target.image_read().is_ok(), valid);
        assert_eq!(
            done.status(),
            if valid {
                Status::Success
            } else {
                Status::Failed(libc::EIO)
            }
        );
        source.begin_image_write(None).unwrap().complete();
    }
}

#[test]
fn failed_or_unobservable_jobs_cannot_read_the_private_descriptors() {
    for (previous, current, loss) in [
        (Status::Failed(libc::ECANCELED), Status::Success, false),
        (Status::Success, Status::Failed(libc::EIO), false),
        (Status::Success, Status::Unknown, false),
        (Status::Success, Status::Success, true),
    ] {
        let d = fixture();
        let mut job = pending(&d, vec![test_fence(&d, previous)]);
        let dst = job.buffers[0].clone();
        job.leases = ImageUse::Transfer(&dst, None).reserve().unwrap();
        let hold = Buffer::retirement_fixture_at(&d, 7);
        let weak = Arc::downgrade(&hold.0);
        job.leases.check = Some(Box::new(move || {
            drop(hold);
            panic!("unconfirmed descriptor was read")
        }));
        job.leases.accepted();
        if loss {
            d.0.lost.store(true, Ordering::Release);
        }
        if current == Status::Unknown {
            assert!(!job.advance_with(export, |_| Ok(current), |_| false));
            assert!(dst.image_read().is_err());
            assert_eq!(weak.strong_count(), 1);
        }
        assert!(job.advance_with(export, |_| Ok(current), ready));
        assert_eq!(weak.strong_count(), 0);
        assert!(dst.image_failed());
        assert_ne!(job.fence.status(), Status::Success);
    }
}

#[test]
fn each_visibility_phase_pins_the_snapshot_and_shares_one_user_reservation() {
    for alias in [false, true] {
        for fail_first in [false, true] {
            let d = fixture();
            let dst = Buffer::retirement_fixture_at(&d, 1);
            let src = if alias {
                dst.clone()
            } else {
                Buffer::retirement_fixture_at(&d, 2)
            };
            let snapshot = Buffer::retirement_fixture_at(&d, 3);
            let writer = RenderWrite::resolve(&src, &dst, alias).unwrap();
            let mut copy = pending(&d, vec![]);
            copy.leases = ImageUse::Snapshot(&snapshot, Some(writer.clone()))
                .reserve()
                .unwrap();
            copy.leases.accepted();
            let mut head = pending(&d, vec![copy.fence.clone()]);
            head.buffers.push(snapshot.clone());
            head.leases = ImageUse::Visibility(writer.clone(), Phase::First)
                .reserve()
                .unwrap();
            head.leases.check = Some(Box::new(move || {
                if fail_first {
                    Err(invalid("first phase failed"))
                } else {
                    Ok(())
                }
            }));
            head.leases.accepted();
            let mut tail = pending(&d, vec![head.fence.clone()]);
            tail.buffers.push(snapshot.clone());
            tail.leases = ImageUse::Visibility(writer, Phase::Final)
                .reserve()
                .unwrap();
            tail.leases.check = Some(Box::new(move || {
                assert!(!fail_first);
                Ok(())
            }));
            tail.leases.accepted();
            let weak = Arc::downgrade(&snapshot.0);
            drop(snapshot);
            assert!(!tail.advance_with(export, |_| Ok(Status::Success), ready));
            assert!(copy.advance_with(export, |_| Ok(Status::Success), ready));
            assert!(head.advance_with(export, |_| Ok(Status::Success), ready));
            assert_eq!(weak.strong_count(), 1);
            assert!(dst.image_read().is_err());
            assert!(src.begin_image_write(None).is_err());
            assert!(tail.advance_with(export, |_| unreachable!(), ready));
            assert_eq!(weak.strong_count(), 0);
            assert_eq!(tail.fence.status() == Status::Success, !fail_first);
            assert_eq!(dst.image_failed(), fail_first);
            if !alias {
                src.begin_image_write(None).unwrap().complete();
            }
        }
    }
}

#[test]
fn an_indirect_failure_invalidates_the_destination_but_not_read_only_inputs() {
    for alias in 0..3 {
        let device = fixture();
        let dst = Buffer::retirement_fixture_at(&device, 2);
        let src = Buffer::retirement_fixture_at(&device, 3);
        let args = match alias {
            1 => src.retirement_alias(&device, 4),
            2 => dst.retirement_alias(&device, 4),
            _ => Buffer::retirement_fixture_at(&device, 4),
        };
        let leases = ImageUse::AddressTransfer(&dst, Some(&src), &args)
            .reserve()
            .unwrap();
        assert!(dst.image_read().is_err());
        assert!(src.image_read().is_ok());
        assert!(args.begin_image_write(None).is_err());
        leases.release(false);
        assert!(dst.image_failed());
        assert!(!src.image_failed());
        assert_eq!(args.image_failed(), alias == 2);
        src.begin_image_write(None).unwrap().complete();
    }
}

#[test]
fn an_address_argument_lease_is_deduplicated_across_existing_write_domains() {
    let device = fixture();
    let first = Buffer::retirement_fixture_at(&device, 2);
    let second = Buffer::retirement_fixture_at(&device, 3);
    let other = Buffer::retirement_fixture_at(&device, 4);
    let alias = first.retirement_alias(&device, 5);
    let writers = [&first, &second];
    for args in [&first, &alias, &other] {
        let leases = ImageUse::AddressWithReader(&writers, args)
            .reserve()
            .unwrap();
        assert!(args.begin_image_write(None).is_err());
        assert!(first.image_read().is_err());
        assert!(second.image_read().is_err());
        assert_eq!(args.image_read().is_ok(), !first.shares_image(args));
        leases.release(true);
        first.begin_image_write(None).unwrap().complete();
        second.begin_image_write(None).unwrap().complete();
        other.begin_image_write(None).unwrap().complete();
    }
    let blocked = second.image_read().unwrap();
    assert!(
        ImageUse::AddressWithReader(&writers, &other)
            .reserve()
            .is_err()
    );
    first.begin_image_write(None).unwrap().complete();
    other.begin_image_write(None).unwrap().complete();
    drop(blocked);
}

#[test]
fn scatter_commands_cannot_be_consumed_until_the_predecessor_and_private_audit_pass() {
    use Status::{Failed, Success, Unknown};
    for (prior, observed, audit, expected) in [
        (Success, Success, true, Success),
        (Success, Success, false, Failed(libc::EIO)),
        (
            Failed(libc::ECANCELED),
            Success,
            true,
            Failed(libc::ECANCELED),
        ),
        (
            Success,
            Failed(libc::ECANCELED),
            true,
            Failed(libc::ECANCELED),
        ),
        (Success, Unknown, true, Unknown),
    ] {
        let d = fixture();
        let mut previous = pending(&d, vec![]);
        let mut job = pending(&d, vec![previous.fence.clone()]);
        job.buffers = (1..=4)
            .map(|id| Buffer::retirement_fixture_at(&d, id))
            .collect();
        let ssbo = job.buffers[0].clone();
        let alias = ssbo.retirement_alias(&d, 5);
        let pins: Vec<_> = job.buffers[1..]
            .iter()
            .map(|b| Arc::downgrade(&b.0))
            .collect();
        let reserve = || ImageUse::Transfer(&ssbo, None).reserve();
        let read = alias.image_read().unwrap();
        assert!(reserve().is_err());
        drop(read);
        // An ioctl rejection must leave the original stream usable.
        reserve().unwrap().release(true);
        assert!(alias.image_read().is_ok());
        job.leases = reserve().unwrap();
        let view = alias.clone();
        job.leases.check = Some(Box::new(move || {
            assert_eq!((prior, observed), (Success, Success));
            assert!(view.image_read().is_err());
            if audit {
                Ok(())
            } else {
                Err(invalid("corrupted scatter scratch"))
            }
        }));
        job.leases.accepted();
        if observed == Unknown {
            assert!(!job.advance_with(export, |_| Ok(Unknown), |_| false));
        }
        assert!(!job.advance_with(export, |_| Ok(observed), ready));
        assert!(pins.iter().all(|p| p.strong_count() == 1));
        assert!(alias.image_read().is_err());
        assert!(previous.advance_with(export, |_| Ok(prior), ready));
        assert!(job.advance_with(export, |_| unreachable!(), ready));
        assert_eq!(job.fence.status(), expected);
        assert!(pins.iter().all(|p| p.strong_count() == 0));
        assert_eq!(alias.image_read().is_ok(), expected == Success);
        assert_eq!(d.is_lost(), !audit);
    }
}
