//! Inject acceptance and observer faults at the exact same transition as the
//! real JS1 submit. No GPU operations or emulated memory effects occur here.
use super::*;
use crate::visibility::{Phase, sequence};

fn accept(d: &Device, phase: Phase, dst: &Buffer, deps: &[&Fence], usage: ImageUse<'_>) -> Pending {
    let mut job = pending(d, deps.iter().map(|f| (*f).clone()).collect());
    let base = if phase == Phase::First { 10 } else { 20 };
    job.buffers = vec![
        Buffer::retirement_fixture_at(d, base),
        Buffer::retirement_fixture_at(d, base + 1),
        dst.clone(),
    ];
    job.leases = usage.reserve().unwrap();
    job.leases.accepted();
    job
}

fn pair(d: &Device, dst: &Buffer, inputs: &[&Fence]) -> (Fence, Pending, Pending) {
    let mut jobs = Vec::new();
    let result = sequence(dst, inputs, |phase, deps, usage| {
        if phase == Phase::First {
            assert!(jobs.is_empty());
        } else {
            assert_eq!(jobs.len(), 1);
        }
        let job = accept(d, phase, dst, deps, usage);
        let fence = job.fence.clone();
        jobs.push(job);
        Ok(fence)
    })
    .unwrap();
    let [a, b]: [Pending; 2] = jobs.try_into().ok().unwrap();
    assert_eq!(
        a.deps.iter().map(Fence::id).collect::<Vec<_>>(),
        inputs.iter().map(|f| f.id()).collect::<Vec<_>>()
    );
    assert_eq!(b.deps.len(), 1);
    assert_eq!(b.deps[0].id(), a.fence.id());
    assert_eq!(result.id(), b.fence.id());
    (result, a, b)
}

fn busy(dst: &Buffer) {
    assert!(matches!(dst.image_read(),Err(e) if e.kind()==io::ErrorKind::WouldBlock));
    assert!(matches!(dst.begin_image_write(None),Err(e) if e.kind()==io::ErrorKind::WouldBlock));
}

#[test]
fn initial_rejection_rolls_back_but_rejected_suffix_cannot_publish_a_prefix() {
    let d = fixture();
    let dst = Buffer::retirement_fixture_at(&d, 3);
    let reader = dst.image_read().unwrap();
    assert!(sequence(&dst, &[], |_, _, _| unreachable!()).is_err());
    drop(reader);
    let refused = sequence(&dst, &[], |phase, _, usage| {
        assert_eq!(phase, Phase::First);
        usage.reserve()?.release(true); // ioctl rejected, no accepted()
        Err(io::ErrorKind::WouldBlock.into())
    });
    assert!(refused.is_err());
    dst.begin_image_write(None).unwrap().complete();

    for already_done in [true, false] {
        for before_ioctl in [true, false] {
            let dst = Buffer::retirement_fixture_at(&d, 4);
            let mut submitted = None;
            let mut attempts = Vec::new();
            let failed = sequence(&dst, &[], |phase, deps, usage| {
                attempts.push(phase);
                busy(&dst);
                if phase == Phase::First {
                    let mut a = accept(&d, phase, &dst, deps, usage);
                    if already_done {
                        assert!(a.advance_with(export, |_| Ok(Status::Success), ready));
                    }
                    let fence = a.fence.clone();
                    submitted = Some(a);
                    return Ok(fence);
                }
                assert_eq!(deps[0].id(), submitted.as_ref().unwrap().fence.id());
                if !before_ioctl {
                    usage.reserve()?.release(true);
                }
                Err(io::ErrorKind::WouldBlock.into())
            });
            assert!(failed.is_err());
            assert_eq!(attempts, [Phase::First, Phase::Final]);
            if !already_done {
                busy(&dst);
                assert!(
                    submitted
                        .unwrap()
                        .advance_with(export, |_| Ok(Status::Success), ready)
                );
            }
            assert!(dst.image_failed());
        }
    }
}

#[test]
fn final_success_depends_on_both_observations_and_every_incoming_fence() {
    let failed = Status::Failed(libc::ECANCELED);
    let ok = Status::Success;
    for (pre, head, tail) in [
        (ok, ok, ok),
        (failed, ok, ok),
        (ok, failed, ok),
        (ok, ok, failed),
    ] {
        let d = fixture();
        let dst = Buffer::retirement_fixture_at(&d, 3);
        let mut earlier = pending(&d, vec![]);
        let ready_input = test_fence(&d, ok);
        let (result, mut first, mut last) = pair(&d, &dst, &[&earlier.fence, &ready_input]);
        let pins: Vec<_> = first.buffers[..2]
            .iter()
            .chain(&last.buffers[..2])
            .map(|b| Arc::downgrade(&b.0))
            .collect();
        assert!(result.wait(Duration::ZERO).is_err());
        busy(&dst);
        // The observer may report completion out of insertion order.
        assert!(!last.advance_with(export, |_| Ok(tail), ready));
        assert!(!first.advance_with(export, |_| Ok(head), ready));
        assert_eq!(result.status(), Status::Active);
        assert!(pins.iter().all(|w| w.strong_count() > 0));
        assert!(earlier.advance_with(export, |_| Ok(pre), ready));
        assert!(first.advance_with(|_| unreachable!(), |_| unreachable!(), ready));
        assert!(pins[..2].iter().all(|w| w.strong_count() == 0));
        assert!(pins[2..].iter().all(|w| w.strong_count() > 0));
        busy(&dst);
        assert!(last.advance_with(|_| unreachable!(), |_| unreachable!(), ready));
        assert!(pins.iter().all(|w| w.strong_count() == 0));
        let good = (pre, head, tail) == (ok, ok, ok);
        assert_eq!(result.status(), if good { ok } else { failed });
        assert_eq!(dst.image_failed(), !good);
        assert_eq!(dst.image_read().is_ok(), good);
    }
}

#[test]
fn unknown_completion_quarantines_either_half_until_it_really_stops() {
    for lost in [Phase::First, Phase::Final] {
        let d = fixture();
        let dst = Buffer::retirement_fixture_at(&d, 3);
        let (result, mut first, mut last) = pair(&d, &dst, &[]);
        let unknown = if lost == Phase::First {
            assert!(!first.advance_with(export, |_| Ok(Status::Unknown), |_| false));
            assert!(last.advance_with(export, |_| Ok(Status::Success), ready));
            first
        } else {
            assert!(first.advance_with(export, |_| Ok(Status::Success), ready));
            assert!(!last.advance_with(export, |_| Ok(Status::Unknown), |_| false));
            last
        };
        assert_eq!(result.status(), Status::Unknown);
        busy(&dst);
        let mut job = unknown;
        assert!(job.advance_with(|_| unreachable!(), |_| unreachable!(), ready));
        assert!(dst.image_failed());
    }
}

#[test]
fn protected_compute_scratch_follows_each_accepted_job_until_retirement() {
    for outcome in [
        Status::Success,
        Status::Failed(libc::ECANCELED),
        Status::Failed(libc::EIO),
        Status::Unknown,
    ] {
        let d = fixture();
        let dst = Buffer::retirement_fixture_at(&d, 3);
        // The sink is private to the job. It does not take a lease from
        // the application or share storage with the other phase.
        let mut jobs = Vec::new();
        let mut pins = Vec::new();
        let result = sequence(&dst, &[], |phase, deps, usage| {
            let mut job = accept(&d, phase, &dst, deps, usage);
            let scratch = Buffer::retirement_fixture_at(&d, 30 + jobs.len() as u32);
            pins.push(Arc::downgrade(&scratch.0));
            job.buffers.push(scratch);
            let fence = job.fence.clone();
            jobs.push(job);
            Ok(fence)
        })
        .unwrap();
        let [mut head, mut tail]: [Pending; 2] = jobs.try_into().ok().unwrap();
        assert!(!tail.advance_with(export, |_| Ok(Status::Success), ready));
        assert!(pins.iter().all(|p| p.strong_count() == 1));
        if outcome == Status::Unknown {
            assert!(!head.advance_with(export, |_| Ok(Status::Unknown), |_| false));
            assert!(tail.advance_with(|_| unreachable!(), |_| unreachable!(), ready));
            assert_eq!(pins[1].strong_count(), 0);
            assert_eq!(pins[0].strong_count(), 1);
            busy(&dst);
            assert!(head.advance_with(|_| unreachable!(), |_| unreachable!(), ready));
        } else {
            assert!(head.advance_with(export, |_| Ok(outcome), ready));
            assert_eq!(pins[0].strong_count(), 0);
            assert_eq!(pins[1].strong_count(), 1);
            busy(&dst);
            assert!(tail.advance_with(|_| unreachable!(), |_| unreachable!(), ready));
        }
        // A fatal head fault marks the device lost before polling the tail.
        assert_eq!(d.is_lost(), outcome == Status::Failed(libc::EIO));
        assert_eq!(
            result.status(),
            if d.is_lost() {
                Status::Failed(libc::ENODEV)
            } else {
                outcome
            }
        );
        assert_eq!(dst.image_failed(), outcome != Status::Success);
        assert!(pins.iter().all(|p| p.strong_count() == 0));
    }
}

#[test]
fn observer_loss_after_acceptance_cannot_unlock_or_validate_the_ssbo() {
    for lost in [Phase::First, Phase::Final] {
        let d = fixture();
        let dst = Buffer::retirement_fixture_at(&d, 3);
        let (service, rx) = manual_service(&d);
        drop(rx);
        let result = sequence(&dst, &[], |phase, deps, usage| {
            let mut job = accept(&d, phase, &dst, deps, usage);
            let fence = job.fence.clone();
            if phase == lost {
                service.enqueue(job)?;
            } else {
                assert_eq!(phase, Phase::First);
                assert!(job.advance_with(export, |_| Ok(Status::Success), ready));
            }
            Ok(fence)
        });
        assert!(result.is_err() && d.is_lost());
        busy(&dst);
        let mut abandoned = service.quarantine.0.lock().unwrap();
        assert_eq!(abandoned.len(), 1);
        assert_eq!(abandoned[0].fence.status(), Status::Unknown);
        assert_eq!(abandoned[0].buffers.len(), 3);
        // Only this test knows there was no real kernel execution.
        abandoned.clear();
        assert!(dst.image_failed());
    }
}

fn occupy(service: &Progress, count: usize) -> Vec<Permit> {
    (0..count)
        .map(|_| Permit::take(&service.count).unwrap())
        .collect()
}

#[test]
fn one_free_slot_refuses_both_jobs_before_allocating_or_publishing() {
    let d = fixture();
    let (service, rx) = manual_service(&d);
    let held = occupy(&service, 127);
    let dst = Buffer::retirement_fixture_at(&d, 3);
    for producer in [false, true] {
        // A real syncobj or GEM allocation on the inert fixture would return
        // ENOTTY. The public entry point must reject this at capacity first.
        let result = d.dispatch_visibility(
            producer,
            crate::Dispatch1D::new(1, 7).unwrap(),
            &dst,
            0,
            [1, 2, 3],
            &[],
        );
        assert_eq!(result.unwrap_err().kind(), io::ErrorKind::WouldBlock);
        let protected = d.dispatch_robust(
            crate::RobustProgram::Visibility(producer, [1, 2, 3]),
            crate::Dispatch1D::new(1, 7).unwrap(),
            &dst,
            0,
            7,
            &[],
        );
        assert_eq!(protected.unwrap_err().kind(), io::ErrorKind::WouldBlock);
        assert_eq!(service.count.load(Ordering::Acquire), 127);
        assert!(matches!(rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
        dst.begin_image_write(None).unwrap().complete();
    }
    let last = Permit::take(&service.count).unwrap();
    assert_eq!(service.count.load(Ordering::Acquire), 128);
    drop((held, last));
    assert_eq!(service.count.load(Ordering::Acquire), 0);
}

#[test]
fn reservation_failure_releases_every_permit_syncobj_and_spare_fd() {
    let d = fixture();
    let (service, _rx) = manual_service(&d);
    let held = occupy(&service, 126);
    // Fail at each of the four fallible steps (two syncobjs and two fds).
    for fail in 0..4 {
        let mut attempt = 0;
        let mut signals = Vec::new();
        let mut peers = Vec::new();
        let result = Reservation::pair(&service.count, |permit| {
            assert_eq!(service.count.load(Ordering::Acquire), 128);
            assert!(Permit::take(&service.count).is_err());
            if attempt == fail {
                return Err(io::Error::from_raw_os_error(libc::ENOMEM));
            }
            attempt += 1;
            let fence = test_fence(&d, Status::Active);
            signals.push(Arc::downgrade(&fence.0));
            if attempt == fail {
                return Err(io::Error::from_raw_os_error(libc::EMFILE));
            }
            attempt += 1;
            let (a, b) = UnixStream::pair()?;
            b.set_nonblocking(true)?;
            peers.push(b);
            Ok(Reservation {
                permit,
                fence,
                spare: a.into(),
            })
        });
        let err = result.err().unwrap();
        assert_eq!(
            err.raw_os_error(),
            Some(if fail % 2 == 0 {
                libc::ENOMEM
            } else {
                libc::EMFILE
            })
        );
        assert_eq!(service.count.load(Ordering::Acquire), 126);
        assert!(signals.iter().all(|s| s.strong_count() == 0));
        for mut peer in peers {
            assert_eq!(peer.read(&mut [0u8]).unwrap(), 0);
        }
    }
    drop(held);
    assert_eq!(service.count.load(Ordering::Acquire), 0);
}

#[test]
fn exactly_two_slots_transfer_independently_to_pending_and_rollback() {
    let d = fixture();
    let (service, _rx) = manual_service(&d);
    let held = occupy(&service, 126);
    for reject in [Some(Phase::First), Some(Phase::Final), None] {
        let dst = Buffer::retirement_fixture_at(&d, 3);
        let mut jobs = Vec::new();
        let result = {
            let mut slots = Reservation::pair(&service.count, |permit| {
                Ok(Reservation {
                    permit,
                    fence: test_fence(&d, Status::Active),
                    spare: d.0.fd.as_fd().try_clone_to_owned()?,
                })
            })
            .unwrap()
            .into_iter();
            sequence(&dst, &[], |phase, waits, usage| {
                assert_eq!(service.count.load(Ordering::Acquire), 128);
                assert!(Permit::take(&service.count).is_err());
                let slot = slots.next().unwrap();
                let deps = waits.iter().map(|f| (*f).clone()).collect();
                let (mut job, _spare) = slot.pending(deps, vec![dst.clone()]);
                job.leases = usage.reserve()?;
                if reject == Some(phase) {
                    job.leases.release(true);
                    return Err(io::Error::from_raw_os_error(libc::EIO));
                }
                job.leases.accepted();
                let fence = job.fence.clone();
                jobs.push(job);
                Ok(fence)
            })
        };
        assert_eq!(result.is_ok(), reject.is_none());
        assert_eq!(service.count.load(Ordering::Acquire), 126 + jobs.len());
        for mut job in jobs {
            busy(&dst);
            let count = service.count.load(Ordering::Acquire);
            assert!(job.advance_with(export, |_| Ok(Status::Success), ready));
            drop(job);
            assert_eq!(service.count.load(Ordering::Acquire), count - 1);
        }
        assert_eq!(service.count.load(Ordering::Acquire), 126);
        assert_eq!(dst.image_failed(), reject == Some(Phase::Final));
    }
    drop(held);
    assert_eq!(service.count.load(Ordering::Acquire), 0);
}
