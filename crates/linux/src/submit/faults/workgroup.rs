//! Fault-inject the ordinary JS1 transfer lease used for WLS jobs.
use super::*;

fn accepted(device: &Device, first: u32, guarded: bool) -> Pending {
    let mut job = pending(device, vec![]);
    // Sorted GEM handles for destination, job, shader, WLS and optional sink.
    job.buffers = (first..first + 4 + u32::from(guarded))
        .map(|handle| Buffer::retirement_fixture_at(device, handle))
        .collect();
    job.leases = ImageUse::Transfer(&job.buffers[0], None).reserve().unwrap();
    job.leases.accepted();
    job
}

#[test]
fn private_local_storage_and_optional_sink_retire_together_after_the_actual_stop() {
    for guarded in [false, true] {
        for status in [
            Status::Success,
            Status::Failed(libc::ECANCELED),
            Status::Unknown,
        ] {
            let device = fixture();
            let mut job = accepted(&device, 1, guarded);
            let dst = job.buffers[0].clone();
            let pins: Vec<_> = job.buffers[1..]
                .iter()
                .map(|b| Arc::downgrade(&b.0))
                .collect();
            assert!(!job.advance_with(export, |_| Ok(Status::Active), ready));
            if status == Status::Unknown {
                assert!(!job.advance_with(export, |_| Ok(Status::Unknown), |_| false));
                assert_eq!(job.fence.status(), Status::Unknown);
            }
            assert!(pins.iter().all(|b| b.strong_count() == 1));
            assert!(dst.image_read().is_err());
            assert!(job.advance_with(export, |_| Ok(status), ready));
            assert!(pins.iter().all(|b| b.strong_count() == 0));
            assert_eq!(job.fence.status(), status);
            assert_eq!(dst.image_failed(), status != Status::Success);
        }
    }
}

#[test]
fn independent_jobs_keep_separate_wls_on_cancellation_and_device_loss() {
    for error in [libc::ECANCELED, libc::EIO] {
        let mut device = fixture();
        let limits = crate::records::workgroup::Limits::query(device.info(), |_| Ok(0));
        Arc::get_mut(&mut device.0).unwrap().workgroup = limits;
        assert_eq!(device.workgroup_limit(), 64);
        let mut failed = accepted(&device, 1, false);
        let mut other = accepted(&device, 5, true);
        let failed_wls = Arc::downgrade(&failed.buffers[3].0);
        let other_wls = Arc::downgrade(&other.buffers[3].0);
        let sink = Arc::downgrade(&other.buffers[4].0);
        let dst = other.buffers[0].clone();
        assert!(failed.advance_with(export, |_| Ok(Status::Failed(error)), ready));
        let lost = error == libc::EIO;
        assert_eq!(device.workgroup_limit(), if lost { 0 } else { 64 });
        assert!(!other.advance_with(export, |_| Ok(Status::Active), ready));
        if lost {
            assert_eq!(other.fence.status(), Status::Failed(libc::ENODEV));
        } else {
            assert_eq!(other.fence.status(), Status::Active);
        }
        assert!(dst.image_read().is_err());
        assert!(failed_wls.upgrade().is_none());
        assert!(other_wls.upgrade().is_some() && sink.upgrade().is_some());
        assert!(other.advance_with(export, |_| Ok(Status::Success), ready));
        assert!(other_wls.upgrade().is_none() && sink.upgrade().is_none());
        assert_eq!(dst.image_failed(), lost);
        assert_eq!(dst.image_read().is_ok(), !lost);
    }
}
