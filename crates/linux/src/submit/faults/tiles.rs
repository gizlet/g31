//! Model acceptance of a single JS1 followed by independently retired JS0
//! rows. A final sync_file observation is not itself a successful frame.
use super::*;

#[test]
fn fragment_rows_keep_shared_storage_and_propagate_every_prefix() {
    for failure in [None, Some(0), Some(1), Some(2), Some(3)] {
        let d = fixture();
        let shared = Buffer::retirement_fixture_at(&d, 10);
        let busy = Arc::downgrade(&shared.0);
        let output = Buffer::retirement_fixture_at(&d, 11);
        let writer = output.begin_image_write(None).unwrap();
        let mut jobs = vec![pending(&d, vec![])];
        jobs[0].buffers.push(shared.clone());
        let mut rows = Vec::new();
        for i in 0..3 {
            let prior = &jobs.last().unwrap().fence;
            let (_, deps) = dependencies(d.id(), &[prior]).unwrap();
            let mut job = pending(&d, deps);
            let bo = Buffer::retirement_fixture_at(&d, i + 20);
            rows.push(Arc::downgrade(&bo.0));
            job.buffers.extend([bo, shared.clone(), output.clone()]);
            job.leases = ImageUse::Fragment {
                samples: SampleReads::default(),
                writer: None,
            }
            .reserve()
            .unwrap();
            job.leases.accepted();
            jobs.push(job);
        }
        drop(shared);
        let last = jobs.last().unwrap().fence.clone();
        let observed = |index| {
            if failure == Some(index) {
                Status::Failed(libc::EINVAL)
            } else {
                Status::Success
            }
        };
        for i in (1..jobs.len()).rev() {
            assert!(!jobs[i].advance_with(export, |_| Ok(observed(i)), ready));
        }
        assert_eq!(last.status(), Status::Active);
        assert!(jobs[0].advance_with(export, |_| Ok(observed(0)), ready));
        for (i, job) in jobs.iter_mut().skip(1).enumerate() {
            assert!(busy.upgrade().is_some());
            assert!(rows[i].upgrade().is_some());
            assert!(output.image_read().is_err());
            assert!(job.advance_with(export, |_| unreachable!(), ready));
            assert!(rows[i].upgrade().is_none());
        }
        assert!(busy.upgrade().is_none());
        if failure.is_some() {
            assert_eq!(last.status(), Status::Failed(libc::EINVAL));
            drop(writer);
            assert!(output.image_failed());
        } else {
            assert_eq!(last.status(), Status::Success);
            writer.complete();
            assert!(output.image_read().is_ok());
        }
    }
}
