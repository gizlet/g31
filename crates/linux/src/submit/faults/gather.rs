//! Hold the exclusive scratch lease through postflight. All file
//! handles in these tests belong to inert UnixStream pairs.
use super::*;

#[test]
fn loss_before_or_during_the_writeback_check_cannot_publish_success() {
    for (before, malformed) in [(true, false), (false, false), (false, true)] {
        let d = fixture();
        let source = Buffer::retirement_fixture_at(&d, 1);
        let scratch = Buffer::retirement_fixture_at(&d, 2);
        let writer = RenderWrite::reserve(&scratch).unwrap();
        let mut job = pending(&d, vec![]);
        job.buffers = vec![source.clone(), scratch.clone()];
        job.leases = ImageUse::Gather(SampleReads::acquire(&[&source]).unwrap(), writer.clone())
            .reserve()
            .unwrap();
        let lost = d.clone();
        let output = scratch.clone();
        job.leases.check = Some(Box::new(move || {
            assert!(!before, "postflight should be skipped after loss");
            output.read_with(0, &mut [], Some(writer.guard()?))?;
            lost.0.lost.store(true, Ordering::Release);
            if malformed {
                Err(invalid("corrupt postflight"))
            } else {
                Ok(())
            }
        }));
        job.leases.accepted();
        assert!(job.advance_with(
            export,
            |_| {
                if before {
                    d.0.lost.store(true, Ordering::Release);
                }
                Ok(Status::Success)
            },
            ready
        ));
        assert!(d.is_lost());
        let reason = if malformed { libc::EIO } else { libc::ENODEV };
        assert_eq!(job.fence.status(), Status::Failed(reason));
        assert_eq!(
            job.fence.wait(Duration::ZERO).unwrap_err().raw_os_error(),
            Some(reason)
        );
        assert!(scratch.image_failed());
        assert!(scratch.image_read().is_err());
        source.begin_image_write(None).unwrap().complete();
    }
}

#[test]
fn gather_keeps_both_inputs_readable_but_scratch_unpublished_through_audit() {
    for success in [false, true] {
        let d = fixture();
        let indices = Buffer::retirement_fixture_at(&d, 1);
        let vertices = Buffer::retirement_fixture_at(&d, 2);
        let scratch = Buffer::retirement_fixture_at(&d, 3);
        let writer = RenderWrite::reserve(&scratch).unwrap();
        let reads = SampleReads::acquire(&[&indices, &vertices]).unwrap();
        let mut job = pending(&d, vec![]);
        job.buffers = vec![indices.clone(), vertices.clone(), scratch.clone()];
        job.leases = ImageUse::Gather(reads, writer.clone()).reserve().unwrap();
        let output = scratch.clone();
        let src = indices.clone();
        job.leases.check = Some(Box::new(move || {
            // Exercise authorization and range gates without a real map.
            let own = Some(writer.guard()?);
            assert!(output.read(0, &mut []).is_err());
            output.read_with(0, &mut [], own)?;
            assert!(output.read_with(u64::MAX, &mut [], own).is_err());
            assert!(src.read_with(0, &mut [], own).is_err());
            if success {
                Ok(())
            } else {
                Err(invalid("bad gather guard"))
            }
        }));
        job.leases.accepted();
        assert!(!job.advance_with(export, |_| Ok(Status::Active), ready));
        assert!(indices.image_read().is_ok() && vertices.image_read().is_ok());
        assert!(
            indices.begin_image_write(None).is_err() && vertices.begin_image_write(None).is_err()
        );
        assert!(scratch.image_read().is_err());
        assert!(job.advance_with(export, |_| Ok(Status::Success), ready));
        assert_eq!(job.fence.status() == Status::Success, success);
        assert_eq!(scratch.image_read().is_ok(), success);
        assert_eq!(d.is_lost(), !success);
        indices.begin_image_write(None).unwrap().complete();
        vertices.begin_image_write(None).unwrap().complete();
    }
}

#[test]
fn gather_rejection_rolls_back_but_unknown_completion_keeps_the_output_pinned() {
    let d = fixture();
    let source = Buffer::retirement_fixture_at(&d, 1);
    let scratch = Buffer::retirement_fixture_at(&d, 2);
    let reserve = || {
        ImageUse::Gather(
            SampleReads::acquire(&[&source]).unwrap(),
            RenderWrite::reserve(&scratch).unwrap(),
        )
        .reserve()
        .unwrap()
    };
    reserve().release(true);
    scratch.begin_image_write(None).unwrap().complete();
    source.begin_image_write(None).unwrap().complete();
    let mut job = pending(&d, vec![]);
    job.buffers.push(scratch.clone());
    job.leases = reserve();
    job.leases.check = Some(Box::new(|| panic!("unconfirmed marker examined")));
    job.leases.accepted();
    assert!(!job.advance_with(export, |_| Ok(Status::Unknown), |_| false));
    assert!(scratch.image_read().is_err());
    assert!(source.begin_image_write(None).is_err());
    assert!(job.advance_with(export, |_| unreachable!(), ready));
    assert!(scratch.image_failed());
    source.begin_image_write(None).unwrap().complete();
}
