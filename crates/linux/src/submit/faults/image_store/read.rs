use super::*;
use crate::{ImageStoreGrid, ImageStoreKernel, ImageStoreSource};
use g31_bifrost::image::Expr;

#[test]
fn image_reader_pins_the_source_through_late_failure_without_poisoning_it() {
    for sink in [false, true] {
        for result in [
            Status::Success,
            Status::Failed(libc::ECANCELED),
            Status::Failed(libc::EIO),
            Status::Unknown,
        ] {
            let d = fixture();
            let mut dep = pending(&d, vec![]);
            let mut job = pending(&d, vec![dep.fence.clone()]);
            let src = Buffer::retirement_fixture_at(&d, 1);
            let alias = src.retirement_alias(&d, 9);
            let weak = Arc::downgrade(&src.0);
            let dst = Buffer::retirement_fixture_at(&d, 2);
            let private = Buffer::retirement_fixture_at(&d, 3);
            let outputs = &[&dst, &private][..1 + usize::from(sink)];
            job.leases = ImageUse::AddressWithReader(outputs, &src)
                .reserve()
                .unwrap();
            job.leases.accepted();
            job.buffers.push(src);
            job.buffers.extend(outputs.iter().map(|b| (*b).clone()));
            assert!(alias.image_read().is_ok());
            assert!(alias.begin_image_write(None).is_err());
            if result == Status::Unknown {
                assert!(dep.advance_with(export, |_| Ok(Status::Success), ready));
                assert!(!job.advance_with(export, |_| Ok(result), |_| false));
                assert_eq!(job.fence.status(), Status::Unknown);
            } else {
                assert!(!job.advance_with(export, |_| Ok(Status::Success), ready));
                assert!(dep.advance_with(export, |_| Ok(result), ready));
            }
            assert!(weak.upgrade().is_some());
            assert!(alias.begin_image_write(None).is_err());
            assert!(job.advance_with(export, |_| unreachable!(), ready));
            // A predecessor's I/O failure loses the whole render file.
            let lost = result == Status::Failed(libc::EIO);
            assert_eq!(
                job.fence.status(),
                if lost {
                    Status::Failed(libc::ENODEV)
                } else {
                    result
                }
            );
            assert_eq!(d.is_lost(), lost);
            assert!(weak.upgrade().is_none());
            alias.begin_image_write(None).unwrap().complete();
            assert!(!alias.image_failed());
            assert_eq!(dst.image_failed(), result != Status::Success);
            assert_eq!(private.image_failed(), sink && result != Status::Success);
        }
    }
}

#[test]
fn failed_reservations_drop_source_reads_and_roll_back_both_writers() {
    let d = fixture();
    let src = Buffer::retirement_fixture_at(&d, 1);
    let dst = Buffer::retirement_fixture_at(&d, 2);
    let private = Buffer::retirement_fixture_at(&d, 3);
    let reserve = || ImageUse::AddressWithReader(&[&dst, &private], &src).reserve();
    for busy in [&dst, &private] {
        let reader = busy.image_read().unwrap();
        assert!(reserve().is_err());
        src.begin_image_write(None).unwrap().complete();
        drop(reader);
        dst.begin_image_write(None).unwrap().complete();
        private.begin_image_write(None).unwrap().complete();
    }
    let writer = src.begin_image_write(None).unwrap();
    assert!(matches!(reserve(),Err(e) if e.kind()==io::ErrorKind::WouldBlock));
    writer.complete();
    reserve().unwrap().release(true);
    src.begin_image_write(None).unwrap().complete();
    dst.begin_image_write(None).unwrap().complete();
    private.begin_image_write(None).unwrap().complete();
}

#[test]
fn foreign_alias_failed_or_empty_read_views_fail_before_allocation() {
    let d = fixture();
    let dst = Buffer::retirement_fixture_at(&d, 1);
    let src = Buffer::retirement_fixture_at(&d, 2);
    let alias = dst.retirement_alias(&d, 3);
    let foreign = Buffer::retirement_fixture_at(&fixture(), 4);
    let failed = Buffer::retirement_fixture_at(&d, 5);
    drop(failed.begin_image_write(None).unwrap());
    let k = ImageStoreKernel::new(&[Expr::Load(0)], [0; 4]).unwrap();
    let grid = ImageStoreGrid::new([1, 1], [4, 2]).unwrap();
    for (input, offset) in [
        (&dst, 0),
        (&alias, 0),
        (&foreign, 0),
        (&failed, 0),
        (&src, 1),
        (&src, 4096),
    ] {
        let view = ImageStoreSource {
            buffer: input,
            offset,
            size: [1, 1],
            stride: 4,
        };
        let error = d
            .dispatch_image_with_source(&k, grid, &[], Some(view), &dst, 0, [1, 1], 4, &[])
            .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        assert_eq!(d.0.image_scratch.load(Ordering::Acquire), 0);
        dst.begin_image_write(None).unwrap().complete();
    }
}
