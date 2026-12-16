use super::*;
use crate::IndirectImageResult;
use std::sync::OnceLock;

#[test]
fn an_image_query_holds_a_reader_while_an_atomic_owns_both_destinations() {
    for atomic in [true, false] {
        for success in [true, false] {
            let d = fixture();
            let buffers: [Buffer; 3] =
                std::array::from_fn(|i| Buffer::retirement_fixture_at(&d, i as u32 + 1));
            let [out, image, args] = &buffers;
            let slots = [out, image, args];
            let (writers, readers) = slots.split_at(1 + usize::from(atomic));
            let mut job = pending(&d, vec![]);
            let dep = test_fence(&d, Status::Active);
            job.deps.push(dep.clone());
            job.buffers = buffers.to_vec();
            job.leases = ImageUse::ImageWords { writers, readers }.reserve().unwrap();
            job.leases.accepted();
            let visible = Arc::new(OnceLock::new());
            let result = IndirectImageResult::new(&job.fence, visible.clone());
            let clone = buffers.clone();
            job.leases.check = Some(Box::new(move || {
                let [out, image, args] = &clone;
                assert!(out.image_read().is_err());
                assert_eq!(image.image_read().is_ok(), !atomic);
                for b in [out, image, args] {
                    assert!(b.begin_image_write(None).is_err());
                }
                if !success {
                    return Err(invalid("malformed image word completion"));
                }
                visible.set(true).unwrap();
                Ok(())
            }));
            assert!(!job.advance_with(export, |_| Ok(Status::Success), ready));
            assert_eq!(
                result.executed().unwrap_err().kind(),
                io::ErrorKind::WouldBlock
            );
            assert!(
                image.begin_image_write(None).is_err() && args.begin_image_write(None).is_err()
            );
            dep.finish(Status::Success);
            assert!(job.advance_with(export, |_| unreachable!(), ready));
            assert_eq!(result.executed().ok(), success.then_some(true));
            assert_eq!(out.image_failed(), !success);
            assert_eq!(image.image_failed(), atomic && !success);
            assert_eq!(d.is_lost(), !success);
            args.begin_image_write(None).unwrap().complete();
            if !atomic {
                image.begin_image_write(None).unwrap().complete();
            }
            assert!(job.buffers.is_empty());
        }
    }
}

#[test]
fn a_rejected_image_word_submission_never_invalidates_either_seed() {
    let d = fixture();
    let buffers: [Buffer; 3] =
        std::array::from_fn(|i| Buffer::retirement_fixture_at(&d, i as u32 + 1));
    let [out, image, args] = &buffers;
    let usage = || {
        ImageUse::ImageWords {
            writers: &[out, image],
            readers: &[args],
        }
        .reserve()
    };
    for b in &buffers {
        let busy = b.begin_image_write(None).unwrap();
        assert!(matches!(usage(),Err(e) if e.kind()==io::ErrorKind::WouldBlock));
        busy.complete();
        for b in &buffers {
            b.begin_image_write(None).unwrap().complete();
        }
    }
    usage().unwrap().release(true);
    // An unbound discard has no writer, but still reads the indirect command.
    let quiet = ImageUse::ImageWords {
        writers: &[],
        readers: &[args],
    }
    .reserve()
    .unwrap();
    assert!(args.begin_image_write(None).is_err());
    quiet.release(true);
    for b in &buffers {
        b.begin_image_write(None).unwrap().complete();
    }
}
