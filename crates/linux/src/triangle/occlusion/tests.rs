use super::*;
use crate::submit::faults::{fixture, test_fence};
use std::io::ErrorKind;

fn batch(q: &Occlusion) -> Batch<'_> {
    Batch {
        reports: vec![q.0.as_ref()],
        ..Batch::default()
    }
}

#[test]
fn sparse_report_is_cleared_once_and_never_reads_before_js0() {
    let mut d = fixture();
    Arc::get_mut(&mut d.0).unwrap().info.shader_present = 0x8000_0000_0000_0005;
    let q = Occlusion::inert(&d, 1);
    assert_eq!(q.0.counter.bytes(), 512);
    let r = q.clone();
    let b = batch(&q);
    assert_eq!(r.read().unwrap_err().kind(), ErrorKind::NotFound);
    let claim = b.begin().unwrap();
    assert_eq!(r.read().unwrap_err().kind(), ErrorKind::WouldBlock);
    assert!(batch(&r).begin().is_err());
    let first = test_fence(&d, Status::Active);
    claim.publish(&first);
    assert_eq!(
        r.read_with(|_, _| panic!("active read"))
            .unwrap_err()
            .kind(),
        ErrorKind::WouldBlock
    );
    let second = test_fence(&d, Status::Success);
    let claims = b.begin().unwrap();
    let mut waits = Vec::new();
    claims.dependencies(&[&first], &mut waits).unwrap();
    let (ids, software) = crate::submit::dependencies(d.id(), &waits).unwrap();
    assert_eq!(ids.len(), 1);
    assert_eq!(software[0].id(), first.id());
    claims.publish(&second);
    assert_eq!(r.read_with(|_, _| Ok(())).unwrap(), 0);
    let total = r
        .read_with(|place, dst| {
            assert_eq!((place.slab.handle(), place.offset), (1, 0));
            assert_eq!(dst.len(), 512);
            assert_eq!(r.read().unwrap_err().kind(), ErrorKind::WouldBlock);
            dst[0..8].copy_from_slice(&0x1_0000_0001u64.to_le_bytes());
            dst[16..24].copy_from_slice(&17u64.to_le_bytes());
            dst[504..].copy_from_slice(&22u64.to_le_bytes());
            Ok(())
        })
        .unwrap();
    assert_eq!(total, 0x1_0000_0028);
    let last = b.begin().unwrap();
    let mut deps = Vec::new();
    last.dependencies(&[], &mut deps).unwrap();
    assert_eq!(deps.len(), 1);
    assert_eq!(deps[0].id(), second.id());
    // Losing a partially submitted tail must hide an earlier prefix.
    drop(last);
    assert_eq!(r.read().unwrap_err().kind(), ErrorKind::Other);
    assert!(b.begin().is_err());
}

#[test]
fn failures_do_not_become_empty_busy_or_visible_prefixes() {
    let d = fixture();
    for status in [
        Status::Unknown,
        Status::Failed(libc::ENOENT),
        Status::Failed(libc::EAGAIN),
    ] {
        let q = Occlusion::inert(&d, 1);
        let b = batch(&q);
        b.begin().unwrap().publish(&test_fence(&d, status));
        assert_eq!(
            q.read_with(|_, _| panic!("failed read"))
                .unwrap_err()
                .kind(),
            ErrorKind::Other
        );
        assert!(b.begin().is_err());
    }
    for error in [ErrorKind::NotFound, ErrorKind::WouldBlock, ErrorKind::Other] {
        let q = Occlusion::inert(&d, 1);
        let b = batch(&q);
        b.begin().unwrap().publish(&test_fence(&d, Status::Success));
        assert_eq!(
            q.read_with(|_, _| Err(error.into())).unwrap_err().kind(),
            ErrorKind::Other
        );
        assert!(q.read_with(|_, _| panic!("stale read")).is_err());
        assert!(b.begin().is_err());
    }
    let place = Place {
        slab: Buffer::retirement_fixture(&d),
        offset: 64,
    };
    assert!(Occlusion::initialize(&d, place, |_, _| Err(ErrorKind::Other.into())).is_err());
    let q = Occlusion::inert(&d, 1);
    assert!(q.check(&fixture()).is_err());
    let b = batch(&q);
    b.begin().unwrap().publish(&test_fence(&d, Status::Success));
    assert!(
        q.read_with(|_, _| {
            d.0.lost.store(true, Ordering::Release);
            Ok(())
        })
        .is_err()
    );
    assert!(b.begin().is_err());
}

#[test]
fn every_slot_of_the_physical_span_is_included_and_overflow_is_terminal() {
    for last in 0..64 {
        let mut d = fixture();
        Arc::get_mut(&mut d.0).unwrap().info.shader_present = 1 | (1 << last);
        let q = Occlusion::inert(&d, 1);
        let b = batch(&q);
        b.begin().unwrap().publish(&test_fence(&d, Status::Success));
        let n = last + 1;
        let value = q
            .read_with(|_, bytes| {
                assert_eq!(bytes.len(), n * 8);
                for (index, word) in bytes.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                    *word = (index as u64 + 1).to_le_bytes();
                }
                Ok(())
            })
            .unwrap();
        assert_eq!(value, (n * (n + 1) / 2) as u64);
        let limit = q
            .read_with(|_, bytes| {
                bytes[..8].copy_from_slice(&u64::MAX.to_le_bytes());
                Ok(())
            })
            .unwrap();
        assert_eq!(limit, u64::MAX);
        if n > 1 {
            let overflow = q.read_with(|_, bytes| {
                bytes[..8].copy_from_slice(&u64::MAX.to_le_bytes());
                bytes[(n - 1) * 8..].copy_from_slice(&1u64.to_le_bytes());
                Ok(())
            });
            assert_eq!(overflow.unwrap_err().kind(), ErrorKind::Other);
            assert!(q.read_with(|_, _| panic!("failed report retried")).is_err());
            assert!(b.begin().is_err());
        }
    }
}
