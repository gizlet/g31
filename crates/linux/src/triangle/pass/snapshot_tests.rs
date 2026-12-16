use super::*;

#[test]
fn texture_color_accounts_for_the_row_pitch_and_pages_before_allocation() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    let d = crate::submit::faults::fixture();
    let budget = Arc::new(AtomicUsize::new(19));
    assert_eq!(color_layout([17, 33]).unwrap(), (4224, 128));
    for size in [[0, 1], [16385, 2], [u32::MAX, 1], [1, u32::MAX]] {
        assert_eq!(
            d.allocate_texture_color(size, &budget, usize::MAX)
                .err()
                .unwrap()
                .kind(),
            io::ErrorKind::InvalidInput
        );
    }
    let err = d
        .allocate_texture_color([17, 33], &budget, 8192 + 18)
        .err()
        .unwrap();
    assert_eq!(err.kind(), io::ErrorKind::OutOfMemory);
    assert_eq!(budget.load(Ordering::Acquire), 19);
    // The inert file cannot allocate an actual color BO. Even when the
    // full reservation fits, failure releases every page of the charge.
    let err = d
        .allocate_texture_color([17, 33], &budget, 8192 + 19)
        .err()
        .unwrap();
    assert_ne!(err.kind(), io::ErrorKind::OutOfMemory);
    assert_eq!(budget.load(Ordering::Acquire), 19);
}

#[test]
fn snapshot_rejects_aliases_bad_ranges_and_busy_sources_before_allocating() {
    let d = crate::submit::faults::fixture();
    let a = Buffer::retirement_fixture(&d);
    let b = Buffer::retirement_fixture_at(&d, 2);
    let src = ColorAttachment {
        buffer: &a,
        size: [16; 2],
        stride: 64,
        bgra: false,
    };
    let dst = ColorAttachment { buffer: &b, ..src };
    for (offset, target) in [
        (0, src),
        (4, dst),
        (3136, dst),
        (
            0,
            ColorAttachment {
                size: [15, 16],
                ..dst
            },
        ),
    ] {
        assert_eq!(
            d.snapshot_color(src, offset, target).err().unwrap().kind(),
            io::ErrorKind::InvalidInput
        );
    }
    let write = a.begin_image_write(None).unwrap();
    assert_eq!(
        d.snapshot_color(src, 64, dst).err().unwrap().kind(),
        io::ErrorKind::WouldBlock
    );
    drop(write);
    assert!(a.image_failed());
    assert_eq!(
        d.snapshot_color(src, 64, dst).err().unwrap().kind(),
        io::ErrorKind::Other
    );
    b.begin_image_write(None).unwrap().complete();
}
