use super::*;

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
