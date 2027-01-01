//! Copies, updates and fills between passes, from the commands to the core.
use super::queries::{From, Test};
use super::*;

#[test]
fn transfers_between_passes_wait_for_nobody() {
    let test = Test::new();
    let (d, cmd) = (&test.app.api, test.app.cmd);
    let copy = |from, to, size| {
        let copy = vk::BufferCopy::default();
        copy.src_offset(from).dst_offset(to).size(size)
    };
    test.app
        .record(|| {
            test.pass(|draw| draw(3));
            // SAFETY: all of it lies inside of the buffer.
            unsafe {
                d.cmd_update_buffer(cmd, test.buffer, 16, &[1, 2, 3, 4, 5, 6, 7, 8]);
                d.cmd_fill_buffer(cmd, test.buffer, 512, 64, 0x0102_0304);
                let regions = [copy(0, 256, 32), copy(64, 304, 8)];
                d.cmd_copy_buffer(cmd, test.buffer, test.buffer, &regions);
            }
            test.pass(|draw| draw(6));
            // SAFETY: as above.
            unsafe { d.cmd_fill_buffer(cmd, test.buffer, 0, 4, 7) };
        })
        .unwrap();
    test.core.work();
    test.submit();
    let start = std::time::Instant::now();
    while test.core.transfers.lock().unwrap().len() < 2 {
        assert!(start.elapsed().as_secs() < 5);
        std::thread::yield_now();
    }
    // Everything is with the GPU, which has not even done the first pass.
    assert_eq!(test.core.passes.lock().unwrap().len(), 2);
    let all = std::mem::take(&mut *test.core.transfers.lock().unwrap());
    let pattern = [0x0102_0304; 2];
    assert_eq!(
        all,
        [
            vec![
                (From::Data(vec![1, 2, 3, 4, 5, 6, 7, 8]), 2048 + 16, 8),
                (From::Pattern(pattern), 2048 + 512, 64),
                (From::Buffer(2048), 2048 + 256, 32),
                (From::Buffer(2048 + 64), 2048 + 304, 8),
            ],
            vec![(From::Pattern([7; 2]), 2048, 4)],
        ]
    );
    test.core.finish();
}
