use super::*;
use std::sync::mpsc;
use std::time::{Duration, Instant};

#[test]
fn ready_batches_yield_at_the_budget_and_an_active_fence_yields_immediately() {
    let c = Client::new(64);
    let d = &c.d;
    let p = c.pool;
    let cmd = c.record(|cmd| unsafe {
        for _ in 0..512 {
            d.cmd_reset_query_pool(cmd, p, 0, 1);
            d.cmd_write_timestamp(cmd, Legacy::BOTTOM_OF_PIPE, p, 0);
        }
    });
    unsafe {
        let stop = d
            .handle()
            .get()
            .unwrap()
            .queue
            .backend
            .sync()
            .cancellation();
        let stream = &cmd.get().unwrap().stream;
        let mut poll = crate::queue::query_poll_fixture(stream, stop.clone()).unwrap();
        let mut rounds = 1;
        while !poll().unwrap() {
            rounds += 1;
        }
        // 64 of the 1024 commands each time, and a look at the end.
        assert_eq!(rounds, 17);
        drop(poll);
        c.clock.check_retired(512, 512);
        c.clock.stalled.store(true, SeqCst);
        let mut poll = crate::queue::query_poll_fixture(stream, stop).unwrap();
        let before = c.clock.polls.load(SeqCst);
        assert!(!poll().unwrap());
        assert_eq!(c.clock.polls.load(SeqCst) - before, 1);
        assert_eq!(c.clock.writes.load(SeqCst), 513);
        c.clock.stalled.store(false, SeqCst);
        while !poll().unwrap() {}
        drop(poll);
        c.clock.check_retired(1024, 1024);
    }
}

#[test]
fn device_loss_during_readback_cannot_publish_or_start_a_later_marker() {
    let c = Client::new(36);
    let d = &c.d;
    let p = c.pool;
    let log = c.clock.clone();
    let commands = c.record(|cmd| unsafe {
        d.cmd_reset_query_pool(cmd, p, 0, 2);
        for index in 0..2 {
            d.cmd_write_timestamp2(cmd, Stage::ALL_COMMANDS, p, index);
        }
    });
    let device = unsafe { d.handle().get().unwrap() };
    let pool = unsafe { p.get().unwrap().on(&device.queue).unwrap().clone() };
    let super::super::Kind::Timestamps { storage, .. } = &pool.kind else {
        panic!("another kind of pool");
    };
    log.hold_read.store(true, SeqCst);
    c.submit(commands).unwrap();
    let start = Instant::now();
    while log.reads.load(SeqCst) == 0 {
        assert!(start.elapsed() < Duration::from_secs(5));
        std::thread::yield_now();
    }
    device.queue.backend.sync().lose();
    log.hold_read.store(false, SeqCst);
    assert_eq!(c.wait(), Err(LOST));
    assert_eq!(read(d, p, 0, true), (LOST, [SENTINEL; 2]));
    drop(c);
    log.check_retired(1, 1);
    assert_eq!(storage.snapshot(0..2, false, || Ok(())).unwrap(), [None; 2]);
}

#[test]
fn writes_need_an_executed_or_projected_reset() {
    let c = Client::new(64);
    let d = &c.d;
    let p = c.pool;
    let cmd = c.record(|cmd| unsafe { d.cmd_write_timestamp(cmd, Legacy::TOP_OF_PIPE, p, 0) });
    assert_eq!(c.submit(cmd), Err(INVALID));
    unsafe { d.reset_query_pool(p, 0, 1) };
    c.submit(cmd).unwrap();
    c.wait().unwrap();
    assert_eq!(read(d, p, 0, false), available(42));
    assert_eq!(c.submit(cmd), Err(INVALID));
    assert_eq!(read(d, p, 0, false), available(42));
}

#[test]
fn interrupted_writes_wake_host_waiters_without_publishing_unconfirmed_ticks() {
    for fault in [Fault::None, Fault::Negative, Fault::Unknown, Fault::Read] {
        let c = Client::configured(Some(64), true, true, fault);
        let d = &c.d;
        let p = c.pool;
        let log = c.clock.clone();
        unsafe {
            d.reset_query_pool(p, 0, 4);
        }
        let cmd = c.record(|cmd| unsafe {
            d.cmd_write_timestamp2(cmd, Stage::COMPUTE_SHADER, p, 1);
            d.cmd_write_timestamp(cmd, Legacy::BOTTOM_OF_PIPE, p, 2);
        });
        log.stalled.store(true, SeqCst);
        c.submit(cmd).unwrap();
        let start = Instant::now();
        while log.writes.load(SeqCst) == 0 {
            assert!(start.elapsed() < Duration::from_secs(5));
            std::thread::yield_now();
        }
        assert_eq!(read(d, p, 1, false), missing());
        assert_eq!(log.reads.load(SeqCst), 0);
        std::thread::scope(|scope| {
            let (tx, rx) = mpsc::channel();
            let (entered, started) = mpsc::sync_channel(0);
            scope.spawn(move || {
                entered.send(()).unwrap();
                tx.send(read(d, p, 1, true)).unwrap();
            });
            started.recv().unwrap();
            let pending = rx.recv_timeout(Duration::from_millis(20));
            // Always release the fence before asserting or leaving scope.
            log.stalled.store(false, SeqCst);
            assert_eq!(pending, Err(mpsc::RecvTimeoutError::Timeout));
            let result = rx.recv_timeout(Duration::from_secs(5)).unwrap();
            if fault == Fault::None {
                assert_eq!(result, available(42));
            } else {
                assert_eq!(result, (LOST, [SENTINEL; 2]));
            }
        });
        if fault == Fault::None {
            c.wait().unwrap();
            assert_eq!(read(d, p, 2, false), available(43));
            drop(c);
            log.check_retired(2, 2);
        } else {
            assert_eq!(c.wait(), Err(LOST));
            assert_eq!(read(d, p, 2, false), (LOST, [SENTINEL; 2]));
            drop(c);
            log.check_retired(1, usize::from(fault == Fault::Read));
        }
    }
}

#[test]
fn refused_or_incomplete_marker_releases_returned_tokens_and_stops_the_stream() {
    for fault in [Fault::Write, Fault::MissingFence, Fault::MissingMarker] {
        let c = Client::configured(Some(64), true, true, fault);
        let d = &c.d;
        let p = c.pool;
        let cmd = c.record(|cmd| unsafe {
            d.cmd_reset_query_pool(cmd, p, 0, 2);
            d.cmd_write_timestamp(cmd, Legacy::TOP_OF_PIPE, p, 0);
            d.cmd_write_timestamp(cmd, Legacy::BOTTOM_OF_PIPE, p, 1);
        });
        c.submit(cmd).unwrap();
        assert_eq!(c.wait(), Err(LOST));
        assert_eq!(read(d, p, 0, false), (LOST, [SENTINEL; 2]));
        let log = c.clock.clone();
        drop(c);
        log.check_retired(1, 0);
    }
}

#[test]
fn rejected_batch_does_not_consume_the_reset_needed_by_later_writes() {
    let c = Client::new(64);
    let d = &c.d;
    let p = c.pool;
    unsafe {
        d.reset_query_pool(p, 0, 4);
        let first = c.record(|cmd| d.cmd_write_timestamp(cmd, Legacy::TOP_OF_PIPE, p, 0));
        let duplicate = c.record(|cmd| {
            d.cmd_write_timestamp(cmd, Legacy::TOP_OF_PIPE, p, 0);
            d.cmd_write_timestamp2(cmd, Stage::BOTTOM_OF_PIPE, p, 0);
        });
        // The second write fails after the first has been reserved.
        assert_eq!(c.submit(duplicate), Err(INVALID));
        let mut kind =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let gate = d
            .create_semaphore(
                &vk::SemaphoreCreateInfo::default().push_next(&mut kind),
                None,
            )
            .unwrap();
        let wait = [vk::SemaphoreSubmitInfo::default()
            .semaphore(gate)
            .value(1)
            .stage_mask(Stage::ALL_COMMANDS)];
        let batch = vk::SubmitInfo2::default().wait_semaphore_infos(&wait);
        d.queue_submit2(c.q, &[batch; 8], vk::Fence::null())
            .unwrap();
        let refused = c.submit(first);
        d.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(gate).value(1))
            .unwrap();
        c.wait().unwrap();
        d.destroy_semaphore(gate, None);
        assert_eq!(refused, Err(OOM));
        assert_eq!(read(d, p, 0, false), missing());
        c.submit(first).unwrap();
        c.wait().unwrap();
        assert_eq!(read(d, p, 0, false), available(42));
    }
}

#[test]
fn resetting_a_secondary_does_not_replace_visible_results_before_execution() {
    let c = Client::new(64);
    let d = &c.d;
    let p = c.pool;
    unsafe {
        let second = c
            .encode(true, |cmd| {
                d.cmd_reset_query_pool(cmd, p, 0, 1);
                d.cmd_write_timestamp2(cmd, Stage::BOTTOM_OF_PIPE, p, 0);
            })
            .unwrap();
        let first = c.record(|cmd| d.cmd_execute_commands(cmd, &[second]));
        let other = c.record(|cmd| d.cmd_execute_commands(cmd, &[second]));
        let init = c.record(|cmd| {
            d.cmd_reset_query_pool(cmd, p, 0, 4);
            d.cmd_write_timestamp(cmd, Legacy::TOP_OF_PIPE, p, 0);
            d.cmd_write_timestamp(cmd, Legacy::TOP_OF_PIPE, p, 1);
        });
        c.submit(init).unwrap();
        c.wait().unwrap();
        let mut kind =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let gate = d
            .create_semaphore(
                &vk::SemaphoreCreateInfo::default().push_next(&mut kind),
                None,
            )
            .unwrap();
        let wait = [vk::SemaphoreSubmitInfo::default()
            .semaphore(gate)
            .value(1)
            .stage_mask(Stage::ALL_COMMANDS)];
        let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(first)];
        let batch = vk::SubmitInfo2::default()
            .wait_semaphore_infos(&wait)
            .command_buffer_infos(&commands);
        d.queue_submit2(c.q, &[batch], vk::Fence::null()).unwrap();
        let replay = c.submit(other);
        // An overlapping host reset cannot reset either slot. A reset of
        // the unrelated slot remains independent of the queued work.
        d.reset_query_pool(p, 0, 2);
        let old = [read(d, p, 0, false), read(d, p, 1, false)];
        d.reset_query_pool(p, 1, 1);
        let independent = read(d, p, 1, false);
        d.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(gate).value(1))
            .unwrap();
        c.wait().unwrap();
        d.destroy_semaphore(gate, None);
        replay.unwrap();
        assert_eq!(old, [available(42), available(43)]);
        assert_eq!(independent, missing());
        assert_eq!(read(d, p, 0, false), available(45));
        assert_eq!(read(d, p, 1, false), missing());
    }
    let log = c.clock.clone();
    drop(c);
    log.check_retired(4, 4);
}
