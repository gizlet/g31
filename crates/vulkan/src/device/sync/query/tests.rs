//! Real device function pointers and queue ordering with an isolated fake
//! hardware clock. The callbacks in fixture never open a render device.
use crate::device::{
    Allocator, INVALID, LOST, Logical, OOM, Object, Result, UNSUPPORTED, proc_addr,
};
use ash::vk::{
    self, PipelineStageFlags as Legacy, PipelineStageFlags2 as Stage, QueryResultFlags as Flags,
};
use std::{ffi::c_void, sync::atomic::Ordering::SeqCst};

mod fixture;
mod ordering;
use fixture::{Client, Fault};

const SENTINEL: u64 = 0xd5d5_d5d5_d5d5_d5d5;
fn pool_info() -> vk::QueryPoolCreateInfo<'static> {
    vk::QueryPoolCreateInfo::default()
        .query_type(vk::QueryType::TIMESTAMP)
        .query_count(4)
}

// Use the raw PFN so dataSize, queryCount and stride stay independent.
fn results(
    d: &ash::Device,
    p: vk::QueryPool,
    first: u32,
    count: u32,
    out: &mut [u64],
    stride: u64,
    flags: Flags,
) -> vk::Result {
    unsafe {
        (d.fp_v1_0().get_query_pool_results)(
            d.handle(),
            p,
            first,
            count,
            size_of_val(out),
            out.as_mut_ptr().cast(),
            stride,
            flags,
        )
    }
}

fn read(d: &ash::Device, p: vk::QueryPool, slot: u32, wait: bool) -> (vk::Result, [u64; 2]) {
    let mut row = [SENTINEL; 2];
    let mut flags = Flags::TYPE_64 | Flags::WITH_AVAILABILITY;
    if wait {
        flags |= Flags::WAIT;
    }
    let status = results(d, p, slot, 1, &mut row, 0, flags);
    (status, row)
}

fn missing() -> (vk::Result, [u64; 2]) {
    (vk::Result::NOT_READY, [SENTINEL, 0])
}
fn available(tick: u64) -> (vk::Result, [u64; 2]) {
    (vk::Result::SUCCESS, [tick, 1])
}

#[test]
fn timestamps_mask_valid_bits_and_replay_writes_a_fresh_generation() {
    for width in [36, 48, 64] {
        let client = Client::new(width);
        let d = &client.d;
        let p = client.pool;
        let mask = u64::MAX >> (64 - width);
        let cmd = client.record(|c| unsafe {
            d.cmd_reset_query_pool(c, p, 0, 4);
            d.cmd_write_timestamp(c, Legacy::TOP_OF_PIPE, p, 0);
            d.cmd_write_timestamp2(c, Stage::BOTTOM_OF_PIPE, p, 2);
        });
        assert_eq!(client.clock.writes.load(SeqCst), 0);
        client.clock.ticks.store(u64::MAX, SeqCst);
        for first in [u64::MAX, 1, 3] {
            client.submit(cmd).unwrap();
            client.wait().unwrap();
            let second = first.wrapping_add(1);
            let mut words = [SENTINEL; 11];
            assert_eq!(
                results(
                    d,
                    p,
                    0,
                    4,
                    &mut words,
                    24,
                    Flags::TYPE_64 | Flags::WITH_AVAILABILITY
                ),
                vk::Result::NOT_READY
            );
            assert_eq!(
                words,
                [
                    first & mask,
                    1,
                    SENTINEL,
                    SENTINEL,
                    0,
                    SENTINEL,
                    second & mask,
                    1,
                    SENTINEL,
                    SENTINEL,
                    0
                ]
            );
            let mut low = [SENTINEL];
            assert_eq!(
                results(
                    d,
                    p,
                    0,
                    1,
                    &mut low,
                    0,
                    Flags::WITH_AVAILABILITY | Flags::WAIT
                ),
                vk::Result::SUCCESS
            );
            let bytes = low[0].to_ne_bytes();
            let (a, b) = (
                bytes[..4].try_into().unwrap(),
                bytes[4..].try_into().unwrap(),
            );
            assert_eq!(u32::from_ne_bytes(a), first as u32);
            assert_eq!(u32::from_ne_bytes(b), 1);
            assert_eq!(read(d, p, 2, true), available(second & mask));
            unsafe { d.reset_query_pool(p, 0, 1) };
            assert_eq!(read(d, p, 0, false), missing());
            assert_eq!(read(d, p, 2, false), available(second & mask));
        }
        let log = client.clock.clone();
        drop(client);
        log.check_retired(6, 6);
    }
}

#[test]
fn invalid_pool_ranges_and_result_flags_never_touch_host_memory() {
    let c = Client::new(64);
    let d = &c.d;
    let p = c.pool;
    unsafe {
        for bad in [
            pool_info().query_count(0),
            pool_info().query_type(vk::QueryType::OCCLUSION),
            pool_info().query_type(vk::QueryType::PIPELINE_STATISTICS),
            pool_info().query_count(u32::MAX),
        ] {
            assert!(d.create_query_pool(&bad, None).is_err());
        }
        d.reset_query_pool(p, 0, 4);
    }
    let mut data = [SENTINEL; 4];
    let pair = Flags::TYPE_64 | Flags::WITH_AVAILABILITY;
    for (first, count, stride, flags) in [
        (4, 0, 0, pair),
        (3, 2, 16, pair),
        (1, u32::MAX, 16, pair),
        (u32::MAX, 2, 16, pair),
        (0, 2, 0, pair),
        (0, 2, 8, pair),
        (0, 2, 17, pair),
        (0, 2, 24, pair),
        (1, 1, 0, Flags::PARTIAL),
        (1, 1, 0, Flags::WITH_STATUS_KHR),
        (0, 1, 0, Flags::from_raw(1 << 31)),
    ] {
        assert_eq!(
            results(d, p, first, count, &mut data, stride, flags),
            INVALID
        );
    }
    assert_eq!(results(d, p, 1, 0, &mut data, 0, pair), vk::Result::SUCCESS);
    assert_eq!(data, [SENTINEL; 4]);
    assert_eq!(
        c.encode(false, |cmd| unsafe {
            d.cmd_reset_query_pool(cmd, p, 2, u32::MAX)
        }),
        Err(INVALID)
    );
    assert_eq!(
        c.encode(false, |cmd| unsafe {
            d.cmd_write_timestamp2(cmd, Stage::COPY, p, 4)
        }),
        Err(INVALID)
    );
}

#[test]
fn no_clock_or_old_abi_can_reset_a_pool_but_cannot_record_a_timestamp() {
    for bits in [None, Some(0)] {
        let c = Client::configured(bits, true, true, Fault::None);
        let p = c.pool;
        let d = &c.d;
        unsafe { d.reset_query_pool(p, 0, 4) };
        let cmd = c.record(|cmd| unsafe { d.cmd_reset_query_pool(cmd, p, 1, 2) });
        c.submit(cmd).unwrap();
        c.wait().unwrap();
        assert_eq!(read(d, p, 1, false), missing());
        assert_eq!(
            c.encode(false, |cmd| unsafe {
                d.cmd_write_timestamp(cmd, Legacy::TOP_OF_PIPE, p, 1)
            }),
            Err(UNSUPPORTED)
        );
        assert_eq!(
            c.encode(false, |cmd| unsafe {
                d.cmd_write_timestamp2(cmd, Stage::ALL_COMMANDS, p, 1)
            }),
            Err(UNSUPPORTED)
        );
        c.clock.check_retired(0, 0);
    }
}

#[test]
fn writes_require_a_single_supported_stage_and_the_enabled_command_form() {
    let c = Client::new(64);
    let d = &c.d;
    let p = c.pool;
    for stage in [
        Stage::empty(),
        Stage::TOP_OF_PIPE | Stage::BOTTOM_OF_PIPE,
        Stage::RAY_TRACING_SHADER_KHR,
        Stage::from_raw(1u64 << 63),
    ] {
        assert!(
            c.encode(false, |cmd| unsafe {
                d.cmd_write_timestamp2(cmd, stage, p, 1)
            })
            .is_err()
        );
    }
    for stage in [
        Legacy::empty(),
        Legacy::TOP_OF_PIPE | Legacy::COMPUTE_SHADER,
    ] {
        assert!(
            c.encode(false, |cmd| unsafe {
                d.cmd_write_timestamp(cmd, stage, p, 1)
            })
            .is_err()
        );
    }
    let cmd = c.record(|cmd| unsafe {
        for stage in [
            Stage::HOST,
            Stage::COPY,
            Stage::INDEX_INPUT,
            Stage::CLEAR,
            Stage::VERTEX_ATTRIBUTE_INPUT,
            Stage::EARLY_FRAGMENT_TESTS,
            Stage::LATE_FRAGMENT_TESTS,
            Stage::ALL_GRAPHICS,
            Stage::COMPUTE_SHADER,
            Stage::FRAGMENT_SHADER,
            Stage::COLOR_ATTACHMENT_OUTPUT,
        ] {
            d.cmd_reset_query_pool(cmd, p, 1, 1);
            d.cmd_write_timestamp2(cmd, stage, p, 1);
        }
    });
    c.submit(cmd).unwrap();
    c.wait().unwrap();
    assert_eq!(read(d, p, 1, false), available(52));
    let disabled = Client::configured(Some(64), false, false, Fault::None);
    let d = &disabled.d;
    let p = disabled.pool;
    assert_eq!(
        disabled.encode(false, |cmd| unsafe {
            d.cmd_write_timestamp2(cmd, Stage::TOP_OF_PIPE, p, 0)
        }),
        Err(UNSUPPORTED)
    );
    let cmd = disabled.record(|cmd| unsafe {
        d.cmd_reset_query_pool(cmd, p, 0, 2);
        d.cmd_write_timestamp(cmd, Legacy::TRANSFER, p, 0);
        d.cmd_write_timestamp(cmd, Legacy::HOST, p, 1);
    });
    disabled.submit(cmd).unwrap();
    disabled.wait().unwrap();
    assert_eq!(read(d, p, 1, false), available(43));
    unsafe { d.reset_query_pool(p, 0, 1) };
    assert_eq!(read(d, p, 0, false), available(42));
}

#[test]
fn pools_are_owned_by_the_device_and_recordings_do_not_keep_dead_handles_alive() {
    let c = Client::new(64);
    let other = Client::new(64);
    let d = &c.d;
    assert_eq!(read(d, other.pool, 0, false), (INVALID, [SENTINEL; 2]));
    assert_eq!(
        c.encode(false, |cmd| unsafe {
            d.cmd_reset_query_pool(cmd, other.pool, 0, 1)
        }),
        Err(INVALID)
    );
    assert_eq!(
        c.encode(false, |cmd| unsafe {
            d.cmd_write_timestamp(cmd, Legacy::TOP_OF_PIPE, other.pool, 0)
        }),
        Err(INVALID)
    );
    unsafe {
        let pool = d.create_query_pool(&pool_info(), None).unwrap();
        let stale = c.record(|cmd| {
            d.cmd_reset_query_pool(cmd, pool, 0, 1);
            d.cmd_write_timestamp(cmd, Legacy::TOP_OF_PIPE, pool, 0);
        });
        d.destroy_query_pool(pool, None);
        let replacement = d.create_query_pool(&pool_info(), None).unwrap();
        assert_eq!(c.submit(stale), Err(INVALID));
        d.destroy_query_pool(replacement, None);
    }
    c.clock.check_retired(0, 0);
}
