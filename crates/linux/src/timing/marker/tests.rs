//! Exercise the wire encoding, value validation and the actual read gate
//! on synthetic BOs and events. No kernel timestamp is used as a result.
use super::*;
use crate::submit::faults;
use std::sync::{Arc, atomic::Ordering};

fn stamp(start: u64, value: u64) -> Bytes {
    let mut data = initial(start);
    data[OFFSET..OFFSET + 8].copy_from_slice(&value.to_le_bytes());
    data
}

fn descriptor(address: u64, done: bool) -> Bytes {
    let mut encoded = encode_write_value(address, WriteValue::SystemTimestamp).unwrap();
    if done {
        encoded[0] = 1;
    }
    encoded
}

#[test]
fn support_requires_a_live_g31_system_counter_and_is_cached_per_open_file() {
    let mut device = faults::fixture();
    assert!(device.timestamp_info().is_none());
    assert_eq!(
        device.write_timestamp(&[]).unwrap_err().kind(),
        io::ErrorKind::Unsupported
    );
    let mut info = device.info().clone();
    for hz in [None, Some(0), Some(1 << 32)] {
        info.timestamp_frequency = hz;
        assert!(clock(&info, || unreachable!()).is_none());
    }
    info.timestamp_frequency = Some(24_000_000);
    info.drm_version = [1, 2, 0];
    assert!(clock(&info, || unreachable!()).is_none());
    info.drm_version = [1, 3, 0];
    info.gpu_id = 0x7002;
    assert!(clock(&info, || unreachable!()).is_none());
    info.gpu_id = 0x7003;
    assert!(clock(&info, || Err(io::ErrorKind::Unsupported.into())).is_none());
    for pair in [
        [0, 0],
        [999, 999],
        [999, 998],
        [0, HALF_DOMAIN],
        [24, 24 + (1 << 56)],
    ] {
        let mut input = pair.into_iter();
        assert!(clock(&info, || Ok(input.next().unwrap())).is_none());
    }
    let mut input = [DOMAIN_MASK, 0].into_iter();
    let caps = clock(&info, || Ok(input.next().unwrap())).unwrap();
    assert_eq!(
        caps,
        TimestampInfo {
            frequency_hz: 24_000_000,
            valid_bits: 36,
            reserved: 0
        }
    );
    Arc::get_mut(&mut device.0).unwrap().timestamp = Some(caps);
    let other = device.clone();
    assert_eq!(device.timestamp_info(), other.timestamp_info());
    assert_eq!(other.timestamp_info(), Some(caps));
    device.0.lost.store(true, Ordering::Release);
    assert_eq!(
        other.write_timestamp(&[]).unwrap_err().raw_os_error(),
        Some(libc::ENODEV)
    );
}

#[test]
fn final_wire_bytes_bind_the_middle_word_and_the_js1_clock_reference() {
    let d = faults::fixture();
    let job = Buffer::retirement_fixture_at(&d, 3).mapping();
    let slot = Buffer::retirement_fixture_at(&d, 7).mapping();
    let payload = descriptor(slot.gpu_va + OFFSET as u64, false);
    assert_eq!(payload[40], 2);
    let (space, mut chain) = graph(job, slot, &payload).unwrap();
    let checked = space.check(&chain).unwrap();
    assert_eq!(checked.handles(), [3, 7]);
    assert!(checked.cycle_count());
    assert!(checked.verify_handles(job.file, &[3]).is_err());
    chain.cycle_count = false;
    assert!(matches!(
        space.check(&chain),
        Err(g31_execution::Error::MissingCycleCounter)
    ));
    let valid = |m, p: &Bytes| graph(job, m, p).is_ok_and(|(s, c)| s.check(&c).is_ok());
    for at in 0..SIZE {
        let mut changed = payload;
        changed[at] ^= 1;
        assert!(!valid(slot, &changed), "job byte {at}");
    }
    for wrong in [
        job,
        Mapping {
            generation: 0,
            ..slot
        },
        Mapping { bda: true, ..slot },
        Mapping {
            reservation: job.reservation,
            ..slot
        },
        Mapping {
            file: job.file + 1,
            ..slot
        },
        Mapping {
            size: SIZE as u64 - 1,
            ..slot
        },
        Mapping {
            gpu_va: job.gpu_va,
            ..slot
        },
    ] {
        assert!(!valid(wrong, &payload));
    }
    for value in [WriteValue::CycleCounter, WriteValue::U64(0)] {
        let wrong = encode_write_value(slot.gpu_va + OFFSET as u64, value).unwrap();
        assert!(!valid(slot, &wrong));
    }
}

#[test]
fn masked_ticks_allow_zero_ones_quantization_wrap_and_ignore_unimplemented_bits() {
    let gpu = 0x2000018;
    let done = descriptor(gpu, true);
    for (a, value, b) in [
        (0, 0, 0),
        (11, 12, 13),
        (11, 11, 12),
        (11, 12, 12),
        (u64::MAX, u64::MAX, 0),
        (DOMAIN_MASK - 1, 0, 1),
        ((1 << 36) - 1, 1 << 36, (1 << 36) + 1),
        (9, (0xab << 56) | 10, 11),
    ] {
        assert_eq!(
            ticks(a, b, gpu, &done, &stamp(a, value)).unwrap(),
            value & DOMAIN_MASK
        );
        assert!(ticks(a, b, gpu, &done, &initial(a)).is_err());
    }
    for (first, written, last) in [
        (10, 9, 20),
        (10, 21, 20),
        (50, 49, 47),
        (5, 8, 5 + HALF_DOMAIN),
    ] {
        assert!(ticks(first, last, gpu, &done, &stamp(first, written)).is_err());
    }
    let stored = stamp(100, 101);
    for index in 0..SIZE {
        let mut bad = done;
        bad[index] ^= 1;
        assert!(
            ticks(100, 102, gpu, &bad, &stored).is_err(),
            "completed descriptor {index}"
        );
        if !(OFFSET..OFFSET + 8).contains(&index) {
            let mut changed = stored;
            changed[index] ^= 1;
            assert!(
                ticks(100, 102, gpu, &done, &changed).is_err(),
                "guard {index}"
            );
        }
    }
}

fn token(d: &Device, status: Status) -> Timestamp {
    Timestamp {
        device: d.clone(),
        start: 17,
        job: Buffer::retirement_fixture_at(d, 1),
        slot: Buffer::retirement_fixture_at(d, 2),
        fence: faults::test_fence(d, status),
    }
}

#[test]
fn reads_need_positive_retirement_both_mappings_and_an_intact_clock_domain() {
    let d = faults::fixture();
    for status in [Status::Active, Status::Failed(libc::EIO), Status::Unknown] {
        assert!(
            token(&d, status)
                .read_with(|_, _| unreachable!(), || unreachable!())
                .is_err()
        );
    }
    let marker = token(&d, Status::Success);
    let read = |b: &Buffer, out: &mut Bytes| {
        *out = match b.handle() {
            1 => descriptor(marker.slot.gpu_va() + OFFSET as u64, true),
            2 => stamp(marker.start, 18),
            _ => unreachable!(),
        };
        Ok(())
    };
    for failed in [1, 2] {
        assert!(
            marker
                .read_with(
                    |b, data| {
                        if b.handle() == failed {
                            Err(io::ErrorKind::WouldBlock.into())
                        } else {
                            read(b, data)
                        }
                    },
                    || unreachable!()
                )
                .is_err()
        );
    }
    assert!(
        marker
            .read_with(read, || Err(io::ErrorKind::Unsupported.into()))
            .is_err()
    );
    assert_eq!(marker.read_with(read, || Ok(21)).unwrap(), 18);
    assert!(
        marker
            .read_with(read, || {
                d.0.lost.store(true, Ordering::Release);
                Ok(21)
            })
            .is_err()
    );
    assert!(
        marker
            .read_with(|_, _| unreachable!(), || unreachable!())
            .is_err()
    );
}

#[test]
fn absent_clocks_never_read_a_counter_or_submit_a_marker() {
    let d = faults::fixture();
    let unsupported = io::ErrorKind::Unsupported;
    assert_eq!(
        d.system_with(|| unreachable!(), || unreachable!())
            .unwrap_err()
            .kind(),
        unsupported
    );
    assert_eq!(d.write_timestamp(&[]).unwrap_err().kind(), unsupported);
    assert_eq!(d.timestamp_guard().unwrap_err().kind(), unsupported);
    assert_eq!(
        d.probe_clock(std::time::Duration::ZERO).unwrap_err().kind(),
        unsupported
    );
}

#[test]
fn synchronous_server_counter_is_independent_of_gpu_fences_and_checks_the_rate() {
    let mut d = faults::fixture();
    let hz = 24_000_000;
    Arc::get_mut(&mut d.0).unwrap().timestamp = Some(TimestampInfo {
        frequency_hz: hz,
        valid_bits: 36,
        reserved: 0,
    });
    let active = faults::test_fence(&d, Status::Active);
    let raw = (0xab << 56) | (1 << 36) | 123;
    // Preserve the full observation for header validation. Application
    // timestamps are narrowed only after the checks have succeeded.
    assert_eq!(d.system_with(|| Ok(raw), || Ok(hz)).unwrap(), raw);
    assert_eq!(active.status(), Status::Active);
    for rate in [0, hz - 1, hz + 1] {
        assert!(d.system_with(|| Ok(raw), || Ok(rate)).is_err());
    }
    assert!(
        d.system_with(|| Err(io::ErrorKind::WouldBlock.into()), || unreachable!())
            .is_err()
    );
    assert!(
        d.system_with(|| Ok(raw), || Err(io::ErrorKind::Unsupported.into()))
            .is_err()
    );
    assert!(
        d.system_with(
            || Ok(raw),
            || {
                d.0.lost.store(true, Ordering::Release);
                Ok(hz)
            }
        )
        .is_err()
    );
    assert_eq!(
        d.system_with(|| unreachable!(), || unreachable!())
            .unwrap_err()
            .raw_os_error(),
        Some(libc::ENODEV)
    );
}

#[test]
fn readback_keeps_system_ticks_across_the_vulkan_wrap_and_replays_the_slot() {
    let d = faults::fixture();
    let mut marker = token(&d, Status::Success);
    for (before, raw, after) in [
        ((1 << 36) - 1, 1 << 36, (1 << 36) + 1),
        ((1 << 36) - 1, (1 << 36) + 7, (1 << 36) + 7),
        (DOMAIN_MASK - 3, u64::MAX, 1),
        (DOMAIN_MASK - 3, 0, 1),
        (20, 20, 20),
        (17, (0xff << 56) | 22, 24),
    ] {
        marker.start = before;
        let read = |value| {
            marker.read_with(
                |bo, data| {
                    *data = if bo.handle() == marker.job.handle() {
                        descriptor(marker.slot.gpu_va() + OFFSET as u64, true)
                    } else {
                        stamp(before, value)
                    };
                    Ok(())
                },
                || Ok(after),
            )
        };
        let value = read(raw).unwrap();
        assert_eq!(value, raw & DOMAIN_MASK);
        assert_eq!(vulkan_ticks(value), raw & ((1 << 36) - 1));
        assert!(read(before ^ HALF_DOMAIN).is_err());
        assert!(read(after + 1).is_err());
    }
}

#[test]
fn completed_write_value_accepts_only_bounded_device_writeback() {
    let gpu = 0x2000018;
    let mut job = descriptor(gpu, true);
    for (start, raw, writeback, observed) in [
        (
            555_232_032_797u64,
            555_232_060_608u64,
            555_232_060_622u64,
            555_232_231_681u64,
        ),
        (
            555_378_618_681,
            555_378_642_509,
            555_378_642_516,
            555_378_793_716,
        ),
        (10, 11, 11, 12),
        (u64::MAX - 6, u64::MAX - 2, 1, 4),
    ] {
        let bytes = stamp(start, raw);
        job[8..16].copy_from_slice(&writeback.to_le_bytes());
        assert_eq!(
            ticks(start, observed, gpu, &job, &bytes).unwrap(),
            raw & DOMAIN_MASK
        );
        for bad in [
            raw.wrapping_sub(1),
            observed.wrapping_add(1),
            writeback ^ (1 << 63),
        ] {
            job[8..16].copy_from_slice(&bad.to_le_bytes());
            assert!(ticks(start, observed, gpu, &job, &bytes).is_err());
        }
        job[8..16].copy_from_slice(&writeback.to_le_bytes());
        for i in (0..8).chain(16..64) {
            let mut changed = job;
            changed[i] ^= 1;
            assert!(ticks(start, observed, gpu, &changed, &bytes).is_err());
        }
        assert!(ticks(start, observed, gpu, &job, &initial(start)).is_err());
    }
}

#[test]
fn completed_marker_accepts_a_short_wrap_at_the_implemented_counter_width() {
    let gpu = 0x2000018;
    let mut job = descriptor(gpu, true);
    for width in SYSTEM_TIMESTAMP_BITS..=64 {
        let top = u64::MAX >> (64 - width);
        let start = top - 6;
        let sample = top - 2;
        let bytes = stamp(start, sample);
        for writeback in [sample, top, 1, 4] {
            job[8..16].copy_from_slice(&writeback.to_le_bytes());
            assert_eq!(
                ticks(start, 4, gpu, &job, &bytes).ok(),
                Some(sample & DOMAIN_MASK),
                "counter width {width}, writeback {writeback}"
            );
        }
        for bad in [sample - 1, 5, 1 | (1 << 55)] {
            job[8..16].copy_from_slice(&bad.to_le_bytes());
            assert!(ticks(start, 4, gpu, &job, &bytes).is_err());
        }
    }
}

#[test]
fn low_bit_aliases_do_not_establish_a_completed_header_writeback() {
    let gpu = 0x2000018;
    let mut job = descriptor(gpu, true);
    let start = DOMAIN_MASK - 6;
    let bytes = stamp(start, DOMAIN_MASK - 2);
    let wide = DOMAIN_MASK + 2;
    // Only the first counter wrapped. On a wider counter the low 56 bits
    // of the interval are identical but the device-owned header differs.
    for (end, good, bad) in [(4, 1, wide), (DOMAIN_MASK + 5, wide, 1)] {
        job[8..16].copy_from_slice(&bad.to_le_bytes());
        assert!(ticks(start, end, gpu, &job, &bytes).is_err());
        job[8..16].copy_from_slice(&good.to_le_bytes());
        assert_eq!(
            ticks(start, end, gpu, &job, &bytes).unwrap(),
            DOMAIN_MASK - 2
        );
    }
    // Corrupt high bits cannot imply a wrap at a non-power-of-two width.
    let fake = 3u64 << SYSTEM_TIMESTAMP_BITS;
    job[8..16].copy_from_slice(&1u64.to_le_bytes());
    assert!(ticks(fake - 6, 4, gpu, &job, &stamp(fake - 6, fake - 2)).is_err());
    // A counterfeit sample alone must not suggest a wider modulus than
    // the pair of complete counter observations permits.
    assert!(ticks(start, 4, gpu, &job, &stamp(start, u64::MAX - 2)).is_err());
    let high = 1u64 << 56;
    job[8..16].copy_from_slice(&(high + 12).to_le_bytes());
    assert_eq!(
        ticks(high + 7, high + 14, gpu, &job, &stamp(high + 7, high + 11)).unwrap(),
        11
    );
}
