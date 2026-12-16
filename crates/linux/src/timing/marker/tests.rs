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
            value & ((1 << 36) - 1)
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
