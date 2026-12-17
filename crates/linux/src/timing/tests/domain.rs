use super::*;

fn host(ns: u64) -> Host {
    Host {
        before: ns,
        boot: ns + 400,
        after: ns + 10,
        raw: ns + 200,
    }
}

#[test]
fn modular_probe_rejects_every_untouched_slot_even_when_all_ones_is_valid() {
    let times = [host(100), host(1100)];
    let hz = [24_000_000; 2];
    let ids = [1, 2, 3, 4];
    let m = marker::DOMAIN_MASK;
    let ticks = [m - 4, m - 3, m - 2, u64::MAX, 2, 5];
    let r = report(times, hz, ticks, ids).unwrap();
    assert_eq!(r.fragment_ticks, [m, 2]);
    assert_eq!(r.fragment_ns, 125);
    let sentinel = sentinel(ticks[0]);
    let untouched = u64::from_le_bytes(sentinel[..8].try_into().unwrap());
    for i in 1..=4 {
        let mut stale = ticks;
        stale[i] = untouched;
        assert!(report(times, hz, stale, ids).is_err());
    }
    let mut pair = sentinel;
    pair[..8].copy_from_slice(&ticks[1].to_le_bytes());
    pair[8..16].copy_from_slice(&ticks[2].to_le_bytes());
    assert_eq!(
        decode_markers::<2>(&pair, ticks[0]).unwrap(),
        [m - 3, m - 2]
    );
    assert!(decode_markers::<1>(&pair, ticks[0]).is_err());
    for at in 16..24 {
        let mut bad = pair;
        bad[at] ^= 1;
        assert!(decode_markers::<2>(&bad, ticks[0]).is_err());
    }
}

#[test]
fn elapsed_guard_excludes_suspend_overflow_and_ambiguous_or_unbounded_gpu_deltas() {
    let guard = TimestampGuard {
        start: host(100),
        frequency_hz: 24_000_000,
    };
    let end = host(1100);
    for n in [0, 1, 23, 24, 25] {
        guard.validate_at(n, end).unwrap();
    }
    for n in [26, marker::HALF_DOMAIN, marker::DOMAIN_MASK, u64::MAX] {
        assert!(guard.validate_at(n, end).is_err());
    }
    for bad in [host(90), Host { raw: 1, ..end }, Host { boot: 1700, ..end }] {
        assert!(guard.validate_at(1, bad).is_err());
    }
    assert!(
        TimestampGuard {
            frequency_hz: 0,
            ..guard
        }
        .validate_at(1, end)
        .is_err()
    );
    // Even a zero delta cannot establish a duration if an entire domain
    // might have elapsed while waiting for publication.
    let wrap_ns =
        ((1u128 << SYSTEM_TIMESTAMP_BITS) * 1_000_000_000 / u128::from(guard.frequency_hz)) as u64;
    assert!(guard.validate_at(0, host(100 + wrap_ns)).is_err());
}

#[test]
fn three_markers_share_one_clock_window_even_when_the_counter_wraps() {
    let guard = TimestampGuard {
        start: host(100),
        frequency_hz: 24_000_000,
    };
    let end = host(1100);
    let m = marker::DOMAIN_MASK;
    let pair = |ticks| guard.intervals_at(ticks, end);
    assert_eq!(pair([m - 2, m, 1]).unwrap(), ([2, 2], [83, 83]));
    assert_eq!(pair([m, 0, 3]).unwrap(), ([1, 3], [41, 125]));
    assert_eq!(pair([11; 3]).unwrap(), ([0, 0], [0, 0]));
    assert_eq!(pair([0, 24, 24]).unwrap(), ([24, 0], [1000, 0]));
    for bad in [
        [0, 16, 32], // either half would fit, their sum cannot
        [1, 3, 2],
        [m, 1, m],
        [0, marker::HALF_DOMAIN, marker::HALF_DOMAIN],
        [m + 1, 0, 0],
        [0, m + 1, 0],
        [0, 0, m + 1],
    ] {
        assert!(pair(bad).is_err());
    }
    assert!(
        guard
            .intervals_at([3; 3], Host { boot: 1700, ..end })
            .is_err()
    );
}
