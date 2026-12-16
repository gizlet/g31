//! Host PFN output and device-copy layout are checked independently.
use super::*;

type Values = [u64; 4];
pub(super) const NONE: [bool; 4] = [false; 4];
pub(super) const PAIR: [bool; 4] = [false, true, true, false];
pub(super) const LAST: [bool; 4] = [false, false, true, false];

fn read(
    d: &ash::Device,
    pool: vk::QueryPool,
    rows: std::ops::Range<usize>,
    ready: [bool; 4],
    flags: Flags,
) -> Values {
    let available = flags.contains(Flags::WITH_AVAILABILITY);
    let complete = ready[rows.clone()].iter().all(|v| *v);
    assert!(complete || (available && !flags.contains(Flags::WAIT)));
    let width = if flags.contains(Flags::TYPE_64) { 8 } else { 4 };
    let row = width * (1 + usize::from(available));
    let stride = row + 2 * width;
    let required = (rows.len() - 1) * stride + row;
    let mut data = [0xd5d5_d5d5_d5d5_d5d5u64; 16];
    assert!(required + 16 <= size_of_val(&data));
    // SAFETY: the raw PFN lets the fixture pass a padded stride and
    // exactly the required byte count, with an 8-byte aligned destination.
    let rc = unsafe {
        (d.fp_v1_0().get_query_pool_results)(
            d.handle(),
            pool,
            rows.start as u32,
            rows.len() as u32,
            required,
            data.as_mut_ptr().add(1).cast(),
            stride as u64,
            flags,
        )
    };
    assert_eq!(
        rc,
        if complete {
            vk::Result::SUCCESS
        } else {
            vk::Result::NOT_READY
        }
    );
    let bytes =
        unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), size_of_val(&data)) };
    for (i, &byte) in bytes.iter().enumerate() {
        if i < 8 || i >= required + 8 || (i - 8) % stride >= row {
            assert_eq!(byte, 0xd5, "query output padding at byte {i}");
        }
    }
    let word = |off: usize| {
        if width == 8 {
            u64::from_ne_bytes(bytes[off..off + 8].try_into().unwrap())
        } else {
            u64::from(u32::from_ne_bytes(bytes[off..off + 4].try_into().unwrap()))
        }
    };
    let mut values = [0; 4];
    for (index, slot) in rows.enumerate() {
        let off = 8 + index * stride;
        if available {
            assert_eq!(
                word(off + width) != 0,
                ready[slot],
                "availability of slot {slot}"
            );
        }
        // Unavailable results without PARTIAL can be poison. Only inspect
        // the availability word for those entries.
        if ready[slot] {
            values[slot] = word(off)
        }
    }
    values
}

pub(super) fn wait(d: &ash::Device, pool: vk::QueryPool) -> Values {
    read(
        d,
        pool,
        1..3,
        PAIR,
        Flags::TYPE_64 | Flags::WITH_AVAILABILITY | Flags::WAIT,
    )
}

fn narrow(value: u64, raw: u64) {
    // No maintenance7 was requested. Overflow can wrap or saturate.
    assert!(value == u64::from(raw as u32) || value == raw.min(u64::from(u32::MAX)));
}

pub(super) fn inspect(d: &ash::Device, pool: vk::QueryPool, ready: [bool; 4], mask: u64) -> Values {
    let wide = read(
        d,
        pool,
        0..4,
        ready,
        Flags::TYPE_64 | Flags::WITH_AVAILABILITY,
    );
    let small = read(d, pool, 0..4, ready, Flags::WITH_AVAILABILITY);
    for i in 0..4 {
        if ready[i] {
            assert_eq!(wide[i] & !mask, 0);
            narrow(small[i], wide[i]);
        }
    }
    if ready == PAIR {
        assert_eq!(read(d, pool, 1..3, PAIR, Flags::TYPE_64), wide);
        assert_eq!(wait(d, pool), wide);
        let short = read(d, pool, 1..3, PAIR, Flags::WAIT);
        for slot in [1, 2] {
            narrow(short[slot], wide[slot]);
        }
    }
    wide
}

pub(super) fn copies(data: &[u32], pair: [u64; 2]) {
    // Two 64-bit records with 32-byte stride followed by two 32-bit
    // records with 16-byte stride. Check the padding after every pair.
    let (wide, small) = data.split_at(16);
    assert_eq!(small.len(), 8);
    for (row, tick) in pair.into_iter().enumerate() {
        let a = &wide[8 * row..][..8];
        let b = &small[4 * row..][..4];
        assert_eq!(u64::from(a[0]) | (u64::from(a[1]) << 32), tick);
        assert_ne!(a[2] | a[3], 0);
        narrow(u64::from(b[0]), tick);
        assert_ne!(b[1], 0);
        assert!(a[4..].iter().chain(&b[2..]).all(|&v| v == GUARD));
    }
}
