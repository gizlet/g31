use g31_bifrost::{
    Error, Transfer::*, WriteValue::*, decode_transfers, encode_transfers, ticks_to_ns,
};
const JC: u64 = 0x2000000;
const OUT: u64 = 0x4100000;

#[test]
fn binary_chain_vector_and_private_instances() {
    let ops = [
        Write {
            gpu: OUT,
            value: SystemTimestamp,
        },
        CacheFlush,
        Write {
            gpu: OUT + 8,
            value: U32(83),
        },
    ];
    let mut b = [0x55; 192];
    assert_eq!(encode_transfers(JC, &ops, &mut b), Ok(true));
    let mut expected = [0u8; 192];
    for (offset, n) in [
        (16, 0x00010005u32),
        (24, 0x02000040),
        (32, 0x04100000),
        (40, 2),
        (80, 0x00020107),
        (84, 1),
        (88, 0x02000080),
        (96, 0x00030007),
        (100, 3),
        (144, 0x00030105),
        (148, 2),
        (160, 0x04100008),
        (168, 6),
        (176, 83),
    ] {
        expected[offset..offset + 4].copy_from_slice(&n.to_le_bytes());
    }
    assert_eq!(expected, b);
    let mut seen = Vec::new();
    assert_eq!(decode_transfers(JC, &b, |op| seen.push(op)), Ok(true));
    assert_eq!(seen, ops);
    let mut b2 = [0; 192];
    encode_transfers(JC + 4096, &ops, &mut b2).unwrap();
    assert_ne!(b, b2);
    assert!(decode_transfers(JC + 4096, &b, |_| panic!()).is_err());
    for at in [
        0,
        4,
        8,
        16,
        19,
        20,
        24,
        32,
        44,
        72,
        81,
        84,
        88,
        96,
        100,
        112,
        145,
        149,
        152,
        159,
        176 + 7,
    ] {
        let mut copy = b;
        copy[at] ^= 1;
        assert!(
            decode_transfers(JC, &copy, |_| panic!()).is_err(),
            "byte {at}"
        );
    }
}

#[test]
fn clock_bit_is_local_to_each_chain() {
    for value in [SystemTimestamp, CycleCounter, U64(18)] {
        let mut b = [0; 64];
        let needs = encode_transfers(JC, &[Write { gpu: OUT, value }], &mut b).unwrap();
        assert_eq!(needs, !matches!(value, U64(_)));
        assert_eq!(decode_transfers(JC, &b, |_| {}), Ok(needs));
    }
    let mut data = [0x37; 128];
    let bad = [
        Write {
            gpu: OUT,
            value: U8(17),
        },
        Write {
            gpu: JC + 120,
            value: U64(33),
        },
    ];
    assert_eq!(encode_transfers(JC, &bad, &mut data), Err(Error::Overlap));
    assert_eq!(data, [0x37; 128]);
    assert_eq!(encode_transfers(JC, &[], &mut []), Err(Error::InvalidJob));
    assert_eq!(
        decode_transfers(JC, &data[..127], |_| panic!()),
        Err(Error::Truncated)
    );
}

#[test]
fn bounded_timestamp_conversion() {
    assert_eq!(ticks_to_ns(0, 0, 36, 24_000_000, 100), Ok(0));
    assert_eq!(ticks_to_ns(0, 240, 36, 24_000_000, 10_000), Ok(10_000));
    assert_eq!(ticks_to_ns(0, 1, 36, 24_000_000, 42), Ok(41));
    assert_eq!(ticks_to_ns((1 << 36) - 2, 1, 36, 1_000_000, 3000), Ok(3000));
    assert_eq!(ticks_to_ns(u64::MAX, 1, 64, 1_000_000, 2000), Ok(2000));
    assert_eq!(
        ticks_to_ns(0, 1 << 61, 64, 1_000_000_000, 1 << 62),
        Ok(1 << 61)
    );
    for (start, end, bits, freq, upper) in [
        (0, 1, 64, 0, 2),
        (0, 1, 0, 8, 2),
        (1, 2, 65, 8, 2),
        (10, 8, 36, 24_000_000, 1000),
        (0, 1, 36, 1_000_000_000, 1 << 36),
    ] {
        assert_eq!(
            ticks_to_ns(start, end, bits, freq, upper),
            Err(Error::InvalidClock)
        );
    }
}
