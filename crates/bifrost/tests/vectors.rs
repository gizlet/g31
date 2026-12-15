//! Independent, hand-derived little-endian vectors from v7.xml's job header,
//! payload, framebuffer and RGB target bit assignments. No hardware or Mesa
//! installation is required. These are layout checks, not device evidence.
use g31_bifrost::*;

const JOB: u64 = 0x0300_0000;
const DST: u64 = 0x0400_0000;
const COLOR: [u8; 4] = [0x21, 0x43, 0x65, 0x87];

fn image<const N: usize>(words: &[(usize, u32)]) -> [u8; N] {
    let mut data = [0; N];
    for &(word, value) in words {
        data[4 * word..4 * word + 4].copy_from_slice(&value.to_le_bytes());
    }
    data
}

#[test]
fn r36s_fragment_vector() {
    let expected: [u8; 512] = image(&[
        (4, 0x0001_0013),
        (9, 0x001d_0027),
        (10, 0x0300_0041),
        (20, 0x0300_0100),
        (24, 0x01df_027f),
        (26, 0x01df_027f),
        (27, 0x0100_1080),
        (28, 0x0001_0000),
        (48, 0x0400_0000),
        (49, 0x8688_8299),
        (56, 0x0400_0000),
        (58, 2560),
        (59, 0x0012_c000),
        (60, 0x8765_4321),
        (61, 0x8765_4321),
        (62, 0x8765_4321),
        (63, 0x8765_4321),
        (64, 0x0080_0080),
        (96, 0x0080_0080),
    ]);
    assert_eq!(
        encode_clear_rgba8(JOB, DST, 640, 480, 2560, COLOR).unwrap(),
        expected
    );
    let fb = ClearRgba8::decode(JOB, &expected).unwrap();
    assert_eq!(
        (fb.width, fb.height, fb.stride, fb.rgba),
        (640, 480, 2560, COLOR)
    );
    assert_eq!(fb.destination, DST);
    assert_eq!(fb.header.kind, JobType::Fragment);
}

#[test]
fn write_and_timestamp_vectors() {
    for (value, tag, lo, hi) in [
        (WriteValue::CycleCounter, 1, 0, 0),
        (WriteValue::SystemTimestamp, 2, 0, 0),
        (WriteValue::U8(0x7e), 4, 0x7e, 0),
        (WriteValue::U16(0xa5cf), 5, 0xa5cf, 0),
        (WriteValue::U32(0x12345678), 6, 0x12345678, 0),
        (
            WriteValue::U64(0x76543210_89abcdef),
            7,
            0x89abcdef,
            0x76543210,
        ),
    ] {
        let expected: [u8; 64] = image(&[
            (4, 0x00010005),
            (8, 0x04000000),
            (10, tag),
            (12, lo),
            (13, hi),
        ]);
        assert_eq!(encode_write_value(DST, value).unwrap(), expected);
        let decoded = WriteJob::decode(&expected).unwrap();
        assert_eq!((decoded.destination, decoded.value), (DST, value));
        assert_eq!(decoded.header.kind, JobType::WriteValue);
        assert_eq!(value.needs_cycle_count(), tag < 3);
    }
}

#[test]
fn descriptor_status_is_mutable() {
    let mut b = encode_write_value(DST, WriteValue::SystemTimestamp).unwrap();
    b[..16].copy_from_slice(&image::<16>(&[
        (0, 0x58),
        (1, 5),
        (2, 0x4000_1234),
        (3, 0xdead),
    ]));
    let h = WriteJob::decode(&b).unwrap().header;
    assert_eq!(
        (h.exception_status, h.first_incomplete_task, h.fault_pointer),
        (0x58, 5, 0xdead_4000_1234)
    );
}

#[test]
fn reject_bad_address_ranges_and_extent() {
    for (job, dst, w, h, stride, reason) in [
        (JOB, 0, 16, 16, 64, Error::InvalidAddress),
        (JOB, DST + 1, 16, 16, 64, Error::Misaligned),
        (JOB + 1, DST, 16, 16, 64, Error::Misaligned),
        (JOB, JOB - 64, 1, 2, 64, Error::Overlap),
        (JOB, JOB + 448, 1, 1, 64, Error::Overlap),
        (JOB, DST, 0, 1, 64, Error::InvalidExtent),
        (JOB, DST, 1, 65537, 64, Error::InvalidExtent),
        (JOB, DST, 17, 1, 64, Error::InvalidStride),
        (JOB, DST, 1, 1, 36, Error::InvalidStride),
        (JOB, DST, 65536, 65536, 262144, Error::InvalidStride),
        (JOB, 0xffff_ffc0, 1, 2, 64, Error::InvalidAddress),
        (u64::MAX - 63, DST, 16, 16, 64, Error::InvalidAddress),
    ] {
        assert_eq!(
            encode_clear_rgba8(job, dst, w, h, stride, COLOR),
            Err(reason)
        );
    }
    assert!(encode_write_value(0xffff_fff8, WriteValue::U64(0)).is_ok());
    assert_eq!(
        encode_write_value(0xffff_fffc, WriteValue::SystemTimestamp),
        Err(Error::Misaligned)
    );
}

#[test]
fn padded_pitch_and_tile_edges_round_trip() {
    for w in [1u32, 15, 16, 17, 31, 33, 640, 1024, 65535, 65536] {
        let pitch = (w * 4).next_multiple_of(64) + 64;
        for h in [1, 16, 18, 768] {
            let b = encode_clear_rgba8(JOB + 64, DST, w, h, pitch, COLOR).unwrap();
            let fb = ClearRgba8::decode(JOB + 64, &b).unwrap();
            assert_eq!((fb.width, fb.height, fb.stride), (w, h, pitch));
        }
    }
}

#[test]
fn reject_reserved_bits_and_wrong_relocations() {
    let b = encode_clear_rgba8(JOB, DST, 640, 480, 2560, COLOR).unwrap();
    assert!(ClearRgba8::decode(JOB + 64, &b).is_err());
    for at in [
        16, 17, 18, 20, 24, 32, 36, 40, 48, 64, 80, 104, 108, 113, 116, 191, 192, 197, 200, 220,
        229, 232, 236, 244, 256, 260, 384, 511,
    ] {
        let mut copy = b;
        copy[at] ^= 1;
        assert!(ClearRgba8::decode(JOB, &copy).is_err(), "byte {at}");
    }
    for size in 0..512 {
        assert_eq!(ClearRgba8::decode(JOB, &b[..size]), Err(Error::Truncated));
    }
    let q = encode_write_value(DST, WriteValue::CycleCounter).unwrap();
    for at in [16, 17, 18, 20, 24, 32, 40, 44, 48, 55, 56, 63] {
        let mut copy = q;
        copy[at] ^= 1;
        assert!(WriteJob::decode(&copy).is_err(), "byte {at}");
    }
}

fn compare(actual: &[u8], expected: &[u8]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a, e, "byte {i:#x}");
    }
}

#[test]
fn full_probe_images_against_independent_vectors() {
    const BASE: u64 = 0x0200_0000;
    compare(
        &encode_clear_rgba8(BASE, DST, 32, 32, 128, [17, 85, 201, 255]).unwrap(),
        include_bytes!("v7/js0-clear.bin"),
    );
    compare(
        &encode_write_value(DST, WriteValue::U64(0x4d61_6c69_4733_3121)).unwrap(),
        include_bytes!("v7/js1-write.bin"),
    );
    compare(
        &encode_write_value(DST, WriteValue::SystemTimestamp).unwrap(),
        include_bytes!("v7/js1-timestamp.bin"),
    );
    compare(
        &encode_scalar_compute(BASE, 0x0300_0000, 208, DST, &[91, 37, 12]).unwrap(),
        include_bytes!("v7/js1-compute.bin"),
    );
    let mut code = [0; 208];
    use g31_bifrost::isa::{self, Alu};
    for (i, (dst, op)) in [
        (0, Alu::Uniform(0)),
        (1, Alu::Uniform(1)),
        (2, Alu::Uniform(2)),
        (3, Alu::Mul(0, 1)),
        (0, Alu::Add(3, 2)),
    ]
    .into_iter()
    .enumerate()
    {
        code[i * 16..i * 16 + 16].copy_from_slice(&isa::alu(dst, op, i == 4).unwrap());
    }
    code[80..96].copy_from_slice(&isa::store_and_end(0).unwrap());
    compare(&code, include_bytes!("v7/mad.bin"));
}
