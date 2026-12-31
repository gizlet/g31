use g31_bifrost::{
    COMPUTE_BYTES, Error, JobHeader, JobType,
    blit::{Blit, Source::*},
};
#[path = "blit/decode.rs"]
mod decode;

const JOB: u64 = 0x02000000;
const CODE: u64 = 0x03000000;
const SRC: u64 = 0x04000000;
const DST: u64 = 0x09000000;

fn u32_at(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
}
fn ptr(bytes: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap())
}
fn image(b: Blit) -> Vec<[u8; COMPUTE_BYTES]> {
    let mut records = vec![[0xcc; COMPUTE_BYTES]; b.chunks().count()];
    b.encode(JOB, CODE, &mut records).unwrap();
    records
}

#[test]
fn independent_register_message_and_scoreboard_vectors() {
    // v7 format-0 vectors. Read r60 from the split high register pair,
    // form addresses from u0/u1 and stride u2.lo. STORE consumes r3.
    const COMMON: [[u32; 4]; 4] = [
        [0xc0000049, 0x80cb404b, 0xc0076593, 0x00000008],
        [0x00418249, 0x80cb604c, 0xc0076593, 0x00000008],
        [0x00000049, 0x9e064482, 0xc0076593, 0x00000008],
        [0x0041804d, 0x80cb1868, 0xc0071883, 0x00000008],
    ];
    const ADD_SRC: [u32; 4] = [0x0082814d, 0x80cb1868, 0xc0071883, 0x28000808];
    const LD32: [u32; 4] = [0x2000814b, 0x80cb1840, 0xc00031a3, 0x31400868];
    const LD8: [u32; 4] = [0x2000814b, 0x80cb1840, 0xc000d9a3, 0x31400868];
    const PATTERN: [u32; 4] = [0x00c38149, 0x80cb604c, 0xc0076593, 0x30000808];
    const ST32: [u32; 4] = [0x1000804b, 0x80cb1840, 0x0000b1a3, 0x01800060];
    const ST8: [u32; 4] = [0x1000804b, 0x80cb1840, 0x000081a3, 0x01800060];
    for (source, bytes, tail) in [
        (Copy(SRC), 4, &[ADD_SRC, LD32, ST32][..]),
        (Copy(SRC + 3), 4, &[ADD_SRC, LD8, ST8][..]),
        (Copy(SRC), 3, &[ADD_SRC, LD8, ST8][..]),
        (Fill(0x12345678), 64, &[PATTERN, ST32][..]),
    ] {
        let code = Blit::new(source, DST, bytes).unwrap().code();
        for (i, expected) in COMMON.iter().chain(tail).enumerate() {
            assert_eq!(
                std::array::from_fn(|n| u32_at(&code, i * 16 + 4 * n)),
                *expected,
                "clause {i}"
            );
        }
        assert!(
            code[(COMMON.len() + tail.len()) * 16..]
                .iter()
                .all(|&v| v == 0)
        );
    }
}

fn dispatch(g: &[u8]) -> (usize, usize) {
    let bits = u32_at(g, 32);
    let shifts = u32_at(g, 36);
    let x = (shifts >> 10) & 63;
    let y = (shifts >> 16) & 63;
    assert_eq!(shifts & 31, x);
    assert_eq!((shifts >> 5) & 31, x);
    assert_eq!(shifts >> 28, x);
    assert_eq!((shifts >> 22) & 63, y);
    assert_eq!(bits >> y, 0);
    let local = (bits & ((1 << x) - 1)) + 1;
    let groups = (bits >> x) + 1;
    assert_eq!(u32_at(g, 40), (local.ilog2() + 3) << 26);
    assert!((1..=64).contains(&local) && (1..=65535).contains(&groups));
    assert_eq!(u32_at(g, 240), 0x19000);
    assert_eq!(u32_at(g, 260), 31);
    ((local * groups) as usize, ptr(g, 336) as usize)
}

#[test]
fn exact_coverage_reference_including_short_tails_and_guards() {
    let source = (0..1300).map(|i| (i * 29 + 7) as u8).collect::<Vec<_>>();
    for n in [
        1usize, 2, 3, 4, 7, 63, 64, 65, 127, 128, 255, 256, 257, 260, 1025,
    ] {
        for (start, at) in [(4usize, 8usize), (1, 2), (4, 3), (3, 8)] {
            let transfer = Blit::new(Copy(SRC + start as u64), DST + at as u64, n as u64).unwrap();
            let mut actual = [0xa5; 1300];
            let mut visits = [0u8; 1300];
            for job in image(transfer) {
                let (lanes, width) = dispatch(&job);
                assert_eq!(width, if (start | at | n) % 4 == 0 { 4 } else { 1 });
                for lane in 0..lanes {
                    if width == 4 {
                        const WORD: u32 = 0x7fc1_2345;
                        let found = decode::invoke(&job, &transfer.code(), lane as u32, WORD);
                        let [from, to] = [328, 320].map(|at| ptr(&job, at) + 4 * lane as u64);
                        assert_eq!(found, (from, to, WORD));
                    }
                    let src = (ptr(&job, 328) - SRC) as usize + lane * width;
                    let dst = (ptr(&job, 320) - DST) as usize + lane * width;
                    for hit in &mut visits[dst..dst + width] {
                        *hit += 1;
                    }
                    actual[dst..dst + width].copy_from_slice(&source[src..src + width]);
                }
            }
            for i in 0..actual.len() {
                let written = (at..at + n).contains(&i);
                assert_eq!(visits[i], u8::from(written));
                assert_eq!(
                    actual[i],
                    if written {
                        source[start + i - at]
                    } else {
                        0xa5
                    }
                );
            }
        }
    }
}

#[test]
fn multi_job_fill_dispatch_is_serial_and_stays_inside_the_range() {
    let size = 4 * (64 * 65535 + 64 * 3 + 17);
    let records = image(Blit::new(Fill(0xcafe_0123), DST, size).unwrap());
    assert_eq!(records.len(), 3);
    let mut cursor = DST;
    for (i, job) in records.iter().enumerate() {
        let h = JobHeader::decode(job).unwrap();
        let base = JOB + i as u64 * 576;
        assert_eq!(
            (h.kind, h.barrier, h.index),
            (JobType::Compute, true, 1 + i as u16)
        );
        assert_eq!(h.dependencies, [i as u16, 0]);
        assert_eq!(h.next, if i == 2 { 0 } else { base + 576 });
        for (off, addr) in [
            (112, base + 320),
            (120, base + 192),
            (176, base + 256),
            (192, CODE),
            (320, cursor),
            (328, 0xcafe_0123),
        ] {
            assert_eq!(ptr(job, off), addr);
        }
        let (lanes, stride) = dispatch(job);
        assert_eq!((lanes, stride), ([64 * 65535, 192, 17][i], 4));
        cursor += (lanes * stride) as u64;
    }
    assert_eq!(cursor, DST + size);
    let last = image(Blit::new(Copy(SRC + 1), (1 << 32) - 3, 3).unwrap());
    assert_eq!(ptr(&last[0], 320), (1 << 32) - 3);
    assert_eq!(dispatch(&last[0]), (3, 1));
}

#[test]
fn range_alignment_alias_and_metadata_checks() {
    for (source, dst, n) in [
        (Copy(SRC), DST, 0),
        (Copy(SRC), DST, u64::MAX),
        (Copy(SRC), (1 << 32) - 3, 4),
        (Copy(SRC), SRC + 3, 4),
        (Copy(SRC + 3), SRC, 4),
        (Copy(SRC), SRC, 4),
        (Fill(0), DST + 1, 4),
        (Fill(1), DST, 5),
        (Copy(u64::MAX), DST, 2),
    ] {
        assert!(Blit::new(source, dst, n).is_err());
    }
    let mut output = [[0xa5; COMPUTE_BYTES]; 1];
    let valid = Blit::new(Copy(SRC), SRC + 7, 7).unwrap();
    assert_eq!(valid.encode(JOB, CODE, &mut []), Err(Error::InvalidJob));
    for (job, code) in [
        (JOB + 1, CODE),
        (JOB, CODE - 16),
        (JOB, JOB),
        (SRC, CODE),
        (JOB, SRC),
    ] {
        assert!(valid.encode(job, code, &mut output).is_err());
        assert_eq!(output[0], [0xa5; COMPUTE_BYTES]);
    }
}
