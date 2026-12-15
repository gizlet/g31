use g31_bifrost::{
    isa::{Alu, alu, store_and_end},
    *,
};

fn words(clause: [u8; 16]) -> [u32; 4] {
    std::array::from_fn(|i| u32::from_le_bytes(clause[4 * i..4 * i + 4].try_into().unwrap()))
}

#[test]
fn format_zero_vectors() {
    // One tuple per clause. Independent word assignments for:
    // MOV r0,u1.lo; IMUL r2,r0,r1; IADD r4,r2,r3; STORE r4,[u0].
    assert_eq!(
        words(alu(0, Alu::Uniform(0), false).unwrap()),
        [0x00008149, 0x80cb604c, 0xc0076593, 0x00000008]
    );
    assert_eq!(
        words(alu(2, Alu::Mul(0, 1), false).unwrap()),
        [0x00820049, 0x9e064482, 0xc0076593, 0x00000008]
    );
    assert_eq!(
        words(alu(4, Alu::Add(2, 3), true).unwrap()),
        [0x2104004d, 0x80cb1e86, 0xc0071823, 0x30000808]
    );
    assert_eq!(
        words(store_and_end(4).unwrap()),
        [0x0000804b, 0x80cb1844, 0x0000b1b3, 0x01800080]
    );
}

#[test]
fn scalar_ports() {
    // Read ports 0 and 1 must be ordered. FMA src2 may also read port 2.
    for (x, y, z) in [(2, 4, 7), (15, 3, 13), (3, 3, 12), (4, 2, 4), (8, 8, 8)] {
        let w = words(alu(0, Alu::Fma(x, y, z), false).unwrap());
        let control = (w[1] >> 7) & 15;
        let ports = [(w[0] >> 28) & 15, (w[1] >> 1) & 63, (w[0] >> 22) & 63];
        let bits = w[1] >> 11;
        for (n, register) in [x, y, z].into_iter().enumerate() {
            let selector = (bits >> (n * 3)) & 7;
            assert_eq!(ports[selector as usize], u32::from(register));
        }
        if x != y && y != z && x != z {
            assert_eq!(control, 3);
        } else if x == y && y == z {
            assert_eq!(control, 0);
            assert_eq!(ports[1] >> 2, 9);
        } else {
            assert_eq!(control, 9);
        }
    }
    assert_eq!(store_and_end(16), Err(Error::InvalidRegister));
    assert_eq!(alu(0, Alu::Sub(16, 0), true), Err(Error::InvalidRegister));
    assert_eq!(alu(0, Alu::Uniform(62), true), Err(Error::InvalidUniform));
}

const JOB: u64 = 0x2000000;
const CODE: u64 = 0x3000000;
const DST: u64 = 0x4000000;

#[test]
fn compute_descriptor_addresses() {
    let job = encode_scalar_compute(JOB, CODE, 208, DST, &[9, 11, 8]).unwrap();
    let ptr = |i| u64::from_le_bytes(job[i..i + 8].try_into().unwrap());
    assert_eq!(JobHeader::decode(&job).unwrap().kind, JobType::Compute);
    assert_eq!(ptr(32), 0);
    assert_eq!(ptr(40), 0x0c000000);
    assert_eq!(ptr(64), 3);
    assert_eq!(ptr(112), JOB + 320);
    assert_eq!(ptr(120), JOB + 192);
    assert_eq!(ptr(176), JOB + 256);
    assert_eq!(ptr(192), CODE);
    assert_eq!(ptr(208), 0x2000);
    assert_eq!(ptr(240), 3 << 15);
    assert_eq!(ptr(256), 31 << 32);
    assert_eq!(ptr(320), DST);
    assert_eq!(ptr(328), 9 | 11 << 32);
    assert_eq!(ptr(336), 8);
}

#[test]
fn reject_cross_segment_and_self_modification() {
    for (code, len, dst, why) in [
        (CODE, 128, DST, Error::InvalidAddress),
        (CODE - 16, 208, DST, Error::InvalidAddress),
        (CODE, 208, JOB + 328, Error::Overlap),
        (CODE, 208, CODE + 192, Error::Overlap),
        (JOB + 256, 208, DST, Error::Overlap),
        (CODE + 1, 208, DST, Error::Misaligned),
    ] {
        assert_eq!(encode_scalar_compute(JOB, code, len, dst, &[]), Err(why));
    }
    assert_eq!(
        encode_scalar_compute(JOB, CODE, 208, DST, &[0; 63]),
        Err(Error::InvalidUniform)
    );
}
