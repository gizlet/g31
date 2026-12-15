use g31_bifrost::{
    isa::{Alu, alu, store_and_end},
    *,
};

fn words(clause: [u8; 16]) -> [u32; 4] {
    std::array::from_fn(|i| u32::from_le_bytes(clause[4 * i..4 * i + 4].try_into().unwrap()))
}

#[test]
fn indexed_store_clauses_use_global_x_without_clobbering_the_result() {
    let sequence = isa::indexed_store_and_end(0).unwrap().map(words);
    // MOV r1,r60. Double twice to scale by 4. Add u0.lo and serialize
    // before STORE.i32 r0,[r1,u0.hi]. All are independent 128-bit clauses.
    assert_eq!(
        sequence,
        [
            [0xc0410049, 0x80cb404b, 0xc0076593, 0x00000008],
            [0x1041004d, 0x80cb1868, 0xc0071803, 0x00000008],
            [0x1041004d, 0x80cb1868, 0xc0071803, 0x00000008],
            [0x1041804d, 0x80cb1868, 0xc0071883, 0x30000808],
            [0x1000804b, 0x80cb1840, 0x0000b1a3, 0x01800000],
        ]
    );
    for result in 1..16 {
        let suffix = isa::indexed_store_and_end(result).unwrap().map(words);
        assert_eq!(suffix[0], [0xc0000049, 0x80cb404b, 0xc0076593, 0x00000008]);
        assert_eq!(suffix[4][0], 0x0000804b);
        assert_eq!(suffix[4][3], 0x01800000 | u32::from(result) << 5);
    }
    assert_eq!(isa::indexed_store_and_end(16), Err(Error::InvalidRegister));
    assert_eq!(
        alu(16, Alu::GlobalInvocationX, false),
        Err(Error::InvalidRegister)
    );
}

#[test]
fn indexed_grid_encodes_exact_non_power_of_two_and_maximum_workloads() {
    for (groups, local, packed, shifts, split) in [
        (1, 1, 0, 0, 0x0c000000),
        (3, 5, 20, 0x31450c63, 0x14000000),
        (7, 63, 446, 0x624918c6, 0x20000000),
        (65535, 64, 4194239, 0x659618c6, 0x24000000),
    ] {
        let grid = Dispatch1D::new(groups, local).unwrap();
        let top = (1u64 << 32) - grid.output_bytes();
        let job = grid.encode(JOB, CODE, 256, top, &[1, 2, 3]).unwrap();
        let at = |i: usize| u32::from_le_bytes(job[i..i + 4].try_into().unwrap());
        assert_eq!((at(32), at(36), at(40)), (packed, shifts, split));
        assert_eq!((at(240), at(320), at(324)), (0x19000, top as u32, 0));
        assert_eq!(
            grid.output_bytes(),
            4 * u64::from(groups) * u64::from(local)
        );
        assert_eq!(
            grid.encode(JOB, CODE, 256, top + 4, &[]),
            Err(Error::InvalidAddress)
        );
    }
    let grid = Dispatch1D::new(2, 3).unwrap();
    assert_eq!(
        grid.encode(JOB, CODE, 256, CODE - 20, &[]),
        Err(Error::Overlap)
    );
    assert_eq!(
        grid.encode(JOB + 64, CODE, 256, JOB + 60, &[]),
        Err(Error::Overlap)
    );
    assert_eq!(
        grid.encode(JOB, CODE, 256, DST + 2, &[]),
        Err(Error::Misaligned)
    );
    for (groups, local) in [(0, 1), (1, 0), (1, 65), (65536, 1), (u32::MAX, u32::MAX)] {
        assert_eq!(Dispatch1D::new(groups, local), Err(Error::InvalidExtent));
    }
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
