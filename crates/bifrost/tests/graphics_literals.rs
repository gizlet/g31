//! Decode EC0 explicitly and compare the executable tuple with its
//! uniform-pair counterpart. Constants are compared as bits, never as f32.
use g31_bifrost::isa::{
    Alu::{self, *},
    GraphicsOp::{self, *},
};

fn triple(op: GraphicsOp, next: GraphicsOp) -> [u8; 48] {
    let mut b = [0; 48];
    b[..32].copy_from_slice(&op.encode_extended(Some(next)).unwrap());
    let tail = match next {
        AlphaTest | Blend => next.encode(None).unwrap(),
        TexelAddress => next.encode(Some(TexelLoad)).unwrap(),
        _ => next.encode(Some(AlphaTest)).unwrap(),
    };
    b[32..].copy_from_slice(&tail);
    b
}

fn compare(op: GraphicsOp, push: GraphicsOp, pair: u64, next: GraphicsOp) {
    assert!(op.is_extended() && !push.is_extended());
    assert!(op.encode(Some(next)).is_err());
    assert!(push.encode_extended(Some(next)).is_err());
    let b = triple(op, next);
    let constant = u128::from_le_bytes(b[16..32].try_into().unwrap());
    assert_eq!(b[0] & 0xf8, 8);
    assert_eq!(b[1] >> 4, 4);
    assert_eq!(b[16], 0x70);
    let lo = (constant >> 8) as u64 & ((1 << 60) - 1);
    assert_eq!((lo << 4) | u64::from(b[1] & 15), pair);
    assert_eq!(constant >> 68 & ((1 << 56) - 1), 0);
    assert_eq!(b[31] >> 4, b[24] & 15);
    let mut tuple = *b.first_chunk::<16>().unwrap();
    tuple[0] |= 0x40;
    tuple[1] = 0x80;
    assert_eq!(tuple, push.encode(Some(next)).unwrap());
    let decoded = GraphicsOp::decode_extended(&b).unwrap();
    assert_eq!(&decoded.encode_extended(Some(next)).unwrap(), &b[..32]);
}

#[test]
fn all_low_nibbles_register_aliases_and_successor_waits_survive() {
    let mut state = 0xf407_953d_b831_e31au64;
    for i in 0..4096 {
        state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
        let dst = (i & 15) as u8;
        let x = ((i >> 4) & 15) as u8;
        let y = ((i >> 8) & 15) as u8;
        let src = ((i + 3) & 15) as u8;
        let next = [
            Interpolate,
            Sample2D,
            AlphaTest,
            Blend,
            TexelAddress,
            TexelLoad,
            Push { dst: 1, word: 63 },
        ][i % 7];
        let bits = match i {
            0 => 0,
            1 => 1,
            2 => 0x8000_0000,
            3 => 0x7f80_0000,
            4 => 0x7fc0_0001,
            5 => 0xff80_0001,
            6 => u32::MAX,
            _ => state as u32,
        };
        compare(
            Literal { dst, bits },
            Push { dst, word: 0 },
            u64::from(bits),
            next,
        );
        let add = (state >> 32) as u32;
        compare(
            FmaLiterals {
                dst,
                src: x,
                mul: bits,
                add,
            },
            FmaPair {
                dst,
                src: x,
                pair: 0,
            },
            u64::from(add) << 32 | u64::from(bits),
            next,
        );
        for op in [
            FAdd(src, x),
            FAdd(x, src),
            FSub(src, x),
            FSub(x, src),
            FMul(src, x),
            FMul(x, src),
            Fma(src, x, y),
            Fma(x, src, y),
            Fma(x, y, src),
            Fma(src, src, src),
        ] {
            compare(
                ArithmeticLiteral { dst, op, src, bits },
                ArithmeticPush {
                    dst,
                    op,
                    src,
                    word: 0,
                },
                u64::from(bits),
                next,
            );
        }
    }
}

#[test]
fn reject_bad_ports_constant_modifiers_and_continuations() {
    let mov = Literal {
        dst: 3,
        bits: 0x3f80_0001,
    };
    let bytes = triple(mov, AlphaTest);
    for n in 0..48 {
        assert!(GraphicsOp::decode_extended(&bytes[..n]).is_err());
    }
    for bit in (0..8).chain(12..43).chain(66..136).chain(164..256) {
        let mut bad = bytes;
        bad[bit / 8] ^= 1 << (bit % 8);
        assert!(GraphicsOp::decode_extended(&bad).is_err(), "bit {bit}");
    }
    let mut bad = bytes;
    bad[32..48].copy_from_slice(&Blend.encode(None).unwrap());
    assert!(GraphicsOp::decode_extended(&bad).is_err());
    assert!(mov.encode_extended(None).is_err());
    let invalid = |op: Alu, src| ArithmeticLiteral {
        dst: 0,
        op,
        src,
        bits: 42,
    };
    for op in [
        Literal { dst: 16, bits: 0 },
        FmaLiterals {
            dst: 1,
            src: 16,
            mul: 0,
            add: 1,
        },
        invalid(FAdd(2, 4), 5),
        invalid(FMul(1, 16), 16),
        invalid(Uniform(0), 0),
        invalid(Add(0, 1), 0),
        invalid(FMax(0, 1), 0),
    ] {
        assert!(op.encode_extended(Some(Blend)).is_err());
    }
}
