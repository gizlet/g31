use super::*;
use Op::*;

const REUSE: SampleAlu = SampleAlu {
    reuse: true,
    direct_export: false,
};
const EXPORT: SampleAlu = SampleAlu {
    reuse: false,
    direct_export: true,
};

fn scale() -> Vec<Op> {
    let product = ArithmeticPush {
        dst: 1,
        op: Alu::FMul(14, 0),
        src: 0,
        word: 0,
    };
    let add = |word| ArithmeticPush {
        dst: 8,
        op: Alu::FAdd(1, 0),
        src: 0,
        word,
    };
    vec![
        Interpolate,
        Move { dst: 14, src: 8 },
        Move { dst: 15, src: 9 },
        product,
        add(1),
        Sample2DAt(0),
        Move { dst: 9, src: 15 },
        product,
        add(2),
        Sample2DAt(0),
        AlphaTest,
        BlendTarget(0),
    ]
}

fn unchanged(ops: Vec<Op>, opt: SampleAlu) {
    let mut next = ops.clone();
    assert_eq!(compact(&mut next, opt, 3), 0);
    assert_eq!(next, ops);
}

#[test]
fn sample_reuse_rejects_clobbers_live_temporaries_and_occupied_carry() {
    assert_eq!(compact(&mut scale(), REUSE, 3), 1);
    for (at, op) in [
        (5, Move { dst: 12, src: 1 }), // The first product has another consumer.
        (6, Move { dst: 14, src: 3 }), // Same index, different input.
        (9, Move { dst: 9, src: 1 }),  // The second product has another consumer.
        (6, Interpolate),
        (6, TexelLoad),
    ] {
        let mut ops = scale();
        ops.insert(at, op);
        unchanged(ops, REUSE);
    }
    let mut ops = scale();
    for dst in [4, 5, 6, 7, 12, 13, 15] {
        ops.insert(6, Move { dst, src: 2 });
    }
    // The input's last use after the pair keeps the final carry occupied.
    ops.insert(ops.len() - 2, Move { dst: 2, src: 14 });
    unchanged(ops, REUSE);
}

#[test]
fn sample_compaction_never_hides_bad_registers_or_uniform_operands() {
    for op in [
        Move { dst: 16, src: 1 },
        Move { dst: 1, src: 255 },
        Arithmetic {
            dst: 8,
            op: Alu::FMul(16, 0),
        },
        ArithmeticPush {
            dst: 1,
            op: Alu::FAdd(8, 1),
            src: 0,
            word: 0,
        },
        ArithmeticPush {
            dst: 1,
            op: Alu::FAdd(8, 1),
            src: 1,
            word: 3,
        },
        Push { dst: 1, word: 64 },
    ] {
        let mut ops = scale();
        ops.insert(6, op);
        unchanged(ops, REUSE);
    }
    let mut ops = scale();
    ops.insert(6, Push { dst: 1, word: 64 });
    assert_eq!(compact(&mut ops, REUSE, 65), 0);
}

#[test]
fn sample_export_preserves_interfering_outputs_and_live_sources() {
    let mut ops = scale();
    let at = ops.len() - 2;
    ops.insert(
        at,
        Arithmetic {
            dst: 7,
            op: Alu::FAdd(0, 1),
        },
    );
    ops.insert(at + 1, Move { dst: 0, src: 7 });
    assert_eq!(compact(&mut ops.clone(), EXPORT, 3), 1);
    for (pos, op) in [
        (at + 1, Move { dst: 1, src: 0 }), // Read before the copy.
        (at + 1, Move { dst: 0, src: 2 }), // Write before the copy.
        (at + 1, Move { dst: 8, src: 7 }), // Temporary still needed.
        (at + 2, Move { dst: 8, src: 7 }), // Live after the copy.
    ] {
        let mut next = ops.clone();
        next.insert(pos, op);
        unchanged(next, EXPORT);
    }
}
