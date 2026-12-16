use super::*;
use Expr::*;
use Type::*;

#[test]
fn rounding_is_per_instruction_with_signed_zero_and_one_fused_step() {
    let bits = f32::to_bits;
    let x = 1. + f32::EPSILON;
    let y = 1. - f32::EPSILON;
    let a = fp::fma(bits(x), bits(y), bits(-1.)).unwrap();
    assert_eq!(a, bits(x.mul_add(y, -1.)));
    assert_ne!(a, bits(x * y - 1.));
    for x in [-0., 0., -1., 1., 0.5, -0.5, 1.5, -1.5, 2.5, -2.5] {
        assert_eq!(fp::even(bits(x)), Some(bits(x.round_ties_even())));
        for z in [0., -0.] {
            assert_eq!(
                fp::fma(bits(x), bits(-0.), bits(z)),
                Some(bits(x.mul_add(-0., z)))
            );
        }
    }
    for x in [1., 1. + f32::EPSILON, -1., -1. - f32::EPSILON] {
        let half = f32::EPSILON * 0.5 * x.signum();
        assert_eq!(fp::fma(bits(x), bits(1.), bits(half)), Some(bits(x + half)));
    }
    for x in [f32::NAN, f32::INFINITY, f32::from_bits(1)] {
        assert_eq!(fp::fma(bits(x), bits(1.), 0), None);
        assert_eq!(fp::even(bits(x)), None);
    }
    assert_eq!(fp::fma(bits(f32::MAX), bits(2.), 0), None);
    assert_eq!(fp::fma(bits(f32::MIN_POSITIVE), bits(0.5), 0), None);
    assert_eq!(
        fp::fma(bits(f32::MAX), bits(1.), bits(1.)),
        Some(bits(f32::MAX))
    );
}

#[test]
fn only_exact_literal_casts_are_eligible_and_uniforms_and_tables_are_opaque() {
    let literal = [Literal(U32, u32::MAX)];
    let cast = |signed| IntegerToFloat { input: 0, signed };
    assert_eq!(
        evaluate(cast(true), &literal, &[None]),
        Some((-1f32).to_bits())
    );
    assert_eq!(evaluate(cast(false), &literal, &[None]), None);
    assert_eq!(fp::integer(1 << 24, false), Some(16777216f32.to_bits()));
    assert_eq!(fp::integer((1 << 24) + 1, false), None);
    assert_eq!(evaluate(cast(false), &[Input(U32, 4)], &[None]), None);
    let fixed = [Some(1f32.to_bits())];
    for op in [
        SinTable(0),
        CosTable(0),
        ReciprocalSqrt(0),
        Reciprocal(0),
        Input(F32, 5),
    ] {
        assert_eq!(evaluate(op, &literal, &fixed), None);
    }
}

#[test]
fn budget_prefers_the_larger_exclusive_branch_and_keeps_all_dynamic_inputs() {
    let nodes = [
        Literal(F32, 1f32.to_bits()),
        Literal(F32, 2f32.to_bits()),
        FAdd(0, 1),
        FMul(2, 1), // 6
        FMul(1, 1),
        FAdd(4, 1),
        FAdd(5, 4), // 10, with a shared predecessor
        Input(F32, 4),
        FAdd(3, 7),
        FSub(8, 6),
    ];
    let mut slots = vec![Push::Block(0); 61];
    let cuts = plan(&nodes, None, &[9], &slots).unwrap();
    assert_eq!(
        cuts.iter().flatten().copied().collect::<Vec<_>>(),
        [10f32.to_bits()]
    );
    assert_eq!(cuts[6], Some(10f32.to_bits()));
    slots.push(Push::Uniform(1));
    assert!(plan(&nodes, None, &[9], &slots).is_none());
    slots[0] = Push::Literal(6f32.to_bits());
    let hits = plan(&nodes, None, &[9], &slots).unwrap();
    assert_eq!(hits[3], Some(6f32.to_bits()));
    assert_eq!(hits[6], None);
    assert!(plan(&[Fma(0, 0, 0)], None, &[0], &[]).is_none());
}
