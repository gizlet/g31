//! Instructions for bits, for wide sums and products and for the parts of a
//! float.
use super::*;

const UINT: u32 = 20;
const EXT: u32 = 21;
/// Two of the same type.
const UINTS: u32 = 22;
const INTS: u32 = 23;
const FLOATS: u32 = 24;
const FLOAT_AND_INT: u32 = 25;
const FLOAT_LOCAL: u32 = 26;
const INT_LOCAL: u32 = 27;
const HALF: u32 = 28;
const FULL: u32 = 29;
const ONE: u32 = 30;
const FIVE: u32 = 31;
const TWELVE: u32 = 32;
/// The words of the input, as integers without and with a sign.
const A: u32 = 50;
const B: u32 = 51;
const SIGNED_A: u32 = 52;
const SIGNED_B: u32 = 53;
/// The input itself, and its first component.
const BOTH: u32 = 54;
const X: u32 = 55;
/// Variables of a function.
const NUMBER: u32 = 56;
const COUNT: u32 = 57;

/// The words that `body` leaves in `results`, which are integers without a sign
/// or floats.
fn words(input: [u32; 2], body: Code, results: [(u32, u32); 2]) -> [u32; 2] {
    let import = [
        EXT,
        u32::from_le_bytes(*b"GLSL"),
        u32::from_le_bytes(*b".std"),
        u32::from_le_bytes(*b".450"),
        0,
    ];
    let constants: Code = &[
        (21, &[UINT, 32, 0]),
        (30, &[UINTS, UINT, UINT]),
        (30, &[INTS, INT, INT]),
        (30, &[FLOATS, FLOAT, FLOAT]),
        (30, &[FLOAT_AND_INT, FLOAT, INT]),
        (32, &[FLOAT_LOCAL, 7, FLOAT]),
        (32, &[INT_LOCAL, 7, INT]),
        (43, &[UINT, HALF, 16]),
        (43, &[UINT, FULL, 0xffff]),
        (43, &[UINT, ONE, 1]),
        (43, &[INT, FIVE, 5]),
        (43, &[INT, TWELVE, 12]),
    ];
    let mut code = vec![
        (59, vec![FLOAT_LOCAL, NUMBER, 7]),
        (59, vec![INT_LOCAL, COUNT, 7]),
        (61, vec![VEC2, BOTH, INPUT]),
        (81, vec![FLOAT, X, BOTH, 0]),
        (81, vec![FLOAT, 58, BOTH, 1]),
        (124, vec![UINT, A, X]),
        (124, vec![UINT, B, 58]),
        (124, vec![INT, SIGNED_A, X]),
        (124, vec![INT, SIGNED_B, 58]),
    ];
    code.extend(body.iter().map(|&(op, args)| (op, args.to_vec())));
    // Two halves of each word as floats.
    let mut halves = vec![VEC4, 190];
    for (k, (id, ty)) in (0..).zip(results) {
        let at = 180 + 5 * k;
        if ty == UINT {
            code.push((83, vec![UINT, at, id]));
        } else {
            code.push((124, vec![UINT, at, id]));
        }
        code.push((199, vec![UINT, at + 1, at, FULL]));
        code.push((194, vec![UINT, at + 2, at, HALF]));
        code.push((112, vec![FLOAT, at + 3, at + 1]));
        code.push((112, vec![FLOAT, at + 4, at + 2]));
        halves.extend([at + 3, at + 4]);
    }
    code.push((80, halves));
    code.push((62, vec![OUTPUT, 190]));
    let code: Vec<_> = code.iter().map(|(op, args)| (*op, &args[..])).collect();
    let found = color(
        &[(11, &import)],
        constants,
        &code,
        input.map(f32::from_bits),
    );
    [0, 2].map(|k| found[k] as u32 | (found[k + 1] as u32) << 16)
}

// Bits that are floats without rounding, neither tiny nor without a value.
const PAIRS: [[u32; 2]; 5] = [
    [0x4030_0001, 0x4030_0001],
    [0xc123_4567, 0x3f80_0000],
    [0x7f7f_ffff, 0xbeef_0123],
    [0x3f80_0000, 0xc123_4567],
    [0xff00_ff00, 0xff00_ff00],
];

#[test]
fn bits_are_counted_found_and_moved() {
    let highest = |v: u32| 31u32.wrapping_sub(v.leading_zeros());
    for [a, b] in PAIRS {
        let both = |body: Code| words([a, b], body, [(100, UINT), (101, UINT)]);
        assert_eq!(
            both(&[(204, &[UINT, 100, A]), (205, &[UINT, 101, SIGNED_B])]),
            [a.reverse_bits(), b.count_ones()]
        );
        // FindILsb, and FindUMsb of a number with a sign.
        let found = both(&[
            (12, &[UINT, 100, EXT, 73, A]),
            (12, &[UINT, 101, EXT, 75, SIGNED_B]),
        ]);
        assert_eq!(found, [a.trailing_zeros(), highest(b)]);
        // FindSMsb of a number without one.
        let found = both(&[
            (12, &[INT, 102, EXT, 74, A]),
            (124, &[UINT, 100, 102]),
            (12, &[UINT, 101, EXT, 74, SIGNED_B]),
        ]);
        let below_the_sign = |v: u32| if (v as i32) < 0 { !v } else { v };
        assert_eq!(found, [a, b].map(|v| highest(below_the_sign(v))));
        // Twelve bits from the fifth on, with and without their sign.
        let found = both(&[
            (203, &[UINT, 100, A, FIVE, TWELVE]),
            (202, &[INT, 102, SIGNED_B, FIVE, TWELVE]),
            (124, &[UINT, 101, 102]),
        ]);
        assert_eq!(found, [a >> 5 & 0xfff, ((b << 15) as i32 >> 20) as u32]);
        let found = both(&[
            (201, &[UINT, 100, A, B, FIVE, TWELVE]),
            (201, &[INT, 102, SIGNED_B, SIGNED_A, FIVE, TWELVE]),
            (124, &[UINT, 101, 102]),
        ]);
        let moved = |to: u32, from: u32| to & !(0xfff << 5) | (from & 0xfff) << 5;
        assert_eq!(found, [moved(a, b), moved(b, a)]);
    }
}

#[test]
fn a_structure_has_both_results() {
    for [a, b] in PAIRS {
        let both = |op, ty: u32, member: u32, x, y| {
            let parts: Code = &[
                (op, &[ty, 100, x, y]),
                (81, &[member, 101, 100, 0]),
                (81, &[member, 102, 100, 1]),
            ];
            words([a, b], parts, [(101, member), (102, member)])
        };
        let (sum, carry) = a.overflowing_add(b);
        assert_eq!(both(149, UINTS, UINT, A, B), [sum, u32::from(carry)]);
        let (difference, borrow) = a.overflowing_sub(b);
        assert_eq!(
            both(150, UINTS, UINT, A, B),
            [difference, u32::from(borrow)]
        );
        // The low half comes first.
        let product = u64::from(a) * u64::from(b);
        let halves = |v: u64| [v as u32, (v >> 32) as u32];
        assert_eq!(both(151, UINTS, UINT, A, B), halves(product));
        let product = i64::from(a as i32) * i64::from(b as i32);
        for (ty, member, x, y) in [(INTS, INT, SIGNED_A, SIGNED_B), (UINTS, UINT, A, B)] {
            assert_eq!(both(152, ty, member, x, y), halves(product as u64));
        }
    }
}

#[test]
fn floats_are_taken_apart_and_put_together() {
    let bits = f32::to_bits;
    for (x, whole, exponent) in [(-5.75f32, -5.0f32, 3), (0.375, 0.0, -1), (96.0, 96.0, 7)] {
        let input = [bits(x), 0];
        let mantissa = x / (exponent as f32).exp2();
        for (results, expected) in [
            (FLOATS, [bits(x - whole), bits(whole)]),
            (FLOAT_AND_INT, [bits(mantissa), exponent as u32]),
        ] {
            let [first, kind] = if results == FLOATS {
                [35, FLOAT]
            } else {
                [51, INT]
            };
            let structure: Code = &[
                (12, &[results, 100, EXT, first + 1, X]),
                (81, &[FLOAT, 101, 100, 0]),
                (81, &[kind, 102, 100, 1]),
            ];
            let found = words(input, structure, [(101, FLOAT), (102, kind)]);
            assert_eq!(found, expected, "{x}");
            // Or the second result goes to a variable.
            let variable = if results == FLOATS { NUMBER } else { COUNT };
            let pointer: Code = &[
                (12, &[FLOAT, 101, EXT, first, X, variable]),
                (61, &[kind, 102, variable]),
            ];
            let found = words(input, pointer, [(101, FLOAT), (102, kind)]);
            assert_eq!(found, expected, "{x}");
        }
        let scaled: Code = &[
            (12, &[FLOAT, 100, EXT, 53, X, FIVE]),
            // A copy from variable to variable.
            (62, &[NUMBER, 100]),
            (59, &[FLOAT_LOCAL, 101, 7]),
            (63, &[101, NUMBER]),
            (61, &[FLOAT, 102, 101]),
        ];
        let found = words(input, scaled, [(100, FLOAT), (102, FLOAT)]);
        assert_eq!(found, [bits(x * 32.0); 2]);
    }
}

#[test]
fn numbers_go_through_smaller_formats() {
    let bits = f32::to_bits;
    // OpQuantizeToF16 rounds to a multiple of 1/1024 near 1, and has no numbers
    // below 2^-14.
    for (x, expected) in [
        (1.0004f32, 1.0f32),
        (-1.0009, -1.000_976_6),
        (65504.0, 65504.0),
        (1e6, f32::INFINITY),
        (3e-5, 0.0),
        (-3e-5, -0.0),
    ] {
        let half: Code = &[(116, &[FLOAT, 100, X])];
        let found = words([bits(x), 0], half, [(100, FLOAT); 2]);
        assert_eq!(found, [bits(expected); 2], "{x}");
    }
    // Two or four numbers in a word, and back again.
    for (pack, unpack) in [(56, 60), (57, 61), (58, 62)] {
        let there: Code = &[
            (12, &[UINT, 100, EXT, pack, BOTH]),
            (12, &[VEC2, 101, EXT, unpack, 100]),
            (81, &[FLOAT, 102, 101, 0]),
            (81, &[FLOAT, 103, 101, 1]),
        ];
        let found = words([bits(0.5), bits(0.25)], there, [(102, FLOAT), (103, FLOAT)]);
        for (found, expected) in found.map(f32::from_bits).into_iter().zip([0.5, 0.25]) {
            assert!((found - expected).abs() < 2e-5, "{pack}: {found}");
        }
    }
    for (pack, unpack) in [(54, 63), (55, 64)] {
        let there: Code = &[
            (12, &[VEC4, 100, EXT, unpack, A]),
            (12, &[UINT, 101, EXT, pack, 100]),
        ];
        let found = words([0x4030_2010; 2], there, [(101, UINT); 2]);
        assert_eq!(found, [0x4030_2010; 2]);
    }
}

#[test]
fn hyperbolic_functions_have_instructions() {
    for (number, function) in [
        (19, f32::sinh as fn(f32) -> f32),
        (20, f32::cosh),
        (21, f32::tanh),
        (22, f32::asinh),
        (23, f32::acosh),
        (24, f32::atanh),
    ] {
        let x = if number == 23 { 1.5f32 } else { 0.5 };
        let call: Code = &[(12, &[FLOAT, 100, EXT, number, X])];
        let found = words([x.to_bits(), 0], call, [(100, FLOAT); 2]);
        let found = f32::from_bits(found[0]);
        assert!((found - function(x)).abs() < 1e-5, "{number}: {found}");
    }
}
