//! Functions for the bits of integers and floats, against the processor.
use super::*;

const HEAD: &str = "precision highp float;
precision highp int;
uniform uint a, b;
uniform int at, count;
uniform float x;
out vec4 color;
";
const WORDS: [u32; 12] = [
    0,
    1,
    2,
    0x80,
    0xffff,
    0x1_0000,
    0x7fff_ffff,
    0x8000_0000,
    0xffff_fffe,
    u32::MAX,
    0x1234_5678,
    0xfedc_ba98,
];

fn env(a: u32, b: u32, [at, count]: [u32; 2], x: f32) -> Env {
    let mut env = Env::default();
    let named = [
        ("a", a),
        ("b", b),
        ("at", at),
        ("count", count),
        ("x", x.to_bits()),
    ];
    for (name, word) in named {
        env.named.insert(name, vec![word]);
    }
    env
}

fn shader(version: u32, code: &str) -> String {
    format!(
        "#version {version} es\n{HEAD}void main() {{
            uint v = 0u, w = 0u;
            {code}
            color = vec4(v & 0xffffu, v >> 16, w & 0xffffu, w >> 16);
        }}"
    )
}

/// The words that `code` leaves in `v` and `w`.
fn words(code: &str, envs: &[Env]) -> Vec<[u32; 2]> {
    let all = outputs(Stage::Fragment, &shader(310, code), envs);
    let word = |v: &[f32]| v[0] as u32 | (v[1] as u32) << 16;
    let both = |v: Option<Vec<f32>>| v.map(|v| [word(&v[..2]), word(&v[2..])]);
    all.into_iter().map(|v| both(v).unwrap()).collect()
}

fn pairs() -> Vec<(u32, u32)> {
    let both = |a| WORDS.map(|b| (a, b));
    WORDS.into_iter().flat_map(both).collect()
}

#[track_caller]
fn gives(code: &str, expected: impl Fn(u32, u32) -> [u32; 2]) {
    let pairs = pairs();
    let envs: Vec<_> = pairs.iter().map(|&(a, b)| env(a, b, [0; 2], 0.)).collect();
    for (&(a, b), found) in pairs.iter().zip(words(code, &envs)) {
        assert_eq!(found, expected(a, b), "{code} with {a:#x} and {b:#x}");
    }
}

#[test]
fn bits_are_counted_found_and_reversed() {
    gives(
        "v = bitfieldReverse(a); w = uint(bitfieldReverse(int(b)));",
        |a, b| [a.reverse_bits(), b.reverse_bits()],
    );
    gives(
        "v = uint(bitCount(a)); w = uint(bitCount(int(b)));",
        |a, b| [a.count_ones(), b.count_ones()],
    );
    let highest = |v: u32| 31u32.wrapping_sub(v.leading_zeros());
    let lowest = |v: u32| if v == 0 { u32::MAX } else { v.trailing_zeros() };
    gives(
        "v = uint(findLSB(a)); w = uint(findLSB(int(b)));",
        |a, b| [lowest(a), lowest(b)],
    );
    gives(
        "v = uint(findMSB(a)); w = uint(findMSB(int(b)));",
        |a, b| {
            let like_the_sign = if (b as i32) < 0 { !b } else { b };
            [highest(a), highest(like_the_sign)]
        },
    );
    gives(
        "uvec2 both = bitfieldReverse(uvec2(a, b)); v = both.x; w = both.y;",
        |a, b| [a.reverse_bits(), b.reverse_bits()],
    );
}

#[test]
fn sums_and_products_have_more_than_a_word() {
    gives("v = uaddCarry(a, b, w);", |a, b| {
        let (sum, carry) = a.overflowing_add(b);
        [sum, u32::from(carry)]
    });
    gives("v = usubBorrow(a, b, w);", |a, b| {
        let (difference, borrow) = a.overflowing_sub(b);
        [difference, u32::from(borrow)]
    });
    gives("umulExtended(a, b, v, w);", |a, b| {
        let product = u64::from(a) * u64::from(b);
        [(product >> 32) as u32, product as u32]
    });
    gives(
        "ivec2 high, low; imulExtended(ivec2(a, 7), ivec2(b, 7), high, low);
        v = uint(high.x); w = uint(low.x + low.y - 49);",
        |a, b| {
            let product = i64::from(a as i32) * i64::from(b as i32);
            [(product >> 32) as u32, product as u32]
        },
    );
    // The results can go to parts of variables.
    gives(
        "uvec4 all = uvec4(9u); uint list[2]; all.z = uaddCarry(a, b, list[1]);
        v = all.z + all.x - 9u; w = list[1];",
        |a, b| [a.wrapping_add(b), u32::from(a.checked_add(b).is_none())],
    );
}

#[test]
fn fields_of_all_sizes_are_read_and_written() {
    let fields = [0, 1, 7, 8, 16, 31, 32].map(|at| [0, 1, 5, 8, 16, 31, 32].map(|n| [at, n]));
    let inside = |f: &[u32; 2]| f[0] + f[1] <= 32;
    let fields: Vec<_> = fields.into_iter().flatten().filter(inside).collect();
    let mask = |[at, count]: [u32; 2]| (((1u64 << count) - 1) << at) as u32;
    let extracted = |v: u32, [at, count]: [u32; 2]| -> [u32; 2] {
        let field = (u64::from(v) >> at & ((1u64 << count) - 1)) as u32;
        let signed = match count {
            0 => 0,
            _ => (((field << (32 - count)) as i32) >> (32 - count)) as u32,
        };
        [field, signed]
    };
    let reads = |at: &str| {
        format!("v = bitfieldExtract(a, {at}); w = uint(bitfieldExtract(int(a), {at}));")
    };
    let writes = |at: &str| {
        format!("v = bitfieldInsert(a, b, {at}); w = uint(bitfieldInsert(int(a), int(b), {at}));")
    };
    for (a, b) in [(0xfedc_ba98, 0x1234_5678), (0, u32::MAX), (0x5a5a_0ff0, 0)] {
        let envs: Vec<_> = fields.iter().map(|&f| env(a, b, f, 0.)).collect();
        let read = words(&reads("at, count"), &envs);
        let written = words(&writes("at, count"), &envs);
        for (i, &field) in fields.iter().enumerate() {
            let expected = a & !mask(field) | (u64::from(b) << field[0]) as u32 & mask(field);
            assert_eq!(read[i], extracted(a, field), "{field:?} of {a:#x}");
            assert_eq!(written[i], [expected; 2], "{b:#x} as {field:?} of {a:#x}");
            if b != u32::MAX {
                continue;
            }
            let known = format!("{}, {}", field[0], field[1]);
            let one = &envs[i..=i];
            assert_eq!(words(&reads(&known), one), [read[i]], "{known} of {a:#x}");
            assert_eq!(words(&writes(&known), one), [written[i]], "{known}");
        }
    }
}

#[test]
fn floats_have_an_exponent() {
    let numbers = [
        0.0,
        1.0,
        -1.0,
        0.5,
        0.75,
        3.0,
        -100.5,
        1e-30,
        1e30,
        f32::MAX,
    ];
    let envs = numbers.map(|x| env(0, 0, [0; 2], x));
    let split = words(
        "int e; v = floatBitsToUint(frexp(x, e)); w = uint(e);",
        &envs,
    );
    let whole = words(
        "int e; float m = frexp(x, e); v = floatBitsToUint(ldexp(m, e));",
        &envs,
    );
    for ((x, [m, e]), [again, _]) in numbers.into_iter().zip(split).zip(whole) {
        let (m, e) = (f32::from_bits(m), e as i32);
        assert_eq!(f64::from(m) * f64::from(e).exp2(), f64::from(x), "{x}");
        assert!(x == 0.0 && e == 0 || (0.5..1.0).contains(&m.abs()), "{x}");
        assert_eq!(f32::from_bits(again), x);
    }
    let powers = [-3, 0, 4].map(|e: i32| env(0, 0, [e as u32, 0], 1.5));
    let found = words("v = uint(ldexp(x, at) * 16.0);", &powers);
    assert_eq!(found, [[3, 0], [24, 0], [384, 0]]);
}

#[test]
fn four_small_numbers_are_in_a_word() {
    gives("v = packUnorm4x8(unpackUnorm4x8(a));", |a, _| [a, 0]);
    gives("v = packSnorm4x8(unpackSnorm4x8(a));", |a, _| {
        // Both -128 and -127 stand for -1.
        let byte = |v: u8| if v == 0x80 { 0x81 } else { v };
        [u32::from_le_bytes(a.to_le_bytes().map(byte)), 0]
    });
    let env = [env(0x7f80_40ff, 0, [0; 2], 2.0)];
    let found = words(
        "v = packUnorm4x8(vec4(x, -x, x * 0.25, 0.0)); w = packSnorm4x8(vec4(x, -x, 0.5, 0.0));",
        &env,
    );
    assert_eq!(found, [[0x0080_00ff, 0x0040_817f]]);
    let unpacks = |name: &str, expected: [f32; 4]| {
        let code = format!("#version 310 es\n{HEAD}void main() {{ color = {name}(a); }}");
        let found = outputs(Stage::Fragment, &code, &env)[0].clone().unwrap();
        for (found, expected) in found.iter().zip(expected) {
            assert!((found - expected).abs() < 1e-6, "{name}: {found}");
        }
    };
    unpacks("unpackUnorm4x8", [255., 64., 128., 127.].map(|v| v / 255.));
    unpacks("unpackSnorm4x8", [-1. / 127., 64. / 127., -1., 1.]);
}

#[test]
fn integer_functions_belong_to_their_version_and_types() {
    let compiles = |version, code: &str| {
        compile_general_shader(Stage::Fragment, &shader(version, code)).is_ok()
    };
    for (code, new) in [
        ("v = uint(bitCount(a));", true),
        (
            "const int N = bitCount(255u); float list[N]; list[7] = 1.0;",
            true,
        ),
        (
            "const int N = bitCount(127u); float list[N]; list[7] = 1.0;",
            false,
        ),
        ("v = bitfieldExtract(a, 1, 2);", true),
        ("v = bitfieldExtract(a, 1u, 2);", false),
        ("v = bitfieldInsert(a, 1, 2, 3);", false),
        ("v = uaddCarry(a, b, 1u);", false),
        ("v = uaddCarry(a, b);", false),
        ("v = umulExtended(a, b, v, w);", false),
        ("v = packUnorm4x8(vec3(x));", false),
    ] {
        assert_eq!(compiles(310, code), new, "{code}");
        assert!(!compiles(300, code), "{code}");
    }
    // A shader can have a function of its own with such a name.
    let own = "#version 300 es\nprecision highp float; out vec4 color;
        float bitCount(float v) { return v * 2.0; } void main() { color = vec4(bitCount(2.0)); }";
    let found = outputs(Stage::Fragment, own, &[Env::default()]);
    assert_eq!(found, [Some(vec![4.0; 4])]);
}
