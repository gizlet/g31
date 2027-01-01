//! Shaders with known results, evaluated without a GPU.
use super::*;
use g31_bifrost::{isa::GraphicsOp as Op, triangle::list::Integers};
use interp::{Env, outputs};
use std::collections::HashMap;

mod arrays;
mod capture;
mod counters;
mod extensions;
mod forms;
mod integers;
pub(in crate::glsl::graphics) mod interp;
mod kernels;
mod machine;
mod pairs;
mod private;
mod programs;
mod qualifiers;
mod team;
mod varyings;

const HEAD: &str = "#version 300 es
precision highp float;
precision highp int;
in vec2 uv;
uniform sampler2D tex;
uniform float k;
uniform int n;
uniform int table[4];
out vec4 color;
";

fn env(k: f32, n: i32) -> Env {
    let mut env = Env::default();
    let floats = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect();
    env.named.insert("uv", floats(&[0.25, 0.5]));
    env.named.insert("k", floats(&[k]));
    env.named.insert("n", vec![n as u32]);
    env.named.insert("table", vec![3, 1, 4, 1]);
    env
}

/// What `code`, a complete `main` with its functions, leaves in `color.x`.
fn results(code: &str, inputs: &[(f32, i32)]) -> Vec<Option<f32>> {
    let envs: Vec<_> = inputs.iter().map(|&(k, n)| env(k, n)).collect();
    let all = outputs(Stage::Fragment, &format!("{HEAD}{code}"), &envs);
    all.into_iter().map(|v| v.map(|v| v[0])).collect()
}

#[track_caller]
fn check(code: &str, inputs: &[(f32, i32)], expected: impl Fn(f32, i32) -> Option<f32>) {
    for (&(k, n), found) in inputs.iter().zip(results(code, inputs)) {
        let want = expected(k, n);
        let close = match (found, want) {
            (Some(a), Some(b)) => (a - b).abs() <= 1e-3 * b.abs().max(1.0),
            (a, b) => a == b,
        };
        assert!(close, "k={k} n={n}: {found:?} instead of {want:?}\n{code}");
    }
}

/// `body` counts in `s`; `n` decides at run time.
#[track_caller]
fn counts(body: &str, expected: impl Fn(i32) -> f32) {
    let code = format!("void main() {{ float s = 0.0; {body} color = vec4(s); }}");
    let inputs = [0, 1, 2, 3, 7, 32, 33, 100, 300].map(|n| (0.5, n));
    check(&code, &inputs, |_, n| Some(expected(n)));
}

#[test]
fn every_form_of_loop_header_runs_the_right_number_of_iterations() {
    for (header, trips) in [
        ("int i = 0; i < 5; i++", 5.0),
        ("int i = 0; i <= 5; ++i", 6.0),
        ("int i = -3; i < 4; i += 3", 3.0),
        ("int i = 5; i < 5; i++", 0.0),
        ("int i = 7; i < 5; i++", 0.0),
        ("int i = 4; i > 0; i--", 4.0),
        ("int i = 4; i >= 0; --i", 5.0),
        ("int i = 0; i < 5; i = i + 1", 5.0),
        ("int i = 0; i != 5; i++", 5.0),
        ("highp int i = 0; 5 > i; i++", 5.0),
        ("uint i = 0u; i < 5u; i++", 5.0),
        ("float i = 0.0; i < 5.0; i++", 5.0),
        ("float i = 1.0; i > 0.1; i /= 2.0", 4.0),
        ("float i = 0.0; i < 1.0; i += 0.25", 4.0),
        ("int i = 1; i < 100; i *= 3", 5.0),
        ("int i = 0, j = 9; i < j; i++, j--", 5.0),
        ("int i = 0; i < 5 && s < 3.0; i++", 3.0),
        ("int i = 0; i < 200; i++", 200.0),
        ("int i = 0; i < 2 * 4; i++", 8.0),
        ("int i = 0; i < 1000; i += 10", 100.0),
    ] {
        counts(&format!("for ({header}) s += 1.0;"), |_| trips);
        counts(&format!("for ({header}) {{ s += 0.5; s += 0.5; }}"), |_| {
            trips
        });
    }
    counts(
        "const int N = 6; for (int i = 0; i < N; i++) s += 1.0;",
        |_| 6.0,
    );
    counts(
        "int i; for (i = 0; i < 5; i++) s += 1.0; s += float(i);",
        |_| 10.0,
    );
    counts("int i = 2; for (; i < 5; ) { s += 1.0; i++; }", |_| 3.0);
    counts("for (;;) { s += 1.0; if (s > 40.0) break; }", |_| 41.0);
    counts("for (int i = 0; i < 9; i++) { s += 1.0; i += 2; }", |_| 3.0);
    counts(
        "for (int i = 0; i < 16; i++) for (int j = 0; j < 16; j++) s += 1.0;",
        |_| 256.0,
    );
}

#[test]
fn loops_with_a_run_time_end_never_lose_an_iteration() {
    let n = |n: i32| n as f32;
    counts("for (int i = 0; i < n; i++) s += 1.0;", n);
    counts("for (int i = n; i > 0; i--) s += 1.0;", n);
    counts("for (float i = 0.0; i < float(n); i++) s += 1.0;", n);
    counts("int i = 0; while (i < n) { s += 1.0; i++; }", n);
    counts("int i = n; while (i-- > 0) s += 1.0;", n);
    counts("int i = 0; do { s += 1.0; i++; } while (i < n);", |n| {
        n.max(1) as f32
    });
    counts("for (int i = 0; ; i++) { if (i >= n) break; s += 1.0; }", n);
    // After an early exit, the counter of a later loop is still constant.
    counts(
        "for (int j = 0; j < n; j++) {
            if (j == 40) break;
            for (int i = 3; i > 0; i--) s += texelFetch(tex, ivec2(1, 0), 0).b * 255.0 / 16.0;
        }",
        |n| 3.0 * n.min(40) as f32,
    );
    counts("if (n > 2) for (int i = 0; i < n; i++) s += 1.0;", |n| {
        if n > 2 { n as f32 } else { 0.0 }
    });
    counts(
        "for (int j = 0; j < 3; j++) for (int i = 0; i < n; i++) s += 1.0;",
        |n| 3.0 * n as f32,
    );
    // Loops in loops, with a count that changes from round to round.
    counts(
        "for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) s += 1.0;",
        |n| (n * n) as f32,
    );
    counts(
        "for (int j = 0; j < n; j++) {
            int i = 0;
            while (true) { if (i >= j) break; i++; if (i == 5) continue; s += 1.0; }
        }",
        |n| (0..n).map(|j| j - i32::from(j >= 5)).sum::<i32>() as f32,
    );
    counts(
        "int m = min(n, 9);
        for (int a = 0; a < m; a++) for (int b = a; b < m; b++) for (int c = b; c < m; c++)
            s += float(a + 1);",
        |n| {
            let m = n.min(9);
            let from = |a: i32| (a..m).flat_map(move |b| b..m).count() as i32;
            (0..m).map(|a| (a + 1) * from(a)).sum::<i32>() as f32
        },
    );
}

#[test]
fn leaving_a_loop_keeps_what_it_did_so_far() {
    let half = |n: i32| (n.min(50)) as f32;
    counts(
        "for (int i = 0; i < n; i++) { if (i == 50) break; s += 1.0; }",
        half,
    );
    // The step still runs after `continue`, and so does the test of `do`.
    counts(
        "for (int i = 0; i < n; i++) { if ((i & 1) == 1) continue; s += 1.0; }",
        |n| ((n + 1) / 2) as f32,
    );
    counts(
        "int i = 0; do { i++; if ((i & 1) == 1) continue; s += 1.0; } while (i < n);",
        |n| (n.max(1) / 2) as f32,
    );
    counts(
        "for (int i = 0; i < 40; i++) { if (i >= n) break; if (i == 3) continue; s += 1.0; }",
        |n| (n.min(40) - i32::from(n > 3)) as f32,
    );
    // The body runs once, or not at all.
    counts(
        "for (int i = 0; i < n; i++) { for (int j = 0; j < 1; j++) { s = 3.0; color = vec4(s); return; } }",
        |n| if n > 0 { 3.0 } else { 0.0 },
    );
    counts(
        "while (n > 5) { s += 1.0; if (n > 40) break; s += 1.0; break; }",
        |n| f32::from(u8::from(n > 5) * if n > 40 { 1 } else { 2 }),
    );
    // Functions return from within a loop.
    let inputs = [0, 5, 31, 32, 33, 40, 99, 101].map(|n| (0.0, n));
    check(
        "float find(int x) {
            for (int i = 0; i < 100; i++) { if (i == x) return float(i) * 2.0; }
            return -1.0;
        }
        void main() { color = vec4(find(n)); }",
        &inputs,
        |_, n| Some(if n < 100 { 2.0 * n as f32 } else { -1.0 }),
    );
    check(
        "void main() {
            color = vec4(7.0);
            int i = 0;
            while (true) { if (i == n) return; color.x += 1.0; if (i == 60) break; i++; }
            color.x = -1.0;
        }",
        &inputs,
        |_, n| Some(if n <= 60 { 7.0 + n as f32 } else { -1.0 }),
    );
    check(
        "void main() {
            float s = 0.0;
            for (int i = 0; i < 50; i++) { s += 1.0; if (i == n) discard; }
            color = vec4(s);
        }",
        &inputs,
        |_, n| (n >= 50).then_some(50.0),
    );
}

#[test]
fn a_loop_can_change_every_kind_of_variable() {
    let inputs = [0, 1, 9, 33, 70].map(|n| (0.5, n));
    check(
        "void main() {
            float a[2]; a[0] = 1.0; a[1] = 0.0;
            for (int i = 0; i < n; i++) a[i & 1] += float(i);
            color = vec4(a[0] - a[1]);
        }",
        &inputs,
        |_, n| Some(1.0 + (0..n).map(|i| if i & 1 == 0 { i } else { -i }).sum::<i32>() as f32),
    );
    check(
        "void add(inout float x, float by) { x += by; }
        void main() {
            float s = 0.0;
            for (int i = 0; i < n; i++) add(s, 2.0);
            color = vec4(s);
        }",
        &inputs,
        |_, n| Some(2.0 * n as f32),
    );
    check(
        "void main() {
            color = vec4(1.0);
            for (int i = 0; i < n; i++) color.xy += vec2(k, 1.0);
            color.x += color.y;
        }",
        &inputs,
        |k, n| Some(2.0 + n as f32 * (k + 1.0)),
    );
    check(
        "void main() {
            float s = 0.0;
            for (int i = 0; i < n; i++) s += texelFetch(tex, ivec2(i, 3), 0).b * 255.0;
            color = vec4(s);
        }",
        &inputs,
        |_, n| Some((0..n).map(|i| f32::from(interp::texel(i, 3)[2])).sum()),
    );
}

#[test]
fn a_loop_does_not_run_for_threads_that_do_not_reach_it() {
    // With these factors the loop would never end.
    let inputs = [0.5, 1.0, 1.5, 2.0].map(|k| (k, 0));
    let expected = |k: f32, _| {
        let mut x = 1.0;
        while k > 1.0 && x < 100.0 {
            x *= k;
        }
        Some(if k > 1.0 { x } else { -1.0 })
    };
    let grow = "float grow(float by) { float x = 1.0; while (x < 100.0) x *= by; return x; }";
    for body in [
        "color = vec4(-1.0); if (k > 1.0) color = vec4(grow(k));",
        "color = vec4(-1.0); if (k <= 1.0) return; color = vec4(grow(k));",
        "color = vec4(k > 1.0 ? grow(k) : -1.0);",
        "color = vec4(-1.0); if (k > 1.0) { float x = 1.0; while (x < 100.0) x *= k; color.x = x; }",
    ] {
        check(
            &format!("{grow} void main() {{ {body} }}"),
            &inputs,
            expected,
        );
    }
}

#[test]
fn an_abandoned_attempt_at_a_loop_leaves_no_trace() {
    // The first attempt at each loop reads the body and fails after it.
    let inputs = [(0.5, 0), (0.9, 7)];
    let texel = |x: f32| f32::from(interp::texel((x * 16.0).floor() as i32, 8)[2]) / 255.0;
    check(
        "void main() {
            float s = 0.0;
            for (int i = 0; i < 12; i++) {
                float a = sin(k + float(i)) * 0.4, b = cos(k * float(i)) * 0.01;
                s += texture(tex, vec2(0.5 + a, 0.5)).b * (0.5 + b);
            }
            color = vec4(s + sin(k));
        }",
        &inputs,
        |k, _| {
            let term = |i: i32| {
                let (a, b) = ((k + i as f32).sin() * 0.4, (k * i as f32).cos() * 0.01);
                texel(0.5 + a) * (0.5 + b)
            };
            Some((0..12).map(term).sum::<f32>() + k.sin())
        },
    );
    check(
        "void main() {
            float s = 0.0, a = k;
            for (int i = 0; i < 40; i++) {
                s += sin(a);
                { float a = 0.25; s += a; }
                if (s > 1000.0) break;
            }
            color = vec4(s);
        }",
        &inputs,
        |k, _| Some(40.0 * (k.sin() + 0.25)),
    );
    // A color written by 40 copies that turned out too many.
    check(
        "void main() {
            color = vec4(1.0);
            int i = 0;
            while (i < 40) { color.x += k; i++; }
        }",
        &inputs,
        |k, _| Some(1.0 + 40.0 * k),
    );
    // Vertex outputs are read back by name, also by the second attempt.
    let vertex = "#version 300 es
        uniform float k; uniform int n; out vec4 shade;
        void main() {
            float a = 0.0, b = 0.0, c = 0.0, d = 0.0, e = 0.0, f = 0.0;
            float g = 0.0, h = 0.0, l = 0.0;
            shade = vec4(k);
            for (int i = 0; i < 9; i++) {
                a += shade.x; b += shade.y; c += shade.z; d += shade.w;
                e += k; f += e; g += f; h += g; l += h;
                shade += 1.0;
                if (i == n) break;
            }
            gl_Position = vec4(a + b + c + d + e + f + g + h + l);
        }";
    let found = outputs(Stage::Vertex, vertex, &[env(0.5, 2)])[0].clone();
    // Three iterations: 4 * (0.5 + 1.5 + 2.5), and sums of sums of 0.5.
    let sum = 18.0 + 1.5 + 3.0 + 5.0 + 7.5 + 10.5;
    assert_eq!(found, Some([[sum; 4], [3.5; 4]].concat()));
    let mut env = env(0.5, 0);
    env.named.insert("p", vec![2f32.to_bits(), 3f32.to_bits()]);
    let vertex = "#version 300 es
        in vec2 p; uniform float k; out vec4 shade;
        void main() {
            gl_Position = vec4(p, 0.0, 1.0);
            shade = vec4(0.5);
            for (int i = 0; i < 8; i++) {
                shade = shade + vec4(p.x * k);
                gl_Position.x = gl_Position.x * 0.5 + float(i);
            }
        }";
    let found = outputs(Stage::Vertex, vertex, &[env])[0].clone().unwrap();
    let x = (0..8).fold(2.0, |x, i| x * 0.5 + i as f32);
    assert_eq!(found, [x, 3.0, 0.0, 1.0, 8.5, 8.5, 8.5, 8.5]);
}

#[test]
fn both_arms_of_a_branch_keep_their_values() {
    let head = "#version 300 es
        in vec2 p; uniform float k; out vec4 shade;";
    let run = |body: &str| {
        let source = format!("{head} void main() {{ shade = vec4(1.0); {body} }}");
        let envs = [0.0, 1.0].map(|k| {
            let mut env = env(k, 0);
            env.named.insert("p", vec![2f32.to_bits(), 3f32.to_bits()]);
            env
        });
        let mut found = outputs(Stage::Vertex, &source, &envs).into_iter();
        [(); 2].map(|()| found.next().flatten().unwrap())
    };
    // Position, shade, point size.
    let place = "gl_Position = vec4(p, 0.0, 1.0);";
    let found = run(&format!(
        "{place} if (k > 0.5) gl_PointSize = 10.0; else gl_PointSize = 3.0;"
    ));
    assert_eq!(found.map(|v| v[8]), [3.0, 10.0]);
    let found = run(&format!(
        "{place} gl_PointSize = 1.0; if (k > 0.5) {{ gl_PointSize = 10.0; }}"
    ));
    assert_eq!(found.map(|v| v[8]), [1.0, 10.0]);
    let found = run("if (k > 0.5) { shade = vec4(2.0); } gl_Position = shade * 2.0;");
    assert_eq!(found.map(|v| v[0]), [2.0, 4.0]);
}

#[test]
fn a_return_beside_discard_counts() {
    check(
        "void main() {
            color = vec4(1.0);
            if (k > 0.9) discard;
            else { if (k > 0.1) { color = vec4(2.0); return; } }
            color = vec4(3.0);
        }",
        &[(0.0, 0), (0.5, 0), (1.0, 0)],
        |k, _| match k {
            0.0 => Some(3.0),
            0.5 => Some(2.0),
            _ => None,
        },
    );
}

#[test]
fn switch_enters_at_a_label_and_falls_through() {
    let inputs = [-1, 0, 1, 2, 3, 4, 5].map(|n| (0.0, n));
    check(
        "void main() {
            float s = 0.0;
            switch (n) {
                case 0: s += 1.0;
                case 1: s += 10.0; break;
                default: s += 100.0;
                case 2: s += 1000.0; if (n == 2) break; s += 0.5; break;
                case 3: { s = 7.0; break; }
                case 4: color = vec4(-4.0); return;
            }
            color = vec4(s);
        }",
        &inputs,
        |_, n| {
            Some(match n {
                0 => 11.0,
                1 => 10.0,
                2 => 1000.0,
                3 => 7.0,
                4 => -4.0,
                _ => 1100.5,
            })
        },
    );
    check(
        "void main() {
            float s = 0.0;
            for (int i = 0; i < 6; i++) {
                switch (i) {
                    case 1: continue;
                    case 4: s += 100.0; break;
                    default: s += 1.0;
                }
                s += 10.0;
            }
            switch (2) { case 2: s += 0.25; break; default: s = 0.0; }
            color = vec4(s);
        }",
        &inputs[..1],
        |_, _| Some(4.0 + 100.0 + 50.0 + 0.25),
    );
}

#[test]
fn steps_inside_expressions_use_the_right_value() {
    check(
        "void main() {
            int i = 3; float a[2]; a[0] = 0.0; a[1] = 0.0;
            int j = i++ * 10 + i;
            a[--i - 2] = 5.0;
            color = vec4(float(j) + a[1] + float(table[i - 1]));
        }",
        &[(0.0, 0)],
        |_, _| Some(34.0 + 5.0 + 4.0),
    );
}

#[test]
fn a_tile_of_an_atlas_needs_one_product() {
    let values = [
        0.0, 0.3, 1.0, 1.999, 2.0, 5.7, -0.1, -2.0, -7.3, -1e-9, 1e-9, 12345.678, -98765.4, 3e7,
    ];
    for (size, power_of_two) in [
        ("2.0", true),
        ("0.25", true),
        ("64.0", true),
        ("3.0", false),
        ("0.1", false),
    ] {
        let source =
            format!("{HEAD} void main() {{ color = vec4(mod(uv.x + 0.5, {size}) * 0.3); }}");
        let shader = compile_general_shader(Stage::Fragment, &source).unwrap();
        let fast = opt::optimize(&shader).unwrap();
        let product = |e: &&Expr| matches!(e, Expr::Fma(..) | Expr::FMul(..));
        let products = fast.nodes.iter().filter(product).count();
        // One for the quotient and one for the place in the atlas.
        assert_eq!(products == 2, power_of_two, "{size}: {products}");
        for v in values {
            let mut env = env(0.125, 0);
            env.named.insert("uv", vec![f32::to_bits(v), 0]);
            let run = |shader| interp::run(shader, &env).values.unwrap();
            let (plain, fast) = (run(&shader), run(&fast));
            if power_of_two {
                assert_eq!(plain, fast, "mod({v}, {size})");
            }
        }
    }
}

#[test]
fn a_remainder_has_the_sign_of_its_divisor() {
    let source = |y: &str| {
        format!("{HEAD} uniform vec4 rows[2]; void main() {{ color = vec4(mod(rows[0].x, {y})); }}")
    };
    for y in [0.7f32, 1., 2., 3., -0.7, -1., -2., -3., 1e-3, -1e6] {
        for text in [format!("float({y:?})"), "rows[1].y".to_owned()] {
            let source = source(&text);
            let shader = compile_general_shader(Stage::Fragment, &source).unwrap();
            let fast = opt::optimize(&shader).unwrap();
            for x in [
                0., -0., 0.5, -0.5, 1., -1., 2.1, -2.1, 5.6, -5.6, 21., -21., 1234.5,
            ] {
                let mut env = env(0., 0);
                let bits = [x, 0., 0., 0., 0., y, 0., 0.].map(f32::to_bits);
                env.named.insert("rows", bits.to_vec());
                let exact = f64::from(x) - f64::from(y) * (f64::from(x) / f64::from(y)).floor();
                for shader in [&shader, &fast] {
                    let got =
                        f64::from(f32::from_bits(interp::run(shader, &env).values.unwrap()[0]));
                    // Near a multiple of the divisor both ends are fine.
                    let y = f64::from(y);
                    let apart = [0., y, -y].map(|turn| (got + turn - exact).abs());
                    let near = apart.into_iter().fold(f64::INFINITY, f64::min);
                    assert!(
                        near <= 1e-6 * y.abs().max(f64::from(x).abs()),
                        "{x} {text}: {got}"
                    );
                    assert!(got * y >= 0. && got.abs() <= y.abs(), "{x} {text}: {got}");
                }
            }
        }
    }
}

#[test]
fn a_remainder_looks_at_signs_only_if_the_divisor_can_be_negative() {
    for (divisor, signs) in [
        ("p.y", 2),
        ("3.0", 0),
        ("p.y * p.y", 0),
        ("exp2(p.y)", 0),
        ("max(p.y, 1.0)", 0),
        ("float(uint(p.y) + 1u)", 0),
        ("min(p.y, 1.0)", 2),
    ] {
        let code = format!("color = vec4(mod(p.x, {divisor}));");
        let source = format!("{HEAD} uniform vec4 p; void main() {{ {code} }}");
        let shader = compile_general_shader(Stage::Fragment, &source).unwrap();
        let sizes = shader.nodes.iter().filter(|n| matches!(n, Expr::FAbs(_)));
        assert_eq!(sizes.count(), signs, "{divisor}");
    }
}

#[test]
fn outputs_may_have_fewer_components_or_be_missing() {
    let shader = |code: &str| {
        let source = format!("#version 330 core\nin vec2 uv; uniform float k; {code}");
        outputs(Stage::Fragment, &source, &[env(0.5, 0)])[0].clone()
    };
    let found = shader("out vec3 c; void main() { c = vec3(k); c.yz += uv; c *= 2.0; }");
    assert_eq!(found, Some(vec![1.0, 1.5, 2.0, 1.0]));
    let found = shader("out float c; void main() { c = k; if (k > 0.1) c += c; }");
    assert_eq!(found, Some(vec![1.0, 0.0, 0.0, 1.0]));
    let found = shader("out vec2 c; void main() { c.y = k; }");
    assert_eq!(found, Some(vec![0.0, 0.5, 0.0, 1.0]));
    // A shader that writes no color still needs an instruction that does.
    for code in ["void main() {}", "out vec2 c; void main() { float x = k; }"] {
        assert_eq!(shader(code), Some(vec![0.0; 4]));
    }
    assert_eq!(shader("void main() { if (k > 0.1) discard; }"), None);
    let wrong = "#version 330 core\nout vec3 c; void main() { c = vec4(1.0); }";
    assert!(compile_general_shader(Stage::Fragment, wrong).is_err());
}

#[test]
fn one_declaration_can_have_several_names() {
    let source = "#version 300 es
        precision highp float;
        in vec2 uv, other;
        uniform float k, list[2], last;
        uniform sampler2D tex, second;
        const float A = 2.0, B = A * 4.0;
        out vec4 color;
        void main() {
            float t = texelFetch(second, ivec2(0), 0).r + texelFetch(tex, ivec2(0), 0).r;
            color = vec4(uv.x + other.y, k + last + t, list[1], A + B);
        }";
    let mut env = env(0.5, 0);
    let floats = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect();
    env.named.insert("other", floats(&[3.0, 4.0]));
    env.named.insert("list", floats(&[8.0, 9.0]));
    env.named.insert("last", floats(&[20.0]));
    let found = outputs(Stage::Fragment, source, &[env]);
    assert_eq!(found, [Some(vec![4.25, 20.5, 9.0, 10.0])]);
    for wrong in [
        "uniform sampler2D a, a; void main() {}",
        "uniform float a, b,; void main() {}",
        "layout(location = 0) out vec4 a, b; void main() {}",
        "const float A = 1.0, B; void main() {}",
    ] {
        let source = format!("#version 300 es\nprecision highp float; {wrong}");
        assert!(
            compile_general_shader(Stage::Fragment, &source).is_err(),
            "{wrong}"
        );
    }
}

#[test]
fn a_vertex_shader_needs_no_attributes() {
    let empty = "#version 300 es\nvoid main() {}";
    let source = "#version 300 es
        void main() {
            vec2 p = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1));
            gl_Position = vec4(p * 4.0 - 1.0, 0.0, 1.0);
        }";
    let vertices = [0f32, 1.0, 2.0].map(|number| {
        let mut env = Env::default();
        env.named.insert(VERTEX_ID, vec![number.to_bits()]);
        env
    });
    let found = outputs(Stage::Vertex, source, &vertices);
    let corner = |x, y| Some(vec![x, y, 0.0, 1.0]);
    assert_eq!(
        found,
        [corner(-1.0, -1.0), corner(3.0, -1.0), corner(-1.0, 3.0)]
    );
    // The draw paths learn from the name what the attribute is for.
    let fragment = compile_general_shader(Stage::Fragment, empty).unwrap();
    let still = "#version 300 es\nvoid main() { gl_Position = vec4(0.0); }";
    for (source, name) in [(source, VERTEX_ID), (still, NO_ATTRIBUTE)] {
        let vertex = compile_general_shader(Stage::Vertex, source).unwrap();
        let program = super::super::link(&vertex, &fragment).unwrap();
        let [attribute] = program.general_attributes() else {
            panic!("{:?}", program.general_attributes());
        };
        assert_eq!((attribute.name.as_str(), attribute.components), (name, 1));
        assert_eq!(program.integer_inputs(), Integers::default());
        assert_eq!((program.output_mask(), program.written_colors()), (1, 0));
    }
}

#[test]
fn a_program_knows_which_inputs_are_integers() {
    let vertex = "#version 300 es
        layout(location = 0) in vec4 place;
        layout(location = 1) in uvec4 unused;
        layout(location = 2) in ivec2 moved;
        layout(location = 3) in uint color;
        flat out uint c;
        void main() {
            gl_Position = place + vec4(vec2(moved), float(gl_VertexID), 0.0);
            c = color;
        }";
    let fragment = "#version 300 es
        precision highp float; flat in uint c; out vec4 color;
        void main() { color = vec4(uvec4(c >> 24, c >> 16, c >> 8, c) & 255u) / 255.0; }";
    let vertex = compile_general_shader(Stage::Vertex, vertex).unwrap();
    let fragment = compile_general_shader(Stage::Fragment, fragment).unwrap();
    let program = super::super::link(&vertex, &fragment).unwrap();
    let names = program.general_attributes().iter().map(|a| a.name.as_str());
    let names: Vec<_> = names.collect();
    let bit = |name| 1 << names.iter().position(|n| *n == name).unwrap();
    assert_eq!(names.len(), 4, "{names:?}");
    let expected = Integers {
        signed: bit("moved"),
        unsigned: bit("color"),
    };
    assert_eq!(program.integer_inputs(), expected, "{names:?}");
}

#[test]
fn nobody_waits_for_a_loop_that_never_ends() {
    for body in [
        "for (;;) s += 1.0;",
        "while (true) { s += 1.0; if (s < 0.0) continue; }",
        "while (gl_FragCoord.x < 7.0) s += 1.0;",
        "while (gl_FragCoord.x < 7.0) { while (gl_FragCoord.y < 3.0) { } }",
        "do { while (gl_FragCoord.y > 2.0) { } } while (gl_FragCoord.x > 5.0);",
    ] {
        let source = format!("{HEAD}void main() {{ float s = 0.0; {body} color = vec4(s); }}");
        let shader = compile_general_shader(Stage::Fragment, &source);
        let shader = shader.unwrap_or_else(|e| panic!("{body}: {e:?}"));
        assert!(shader.general_loops.is_empty(), "{body}");
    }
    // These end, late.
    for body in [
        "for (int i = 0; i < 100000; i++) s += 1.0;",
        "for (int i = 0; i <= 2147483647; i++) { s += 1.0; if (s > 9.0) break; }",
    ] {
        let source = format!("{HEAD}void main() {{ float s = 0.0; {body} color = vec4(s); }}");
        let shader = compile_general_shader(Stage::Fragment, &source).unwrap();
        assert_eq!(shader.general_loops.len(), 1, "{body}");
    }
}

#[test]
fn attributes_without_a_use_do_not_count() {
    let program = |used: usize| {
        let declared: String = (0..20)
            .map(|i| format!("in vec4 a{i}; in mat2 m{i};"))
            .collect();
        let declared = &declared[..declared.find("in vec4 a14").unwrap()];
        let sum: String = (0..used).map(|i| format!(" + a{}", (i * 5) % 14)).collect();
        let source = format!(
            "#version 300 es
            {declared} void main() {{ gl_Position = m9[1].xyxy{sum}; }}"
        );
        let vertex = compile_general_shader(Stage::Vertex, &source).unwrap();
        let fragment = "#version 300 es
            precision highp float; out vec4 color; void main() { color = vec4(1.0); }";
        let fragment = compile_general_shader(Stage::Fragment, fragment).unwrap();
        let attributes = link(&vertex, &fragment)?.general_attributes().to_vec();
        Ok::<_, crate::glsl::Diagnostic>(attributes.into_iter().map(|a| a.name).collect::<Vec<_>>())
    };
    assert_eq!(program(2).unwrap(), ["a0", "a5", "m9"]);
    let mut names = program(14).unwrap();
    assert_eq!(names.len(), 15);
    names.dedup();
    assert_eq!(names.len(), 15);
}

#[test]
fn stages_can_have_as_many_inputs_and_samplers_as_the_limits_say() {
    let mut vertex = String::from("#version 300 es\n");
    let mut fragment = String::from("#version 300 es\nprecision highp float; out vec4 color;\n");
    let (mut body, mut sum) = (String::new(), String::from("color = vec4(0.0);\n"));
    for i in 0..MAX_ATTRIBUTES {
        vertex += &format!("layout(location = {i}) in vec4 a{i};\n");
    }
    for i in 0..MAX_VARYINGS {
        vertex += &format!("out vec4 v{i};\n");
        body += &format!("v{i} = a{} + {i}.0;\n", MAX_ATTRIBUTES - 1 - i);
        fragment += &format!("in vec4 v{i};\nuniform sampler2D s{i};\n");
        sum += &format!("color += v{i} * texture(s{i}, v0.xy);\n");
    }
    let size = "gl_PointSize = a0.y + float(gl_VertexID);";
    vertex += &format!("void main() {{ {body} gl_Position = a0; {size} }}");
    fragment += &format!("void main() {{ {sum} }}");
    let vertex = compile_general_shader(Stage::Vertex, &vertex).unwrap();
    let fragment = compile_general_shader(Stage::Fragment, &fragment).unwrap();
    emit::VERSIONS.take();
    let program = link(&vertex, &fragment).unwrap();
    // One more is the number of the vertex.
    assert_eq!(program.general_attributes().len(), MAX_ATTRIBUTES + 1);
    assert_eq!(program.interpolator_count(), MAX_VARYINGS);
    assert_eq!(program.sampler_count(), MAX_SAMPLERS);

    let versions = emit::VERSIONS.take();
    let push = machine::constants(&versions[0].slots, &[]);
    let vector = |i: usize| [i as f32, 3.0, 0.5, 1.0];
    let start = machine::Start {
        attributes: (0..=MAX_ATTRIBUTES).map(vector).collect(),
        noise: 0x3f51_7cc1,
        ..Default::default()
    };
    let mut found = HashMap::new();
    for version in versions.iter().filter(|v| v.stage == Stage::Vertex) {
        found.extend(machine::run_both(&version.ops, false, &push, &start).stored);
    }
    assert_eq!(found.remove(&0), Some(vector(0)));
    let size = found.remove(&(1 + MAX_VARYINGS as u8));
    assert_eq!(size.map(|v| v[0]), Some(3.0 + MAX_ATTRIBUTES as f32));
    assert_eq!(found.len(), MAX_VARYINGS);
    for (slot, value) in found {
        let i = usize::from(slot) - 1;
        let source = vector(MAX_ATTRIBUTES - 1 - i);
        assert_eq!(value, source.map(|v| v + i as f32), "{slot}");
    }
    // Every unit is read once, and every vector.
    let (mut units, mut inputs) = (Vec::new(), Vec::new());
    let words: Vec<u32> = (0..MAX_SAMPLERS as u8)
        .map(|unit| 0xf478_7800 | (u32::from(unit) * 17))
        .collect();
    let last = versions.iter().rfind(|v| v.stage == Stage::Fragment);
    for op in &last.unwrap().ops {
        match *op {
            Op::Sample2DInto { unit, .. } => units.push(usize::from(unit)),
            Op::Literal { bits, .. } => units.extend(words.iter().position(|w| *w == bits)),
            Op::InterpolateInto { slot, .. } => inputs.push(usize::from(slot)),
            _ => {}
        }
    }
    units.sort_unstable();
    inputs.sort_unstable();
    inputs.dedup();
    assert!(units.into_iter().eq(0..MAX_SAMPLERS));
    assert!(inputs.into_iter().eq(0..MAX_VARYINGS));
}

#[test]
fn a_point_size_fits_beside_as_many_uniforms_as_there_is_room_for() {
    let sum: String = (0..16).map(|i| format!("v += c[{i}] * a.x;")).collect();
    let vertex = format!(
        "#version 300 es\nin vec4 a; uniform vec4 c[16]; out vec4 v;
         void main() {{ v = a; {sum} gl_Position = a; gl_PointSize = c[3].x; }}"
    );
    let fragment = "#version 300 es\nprecision highp float; in vec4 v; out vec4 o;
                    void main() { o = v; }";
    let vertex = compile_general_shader(Stage::Vertex, &vertex).unwrap();
    let fragment = compile_general_shader(Stage::Fragment, fragment).unwrap();
    assert!(link(&vertex, &fragment).unwrap().writes_point_size());
}

#[test]
fn both_stages_can_read_the_same_textures() {
    let vertex = |body: &str| {
        format!(
            "#version 300 es\nin vec4 a; out vec4 v; uniform sampler2D heights, both;
             uniform highp sampler2DArray layers; uniform highp sampler3D volume;
             void main() {{ gl_Position = a; {body} }}"
        )
    };
    let fragment = "#version 300 es\nprecision highp float; uniform sampler2D own, both;
                    in vec4 v; out vec4 o;
                    void main() { o = v + texture(own, v.xy) + texture(both, v.xy); }";
    let fragment = compile_general_shader(Stage::Fragment, fragment).unwrap();
    let body = "v = texture(heights, a.xy) + textureLod(both, a.xy, a.z)
                  + texelFetch(both, ivec2(a.xy), 0) + textureLod(layers, a.xyz, 0.0)
                  + texture(volume, a.xyz) + vec4(textureSize(heights, 0), 0, 0);";
    let source = vertex(body);
    let shader = compile_general_shader(Stage::Vertex, &source).unwrap();
    let program = link(&shader, &fragment).unwrap();
    assert!(program.samples_in_vertices());
    let names: Vec<_> = (0..program.sampler_count())
        .map(|i| program.sampler_at(i))
        .collect();
    assert_eq!(
        names,
        ["own", "both", "heights", "layers", "volume"].map(Some)
    );
    // Without neighbors there is no level that a bias could change.
    assert!(
        compile_general_shader(Stage::Vertex, &vertex("v = texture(both, a.xy, 1.0);")).is_err()
    );
    // A name stands for one uniform of the program.
    let other = "#version 300 es\nprecision highp float; uniform highp sampler3D both;
                 in vec4 v; out vec4 o; void main() { o = v + texture(both, v.xyz); }";
    let other = compile_general_shader(Stage::Fragment, other).unwrap();
    assert!(link(&shader, &other).is_err());
}

/// Number, source and 16 x 16 pixels, with 9 for all bytes of a discarded one.
fn write_program(
    file: &mut impl std::io::Write,
    seed: u64,
    source: &str,
    program: &programs::Program,
) -> std::io::Result<()> {
    file.write_all(&(seed as u32).to_le_bytes())?;
    file.write_all(&(source.len() as u32).to_le_bytes())?;
    file.write_all(source.as_bytes())?;
    for y in 0..16 {
        for x in 0..16 {
            file.write_all(&program.run([x, y]).unwrap_or([9; 4]))?;
        }
    }
    Ok(())
}

/// Which other forms of a program were refused: with uniforms in the place of
/// constants, and with few registers.
type Refused = [bool; 3];

/// Check a program as it is and in other forms.
fn check_program(program: &programs::Program, pixels: &[[i32; 2]], seed: u64) -> Result<Refused> {
    let few = [12, 17, 22, 28][seed as usize / 4 % 4];
    let source = program.source();
    let compile = compile_general_shader;
    check_source(program, compile, [program.partner(), &source], 0, pixels)?;
    let source = [source.clone(), programs::with_uniforms(&source)];
    Ok([(1, 0), (0, few), (1, few)].map(|(form, tight)| {
        let both = [program.partner(), &source[form]];
        check_source(program, compile, both, tight, pixels).is_err()
    }))
}

/// Check what a program computes for `pixels`, on the expression graph and on
/// the instructions of every version of the shader.
fn check_source(
    program: &programs::Program,
    compile: fn(Stage, &str) -> Result<Shader<'_>>,
    [partner, source]: [&str; 2],
    tight: usize,
    pixels: &[[i32; 2]],
) -> Result<()> {
    let bytes = |v: &[f32]| -> [u8; 4] {
        let bytes: Vec<u8> = v.iter().map(|v| (v * 255.0).round() as u8).collect();
        bytes.try_into().unwrap()
    };
    let position = [0.5, -0.25, 0.0, 1.0];
    let fragment = program.stage == Stage::Fragment;
    let other = match program.stage {
        Stage::Fragment => Stage::Vertex,
        _ => Stage::Fragment,
    };
    let partner = compile(other, partner)?;
    let shader = compile(program.stage, source)?;
    emit::VERSIONS.take();
    emit::TIGHT.set(tight);
    let linked = if fragment {
        link(&partner, &shader)
    } else {
        link(&shader, &partner)
    };
    emit::TIGHT.set(0);
    linked?;
    let versions = emit::VERSIONS.take();
    let mut versions: Vec<_> = versions
        .iter()
        .filter(|v| v.stage == program.stage)
        .map(|v| {
            (
                v,
                machine::constants(&v.slots, &programs::UNIFORMS.map(f32::to_bits)),
            )
        })
        .collect();
    // The other versions of a vertex shader share the constants of the first.
    for i in 1..versions.len() {
        if versions[i].1.is_empty() {
            versions[i].1 = versions[0].1.clone();
        }
    }
    let envs: Vec<_> = pixels
        .iter()
        .map(|&pixel| {
            let mut env = Env {
                pixel: pixel.map(|v| v as u32),
                ..Env::default()
            };
            let words = |v: [f32; 2]| v.map(f32::to_bits).to_vec();
            env.named.insert("p", words([position[0], position[1]]));
            env.named.insert("at", words(pixel.map(|v| v as f32)));
            let uniforms = programs::UNIFORMS.map(f32::to_bits);
            env.named.insert("quarters", uniforms.to_vec());
            env
        })
        .collect();
    let found = interp::evaluate(&shader, source, &envs);
    for (&pixel, found) in pixels.iter().zip(found) {
        let expected = program.run(pixel);
        // The position comes before the varyings.
        let found = found.map(|v| bytes(&v[v.len() - 4..]));
        assert_eq!(found, expected, "graph at {pixel:?}\n{source}");
        for (version, push) in &versions {
            for (noise, company) in [(0x3f51_7cc1, 0), (0xc2b2_ae35, !0), (0x3f51_7cc1, 0x9a4c)] {
                let mut start = machine::Start {
                    pixel: pixel.map(|v| v as u32),
                    noise,
                    jumps: version.jumps.clone(),
                    company,
                    ..Default::default()
                };
                if !fragment {
                    let [x, y] = pixel.map(|v| v as f32);
                    let junk = f32::from_bits(noise);
                    let attribute = |[x, y]: [f32; 2]| [x, y, junk, junk];
                    start.attributes =
                        vec![attribute([position[0], position[1]]), attribute([x, y])];
                }
                let end = machine::run(&version.ops, push, &start);
                if fragment {
                    let found = end.color.map(|v| bytes(&v));
                    assert_eq!(found, expected, "instructions at {pixel:?}\n{source}");
                }
                for (slot, value) in end.stored {
                    if slot == 0 {
                        assert_eq!(value, position, "position\n{source}");
                    } else {
                        let found = Some(bytes(&value));
                        assert_eq!(found, expected, "instructions at {pixel:?}\n{source}");
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn random_programs_compute_what_their_syntax_tree_says() {
    // Programs that failed once: registers needed after a branch, a register
    // swap between finished colors, loops inside of loops, loops that got their
    // limits from a block that did not run, and with few registers one that two
    // arms share.
    const FAILED: [u64; 10] = [
        20_096, 20_280, 20_698, 71_293, 3_563, 10_834, 1_343, 1_684, 2_066, 3_004_529,
    ];
    // G31_PROGRAMS asks for more, G31_PROGRAMS_FILE for a file with all of
    // them and their pixels, to run on the hardware.
    let number = |name| std::env::var(name).ok().and_then(|v| v.parse::<u64>().ok());
    let more = number("G31_PROGRAMS");
    let first = number("G31_PROGRAMS_FROM").unwrap_or(0);
    let seeds: Vec<_> = match more {
        Some(count) => (first..first + count).collect(),
        None => (0..400).chain(FAILED).collect(),
    };
    let mut file = std::env::var_os("G31_PROGRAMS_FILE")
        .map(|path| std::io::BufWriter::new(std::fs::File::create(path).unwrap()));
    let mut refused = Vec::new();
    let mut counts = [0; 3];
    for &seed in &seeds {
        let stage = if seed % 4 == 3 {
            Stage::Vertex
        } else {
            Stage::Fragment
        };
        let textured = stage == Stage::Fragment || seed % 8 == 7;
        let program = programs::Program::new(stage, textured, &mut programs::Random(seed));
        let pixels = [
            [0, 0],
            [1, 0],
            [3, 2],
            [5, 9],
            [7, 7],
            [8, 3],
            [12, 15],
            [15, 6],
        ];
        match check_program(&program, &pixels, seed) {
            Err(e) => refused.push((seed, e.reason)),
            Ok(forms) => {
                for (count, refused) in counts.iter_mut().zip(forms) {
                    *count += u32::from(refused);
                }
                if let Some(file) = &mut file {
                    write_program(file, seed, &program.source(), &program).unwrap();
                }
            }
        }
    }
    let count = seeds.len();
    eprintln!("{} of {count} programs refused: {refused:?}", refused.len());
    eprintln!("other forms refused: {counts:?}");
    assert!(more.is_some() || refused.is_empty());
}

/// Makes SPIR-V as glslang does. `G31_GLSLANG` names the program for this.
struct Assembler {
    program: std::ffi::OsString,
    folder: std::path::PathBuf,
}

impl Assembler {
    fn new() -> Option<Self> {
        static COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let program = std::env::var_os("G31_GLSLANG")?;
        let number = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let folder = format!("g31-spirv-{}-{number}", std::process::id());
        let folder = std::env::temp_dir().join(folder);
        std::fs::create_dir_all(&folder).unwrap();
        Some(Self { program, folder })
    }

    /// The end of the name says what kind of shader it is.
    fn module(&self, name: &str, source: &str, options: &[&str]) -> Vec<u32> {
        let [from, to] = [name.to_owned(), format!("{name}.spv")].map(|n| self.folder.join(n));
        std::fs::write(&from, source).unwrap();
        let mut run = std::process::Command::new(&self.program);
        let run = run.args(["-V", "--quiet"]).args(options);
        let run = run.arg("-o").arg(&to).arg(&from).output().unwrap();
        assert!(run.status.success(), "{run:?}\n{source}");
        let bytes = std::fs::read(&to).unwrap();
        let words = bytes.as_chunks::<4>().0.iter();
        words.map(|b| u32::from_le_bytes(*b)).collect()
    }
}

impl Drop for Assembler {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.folder);
    }
}

/// The module as it is written, and after two optimizers have moved its blocks.
const FORMS: [&[&str]; 3] = [&[], &["-Os"], &["-O"]];

/// The same programs for Vulkan. Nothing happens without an assembler.
#[test]
fn random_programs_survive_the_way_through_spirv() {
    let Some(assembler) = Assembler::new() else {
        return;
    };
    let number = |name| std::env::var(name).ok().and_then(|v| v.parse::<u64>().ok());
    let first = number("G31_PROGRAMS_FROM").unwrap_or(0);
    let vertex = "#version 450\nlayout(location = 0) in vec2 p;
         void main() { gl_Position = vec4(p, 0.0, 1.0); }";
    let vertex = assembler.module("partner.vert", vertex, &[]);
    let mut refused = Vec::new();
    for seed in first..first + number("G31_PROGRAMS").unwrap_or(400) {
        let program = programs::Program::new(Stage::Fragment, true, &mut programs::Random(seed));
        let source = program.source();
        let body = source.split_once("out vec4 color;\n").unwrap().1;
        let source = format!(
            "#version 450\nlayout(location = 0) out vec4 color;
layout(set = 0, binding = 0) uniform sampler2D tex;\n{body}"
        );
        for options in FORMS {
            let fragment = assembler.module("program.frag", &source, options);
            let linked = super::super::link_spirv_general(&vertex, "main", &fragment, "main");
            let checked = linked.and_then(|linked| {
                let source = [&linked.vertex_glsl[..], &linked.fragment_glsl];
                let pixels = [
                    [0, 0],
                    [1, 0],
                    [3, 2],
                    [5, 9],
                    [7, 7],
                    [8, 3],
                    [12, 15],
                    [15, 6],
                ];
                check_source(&program, compile_translated, source, 0, &pixels)
            });
            if let Err(e) = checked {
                refused.push((seed, options.concat(), e.reason));
            }
        }
    }
    eprintln!("{} refused: {refused:?}", refused.len());
}
