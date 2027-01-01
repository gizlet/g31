//! Variables between the stages that are blocks, structures, matrices and parts of
//! locations, in the modules that glslang makes of `tests/device/glsl/stages.*`.
use super::super::super::general::{compile_translated, tests::interp::evaluate};
use super::*;

const AT: [f32; 2] = [0.25, 0.75];
const TALL: [[f32; 3]; 2] = [[0.1, 0.2, 0.3], [0.05, 0.15, 0.25]];
const FIRST: f32 = 20.0;
const REST: [f32; 3] = [0.6, 0.7, 0.8];

/// What the fragment shader shows in a cell, at the place of this vertex.
fn cell(n: usize) -> [f32; 4] {
    let [x, y] = AT;
    let wide = |k: usize| [TALL[0][k], TALL[1][k]];
    let all = |k: usize| wide(0)[k] * 0.5 + wide(1)[k] * 0.25 + wide(2)[k] * 0.125;
    let two = |[r, g]: [f32; 2]| [r, g, 1.0, 1.0];
    match n {
        0 => [0, 1, 2, 3].map(|k| {
            if k < 3 {
                TALL[0][k] + TALL[1][k] * 2.0
            } else {
                1.0
            }
        }),
        1 => [0, 1, 2, 3].map(|k| if k < 3 { FIRST * 3.0 / 255.0 } else { 1.0 }),
        2..=4 => two(wide(n - 2)),
        5 => [REST[0], REST[1], REST[2], 1.0],
        6 => [TALL[0][2], TALL[1][2], 0.25, 0.5],
        7 => two(AT),
        8 => [REST[0], REST[2], 0.0, 1.0],
        9 => [x, REST[1], 0.75, 1.0],
        10..=12 => two([(n - 10) as f32 * 0.25, y]),
        13 => two([0.85, y]),
        14 => [all(0), all(1), 0.0, 1.0],
        _ => [wide(0)[0] * 0.5, wide(0)[1] * 0.5, 0.0, 1.0],
    }
}

#[test]
fn stages_exchange_blocks_structures_and_parts_of_locations() {
    for (vertex, fragment) in [("STAGES_VS", "STAGES_FS"), ("STAGES_VSS", "STAGES_FSS")] {
        let modules = [vertex, fragment].map(stored);
        let program = link_spirv_general(&modules[0], "main", &modules[1], "main").unwrap();
        // Four words for each vector of an input.
        let mut env = Env::default();
        let words = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        env.named.insert("_a0", words(&AT));
        let [[a, b, c], [d, e, f]] = TALL;
        env.named.insert("_a1", words(&[a, b, c, 0.0, d, e, f]));
        let [x, y, z] = REST;
        env.named.insert("_a3", words(&[FIRST, x, y, z]));
        let first = compile_translated(Stage::Vertex, &program.vertex_glsl).unwrap();
        let given = evaluate(&first, &program.vertex_glsl, &[env]);
        let given = given[0].as_ref().unwrap();
        assert_eq!(given[..4], [-0.5, 0.5, -1.0, 1.0], "{vertex}");
        let mut from = given[4..].iter();
        let mut passed: HashMap<&'static str, Vec<u32>> = HashMap::new();
        for varying in &first.general_varyings_out {
            let words = passed.entry(varying.decl.name.to_owned().leak());
            let words = words.or_default();
            words.resize(4 * usize::from(varying.part), 0);
            let parts = from.by_ref().take(varying.decl.width);
            words.extend(parts.map(|v| v.to_bits()));
        }
        assert_eq!(from.len(), 0, "{vertex}");
        let envs: Vec<_> = (0..16u32)
            .map(|n| Env {
                named: passed.clone(),
                pixel: [n % 4 * 16 + 3, n / 4 * 16 + 9],
                ..Env::default()
            })
            .collect();
        let second = compile_translated(Stage::Fragment, &program.fragment_glsl).unwrap();
        let colors = evaluate(&second, &program.fragment_glsl, &envs);
        for (n, color) in colors.into_iter().enumerate() {
            let (color, want) = (color.unwrap(), cell(n));
            let close = color.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-5);
            assert!(close, "{fragment}, cell {n}: {color:?} and {want:?}");
        }
    }
}
