//! Elements, columns and components of uniform blocks that are known at run
//! time, in the modules that glslang makes of `tests/device/glsl/lanes.*`.
use super::super::super::general::{compile_translated, tests::interp::evaluate};
use super::*;

#[test]
fn any_part_of_a_uniform_block_can_have_a_moving_index() {
    // Each word of the blocks has another value, integers where the shader
    // has some.
    let block: Vec<u32> = (0..22 * 4)
        .map(|i| match i {
            44..52 => 1000 + i,
            _ => (i as f32).to_bits(),
        })
        .collect();
    let push: Vec<u32> = (0..16)
        .map(|i| match i {
            8.. => 2000 + i,
            _ => (300.0 + i as f32).to_bits(),
        })
        .collect();
    let of = |words: &[u32], at: i32| f32::from_bits(words[at as usize]);
    let number = |words: &[u32], at: i32| words[at as usize] as f32;
    for fragment in ["LANES_FS", "LANES_FSS"] {
        let modules = ["LANES_VS", fragment].map(stored);
        let program = link_spirv_general(&modules[0], "main", &modules[1], "main").unwrap();
        let shader = compile_translated(Stage::Fragment, &program.fragment_glsl).unwrap();
        let pixels = (0..24 * 12).map(|i| [i % 24, i / 24]);
        let envs: Vec<_> = pixels
            .clone()
            .map(|pixel| {
                let mut env = Env {
                    pixel: pixel.map(|v| v as u32),
                    ..Env::default()
                };
                env.named.insert("_U0_0", block.clone());
                env.named.insert("_U4294967295_0", push.clone());
                env
            })
            .collect();
        let colors = evaluate(&shader, &program.fragment_glsl, &envs);
        for ([x, y], color) in pixels.zip(colors) {
            // Words from the start of the block, as std140 has them.
            let (w, r, c, n, s) = (0, 16, 32, 44, 52);
            let want = [
                of(&block, w + (x >> 2 & 3) * 4 + (x & 3)) + of(&block, r + (x & 3) * 4 + (y & 3)),
                of(&block, c + x % 3 * 4 + y % 3) + number(&block, n + (y & 1) * 4 + (x & 3)),
                of(&push, (x + y) & 7) + of(&block, s + x % 3 * 12 + (x >> 3) % 3 * 4 + (y & 1)),
                number(&push, 8 + y % 3 * 2 + (x & 1)),
            ];
            for (found, want) in color.unwrap().into_iter().zip(want) {
                assert!(
                    (found * 255.0 - want).abs() < 0.01,
                    "{fragment} at {x}, {y}: {} and {want}",
                    found * 255.0
                );
            }
        }
    }
}
