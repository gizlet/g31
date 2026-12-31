//! Nested statements, in the modules that glslang makes of
//! `tests/device/glsl/flow.*`.
use super::super::super::general::{compile_translated, tests::interp::evaluate};
use super::*;

/// The words of a module that the device checks have as well.
fn stored(name: &str) -> Vec<u32> {
    let text = include_str!("../../../../../../../tests/device/modules.h");
    let start = text.find(&format!(" {name}[")).unwrap();
    let (_, words) = text[start..].split_once('{').unwrap();
    let (words, _) = words.split_once('}').unwrap();
    let words = words.split(',').map(str::trim).filter(|w| !w.is_empty());
    let number = |w: &str| u32::from_str_radix(w.strip_prefix("0x").unwrap(), 16).unwrap();
    words.map(number).collect()
}

fn found(a: i32, b: i32) -> i32 {
    for i in (a..40).step_by(b as usize + 1) {
        for j in 0..4 {
            if i * j == 12 {
                return i + j;
            }
            if i + j > 36 {
                return 100 + i;
            }
        }
        if i == 13 {
            break;
        }
    }
    7
}

fn section(kind: i32, a: i32) -> i32 {
    1 + match kind {
        0 if a > 40 => 0,
        0 => 11,
        1 => 10,
        2 if a > 9 && a < 30 => 49,
        2 if a > 9 => 100,
        2 => 3,
        3 => 20 * a.min(5) + 5,
        _ => 5,
    }
}

fn rounds(a: i32, b: i32) -> i32 {
    let (mut sum, mut i) = (0, a);
    loop {
        i += 1;
        match i % 8 {
            1 | 5 => {}
            2 => sum += 3,
            6 if sum <= 20 => sum += 2,
            6 => sum += i,
            7 => sum += 100 + i,
            _ => sum += 1 + i,
        }
        if i >= b || found(sum, 1) == 7 {
            return sum;
        }
    }
}

fn pixel(x: i32, y: i32) -> Option<[i32; 4]> {
    if x == y {
        return Some([0, 255, 0, 255]);
    }
    let mut sum = 40;
    for i in 0..8 {
        sum += i * x;
        if sum > 3 * y + 200 {
            return Some([i, x, y, 255]);
        }
        if sum == 3 * y {
            return None;
        }
    }
    let color = [found(x, y & 3), section(y % 6, x), rounds(x & 15, y), 255];
    Some(color.map(|c| c & 255))
}

#[test]
fn statements_can_leave_the_ones_around_them() {
    for (vertex, fragment) in [("FLOW_VS", "FLOW_FS"), ("FLOW_VSS", "FLOW_FSS")] {
        let modules = [vertex, fragment].map(stored);
        let program = link_spirv_general(&modules[0], "main", &modules[1], "main").unwrap();
        let shader = compile_translated(Stage::Fragment, &program.fragment_glsl).unwrap();
        let pixels = (0..64 * 64).map(|i| [i % 64, i / 64]);
        let envs: Vec<_> = pixels
            .clone()
            .map(|pixel| {
                let mut env = Env {
                    pixel: pixel.map(|v| v as u32),
                    ..Env::default()
                };
                env.named.insert("_v0", vec![40]);
                env
            })
            .collect();
        let colors = evaluate(&shader, &program.fragment_glsl, &envs);
        for ([x, y], color) in pixels.zip(colors) {
            let bytes = |color: Vec<f32>| {
                let mut bytes = color.into_iter().map(|c| (c * 255.0).round() as i32);
                std::array::from_fn(|_| bytes.next().unwrap())
            };
            assert_eq!(color.map(bytes), pixel(x, y), "{fragment} at {x}, {y}");
        }

        // The corners of a triangle around everything.
        let shader = compile_translated(Stage::Vertex, &program.vertex_glsl).unwrap();
        let corners = [[-1.0, -1.0], [3.0, -1.0], [-1.0, 3.0]];
        let envs = [0.0f32, 1.0, 2.0].map(|n| {
            let mut env = Env::default();
            env.named.insert(VERTEX_ID, vec![n.to_bits()]);
            env
        });
        let found = evaluate(&shader, &program.vertex_glsl, &envs);
        for ([x, y], found) in corners.into_iter().zip(found) {
            let found = found.unwrap();
            // The depth goes from -w to w.
            assert_eq!(found[..4], [x, y, 0.0, 1.0], "{vertex}");
            assert_eq!(found[4].to_bits(), 40, "{vertex}");
        }
    }
}
