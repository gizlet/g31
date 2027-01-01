//! Variables in the private memory of a thread. `outputs` compares all attempts, of
//! which the later ones have more variables there.
use super::*;

const HEAD: &str = "#version 310 es
precision highp float;
precision highp int;
uniform int seed;
uniform vec4 look;
struct Cell { bool used; ivec2 at; mat3 turn; float list[3]; };
out vec4 color;
";

fn env(seed: u32) -> Env {
    let mut env = Env::default();
    env.named.insert("seed", vec![seed]);
    let look = [0.5f32, -2.0, 3.0, 8.0].map(f32::to_bits);
    env.named.insert("look", look.to_vec());
    env
}

/// The colors for a few seeds.
#[track_caller]
fn colors(code: &str) -> Vec<Option<Vec<f32>>> {
    let envs: Vec<_> = (0..5).map(env).collect();
    outputs(Stage::Fragment, &format!("{HEAD}{code}"), &envs)
}

#[test]
fn elements_are_where_a_subscript_says() {
    let found = colors(
        "void main() {
            float a[32]; ivec3 b[9];
            for (int i = 0; i < 32; i++) a[i] = float(i * i);
            for (int i = 0; i < 9; i++) b[i].yz = ivec2(i, seed);
            a[seed * 3] += 0.5; a[31 - seed]++; b[seed] = ivec3(7); b[seed + 1][seed % 3] = -1;
            float sum = 0.0;
            for (int i = 0; i < 32; i++) { if (i == 20) continue; sum += a[i]; }
            color = vec4(sum, a[seed * 3], b[seed + 1].y, b[seed][1] + b[8].z);
        }",
    );
    let squares: i32 = (0..32).filter(|i| *i != 20).map(|i| i * i).sum();
    for (seed, found) in (0..).zip(found) {
        let index = 3 * seed;
        let at = (index * index) as f32 + 0.5;
        let y = if seed % 3 == 1 { -1 } else { seed + 1 };
        let expected = [squares as f32 + 1.5, at, y as f32, (7 + seed) as f32];
        assert_eq!(found, Some(expected.to_vec()), "{seed}");
    }
}

#[test]
fn structures_and_whole_arrays_go_to_memory_and_back() {
    let found = colors(
        "Cell swap(inout Cell all[4], int i) {
            Cell old = all[i]; all[i] = all[3 - i]; all[3 - i] = old; return old;
        }
        void main() {
            Cell all[4], others[4];
            for (int i = 0; i < 4; i++) {
                all[i].used = i % 2 == 1; all[i].at = ivec2(i, -i); all[i].turn = mat3(float(i));
                for (int k = 0; k < 3; k++) all[i].list[k] = float(10 * i + k);
            }
            others = all;
            Cell old = swap(all, seed % 4);
            others[1].list[seed % 3] = 100.0;
            bool same = all[1].list == others[1].list;
            Cell now = all[seed % 4];
            color = vec4(float(now.at.y) + now.turn[1][1], now.list[2] + old.list[seed % 3],
                         float(same) + float(now.used) * 2.0, others[1].list[1]);
        }",
    );
    for (seed, found) in (0..).zip(found) {
        let (i, j) = (seed % 4, 3 - seed % 4);
        let list = |cell: i32, k: i32| (10 * cell + k) as f32;
        let used = f32::from(u8::from(j % 2 == 1));
        let middle = if seed % 3 == 1 { 100. } else { 11. };
        let expected = [0., list(j, 2) + list(i, seed % 3), used * 2., middle];
        assert_eq!(found, Some(expected.to_vec()), "{seed}");
    }
}

#[test]
fn names_and_branches_mean_what_they_mean_in_registers() {
    colors(
        "float last[6];
        float sum(float a[6]) { float s = 0.0; for (int i = 0; i < 6; i++) s += a[i]; return s; }
        void fill(out float a[6], float first) {
            for (int i = 0; i < 6; i++) { a[i] = first; if (i == seed) return; first *= 2.0; }
        }
        void main() {
            float a[6]; vec4 b = look; int n = seed;
            fill(a, look.x);
            { float a = 3.0; b.y += a; { vec3 a[8]; a[n + 2] = vec3(b.y); b.z = a[seed + 2].z; } }
            { mat4 c[2]; c[n & 1][n & 3] = b; last[n] = c[seed & 1][seed & 3].w; }
            do { int c[7]; c[n] = n; n -= 2; last[c[n + 2]] += 1.0; } while (n > 0);
            switch (seed) {
                case 1: a[1] = 9.0;
                case 2: a[2] += 1.0; break;
                case 3: if (a[2] > 1.0) discard;
                default: a[seed] = last[seed];
            }
            color = vec4(sum(a), sum(last), b.y + b.z, a[n + 2]);
        }",
    );
}

#[test]
fn a_shader_that_is_too_large_for_registers_goes_to_memory() {
    // Every store could be to each of the elements.
    let steps: String = (0..40)
        .map(|k| {
            format!(
                "grid[(x * {} + {k}) & 255] += x; x = grid[(x + {k}) & 255] + 1;\n",
                k + 3
            )
        })
        .collect();
    let source = format!(
        "{HEAD}void main() {{
            int grid[256]; int x = seed;
            for (int i = 0; i < 256; i++) grid[i] = i;
            for (int turn = 0; turn < 3; turn++) {{ {steps} }}
            color = vec4(x & 1023, grid[seed], 0.0, 1.0);
        }}"
    );
    let shader = compile_general_shader(Stage::Fragment, &source).unwrap();
    assert_eq!((shader.attempt, shader.compute.private_bytes), (1, 1024));
    for seed in 0..5 {
        let mut grid: [i32; 256] = std::array::from_fn(|i| i as i32);
        let mut x = seed;
        for _ in 0..3 {
            for k in 0..40 {
                grid[((x * (k + 3) + k) & 255) as usize] += x;
                x = grid[((x + k) & 255) as usize] + 1;
            }
        }
        let expected = [(x & 1023) as f32, grid[seed as usize] as f32, 0., 1.];
        let found = interp::evaluate(&shader, &source, &[env(seed as u32)]);
        assert_eq!(found, [Some(expected.to_vec())]);
    }
    let vertex = "#version 310 es\nvoid main() { gl_Position = vec4(1.0); }";
    let vertex = compile_general_shader(Stage::Vertex, vertex).unwrap();
    let program = link(&vertex, &shader).unwrap();
    assert!(program.fragment_config().tls_per_thread >= 1024);
}

#[test]
fn a_loop_can_carry_more_values_than_there_are_registers() {
    let names = || (0..24).map(|k| format!("v{k}"));
    let declared: String = names().map(|v| format!("vec4 {v} = look;")).collect();
    let turned: String = (0..24)
        .map(|k| format!("v{k} = v{}.yzwx * 0.75 + float(i + {k});", (k + 1) % 24))
        .collect();
    let sum: Vec<_> = names().collect();
    let source = format!(
        "{HEAD}void main() {{ {declared}
            for (int i = 0; i < seed * 50; i++) {{ vec4 old = v0; {turned} v23 += old; }}
            color = ({}) * 0.001;
        }}",
        sum.join(" + ")
    );
    let vertex = "#version 310 es\nvoid main() { gl_Position = vec4(1.0); }";
    let vertex = compile_general_shader(Stage::Vertex, vertex).unwrap();
    let shader = compile_general_shader(Stage::Fragment, &source).unwrap();
    assert_eq!(shader.attempt, 0);
    let program = link(&vertex, &shader).unwrap();
    assert!(program.fragment_config().tls_per_thread > 24);
}
