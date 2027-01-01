//! Compute shaders on the graph and on the instructions.
use super::{
    machine,
    team::{Team, Thread},
    *,
};
use std::fmt::Write;

const START: &str = "#version 310 es\n";

/// Where a buffer of the test starts.
fn address(buffer: usize) -> u32 {
    0x0100_0000 * (buffer as u32 + 1) + 0x40
}

/// What a dispatch finds.
#[derive(Clone, Default)]
pub(super) struct Scene {
    pub groups: [u32; 3],
    /// Only these groups behind so many others.
    pub first: [u32; 3],
    pub buffers: Vec<Vec<u32>>,
    /// The buffers of the blocks, if not each has the one with its number.
    pub blocks: Vec<usize>,
    /// The buffers at the binding points for counters.
    pub counters: Vec<usize>,
    pub uniforms: Vec<(&'static str, Vec<u32>)>,
    /// Those that have their texels in one of the buffers.
    pub images: Vec<Picture>,
}

/// An image of so many texels.
#[derive(Clone, Default)]
pub(super) struct Picture {
    buffer: usize,
    size: [u32; 3],
    /// Bytes between rows and between layers.
    steps: [u32; 2],
}

impl Scene {
    fn driver(&self, word: emit::DriverWord) -> u32 {
        let buffer = |k: u8| match usize::from(k).checked_sub(FIRST_COUNTERS) {
            Some(binding) => self.counters[binding],
            None => self.blocks.get(usize::from(k)).copied().unwrap_or(k.into()),
        };
        let size = |k: u8| 4 * self.buffers[buffer(k)].len() as u32;
        match word {
            emit::DriverWord::Address(k) => address(buffer(k)),
            emit::DriverWord::Size(k) => size(k),
            emit::DriverWord::Last(k, bytes) => size(k) - u32::from(bytes),
            emit::DriverWord::Groups(axis) => self.groups[usize::from(axis)],
            emit::DriverWord::Image(k, word) => {
                let image = &self.images[usize::from(k)];
                match word {
                    ImageWord::Address => address(image.buffer),
                    ImageWord::Width => image.size[0],
                    ImageWord::Height => image.size[1],
                    ImageWord::Layers => image.size[2],
                    ImageWord::Row => image.steps[0],
                    ImageWord::Layer => image.steps[1],
                }
            }
        }
    }

    /// Run `thread` for each thread, and give back the buffers.
    fn run(
        &self,
        size: [u32; 3],
        shared_bytes: u32,
        thread: impl Fn(&Thread) + Sync,
    ) -> Vec<Vec<u32>> {
        let mut memory = HashMap::new();
        for (k, words) in self.buffers.iter().enumerate() {
            memory.extend((address(k)..).step_by(4).zip(words.iter().copied()));
        }
        let [x, y, z] = self.groups;
        for group in 0..x * y * z {
            let group = [group % x, group / x % y, group / x / y];
            let group = [0, 1, 2].map(|i| self.first[i] + group[i]);
            let team = Team::new(memory, shared_bytes, size.iter().product());
            let threads = Thread::all(&team, size, group);
            std::thread::scope(|scope| {
                for t in &threads {
                    scope.spawn(|| thread(t));
                }
            });
            memory = std::mem::take(&mut *team.global.lock().unwrap());
        }
        let buffers = self.buffers.iter().enumerate();
        buffers
            .map(|(k, words)| {
                let at = (address(k)..).step_by(4).take(words.len());
                at.map(|at| memory[&at]).collect()
            })
            .collect()
    }
}

/// The buffers after a dispatch, for which all versions of a shader agree. With
/// `tight`, there are only so many registers at first.
fn dispatch(source: &str, scene: &Scene, tight: &[usize]) -> Result<Vec<Vec<u32>>> {
    let shader = compile_general_shader(Stage::Compute, source)?;
    let expected = run_shader(&shader, source, scene, tight)?;
    for attempt in 1..ATTEMPTS.len() {
        let shader = compile_once(Stage::Compute, source, false, attempt)?;
        if shader.compute.private_bytes != 0 {
            let found = run_shader(&shader, source, scene, tight)?;
            assert_eq!(found, expected, "attempt {attempt}\n{source}");
        }
    }
    Ok(expected)
}

/// The same for a module. The binding of a block is the number of its buffer.
fn dispatch_module(words: &[u32], scene: &Scene, tight: &[usize]) -> Result<Vec<Vec<u32>>> {
    let kernel = crate::graphics::link_spirv_compute(words, "main")?;
    let blocks = kernel.buffers.iter().map(|b| b.binding as usize).collect();
    let scene = Scene {
        blocks,
        ..scene.clone()
    };
    let shader = compile_translated(Stage::Compute, &kernel.glsl)?;
    run_shader(&shader, &kernel.glsl, &scene, tight)
}

fn run_shader(
    shader: &Shader<'_>,
    source: &str,
    scene: &Scene,
    tight: &[usize],
) -> Result<Vec<Vec<u32>>> {
    let optimized = opt::optimize(shader);
    let size = shader.compute.local_size.unwrap();
    let mut env = Env::default();
    for u in &shader.general_uniforms {
        let words = match emit::DriverWord::parse(&u.name) {
            Some(word) => vec![scene.driver(word)],
            None if u.name == WORKGROUPS => scene.groups.to_vec(),
            None => {
                let mut own = scene.uniforms.iter();
                own.find(|(name, _)| *name == u.name).unwrap().1.clone()
            }
        };
        env.named.insert(String::leak(u.name.to_string()), words);
    }
    let env = |thread: &Thread| Env {
        named: env.named.clone(),
        thread: Some(thread.clone()),
        ..Env::default()
    };
    let shared = shader.compute.shared_bytes;
    let expected = scene.run(size, shared, |t| {
        interp::run(shader, &env(t));
    });
    if let Some(optimized) = &optimized {
        let found = scene.run(size, shared, |t| {
            interp::run(optimized, &env(t));
        });
        assert_eq!(found, expected, "optimizer\n{source}");
    }
    for &tight in tight {
        emit::VERSIONS.take();
        emit::TIGHT.set(tight);
        let program = emit::link_compute(shader);
        emit::TIGHT.set(0);
        let program = program?;
        let kernel = program.kernel().unwrap();
        let mut uniforms = vec![0; program.uniform_words()];
        for u in program.uniforms() {
            let own = scene.uniforms.iter().find(|(name, _)| *name == u.name);
            if let Some((_, words)) = own {
                uniforms[usize::from(u.word)..][..words.len()].copy_from_slice(words);
            }
        }
        // Here the buffers with counters have the next numbers.
        let blocks = 0..kernel.buffers.len();
        let blocks = blocks.map(|k| scene.blocks.get(k).copied().unwrap_or(k));
        let counters = kernel.counters.iter();
        let counters = counters.map(|c| scene.counters[c.binding as usize]);
        let numbered = Scene {
            blocks: blocks.chain(counters).collect(),
            ..scene.clone()
        };
        for &(at, word) in &kernel.driver {
            uniforms[usize::from(at)] = numbered.driver(word);
        }
        for version in emit::VERSIONS.take() {
            let push = machine::constants(&version.slots, &uniforms);
            for (noise, clauses) in [(0x3f51_7cc1, false), (0xc2b2_ae35, false), (!7, true)] {
                let found = scene.run(size, shared, |thread| {
                    let start = machine::Start {
                        uniforms: uniforms.clone(),
                        noise,
                        thread: Some((thread, kernel.thread_words)),
                        jumps: version.jumps.clone(),
                        ..Default::default()
                    };
                    if clauses {
                        let end = machine::run_clauses(&version.ops, false, &push, &start);
                        assert!(end.is_some(), "the scheduler does not know an operation");
                    } else {
                        machine::run(&version.ops, &push, &start);
                    }
                });
                let what = if clauses { "clauses" } else { "instructions" };
                if clauses && found != expected {
                    explain(&version.ops, &push, |f| {
                        scene.run(size, shared, |thread| {
                            f(
                                thread,
                                &machine::Start {
                                    uniforms: uniforms.clone(),
                                    noise,
                                    thread: Some((thread, kernel.thread_words)),
                                    ..Default::default()
                                },
                            )
                        });
                    });
                }
                assert_eq!(found, expected, "{what}, {tight} registers\n{source}");
            }
        }
    }
    Ok(expected)
}

/// Print the clauses and where each thread goes another way with them than with
/// its operations.
fn explain(
    ops: &[g31_bifrost::isa::GraphicsOp],
    push: &[u32],
    run: impl Fn(&(dyn Fn(&Thread, &machine::Start<'_>) + Sync)),
) {
    let logs = [None, Some(false)].map(|clauses| {
        let logs = std::sync::Mutex::new(std::collections::BTreeMap::new());
        run(&|thread, start| {
            let log = machine::log(ops, clauses, push, start);
            logs.lock().unwrap().insert(thread.words[0], log);
        });
        logs.into_inner().unwrap()
    });
    for (thread, log) in &logs[0] {
        let first = machine::first_difference(log, &logs[1][thread]);
        println!("thread {thread}: {first}");
    }
    let model = g31_bifrost::isa::schedule::general::model::Model::new(ops, false);
    println!("{}", model.unwrap());
}

/// The same for a shader that has to work, with many and with few registers.
#[track_caller]
pub(super) fn dispatched(source: &str, scene: &Scene) -> Vec<Vec<u32>> {
    let source = format!("{START}{source}");
    dispatch(&source, scene, &[0, 10]).unwrap_or_else(|e| panic!("{e:?}\n{source}"))
}

fn floats(values: impl IntoIterator<Item = f32>) -> Vec<u32> {
    values.into_iter().map(f32::to_bits).collect()
}

#[test]
fn exact_operations_round_one_by_one() {
    let numbers = [3, 800, 4095, 8190].map(|d| {
        let d = d as f32 / 16_777_216.;
        [1. + 2. * d, 1. - d, 7000., -2.]
    });
    let scene = Scene {
        groups: [1, 1, 1],
        buffers: vec![floats(numbers.into_iter().flatten())],
        ..Default::default()
    };
    for name in ["EXACT_CS", "EXACT_CSS"] {
        let words = crate::glsl::graphics::spirv_glsl::tests::stored(name);
        let out = &dispatch_module(&words, &scene, &[0, 10]).unwrap()[0];
        for (found, [x, y, z, _]) in out.chunks(4).zip(numbers) {
            let expected = [x * y - 1., (z + x) - z, x * 3. * 0.333_333_34];
            assert_eq!(found[..3], expected.map(f32::to_bits), "{name}: {x}");
            assert_ne!(expected[0], x.mul_add(y, -1.));
        }
    }
}

#[test]
fn each_thread_finds_its_own_numbers() {
    let source = "layout(local_size_x = 4, local_size_y = 3, local_size_z = 2) in;
        layout(std430, binding = 0) buffer Out { uvec4 v[]; } o;
        void main() {
            uint i = gl_GlobalInvocationID.x + gl_NumWorkGroups.x * gl_WorkGroupSize.x
                * (gl_GlobalInvocationID.y + gl_NumWorkGroups.y * gl_WorkGroupSize.y * gl_GlobalInvocationID.z);
            o.v[i] = uvec4(gl_LocalInvocationID.x + 100u * gl_LocalInvocationID.y + 10000u * gl_LocalInvocationID.z,
                gl_LocalInvocationIndex, gl_WorkGroupID.x + 100u * gl_WorkGroupID.y, uint(o.v.length()));
        }";
    let scene = Scene {
        groups: [3, 2, 1],
        buffers: vec![vec![7; 4 * 4 * 3 * 2 * 6]],
        ..Default::default()
    };
    let out = &dispatched(source, &scene)[0];
    for (i, found) in (0..).zip(out.chunks(4)) {
        let [x, y, z] = [i % 12, i / 12 % 6, i / 72];
        let [lx, ly, lz] = [x % 4, y % 3, z];
        let expected = [
            lx + 100 * ly + 10000 * lz,
            lx + 4 * (ly + 3 * lz),
            x / 4 + 100 * (y / 3),
            144,
        ];
        assert_eq!(found, expected, "thread {i}");
    }
}

#[test]
fn the_largest_numbers_of_threads_are_divided_right() {
    let source = "layout(local_size_x = 16, local_size_y = 8) in;
        layout(std430, binding = 0) buffer Out { uint v[][8]; };
        void main() {
            uint x = gl_GlobalInvocationID.x, y = gl_GlobalInvocationID.y;
            uint me = (gl_WorkGroupID.x - 65530u) * 128u + gl_LocalInvocationIndex;
            v[me] = uint[8](x % 640u, x / 640u, (y + 473u) % 480u, y / 7u,
                (x + 611u) % 3u, x / 1000003u, x % 4095u, (x ^ y) % 1000u);
        }";
    let scene = Scene {
        groups: [5, 1, 1],
        first: [65530, 65534, 0],
        buffers: vec![vec![7; 8 * 128 * 5]],
        ..Default::default()
    };
    let out = &dispatched(source, &scene)[0];
    for (i, found) in (0..).zip(out.chunks(8)) {
        let (x, y) = (16 * (65530 + i / 128) + i % 16, 8 * 65534 + i / 16 % 8);
        let expected = [
            x % 640,
            x / 640,
            (y + 473) % 480,
            y / 7,
            (x + 611) % 3,
            x / 1000003,
            x % 4095,
            (x ^ y) % 1000,
        ];
        assert_eq!(found, expected, "x {x}, y {y}");
    }
    // The bounds save the second step.
    let shader = format!("{START}{source}");
    let shader = compile_general_shader(Stage::Compute, &shader).unwrap();
    let shader = opt::optimize(&shader).unwrap();
    let back = |n: &&Expr| matches!(n, Expr::FloatToInt { .. });
    assert_eq!(shader.nodes.iter().filter(back).count(), 8);
}

#[test]
fn subscripts_that_always_fit_are_not_limited() {
    for (index, count, limited) in [
        ("gl_LocalInvocationIndex", 64, false),
        ("gl_LocalInvocationIndex", 63, true),
        (
            "gl_LocalInvocationID.y * 8u + gl_LocalInvocationID.x",
            64,
            false,
        ),
        (
            "(gl_LocalInvocationID.y ^ 1u) * 8u + (gl_LocalInvocationID.x ^ 1u)",
            64,
            false,
        ),
        (
            "gl_LocalInvocationID.x << 3 | gl_LocalInvocationID.y",
            64,
            false,
        ),
        ("gl_LocalInvocationID.x << 4", 64, true),
        ("gl_LocalInvocationID.x + gl_LocalInvocationID.z", 8, false),
        ("gl_LocalInvocationID.x + 1u", 8, true),
        ("gl_LocalInvocationID.x - 1u", 64, true),
        ("gl_GlobalInvocationID.x % 64u", 64, false),
        ("gl_GlobalInvocationID.x % 60u", 60, false),
        ("gl_GlobalInvocationID.x", 8192, true),
        ("gl_NumWorkGroups.x", 64, true),
    ] {
        let source = format!(
            "{START}layout(local_size_x = 8, local_size_y = 8) in;
            shared uint v[{count}];
            void main() {{ v[{index}] = 1u; }}"
        );
        let shader = compile_general_shader(Stage::Compute, &source).unwrap();
        let limit = |n: &Expr| matches!(n, Expr::ClampIndex { .. });
        assert_eq!(
            shader.nodes.iter().any(limit),
            limited,
            "{index} of {count}"
        );
    }
}

#[test]
fn a_load_finds_what_the_last_store_left() {
    let source = "layout(local_size_x = 1) in;
        layout(std430, binding = 0) buffer Data { int a[8]; };
        layout(std430, binding = 1) buffer More { int b[]; };
        void main() {
            int first = a[0], second = a[1];
            a[0] = second;
            a[1] = first;
            int third = a[0] + a[1];
            b[1] = third;
            a[2] = b[1] * 2;
            b[0] = first - second;
            a[3] += a[2];
            a[4]++;
            a[5] = a[4]--;
            ivec2 pair = ivec2(a[6], a[7]);
            a[6] = pair.y; a[7] = pair.x;
        }";
    let scene = Scene {
        groups: [1; 3],
        buffers: vec![vec![5, 3, 0, 9, 20, 0, 11, 12], vec![0; 2]],
        ..Default::default()
    };
    let found = dispatched(source, &scene);
    assert_eq!(found[0], [3, 5, 16, 25, 20, 21, 12, 11]);
    assert_eq!(found[1], [2, 8]);
}

#[test]
fn structures_and_matrices_have_their_places() {
    let source = "layout(local_size_x = 2) in;
        struct Body { vec3 at; float mass; mat3 turn; vec2 rest[2]; bool here; };
        layout(std430, binding = 0) readonly buffer From { uint count; Body from[]; };
        layout(std430, binding = 1) writeonly buffer To { Body to[]; };
        layout(std140, binding = 2) buffer Old { float list[3]; layout(row_major) mat2x3 m; } old;
        uniform float scale;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            Body b = from[i];
            b.at *= scale;
            b.turn[1] = b.turn[0] + b.turn[2];
            b.rest[1] = b.rest[0].yx;
            b.here = !b.here;
            to[i] = b;
            to[i].turn[2][1] = float(count);
            if (i == 1u) {
                old.list[2] = old.m[1].z;
                old.m[0] = vec3(1.0, 2.0, 3.0);
            }
        }";
    // 4 + 12 + 4 words, and 1 with 3 to fill it.
    let body = |k: u32| (0..24).map(move |i| (k * 100 + i) as f32);
    let mut from = floats(body(0).chain(body(1)));
    for k in 0..2 {
        from[24 * k + 20] = k as u32;
    }
    from.splice(0..0, [2, 0, 0, 0]);
    let scene = Scene {
        groups: [1; 3],
        buffers: vec![from, vec![0; 48], floats((0..24).map(|i| i as f32))],
        uniforms: vec![("scale", floats([0.5]))],
        ..Default::default()
    };
    let found = dispatched(source, &scene);
    for k in 0..2 {
        let v = |i: usize| (100 * k + i) as f32;
        let to = &found[1][24 * k..][..24];
        let mut expected = vec![v(0) / 2.0, v(1) / 2.0, v(2) / 2.0, v(3)];
        expected.extend([v(4), v(5), v(6), 0.0]);
        expected.extend([v(4) + v(12), v(5) + v(13), v(6) + v(14), 0.0]);
        expected.extend([v(12), 2.0, v(14), 0.0]);
        expected.extend([v(16), v(17), v(17), v(16)]);
        assert_eq!(to[..20], floats(expected));
        assert_eq!(to[20], 1 - k as u32);
    }
    // Each row of the matrix has a vector of its own behind the list.
    let mut old: Vec<f32> = (0..24).map(|i| i as f32).collect();
    old[8] = old[12 + 9];
    for (row, value) in [1.0, 2.0, 3.0].into_iter().enumerate() {
        old[12 + 4 * row] = value;
    }
    assert_eq!(found[2], floats(old));
}

#[test]
fn a_workgroup_adds_what_its_threads_have() {
    let source = "layout(local_size_x = 16) in;
        layout(std430, binding = 0) buffer In { uint v[]; };
        layout(std430, binding = 1) buffer Out { uint sums[]; };
        shared uint part[16];
        shared uint most, count;
        void main() {
            uint i = gl_LocalInvocationIndex;
            if (i == 0u) { most = 0u; count = 0u; }
            part[i] = v[gl_GlobalInvocationID.x];
            barrier();
            for (uint step = 8u; step > 0u; step >>= 1) {
                if (i < step) { part[i] += part[i + step]; }
                memoryBarrierShared();
                barrier();
            }
            atomicMax(most, v[gl_GlobalInvocationID.x]);
            atomicAdd(count, 1u);
            barrier();
            if (i == 0u) {
                sums[gl_WorkGroupID.x] = part[0];
                sums[gl_WorkGroupID.x + gl_NumWorkGroups.x] = most * 100u + count;
            }
        }";
    let v: Vec<u32> = (0..48).map(|i| i * 7 % 31).collect();
    let mut expected: Vec<u32> = v.chunks(16).map(|part| part.iter().sum()).collect();
    expected.extend(v.chunks(16).map(|p| p.iter().max().unwrap() * 100 + 16));
    let scene = Scene {
        groups: [3, 1, 1],
        buffers: vec![v, vec![0; 6]],
        ..Default::default()
    };
    assert_eq!(dispatched(source, &scene)[1], expected);
}

#[test]
fn atomic_functions_return_the_old_value() {
    let source = "layout(local_size_x = 1) in;
        layout(std430, binding = 0) buffer Data { uint u[8]; int s[4]; uint old[12]; };
        shared uint own; shared int less;
        void main() {
            old[0] = atomicAdd(u[0], 5u);
            old[1] = atomicMin(u[1], 5u);
            old[2] = atomicMax(u[2], 5u);
            old[3] = atomicAnd(u[3], 5u);
            old[4] = atomicOr(u[4], 5u);
            old[5] = atomicXor(u[5], 5u);
            old[6] = atomicExchange(u[6], 5u);
            old[7] = atomicCompSwap(u[7], 80u, 5u) + atomicCompSwap(u[7], 80u, 6u);
            old[8] = uint(atomicMin(s[0], -5));
            old[9] = uint(atomicMax(s[1], -5));
            own = 3u; less = 9;
            old[10] = atomicAdd(own, 4u) * 10u + atomicCompSwap(own, 7u, 1u);
            atomicMin(less, -2);
            old[11] = uint(atomicExchange(less, 1)) + own;
        }";
    let mut data: Vec<u32> = (1..=8).map(|i| 10 * i).collect();
    data.extend([3, -9, 0, 0].map(|v: i32| v as u32));
    data.extend([0; 12]);
    let scene = Scene {
        groups: [1; 3],
        buffers: vec![data],
        ..Default::default()
    };
    let found = &dispatched(source, &scene)[0];
    assert_eq!(found[..8], [15, 5, 30, 40 & 5, 50 | 5, 60 ^ 5, 5, 5]);
    assert_eq!(found[8..10], [-5, -5].map(|v: i32| v as u32));
    let old = [
        10,
        20,
        30,
        40,
        50,
        60,
        70,
        85,
        3,
        -9i32 as u32,
        37,
        u32::MAX,
    ];
    assert_eq!(found[12..], old);
}

#[test]
fn accesses_outside_of_a_buffer_stay_inside() {
    // The interpreters refuse any other address.
    let source = "layout(local_size_x = 1) in;
        layout(std430, binding = 0) buffer Data { vec4 v[]; };
        layout(std430, binding = 1) buffer Few { uint few[4]; uint rest[]; };
        shared uint own[5];
        uniform int at;
        void main() {
            v[at] = vec4(1.0);
            few[uint(at) + 1u] = uint(v[at + 100].x);
            own[at] = 3u;
            rest[-at] = own[at] + uint(rest.length()) + uint(v.length());
        }";
    for at in [-1, 0, 2, 3, 1 << 28, i32::MAX, i32::MIN] {
        let scene = Scene {
            groups: [1; 3],
            buffers: vec![vec![0; 13], vec![0; 6]],
            uniforms: vec![("at", vec![at as u32])],
            ..Default::default()
        };
        dispatched(source, &scene);
    }
}

/// Statements of a random shader. Each thread has eight words for itself in a
/// buffer and eight in the memory of the workgroup.
enum Act {
    Set(usize, Sum),
    Store(Memory, Sum, Sum),
    Add(Memory, Sum, Sum),
    /// Two components of a vector with four of the words.
    Pair(Sum, Sum, Sum),
    Swap(usize, Memory, &'static str, Sum, Sum),
    If(Sum, Vec<Act>, Vec<Act>),
    /// With the number of the variable that counts.
    For(usize, Sum, Vec<Act>),
    Leave(Sum),
    Skip(Sum),
    Wait,
}

#[derive(Clone, Copy)]
enum Memory {
    Buffer,
    Shared,
}

enum Sum {
    Number(i32),
    Variable(usize),
    Counter(usize),
    Load(Memory, Box<Sum>),
    /// A component of a vector.
    Lane(Box<Sum>, usize),
    Join(char, Box<Sum>, Box<Sum>),
}

struct Maker<'a> {
    random: &'a mut programs::Random,
    counters: usize,
    /// Statements that may still come.
    left: usize,
}

impl Maker<'_> {
    fn memory(&mut self) -> Memory {
        [Memory::Buffer, Memory::Buffer, Memory::Shared][self.random.below(3)]
    }

    fn sum(&mut self, depth: usize) -> Sum {
        let part = |m: &mut Self| Box::new(m.sum(depth + 1));
        match self.random.below(if depth > 2 { 3 } else { 9 }) {
            0 => Sum::Number(self.random.below(13) as i32 - 5),
            1 if self.counters > 0 => Sum::Counter(self.random.below(self.counters)),
            1 | 2 => Sum::Variable(self.random.below(4)),
            3 | 4 => {
                let memory = self.memory();
                Sum::Load(memory, part(self))
            }
            5 => {
                let at = part(self);
                Sum::Lane(at, self.random.below(4))
            }
            _ => {
                let op = ['+', '-', '*', '&', '^', '|'][self.random.below(6)];
                let left = part(self);
                Sum::Join(op, left, part(self))
            }
        }
    }

    fn block(&mut self, depth: usize, in_loop: bool) -> Vec<Act> {
        let count = 1 + self.random.below(4);
        (0..count).map(|_| self.act(depth, in_loop)).collect()
    }

    fn act(&mut self, depth: usize, in_loop: bool) -> Act {
        self.left = self.left.saturating_sub(1);
        let deep = depth > 2 || self.left == 0;
        match self.random.below(if deep { 9 } else { 14 }) {
            0 | 1 => Act::Set(self.random.below(4), self.sum(0)),
            2 | 3 => Act::Store(self.memory(), self.sum(1), self.sum(0)),
            4 => Act::Add(self.memory(), self.sum(1), self.sum(1)),
            5 => Act::Pair(self.sum(1), self.sum(1), self.sum(1)),
            6 => {
                let name = ["Add", "Min", "Xor", "Exchange", "CompSwap"][self.random.below(5)];
                let variable = self.random.below(4);
                Act::Swap(variable, self.memory(), name, self.sum(1), self.sum(1))
            }
            7 if in_loop => Act::Leave(self.sum(1)),
            8 if in_loop => Act::Skip(self.sum(1)),
            7 | 8 if depth == 0 => Act::Wait,
            7 | 8 => Act::Set(self.random.below(4), self.sum(0)),
            9..=11 => {
                let cond = self.sum(1);
                let yes = self.block(depth + 1, in_loop);
                let no = match self.random.below(2) {
                    0 => Vec::new(),
                    _ => self.block(depth + 1, in_loop),
                };
                Act::If(cond, yes, no)
            }
            _ => {
                let limit = self.sum(1);
                self.counters += 1;
                let body = self.block(depth + 1, true);
                self.counters -= 1;
                Act::For(self.counters, limit, body)
            }
        }
    }
}

impl Memory {
    fn name(self) -> &'static str {
        match self {
            Self::Buffer => "data",
            Self::Shared => "own",
        }
    }
}

impl Sum {
    fn source(&self) -> String {
        match self {
            Self::Number(n) => format!("({n})"),
            Self::Variable(k) => format!("i{k}"),
            Self::Counter(k) => format!("c{k}"),
            Self::Load(memory, at) => {
                format!("{}[base + ({} & 7)]", memory.name(), at.source())
            }
            Self::Lane(at, lane) => {
                let lane = ["x", "y", "z", "w"][*lane];
                format!("same.v[2 * me + ({} & 1)].{lane}", at.source())
            }
            Self::Join(op, a, b) => format!("({} {op} {})", a.source(), b.source()),
        }
    }
}

/// How a block ends.
#[derive(PartialEq)]
enum End {
    Whole,
    Left,
    Skipped,
}

/// One thread as its syntax tree says.
struct State {
    variables: [i32; 4],
    counters: [i32; 4],
    data: [i32; 8],
    own: [i32; 8],
}

impl State {
    fn memory(&mut self, memory: Memory, at: i32) -> &mut i32 {
        let words = match memory {
            Memory::Buffer => &mut self.data,
            Memory::Shared => &mut self.own,
        };
        &mut words[at as usize & 7]
    }

    fn sum(&mut self, sum: &Sum) -> i32 {
        match sum {
            Sum::Number(n) => *n,
            Sum::Variable(k) => self.variables[*k],
            Sum::Counter(k) => self.counters[*k],
            Sum::Load(memory, at) => {
                let at = self.sum(at);
                *self.memory(*memory, at)
            }
            Sum::Lane(at, lane) => self.data[4 * (self.sum(at) & 1) as usize + lane],
            Sum::Join(op, a, b) => {
                let (a, b) = (self.sum(a), self.sum(b));
                match op {
                    '+' => a.wrapping_add(b),
                    '-' => a.wrapping_sub(b),
                    '*' => a.wrapping_mul(b),
                    '&' => a & b,
                    '^' => a ^ b,
                    _ => a | b,
                }
            }
        }
    }

    fn block(&mut self, acts: &[Act]) -> End {
        for act in acts {
            match act {
                Act::Set(k, sum) => self.variables[*k] = self.sum(sum),
                Act::Store(memory, at, sum) => {
                    let at = self.sum(at);
                    let value = self.sum(sum);
                    *self.memory(*memory, at) = value;
                }
                Act::Add(memory, at, sum) => {
                    let at = self.sum(at);
                    let value = self.sum(sum);
                    let word = self.memory(*memory, at);
                    *word = word.wrapping_add(value);
                }
                Act::Pair(at, x, w) => {
                    let at = 4 * (self.sum(at) & 1) as usize;
                    let (x, w) = (self.sum(x), self.sum(w));
                    (self.data[at], self.data[at + 3]) = (x, w);
                }
                Act::Swap(k, memory, name, at, sum) => {
                    let at = self.sum(at);
                    let value = self.sum(sum);
                    let word = self.memory(*memory, at);
                    let old = *word;
                    *word = match *name {
                        "Add" => old.wrapping_add(value),
                        "Min" => old.min(value),
                        "Xor" => old ^ value,
                        "CompSwap" if old != 3 => old,
                        _ => value,
                    };
                    self.variables[*k] = old;
                }
                Act::If(cond, yes, no) => {
                    let taken = if self.sum(cond) > 0 { yes } else { no };
                    let end = self.block(taken);
                    if end != End::Whole {
                        return end;
                    }
                }
                Act::For(k, limit, body) => {
                    let limit = self.sum(limit) & 3;
                    for i in 0..limit {
                        self.counters[*k] = i;
                        if self.block(body) == End::Left {
                            break;
                        }
                    }
                }
                Act::Leave(cond) if self.sum(cond) > 2 => return End::Left,
                Act::Skip(cond) if self.sum(cond) > 2 => return End::Skipped,
                Act::Leave(_) | Act::Skip(_) | Act::Wait => {}
            }
        }
        End::Whole
    }
}

fn write_block(out: &mut String, acts: &[Act], depth: usize) {
    let tab = "    ".repeat(depth);
    for act in acts {
        let line = match act {
            Act::Set(k, sum) => format!("i{k} = {};", sum.source()),
            Act::Store(memory, at, sum) => {
                let name = memory.name();
                format!("{name}[base + ({} & 7)] = {};", at.source(), sum.source())
            }
            Act::Add(memory, at, sum) => {
                let name = memory.name();
                format!("{name}[base + ({} & 7)] += {};", at.source(), sum.source())
            }
            Act::Pair(at, x, w) => {
                let [at, x, w] = [at, x, w].map(Sum::source);
                format!("same.v[2 * me + ({at} & 1)].xw = ivec2({x}, {w});")
            }
            Act::Swap(k, memory, name, at, sum) => {
                let (memory, at) = (memory.name(), at.source());
                let first = if *name == "CompSwap" { "3, " } else { "" };
                let sum = sum.source();
                format!("i{k} = atomic{name}({memory}[base + ({at} & 7)], {first}{sum});")
            }
            Act::If(cond, yes, no) => {
                writeln!(out, "{tab}if ({} > 0) {{", cond.source()).unwrap();
                write_block(out, yes, depth + 1);
                if !no.is_empty() {
                    writeln!(out, "{tab}}} else {{").unwrap();
                    write_block(out, no, depth + 1);
                }
                "}".to_owned()
            }
            Act::For(k, limit, body) => {
                let limit = limit.source();
                let head = format!("int l{k} = {limit} & 3, c{k} = 0; c{k} < l{k}; c{k}++");
                writeln!(out, "{tab}for ({head}) {{").unwrap();
                write_block(out, body, depth + 1);
                "}".to_owned()
            }
            Act::Leave(cond) => format!("if ({} > 2) {{ break; }}", cond.source()),
            Act::Skip(cond) => format!("if ({} > 2) {{ continue; }}", cond.source()),
            Act::Wait => "barrier();".to_owned(),
        };
        writeln!(out, "{tab}{line}").unwrap();
    }
}

#[test]
fn random_kernels_do_what_their_syntax_tree_says() {
    const THREADS: usize = 3;
    // G31_KERNELS asks for more.
    let number = |name| std::env::var(name).ok().and_then(|v| v.parse::<u64>().ok());
    let first = number("G31_KERNELS_FROM").unwrap_or(0);
    let count = number("G31_KERNELS").unwrap_or(200);
    let assembler = Assembler::new();
    let mut refused = Vec::new();
    for seed in first..first + count {
        let mut maker = Maker {
            random: &mut programs::Random(seed),
            counters: 0,
            left: 14,
        };
        let count = 3 + maker.random.below(5);
        let main: Vec<_> = (0..count).map(|_| maker.act(0, false)).collect();
        let mut source = format!(
            "{START}layout(local_size_x = {THREADS}) in;
layout(std430, binding = 0) buffer Data {{ int data[]; }};
layout(std430, binding = 0) buffer Same {{ ivec4 v[]; }} same;
shared int own[{}];
void main() {{
    int me = int(gl_LocalInvocationIndex), base = me * 8;
    int i0 = 1, i1 = me, i2 = 7, i3 = -2;
    for (int k = 0; k < 8; k++) {{ own[base + k] = k * me; }}
",
            8 * THREADS
        );
        write_block(&mut source, &main, 1);
        source.push_str("    data[base + 24] = i0 ^ i1; data[base + 25] = i2 + i3;\n");
        source.push_str(
            "    for (int k = 0; k < 4; k++) { data[base + 26 + k] = own[base + k]; }\n}\n",
        );

        let buffer: Vec<u32> = (0..48).map(|k| k * 5 % 17 - 4).map(|v| v as u32).collect();
        let mut expected = buffer.clone();
        for me in 0..THREADS {
            let mut state = State {
                variables: [1, me as i32, 7, -2],
                counters: [0; 4],
                data: std::array::from_fn(|k| buffer[8 * me + k] as i32),
                own: std::array::from_fn(|k| (k * me) as i32),
            };
            state.block(&main);
            let [a, b, c, d] = state.variables;
            for (k, word) in state.data.into_iter().enumerate() {
                expected[8 * me + k] = word as u32;
            }
            let rest = [a ^ b, c.wrapping_add(d)]
                .into_iter()
                .chain(state.own.into_iter().take(4));
            for (k, word) in rest.enumerate() {
                expected[24 + 8 * me + k] = word as u32;
            }
        }
        let scene = Scene {
            groups: [1; 3],
            buffers: vec![buffer],
            blocks: vec![0, 0],
            ..Default::default()
        };
        match dispatch(&source, &scene, &[0, 8, 12]) {
            Ok(found) => assert_eq!(found[0], expected, "seed {seed}\n{source}"),
            Err(e) => refused.push((seed, "", e)),
        }
        for options in FORMS {
            let Some(assembler) = &assembler else { break };
            let module = assembler.module("kernel.comp", &source, options);
            let option = options.first().copied().unwrap_or("-V");
            match dispatch_module(&module, &scene, &[0, 8, 12]) {
                Ok(found) => assert_eq!(found[0], expected, "seed {seed} {option}\n{source}"),
                Err(e) => refused.push((seed, option, e)),
            }
        }
    }
    eprintln!("{} of {count} kernels refused: {refused:?}", refused.len());
    assert!(refused.is_empty());
}

/// Bytes of a texel as the shader sees them, written out by hand.
fn texel_words(format: &str, texel: [f32; 4]) -> Vec<u32> {
    let unsigned = |most: f32| texel.map(|v| (v.clamp(0.0, 1.0) * most).round() as u32);
    let signed = |most: f32| texel.map(|v| (v.clamp(-1.0, 1.0) * most).round() as i32 as u32);
    let bytes =
        |v: [u32; 4]| vec![v[0] & 255 | (v[1] & 255) << 8 | (v[2] & 255) << 16 | v[3] << 24];
    match format {
        "rgba8" => bytes(unsigned(255.0)),
        "rgba8_snorm" => bytes(signed(127.0)),
        "r32f" => vec![texel[0].to_bits()],
        _ => texel.map(f32::to_bits).to_vec(),
    }
}

#[test]
fn images_have_their_texels_in_rows_and_layers() {
    for (format, words) in [
        ("rgba8", 1),
        ("rgba8_snorm", 1),
        ("r32f", 1),
        ("rgba32f", 4),
    ] {
        for (kind, layers) in [("2D", 1), ("2DArray", 3), ("3D", 3), ("Cube", 6)] {
            let place = if layers == 1 { "p.xy" } else { "p" };
            let source = format!(
                "layout(local_size_x = 5, local_size_y = 4, local_size_z = 3) in;
                layout({format}, binding = 3) readonly uniform highp image{kind} from;
                layout(binding = 1, {format}) uniform writeonly highp image{kind} to;
                void main() {{
                    ivec3 p = ivec3(gl_GlobalInvocationID);
                    imageStore(to, {place}, imageLoad(from, {place}) * 0.5 + vec4(0.25));
                }}"
            );
            let size = [4, 3, layers];
            let steps = [4 * words * 6, 4 * words * 6 * 5];
            let count = (steps[1] * layers / 4) as usize;
            let mut from = vec![0x5a5a_5a5a; count];
            let mut to = vec![0x3c3c_3c3c; count];
            let mut expected = to.clone();
            for z in 0..layers {
                for y in 0..3 {
                    for x in 0..4 {
                        let at = ((z * steps[1] + y * steps[0]) / 4 + x * words) as usize;
                        let v = |k: u32| ((x * 7 + y * 31 + z * 13 + k * 50) % 101) as f32 / 100.0;
                        let texel = [v(0), v(1), v(2), v(3)];
                        let stored = texel_words(format, texel);
                        // What comes back from memory.
                        let texel = match format {
                            "rgba8" => texel.map(|v| (v * 255.0).round() * (1.0 / 255.0)),
                            "rgba8_snorm" => texel.map(|v| (v * 127.0).round() * (1.0 / 127.0)),
                            _ => texel,
                        };
                        let result = texel_words(format, texel.map(|v| v * 0.5 + 0.25));
                        let range = at..at + words as usize;
                        from[range.clone()].copy_from_slice(&stored);
                        expected[range].copy_from_slice(&result);
                    }
                }
            }
            let picture = |buffer| Picture {
                buffer,
                size,
                steps,
            };
            // More threads than texels along each axis.
            let scene = Scene {
                groups: [1, 1, layers.div_ceil(3) + 1],
                buffers: vec![std::mem::take(&mut from), std::mem::take(&mut to)],
                images: vec![picture(0), picture(1)],
                ..Default::default()
            };
            let found = dispatched(&source, &scene);
            assert_eq!(found[1], expected, "{format} {kind}");
        }
    }
}

/// One row of texels in each of the buffers.
fn rows(buffers: Vec<Vec<u32>>, words: u32) -> Scene {
    let picture = |(buffer, texels): (usize, &Vec<u32>)| Picture {
        buffer,
        size: [texels.len() as u32 / words, 1, 1],
        steps: [4 * texels.len() as u32; 2],
    };
    Scene {
        groups: [1; 3],
        images: buffers.iter().enumerate().map(picture).collect(),
        buffers,
        ..Default::default()
    }
}

#[test]
fn images_can_hold_other_numbers() {
    let halves = |a: u32, b: u32| a & 0xffff | b << 16;
    let bytes = |v: [u32; 4]| v.iter().rev().fold(0, |word, v| word << 8 | v & 255);
    let minus = |v: i32| v as u32;
    for (format, vector, from, expected) in [
        // Each number is doubled, and becomes the nearest one that fits.
        (
            "rgba8i",
            "ivec4",
            vec![bytes([1, minus(-3), 100, minus(-100)])],
            vec![bytes([2, minus(-6), 127, minus(-128)])],
        ),
        (
            "rgba8ui",
            "uvec4",
            vec![bytes([1, 127, 128, 255])],
            vec![bytes([2, 254, 255, 255])],
        ),
        (
            "rgba16i",
            "ivec4",
            vec![halves(5, minus(-7)), halves(20000, minus(-20000))],
            vec![halves(10, minus(-14)), halves(32767, minus(-32768))],
        ),
        (
            "rgba16ui",
            "uvec4",
            vec![halves(5, 32767), halves(32768, 65535)],
            vec![halves(10, 65534), halves(65535, 65535)],
        ),
        (
            "rgba32i",
            "ivec4",
            vec![1, minus(-2), 1 << 29, minus(i32::MIN / 2)],
            vec![2, minus(-4), 1 << 30, minus(i32::MIN)],
        ),
        (
            "rgba32ui",
            "uvec4",
            vec![1, 2, 1 << 30, 7],
            vec![2, 4, 1 << 31, 14],
        ),
        (
            "rgba16f",
            "vec4",
            vec![halves(0x3c00, 0xc000), halves(0x7bff, 0x0001)],
            vec![halves(0x4000, 0xc400), halves(0x7c00, 0x0002)],
        ),
    ] {
        let kind = match &vector[..1] {
            "v" => "",
            kind => kind,
        };
        let source = format!(
            "layout(local_size_x = 1) in;
            layout({format}, binding = 0) readonly uniform highp {kind}image2D from;
            layout({format}, binding = 1) writeonly uniform highp {kind}image2D to;
            void main() {{
                {vector} v = imageLoad(from, ivec2(0));
                imageStore(to, ivec2(0), v + v);
            }}"
        );
        let words = from.len() as u32;
        let scene = rows(vec![from, vec![0; words as usize]], words);
        assert_eq!(dispatched(&source, &scene)[1], expected, "{format}");
    }
}

#[test]
fn an_image_has_nothing_beside_its_texels() {
    let source = "#extension GL_OES_shader_image_atomic : require
        layout(local_size_x = 8) in;
        layout(r32i, binding = 0) uniform highp iimage2D a;
        layout(r32f, binding = 1) uniform highp image2D b;
        layout(std430, binding = 2) buffer Out { ivec4 found[9]; };
        void main() {
            ivec2 p = ivec2(int(gl_LocalInvocationID.x) - 2, 0);
            int old = imageAtomicAdd(a, p, 100);
            old += imageAtomicMin(a, p, -5);
            float other = imageAtomicExchange(b, p, 9.0);
            if (p.x == 2) imageStore(a, p, ivec4(77));
            ivec4 all = imageLoad(a, ivec2(p.x, p.x - 1));
            found[gl_LocalInvocationID.x] = ivec4(old, int(other), all.xw);
            if (p.x == 0) found[8] = ivec4(imageSize(a), imageSize(b).x, 0);
        }";
    let mut scene = rows(
        vec![vec![1, 2, 3, 4], floats([5.0, 6.0, 7.0]), vec![0; 36]],
        1,
    );
    scene.blocks = vec![2];
    let found = dispatched(source, &scene);
    assert_eq!(found[0], [-5, -5, 77, -5].map(|v: i32| v as u32));
    assert_eq!(found[1], floats([9.0; 3]));
    let mut expected = vec![0i32; 36];
    for x in 0..8 {
        let p = x as i32 - 2;
        let (old, other) = match p {
            0..=2 => (2 * (p + 1) + 100, p + 5),
            3 => (108, 0),
            _ => (0, 0),
        };
        expected[4 * x..][..4].copy_from_slice(&[old, other, 0, 1]);
    }
    // Its row is the first one.
    expected[4 * 3 + 2] = -5;
    expected[32..].copy_from_slice(&[4, 1, 3, 0]);
    let found: Vec<i32> = found[2].iter().map(|&v| v as i32).collect();
    assert_eq!(found, expected);
}

#[test]
fn the_texels_of_a_buffer_are_in_one_row() {
    let source = "#extension GL_EXT_texture_buffer : require
        #extension GL_OES_shader_image_atomic : require
        precision highp imageBuffer; precision highp iimageBuffer;
        layout(local_size_x = 8) in;
        layout(r32i, binding = 0) uniform iimageBuffer a;
        layout(rgba32f, binding = 1) readonly uniform imageBuffer b;
        layout(rgba32f, binding = 2) writeonly uniform imageBuffer c;
        layout(std430, binding = 3) buffer Out { ivec4 found[9]; };
        void main() {
            int p = int(gl_LocalInvocationID.x) - 2;
            int old = imageAtomicAdd(a, p, 100);
            vec4 texel = imageLoad(b, p);
            imageStore(c, p + 1, texel + vec4(0.0, 1.0, 2.0, 3.0));
            found[gl_LocalInvocationID.x] = ivec4(old, ivec3(texel.xyw));
            if (p == 0) found[8] = ivec4(imageSize(a), imageSize(b), imageSize(c), 0);
        }";
    let all = floats([5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
    let mut scene = rows(vec![vec![1, 2, 3, 4], all, vec![9; 16], vec![0; 36]], 1);
    scene.blocks = vec![3];
    scene.images[1].size[0] = 2;
    scene.images[2].size[0] = 3;
    // Nothing looks at the other sizes.
    for image in &mut scene.images {
        image.size[1..].fill(0);
        image.steps.fill(0);
    }
    let found = dispatched(source, &scene);
    assert_eq!(found[0], [101, 102, 103, 104]);
    let near = floats([0.0, 1.0, 2.0, 3.0]);
    let moved = floats([5.0, 7.0, 9.0, 11.0, 9.0, 11.0, 13.0, 15.0]);
    assert_eq!(found[2], [near, moved, vec![9; 4]].concat());
    let mut expected = vec![0i32; 36];
    for (x, of) in expected.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let texel = match x {
            2 => [5, 6, 8],
            3 => [9, 10, 12],
            _ => [0; 3],
        };
        let old = if (2..6).contains(&x) { x as i32 - 1 } else { 0 };
        *of = [old, texel[0], texel[1], texel[2]];
    }
    expected[32..].copy_from_slice(&[4, 2, 3, 0]);
    let found: Vec<i32> = found[3].iter().map(|&v| v as i32).collect();
    assert_eq!(found, expected);

    for (version, extension, compiles) in [
        ("320 es", "", true),
        ("310 es", "", false),
        (
            "310 es",
            "#extension GL_OES_texture_buffer : enable\n",
            true,
        ),
    ] {
        let source = format!(
            "#version {version}\n{extension}layout(local_size_x = 1) in;
            layout(r32f) uniform highp imageBuffer i;
            void main() {{ imageStore(i, 0, vec4(1.0)); }}"
        );
        let shader = compile_general_shader(Stage::Compute, &source);
        assert_eq!(shader.is_ok(), compiles, "{source}");
    }
}

#[test]
fn elements_of_an_array_are_images_of_their_own() {
    let source = "#version 320 es
        layout(local_size_x = 1) in;
        layout(rgba8, binding = 2, location = 5) writeonly uniform highp image2D to[3];
        layout(r32ui) coherent restrict uniform highp uimage2DArray one, two;
        void main() {
            const int k = 1;
            imageStore(to[k + 1], ivec2(3), vec4(1.0));
            imageAtomicOr(two, ivec3(0), imageLoad(one, ivec3(1, 2, 3)).x);
            if (imageSize(to[0]).x == 0) imageStore(one, ivec3(0), uvec4(1u));
        }";
    let shader = compile_general_shader(Stage::Compute, source).unwrap();
    let program = emit::link_compute(&shader).unwrap();
    let images = &program.kernel().unwrap().images;
    let found: Vec<_> = images
        .iter()
        .map(|i| (i.name.as_str(), i.binding, i.location, i.read, i.changed))
        .collect();
    let expected = [
        ("to[0]", 2, Some(5), false, false),
        ("to[1]", 3, Some(6), false, false),
        ("to[2]", 4, Some(7), false, true),
        ("one", 0, None, true, true),
        ("two", 0, None, true, true),
    ];
    assert_eq!(found, expected);
    assert_eq!(images[3].shape, ImageShape::Array);
    assert_eq!(images[3].format, ImageFormat::parse("r32ui").unwrap());

    for (wrong, code) in [
        ("layout(rgba8) uniform highp image2D i;", ""),
        ("uniform readonly highp image2D i;", ""),
        ("layout(rgba8ui) readonly uniform highp image2D i;", ""),
        ("layout(rgba9) readonly uniform highp image2D i;", ""),
        (
            "layout(rgba8) writeonly uniform highp image2D i;",
            "imageLoad(i, ivec2(0));",
        ),
        (
            "layout(rgba8) readonly uniform highp image2D i;",
            "imageStore(i, ivec2(0), vec4(0.0));",
        ),
        (
            "layout(rgba8) writeonly uniform highp image2D i;",
            "imageStore(i, ivec2(0), ivec4(0));",
        ),
        (
            "layout(rgba8) writeonly uniform highp image2D i;",
            "imageStore(i, ivec3(0), vec4(0.0));",
        ),
        (
            "layout(r32f) uniform highp image2D i;",
            "imageAtomicAdd(i, ivec2(0), 1.0);",
        ),
        (
            "layout(r32ui) uniform highp uimage2D i[2];",
            "imageAtomicAdd(i[gl_LocalInvocationID.x], ivec2(0), 1u);",
        ),
        (
            "layout(r32ui) uniform highp uimage2D i[2];",
            "imageAtomicAdd(i[2], ivec2(0), 1u);",
        ),
    ] {
        let source = format!(
            "#version 320 es
            layout(local_size_x = 2) in; {wrong} void main() {{ {code} }}"
        );
        assert!(
            compile_general_shader(Stage::Compute, &source).is_err(),
            "{wrong} {code}"
        );
    }
}

#[test]
fn only_newer_shaders_change_texels_without_an_extension() {
    let source = "layout(local_size_x = 2) in;
        layout(r32ui) uniform highp uimage2D i;
        void main() { imageAtomicAdd(i, ivec2(0), 1u); }";
    let wants = "#extension GL_OES_shader_image_atomic";
    for (head, compiles) in [
        ("#version 310 es".to_owned(), false),
        ("#version 320 es".to_owned(), true),
        (format!("#version 310 es\n{wants} : enable"), true),
        (format!("#version 310 es\n{wants} : require"), true),
        (
            format!("#version 310 es\n{wants} : enable\n{wants} : disable"),
            false,
        ),
    ] {
        let source = format!("{head}\n{source}");
        let shader = compile_general_shader(Stage::Compute, &source);
        assert_eq!(shader.is_ok(), compiles, "{source}");
    }
}
