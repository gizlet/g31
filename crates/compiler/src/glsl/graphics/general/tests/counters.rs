//! Atomic counters.
use super::{
    kernels::{Scene, dispatched},
    *,
};

const HEAD: &str = "layout(local_size_x = 4) in;
layout(std430, binding = 0) buffer Out { uint v[]; };
";

/// Two binding points for counters, 1 and 3, and one buffer for results.
fn scene() -> Scene {
    Scene {
        groups: [2, 1, 1],
        buffers: vec![vec![0; 32], (100..108).collect(), (200..208).collect()],
        counters: vec![usize::MAX, 1, usize::MAX, 2],
        ..Default::default()
    }
}

#[test]
fn counters_give_each_thread_a_number_of_its_own() {
    let source = "layout(binding = 1) uniform atomic_uint up;
        layout(binding = 1) uniform atomic_uint down, kept;
        layout(binding = 3, offset = 12) uniform atomic_uint other;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            // The numbers from 100 on, and those below 101.
            v[atomicCounterIncrement(up) - 100u]++;
            v[8u + 100u - atomicCounterDecrement(down)]++;
            v[16u + i] = atomicCounter(kept) + atomicCounter(other);
            barrier();
            if (i == 7u) atomicCounterIncrement(other);
        }";
    let found = dispatched(&format!("{HEAD}{source}"), &scene());
    assert_eq!(found[0][..16], [1; 16]);
    assert_eq!(found[0][16..24], [102 + 203; 8]);
    assert_eq!(found[1], [108, 93, 102, 103, 104, 105, 106, 107]);
    assert_eq!(found[2], [200, 201, 202, 204, 204, 205, 206, 207]);
}

#[test]
fn arrays_of_counters_take_any_subscript() {
    let source = "layout(binding = 1, offset = 4) uniform atomic_uint;
        layout(binding = 1) uniform atomic_uint list[4];
        layout(binding = 1) uniform atomic_uint after;
        uint next(atomic_uint counter) { return atomicCounterIncrement(counter); }
        uint third(atomic_uint all[4], uint k) { return atomicCounter(all[2]) + atomicCounter(all[k]); }
        void main() {
            uint i = gl_GlobalInvocationID.x;
            v[i] = atomicCounterIncrement(list[i]);
            barrier();
            v[4u + i] = next(list[3u - i]);
            barrier();
            if (i == 0u) {
                v[8] = atomicCounter(after) + atomicCounter(list[1 + 1]);
                v[9] = third(list, i + 1u);
            }
        }";
    let scene = Scene {
        groups: [1; 3],
        ..scene()
    };
    let found = dispatched(&format!("{HEAD}{source}"), &scene);
    assert_eq!(found[0][..8], [101, 102, 103, 104, 105, 104, 103, 102]);
    assert_eq!(found[0][8..10], [105 + 105, 105 + 104]);
    assert_eq!(found[1], [100, 103, 104, 105, 106, 105, 106, 107]);
}

#[test]
fn arrays_can_have_arrays_of_counters() {
    let source = "layout(binding = 1, offset = 8) uniform atomic_uint list[2][3];
        uint sum(atomic_uint all[2][3], uint i, uint k) { return atomicCounter(all[1][k]) + atomicCounter(all[i][2]); }
        void main() {
            uint i = gl_GlobalInvocationID.x;
            v[i] = atomicCounterIncrement(list[i / 3u][i % 3u]);
            barrier();
            v[4u + i] = atomicCounter(list[1][i % 3u]);
            v[8u + i] = sum(list, i & 1u, 1u);
        }";
    let scene = Scene {
        groups: [1; 3],
        ..scene()
    };
    let found = dispatched(&format!("{HEAD}{source}"), &scene);
    assert_eq!(found[0][..8], [102, 103, 104, 105, 106, 106, 107, 106]);
    assert_eq!(
        found[0][8..12],
        [106 + 105, 106 + 107, 106 + 105, 106 + 107]
    );
    assert_eq!(found[1], [100, 101, 103, 104, 105, 106, 106, 107]);
}

fn compiled(declarations: &str, body: &str) -> Result<Program> {
    let source = format!("#version 310 es\n{HEAD}{declarations} void main() {{ {body} }}");
    link_compute(&compile_general_shader(Stage::Compute, &source)?)
}

#[test]
fn a_program_says_where_its_counters_are() {
    let program = compiled(
        "layout(binding = 6, offset = 8) uniform atomic_uint a, b[3];
        layout(binding = 6, offset = 0) uniform atomic_uint;
        layout(binding = 6) uniform atomic_uint first, unused;
        layout(offset = 100, binding = 2) uniform highp atomic_uint far;
        layout(binding = 4) uniform atomic_uint nothing[2];
        layout(binding = 5) uniform atomic_uint deep[2][3];",
        "v[0] = atomicCounter(a) + atomicCounterIncrement(b[1]) + atomicCounter(first)
            + atomicCounter(far) + atomicCounter(deep[1][1]);",
    );
    let program = program.unwrap();
    let kernel = program.kernel().unwrap();
    let counter = |name: &str, offset, array| Counter {
        name: name.to_owned(),
        offset,
        array,
    };
    let expected = [
        CounterBuffer {
            binding: 2,
            size: 104,
            changed: false,
            counters: vec![counter("far", 100, None)],
        },
        CounterBuffer {
            binding: 5,
            size: 24,
            changed: false,
            counters: vec![
                counter("deep[0]", 0, Some(3)),
                counter("deep[1]", 12, Some(3)),
            ],
        },
        CounterBuffer {
            binding: 6,
            size: 24,
            changed: true,
            counters: vec![
                counter("a", 8, None),
                counter("b", 12, Some(3)),
                counter("first", 0, None),
            ],
        },
    ];
    assert_eq!(kernel.counters, expected);
    assert_eq!(kernel.buffers.len(), 1);
    let numbers = kernel.driver.iter().filter_map(|(_, word)| match word {
        DriverWord::Address(k) => Some(*k),
        _ => None,
    });
    let mut numbers: Vec<_> = numbers.collect();
    numbers.sort_unstable();
    assert_eq!(numbers, [0, 1, 2, 3]);
}

#[test]
fn counters_have_their_own_rules() {
    let good = "layout(binding = 1) uniform atomic_uint c;";
    assert!(compiled(good, "v[0] = atomicCounter(c);").is_ok());
    for (declarations, body) in [
        ("uniform atomic_uint c;", ""),
        ("layout(offset = 4) uniform atomic_uint c;", ""),
        ("layout(binding = 8) uniform atomic_uint c;", ""),
        (
            "layout(binding = 10000, offset = 4) uniform atomic_uint;",
            "",
        ),
        ("layout(binding = 0, offset = 1) uniform atomic_uint;", ""),
        ("layout(binding = 0, offset = 2) uniform atomic_uint c;", ""),
        (
            "layout(binding = 0, offset = 16384) uniform atomic_uint c;",
            "",
        ),
        ("layout(binding = 0) uniform mediump atomic_uint c;", ""),
        ("layout(binding = 0) lowp uniform atomic_uint c;", ""),
        ("layout(binding = 0) uniform atomic_uint c[];", ""),
        ("layout(binding = 0) uniform atomic_uint c[2000];", ""),
        (
            "layout(binding = 0) uniform atomic_uint a[2];
            layout(binding = 0, offset = 4) uniform atomic_uint b;",
            "",
        ),
        ("layout(binding = 0, offset = 4) uniform vec4 c;", ""),
        ("struct { int a; atomic_uint c; } s;", ""),
        ("atomic_uint c;", ""),
        ("", "atomic_uint c;"),
        (good, "c = 1;"),
        (good, "c = 1u;"),
        (good, "v[0] = c;"),
        (good, "v[0] = uint(c);"),
        (good, "v[0] = atomicAdd(c, 1u);"),
        (good, "uint k = 1u; atomicCounterIncrement(k);"),
        (good, "atomicCounterIncrement(c[0]);"),
    ] {
        assert!(
            compiled(declarations, body).is_err(),
            "{declarations} {body}"
        );
    }
    // They need no other rules in other stages, which have none.
    let source = "#version 310 es
        layout(binding = 0) uniform atomic_uint c; void main() {}";
    assert!(compile_general_shader(Stage::Fragment, source).is_err());
}
