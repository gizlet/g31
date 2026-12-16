//! Exercise dynamically changing indirect command words on the actual v7
//! helper binaries. Only this independent test oracle reads command data.
use g31_bifrost::{
    draw_indirect::{Addresses, Plan, Prepared, SCRATCH_BYTES, STATUS_OFFSET, STREAM_OFFSET, Span},
    triangle::{GEOMETRY_BYTES, TILER_JOB, VS_PUSH},
};
#[path = "draw_indirect/bounds.rs"]
mod bounds;
#[path = "draw_indirect/byte.rs"]
mod byte;
#[path = "draw_indirect/count.rs"]
mod count;
#[path = "draw_indirect/decode.rs"]
mod decode;
#[path = "draw_indirect/geometry.rs"]
mod geometry;
use decode::{Program, Trace};

fn word(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
fn write(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}
fn pixel(va: u64) -> u32 {
    match va >> 2 & 7 {
        0 => 0x7fc14321,
        1 => 0x8000_0000,
        2 => 0xff80_0000,
        _ => (va as u32).wrapping_mul(0x639495b9),
    }
}

fn setup(width: u32, mask: u32) -> (Plan, Addresses) {
    let mut next = 6;
    let draw_slots = std::array::from_fn(|i| {
        if mask & (1 << i) == 0 {
            None
        } else {
            next += 1;
            Some(next - 1)
        }
    });
    (
        Plan {
            width,
            first_lane: 0,
            triangles: 5,
            restore: 2,
            instance: 0,
            max_instances: 4,
            max_vertices: 15,
            stride: 8,
            attribute: 0,
            robust: true,
            first_instance: true,
            counted: false,
            draw_index: 0xbeda_0005,
            draw_slots,
        },
        Addresses {
            job: 0x0200_0000,
            code: 0x0300_0000,
            command: 0x0400_0004,
            count: None,
            indices: (width != 0).then_some(Span {
                va: 0x0500_0000,
                bytes: 65535,
            }),
            scratch: 0x0600_0000,
            geometry: 0x0700_0000,
            vertices: Span {
                va: 0x0800_0000,
                bytes: 65536,
            },
        },
    )
}

// The CPU reference widens signed and unsigned values before any
// arithmetic. Do not reproduce the helper's rebasing and wrap tests.
fn check(
    p: Plan,
    a: Addresses,
    gid: u32,
    command: [u32; 5],
    index: impl Fn(u32) -> u32,
    tr: &Trace,
) -> u32 {
    let [count, instances, first, base_or_instance, fi] = command;
    let indexed = p.width != 0;
    let instance = if indexed { fi } else { base_or_instance };
    let base = if indexed { base_or_instance } else { first };
    let empty = count < 3 || instances == 0;
    let within = empty || count <= p.max_vertices + 2 && instances <= p.max_instances;
    let range = a
        .indices
        .is_none_or(|s| (u64::from(first) + u64::from(count)) * u64::from(p.width) <= s.bytes);
    let ok = within && range && (p.first_instance || instance == 0);
    let lane = p.first_lane + 3 * gid;
    let requested = ok && lane + 3 <= count && p.instance < instances;
    let mut bad = 0;
    let mut indices = Vec::new();
    let mut vertices = Vec::new();
    let mut writes = vec![];
    for i in 0..3u32 {
        let at = lane + i;
        let logical = if indexed && requested {
            let ordinal = first + at;
            indices.push(a.indices.unwrap().va + u64::from(ordinal) * u64::from(p.width));
            let raw = index(ordinal);
            i128::from(match p.width {
                1 => raw & 0xff,
                2 => raw & 0xffff,
                4 => raw,
                _ => unreachable!(),
            }) + i128::from(base_or_instance as i32)
        } else {
            i128::from(first) + i128::from(at)
        };
        let off = i128::from(p.attribute) + logical * i128::from(p.stride);
        let good = requested && off >= 0 && off + 8 <= i128::from(a.vertices.bytes);
        if requested && !good {
            bad += 1;
        }
        for field in [0, 4] {
            let pos = a.scratch + STREAM_OFFSET + u64::from(3 * gid + i) * 8 + field;
            let expected = if good {
                let va = a.vertices.va + off as u64 + field;
                vertices.push(va);
                pixel(va)
            } else {
                0
            };
            writes.push((pos, expected));
        }
    }
    assert_eq!(tr.indices, indices);
    assert_eq!(tr.vertices, vertices, "{command:?} {p:?} gid={gid}");
    let fault = u32::from(!ok) + if p.robust { 0 } else { bad };
    let enabled = requested && fault == 0;
    let slot = gid + p.restore;
    let vs = (1 + slot * 2) << 16 | if enabled { 11 } else { 3 };
    let tiler = (2 + slot * 2) << 16 | if enabled { 15 } else { 3 };
    let geo = a.geometry + u64::from(slot) * GEOMETRY_BYTES as u64;
    let status = 2 * fault + u32::from(!enabled);
    writes.extend([
        (a.scratch + STATUS_OFFSET + u64::from(gid) * 4, status),
        (geo + 16, vs),
        (geo + TILER_JOB as u64 + 16, tiler),
    ]);
    for (i, v) in [base, instance].into_iter().enumerate() {
        if let Some(slot) = p.draw_slots[i] {
            writes.push((geo + VS_PUSH as u64 + 4 * u64::from(slot), v));
        }
    }
    assert_eq!(writes.len(), tr.writes.len());
    for (va, expected) in writes {
        assert_eq!(tr.get(va), expected, "{command:?} {p:?} gid={gid} {va:#x}");
    }
    if !requested {
        assert!(tr.indices.is_empty() && tr.vertices.is_empty());
        assert_eq!(tr.redirected, if indexed { 9 } else { 6 });
    }
    status
}

fn sweep(rounds: u32) {
    let edge = [
        0,
        1,
        3,
        0x8000,
        65535,
        65536,
        0x01000001,
        0x7fff_ffff,
        0x8000_0000,
        0x8000_0001,
        u32::MAX - 1,
        u32::MAX,
    ];
    let mut seed = 1597u64;
    let mut random = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 32) as u32
    };
    for width in [0, 1, 2, 4] {
        for k in 0..rounds {
            let (mut p, mut a) = setup(width, k % 8);
            p.stride = [0, 4, 8, 12, 2048][k as usize % 5];
            p.attribute = [0, 4, 8, 12, 2044][(k / 5) as usize % 5];
            a.vertices.bytes = [0, 1, 4, 7, 8, 11, 12, 20, 32, 256, 2049, 4096, 0xefff_fff8]
                [(k / 3) as usize % 13];
            if let Some(s) = a.indices.as_mut() {
                if k % 11 == 0 {
                    s.va = 0x4000_0000;
                    s.bytes = 0xa000_0000 - 1;
                    a.vertices.bytes = a.vertices.bytes.min(2048);
                } else if k % 13 == 0 {
                    s.bytes = u64::from(k % 32);
                }
            }
            let elements = a.indices.map_or(0, |s| (s.bytes / u64::from(width)) as u32);
            p.first_lane = [0, 3, 6, 30, 3027, 3048, 3066][k as usize % 7];
            p.max_vertices = 3072;
            p.triangles = 7.min((p.max_vertices - p.first_lane) / 3);
            p.restore = [0, 2, 8][k as usize % 3];
            p.instance = (k / 7) % 4;
            p.robust = k % 3 != 0;
            p.first_instance = k % 17 != 0;
            let prepared = p.prepare(a).unwrap();
            let program = Program::decode(&prepared);
            let end = p.first_lane + 3 * p.triangles;
            for cmd in [
                [
                    p.first_lane + k % 24,
                    1 + k % 4,
                    k % 53,
                    edge[((k / 7) as usize + 3) % edge.len()],
                    k.wrapping_mul(12345),
                ],
                [
                    p.max_vertices + 2,
                    k % 6,
                    edge[(k as usize + 1) % edge.len()],
                    random(),
                    random(),
                ],
                [
                    edge[(k as usize + 4) % edge.len()],
                    if k % 3 == 0 { 0 } else { u32::MAX },
                    random(),
                    random(),
                    random(),
                ],
                [
                    end,
                    4,
                    if width == 0 {
                        k % 31
                    } else {
                        elements.saturating_sub(end)
                    },
                    0,
                    0,
                ],
                [p.max_vertices + 3, 1, 0, 0, 0],
            ] {
                let idx = |n: u32| edge[(n as usize + k as usize) % edge.len()];
                for lane in (0..p.triangles).rev() {
                    let trace = program.run(p, a, lane, cmd, idx);
                    check(p, a, lane, cmd, idx, &trace);
                }
            }
        }
    }
}

// Replay the exact seven-lane producer values used by the shared
// secondary in the Vulkan JM-15 workload, including both physical slices.
// Each enabled draw consumes the same three positions via a different
// address calculation and presents a different VS system-value pair.
#[test]
fn shared_secondary_reuses_positions_but_preserves_distinct_draw_values() {
    for width in [0, 2] {
        let (mut p, mut a) = setup(width, 7);
        p.max_vertices = 3072;
        p.stride = 12;
        p.attribute = 4;
        p.robust = false;
        p.draw_index = 0;
        a.command = 0x0400_0000 + 512;
        a.indices = (width == 2).then_some(Span {
            va: 0x0500_0000 + 268,
            bytes: 80,
        });
        a.vertices = Span {
            va: 0x0800_0000 + 264,
            bytes: 160,
        };
        for instance in 0..4 {
            p.instance = instance;
            for (skip, n) in [(0, 1022), (3066, 2)] {
                p.restore = if instance == 0 && skip == 0 { 0 } else { 2 };
                p.first_lane = skip;
                p.triangles = n;
                let prepared = p.prepare(a).unwrap();
                let program = Program::decode(&prepared);
                let mut arena = vec![0; SCRATCH_BYTES as usize];
                for cmd in [[4, 3, 2, 1, 0], [0; 5], [4, 3, 2, 1, 0]] {
                    prepared.initialize(&mut arena).unwrap();
                    for gid in 0..n {
                        let index = |i: u32| if (2..=5).contains(&i) { i - 1 } else { 65535 };
                        let trace = program.run(p, a, gid, cmd, index);
                        let value = check(p, a, gid, cmd, index, &trace);
                        let active = cmd[0] != 0 && instance < 3 && skip == 0 && gid == 0;
                        assert_eq!(value, u32::from(!active));
                        if active {
                            assert_eq!(
                                trace.vertices,
                                [28, 32, 40, 44, 52, 56].map(|x| a.vertices.va + x)
                            );
                            let base = a.geometry
                                + u64::from(p.restore) * GEOMETRY_BYTES as u64
                                + VS_PUSH as u64;
                            assert_eq!(
                                [trace.get(base + 24), trace.get(base + 28)],
                                if width == 0 { [2, 1] } else { [1, 0] }
                            );
                        }
                        write(&mut arena, STATUS_OFFSET as usize + 4 * gid as usize, value);
                    }
                    let mut job = *prepared.job();
                    job[0] = 1;
                    prepared.completed(&job, &arena).unwrap();
                }
            }
        }
    }
}

#[test]
fn dynamic_command_replays_cover_partial_fetches_zero_work_and_wrapping_addresses() {
    sweep(256);
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "run the release draw_indirect suite for the complete command sweep"
)]
fn every_batch_and_instance_boundary_uses_the_current_command() {
    sweep(10000);
}
