//! Pass the actual output words of the compiled ES compute producer
//! into the independent decoder of the v7 indirect geometry helper.
use super::super::load as word;
use g31_bifrost::{
    draw_indirect::{Addresses, Plan, Prepared, SCRATCH_BYTES, STATUS_OFFSET, STREAM_OFFSET, Span},
    triangle::{GEOMETRY_BYTES, TILER_JOB},
};

#[path = "../../../bifrost/tests/draw_indirect/decode.rs"]
mod decode;

const VERTICES: u64 = 0x0800_0004;
const ELEMENTS: u64 = 0x0900_0000;

// Model the guarded vec2 inside the fixture's 12-byte records. Any
// accidental load of the preceding guard fails the component check.
fn pixel(va: u64) -> u32 {
    let relative = va - VERTICES;
    let slot = (relative / 12) as u32;
    let field = relative % 12;
    assert!(matches!(field, 0 | 4));
    for (start, x, y) in [(1, 0, 0), (5, 0, 8), (9, 8, 0), (15, 8, 8), (18, 8, 0)] {
        if (start..start + 3).contains(&slot) {
            let coordinate = if field == 0 {
                x + 8 * u32::from(slot == start + 1)
            } else {
                y + 6 * u32::from(slot == start + 2)
            };
            return (coordinate as f32 / 8.0 - 1.0).to_bits();
        }
    }
    (-2f32).to_bits()
}

pub(super) fn replay(va: u64, words: &[u32], width: u32, active: bool, upper: bool) -> usize {
    let indexed = width != 0;
    let indices = [11u32, 12, 14, 15, 16, 17, 18, 19];
    let mut command = [0; 5];
    command[..words.len()].copy_from_slice(words);
    let a = Addresses {
        job: 0x0200_0000,
        code: 0x0300_0000,
        command: va,
        count: None,
        indices: indexed.then_some(Span {
            va: ELEMENTS,
            bytes: 8 * u64::from(width),
        }),
        vertices: Span {
            va: VERTICES,
            bytes: 24 * 12 - 4,
        },
        scratch: 0x1000_0000,
        geometry: 0x2000_0000,
    };
    let mut total = 0;
    let mut arena = vec![0; SCRATCH_BYTES as usize];
    for instance in 0..4 {
        for (first_lane, triangles) in [(0, 1022), (3066, 2)] {
            // The EGL wrapper flushed the previous clear. Both physical
            // slices therefore keep their two leading restore records.
            let p = Plan {
                width,
                triangles,
                first_lane,
                restore: 2,
                instance,
                max_instances: 4,
                max_vertices: 3072,
                stride: 12,
                attribute: 0,
                robust: false,
                first_instance: false,
                counted: false,
                draw_index: 0,
                draw_slots: [None; 3],
            };
            let image = p.prepare(a).unwrap();
            let helper = decode::Program::decode(&image);
            image.initialize(&mut arena).unwrap();
            for lane in 0..triangles {
                let enabled = active
                    && lane == 0
                    && first_lane == 0
                    && instance < if indexed { 3 } else { 2 };
                let trace = helper.run(p, a, lane, command, |i| indices[i as usize]);
                let status = STATUS_OFFSET + 4 * u64::from(lane);
                let observed = trace.get(a.scratch + status);
                assert_eq!(observed, u32::from(!enabled));
                arena[status as usize..][..4].copy_from_slice(&observed.to_le_bytes());
                let at = lane + p.restore;
                let vs = a.geometry + u64::from(at) * GEOMETRY_BYTES as u64;
                assert_eq!(
                    trace.get(vs + 16),
                    ((2 * at + 1) << 16) | if enabled { 11 } else { 3 }
                );
                assert_eq!(
                    trace.get(vs + TILER_JOB as u64 + 16),
                    ((2 * at + 2) << 16) | if enabled { 15 } else { 3 }
                );
                assert_eq!(trace.writes.len(), 9);
                if !enabled {
                    assert!(trace.vertices.is_empty() && trace.indices.is_empty());
                    assert_eq!(trace.redirected, if indexed { 9 } else { 6 });
                    continue;
                }
                total += 1;
                if indexed {
                    assert_eq!(
                        trace.indices,
                        [2, 3, 4].map(|i| ELEMENTS + i * u64::from(width))
                    );
                } else {
                    assert!(trace.indices.is_empty());
                }
                let first = match (indexed, upper) {
                    (false, false) => 1,
                    (false, true) => 5,
                    (true, false) => 9,
                    (true, true) => 15,
                };
                let start = VERTICES + 12 * first;
                let expected = [0, 4, 12, 16, 24, 28].map(|i| start + i);
                assert_eq!(trace.vertices, expected);
                for (i, addr) in expected.into_iter().enumerate() {
                    assert_eq!(
                        trace.get(a.scratch + STREAM_OFFSET + 4 * i as u64),
                        pixel(addr)
                    );
                }
            }
            let mut job = *image.job();
            job[0] = 1;
            image.completed(&job, &arena).unwrap();
        }
    }
    total
}
