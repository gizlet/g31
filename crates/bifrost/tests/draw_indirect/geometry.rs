//! Start from fully linked v7 draw records. Only the two header type
//! fields and the shader's live draw parameters may change after launch.
use super::*;
use g31_bifrost::triangle::{self, SampleMode, Stages, StoreOrder, Triangle};
type Record = [u8; GEOMETRY_BYTES];

fn chain(p: Plan, a: Addresses) -> Vec<Record> {
    let mut records = vec![];
    for slot in 0..p.restore + p.triangles {
        let triangle = Triangle {
            points: [[0.; 2]; 3],
            size: [64, 64],
            stride: 256,
            color: [255, 128, 51, 255],
            clear: [9, 19, 27, 255].into(),
        };
        let mode = if p.restore == 8 {
            SampleMode::Layered4
        } else {
            SampleMode::Single
        };
        let addresses = triangle::Addresses {
            geometry: a.geometry + u64::from(slot) * GEOMETRY_BYTES as u64,
            fragment: 0x0900_0000,
            code: 0x0a00_0000,
            heap: 0x0c00_0000,
            target: 0x0f00_0000,
        };
        let mut vs = [0x3f800000; 10];
        vs[6..].copy_from_slice(&[0xfe00_0006, 0xfe00_0007, 0xfe00_0008, 0xfe00_0009]);
        let application = slot >= p.restore;
        if application {
            for (i, s) in p.draw_slots.into_iter().enumerate() {
                if let Some(s) = s {
                    vs[s as usize] = if i == 2 { p.draw_index } else { 0 };
                }
            }
        }
        let mut rec = triangle
            .encode_linked_with_samples(
                addresses,
                0x809,
                Stages {
                    code: &[0; 256],
                    fragment_entry: 128,
                    vertex_push: &vs,
                    fragment_push: &[0; 4],
                    varying: false,
                },
                StoreOrder::Rgba,
                mode,
            )
            .unwrap()
            .geometry;
        if application {
            let ptr = a.scratch + STREAM_OFFSET + u64::from(slot - p.restore) * 24;
            rec[768..776].copy_from_slice(&((ptr & !63) | 1).to_le_bytes());
            let skip = (ptr & 63) as u32;
            write(&mut rec, 776, 8);
            write(&mut rec, 780, skip + 24);
            write(&mut rec, 832, (175 << 22) | (16 << 10) | (1 << 9));
            write(&mut rec, 836, skip);
        }
        records.push(rec);
    }
    triangle::chain_draws(a.geometry, &mut records).unwrap();
    records
}

fn replay(p: Plan, a: Addresses, initial: &[Record], cmd: [u32; 5]) {
    let prepared = p.prepare(a).unwrap();
    let mut records = initial.to_vec();
    prepared.arm(&mut records).unwrap();
    assert!(prepared.arm(&mut records).is_err());
    let decoder = Program::decode(&prepared);
    let mut scratch = vec![0; SCRATCH_BYTES as usize];
    prepared.initialize(&mut scratch).unwrap();
    let mut valid = true;
    let mut expect = initial.to_vec();
    for gid in 0..p.triangles {
        let slot = (gid + p.restore) as usize;
        let trace = decoder.run(p, a, gid, cmd, |i| i);
        let status = check(p, a, gid, cmd, |i| i, &trace);
        valid &= status < 2;
        for (at, value) in trace.writes {
            if at >= a.geometry {
                let offset = (at - a.geometry) as usize;
                assert_eq!(offset / GEOMETRY_BYTES, slot);
                write(&mut records[slot], offset % GEOMETRY_BYTES, value);
            } else {
                write(&mut scratch, (at - a.scratch) as usize, value);
            }
        }
        if status != 0 {
            for at in [16, TILER_JOB + 16] {
                expect[slot][at] = 3;
                assert_eq!(records[slot][at], 3);
            }
        }
        let fields = if p.width == 0 {
            [cmd[2], cmd[3]]
        } else {
            [cmd[3], cmd[4]]
        };
        for (i, v) in fields.into_iter().enumerate() {
            if let Some(slot_id) = p.draw_slots[i] {
                write(&mut expect[slot], VS_PUSH + 4 * usize::from(slot_id), v);
            }
        }
    }
    assert!(expect == records, "{}", p.width);
    let mut job = *prepared.job();
    job[0] = 1;
    assert_eq!(prepared.completed(&job, &scratch).is_ok(), valid);
}

#[test]
fn helper_arms_only_application_draws_without_replacing_their_occlusion_reports() {
    use g31_bifrost::occlusion::{Counter, validate};
    let counter = Counter::new(0x1100_0000, 0b1001).unwrap();
    for width in [0, 1, 2, 4] {
        for restore in [0, 2, 8] {
            let (mut p, a) = setup(width, 7);
            p.restore = restore;
            let mut linked = chain(p, a);
            for record in &mut linked[restore as usize..] {
                counter.apply(record).unwrap();
            }
            for cmd in [
                [0, 1, 0, 0, 0],
                [15, 0, 0, 0, 0],
                [4, 1, 0, 0, 0],
                [15, 1, 0, 0, 0],
            ] {
                // The interpreter compares all bytes after each invocation.
                // An inactive job becomes NULL and cannot count any samples.
                replay(p, a, &linked, cmd);
            }
            p.prepare(a).unwrap().arm(&mut linked).unwrap();
            for (i, record) in linked.iter().enumerate() {
                let application = i >= restore as usize;
                validate(record, application.then_some(counter)).unwrap();
                assert_eq!(record[TILER_JOB + 16], if application { 1 } else { 15 });
            }
        }
    }
}

#[test]
fn only_live_base_fields_are_overwritten_and_restore_slots_keep_their_original_chain() {
    for width in [0, 1, 2, 4] {
        for mask in 0..8 {
            let (mut p, a) = setup(width, mask);
            p.restore = [0, 2, 8][mask as usize % 3];
            let linked = chain(p, a);
            for count in [0, 1, 2, 3, 4, 5, 6, 7, 8, 14, 15, 16, 17, 18] {
                replay(p, a, &linked, [count, 1, 4, (-3i32) as u32, 0xf123_4567]);
            }
            replay(p, a, &linked, [15, 0, 1, 0, 7]);
        }
    }
}

#[test]
fn inactive_slots_cannot_draw_even_if_zero_input_vertices_are_transformed_to_cover_the_center() {
    // A synthetic VS adds a different per-vertex offset to each zero
    // position. Clearing positions alone would still cover (0,0).
    let xy = [[-0.5f32, -0.5], [0.75, -0.5], [0., 0.75]];
    assert!((0..3).all(|i| {
        let [x, y] = xy[i];
        let [u, v] = xy[(i + 1) % 3];
        x * v - y * u > 0.
    }));
    for width in [0, 1, 2, 4] {
        let (mut p, mut a) = setup(width, 7);
        a.vertices = Span { va: 0, bytes: 0 };
        for restore in [0, 2, 8] {
            p.restore = restore;
            p.triangles = 1024 - restore;
            p.max_vertices = p.triangles * 3;
            let before = chain(p, a);
            for n in [0, 5, p.max_vertices - 1, p.max_vertices + 2] {
                replay(p, a, &before, [n, 1, 0, 0, 0]);
            }
        }
    }
}

#[test]
fn validation_precedes_any_mutation_and_rejects_wrong_slots_or_relocations() {
    let (p, a) = setup(2, 7);
    let prepared = p.prepare(a).unwrap();
    let original = chain(p, a);
    let last = original.len() - 1;
    for offset in [
        0,
        4,
        8,
        16,
        17,
        18,
        20,
        24,
        112,
        120,
        128,
        136,
        TILER_JOB,
        TILER_JOB + 16,
        TILER_JOB + 20,
        TILER_JOB + 24,
        TILER_JOB + 72,
        768,
        776,
        780,
        832,
        836,
        VS_PUSH + 24,
        VS_PUSH + 28,
        VS_PUSH + 32,
    ] {
        let mut tampered = original.clone();
        tampered[last][offset] ^= 1;
        let previous = tampered.clone();
        assert!(prepared.arm(&mut tampered).is_err(), "{offset}");
        assert!(tampered == previous, "partial arming");
    }
    let mut truncated = original.clone();
    truncated.pop();
    assert!(prepared.arm(&mut truncated).is_err());
    let mut short = original.clone();
    write(&mut short[last], 496, 3 << 15);
    assert!(prepared.arm(&mut short).is_err());
}
