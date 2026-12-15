//! Drive every launch from the emitted job bytes. No count or prefix
//! computed by this test is ever given to a later stage.
#[path = "../../../bifrost/tests/polygon/decode.rs"]
mod decode;
use super::*;
use g31_bifrost::polygon::Builder;
use std::collections::BTreeMap;

fn producer(width: u32, maximum: u32, invocations: u32) -> Shader {
    // The list of emit counts is a vertex attribute. Lanes after lane
    // zero emit one fewer vertex per invocation (clamped at zero).
    let max_primitives = maximum.saturating_sub(width - 1).max(1);
    let b = Builder::new(16, HEADER + VERTEX * max_primitives * width, invocations).unwrap();
    let zero = b.literal(0.);
    let lane = b.local_x();
    let tag = b.add(b.uniform(0), b.group_x());
    let emits = b.max(b.sub(b.load(0), lane), zero);
    let complete = b.max(b.sub(emits, b.literal((width - 1) as f32)), zero);
    b.store4(0, [emits, complete, tag, lane]);
    for i in 0..width * max_primitives {
        let at = HEADER + i * VERTEX;
        b.store4(at, [tag, lane, b.literal(i as f32), b.literal(1.)]);
        b.store4(at + 16, [b.uniform(1), b.load(4), b.load(8), b.load(12)]);
        b.store4(at + 32, [b.literal(3.), b.group_x(), zero, zero]);
    }
    Shader {
        source: String::new(),
        version: 320,
        input_vertices: 1,
        output_vertices: width,
        max_vertices: maximum,
        max_primitives,
        invocations,
        varying: String::from("tint"),
        flat: false,
        writes_primitive_id: true,
        writes_point_size: true,
        counter: None,
        kernel: b.finish().unwrap(),
    }
}

fn compare(shader: &Shader, counts: &[u32]) {
    let p = Pipeline::new(shader, counts.len() as u32).unwrap();
    let mut memory: BTreeMap<_, _> = p
        .arenas()
        .map(|(arena, size)| (arena, vec![f32::NAN; (size / 4) as usize]))
        .collect();
    for (row, &n) in memory
        .get_mut(&Arena::Input)
        .unwrap()
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(counts)
    {
        row.copy_from_slice(&[n as f32, 0.25, -1., 0.75]);
    }
    let mut calls = 0;
    for s in p.stages(23, 31).unwrap() {
        calls += usize::from(std::ptr::eq(s.kernel, &shader.kernel));
        assert_ne!(s.input.arena, s.output.arena);
        assert_eq!(s.input.bytes, s.kernel.input_stride() * s.groups);
        assert_eq!(
            s.output.bytes,
            s.kernel.output_stride() * s.groups * s.kernel.local()
        );
        let start = (s.input.offset / 4) as usize;
        let input = &memory[&s.input.arena][start..start + (s.input.bytes / 4) as usize];
        assert!(
            input.iter().all(|v| v.is_finite()),
            "uninitialized region {:?}",
            s.input
        );
        let result = decode::run(s.kernel, input, &s.uniforms);
        let start = (s.output.offset / 4) as usize;
        memory.get_mut(&s.output.arena).unwrap()[start..start + (s.output.bytes / 4) as usize]
            .copy_from_slice(&result);
    }
    assert_eq!(calls, 1);
    let mut emitted = 0;
    let mut list = Vec::new();
    let mut primitives = 0;
    let segments = &memory[&Arena::Segments];
    let stride = p.segment_stride() as usize / 4;
    let prefix = &segments[stride * p.segments() as usize..];
    let mut ordinal = 0usize;
    for (i, &n) in counts.iter().enumerate() {
        for lane in 0..shader.invocations {
            let vertices = n.saturating_sub(lane);
            let completed = vertices.saturating_sub(p.output_vertices() - 1);
            let source = [
                vertices as f32,
                completed as f32,
                (i + 23) as f32,
                lane as f32,
            ];
            assert_eq!(&segments[ordinal * stride..][..4], &source);
            emitted += vertices;
            primitives += completed;
            let inclusive = [
                emitted,
                primitives,
                primitives * p.output_vertices(),
                ordinal as u32 + 1,
            ];
            assert_eq!(&prefix[ordinal * 4..][..4], &inclusive.map(|v| v as f32));
            for j in 0..completed * p.output_vertices() {
                list.extend([
                    (i + 23) as f32,
                    lane as f32,
                    j as f32,
                    1.,
                    31.,
                    0.25,
                    -1.,
                    0.75,
                    3.,
                    i as f32,
                    0.,
                    0.,
                ]);
            }
            ordinal += 1;
        }
    }
    let output = &memory[&Arena::Vertices];
    assert_eq!(
        list.len(),
        primitives as usize * p.output_vertices() as usize * 12
    );
    assert_eq!(list, output[..list.len()]);
    for unused in output[list.len()..].as_chunks::<12>().0 {
        assert_eq!(unused, &[2., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0.]);
    }
    let cmd = memory[&Arena::Indirect]
        .iter()
        .map(|x| x.to_bits())
        .collect::<Vec<_>>();
    let n = primitives * p.output_vertices();
    assert_eq!(cmd, [n, 1, 0, 0, emitted, primitives, n, p.segments()]);
}

#[test]
fn empty_incomplete_and_repeated_prefixes_across_invocations() {
    for width in 1..=3 {
        for lanes in [1, 3] {
            let s = producer(width, 6, lanes);
            for c in [
                &[0][..],
                &[1],
                &[6],
                &[0, 0],
                &[0, 0, 0, 0, 0],
                &[6, 0, 0, 4, 3, 0, 6, 1, 0],
            ] {
                compare(&s, c);
            }
        }
    }
}

#[test]
fn scans_non_power_of_two_grids_and_compacts_multi_vertex_lanes() {
    let mut seed = 0x5e6d1e7u32;
    for len in [16, 17, 63, 65, 129] {
        let counts = (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 28).min(6)
            })
            .collect::<Vec<_>>();
        compare(&producer(2, 6, 1), &counts);
    }
    compare(&producer(3, 26, 2), &[0, 26, 1, 18, 3]);
}

#[test]
fn admission_rejects_unrepresentable_ranges_before_allocating() {
    let s = producer(3, 6, 3);
    for n in [0, 21846, u32::MAX] {
        assert!(Pipeline::new(&s, n).is_err());
    }
    let p = Pipeline::new(&s, 21845).unwrap();
    assert_eq!(p.segments(), 65535);
    assert_eq!(p.stages(0, 21845).unwrap().len(), 20);
    assert!(p.stages(0, 0).is_err());
    assert!(p.stages(EXACT - p.primitives() + 1, 4).is_err());
    assert!(p.stages(0, EXACT + 1).is_err());
    assert!(Pipeline::new(&producer(3, 26, 1), 65535).is_err());
    let mut invalid = producer(1, 2, 2);
    invalid.max_primitives += 1;
    assert!(Pipeline::new(&invalid, 1).is_err());
}
