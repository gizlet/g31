use super::super::tests::{check_graphs, vertex};
use super::*;
use crate::triangle::decode;
use g31_compiler::glsl::{geometry, tessellation};

// Exercise linked control and evaluation code, both scans, GS atomic
// placement and the exact addresses of each launch. No render node.
fn pipeline(level: u32, patches: u32, tcs_atomic: bool, gs: Option<bool>) -> Tessellation {
    let atomic = |enabled| {
        if enabled {
            (
                "layout(std430,binding=0) buffer Counts { highp uint observed; };",
                "atomicAdd(observed,1u);",
            )
        } else {
            ("", "")
        }
    };
    let (block, tick) = atomic(tcs_atomic);
    let c = tessellation::control(&format!(
        "#version 320 es
        precision highp float;precision highp int;
        layout(vertices=3) out;{block}
        void main(){{
            {tick}
            gl_out[gl_InvocationID].gl_Position=gl_in[gl_InvocationID].gl_Position;
            if(gl_InvocationID==0){{
                gl_TessLevelInner[0]={level}.0;
                gl_TessLevelOuter[0]={level}.0;
                gl_TessLevelOuter[1]={level}.0;
                gl_TessLevelOuter[2]={level}.0;
            }}
        }}"
    ))
    .unwrap();
    let (varying, write) = if gs.is_some() {
        ("", "")
    } else {
        ("out vec4 tint;", "tint=vec4(gl_TessCoord,1.0);")
    };
    let e=tessellation::evaluation(&format!("#version 320 es
        precision highp float;precision highp int;
        layout(triangles,equal_spacing,ccw) in;{varying}
        void main(){{
            gl_Position=gl_in[0].gl_Position*gl_TessCoord.x+gl_in[1].gl_Position*gl_TessCoord.y+gl_in[2].gl_Position*gl_TessCoord.z;
            {write}
        }}")).unwrap();
    let shader = gs.map(|enabled| {
        let (block, tick) = atomic(enabled);
        geometry::compile(&format!(
            "#version 320 es
            precision highp float;precision highp int;
            layout(triangles,invocations=2)in;layout(points,max_vertices=2)out;
            {block} out vec4 tint;
            void main(){{
                {tick}
                gl_Position=gl_in[0].gl_Position;
                tint=vec4(float(gl_PrimitiveIDIn),float(gl_InvocationID),0.,1.);
                EmitVertex();
            }}"
        ))
        .unwrap()
    });
    Tessellation::new(&c, &e, shader.as_ref(), 3, patches).unwrap()
}

#[test]
fn tessellation_reuses_control_rows_and_keeps_two_scans_in_separate_arenas() {
    use Arena::*;
    let vs = vertex(&["gl_Position"]);
    let wrong = vertex(&["gl_Position", "gl_PointSize"]);
    for (level, patches, atomic, gs) in [
        (1, 1, false, None),
        (2, 5, true, None),
        (8, 3, false, None),
        (1, 1, true, Some(false)),
        (2, 4, false, Some(true)),
        (8, 4, false, Some(false)),
    ] {
        let p = pipeline(level, patches, atomic, gs);
        let n = 3 * patches as usize;
        let batch = Patches::new(&p, &vs, 1, n).unwrap();
        let shape = &batch.shape;
        let per = if gs.is_some() { patches.min(2) } else { 6 };
        let first = if gs.is_some() { 2 * per } else { 5 };
        let steps = p.stages(first, per).unwrap();
        batch.schedule(&steps, first, per).unwrap();
        check_graphs(shape, &steps);
        assert_eq!(shape.whole(Input).bytes, 48 * patches);
        assert_eq!(shape.whole(Control).bytes, 3 * 48 * patches);
        assert_eq!(
            steps[1].groups * steps[1].kernel.local(),
            patches * p.slots()
        );
        assert_eq!(
            steps[1].kernel.input_bytes(steps[1].groups).unwrap(),
            3 * 48 * patches
        );
        assert_eq!(steps[1].kernel.groups_per_record() > 1, level == 8);
        assert_eq!(
            steps.iter().filter(|s| s.kernel.uses_counter()).count(),
            usize::from(atomic || gs == Some(true))
        );
        assert_eq!(steps[0].kernel.uses_counter(), atomic);
        assert_eq!(
            shape.primitive_capacity,
            p.segments() * (p.capacity() / p.output_vertices())
        );
        assert!(Patches::new(&p, &vs, 1, n + 1).is_err());
        assert!(Patches::new(&p, &wrong, 1, n).is_err());
        assert!(batch.schedule(&steps, first + 1, per).is_err());
        assert!(batch.schedule(&steps, first, 0).is_err());
        assert!(batch.schedule(&steps, u32::MAX, per).is_err());
        assert!(
            batch
                .schedule(&steps[..steps.len() - 1], first, per)
                .is_err()
        );
        assert!(batch.schedule(&steps[1..], first, per).is_err());
        let mut seen_payloads = Vec::new();
        for (i, s) in steps.iter().enumerate() {
            if s.output.offset != 0 {
                seen_payloads.push(s.output.arena);
            }
            let bad = |edit: fn(&mut Stage<'_>)| {
                let mut altered = p.stages(first, per).unwrap();
                edit(&mut altered[i]);
                assert!(batch.schedule(&altered, first, per).is_err(), "stage {i}");
            };
            bad(|s| s.output.offset += 16);
            bad(|s| s.output.bytes -= 4);
            bad(|s| s.input.bytes -= 16);
            bad(|s| s.input.arena = s.output.arena);
            bad(|s| s.groups += 1);
            bad(|s| s.uniforms.push(1.));
        }
        if gs.is_some() {
            assert_eq!(seen_payloads, [Evaluated, Segments]);
            assert_eq!(
                shape.whole(Ranked).bytes,
                patches * p.slots() * (16 + 3 * 48)
            );
            assert_eq!(
                shape.whole(Evaluated).bytes,
                shape.whole(Ranked).bytes + patches * p.slots() * 16
            );
            assert_eq!(shape.whole(RankB).bytes != 0, patches * p.slots() > 2);
            assert_eq!(
                steps
                    .iter()
                    .find(|s| s.output.arena == Ranked)
                    .unwrap()
                    .uniforms,
                [(per * p.slots()) as f32]
            );
            assert!(batch.schedule(&steps, first, patches + 1).is_err());
        } else {
            assert_eq!(seen_payloads, [Segments]);
            assert_eq!(shape.whole(RankA).bytes, 0);
        }
        let mut alloc = p.arenas().collect::<Vec<_>>();
        alloc.push((Input, 48));
        assert!(shape.check_arenas(alloc.into_iter()).is_err());
        assert!(shape.check_arenas(p.arenas().skip(1)).is_err());
    }
}

// Interpret only the emitted instructions, using the exact subregions of
// the validated chain as operands. No production path maps these values.
fn interpret(p: &Tessellation, first: u32, per: u32, counter: &mut u32) -> [Vec<f32>; NAMES.len()] {
    let v = vertex(&["gl_Position"]);
    let stages = p.stages(first, per).unwrap();
    let batch = Patches::new(p, &v, 1, (p.input_vertices() * p.patches()) as usize).unwrap();
    batch.schedule(&stages, first, per).unwrap();
    let mut arena = batch
        .shape
        .sizes
        .map(|bytes| vec![f32::NAN; (bytes / 4) as usize]);
    for (patch, points) in arena[index(Arena::Input)]
        .as_chunks_mut::<12>()
        .0
        .iter_mut()
        .enumerate()
    {
        points.copy_from_slice(&[
            (first + patch as u32) as f32,
            0.,
            0.,
            1.,
            1.,
            0.,
            0.,
            1.,
            0.,
            1.,
            0.,
            1.,
        ]);
    }
    let words = |r: Region| (r.offset / 4) as usize..((r.offset + r.bytes) / 4) as usize;
    for s in stages {
        let input = &arena[index(s.input.arena)][words(s.input)];
        let result = if s.kernel.uses_counter() {
            decode::run_with_counter(s.kernel, input, &s.uniforms, counter)
        } else {
            decode::run(s.kernel, input, &s.uniforms)
        };
        arena[index(s.output.arena)][words(s.output)].copy_from_slice(&result);
    }
    arena
}

#[test]
fn split_patch_batches_preserve_ids_order_and_single_counter_increment() {
    use Arena::*;
    for gs in [None, Some(true)] {
        let p = pipeline(2, 6, gs.is_none(), gs);
        let first = if gs.is_none() { 1 } else { 4 };
        let per = if gs.is_none() { 4 } else { 2 };
        let collect = |p: &Tessellation, first: u32, count: &mut u32| {
            let arena = interpret(p, first, per, count);
            let words = arena[index(Indirect)][0].to_bits() as usize * 12;
            arena[index(Vertices)][..words].to_vec()
        };
        let mut a = 31;
        let mut b = 31;
        let all = collect(&p, first, &mut a);
        let mut parts = collect(&p.resized(2).unwrap(), first, &mut b);
        parts.extend(collect(&p.resized(4).unwrap(), first + 2, &mut b));
        assert_eq!(parts, all);
        assert_eq!(a, b);
        assert_eq!(a, 31 + if gs.is_none() { 6 * 3 } else { 6 * 6 * 2 });
        if gs.is_some() {
            assert!(p.stages(first + 1, per).is_err());
            assert!(p.resized(3).unwrap().stages(first, per).is_err());
        }
    }
}

#[test]
fn only_live_tessellated_primitives_run_gs_atomics_even_with_padding_and_empty_output() {
    use Arena::*;
    for (level, primitives) in [(0, 0), (1, 1), (2, 6), (8, 96)] {
        let p = pipeline(level, 2, false, Some(true));
        let mut counter = u32::MAX - 2;
        let arena = interpret(&p, 6, 1, &mut counter);
        let written = 2 * 2 * primitives;
        assert_eq!(counter, (u32::MAX - 2).wrapping_add(written));
        let draws = arena[index(Indirect)]
            .iter()
            .map(|f| f.to_bits())
            .collect::<Vec<_>>();
        assert_eq!(&draws[..7], &[written, 1, 0, 0, written, written, written]);
        let output = &arena[index(Vertices)];
        for (i, v) in output.as_chunks::<12>().0.iter().enumerate() {
            if i < written as usize {
                // Both invocations see the same ID and it restarts for
                // each instance, even after a nonzero first_patch.
                assert_eq!(v[4], (i as u32 / 2 % primitives) as f32);
                assert_eq!(v[5], (i % 2) as f32);
            } else {
                assert_eq!(v[..4], [2., 0., 0., 1.]);
            }
        }
        if level == 8 {
            assert!(p.slots() > primitives);
        }
    }
    // A discarded patch still ran all three control shader invocations.
    // The optional GS performs no increment after that discard.
    let empty = pipeline(0, 2, true, Some(false));
    let mut counter = 23;
    let arena = interpret(&empty, 4, 2, &mut counter);
    assert_eq!(counter, 29);
    assert_eq!(arena[index(Indirect)][0].to_bits(), 0);
}
