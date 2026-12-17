//! Exercise fresh and pooled command construction at the same GPU addresses.
//! The heap has a new VA on every pass, including on a cache hit.
use super::*;
use crate::triangle::batch::pool::acquire;

fn run(transient: bool, mixed: bool) -> Vec<Vec<u8>> {
    let pool = if transient {
        BatchPool::with_transient_heaps()
    } else {
        BatchPool::new()
    };
    let d = faults::fixture().with_batch_pool(&pool);
    let p = four();
    let ground = pair(
        "#version 300 es\nin vec3 p;out vec2 q;void main(){q=p.xz;gl_Position=vec4(p,1.0);}",
        "#version 300 es\nprecision highp float;in vec2 q;out vec4 c;void main(){c=vec4(q,0.0,1.0);}",
    );
    let (rows, count, instances, pages) = if mixed {
        (163, 756, 64, 17u32)
    } else {
        (219, 1056, 68, 24u32)
    };
    let mut calls = 0;
    let mut packets = Vec::new();
    let mut previous = None;
    for step in 0..4 {
        let data = snapshot(rows, count, instances);
        let mut ids = data.indices().to_vec();
        ids.rotate_left(step);
        let mesh =
            IndexedMesh::new(data.vertices().to_vec(), data.instances().to_vec(), ids).unwrap();
        let uniforms = vec![step as f32; p.uniform_words()];
        let points = vec![INPUT.points; 300];
        let depths = vec![[0., 0.5, 0.75]; 300];
        let draws = [
            command(&mesh, &p, &uniforms),
            ListDraw::Arrays(TriangleArrays {
                program: &ground,
                uniforms: &[],
                texture: None,
                state: Default::default(),
                per_instance: 300,
                points: &points,
                z: Some(&depths),
                uv: None,
                colors: None,
                extra: None,
            }),
        ];
        let input = PreparedLists::prepare_draws(
            [640, 480],
            2560,
            [step as u8; 4],
            &draws[..1 + usize::from(mixed)],
            true,
        )
        .unwrap()
        .unwrap();
        let lists = &input.lists;
        let end = lists.blocks.last().unwrap();
        let size = (end.start + end.bytes().unwrap()) as u32;
        let raw: Vec<_> = input.draws.iter().map(|d| d.draw).collect();
        let mut plan = Plan::new(&raw).unwrap();
        plan.packed = Some(lists);
        plan.extra = input.draws.iter().map(|d| d.extra).collect();
        plan.states = input.draws.iter().map(|d| d.state).collect();
        let depth = Buffer::batch_fixture(&d, 101, MemoryKind::Data, 2560 * 480);
        let dst = Buffer::batch_fixture(&d, 96 + step as u32 % 2, MemoryKind::Data, 2560 * 480);
        plan.depth = Some(DepthInfo {
            mapping: depth.mapping(),
            stride: 2560,
            depth: 1.,
            stencil: 5,
        });
        plan.link_blends().unwrap();
        let mut n = 8;
        let heap_id = 32 + step as u32 * 8;
        let job = acquire(&d, &plan, size, false, &[], |bytes, kind| {
            calls += 1;
            let id = if kind == MemoryKind::TilerHeap {
                assert_eq!(bytes, pages * HEAP_BYTES);
                heap_id
            } else {
                n += 1;
                n - 1
            };
            Ok(Buffer::batch_fixture(&d, id, kind, bytes))
        })
        .unwrap();
        let hit = step != 0 && transient;
        assert_eq!(job.cache.hit(), hit);
        let shared = [&job.geometry, &job.fragment, &job.code, &job.heap];
        let [g, f, c, h] = shared.map(Buffer::mapping);
        if let Some(old) = previous {
            assert_eq!(old == [g, f, c], hit);
        }
        previous = Some([g, f, c]);
        let packet = plan
            .encode(
                Addresses {
                    geometry: g.gpu_va,
                    fragment: f.gpu_va,
                    code: c.gpu_va,
                    heap: h.gpu_va,
                    target: dst.gpu_va(),
                },
                0x209,
            )
            .unwrap();
        let maps = [g, f, c, h, dst.mapping()];
        assert_eq!(
            check(&plan, &packet, maps).unwrap(),
            [
                vec![8, 10, heap_id],
                vec![8, 9, 10, heap_id, dst.handle(), 101]
            ]
        );
        let mut bad = maps;
        bad[3].size -= 1;
        assert!(check(&plan, &packet, bad).is_err());
        bad = maps;
        bad[3].gpu_va -= u64::from(HEAP_BYTES);
        assert!(check(&plan, &packet, bad).is_err());
        let headers = packet.draws.as_flattened();
        for offset in [1288, 1296] {
            assert_eq!(ptr(headers, offset), h.gpu_va);
        }
        assert_eq!(ptr(headers, 1304), h.gpu_va + h.size);
        let mut encoded = vec![if hit { 0xad } else { 0 }; size as usize];
        let ranges = lists.upload_ranges().unwrap();
        job.cache.upload(&mut encoded, headers, lists, &ranges);
        encoded.extend_from_slice(&packet.fragment[..plan.fragment_bytes()]);
        encoded.extend_from_slice(&plan.code);
        packets.push(encoded);

        let (js1, vt) =
            faults::batch_retirement(&d, &[&job.geometry, &job.code, &job.heap], vec![]);
        let (js0, fs) = faults::batch_retirement(
            &d,
            &[
                &job.geometry,
                &job.fragment,
                &job.code,
                &job.heap,
                &dst,
                &depth,
            ],
            vec![js1],
        );
        job.cache
            .publish(&job.geometry, &job.fragment, job.code, job.heap, &js0);
        drop((job.geometry, job.fragment));
        vt(crate::Status::Success);
        assert!(d.0.buffers.lock().unwrap().contains_key(&heap_id));
        fs(crate::Status::Success);
        assert!(!d.0.buffers.lock().unwrap().contains_key(&heap_id));
    }
    assert_eq!(calls, if transient { 7 } else { 16 });
    assert!(packets.windows(2).all(|w| w[0] != w[1]));
    packets
}

#[test]
fn reuse_changes_only_allocations_for_large_indexed_and_mixed_passes() {
    for mixed in [false, true] {
        let cold = run(false, mixed);
        let warm = run(true, mixed);
        for (a, b) in cold.iter().zip(&warm) {
            assert!(a == b, "submission bytes changed")
        }
    }
}
