//! Use the production packed encoder and both address checks. Only GEM
//! allocation and the terminal fence observation use inert file fixtures.
use super::*;
use crate::triangle::batch::pool::acquire;

#[test]
fn pooled_lists_keep_their_exact_heap_and_replace_every_indexed_input() {
    let d = faults::fixture().with_batch_pool(&BatchPool::new());
    let p = four();
    // 612 and 615 indices have the same aligned size, but five instances
    // put the two launches on opposite sides of the 1024-triangle limit.
    // The target is so small that only the number of triangles counts.
    let mut prior = Vec::new();
    let mut small = None;
    let mut next = 8;
    for (i, (count, instances, pages, hit)) in [
        (612, 5, 1, false),
        (615, 5, 2, false),
        (612, 5, 1, true),
        (615, 5, 2, true),
        (1056, 68, 24, false),
        (1056, 68, 24, false),
        (612, 5, 1, true),
    ]
    .into_iter()
    .enumerate()
    {
        let mesh = snapshot(3, count, instances);
        let mut elements = mesh.indices().to_vec();
        elements.rotate_left(i);
        let mesh = IndexedMesh::new(
            mesh.vertices().to_vec(),
            mesh.instances().to_vec(),
            elements,
        )
        .unwrap();
        let values = vec![i as f32; p.uniform_words()];
        let input = PreparedLists::prepare_draws(
            [64, 64],
            2560,
            [i as u8; 4].into(),
            &[command(&mesh, &p, &values)],
            false,
        )
        .unwrap()
        .unwrap();
        let lists = &input.lists;
        let commands = [input.draws[0].draw];
        let mut plan = Plan::new(&commands).unwrap();
        plan.packed = Some(lists);
        plan.extra = vec![input.draws[0].extra];
        plan.states[0] = input.draws[0].state;
        plan.link_blends().unwrap();
        let size = lists.validate(commands.len()).unwrap();
        let job = acquire(&d, &plan, size as u32, false, &[], |bytes, kind| {
            let b = Buffer::batch_fixture(&d, next, kind, bytes);
            next += 1;
            Ok(b)
        })
        .unwrap();
        assert_eq!(job.cache.hit(), hit);
        assert_eq!(job.heap.size(), pages * u64::from(HEAP_BYTES));
        let dst = Buffer::batch_fixture(&d, 80 + i as u32, MemoryKind::Data, 2560 * 480);
        let buffers = [&job.geometry, &job.fragment, &job.code, &job.heap];
        let [g, f, c, h] = buffers.map(Buffer::mapping);
        if pages <= 2 {
            let first = small.get_or_insert((size, g));
            assert_eq!(first.0, size);
            assert_eq!(first.1 == g, pages == 1);
        }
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
        let headers = packet.draws.as_flattened();
        assert_eq!(ptr(headers, 1296), h.gpu_va);
        assert_eq!(ptr(headers, 1304), h.gpu_va + h.size);
        let mut maps = [g, f, c, h, dst.mapping()];
        assert_eq!(check(&plan, &packet, maps).unwrap()[1].len(), 5);
        maps[3].size -= 1;
        assert!(check(&plan, &packet, maps).is_err());
        let spans = lists.upload_ranges().unwrap();
        let mut expected = vec![0; size];
        spans.copy(&mut expected, headers, &lists.data);
        prior.resize(size, 0);
        prior.fill(if hit { 0xad } else { 0 });
        job.cache.upload(&mut prior, headers, lists, &spans);
        assert_eq!(prior, expected);
        let (fence, complete) = faults::batch_retirement(&d, &buffers, vec![]);
        job.cache
            .publish(&job.geometry, &job.fragment, job.code, job.heap, &fence);
        complete(crate::Status::Success);
    }
}
