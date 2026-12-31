//! Cross-check both hardware chains with direct, repeated and mixed lists.
use super::*;
use g31_bifrost::triangle::native::TABLE;

fn snapshot(n: usize, count: usize, instances: usize) -> IndexedMesh {
    // Deliberately reuse indices after reaching the final row, including
    // values on both sides of 8-bit launch and attribute boundaries.
    let vertices = (0..n)
        .map(|v| [[v as f32, 2., 3., 1.], [0., v as f32 + 1., 4., 1.]])
        .collect();
    let rows = (0..instances)
        .map(|i| [[2., 3., i as f32, 1.], [i as f32, 7., 8., 9.]])
        .collect();
    let indices = (0..count).map(|i| (i % n) as u16).collect();
    IndexedMesh::new(vertices, rows, indices).unwrap()
}
fn command<'a>(mesh: &'a IndexedMesh, p: &'a Program, uniforms: &'a [f32]) -> ListDraw<'a> {
    ListDraw::Indexed {
        mesh,
        program: p,
        uniforms,
        state: Default::default(),
    }
}

fn exercise(input: &PreparedLists<'_>, native_at: usize, pages: u64, has_texture: bool) {
    let records = &input.draws;
    let commands: Vec<_> = records.iter().map(|r| r.draw).collect();
    let mut plan = Plan::new(&commands).unwrap();
    plan.packed = Some(&input.lists);
    plan.extra = records.iter().map(|r| r.extra).collect();
    for (i, d) in records.iter().enumerate() {
        plan.states[i] = d.state;
        if let Some(t) = d.texture {
            plan.bind_texture(i, t).unwrap();
        }
    }
    plan.depth = Some(DepthInfo {
        format: crate::DepthFormat::D24S8,
        offset: 0,
        layout: crate::StorageLayout::Linear,
        mapping: mapping(8, 2560 * 480),
        stride: 2560,
        depth: 1.,
        stencil: 0,
    });
    plan.link_blends().unwrap();
    assert_eq!(
        u64::from(plan.heap_bytes().unwrap()),
        pages * 2 * 1024 * 1024
    );
    let va = Addresses {
        heap: 0x1000_0000,
        ..VA
    };
    let mut packet = plan.encode(va, 0x209).unwrap();
    let bytes = input.lists.validate(commands.len()).unwrap();
    let header_bytes = commands.len() * GEOMETRY_BYTES;
    let mut region = vec![0xcd; bytes];
    let spans = input.lists.upload_ranges().unwrap();
    spans.copy(&mut region, packet.draws.as_flattened(), &input.lists.data);
    assert_eq!(&region[..header_bytes], packet.draws.as_flattened());
    let layout = input.lists.blocks[native_at].native.unwrap();
    let mut copied = 0;
    for block in &input.lists.blocks {
        let data = input.lists.payload(*block).unwrap();
        let real_bytes = if let Some(layout) = block.native {
            layout.index_offset() + 2 * layout.indices()
        } else {
            block.vertices * block.layout().unwrap().stride()
        };
        let uploaded = &region[block.start..block.start + block.bytes().unwrap()];
        assert_eq!(&uploaded[..real_bytes], &data[..real_bytes]);
        assert!(uploaded[real_bytes..].iter().all(|x| *x == 0xcd));
        copied += real_bytes;
    }
    if records.len() == 1 && layout.vertices() == 219 && layout.instances() == 68 {
        assert_eq!(copied, 11_328);
        assert_eq!(input.lists.data.len(), copied);
        assert_eq!(header_bytes, 2432);
        assert_eq!(bytes, 501_184);
    }
    let mut maps = [
        mapping(1, bytes as u64),
        mapping(2, 4096),
        mapping(3, 65536),
        Mapping {
            gpu_va: va.heap,
            ..mapping(4, pages * 2 * 1024 * 1024)
        },
        mapping(5, 2560 * 480),
    ];
    let [a, b] = check(&plan, &packet, maps).unwrap();
    if has_texture {
        assert_eq!(a, [1, 3, 4, 6]);
        assert_eq!(b, [1, 2, 3, 4, 5, 6, 8]);
    } else {
        assert_eq!(a, [1, 3, 4]);
        assert_eq!(b, [1, 2, 3, 4, 5, 8]);
    }

    let g = &packet.draws[native_at];
    assert_eq!(
        ptr(g, 128),
        va.geometry + (native_at * GEOMETRY_BYTES + TABLE) as u64
    );
    assert_eq!(
        ptr(g, 248),
        va.geometry + (input.lists.blocks[native_at].start + layout.index_offset()) as u64
    );
    maps[0].size -= 1;
    assert!(check(&plan, &packet, maps).is_err());
    maps[0].size += 1;
    maps[3].size -= 1;
    assert!(check(&plan, &packet, maps).is_err());
    maps[3].size += 1;
    // Decode both FAU counts independently from the actual stage values.
    let command = commands[native_at];
    for (offset, stage, preload) in [
        (496, Stage::Vertex, 3 << 13),
        (560, Stage::Fragment, 1 << 7),
    ] {
        let words = command
            .program
            .push(stage, command.triangle.size, command.uniforms)
            .unwrap();
        assert_eq!(
            ptr(&packet.draws[native_at], offset),
            preload | (words.len() as u64 / 2) << 15
        );
        for bit in 0..32 {
            let byte = offset + bit / 8;
            packet.draws[native_at][byte] ^= 1 << (bit % 8);
            assert!(
                check(&plan, &packet, maps).is_err(),
                "preload {offset} bit {bit}"
            );
            packet.draws[native_at][byte] ^= 1 << (bit % 8);
        }
    }
    for byte in [
        32,
        36,
        66,
        68,
        80,
        88,
        96,
        104,
        128,
        136,
        160,
        168,
        224,
        228,
        233,
        244,
        248,
        322,
        336,
        344,
        464,
        500,
        504,
        528,
        564,
        568,
        TABLE,
        TABLE + 8,
        TABLE + 16,
        TABLE + 32,
        TABLE + 39,
        TABLE + 40,
        TABLE + 48,
        TABLE + 52,
        TABLE + 60,
        TABLE + 64,
        triangle::EXTENDED_INPUT + 16,
        triangle::VARYING_BUFFERS,
        triangle::VARYING_BUFFERS + 28,
    ] {
        packet.draws[native_at][byte] ^= 1;
        assert!(check(&plan, &packet, maps).is_err(), "bad byte {byte}");
        packet.draws[native_at][byte] ^= 1;
    }
}

#[test]
fn one_index_list_covers_every_instance_including_non_power_of_two_divisors() {
    let p = four();
    let args = vec![1.; p.uniform_words()];
    for (n, count, inst, pages) in [
        (3, 6, 1, 1),
        (4, 6, 8, 1),
        (219, 1056, 68, 24),
        (163, 756, 64, 16),
        (257, 300, 2, 1),
    ] {
        let mesh = snapshot(n, count, inst);
        assert_eq!(mesh.triangles(), count / 3 * inst);
        assert_eq!(mesh.bytes(), 32 * (n + inst) + count * 2);
        let batch = PreparedLists::prepare_draws(
            [640, 480],
            2560,
            [1, 2, 3, 4].into(),
            &[command(&mesh, &p, &args)],
            true,
        )
        .unwrap()
        .unwrap();
        assert_eq!(batch.draws.len(), 1);
        let b = batch.lists.blocks[0];
        assert_eq!(b.start, GEOMETRY_BYTES);
        let bytes = batch.lists.payload(b).unwrap();
        let layout = b.native.unwrap();
        for (i, source) in mesh.indices().iter().enumerate() {
            let at = layout.index_offset() + 2 * i;
            assert_eq!(bytes[at..at + 2], source.to_le_bytes());
        }
        for (at, rows) in [
            (0, mesh.vertices()),
            (layout.instance_offset(), mesh.instances()),
        ] {
            for (i, val) in rows.iter().flatten().flatten().enumerate() {
                let offset = at + 4 * i;
                assert_eq!(bytes[offset..offset + 4], val.to_le_bytes());
            }
        }
        exercise(&batch, 0, pages, false);
    }
}

#[test]
fn indexed_and_array_draws_share_one_checked_depth_pass() {
    let ground = pair(
        "#version 300 es\nin vec3 p;out vec2 q;void main(){q=p.xz;gl_Position=vec4(p,1.0);}",
        "#version 300 es\nprecision highp float;in vec2 q;out vec4 c;void main(){c=vec4(q,0.0,1.0);}",
    );
    let p = four();
    let args = vec![1.; p.uniform_words()];
    let mesh = snapshot(163, 756, 64);
    let q = shader(true);
    let tex = image(6);
    let points = vec![INPUT.points; 640];
    let uv = vec![[[0., 0.]; 3]; 640];
    let z = vec![[0., 0.5, 0.75]; 640];
    let colors = vec![[[0.75, 0.5, 0., 1.]; 3]; 640];
    let flat = ListDraw::arrays(TriangleArrays {
        program: &ground,
        uniforms: &[],
        texture: None,
        state: Default::default(),
        per_instance: 2,
        points: &points[..2],
        z: Some(&z[..2]),
        uv: None,
        colors: None,
        extra: None,
    });
    let overlay = |n| {
        ListDraw::arrays(TriangleArrays {
            program: &q,
            uniforms: &args[..q.uniform_words()],
            texture: Some(&tex),
            state: (RasterState {
                blend: BlendMode::SrcAlpha,
                ..Default::default()
            })
            .into(),
            per_instance: n,
            points: &points[..n],
            z: Some(&z[..n]),
            uv: Some(&uv[..n]),
            colors: Some(&colors[..n]),
            extra: None,
        })
    };
    let batch = PreparedLists::prepare_draws(
        [640, 480],
        2560,
        [1, 2, 3, 4].into(),
        &[flat, command(&mesh, &p, &args), overlay(640), overlay(70)],
        true,
    )
    .unwrap()
    .unwrap();
    assert_eq!(batch.draws.len(), 4);
    assert_eq!(batch.lists.blocks[1].vertices, 48384);
    exercise(&batch, 1, 17, true);
}

#[test]
fn staged_indexed_blocks_cannot_alias_or_shrink_the_geometry_bo() {
    let p = four();
    let args = vec![1.; p.uniform_words()];
    let a = snapshot(5, 9, 3);
    let b = snapshot(163, 756, 64);
    let mut pass = PreparedLists::prepare_draws(
        [640, 480],
        2560,
        [1, 2, 3, 4].into(),
        &[command(&a, &p, &args), command(&b, &p, &args)],
        true,
    )
    .unwrap()
    .unwrap();
    let lists = &mut pass.lists;
    let start = 2 * GEOMETRY_BYTES;
    let prefix = a.layout().input_bytes();
    assert_eq!(lists.data.len(), prefix + b.layout().input_bytes());
    assert_eq!(lists.blocks[1].source, prefix);
    assert_eq!(lists.blocks[1].start, start + a.layout().bytes());
    assert_eq!(
        lists.validate(2).unwrap(),
        start + a.layout().bytes() + b.layout().bytes()
    );
    for at in [0, prefix - 1, prefix + 1, usize::MAX] {
        lists.blocks[1].source = at;
        assert!(lists.validate(2).is_err());
        assert!(lists.upload_ranges().is_err());
    }
    lists.blocks[1].source = prefix;
    lists.blocks[1].start = start + prefix;
    assert!(lists.validate(2).is_err());
    lists.blocks[1].start = start + a.layout().bytes();
    let last = lists.data.pop().unwrap();
    assert!(lists.upload_ranges().is_err());
    lists.data.push(last);
    exercise(&pass, 1, 16, false);
}

#[test]
fn malformed_or_sparse_indexed_inputs_never_submit() {
    let mesh = snapshot(4, 6, 2);
    for idx in [
        vec![0, 1, 2],
        vec![0, 1, 2, 3],
        vec![0, 1, 2, 3, 4, 1],
        vec![0, 1, 2, 3, u16::MAX, 0],
    ] {
        assert!(
            IndexedMesh::new(mesh.vertices().to_vec(), mesh.instances().to_vec(), idx).is_err()
        );
    }
    let mut broken = mesh.instances().to_vec();
    broken[1][1][3] = f32::NAN;
    assert!(IndexedMesh::new(mesh.vertices().to_vec(), broken, mesh.indices().to_vec()).is_err());
    let p = four();
    let args = vec![1.; p.uniform_words()];
    let mut packet = command(&mesh, &p, &args);
    if let ListDraw::Indexed { state, .. } = &mut packet {
        state.instance_id = 1;
    }
    assert!(
        PreparedLists::prepare_draws(INPUT.size, INPUT.stride, [0; 4].into(), &[packet], true)
            .unwrap()
            .is_none()
    );
    let mut prepared = PreparedLists::prepare_draws(
        INPUT.size,
        INPUT.stride,
        [0; 4].into(),
        &[command(&mesh, &p, &args)],
        true,
    )
    .unwrap()
    .unwrap();
    let i = mesh.layout().index_offset() + 2 * (mesh.indices().len() - 1);
    prepared.lists.data[i..i + 2].copy_from_slice(&4u16.to_le_bytes());
    let commands = [prepared.draws[0].draw];
    let mut plan = Plan::new(&commands).unwrap();
    plan.packed = Some(&prepared.lists);
    plan.extra = vec![prepared.draws[0].extra];
    plan.states[0] = prepared.draws[0].state;
    assert!(plan.encode(VA, 0x209).is_err());
}

mod pool;
mod transient;
