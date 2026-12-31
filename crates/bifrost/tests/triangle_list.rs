//! Decode the two v7 job payloads and all 1D descriptors independently.
//! The shader payload is a fixture. No pixels or device execution implied.
use g31_bifrost::{
    Error, isa,
    occlusion::Counter,
    raster::{Primitive, RasterState},
    triangle::{
        self, Addresses, GEOMETRY_BYTES, SampleMode, Stages, StoreOrder, Triangle,
        list::{Layout, MAX_TRIANGLES, MAX_VERTICES, Vertex},
    },
};
type Record = [u8; GEOMETRY_BYTES];
const GPU: u64 = 0x0800_0000;
const DATA: u64 = 0x0900_0000;
const SIZE: [u32; 2] = [640, 480];

fn read(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}
fn pointer(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}
fn vertex(i: usize) -> Vertex {
    let x = i as f32;
    Vertex {
        position: [x, -x, x * 0.25, 1. + x],
        uv: [0.5 + x, 0.125 - x],
        color: [x, 0.5, x / 255., 1.],
    }
}
fn image(gpu: u64, streams: usize, sample: SampleMode) -> (Record, RasterState) {
    let state = RasterState {
        first_provoking: streams == 2,
        position_z: (streams == 2).then_some([0.5; 3]),
        position_w: (streams == 2).then_some([1.; 3]),
        uv: Some([[1., 0.], [0., 1.], [1., 1.]]),
        colors: (streams == 2).then_some([[1.; 4]; 3]),
        scissor: Some([16, 23, 120, 37]),
        ..Default::default()
    };
    (template(gpu, state, sample), state)
}

fn template(gpu: u64, state: RasterState, sample: SampleMode) -> Record {
    let triangle = Triangle {
        size: SIZE,
        stride: SIZE[0] * 4,
        points: [[-1., -1.], [1., -1.], [1., 1.]],
        color: [0; 4],
        clear: [0; 4].into(),
    };
    let code = isa::flat_shaders();
    let mut jobs = triangle
        .encode_linked_with_samples(
            Addresses {
                geometry: gpu,
                fragment: 0x0300_0000,
                code: 0x0400_0000,
                heap: 0x0500_0000,
                target: 0x0600_0000,
            },
            0x809,
            Stages {
                code: &code,
                fragment_entry: isa::FRAGMENT_ENTRY,
                vertex_push: &[0; 6],
                fragment_push: &[0; 4],
                varying: true,
            },
            StoreOrder::Bgra,
            sample,
        )
        .unwrap();
    if state.colors.is_some() {
        jobs.bind_smooth_streams(gpu, 2).unwrap();
    }
    state.apply(&mut jobs.geometry, SIZE, true).unwrap();
    state
        .validate_primitive(&jobs.geometry, SIZE, false)
        .unwrap();
    jobs.geometry
}

#[test]
fn every_triangle_count_launches_exactly_the_real_vertices() {
    assert_eq!((MAX_TRIANGLES, MAX_VERTICES), (1024, 3072));
    for streams in [1, 2] {
        let (template, state) = image(GPU, streams, SampleMode::Single);
        for n in (3usize..=3072).step_by(3) {
            let layout = Layout::new(n, streams).unwrap();
            let stride = if streams == 1 { 16 } else { 48 };
            let offset = (n * stride + 63) & !63;
            let pitch = (16 * n + 63) & !63;
            let total = offset + (streams + 1) * pitch;
            assert_eq!(layout.bytes(), total);
            assert_eq!(layout.position_offset(), offset);
            assert_eq!(layout.varying_offset(streams), None);
            assert_eq!(layout.varying_offset(usize::MAX), None);
            let mut b = template;
            layout.bind(&mut b, GPU, DATA, total).unwrap();
            layout.validate(&state, &b, SIZE, GPU, DATA, total).unwrap();
            for job in [0, 192] {
                let packed = read(&b, job + 32);
                let shifts = read(&b, job + 36);
                assert_eq!(shifts & 0x3f_ffff, 0);
                assert_eq!((shifts >> 22) & 63, 32);
                assert_eq!(shifts >> 28, 2);
                assert_eq!(packed as usize + 1, n);
            }
            assert_eq!(read(&b, 40) >> 26, 5);
            assert_eq!(read(&b, 232) >> 26, 6);
            assert_eq!(read(&b, 232) & 0x7fff, 8);
            assert_eq!(read(&b, 244) as usize + 1, n);
            assert_eq!(pointer(&b, 248), 0);
            assert_eq!(pointer(&b, 768), DATA | 1);
            assert_eq!(read(&b, 776) as usize, stride);
            assert_eq!(read(&b, 780) as usize, n * stride);
            assert_eq!(pointer(&b, 336), DATA + offset as u64);
            for i in 0..=streams {
                let slot = 1856 + 16 * i;
                let at = offset + pitch * i;
                assert_eq!(pointer(&b, slot), (DATA + at as u64) | 1);
                assert_eq!(read(&b, slot + 8), 16);
                assert_eq!(read(&b, slot + 12) as usize, n * 16);
                if i > 0 {
                    assert_eq!(layout.varying_offset(i - 1), Some(at));
                }
                assert!(at + 16 * n <= total);
            }
            if n > 192 && !matches!(n, 255 | 258 | 1023 | 1026 | 3060 | 3072) {
                continue;
            }
            let mut bytes = vec![0xa5; total + 64];
            for i in 0..n / 3 {
                layout
                    .write_triangle(&mut bytes, i, std::array::from_fn(|k| vertex(i * 3 + k)))
                    .unwrap();
            }
            for i in 0..n {
                let v = vertex(i);
                let [x, y, z, w] = v.position;
                let [u, t] = v.uv;
                let [r, g, b, a] = v.color;
                let words: &[f32] = if streams == 1 {
                    &[x, y, u, t]
                } else {
                    &[x, y, z, w, u, t, 0., 1., r, g, b, a]
                };
                for (k, value) in words.iter().enumerate() {
                    assert_eq!(read(&bytes, stride * i + 4 * k), value.to_bits());
                }
            }
            assert!(bytes[n * stride..].iter().all(|&v| v == 0xa5));
        }
    }
}

#[test]
fn sdk_batch_keeps_disjoint_outputs_across_record_chaining() {
    for sample in [
        SampleMode::Single,
        SampleMode::Layered4,
        SampleMode::Resolve4,
    ] {
        let layouts = [Layout::new(168, 1).unwrap(), Layout::new(168, 2).unwrap()];
        assert_eq!(layouts.map(Layout::bytes), [8064, 16128]);
        let mut records = [[0; GEOMETRY_BYTES]; 2];
        let mut states = [RasterState::default(); 2];
        let arenas = [
            GPU + 2 * GEOMETRY_BYTES as u64,
            GPU + 2 * GEOMETRY_BYTES as u64 + 8064,
        ];
        let report = Counter::new(0x0b00_0000, 0b101).unwrap();
        for i in 0..2 {
            let gpu = GPU + (i * GEOMETRY_BYTES) as u64;
            (records[i], states[i]) = image(gpu, i + 1, sample);
            report.apply(&mut records[i]).unwrap();
            layouts[i]
                .bind(&mut records[i], gpu, arenas[i], layouts[i].bytes())
                .unwrap();
        }
        triangle::chain_draws(GPU, &mut records).unwrap();
        for i in 0..2 {
            let gpu = GPU + (i * GEOMETRY_BYTES) as u64;
            layouts[i]
                .validate(
                    &states[i],
                    &records[i],
                    SIZE,
                    gpu,
                    arenas[i],
                    layouts[i].bytes(),
                )
                .unwrap();
            assert_eq!(pointer(&records[i], 192 + 72), GPU + 1088);
            assert_eq!(read(&records[i], 192 + 16) >> 16, (2 * i + 2) as u32);
            assert_eq!(pointer(&records[i], 192 + 128 + 26 * 4), report.gpu());
        }
        assert_eq!(read(&records[1], 212), 0x0002_0003);
        assert_eq!(pointer(&records[0], 216), GPU + GEOMETRY_BYTES as u64);
        assert_eq!(pointer(&records[1], 216), 0);
    }
}

#[test]
fn bounds_are_checked_before_modifying_any_input() {
    for n in [0, 1, 2, 4, 193, 3073, 3075, usize::MAX] {
        assert!(Layout::new(n, 1).is_err());
        assert!(Layout::four_attributes(n).is_err());
        assert!(Layout::position(n, 3, false).is_err());
    }
    for s in [0, 3, usize::MAX] {
        assert!(Layout::new(3, s).is_err());
    }
    for streams in [1, 2] {
        let layout = Layout::new(168, streams).unwrap();
        let (template, state) = image(GPU, streams, SampleMode::Single);
        let bytes = layout.bytes();
        let top = (1u64 << 32) - bytes as u64;
        let mut b = template;
        layout.bind(&mut b, GPU, top, bytes).unwrap();
        layout.validate(&state, &b, SIZE, GPU, top, bytes).unwrap();
        let ready = b;
        assert!(layout.bind(&mut b, GPU, top, bytes).is_err());
        assert_eq!(b, ready);
        for (gpu, arena, n) in [
            (GPU, DATA + 4, bytes),
            (GPU + 64, DATA, bytes),
            (GPU, GPU, bytes),
            (GPU, GPU - 64, bytes),
            (GPU, 0, bytes),
            (GPU, DATA, bytes - 1),
            (GPU, top + 64, bytes),
            (GPU, top, bytes + 1),
            (GPU, DATA, usize::MAX),
            (GPU, u64::MAX - 63, bytes),
        ] {
            let mut b = template;
            assert!(layout.bind(&mut b, gpu, arena, n).is_err());
            assert_eq!(b, template);
        }
        let mut storage = vec![0xa5; bytes];
        let mut bad = [vertex(0); 3];
        bad[2].uv[1] = f32::NAN;
        assert_eq!(
            layout.write_triangle(&mut storage, 0, bad),
            Err(Error::InvalidTarget)
        );
        assert!(
            layout
                .write_triangle(&mut storage, 56, [vertex(0); 3])
                .is_err()
        );
        assert!(
            layout
                .write_triangle(&mut storage, usize::MAX, [vertex(0); 3])
                .is_err()
        );
        assert!(
            layout
                .write_triangle(&mut storage[..bytes - 1], 0, [vertex(0); 3])
                .is_err()
        );
        assert!(storage.iter().all(|&v| v == 0xa5));
    }
}

#[test]
fn reject_relocated_or_incompatible_record_fields() {
    for streams in [1, 2] {
        let layout = Layout::new(168, streams).unwrap();
        let (template, state) = image(GPU, streams, SampleMode::Single);
        let bytes = layout.bytes();
        let mut b = template;
        layout.bind(&mut b, GPU, DATA, bytes).unwrap();
        for offset in [
            0, 16, 18, 20, 24, 32, 36, 40, 64, 68, 72, 112, 120, 128, 136, 144, 152, 192, 208, 210,
            212, 216, 224, 228, 232, 236, 240, 244, 248, 256, 264, 324, 328, 336, 376, 400, 408,
            460, 462, 526, 768, 776, 780, 784, 840, 848, 1856, 1864, 1868, 1872, 1880, 1884, 1888,
            1904,
        ] {
            if offset == 1904 && streams == 1 {
                continue;
            }
            let mut broken = b;
            broken[offset] ^= 1;
            assert!(
                layout
                    .validate(&state, &broken, SIZE, GPU, DATA, bytes)
                    .is_err(),
                "streams={streams} at {offset}"
            );
            let mut damaged = template;
            damaged[offset] ^= 1;
            let copy = damaged;
            assert!(
                layout.bind(&mut damaged, GPU, DATA, bytes).is_err(),
                "template streams={streams} at {offset}"
            );
            assert_eq!(damaged, copy);
        }
        for s in [
            RasterState {
                primitive: Primitive::Lines,
                ..state
            },
            RasterState {
                primitive: Primitive::Points,
                ..state
            },
            RasterState {
                instance_id: 1,
                ..state
            },
            RasterState {
                primitive_id: 1,
                ..state
            },
            RasterState {
                flat_integer: Some(0),
                ..state
            },
            RasterState {
                texel_extent: Some(4),
                ..state
            },
            RasterState {
                programmable_point_size: true,
                ..state
            },
            RasterState { uv: None, ..state },
        ] {
            assert!(layout.validate(&s, &b, SIZE, GPU, DATA, bytes).is_err());
        }
    }
}
#[test]
fn arena_cannot_cover_other_jobs_programs_or_a_live_counter() {
    let layout = Layout::new(6, 1).unwrap();
    let (template, state) = image(GPU, 1, SampleMode::Single);
    let bytes = layout.bytes();
    for location in [
        0x0400_0000,
        0x0400_0040,
        0x0400_0000 + isa::FRAGMENT_ENTRY as u64,
        0x0a00_0000,
    ] {
        let mut b = template;
        Counter::new(0x0a00_0000, 1).unwrap().apply(&mut b).unwrap();
        let original = b;
        assert_eq!(
            layout.bind(&mut b, GPU, location, bytes),
            Err(Error::Overlap)
        );
        assert_eq!(b, original);
    }
    let next = GPU + GEOMETRY_BYTES as u64;
    let mut records = [template, image(next, 1, SampleMode::Single).0];
    // Neither alias intersects the local record, so only the completed
    // chain provides the evidence needed to reject them.
    layout.bind(&mut records[0], GPU, next, bytes).unwrap();
    layout
        .bind(&mut records[1], next, GPU + 1088, bytes)
        .unwrap();
    triangle::chain_draws(GPU, &mut records).unwrap();
    assert_eq!(
        layout.validate(&state, &records[0], SIZE, GPU, next, bytes),
        Err(Error::Overlap)
    );
    assert_eq!(
        layout.validate(&state, &records[1], SIZE, next, GPU + 1088, bytes),
        Err(Error::Overlap)
    );
}

fn mesh(gpu: u64) -> (Record, RasterState) {
    let state = RasterState {
        position_z: Some([2., 3., 4.]),
        ..Default::default()
    };
    let mut b = template(gpu, state, SampleMode::Single);
    triangle::bind_four_inputs(&mut b, gpu, &[[[1.; 4]; 3]; 3]).unwrap();
    (b, state)
}

#[test]
fn four_attributes_cover_each_nonindexed_count_and_fetch_all_lanes() {
    let (original, state) = mesh(GPU);
    let mut data = vec![0x5a; 294912];
    for count in 1..=1024 {
        let n = 3 * count;
        let layout = Layout::four_attributes(n).unwrap();
        let pitch = (16 * n + 63) & !63;
        assert_eq!(layout.bytes(), n * 64 + 2 * pitch);
        assert_eq!(layout.streams(), 1);
        assert_eq!(layout.position_offset(), n * 64);
        assert_eq!(layout.varying_offset(0), Some(n * 64 + pitch));
        let mut b = original;
        layout.bind(&mut b, GPU, DATA, layout.bytes()).unwrap();
        layout
            .validate(&state, &b, SIZE, GPU, DATA, layout.bytes())
            .unwrap();
        for at in [32, 224, 244] {
            assert_eq!(read(&b, at) as usize, n - 1);
        }
        for at in [36, 228] {
            assert_eq!(read(&b, at), 0x2800_0000);
        }
        assert_eq!(read(&b, 40), 5 << 26);
        assert_eq!(read(&b, 232) >> 26, 6);
        assert_eq!(pointer(&b, 136), GPU + 2384);
        assert_eq!(read(&b, 460), 0x0002_0004);
        assert_eq!(read(&b, 524), 0x0001_0000);
        assert_eq!(pointer(&b, 768), DATA | 1);
        assert_eq!(read(&b, 776), 64);
        assert_eq!(read(&b, 780) as usize, n * 64);
        for slot in 0..4 {
            assert_eq!(read(&b, 2384 + 8 * slot), (191 << 22) | (1 << 9));
            assert_eq!(read(&b, 2388 + 8 * slot) as usize, slot * 16);
        }
        for (slot, offset) in [(1856, n * 64), (1872, n * 64 + pitch)] {
            assert_eq!(pointer(&b, slot), (DATA + offset as u64) | 1);
            assert_eq!(read(&b, slot + 8), 16);
            assert_eq!(read(&b, slot + 12) as usize, n * 16);
        }
        assert_eq!(pointer(&b, 336), DATA + (n * 64) as u64);
        let vertices = std::array::from_fn(|v| {
            let x = (n - 3 + v) as f32;
            [
                [x, -x, x + 0.5, 1.],
                [1., x, 0., 1.],
                [x, 2., 3., 0.7],
                [0.3, 0.4, 0.5, x],
            ]
        });
        layout
            .write_four_triangle(&mut data[..layout.bytes()], count - 1, vertices)
            .unwrap();
        for (i, x) in vertices.into_iter().flatten().flatten().enumerate() {
            assert_eq!(read(&data, (n - 3) * 64 + 4 * i), x.to_bits());
        }
    }
    assert!(data[196608..].iter().all(|&x| x == 0x5a));
}

#[test]
fn mixed_positions_and_mesh_keep_the_original_descriptor_layouts() {
    let mut jobs = vec![];
    let mut specs = vec![];
    let mut arena = DATA;
    for (components, uv) in [(2, false), (2, true), (3, false), (3, true)] {
        let gpu = GPU + (jobs.len() * GEOMETRY_BYTES) as u64;
        let state = RasterState {
            position_z: (components == 3).then_some([0.25; 3]),
            uv: uv.then_some([[0.25, 0.75]; 3]),
            ..Default::default()
        };
        let mut b = template(gpu, state, SampleMode::Single);
        let layout = Layout::position(3060, components, uv).unwrap();
        let stride = if components == 3 && uv { 32 } else { 16 };
        assert_eq!(layout.stride(), stride);
        let mut data = vec![0xa5; layout.bytes()];
        let vertices = [[-1., -1.], [1., -1.], [1., 1.]].map(|[x, y]| Vertex {
            position: [x, y, 0.25, 1.],
            uv: [0.25, 0.75],
            color: [1.; 4],
        });
        layout.write_triangle(&mut data, 0, vertices).unwrap();
        let local = if components == 3 { 2240 } else { 960 };
        assert_eq!(&data[..3 * stride], &b[local..local + 3 * stride]);
        assert!(data[3 * stride..].iter().all(|&x| x == 0xa5));
        layout.bind(&mut b, gpu, arena, layout.bytes()).unwrap();
        specs.push((layout, state, gpu, arena));
        jobs.push(b);
        arena += layout.bytes() as u64;
    }
    let gpu = GPU + (jobs.len() * GEOMETRY_BYTES) as u64;
    let (mut b, state) = mesh(gpu);
    let layout = Layout::four_attributes(3072).unwrap();
    layout.bind(&mut b, gpu, arena, layout.bytes()).unwrap();
    specs.push((layout, state, gpu, arena));
    jobs.push(b);
    triangle::chain_draws(GPU, &mut jobs).unwrap();
    for (job, (layout, state, gpu, arena)) in jobs.iter().zip(specs) {
        layout
            .validate(&state, job, SIZE, gpu, arena, layout.bytes())
            .unwrap();
        assert_eq!(pointer(job, 264), GPU + 1088);
        assert_eq!(pointer(job, 768), arena | 1);
    }
}

#[test]
fn four_input_mismatches_cannot_modify_a_record_or_an_arena() {
    let (original, state) = mesh(GPU);
    let layout = Layout::four_attributes(3072).unwrap();
    let bytes = layout.bytes();
    let top = (1u64 << 32) - bytes as u64;
    let mut bound = original;
    layout.bind(&mut bound, GPU, top, bytes).unwrap();
    layout
        .validate(&state, &bound, SIZE, GPU, top, bytes)
        .unwrap();
    for (addr, len) in [
        (top + 64, bytes),
        (top, bytes - 1),
        (GPU - 64, bytes),
        (top, usize::MAX),
    ] {
        let mut b = original;
        assert!(layout.bind(&mut b, GPU, addr, len).is_err());
        assert_eq!(b, original);
    }
    for at in [
        17, 20, 24, 32, 36, 40, 64, 68, 96, 104, 456, 458, 136, 144, 209, 212, 216, 224, 228, 232,
        236, 244, 248, 264, 324, 336, 400, 408, 460, 462, 524, 526, 768, 776, 780, 784, 1856, 1864,
        1868, 1872, 1880, 1884, 1888, 2384, 2388, 2392, 2396, 2400, 2404, 2408, 2412,
    ] {
        let mut b = original;
        b[at] ^= 1;
        let copy = b;
        assert!(
            layout.bind(&mut b, GPU, top, bytes).is_err(),
            "template offset {at}"
        );
        assert_eq!(b, copy);
        let mut b = bound;
        b[at] ^= 1;
        assert!(
            layout.validate(&state, &b, SIZE, GPU, top, bytes).is_err(),
            "bound offset {at}"
        );
    }
    for other in [
        RasterState {
            instance_id: 1,
            ..state
        },
        RasterState {
            primitive_id: 1,
            ..state
        },
        RasterState {
            position_z: None,
            ..state
        },
        RasterState {
            position_w: Some([1.; 3]),
            ..state
        },
        RasterState {
            uv: Some([[0.; 2]; 3]),
            ..state
        },
    ] {
        assert!(
            layout
                .validate(&other, &bound, SIZE, GPU, top, bytes)
                .is_err()
        );
    }
    let mut data = vec![0x5a; bytes];
    let v = [[[1.; 4]; 4]; 3];
    for (slot, lane, val) in [
        (0, 3, 0.),
        (1, 3, -1.),
        (2, 1, f32::NAN),
        (3, 3, f32::INFINITY),
    ] {
        let mut bad = v;
        bad[2][slot][lane] = val;
        assert_eq!(
            layout.write_four_triangle(&mut data, 0, bad),
            Err(Error::InvalidTarget)
        );
    }
    assert!(
        layout
            .write_four_triangle(&mut data[..bytes - 1], 0, v)
            .is_err()
    );
    assert!(
        layout
            .write_four_triangle(&mut data, usize::MAX, v)
            .is_err()
    );
    assert!(layout.write_triangle(&mut data, 0, [vertex(0); 3]).is_err());
    assert!(
        Layout::position(3, 3, false)
            .unwrap()
            .write_four_triangle(&mut data, 0, v)
            .is_err()
    );
    assert!(data.iter().all(|&b| b == 0x5a));
}

#[path = "triangle_list/indexed.rs"]
mod indexed;
