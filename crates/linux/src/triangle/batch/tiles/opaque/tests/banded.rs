use super::*;

fn repeat(p: &Program, n: usize, flip: bool) -> OpaqueBands {
    let mut b = OpaqueBands::new(SIZE, n - 1).unwrap();
    for _ in 0..n {
        for (i, tri) in TRI.iter().enumerate() {
            let s = RasterState {
                flip_y: flip && i == 1,
                ..Default::default()
            };
            assert!(b.include(p, &s, std::slice::from_ref(tri)));
        }
    }
    b
}

#[test]
fn actual_orientation_job_limit_and_full_cost_determine_admission() {
    let p = link_xy(DIRECT);
    assert!(OpaqueBudget::with_corner_tiles(SIZE, 23).is_none());
    for (n, jobs) in [
        (6, 0),
        (7, 2),
        (11, 2),
        (12, 3),
        (17, 3),
        (18, 4),
        (21, 4),
        (22, 5),
        (24, 5),
        (29, 5),
        (30, 0),
    ] {
        assert_eq!(repeat(&p, n, false).rows().map_or(0, Rows::jobs), jobs);
    }
    // Reflect only the second triangle. The full price stays the same,
    // but assuming complementary coverage would undercharge early rows.
    assert_eq!(repeat(&p, 13, true).rows().unwrap().jobs(), 4);
    assert!(repeat(&p, 24, true).rows().is_none());
    for (size, clears) in [
        (SIZE, 0),
        (SIZE, 64),
        ([639, 480], 4),
        ([48, 16], 2),
        ([16384, 16400], 1),
    ] {
        assert!(OpaqueBands::new(size, clears).is_none());
    }
    let s = RasterState::default();
    let mut b = OpaqueBands::new(SIZE, 63).unwrap();
    assert!(b.include(&p, &s, &TRI));
    assert!(!b.include(&p, &s, &TRI[..1]));
    assert!(b.rows().is_none());
    for coord in [0., 1f32.next_up(), 1f32.next_down(), f32::NAN] {
        let mut b = repeat(&p, 12, false);
        let mut bad = TRI;
        bad[1][2][1] = coord;
        assert!(!b.include(&p, &s, &bad));
        assert!(b.rows().is_none());
        assert!(!b.include(&p, &s, &TRI));
    }
    for bad in [
        RasterState {
            viewport: Some([0, 0, 640, 479]),
            ..s
        },
        RasterState {
            viewport: Some([-1, 0, 640, 480]),
            ..s
        },
        RasterState {
            position_w: Some([1.; 3]),
            ..s
        },
        RasterState {
            blend: BlendMode::SrcAlpha,
            ..s
        },
        RasterState { color_mask: 7, ..s },
    ] {
        let mut b = repeat(&p, 12, false);
        assert!(!b.include(&p, &bad, &TRI));
        assert!(b.rows().is_none());
    }
}

#[test]
fn the_shared_tiler_heap_covers_all_records_before_any_band_can_run() {
    let granules = |size, n| band_heap_bytes(size, n).map(|b| b / HEAP_BYTES);
    // Six full visits fit one old segment. At 24 visits the single
    // 2 MiB list exhausted JS1 on a G31 before JS0 could run.
    for (records, expected) in [(22, 1), (46, 2), (94, 4), (128, 5)] {
        assert_eq!(granules([640, 480], records), Some(expected));
    }
    assert_eq!(granules([512, 512], 32), Some(1));
    assert_eq!(granules([512, 512], 33), Some(2));
    assert_eq!(granules([2048, 1024], 128), Some(32));
    assert_eq!(granules([2048, 1040], 128), None);
    assert_eq!(granules([640, 481], 94), None);
    assert_eq!(granules([640, 480], 129), None);
    assert_eq!(granules([0, 0], 0), None);
}

#[test]
fn band_graph_recomputes_weight_and_checks_every_relocated_record() {
    let p = link_xy(DIRECT);
    let clear = pass::clear_shader().unwrap();
    let maps = [1, 2, 3, 4, 5].map(mapping);
    let va = Addresses {
        geometry: maps[0].gpu_va,
        fragment: maps[1].gpu_va,
        code: maps[2].gpu_va,
        heap: maps[3].gpu_va,
        target: maps[4].gpu_va,
    };
    let a = TextureInfo::probe(mapping(7));
    let b = TextureInfo::probe(mapping(8));
    for (n, depth, flip, span) in [
        (12, true, false, 10),
        (13, false, true, 8),
        (24, true, false, 6),
    ] {
        let mut draws = Vec::new();
        let mut policy = forward::Policy::new(true);
        policy.bound_work = true;
        policy.clip_budget = true;
        policy.corner_budget = true;
        let budget = repeat(&p, n, flip);
        let rows = budget.rows().unwrap();
        let tri = Triangle {
            size: SIZE,
            stride: 2560,
            ..INPUT
        };
        for i in 0..n {
            if i > 0 {
                policy.clear_pair(draws.len()).unwrap();
                for d in sampled::quad(clear) {
                    draws.push(BatchDraw {
                        program: clear,
                        triangle: Triangle {
                            points: d.triangle.points,
                            ..tri
                        },
                        uniforms: &[0., 1., 0., 1.],
                    });
                }
            }
            for points in TRI {
                draws.push(BatchDraw {
                    program: &p,
                    triangle: Triangle { points, ..tri },
                    uniforms: &[0.25; 12],
                });
            }
        }
        let mut plan = Plan::new(&draws).unwrap();
        plan.forward = policy;
        plan.depth = depth.then_some(DepthInfo {
            format: crate::DepthFormat::D24S8,
            offset: 0,
            layout: crate::StorageLayout::Linear,
            mapping: mapping(6),
            stride: 2560,
            depth: 1.,
            stencil: 0,
        });
        plan.secondary = vec![None; draws.len()];
        for i in 0..draws.len() {
            if plan.forward.clear(i) {
                plan.states[i] = RectClear {
                    color_mask: 15,
                    depth: depth.then_some(0.75),
                    ..Default::default()
                }
                .state(depth)
                .unwrap();
            } else {
                plan.states[i].uv = Some([[0., 0.], [0., 1.], [1., 1.]]);
                plan.states[i].flip_y = flip && i % 2 == 1;
                plan.textures[i] = Some(a);
                plan.secondary[i] = Some(&b);
            }
        }
        plan.link_blends().unwrap();
        let mut packet = plan.encode(va, 0x209).unwrap();
        assert!(plan.graph(&packet, maps).is_err());
        plan.forward.bands = Some(budget);
        let mut maps = maps;
        let unbanded = packet;
        let bytes = plan.heap_bytes().unwrap();
        assert_eq!(
            bytes,
            if n == 24 {
                4 * HEAP_BYTES
            } else {
                2 * HEAP_BYTES
            }
        );
        maps[3].size = u64::from(bytes);
        packet = plan.encode(va, 0x209).unwrap();
        assert!(plan.graph(&packet, maps).is_err());
        let stride = plan.fragment_bytes();
        let mut first = Vec::new();
        for i in 0..rows.jobs() {
            let offset = i * stride as u32;
            let gpu = maps[1].gpu_va + u64::from(offset);
            let mut band = packet.fragment[..stride].to_vec();
            rows.bind_at(i, maps[1].gpu_va, gpu, &mut band).unwrap();
            if i == 0 {
                first = band.clone();
                // No copy may retain the old cursor, even when an
                // equally short BO has been supplied along with it.
                let mut short = maps;
                short[3].size = HEAP_BYTES.into();
                assert!(plan.graph_at(&unbanded, short, offset, &band).is_err());
                assert!(plan.graph_at(&unbanded, maps, offset, &band).is_err());
                assert!(plan.graph_at(&packet, short, offset, &band).is_err());
                for at in [1284, 1296, 1304] {
                    packet.draws[0][at] ^= 1;
                    assert!(plan.graph_at(&packet, maps, offset, &band).is_err());
                    packet.draws[0][at] ^= 1;
                }
            }
            let (space, vt, fs) = plan.graph_at(&packet, maps, offset, &band).unwrap();
            assert_eq!(space.check(&vt).unwrap().handles(), [1, 3, 4, 7, 8]);
            let handles = space.check(&fs).unwrap();
            assert_eq!(handles.jc(), gpu);
            assert!(handles.handles().ends_with(&[7, 8]));
            let lo = u32::from_le_bytes(band[32..36].try_into().unwrap());
            let hi = u32::from_le_bytes(band[36..40].try_into().unwrap());
            assert_eq!(lo, (i * span) << 16);
            assert_eq!(hi, 39 | (((i + 1) * span).min(30) - 1) << 16);
            for bad in [offset + 1, offset + stride as u32] {
                assert!(plan.graph_at(&packet, maps, bad, &band).is_err());
            }
            assert!(
                plan.graph_at(&packet, maps, offset, &band[..stride - 1])
                    .is_err()
            );
            for at in 0..stride {
                band[at] ^= 1;
                assert!(
                    plan.verify_band(budget, maps, offset, &band).is_err(),
                    "job {i} byte {at}"
                );
                band[at] ^= 1;
            }
        }
        let reject =
            |plan: &Plan<'_>, p: &Packet| assert!(plan.graph_at(p, maps, 0, &first).is_err());
        let mut short = maps;
        short[1].size = stride as u64 * u64::from(rows.jobs()) - 1;
        assert!(plan.graph_at(&packet, short, 0, &first).is_err());
        plan.forward.bound_work = false;
        reject(&plan, &packet);
        plan.forward.bound_work = true;
        plan.forward.corner_budget = false;
        reject(&plan, &packet);
        plan.forward.corner_budget = true;
        plan.forward.clip_budget = false;
        reject(&plan, &packet);
        plan.forward.clip_budget = true;
        plan.forward.bands = Some(repeat(&p, n - 1, flip));
        reject(&plan, &packet);
        plan.forward.bands = Some(budget);
        plan.states[2].flip_y = true;
        reject(&plan, &packet);
        plan.states[2].flip_y = false;
        plan.states[2].viewport = Some([0, 0, 640, 480]);
        reject(&plan, &packet);
        plan.states[2].viewport = None;
        packet.fragment[32] ^= 1;
        reject(&plan, &packet);
        packet.fragment[32] ^= 1;
        for i in [0, 2, draws.len() - 1] {
            let words = 2 * draws[i].program.fragment_push_pairs() as usize;
            for at in (0..6)
                .map(|v| 968 + 16 * (v / 2) + 4 * (v % 2))
                .chain((0..words).map(|j| triangle::FS_PUSH + 4 * j))
                .chain([529, 960, triangle::VS_PUSH + 4 * 2])
            {
                packet.draws[i][at] ^= 8;
                reject(&plan, &packet);
                packet.draws[i][at] ^= 8;
            }
        }
        assert!(plan.graph_at(&packet, maps, 0, &first).is_ok());
    }
}
