use super::*;
use crate::{
    BlendMode, Occlusion, RectClear,
    submit::faults,
    triangle::{occlusion::Batch, pass},
};
use forward::Policy;
use g31_bifrost::raster::ForwardPixels;

fn verify(plan: &Plan<'_>, p: &Packet) -> io::Result<[Vec<u32>; 2]> {
    let mut maps = map();
    maps[0].size = 65536;
    maps[2].size = 65536;
    let (s, a, b) = plan.graph(p, maps)?;
    Ok([
        s.check(&a).map_err(io::Error::other)?.handles().to_vec(),
        s.check(&b).map_err(io::Error::other)?.handles().to_vec(),
    ])
}

#[test]
fn opaque_pairs_and_interleaved_clear_keep_all_jobs_and_depth_updates() {
    let p = pair::paired_program();
    let a = pair::trilinear(6);
    let b = pair::trilinear(7);
    let clear = pass::clear_shader().unwrap();
    let target = DepthInfo {
        format: crate::DepthFormat::D24S8,
        offset: 0,
        layout: crate::StorageLayout::Linear,
        mapping: Mapping {
            handle: 8,
            generation: 8,
            reservation: 8,
            gpu_va: 0x0a000000,
            ..map()[4]
        },
        stride: 256,
        depth: 1.,
        stencil: 17,
    };
    let quad = crate::triangle::sampled::quad(&p);
    let mid = BatchDraw {
        program: clear,
        triangle: quad[0].triangle,
        uniforms: &[1., 0., 1., 1.],
    };
    let draws = [
        quad[0],
        quad[1],
        mid,
        BatchDraw {
            triangle: quad[1].triangle,
            ..mid
        },
        quad[0],
        quad[1],
    ];
    for depth in [None, Some(0.75)] {
        for stencil in [None, Some((0x59, 255))] {
            let mut plan = Plan::new(&draws).unwrap();
            plan.depth = Some(target);
            plan.secondary = vec![None; draws.len()];
            for i in [0, 1, 4, 5] {
                plan.textures[i] = Some(a);
                plan.secondary[i] = Some(&b);
                plan.states[i].uv = Some([[0., 0.], [1., 0.], [0., 1.]]);
            }
            let state = RectClear {
                color_mask: 15,
                depth,
                stencil,
                ..Default::default()
            }
            .state(true)
            .unwrap();
            plan.states[2..4].fill(state);
            plan.link_blends().unwrap();
            let mut before = plan.encode(BASE, 0x209).unwrap();
            let pins = verify(&plan, &before).unwrap();
            assert_eq!(pins, [vec![1, 3, 4, 6, 7], vec![1, 2, 3, 4, 5, 6, 7, 8]]);
            // Clear provenance survives even with FPK off. Both triangles
            // must retain the exact stencil state for both face directions.
            plan.forward.clear_pair(2).unwrap();
            assert_eq!(verify(&plan, &before).unwrap(), pins);
            for at in [2, 3] {
                for byte in [548, 549, 550, 552, 556] {
                    before.draws[at][byte] ^= 1;
                    assert!(verify(&plan, &before).is_err(), "slot={at} byte={byte}");
                    before.draws[at][byte] ^= 1;
                }
            }
            plan.forward = Policy::new(true);
            if depth.is_some() && stencil.is_none() {
                // Opaque depth draw without clear provenance gets OpaqueDepth, not Clear.
                assert_eq!(plan.forward_pixels(2), ForwardPixels::OpaqueDepth);
            } else if stencil.is_some() {
                assert_eq!(plan.forward_pixels(2), ForwardPixels::BeKilled);
            }
            plan.forward.clear_pair(2).unwrap();
            let mut after = plan.encode(BASE, 0x209).unwrap();
            assert_eq!(verify(&plan, &after).unwrap(), pins);
            assert_eq!(before.fragment, after.fragment);
            assert_eq!(after.draws.len(), 6);
            for (i, original) in before.draws.iter().enumerate() {
                let mut expected = *original;
                // Retain helper lanes for implicit texture LOD even with
                // forward killing disabled. Clear shaders don't sample.
                let sampled = i != 2 && i != 3;
                assert_eq!(
                    ptr(&expected, 528) as u32,
                    if sampled { 0x2a00 } else { 0x2200 }
                );
                let bits = if i == 2 || i == 3 {
                    0x0008_2200u32
                } else {
                    0x0018_2a00
                };
                expected[528..532].copy_from_slice(&bits.to_le_bytes());
                assert_eq!(after.draws[i], expected);
            }
            for at in [0, 2] {
                for bit in 0..32 {
                    after.draws[at][528 + bit / 8] ^= 1 << (bit % 8);
                    assert!(verify(&plan, &after).is_err(), "slot={at} bit={bit}");
                    after.draws[at][528 + bit / 8] ^= 1 << (bit % 8);
                }
                for (byte, mask) in [
                    (321, 4),
                    (424, 1),
                    (544, 1),
                    (547, 8),
                    (548, 1),
                    (550, 2),
                    (552, 1),
                    (556, 1),
                    (576, 1),
                    (583, 16),
                ] {
                    after.draws[at][byte] ^= mask;
                    assert!(verify(&plan, &after).is_err(), "slot={at} byte={byte}");
                    after.draws[at][byte] ^= mask;
                }
            }
            plan.forward = Policy::default();
            assert!(verify(&plan, &after).is_err());
        }
    }
}

#[test]
fn view_selection_is_local_and_preserved_by_both_device_decorators() {
    let d = faults::fixture();
    let encoder = crate::BatchEncoder::shared().unwrap();
    let pool = BatchPool::new();
    let f = d.with_forward_pixel_kill();
    for copy in [
        f.clone()
            .with_batch_encoder(&encoder)
            .with_batch_pool(&pool),
        d.with_batch_pool(&pool)
            .with_batch_encoder(&encoder)
            .with_forward_pixel_kill(),
    ] {
        assert_eq!(copy.id(), d.id());
        assert!(copy.1.forward_pixels && copy.1.encoder.is_some() && copy.1.pool.is_some());
    }
    assert!(!d.1.forward_pixels);
}

#[test]
fn no_permission_leaks_to_queried_passes_alpha_or_unsupported_jobs() {
    let d = faults::fixture();
    let q = Occlusion::inert(&d, 33);
    let p = gradient().unwrap();
    let base = BatchDraw {
        program: &p,
        triangle: INPUT,
        uniforms: &[1.; 6],
    };
    let raster = [None, Some(&q)].map(|occlusion| RasterDraw {
        extra: None,
        occlusion,
        texture: None,
        state: RasterState::default(),
        draw: base,
    });
    let draws = raster.map(|r| r.draw);
    let mut plan = Plan::new(&draws).unwrap();
    plan.forward = Policy::new(true);
    assert_eq!(plan.forward_pixels(0), ForwardPixels::Replace);
    plan.states[1].blend = BlendMode::SrcAlpha;
    assert_eq!(plan.forward_pixels(1), ForwardPixels::BeKilled);
    plan.mode = SampleMode::Resolve4;
    assert_eq!(plan.forward_pixels(0), ForwardPixels::Disabled);
    plan.mode = SampleMode::Single;
    plan.suballocated = true;
    assert_eq!(plan.forward_pixels(0), ForwardPixels::Disabled);
    plan.suballocated = false;
    plan.queries = Batch::capture(&d, &raster).unwrap();
    let mut packet = plan.encode(BASE, 0x209).unwrap();
    let mut maps = map();
    for m in &mut maps {
        m.file = d.id();
    }
    let (s, v, f) = plan.graph(&packet, maps).unwrap();
    assert_eq!(s.check(&v).unwrap().handles(), [1, 3, 4, 33]);
    assert_eq!(s.check(&f).unwrap().handles(), [1, 2, 3, 4, 5, 33]);
    for i in 0..draws.len() {
        assert_eq!(ptr(&packet.draws[i], 528) as u32, 0x2200);
        packet.draws[i][530] ^= 8;
        assert!(plan.graph(&packet, maps).is_err());
        packet.draws[i][530] ^= 8;
    }
}

#[test]
fn clear_provenance_cannot_escape_its_own_two_triangles() {
    let p = pass::clear_shader().unwrap();
    let draws = vec![
        BatchDraw {
            program: p,
            triangle: INPUT,
            uniforms: &[1.; 4]
        };
        input::MAX_BATCH_DRAWS
    ];
    let mut plan = Plan::new(&draws).unwrap();
    plan.forward = Policy::new(true);
    for first in [63, 1022] {
        plan.forward.clear_pair(first).unwrap();
    }
    for bad in [1023, 1024, usize::MAX] {
        assert!(plan.forward.clear_pair(bad).is_err());
    }
    for i in 0..draws.len() {
        assert_eq!(
            plan.forward_pixels(i),
            if matches!(i, 63 | 64 | 1022 | 1023) {
                ForwardPixels::Clear
            } else {
                ForwardPixels::Replace
            }
        );
    }
}

#[test]
fn a_shader_that_discards_may_be_killed_and_a_depth_restore_may_not() {
    use g31_compiler::graphics::{compile_shader, depth_restore, link};
    let vs = compile_shader(
        ShaderStage::Vertex,
        "#version 300 es\nin vec2 pos;void main(){gl_Position=vec4(pos,0.0,1.0);}",
    )
    .unwrap();
    let fs=compile_shader(ShaderStage::Fragment,"#version 300 es\nprecision highp float;uniform float opacity;out vec4 c;void main(){if(opacity<0.5)discard;c=vec4(opacity);}").unwrap();
    let p = link(&vs, &fs).unwrap();
    let draws = [BatchDraw {
        program: &p,
        triangle: INPUT,
        uniforms: &[1.],
    }];
    let mut plan = Plan::new(&draws).unwrap();
    let data = plan.encode(BASE, 0x209).unwrap();
    assert_eq!(ptr(&data.draws[0], 528) as u32, 0x01e12200);
    verify(&plan, &data).unwrap();
    plan.forward = Policy::new(true);
    assert_eq!(plan.forward_pixels(0), ForwardPixels::Discard);
    assert!(verify(&plan, &data).is_err());
    let mut data = plan.encode(BASE, 0x209).unwrap();
    assert_eq!(ptr(&data.draws[0], 528) as u32, 0x01512200);
    verify(&plan, &data).unwrap();
    for bit in 0..32 {
        data.draws[0][528 + bit / 8] ^= 1 << (bit % 8);
        assert!(verify(&plan, &data).is_err(), "bit={bit}");
        data.draws[0][528 + bit / 8] ^= 1 << (bit % 8);
    }
    let restore = depth_restore().unwrap();
    let raw = crate::triangle::sampled::quad(&restore);
    let mut plan = Plan::new(&raw).unwrap();
    plan.forward = Policy::new(true);
    assert_eq!(plan.forward_pixels(0), ForwardPixels::Disabled);
}
