//! Exercise the real linked shaders, tiler chain, descriptor bytes and
//! separate JS1/JS0 validation graphs. No DRM file or GPU is opened.
use super::*;
use crate::{
    Sampler, SamplerParams,
    triangle::{
        pass::msaa::layer_state,
        raster::{Plane, TextureSource},
        sampled,
    },
};
use g31_bifrost::texture::Format;

mod draw;

const OFFSET: u32 = 192;
const LAYER: u64 = 256 * 64;
const SRC_OFFSET: u32 = 128;
const SRC_STEP: u32 = 320 * 64;

fn mapping(handle: u32, size: u64) -> Mapping {
    Mapping {
        handle,
        generation: u64::from(handle),
        reservation: u64::from(handle),
        gpu_va: u64::from(handle + 1) << 24,
        size,
        ..map()[0]
    }
}
fn view(i: usize, depth: bool) -> TextureInfo {
    let index = i as u32;
    TextureInfo {
        mapping: mapping(10 + 4 * u32::from(depth) + index, 4096),
        size: [64; 2],
        levels: 1,
        srgb: false,
        clamped: false,
        sampler: Sampler::NEAREST,
        params: SamplerParams::default(),
        source: TextureSource::Plane(Plane {
            mapping: mapping(8 + u32::from(depth), u64::from(SRC_OFFSET + 4 * SRC_STEP)),
            depth_pair: depth,
            layout: crate::StorageLayout::Linear,
            stride: 320,
            offset: SRC_OFFSET + index * SRC_STEP,
            format: if depth { Format::Rgba8 } else { Format::Bgra8 },
        }),
    }
}
fn mappings(planes: u32) -> [Mapping; 5] {
    let mut m = map();
    m[0].size = 64 << 10;
    m[4].size = u64::from(OFFSET) + u64::from(planes) * LAYER;
    m
}
fn valid(plan: &Plan<'_>, packet: &Packet, maps: [Mapping; 5]) -> bool {
    plan.graph(packet, maps)
        .is_ok_and(|(s, vt, fs)| s.check(&vt).is_ok() && s.check(&fs).is_ok())
}
fn word(dst: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(dst[at..at + 4].try_into().unwrap())
}
fn configure(plan: &mut Plan<'_>, depth: bool) {
    let groups = if depth { 8 } else { 4 };
    for i in 0..groups {
        let zs = i >= 4;
        let texture = view(i % 4, zs);
        let bytes = texture.descriptor().unwrap();
        let table = if zs { 128 } else { 64 };
        assert_eq!(ptr(&bytes, 16), texture.mapping.gpu_va + table as u64);
        if zs {
            assert_eq!(ptr(&bytes, 48), ptr(&bytes, 16));
            assert_eq!(&bytes[64..96], &bytes[96..128]);
        }
        let plane = texture.plane().unwrap();
        assert_eq!(
            ptr(&bytes, table),
            plane.mapping.gpu_va + u64::from(plane.offset)
        );
        assert_eq!(word(&bytes, table + 8), 320);
        for index in [2 * i, 2 * i + 1] {
            plan.states[index] = layer_state(i % 4, zs);
            plan.textures[index] = Some(texture);
        }
    }
    plan.output_offset = OFFSET;
}

#[test]
fn external_spirv_vertices_follow_layer_restores_but_do_not_inherit_their_coverage() {
    let words = |src: &[u8]| {
        src.as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect::<Vec<_>>()
    };
    let vs = words(include_bytes!(
        "../../../../../compiler/tests/shaders/vulkan-named.vert.spv"
    ));
    let fs = words(include_bytes!(
        "../../../../../compiler/tests/shaders/vulkan-named.frag.spv"
    ));
    let program = g31_compiler::graphics::link_spirv(&vs, "draw", &fs, "paint").unwrap();
    crate::triangle::vertices::validate_shader(&program).unwrap();
    let copy = sampled::program().unwrap();
    let maps = mappings(4);
    let vertex = mapping(6, 168);
    for keep in [true, false] {
        let mut draws = if keep {
            sampled::quad(&copy).repeat(4)
        } else {
            vec![]
        };
        let base = draws.len();
        draws.extend(
            [BatchDraw {
                program: &program,
                triangle: INPUT,
                uniforms: &[],
            }; 2],
        );
        let mut plan = Plan::new(&draws).unwrap();
        plan.mode = SampleMode::Layered4;
        plan.output_offset = OFFSET;
        if keep {
            configure(&mut plan, false);
        }
        plan.stream = Some(Stream::with_mode(vertex, maps[4], 60, 20, 6, keep, plan.mode).unwrap());
        for (mask, alpha) in [(0, false), (5, true), (15, false)] {
            plan.states[base..].fill(RasterState {
                sample_mask: mask,
                alpha_to_coverage: alpha,
                ..Default::default()
            });
            let mut image = plan.encode(BASE, 0x809).unwrap();
            let (space, vt, fs) = plan.graph(&image, maps).unwrap();
            let vt = space.check(&vt).unwrap();
            let fs = space.check(&fs).unwrap();
            assert!(vt.handles().contains(&6));
            assert!(!fs.handles().contains(&6));
            for handle in [8, 10, 11, 12, 13] {
                assert_eq!(vt.handles().contains(&handle), keep);
                assert_eq!(fs.handles().contains(&handle), keep);
            }
            for (i, g) in image.draws.iter().enumerate() {
                let expected = if i < base { 1 << (i / 2) } else { mask };
                assert_eq!(word(g, 544) & 0x7ffff, 0x10000 | u32::from(expected));
                assert_eq!((word(g, 548) >> 17) & 1, u32::from(alpha && i >= base));
                if i >= base {
                    let position = (ptr(g, 768) & !63) + u64::from(word(g, 836));
                    assert_eq!(position, vertex.gpu_va + 60 + 60 * (i - base) as u64);
                    assert_eq!(word(g, 776), 20);
                }
            }
            for (job, field, bit) in [
                (base, 768, 64),
                (base + 1, 836, 4),
                (base, 544, 2),
                (base + 1, 550, 2),
            ] {
                image.draws[job][field] ^= bit;
                assert!(!valid(&plan, &image, maps));
                image.draws[job][field] ^= bit;
            }
        }
    }
}

#[test]
fn one_triangle_reads_all_four_color_planes_and_writes_one_plane() {
    use crate::triangle::pass::msaa::average;
    for fast in [false, true] {
        let p = average::compile(fast).unwrap();
        assert_eq!(p.sampler_count(), 4);
        assert_eq!(p.interpolator_count(), 0);
        assert_eq!(p.position_components(), 2);
        let draws = [BatchDraw {
            program: &p,
            uniforms: &[],
            triangle: average::triangle(INPUT.size, INPUT.stride),
        }];
        let mut plan = Plan::new(&draws).unwrap();
        let mut views = [view(0, false); g31_bifrost::texture::pair::MAX_MULTI_SAMPLERS];
        for (i, slot) in views[..4].iter_mut().enumerate() {
            *slot = view(i, false);
        }
        plan.textures[0] = Some(views[0]);
        plan.multi_textures = vec![Some((views, 4))];
        plan.output_offset = OFFSET;
        let mut maps = mappings(1);
        maps[2].size = plan.code_bytes.max(4096).next_power_of_two() as u64;
        let packet = plan.encode(BASE, 0x809).unwrap();
        assert_eq!(packet.draws.len(), 1);
        assert_eq!(word(&packet.draws[0], 520), 0x40004);
        assert_eq!(ptr(&packet.fragment, 224), BASE.target + u64::from(OFFSET));
        assert_eq!((word(&packet.fragment, 196) >> 12) & 3, 0);
        let (space, vt, fs) = plan.graph(&packet, maps).unwrap();
        for handles in [space.check(&vt).unwrap(), space.check(&fs).unwrap()] {
            for id in [8, 10, 11, 12, 13] {
                assert!(handles.handles().contains(&id));
            }
        }
        maps[4].size -= 1;
        assert!(!valid(&plan, &packet, maps));
        maps[4].size += 1;
        plan.multi_textures[0].as_mut().unwrap().1 = 3;
        assert!(!valid(&plan, &packet, maps));
        plan.multi_textures[0].as_mut().unwrap().1 = 4;
        plan.secondary = vec![Some(&views[1])];
        assert!(!valid(&plan, &packet, maps));
        plan.secondary.clear();
        let last = &mut plan.multi_textures[0].as_mut().unwrap().0[3];
        let TextureSource::Plane(ref mut plane) = last.source else {
            unreachable!()
        };
        plane.mapping.size -= 1;
        assert!(!valid(&plan, &packet, maps));
    }
}

#[test]
fn four_masked_views_feed_either_native_resolve_or_layered_store() {
    let copy = sampled::program().unwrap();
    let draws = sampled::quad(&copy).repeat(4);
    let mut plan = Plan::new(&draws).unwrap();
    configure(&mut plan, false);
    for (mode, planes, store) in [(SampleMode::Layered4, 4, 3), (SampleMode::Resolve4, 1, 1)] {
        plan.mode = mode;
        let mut image = plan.encode(BASE, 0x809).unwrap();
        let maps = mappings(planes);
        let (space, vt, fs) = plan.graph(&image, maps).unwrap();
        assert_eq!(
            space.check(&vt).unwrap().handles(),
            &[1, 3, 4, 8, 10, 11, 12, 13]
        );
        assert_eq!(
            space.check(&fs).unwrap().handles(),
            &[1, 2, 3, 4, 5, 8, 10, 11, 12, 13]
        );
        assert_eq!(ptr(&image.fragment, 224), BASE.target + u64::from(OFFSET));
        assert_eq!(ptr(&image.fragment, 232), LAYER << 32 | 256);
        assert_eq!((word(&image.fragment, 196) >> 12) & 3, store);
        assert_eq!(word(&image.fragment, 108) & 63, 0x12);
        assert_eq!((word(&image.draws[0], triangle::CONTEXT + 8) >> 13) & 7, 2);
        for (i, job) in image.draws.iter().enumerate() {
            assert_eq!(word(job, 544) & 0x7ffff, 0x10000 | (1 << (i / 2)));
            assert_eq!(ptr(job, 352), view(i / 2, false).mapping.gpu_va);
            assert_eq!(ptr(job, 264), BASE.geometry + triangle::CONTEXT as u64);
        }
        let mut short = maps;
        short[4].size -= 1;
        assert!(!valid(&plan, &image, short));
        if mode == SampleMode::Layered4 {
            assert!(!valid(&plan, &image, mappings(1)));
        }
        for (at, bit) in [
            (108, 1),
            (110, 8),
            (197, 0x10),
            (224, 64),
            (236, 64),
            (256, 1),
        ] {
            image.fragment[at] ^= bit;
            assert!(!valid(&plan, &image, maps), "fragment field {at}");
            image.fragment[at] ^= bit;
        }
        for (draw, at, bit) in [
            (0, triangle::CONTEXT + 9, 0x40),
            (1, 544, 2),
            (7, 550, 2),
            (6, 352, 64),
        ] {
            image.draws[draw][at] ^= bit;
            assert!(!valid(&plan, &image, maps), "draw {draw}, field {at}");
            image.draws[draw][at] ^= bit;
        }
        assert!(valid(&plan, &image, maps));
    }
}

#[test]
fn scissored_partial_clear_uses_all_samples_after_coverage_limited_geometry() {
    let program = crate::triangle::pass::clear_shader().unwrap();
    let patch = crate::RectClear {
        color_mask: 5,
        scissor: Some([3, 7, 32, 11]),
        depth: Some(0.25),
        stencil: Some((0xab, 0xf0)),
        ..Default::default()
    };
    let draws = sampled::quad(program)
        .map(|d| BatchDraw {
            uniforms: &[0., 1., 0.5, 0.5],
            ..d
        })
        .repeat(2);
    let mut plan = Plan::new(&draws).unwrap();
    plan.mode = SampleMode::Layered4;
    plan.depth = Some(DepthInfo {
        format: crate::DepthFormat::D24S8,
        offset: 0,
        layout: crate::StorageLayout::Linear,
        mapping: mapping(6, LAYER * 4),
        stride: 256,
        depth: 1.0,
        stencil: 0,
    });
    plan.states[..2].fill(RasterState {
        sample_mask: 2,
        alpha_to_coverage: true,
        ..Default::default()
    });
    plan.states[2..].fill(patch.state(true).unwrap());
    let mut image = plan.encode(BASE, 0x809).unwrap();
    assert!(valid(&plan, &image, mappings(4)));
    for g in &image.draws[..2] {
        assert_eq!(word(g, 544) & 0x7ffff, 0x10002);
        assert_eq!((word(g, 548) >> 17) & 1, 1);
    }
    for g in &image.draws[2..] {
        assert_eq!(word(g, 544) & 0x7ffff, 0x1ffff);
        assert_eq!(word(g, 548), 0x1f0f0);
        assert_eq!(word(g, 580) >> 28, 5);
        assert_eq!(word(g, 728), 3 | (7 << 16));
        assert_eq!(word(g, 732), 34 | (17 << 16));
        assert_eq!(word(g, 720), 0.25f32.to_bits());
        assert_eq!(word(g, 724), 0.25f32.to_bits());
    }
    image.draws[1][550] ^= 2;
    assert!(!valid(&plan, &image, mappings(4)));
}

#[test]
fn general_spirv_layered_draws_keep_depth_and_source_over_coverage() {
    let words = |src: &[u8]| {
        src.as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect::<Vec<_>>()
    };
    let vs = words(include_bytes!(
        "../../../../../compiler/tests/shaders/vulkan.vert.spv"
    ));
    let fs = words(include_bytes!(
        "../../../../../compiler/tests/shaders/vulkan.frag.spv"
    ));
    let program = g31_compiler::graphics::link_spirv_general(&vs, "main", &fs, "main")
        .unwrap()
        .program;
    let uniforms = vec![0.0; program.uniform_words()];
    let draws = [BatchDraw {
        triangle: INPUT,
        program: &program,
        uniforms: &uniforms,
    }; 2];
    let mut plan = Plan::new(&draws).unwrap();
    plan.mode = SampleMode::Layered4;
    plan.output_offset = OFFSET;
    plan.depth = Some(DepthInfo {
        format: crate::DepthFormat::D24S8,
        mapping: mapping(6, 4 * LAYER),
        offset: 0,
        stride: 256,
        depth: 1.0,
        stencil: 0,
        layout: crate::StorageLayout::Linear,
    });
    for (i, state) in plan.states.iter_mut().enumerate() {
        state.sample_mask = if i == 0 { 15 } else { 5 };
        state.depth = Some(crate::DepthTest {
            compare: crate::Compare::Less,
            write: i == 0,
        });
        if i != 0 {
            state.blend = crate::BlendMode::SrcOver;
        }
    }
    plan.link_blends().unwrap();
    let image = plan.encode(BASE, 0x809).unwrap();
    let mut maps = mappings(4);
    maps[2].size = plan.code_bytes.max(4096).next_power_of_two() as u64;
    let (space, vt, fs) = plan.graph(&image, maps).unwrap();
    space.check(&vt).unwrap();
    space.check(&fs).unwrap();
    assert_eq!(word(&image.draws[0], 544) & 0x7ffff, 0x1000f);
    assert_eq!(word(&image.draws[1], 544) & 0x7ffff, 0x10005);
    assert_ne!(word(&image.draws[0], 580), word(&image.draws[1], 580));

    // Four tile samples, one color writeback plane and no D24S8 store.
    // The shader, mask, blend and depth-test descriptors are unchanged.
    plan.mode = SampleMode::Resolve4;
    plan.store_zs = false;
    let mut resolved = plan.encode(BASE, 0x809).unwrap();
    maps[4].size = u64::from(OFFSET) + LAYER;
    let (space, vt, fs) = plan.graph(&resolved, maps).unwrap();
    space.check(&vt).unwrap();
    let fs = space.check(&fs).unwrap();
    assert!(fs.handles().contains(&5));
    assert!(!fs.handles().contains(&6));
    assert_eq!(plan.fragment_bytes(), CLEAR_BYTES);
    assert_eq!(ptr(&resolved.fragment, 40) & 63, 1);
    assert_eq!((word(&resolved.fragment, 196) >> 12) & 3, 1);
    // In-tile Z/S only: D24 internal format, no Z write-back without a ZS extension.
    assert_eq!(word(&resolved.fragment, 112), 1 << 16);
    assert_eq!(word(&resolved.fragment, 116), 1.0f32.to_bits());
    for (a, b) in resolved.draws.iter().zip(&image.draws) {
        assert_eq!(&a[544..592], &b[544..592]);
    }
    for (at, mask) in [(40, 2), (114, 32), (116, 64), (197, 16), (224, 64)] {
        resolved.fragment[at] ^= mask;
        assert!(!valid(&plan, &resolved, maps));
        resolved.fragment[at] ^= mask;
    }
    maps[4].size -= 1;
    assert!(!valid(&plan, &resolved, maps));
    plan.color_layout = crate::StorageLayout::AfbcColor;
    plan.output_offset = 0;
    plan.output_bytes = u64::from(
        g31_bifrost::afbc_tiled_layout(INPUT.size, 4)
            .unwrap()
            .total_bytes,
    );
    maps[4].size = plan.output_bytes;
    let afbc = plan.encode(BASE, 0x809).unwrap();
    assert!(valid(&plan, &afbc, maps));
    assert_eq!((word(&afbc.fragment, 196) >> 12) & 3, 1);
    assert_eq!(ptr(&afbc.fragment, 208), BASE.target);
    plan.depth.as_mut().unwrap().mapping.size -= 1;
    assert!(!valid(&plan, &afbc, maps));
}

#[test]
fn layered_d24s8_and_color_offsets_cover_all_four_planes() {
    let copy = sampled::program().unwrap();
    let draws = sampled::quad(&copy).repeat(4);
    let mut plan = Plan::new(&draws).unwrap();
    configure(&mut plan, false);
    plan.mode = SampleMode::Layered4;
    let depth = DepthInfo {
        format: crate::DepthFormat::D24S8,
        mapping: mapping(6, 192 + 4 * 384 * 64),
        offset: 192,
        stride: 384,
        depth: 1.0,
        stencil: 0,
        layout: crate::StorageLayout::Linear,
    };
    plan.depth = Some(depth);
    let mut image = plan.encode(BASE, 0x809).unwrap();
    let maps = mappings(4);
    assert!(valid(&plan, &image, maps));
    assert_eq!(ptr(&image.fragment, 208), depth.mapping.gpu_va + 192);
    assert_eq!(ptr(&image.fragment, 288), BASE.target + u64::from(OFFSET));
    image.fragment[208] ^= 64;
    assert!(!valid(&plan, &image, maps));
    image.fragment[208] ^= 64;
    for offset in [1, 256, u32::MAX] {
        plan.depth = Some(DepthInfo { offset, ..depth });
        assert!(plan.encode(BASE, 0x809).is_err());
        assert!(!valid(&plan, &image, maps));
    }
    plan.depth = Some(depth);
    plan.depth.as_mut().unwrap().mapping.size -= 1;
    assert!(plan.encode(BASE, 0x809).is_err());
    assert!(!valid(&plan, &image, maps));
}

#[test]
fn layered_d24s8_restore_and_color_survive_the_same_pass() {
    let copy = sampled::program().unwrap();
    let zs = g31_compiler::graphics::depth_restore().unwrap();
    let mut draws = sampled::quad(&copy).repeat(4);
    draws.extend(sampled::quad(&zs).repeat(4));
    let mut plan = Plan::new(&draws).unwrap();
    configure(&mut plan, true);
    plan.mode = SampleMode::Layered4;
    plan.order = StoreOrder::Bgra;
    plan.depth = Some(DepthInfo {
        format: crate::DepthFormat::D24S8,
        offset: 0,
        layout: crate::StorageLayout::Linear,
        mapping: mapping(6, 384 * 64 * 4),
        stride: 384,
        depth: 0.5,
        stencil: 19,
    });
    let mut image = plan.encode(BASE, 0x809).unwrap();
    let maps = mappings(4);
    let (space, vt, fs) = plan.graph(&image, maps).unwrap();
    assert_eq!(
        space.check(&vt).unwrap().handles(),
        &[1, 3, 4, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
    );
    assert_eq!(
        space.check(&fs).unwrap().handles(),
        &[1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
    );
    assert_eq!((word(&image.fragment, 204) >> 8) & 3, 3);
    assert_eq!(ptr(&image.fragment, 216), ((384 * 64) << 32) | 384);
    assert_eq!(ptr(&image.fragment, 296), LAYER << 32 | 256);
    assert_eq!(word(&image.fragment, 260), 0x860ab299);
    for (i, job) in image.draws[8..].iter().enumerate() {
        assert_eq!(word(job, 544) & 0x7ffff, 0x10000 | (1 << (i / 2)));
        assert_eq!(word(job, 520), 0x20001);
        assert_eq!((word(job, 528) >> 21) & 0xf, 0xf);
        assert_eq!(ptr(job, 352), view(i / 2, true).mapping.gpu_va);
    }
    for (at, bit) in [
        (205, 1),
        (208, 64),
        (216, 64),
        (220, 64),
        (261, 0x20),
        (300, 64),
    ] {
        image.fragment[at] ^= bit;
        assert!(!valid(&plan, &image, maps), "fragment field {at}");
        image.fragment[at] ^= bit;
    }
    plan.depth.as_mut().unwrap().mapping.size -= 1;
    assert!(!valid(&plan, &image, maps));
    assert!(plan.encode(BASE, 0x809).is_err());
    plan.depth.as_mut().unwrap().mapping.size += 1;
    for mask in [0, 3, 16, 0xffff] {
        plan.states[8].sample_mask = mask;
        assert!(plan.encode(BASE, 0x809).is_err());
    }
    plan.states[8] = layer_state(0, true);
    let mut changed = view(3, true);
    let TextureSource::Plane(ref mut last) = changed.source else {
        unreachable!()
    };
    last.mapping.size -= 1;
    plan.textures[15] = Some(changed);
    assert!(!valid(&plan, &image, maps));
    plan.textures[15] = Some(view(3, true));
    assert!(valid(&plan, &image, maps));
    plan.depth.as_mut().unwrap().mapping = maps[4];
    assert!(!valid(&plan, &image, maps));
}

#[test]
fn unpacked_depths_load_and_store_cover_exact_suballocations() {
    use crate::{DepthFormat, StorageLayout, triangle::pass::depths};
    let formats = [
        (DepthFormat::D16, Format::Z16, 128, 0x24_0000, 0x421),
        (DepthFormat::D32F, Format::R32Float, 256, 0x26_0000, 0x42e),
        (
            DepthFormat::D32FS8,
            Format::Rg32Float,
            512,
            0x26_0063,
            0x42f,
        ),
    ];
    let both = [false, true].into_iter();
    for (fast, (depth, texels, stride, flags, code)) in
        both.flat_map(|fast| formats.map(|format| (fast, format)))
    {
        let stencil = if depth.has_stencil() { 99 } else { 0 };
        let bytes = u64::from(stride) * 64;
        let shader = depths::compile(None, fast).unwrap();
        let draws = sampled::quad(&shader);
        let mut plan = Plan::new(&draws).unwrap();
        plan.output_offset = OFFSET;
        let z = DepthInfo {
            format: depth,
            mapping: mapping(6, 192 + bytes),
            offset: 192,
            stride,
            depth: 0.625,
            stencil,
            layout: StorageLayout::Linear,
        };
        plan.depth = Some(z);
        let mut snapshot = view(0, false);
        let source = Plane {
            mapping: mapping(8, bytes),
            depth_pair: false,
            layout: StorageLayout::Linear,
            stride,
            offset: 0,
            format: texels,
        };
        snapshot.source = TextureSource::Plane(source);
        let header = snapshot.descriptor().unwrap();
        assert_eq!(ptr(&header, 64), source.mapping.gpu_va);
        assert_eq!(word(&header, 72), stride);
        plan.textures.fill(Some(snapshot));
        plan.states.fill(match depth.has_stencil() {
            true => RasterState::depth_restore(),
            false => RasterState::depth_only_restore(),
        });
        let mut maps = mappings(1);
        maps[2].size = plan.code_bytes.max(4096).next_power_of_two() as u64;
        let mut image = plan.encode(BASE, 0x809).unwrap();
        assert_eq!(word(&image.fragment, 112), flags);
        assert_eq!(word(&image.fragment, 116), z.depth.to_bits());
        assert_eq!(word(&image.fragment, 204), code);
        assert_eq!(ptr(&image.fragment, 208), z.mapping.gpu_va + 192);
        assert_eq!(ptr(&image.fragment, 216), (bytes << 32) | u64::from(stride));
        assert_eq!(ptr(&image.fragment, 288), BASE.target + u64::from(OFFSET));
        if !depth.has_stencil() {
            for g in &image.draws {
                assert_eq!(word(g, 520), 0x10001);
            }
        }
        let (space, vt, fs) = plan.graph(&image, maps).unwrap();
        for job in [space.check(&vt).unwrap(), space.check(&fs).unwrap()] {
            for id in [8, 10] {
                assert!(job.handles().contains(&id));
            }
        }
        for field in [112, 116, 204, 208, 216, 220] {
            image.fragment[field] ^= 1;
            assert!(!valid(&plan, &image, maps), "field {field}");
            image.fragment[field] ^= 1;
        }
        for bad in [
            DepthInfo { offset: 1, ..z },
            DepthInfo { offset: 256, ..z },
            DepthInfo {
                mapping: mapping(6, z.mapping.size - 1),
                ..z
            },
            DepthInfo {
                format: match depth {
                    DepthFormat::D16 => DepthFormat::D24S8,
                    _ => DepthFormat::D16,
                },
                stencil: 1,
                ..z
            },
            DepthInfo {
                stride: stride / 2,
                ..z
            },
            DepthInfo {
                format: match depth.has_stencil() {
                    true => DepthFormat::D32F,
                    false => depth,
                },
                stencil: 1,
                ..z
            },
            DepthInfo {
                layout: StorageLayout::UTiled,
                ..z
            },
            DepthInfo {
                layout: StorageLayout::AfbcDepth,
                ..z
            },
        ] {
            plan.depth = Some(bad);
            assert!(plan.encode(BASE, 0x809).is_err());
            assert!(!valid(&plan, &image, maps));
        }
        plan.depth = Some(z);
        for mode in [SampleMode::Layered4, SampleMode::Resolve4] {
            if depth != DepthFormat::D16 {
                continue;
            }
            plan.mode = mode;
            assert!(plan.encode(BASE, 0x809).is_err());
            assert!(!valid(&plan, &image, maps));
        }
        plan.mode = SampleMode::Single;
        snapshot.source = TextureSource::Plane(Plane {
            mapping: z.mapping,
            offset: z.offset,
            ..source
        });
        plan.textures.fill(Some(snapshot));
        assert!(!valid(&plan, &image, maps));
    }
}
