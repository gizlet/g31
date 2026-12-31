//! Native MRT packets with sparse shader outputs and independently pitched
//! storage. Check the actual JM images, including the shifted TLS descriptor.
use super::*;
use crate::{
    BlendMode,
    triangle::{
        mrt::{Batch, Frame, frame::Plane},
        sampled,
    },
};
use g31_compiler::graphics::{self, Stage as Shader};

fn word(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}
fn memory(handle: u32, size: u64) -> Mapping {
    Mapping {
        handle,
        generation: handle.into(),
        reservation: handle.into(),
        gpu_va: u64::from(handle + 1) << 24,
        size,
        ..map()[0]
    }
}
fn plane(handle: u32, slot: u32, mode: SampleMode) -> Plane {
    let stride = 256 + 64 * (slot % 3);
    let offset = 64 * (slot + 1);
    Plane {
        layout: crate::StorageLayout::Linear,
        mapping: memory(
            handle,
            u64::from(offset + 64 * stride * mode.color_planes()),
        ),
        offset,
        stride,
        bgra: !slot.is_multiple_of(2),
        opaque: false,
        format: crate::TargetFormat::Rgba8,
        clear: [3 + slot as u8, 17, 55, 239].into(),
    }
}
fn valid(plan: &Plan<'_>, packet: &Packet, maps: [Mapping; 5]) -> bool {
    plan.graph(packet, maps)
        .is_ok_and(|(space, a, b)| space.check(&a).is_ok() && space.check(&b).is_ok())
}
fn sparse() -> Program {
    let vs=graphics::compile_shader(Shader::Vertex,
        "#version 300 es\nlayout(location=0)in vec2 position;void main(){gl_Position=vec4(position,0.0,1.0);}").unwrap();
    let fs=graphics::compile_shader(Shader::Fragment,
        "#version 300 es\nprecision highp float;layout(location=1)out vec4 first;layout(location=7)out vec4 last;void main(){first=vec4(1.,0.,0.,1.);last=vec4(0.,1.,0.,0.5);}").unwrap();
    graphics::link(&vs, &fs).unwrap()
}

#[test]
fn sparse_outputs_use_one_geometry_record_and_one_fragment_job() {
    let program = sparse();
    assert_eq!(program.output_mask(), 0x82);
    for mode in [SampleMode::Single, SampleMode::Layered4] {
        let first = plane(5, 1, mode);
        let mut frame = Frame {
            extent: INPUT.size,
            count: 8,
            slots: [None; 8],
        };
        frame.slots[1] = Some(first);
        frame.slots[4] = Some(plane(6, 4, mode));
        frame.slots[7] = Some(plane(7, 7, mode));
        let mut blend = [BlendMode::Replace; 8];
        blend[1] = BlendMode::SrcOver;
        blend[7] = BlendMode::Additive;
        let mut masks = [15; 8];
        masks[7] = 5;
        let routes = frame.routes(program.output_mask(), masks, blend);
        let batch = Batch {
            frame,
            routes: vec![routes],
            extra: vec![],
            polygons: Default::default(),
        };
        let mut maps = map();
        maps[4] = first.mapping;
        let draws = [BatchDraw {
            program: &program,
            uniforms: &[],
            triangle: Triangle {
                stride: first.stride,
                ..INPUT
            },
        }];
        let mut plan = Plan::new(&draws).unwrap();
        plan.mode = mode;
        plan.output_offset = first.offset;
        plan.order = StoreOrder::Bgra;
        plan.depth = Some(DepthInfo {
            format: crate::DepthFormat::D24S8,
            offset: 0,
            layout: crate::StorageLayout::Linear,
            mapping: memory(8, 64 * 256 * u64::from(mode.color_planes())),
            stride: 256,
            depth: 0.125,
            stencil: 0x6d,
        });
        plan.mrt = Some(&batch);
        plan.states[0].alpha_to_one = true;
        let mut image = plan.encode(BASE, 0x809).unwrap();
        assert_eq!(image.draws.len(), 1);
        let (space, vt, fs) = plan.graph(&image, maps).unwrap();
        assert_eq!(space.check(&vt).unwrap().handles(), &[1, 3, 4]);
        assert_eq!(
            space.check(&fs).unwrap().handles(),
            &[1, 2, 3, 4, 5, 6, 7, 8]
        );
        let g = &image.draws[0];
        assert_eq!(ptr(g, 176), BASE.geometry + triangle::MRT_TLS as u64);
        assert_eq!(ptr(g, 432), ptr(g, 176));
        assert_eq!(word(g, 580 + 16), 0xf0d32503);
        assert_eq!(word(g, 580 + 7 * 16), 0x50932932);
        assert_eq!(
            (word(g, 576 + 7 * 16) >> 8) & 1,
            u32::from(mode == SampleMode::Layered4)
        );
        let f = &image.fragment;
        assert_eq!(ptr(f, 40), BASE.fragment + 64 + 31);
        assert_eq!(ptr(f, 80), BASE.fragment + 768);
        assert_eq!(ptr(f, 208), memory(8, 0).gpu_va);
        for (i, slot) in frame.slots.iter().enumerate() {
            let rt = 256 + i * 64;
            if let Some(p) = slot {
                assert_eq!(ptr(f, rt + 32), p.mapping.gpu_va + u64::from(p.offset));
                assert_eq!(word(f, rt + 40), p.stride);
                assert_eq!(word(f, rt + 44), p.stride * 64);
                assert_eq!(f[rt + 48..rt + 52], p.clear.to_unorm());
                assert_eq!(
                    (word(f, rt + 4) >> 16) & 0xfff,
                    if p.bgra { 0x60a } else { 0x688 }
                );
            } else {
                assert_eq!(word(f, rt + 4), 0x100);
                assert_eq!(ptr(f, rt + 32), 0);
            }
            if i != 1 && i != 7 {
                assert_eq!(word(g, 576 + 16 * i), 0);
                assert_eq!(word(g, 584 + 16 * i), 3);
            }
        }
        for at in [40, 80, 108, 208, 228, 260, 288, 352, 552, 744, 752, 768] {
            image.fragment[at] ^= 1;
            assert!(!valid(&plan, &image, maps), "frame byte {at}");
            image.fragment[at] ^= 1;
        }
        for at in [176, 432, 576, 592, 640, 688, 700, 900] {
            image.draws[0][at] ^= 4;
            assert!(!valid(&plan, &image, maps), "MRT RSD byte {at}");
            image.draws[0][at] ^= 4;
        }
        assert!(valid(&plan, &image, maps));
        let mut short = Batch {
            frame,
            routes: vec![routes],
            extra: vec![],
            polygons: Default::default(),
        };
        short.frame.slots[7].as_mut().unwrap().mapping.size -= 1;
        plan.mrt = Some(&short);
        assert!(!valid(&plan, &image, maps));
        assert!(plan.encode(BASE, 0x809).is_err());
    }
}

#[test]
fn color_restore_samples_only_the_chosen_slot_and_never_any_attachment() {
    let program = graphics::copy_target(7).unwrap();
    let primary = plane(5, 0, SampleMode::Layered4);
    let second = plane(6, 7, SampleMode::Layered4);
    let mut frame = Frame {
        extent: INPUT.size,
        count: 8,
        slots: [None; 8],
    };
    frame.slots[0] = Some(primary);
    frame.slots[7] = Some(second);
    let route = frame.routes(program.output_mask(), [15; 8], [BlendMode::Replace; 8]);
    let batch = Batch {
        frame,
        routes: vec![route; 8],
        extra: vec![],
        polygons: Default::default(),
    };
    let draws = sampled::quad(&program).repeat(4);
    let mut plan = Plan::new(&draws).unwrap();
    plan.mode = SampleMode::Layered4;
    plan.output_offset = primary.offset;
    plan.mrt = Some(&batch);
    let mut maps = map();
    maps[4] = primary.mapping;
    maps[0].size = 32768;
    for i in 0..8 {
        plan.states[i].sample_mask = 1 << (i / 2);
        let mut texture = TextureInfo::probe(memory(8 + (i / 2) as u32, 4096));
        texture.size = INPUT.size;
        texture.source =
            crate::triangle::raster::TextureSource::Plane(crate::triangle::raster::Plane {
                mapping: memory(7, 64 * 256 * 4),
                offset: (i / 2) as u32 * 64 * 256,
                stride: 256,
                depth_pair: false,
                layout: crate::StorageLayout::Linear,
                format: g31_bifrost::texture::Format::Rgba8,
            });
        plan.textures[i] = Some(texture);
    }
    let packet = plan.encode(BASE, 0x809).unwrap();
    let (space, vt, fs) = plan.graph(&packet, maps).unwrap();
    assert_eq!(
        space.check(&vt).unwrap().handles(),
        &[1, 3, 4, 7, 8, 9, 10, 11]
    );
    assert_eq!(
        space.check(&fs).unwrap().handles(),
        &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    );
    for (i, g) in packet.draws.iter().enumerate() {
        assert_eq!(word(g, 544) & 0x7ffff, 0x10000 | (1 << (i / 2)));
        assert_eq!(word(g, 584), 3);
        assert_eq!(word(g, 584 + 7 * 16) >> 16, 7);
    }
    // Feedback through a non-primary attachment must still fail.
    if let Some(t) = &mut plan.textures[0] {
        let crate::triangle::raster::TextureSource::Plane(p) = &mut t.source else {
            unreachable!()
        };
        p.mapping = second.mapping;
    }
    assert!(!valid(&plan, &packet, maps));
}

#[test]
fn opaque_attachment_keeps_destination_alpha_one_without_modifying_fragment_alpha() {
    let vs=graphics::compile_shader(Shader::Vertex,
        "#version 300 es\nlayout(location=0)in vec2 position;void main(){gl_Position=vec4(position,0.0,1.0);}").unwrap();
    let fs=graphics::compile_shader(Shader::Fragment,
        "#version 300 es\nprecision highp float; uniform vec4 source;layout(location=0)out vec4 left;layout(location=1)out vec4 right;void main(){left=source;right=source;}").unwrap();
    let program = graphics::link(&vs, &fs).unwrap();
    let uniforms = [0.125, 0.5, 0.75, 0.375];
    let draws = [BatchDraw {
        triangle: INPUT,
        program: &program,
        uniforms: &uniforms,
    }];
    for mode in [SampleMode::Single, SampleMode::Layered4] {
        let mut frame = Frame {
            extent: INPUT.size,
            count: 2,
            slots: [None; 8],
        };
        let x = Plane {
            opaque: true,
            clear: [51, 75, 97, 2].into(),
            ..plane(5, 0, mode)
        };
        let a = Plane {
            clear: [17, 25, 131, 32].into(),
            ..plane(6, 1, mode)
        };
        frame.slots[0] = Some(x);
        frame.slots[1] = Some(a);
        let mut maps = map();
        maps[4] = x.mapping;
        let blend = [BlendMode::SrcOver; 8];
        let alpha_only = frame.routes(3, [8; 8], blend);
        assert!(alpha_only[0].is_none());
        assert_eq!(alpha_only[1].unwrap().mask, 8);
        let route = frame.routes(3, [15; 8], blend);
        let mut batch = Batch {
            frame,
            routes: vec![route],
            extra: vec![],
            polygons: Default::default(),
        };
        for continued in [false, true] {
            if continued {
                // A Keep pass has a zero clear followed by the seed quad.
                for p in batch.frame.slots.iter_mut().flatten() {
                    p.clear = [0; 4].into();
                }
            }
            let mut plan = Plan::new(&draws).unwrap();
            plan.output_offset = x.offset;
            plan.mrt = Some(&batch);
            plan.mode = mode;
            let mut image = plan.encode(BASE, 0x809).unwrap();
            assert!(valid(&plan, &image, maps));
            let f = &image.fragment;
            assert_eq!(
                &f[240..244],
                if continued {
                    &[0, 0, 0, 255]
                } else {
                    &[51, 75, 97, 255]
                }
            );
            let clear = if continued {
                [0; 4]
            } else {
                a.clear.to_unorm()
            };
            assert_eq!(f[304..308], clear);
            let g = &image.draws[0];
            assert_eq!(word(g, 580), 0x70d3_2503);
            assert_eq!(word(g, 596), 0xf0d3_2503);
            assert_eq!(word(g, 576) & (1 << 8), 0);
            let pushed = program
                .push(Shader::Fragment, INPUT.size, &uniforms)
                .unwrap();
            assert!(pushed.contains(&0.375f32.to_bits()));
            for (i, w) in pushed.into_iter().enumerate() {
                assert_eq!(word(g, triangle::FS_PUSH + 4 * i), w);
            }
            image.fragment[243] = 0;
            assert!(!valid(&plan, &image, maps));
        }
    }
}

#[test]
fn eight_colors_and_depth_restore_all_36_sample_views_in_one_checked_chain() {
    use crate::triangle::{
        pass::msaa::layer_state,
        raster::{Plane as SamplePlane, TextureSource},
    };
    use g31_bifrost::texture::Format;

    // Handle 1..4: geometry, fragment, code, heap. 5..13: eight outputs
    // and packed ZS. Each private snapshot (14..22) backs four distinct
    // descriptor BOs (23..58). A pair of triangles shares each view.
    let mode = SampleMode::Layered4;
    let frame = Frame {
        extent: INPUT.size,
        count: 8,
        slots: std::array::from_fn(|i| {
            Some(Plane {
                // Mix X and alpha-bearing outputs in both channel orders.
                opaque: i % 4 < 2,
                clear: [0; 4].into(),
                ..plane(5 + i as u32, i as u32, mode)
            })
        }),
    };
    let primary = frame.slots[0].unwrap();
    let depth = DepthInfo {
        format: crate::DepthFormat::D24S8,
        offset: 0,
        layout: crate::StorageLayout::Linear,
        mapping: memory(13, 448 * 64 * 4),
        stride: 448,
        depth: 0.75,
        stencil: 0xab,
    };
    let mut programs: Vec<_> = (0..8).map(|i| graphics::copy_target(i).unwrap()).collect();
    programs.push(graphics::depth_restore().unwrap());
    let mut batch = Batch {
        frame,
        routes: Vec::new(),
        extra: Vec::new(),
        polygons: Default::default(),
    };
    let mut draws = Vec::new();
    for (slot, program) in programs.iter().enumerate() {
        let mask = if slot == 8 { 0 } else { 1 << slot };
        assert_eq!(program.output_mask(), mask);
        let route = frame.routes(mask, [15; 8], [BlendMode::Replace; 8]);
        for _ in 0..4 {
            draws.extend(sampled::quad(program).map(|mut draw| {
                draw.triangle.clear = primary.clear;
                draw
            }));
            batch.routes.extend([route; 2]);
        }
    }
    let mut plan = Plan::new(&draws).unwrap();
    plan.mode = mode;
    plan.output_offset = primary.offset;
    plan.mrt = Some(&batch);
    plan.depth = Some(depth);
    let mut maps = map();
    maps[0].size = 72 * GEOMETRY_BYTES as u64;
    maps[2].size = plan.code.len().next_power_of_two() as u64;
    maps[4] = primary.mapping;
    for view in 0..36 {
        let (slot, sample) = (view / 4, view % 4);
        let zs = slot == 8;
        let (pitch, format) = if zs {
            (depth.stride, Format::Rgba8)
        } else {
            let dst = frame.slots[slot].unwrap();
            (
                dst.stride,
                if dst.bgra {
                    Format::Bgra8
                } else {
                    Format::Rgba8
                },
            )
        };
        // The copy strips the nonzero output BO offset. The descriptor
        // must use the private BO base plus just the layer pitch.
        let step = pitch * 64;
        let snapshot = memory(14 + slot as u32, u64::from(step) * 4);
        let descriptor = memory(23 + view as u32, 4096);
        let mut info = TextureInfo::probe(descriptor);
        info.size = INPUT.size;
        info.source = TextureSource::Plane(SamplePlane {
            mapping: snapshot,
            depth_pair: zs,
            layout: crate::StorageLayout::Linear,
            offset: sample as u32 * step,
            stride: pitch,
            format,
        });
        let bytes = info.descriptor().unwrap();
        let table = if zs { 128 } else { 64 };
        assert_eq!(ptr(&bytes, 16), descriptor.gpu_va + table as u64);
        if zs {
            assert_eq!(word(&bytes, 32), 0x1340_0022);
            assert_eq!(ptr(&bytes, 48), descriptor.gpu_va + 128);
        }
        assert_eq!(
            word(&bytes, 0),
            if slot % 2 == 1 {
                0x2ec0_1022
            } else {
                0x2ec0_0022
            }
        );
        assert_eq!(
            ptr(&bytes, table),
            snapshot.gpu_va + sample as u64 * u64::from(step)
        );
        assert_eq!(
            (word(&bytes, table + 8), word(&bytes, table + 12)),
            (pitch, step)
        );
        for i in [2 * view, 2 * view + 1] {
            plan.states[i] = layer_state(sample, zs);
            plan.textures[i] = Some(info);
        }
    }
    let mut packet = plan.encode(BASE, 0x809).unwrap();
    assert_eq!(packet.draws.len(), 72);
    let (mut space, vt, fs) = plan.graph(&packet, maps).unwrap();
    let js1 = space.check(&vt).unwrap();
    let js0 = space.check(&fs).unwrap();
    assert_eq!(js1.jc(), BASE.geometry);
    assert_eq!(js0.jc(), BASE.fragment);
    let first: Vec<_> = [1, 3, 4].into_iter().chain(14..=58).collect();
    assert_eq!(js1.handles(), first);
    assert_eq!(js0.handles(), (1..=58).collect::<Vec<_>>());
    // Remove mappings after encoding. A missing output is specific to
    // JS0, but both chains must retain every descriptor and snapshot.
    let storage = plan.textures.iter().step_by(2).flatten();
    let outputs = frame.slots.iter().flatten().map(|dst| dst.mapping);
    let snapshots = storage
        .clone()
        .step_by(4)
        .map(|t| t.plane().unwrap().mapping);
    for m in outputs
        .chain([depth.mapping])
        .chain(snapshots)
        .chain(storage.map(|t| t.mapping))
    {
        space.remove(m.bo()).unwrap();
        assert_eq!(
            space.check(&vt).is_ok(),
            m.handle < 14,
            "JS1 missing BO {}",
            m.handle
        );
        assert!(space.check(&fs).is_err(), "JS0 missing BO {}", m.handle);
        space.insert(m).unwrap();
    }
    let f = &packet.fragment;
    assert_eq!(ptr(f, 40), BASE.fragment + 0x5f);
    assert_eq!(ptr(f, 80), BASE.fragment + 768);
    assert_eq!(word(f, 108), 0x0438_0a92);
    assert_eq!(ptr(f, 208), depth.mapping.gpu_va);
    assert_eq!((word(f, 216), word(f, 220)), (448, 448 * 64));
    for (slot, dst) in frame.slots.iter().enumerate() {
        let dst = dst.unwrap();
        let rt = 256 + slot * 64;
        assert_eq!(word(f, rt), 0x0400_0000 + 512 * slot as u32);
        for lane in 0..4 {
            assert_eq!(
                word(f, rt + 48 + 4 * lane),
                if dst.opaque { 0xff00_0000 } else { 0 }
            );
        }
        assert_eq!(
            word(f, rt + 4),
            if dst.bgra { 0x860a_b299 } else { 0x8688_b299 }
        );
        assert_eq!(ptr(f, rt + 32), dst.mapping.gpu_va + u64::from(dst.offset));
        assert_eq!(
            (word(f, rt + 40), word(f, rt + 44)),
            (dst.stride, dst.stride * 64)
        );
    }
    for (i, g) in packet.draws.iter().enumerate() {
        let slot = i / 8;
        let zs = slot == 8;
        let base = BASE.geometry + (i * GEOMETRY_BYTES) as u64;
        let texture = memory(23 + (i / 2) as u32, 4096).gpu_va;
        let v = JobHeader::decode(g).unwrap();
        let t = JobHeader::decode(&g[triangle::TILER_JOB..]).unwrap();
        assert_eq!(v.index, 2 * i as u16 + 1);
        assert_eq!(t.dependencies, [v.index, v.index - 1]);
        assert_eq!(
            t.next,
            if i == 71 {
                0
            } else {
                base + GEOMETRY_BYTES as u64
            }
        );
        assert_eq!(ptr(g, 264), BASE.geometry + 1088);
        assert_eq!(ptr(g, 432), base + 896);
        let code = BASE.code + plan.offsets[slot * 8];
        assert_eq!(ptr(g, 448), code);
        assert_eq!(ptr(g, 512), code + programs[slot].fragment_entry() as u64);
        assert_eq!(ptr(g, 352), texture);
        assert_eq!(ptr(g, 360), texture + if zs { 64 } else { 32 });
        assert_eq!(word(g, 520), if zs { 0x20001 } else { 0x10001 });
        assert_eq!(word(g, 544) & 0x7ffff, 0x10000 | (1 << ((i / 2) % 4)));
        assert_eq!(word(g, 528), if zs { 0x11e0_2b00 } else { 0x2a00 });
        for rt in 0..8 {
            let state = 576 + rt * 16;
            if slot == rt {
                let opaque = frame.slots[slot].unwrap().opaque;
                assert_eq!(word(g, state), if opaque { 0xa01 } else { 0xa00 });
                assert_eq!(word(g, state + 4) >> 28, if opaque { 7 } else { 15 });
                assert_eq!(
                    word(g, state + 8),
                    (if opaque { 0x1a } else { 0x19 }) | ((rt as u32) << 16)
                );
            } else {
                assert_eq!((word(g, state), word(g, state + 8)), (0, 3));
            }
        }
    }
    for (draw, offset) in [
        (63, 352),
        (63, 530),
        (63, 696),
        (64, 531),
        (64, 544),
        (71, 360),
    ] {
        packet.draws[draw][offset] ^= 1;
        assert!(!valid(&plan, &packet, maps));
        packet.draws[draw][offset] ^= 1;
    }
    // Reject truncation of each fourth sample, including packed Z/S.
    for i in (7..72).step_by(8) {
        let saved = plan.textures[i].unwrap();
        let mut short = saved.plane().unwrap();
        short.mapping.size -= 1;
        assert_eq!(short.offset, short.stride * 64 * 3);
        plan.textures[i].as_mut().unwrap().source = TextureSource::Plane(short);
        assert!(!valid(&plan, &packet, maps));
        plan.textures[i] = Some(saved);
    }
    assert!(valid(&plan, &packet, maps));
}

#[test]
fn fragment_spills_follow_relocated_mrt_storage() {
    let program = super::spill::pressure_program(false);
    let first = plane(5, 0, SampleMode::Single);
    let mut frame = Frame {
        extent: INPUT.size,
        count: 2,
        slots: [None; 8],
    };
    frame.slots[0] = Some(first);
    let routes = frame.routes(program.output_mask(), [15; 8], [BlendMode::Replace; 8]);
    let batch = Batch {
        frame,
        routes: vec![routes],
        extra: vec![],
        polygons: Default::default(),
    };
    let draws = [BatchDraw {
        program: &program,
        uniforms: &[],
        triangle: INPUT,
    }];
    let mut plan = Plan::new(&draws).unwrap();
    plan.mrt = Some(&batch);
    plan.output_offset = first.offset;
    let mut info = crate::submit::faults::fixture().info().clone();
    info.shader_present = 1;
    info.thread_tls_alloc = 256;
    plan.prepare_tls(&info).unwrap();
    let mut maps = map();
    maps[0].size = plan.tls.unwrap().allocation().into();
    maps[2].size = plan.code.len().max(4096).next_power_of_two() as u64;
    maps[4] = first.mapping;
    let mut image = plan.encode(BASE, 0x809).unwrap();
    plan.bind_tls(&mut image, maps[0]).unwrap();
    assert_eq!(
        ptr(&image.draws[0], triangle::MRT_TLS + 8),
        BASE.geometry + 4096
    );
    assert!(valid(&plan, &image, maps));
    image.draws[0][triangle::MRT_TLS + 8] ^= 8;
    assert!(!valid(&plan, &image, maps));
}

#[test]
fn d16_mrt_restore_masks_all_color_outputs_and_uses_an_independent_plane() {
    use crate::triangle::{
        pass::depths,
        raster::{Plane as SamplePlane, TextureSource},
    };
    let mode = SampleMode::Single;
    let mut frame = Frame {
        extent: INPUT.size,
        count: 2,
        slots: [None; 8],
    };
    let first = plane(5, 0, mode);
    let second = plane(6, 1, mode);
    frame.slots[0] = Some(first);
    frame.slots[1] = Some(second);
    let z = DepthInfo {
        format: crate::DepthFormat::D16,
        mapping: memory(7, 64 + 8192),
        offset: 64,
        stride: 128,
        depth: 1.,
        stencil: 0,
        layout: crate::StorageLayout::Linear,
    };
    let state = RasterState::depth_only_restore();
    let shader = depths::compile(None, true).unwrap();
    let draws = sampled::quad(&shader).map(|mut d| {
        d.triangle.clear = first.clear;
        d
    });
    let route = frame.routes(
        shader.output_mask(),
        [state.color_mask; 8],
        [BlendMode::Replace; 8],
    );
    assert!(route.iter().all(Option::is_none));
    let batch = Batch {
        frame,
        routes: vec![route; 2],
        extra: vec![],
        polygons: Default::default(),
    };
    let mut plan = Plan::new(&draws).unwrap();
    plan.mrt = Some(&batch);
    plan.output_offset = first.offset;
    plan.depth = Some(z);
    plan.states.fill(state);
    let mut texture = TextureInfo::probe(memory(9, 4096));
    texture.size = INPUT.size;
    texture.source = TextureSource::Plane(SamplePlane {
        mapping: memory(8, 8192),
        depth_pair: false,
        layout: crate::StorageLayout::Linear,
        offset: 0,
        stride: 128,
        format: g31_bifrost::texture::Format::Z16,
    });
    plan.textures.fill(Some(texture));
    let mut maps = map();
    maps[2].size = plan.code_bytes.max(4096).next_power_of_two() as u64;
    maps[4] = first.mapping;
    let mut packet = plan.encode(BASE, 0x809).unwrap();
    let (space, vt, fs) = plan.graph(&packet, maps).unwrap();
    space.check(&vt).unwrap();
    let handles = space.check(&fs).unwrap();
    for id in 5..=9 {
        assert!(handles.handles().contains(&id));
    }
    assert_eq!(word(&packet.fragment, 204), 0x421);
    assert_eq!(ptr(&packet.fragment, 208), z.mapping.gpu_va + 64);
    assert_eq!(ptr(&packet.fragment, 216), (8192 << 32) | 128);
    for (i, p) in [first, second].iter().enumerate() {
        assert_eq!(
            ptr(&packet.fragment, 288 + 64 * i),
            p.mapping.gpu_va + u64::from(p.offset)
        );
        assert_eq!(word(&packet.draws[0], 576 + 16 * i), 0);
        assert_eq!(word(&packet.draws[0], 584 + 16 * i), 3);
    }
    packet.draws[0][576] ^= 1;
    assert!(!valid(&plan, &packet, maps));
}

#[test]
fn a_pass_lists_every_image_it_writes() {
    let d = crate::submit::faults::fixture();
    let [dst, depth, a, b] =
        [1, 2, 3, 4].map(|i| Buffer::batch_fixture(&d, i, MemoryKind::Data, 4096));
    let program = sparse();
    let draws = [BatchDraw {
        program: &program,
        uniforms: &[],
        triangle: INPUT,
    }];
    let batch = Batch {
        frame: Frame {
            extent: INPUT.size,
            count: 8,
            slots: [None; 8],
        },
        routes: vec![],
        extra: vec![&a, &b],
        polygons: Default::default(),
    };
    let mut plan = Plan::new(&draws).unwrap();
    let written = |plan: &Plan<'_>, depth| -> Vec<u32> {
        plan.written(&dst, depth).map(Buffer::handle).collect()
    };
    assert_eq!(written(&plan, None), [1]);
    assert_eq!(written(&plan, Some(&depth)), [1, 2]);
    plan.mrt = Some(&batch);
    assert_eq!(written(&plan, Some(&depth)), [1, 2, 3, 4]);
}
