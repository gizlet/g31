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
        mapping: memory(
            handle,
            u64::from(offset + 64 * stride * mode.color_planes()),
        ),
        offset,
        stride,
        bgra: !slot.is_multiple_of(2),
        clear: [3 + slot as u8, 17, 55, 239],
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
                assert_eq!(f[rt + 48..rt + 52], p.clear);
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
