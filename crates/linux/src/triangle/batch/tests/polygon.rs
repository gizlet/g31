//! The final render graph must consume the generated BO only in JS1,
//! alongside ordinary inline restores, without losing any FS binding.
use super::*;
use crate::{
    BlendMode, Primitive,
    triangle::{
        mrt::{Batch, Frame, frame::Plane},
        polygon::Fetch,
    },
};
use g31_compiler::{
    graphics::{self, Stage as Shader},
    polygon::Layout,
};

fn mapping(handle: u32, size: u64) -> Mapping {
    Mapping {
        handle,
        file: 1,
        generation: handle.into(),
        reservation: handle.into(),
        gpu_va: u64::from(handle + 1) << 24,
        size,
        bda: false,
    }
}

fn clipped() -> Program {
    let text = include_str!("../../../../../compiler/tests/shaders/clip.vert")
        .replace("out vec4 tint", "flat out vec4 tint")
        .replace("tint =", "gl_PointSize=position.y+3.;tint =");
    let vs = graphics::compile_shader(Shader::Vertex, &text).unwrap();
    let fs=graphics::compile_shader(Shader::Fragment,
        "#version 330 core\nflat in vec4 tint;layout(location=0)out vec4 a;layout(location=7)out vec4 b;void main(){a=tint;b=vec4(gl_PointCoord,tint.xy);}").unwrap();
    graphics::link_with_clip_distances(&vs, &fs, 255).unwrap()
}

fn sampled() -> Program {
    let vs=graphics::compile_uv_vertex(
        "#version 330 core\nlayout(location=0) in vec3 pos;layout(location=1) in vec2 uv;layout(location=2) in vec4 color;out vec2 coord;flat out vec4 shade;uniform mat4 mvp;void main(){coord=uv;shade=color;gl_Position=mvp*vec4(pos,1.0);gl_PointSize=3.0;}").unwrap();
    let fs=graphics::compile_sampled_fragment(
        "#version 330 core\nin vec2 coord;flat in vec4 shade;uniform sampler2D image;layout(location=0)out vec4 result;void main(){result=texture(image,coord)*shade;}").unwrap();
    graphics::link(&vs, &fs).unwrap()
}

fn check(program: &Program, layout: Layout, mode: SampleMode) {
    let original = program;
    let polygon = original.polygon().unwrap();
    let program = polygon.raster();
    let sampled = program.sampler().is_some();
    assert_eq!(program.clip_distance_mask(), 0);
    assert_eq!(program.flat_mask(), original.flat_mask());
    assert_eq!(program.interpolator_count(), layout.varyings as usize);
    let mut maps = map();
    maps[0].size = 32 * GEOMETRY_BYTES as u64;
    maps[2].size = 65536;
    maps[4].size *= u64::from(mode.color_planes());
    let mut frame = Frame {
        extent: INPUT.size,
        count: if sampled { 1 } else { 8 },
        slots: [None; 8],
    };
    let plane = Plane {
        mapping: maps[4],
        offset: 0,
        stride: 256,
        bgra: false,
        opaque: false,
        clear: INPUT.clear,
    };
    frame.slots[0] = Some(plane);
    if !sampled {
        frame.slots[7] = Some(Plane {
            mapping: mapping(7, maps[4].size),
            bgra: true,
            ..plane
        });
    }
    let slots = layout.slots();
    let total = slots as usize + 2;
    let copy = graphics::copy_target(0).unwrap();
    let inline = BatchDraw {
        program: &copy,
        triangle: INPUT,
        uniforms: &[],
    };
    let uniforms = vec![0.25; program.uniform_words()];
    let draw = BatchDraw {
        program,
        triangle: INPUT,
        uniforms: &uniforms,
    };
    let draws = std::iter::once(inline)
        .chain(std::iter::repeat_n(draw, slots as usize))
        .chain([inline])
        .collect::<Vec<_>>();
    let route = frame.routes(program.output_mask(), [7; 8], [BlendMode::SrcOver; 8]);
    let mut batch = Batch {
        frame,
        routes: vec![route; total],
        extra: vec![],
        polygons: Default::default(),
    };
    let restore = frame.routes(1, [15; 8], [BlendMode::Replace; 8]);
    batch.routes[0] = restore;
    batch.routes[total - 1] = restore;
    let groups = 9;
    let size = groups * layout.vertex_count() * layout.raster_stride() * slots;
    let vbo = mapping(9, size.into());
    let fetch = |m, i| Fetch::new(m, layout, groups, groups - 1, i);
    batch.polygons.fetches.push(None);
    for i in 0..slots {
        batch.polygons.fetches.push(Some(fetch(vbo, i).unwrap()));
    }
    assert!(fetch(vbo, slots).is_err());
    assert!(
        fetch(
            Mapping {
                size: vbo.size - 1,
                ..vbo
            },
            slots - 1
        )
        .is_err()
    );
    let mut plan = Plan::new(&draws).unwrap();
    plan.mode = mode;
    plan.mrt = Some(&batch);
    let tex = Some(TextureInfo::probe(mapping(6, 4096)));
    plan.textures[0] = tex;
    plan.textures[total - 1] = tex;
    plan.depth = Some(DepthInfo {
        mapping: mapping(8, maps[4].size),
        stride: 256,
        depth: 1.,
        stencil: 0,
    });
    for i in 1..total - 1 {
        if sampled {
            plan.textures[i] = tex;
        }
        plan.states[i] = RasterState {
            primitive: if layout.points {
                Primitive::Points
            } else {
                Primitive::Lines
            },
            programmable_point_size: layout.points,
            primitive_size: 2.5,
            sample_mask: 0xb,
            flip_y: true,
            ..Default::default()
        };
    }
    plan.link_blends().unwrap();
    let mut packet = plan.encode(BASE, 0x809).unwrap();
    let (mut space, vt, fs) = plan.graph(&packet, maps).unwrap();
    assert_eq!(space.check(&vt).unwrap().handles(), [1, 3, 4, 6, 9]);
    assert_eq!(
        space.check(&fs).unwrap().handles(),
        if sampled {
            &[1, 2, 3, 4, 5, 6, 8][..]
        } else {
            &[1, 2, 3, 4, 5, 6, 7, 8][..]
        }
    );
    space.remove(vbo.bo()).unwrap();
    space
        .insert(Mapping {
            generation: 99,
            ..vbo
        })
        .unwrap();
    assert!(space.check(&vt).is_err());
    assert!(space.check(&fs).is_ok());
    for (i, g) in packet.draws[1..total - 1].iter().enumerate() {
        let at = u64::from(
            ((groups - 1) * slots + i as u32) * layout.vertex_count() * layout.raster_stride(),
        );
        let bytes = u64::from(layout.vertex_count() * layout.raster_stride());
        assert_eq!(ptr(g, 768), (vbo.gpu_va + (at & !63)) | 1);
        assert_eq!(ptr(g, 776) >> 32, (at & 63) + bytes);
        assert_eq!(
            ptr(g, 136),
            BASE.geometry + ((i + 1) * GEOMETRY_BYTES + triangle::EXTENDED_INPUT) as u64
        );
        assert_eq!(
            (ptr(g, 456) >> 32) & 0xffff,
            u64::from(layout.raster_stride() / 16)
        );
        assert!(g[960..1008].iter().all(|&v| v == 0));
        for lane in 0..(layout.raster_stride() / 16) as usize {
            assert_eq!(
                ptr(g, triangle::EXTENDED_INPUT + 8 * lane) >> 32,
                (at & 63) + lane as u64 * 16
            );
        }
    }
    let last = total - 2;
    for at in [
        128,
        136,
        460,
        768,
        769,
        776,
        780,
        784,
        triangle::EXTENDED_INPUT,
        triangle::EXTENDED_INPUT + (layout.raster_stride() / 2) as usize - 4,
    ] {
        packet.draws[last][at] ^= 1;
        assert!(
            !plan
                .graph(&packet, maps)
                .is_ok_and(|(s, a, b)| s.check(&a).is_ok() && s.check(&b).is_ok()),
            "offset {at}"
        );
        packet.draws[last][at] ^= 1;
    }
    plan.mrt = None;
    assert!(plan.encode(BASE, 0x809).is_err());
    let mut wrong = Batch {
        frame,
        routes: batch.routes.clone(),
        extra: vec![],
        polygons: Default::default(),
    };
    wrong.polygons.fetches = batch.polygons.fetches.clone();
    wrong.polygons.fetches[last].as_mut().unwrap().mapping = maps[4];
    plan.mrt = Some(&wrong);
    assert!(plan.graph(&packet, maps).is_err());
}

#[test]
fn expanded_vbo_lifetime_and_descriptor_bounds_in_mixed_batches() {
    for p in [clipped(), sampled()] {
        for points in [true, false] {
            for mode in [SampleMode::Layered4, SampleMode::Single] {
                let poly = p.polygon().unwrap();
                check(
                    &p,
                    Layout {
                        points,
                        varyings: poly.varyings(),
                        flat_mask: p.flat_mask(),
                        point_size: true,
                        clip_mask: poly.clip_mask(),
                    },
                    mode,
                );
            }
        }
    }
}

#[test]
fn fs_push_uses_original_primitive_id_across_expanded_slots_and_batch_restart() {
    use crate::{Expanded, MrtOp, Status, submit::faults};
    let device = faults::fixture();
    let vs = graphics::compile_shader(
        Shader::Vertex,
        "#version 330 core\nlayout(location=0)in vec2 p;void main(){gl_Position=vec4(p,0.,1.);}",
    )
    .unwrap();
    let fs=graphics::compile_shader(Shader::Fragment,
        "#version 330 core\nlayout(location=0)out vec4 color;void main(){color=vec4(float(gl_PrimitiveID),0.,0.,1.);}").unwrap();
    let p = graphics::link(&vs, &fs).unwrap();
    assert!(p.reads_primitive_id() && p.polygon().unwrap().primitive_id());
    let copy = graphics::clear_target(0).unwrap();
    let draw = |primitive, primitive_id| RasterDraw {
        draw: BatchDraw {
            program: &p,
            triangle: INPUT,
            uniforms: &[],
        },
        texture: None,
        state: RasterState {
            primitive,
            primitive_id,
            ..Default::default()
        },
    };
    let seed = RasterDraw {
        draw: BatchDraw {
            program: &copy,
            triangle: INPUT,
            uniforms: &[0.125, 0.25, 0.5, 1.],
        },
        texture: None,
        state: Default::default(),
    };
    let mut frame = Frame {
        extent: INPUT.size,
        count: 1,
        slots: [None; 8],
    };
    let base = Addresses {
        geometry: 0x08000000,
        ..BASE
    };
    let mut maps = map().map(|mut m| {
        m.file = device.id();
        m.handle += 1;
        m.generation += 1;
        m.reservation += 1;
        m
    });
    maps[0].gpu_va = base.geometry;
    maps[0].size = 13 * GEOMETRY_BYTES as u64;
    maps[2].size = 65536;
    maps[4].size *= 4;
    frame.slots[0] = Some(Plane {
        mapping: maps[4],
        offset: 0,
        stride: INPUT.stride,
        bgra: false,
        opaque: false,
        clear: INPUT.clear,
    });
    let route = frame.routes(1, [15; 8], [BlendMode::Replace; 8]);
    for primitive in [Primitive::Lines, Primitive::Points] {
        let source = Expanded::fixture(&device, &p, primitive, Status::Success);
        for id in [0, 1023, 1024, 65535] {
            let op = MrtOp::Expanded {
                source: &source,
                triangle: 0,
                draw: draw(primitive, id),
                blend: &[BlendMode::Replace; 8],
                masks: [15; 8],
            };
            let mut commands = vec![seed; 2];
            let mut polygons = Default::default();
            op.append_draw(INPUT.clear, &mut commands, &mut polygons)
                .unwrap();
            commands.push(draw(Primitive::Triangles, id + 1));
            commands.push(draw(Primitive::Triangles, 0));
            assert_eq!(commands.len(), 13);
            let batch = Batch {
                frame,
                routes: vec![route; commands.len()],
                extra: vec![],
                polygons,
            };
            let draws: Vec<_> = commands.iter().map(|r| r.draw).collect();
            let mut plan = Plan::new(&draws).unwrap();
            plan.mrt = Some(&batch);
            plan.mode = SampleMode::Layered4;
            for (s, cmd) in plan.states.iter_mut().zip(&commands) {
                *s = cmd.state;
            }
            plan.link_blends().unwrap();
            let packet = plan.encode(base, 0x809).unwrap();
            let (space, first, last) = plan.graph(&packet, maps).unwrap();
            assert_eq!(space.check(&first).unwrap().handles(), [1, 2, 4, 5]);
            assert_eq!(space.check(&last).unwrap().handles(), [2, 3, 4, 5, 6]);
            for (index, job) in packet.draws.iter().enumerate() {
                let offset = triangle::FS_PUSH;
                assert_eq!(
                    ptr(job, 368),
                    base.geometry + (index * GEOMETRY_BYTES + offset) as u64
                );
                let actual = f32::from_le_bytes(job[offset..offset + 4].try_into().unwrap());
                assert_eq!(
                    actual,
                    match index {
                        0 | 1 => 0.125,
                        2..=10 => id as f32,
                        11 => (id + 1) as f32,
                        _ => 0.,
                    }
                );
            }
        }
    }
}
