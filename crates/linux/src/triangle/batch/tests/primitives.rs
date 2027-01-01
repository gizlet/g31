//! One JS1 vertex/tiler pair per input primitive, with a common JS0 pass.
//! Inspect the actual linked jobs and validate each referenced byte span.
use super::*;
use crate::{
    BlendMode, DepthBias, MAX_LINE_WIDTH, MAX_POINT_SIZE,
    Primitive::{Lines, Points, Triangles},
    triangle::mrt::{Batch, Frame, frame::Plane},
};
use g31_compiler::graphics::{self, Stage as Shader};

fn word(g: &[u8], n: usize) -> u32 {
    u32::from_le_bytes(g[n..n + 4].try_into().unwrap())
}
fn maps(mode: SampleMode) -> [Mapping; 5] {
    let mut maps = map();
    maps[0].size = 65536;
    maps[2].size = 65536;
    maps[4].size *= u64::from(mode.color_planes());
    maps
}
fn aux(handle: u32, size: u64) -> Mapping {
    Mapping {
        handle,
        generation: handle.into(),
        reservation: handle.into(),
        gpu_va: u64::from(handle + 1) << 24,
        size,
        ..map()[0]
    }
}
fn valid(plan: &Plan<'_>, image: &Packet, maps: [Mapping; 5]) -> bool {
    plan.graph(image, maps)
        .is_ok_and(|(s, vt, fs)| s.check(&vt).is_ok() && s.check(&fs).is_ok())
}
fn sized() -> Program {
    let vs=graphics::compile_shader(Shader::Vertex,
        "#version 330 core\nlayout(location=0)in vec3 p; uniform float scale; void main(){gl_Position=vec4(p.xy,0.0,1.0); gl_PointSize=p.z*scale+1.0;}").unwrap();
    let fs=graphics::compile_shader(Shader::Fragment,
        "#version 330 core\nlayout(location=0)out vec4 color;void main(){color=vec4(gl_PointCoord,0.0,1.0);}").unwrap();
    graphics::link(&vs, &fs).unwrap()
}
#[test]
fn mixed_topologies_retain_the_vs_size_output_but_only_points_may_read_it() {
    let p = sized();
    assert!(p.writes_point_size() && p.reads_point_coord());
    assert_eq!(p.interpolator_count(), 0);
    assert!(crate::triangle::vertices::validate_shader(&p).is_err());
    let draws = [BatchDraw {
        triangle: INPUT,
        program: &p,
        uniforms: &[2.],
    }; 4];
    for mode in [SampleMode::Single, SampleMode::Layered4] {
        let mut plan = Plan::new(&draws).unwrap();
        plan.mode = mode;
        let mappings = maps(mode);
        plan.depth = Some(DepthInfo {
            format: crate::DepthFormat::D24S8,
            offset: 0,
            layout: crate::StorageLayout::Linear,
            mapping: aux(6, mappings[4].size),
            stride: 256,
            depth: 1.,
            stencil: 0,
        });
        let point = RasterState {
            primitive: Points,
            primitive_size: MAX_POINT_SIZE,
            position_z: Some([3., 2., 1.]),
            cull_front: true,
            cull_back: true,
            ..Default::default()
        };
        plan.states[0] = RasterState {
            programmable_point_size: true,
            point_coord_lower_left: true,
            ..point
        };
        plan.states[1] = RasterState {
            primitive: Lines,
            primitive_size: MAX_LINE_WIDTH,
            first_provoking: true,
            ..point
        };
        plan.states[2] = RasterState {
            primitive: Triangles,
            primitive_size: 1.,
            depth_bias: Some(DepthBias {
                factor: 1.25,
                units: -2.5,
                clamp: 0.,
            }),
            ..point
        };
        plan.states[3] = point;
        let mut image = plan.encode(BASE, 0x809).unwrap();
        assert!(valid(&plan, &image, mappings));
        for (i, g) in image.draws.iter().enumerate() {
            let base = BASE.geometry + (i * GEOMETRY_BYTES) as u64;
            let n = [1u32, 2, 3, 1][i];
            assert_eq!(
                (word(g, 32), word(g, 224), word(g, 244)),
                (n - 1, n - 1, n - 1)
            );
            assert_eq!(word(g, 232) & 0xff, [1, 2, 8, 1][i]);
            assert_eq!((word(g, 232) >> 11) & 3, if i == 0 { 2 } else { 0 });
            assert_eq!(word(g, 780), 16 * n);
            assert_eq!(word(g, 460) >> 16, 2);
            assert_eq!(word(g, 524) >> 16, 0);
            assert_eq!(ptr(g, 144), base + triangle::CLIP_BUFFERS as u64);
            let table = triangle::CLIP_BUFFERS;
            assert_eq!(word(g, table + 12), 16 * n);
            assert_eq!(ptr(g, table + 16), (base + triangle::POINT_SIZE as u64) | 1);
            assert_eq!(word(g, table + 24), 2);
            assert_eq!(word(g, table + 28), 2 * n);
            assert_eq!(ptr(g, 848), (199 << 22) | 1);
            assert_eq!(ptr(g, 400), 0);
            assert_eq!(ptr(g, 408), 0);
            let width = if i == 0 {
                base + triangle::POINT_SIZE as u64
            } else {
                u64::from(plan.states[i].primitive_size.to_bits())
            };
            assert_eq!(ptr(g, 256), width);
            if i != 2 {
                assert_eq!(word(g, 320) & 0xc0, 0);
            }
            assert_eq!((word(g, 320) >> 8) & 1, u32::from(i == 1));
            assert_eq!((word(g, 548) >> 28) & 3, if i == 2 { 3 } else { 0 });
            assert_eq!(word(g, 532), if i == 2 { (-5f32).to_bits() } else { 0 });
            assert_eq!(word(g, 536), if i == 2 { 1.25f32.to_bits() } else { 0 });
        }
        for (i, at) in [
            (0, 32),
            (1, 36),
            (2, 64),
            (3, 68),
            (0, 224),
            (1, 232),
            (2, 244),
            (0, 248),
            (0, 256),
            (1, 256),
            (1, 321),
            (0, 324),
            (0, 336),
            (1, 460),
            (2, 532),
            (2, 536),
            (2, 540),
            (3, 551),
            (0, 780),
            (1, 848),
            (0, 2124),
            (1, 2128),
            (2, 2136),
            (3, 2140),
            (0, 2144),
        ] {
            image.draws[i][at] ^= 1;
            assert!(!valid(&plan, &image, mappings), "draw {i} offset {at}");
            image.draws[i][at] ^= 1;
        }
        assert!(valid(&plan, &image, mappings));
    }
}

#[test]
fn clipped_point_and_line_exports_keep_all_interpolation_lanes_and_mrt_addresses() {
    let text = include_str!("../../../../../compiler/tests/shaders/clip.vert")
        .replace("out vec4 tint", "flat out vec4 tint")
        .replace("tint =", "gl_PointSize=3.5;tint =");
    let vs = graphics::compile_shader(Shader::Vertex, &text).unwrap();
    let fs=graphics::compile_shader(Shader::Fragment,
        "#version 330 core\nflat in vec4 tint;layout(location=0) out vec4 a;layout(location=1) out vec4 b;void main(){a=tint;b=vec4(gl_PointCoord,tint.xy);}").unwrap();
    let p = graphics::link_with_clip_distances(&vs, &fs, 255).unwrap();
    assert_eq!(p.interpolator_count(), 3);
    assert_eq!(p.flat_mask(), 1);
    let mode = SampleMode::Layered4;
    let mappings = maps(mode);
    let draws = [BatchDraw {
        triangle: INPUT,
        program: &p,
        uniforms: &[0.25, 0.5],
    }; 2];
    let mut frame = Frame {
        extent: INPUT.size,
        count: 2,
        slots: [None; 8],
    };
    let first = Plane {
        layout: crate::StorageLayout::Linear,
        mapping: mappings[4],
        offset: 0,
        stride: 256,
        bgra: false,
        opaque: false,
        format: crate::TargetFormat::Rgba8,
        clear: INPUT.clear,
    };
    frame.slots[0] = Some(first);
    frame.slots[1] = Some(Plane {
        mapping: aux(6, mappings[4].size),
        bgra: true,
        ..first
    });
    let route = frame.routes(3, [15; 8], [BlendMode::SrcOver; 8]);
    let batch = Batch {
        frame,
        routes: vec![route; 2],
        extra: vec![],
        polygons: Default::default(),
    };
    let mut plan = Plan::new(&draws).unwrap();
    plan.mrt = Some(&batch);
    plan.mode = mode;
    plan.states[0] = RasterState {
        primitive: Points,
        programmable_point_size: true,
        sample_mask: 5,
        ..Default::default()
    };
    plan.states[1] = RasterState {
        primitive: Lines,
        primitive_size: 1.5,
        ..Default::default()
    };
    let mut packet = plan.encode(BASE, 0x809).unwrap();
    let (space, vt, fs) = plan.graph(&packet, mappings).unwrap();
    assert_eq!(space.check(&vt).unwrap().handles(), &[1, 3, 4]);
    assert_eq!(space.check(&fs).unwrap().handles(), &[1, 2, 3, 4, 5, 6]);
    for (i, g) in packet.draws.iter().enumerate() {
        let n = i + 1;
        let base = BASE.geometry + (i * GEOMETRY_BYTES) as u64;
        assert_eq!(ptr(g, 144), base + triangle::CLIP_BUFFERS as u64);
        assert_eq!(ptr(g, 400), ptr(g, 144));
        assert_eq!(ptr(g, 408), base + 848);
        assert_eq!(ptr(g, 176), base + 896);
        assert_eq!(ptr(g, 432), base + 896);
        assert_eq!(word(g, 460) >> 16, 5);
        assert_eq!(word(g, 524) >> 16, 3);
        assert_eq!(ptr(g, 872), (199 << 22) | 4);
        for j in 0..3 {
            let off = triangle::CLIP_BUFFERS + 16 * (j + 1);
            assert_eq!(ptr(g, 848 + j * 8), (191 << 22) | (j + 1) as u64);
            assert_eq!(
                ptr(g, off),
                (base + (triangle::VARYING_DATA + j * 64) as u64) | 1
            );
            assert_eq!(word(g, off + 12) as usize, n * 16);
        }
        assert_eq!(word(g, triangle::CLIP_BUFFERS + 76) as usize, n * 2);
    }
    let limit = (GEOMETRY_BYTES + triangle::CLIP_BUFFERS + 16 * 6) as u64;
    let mut short = mappings;
    short[0].size = limit;
    assert!(valid(&plan, &packet, short));
    short[0].size -= 1;
    assert!(!valid(&plan, &packet, short));
    for at in [
        400, 408, 848, 856, 864, 872, 2112, 2128, 2140, 2144, 2156, 2160, 2172, 2176, 2188, 2192,
    ] {
        packet.draws[1][at] ^= 1;
        assert!(
            !valid(&plan, &packet, mappings),
            "clip or size slot at {at}"
        );
        packet.draws[1][at] ^= 1;
    }
}

#[test]
fn expanded_instances_fetch_only_live_xyz_uv_and_color_lanes() {
    let text = include_str!("../../../../../compiler/tests/shaders/colored.vert")
        .replace("gl_Position =", "gl_PointSize=3.0;gl_Position =");
    let v = graphics::compile_uv_vertex(&text).unwrap();
    let f = graphics::compile_sampled_fragment(include_str!(
        "../../../../../compiler/tests/shaders/colored.frag"
    ))
    .unwrap();
    let p = graphics::link(&v, &f).unwrap();
    assert_eq!(p.interpolator_count(), 2);
    assert!(p.writes_point_size());
    let draws = [BatchDraw {
        triangle: INPUT,
        program: &p,
        uniforms: &[1.; 20],
    }; 4];
    let mut plan = Plan::new(&draws).unwrap();
    plan.mode = SampleMode::Layered4;
    plan.textures.fill(Some(TextureInfo::probe(aux(6, 4096))));
    for (i, state) in plan.states.iter_mut().enumerate() {
        let x = i as f32 * 0.25;
        *state = RasterState {
            primitive: if i < 2 { Points } else { Lines },
            programmable_point_size: i < 2,
            position_z: Some([x, 1., 2.]),
            uv: Some([[x, 0.5], [0., 1.], [1., 1.]]),
            colors: Some([[x, 1., 0., 0.75]; 3]),
            ..Default::default()
        };
    }
    let mut packet = plan.encode(BASE, 0x809).unwrap();
    let mut mappings = maps(plan.mode);
    assert!(valid(&plan, &packet, mappings));
    for (i, g) in packet.draws.iter().enumerate() {
        let count = if i < 2 { 1 } else { 2 };
        let x = (i as f32 * 0.25).to_bits();
        let data = triangle::EXTENDED_VERTICES;
        let base = BASE.geometry + (i * GEOMETRY_BYTES) as u64;
        assert_eq!(ptr(g, 768), (base + data as u64) | 1);
        assert_eq!(word(g, 776), 48);
        assert_eq!(word(g, 780), count * 48);
        assert_eq!(
            [word(g, data + 8), word(g, data + 16), word(g, data + 32)],
            [x; 3]
        );
        for j in 0..3 {
            assert_eq!(word(g, triangle::CLIP_BUFFERS + j * 16 + 12), count * 16);
        }
        assert_eq!(word(g, triangle::CLIP_BUFFERS + 60), count * 2);
    }
    for at in [
        136,
        768,
        776,
        780,
        triangle::EXTENDED_INPUT + 16,
        triangle::EXTENDED_INPUT + 20,
    ] {
        packet.draws[3][at] ^= 1;
        assert!(!valid(&plan, &packet, mappings), "attribute field {at}");
        packet.draws[3][at] ^= 1;
    }
    mappings[0].size = (3 * GEOMETRY_BYTES + triangle::EXTENDED_INPUT + 24) as u64;
    assert!(valid(&plan, &packet, mappings));
    mappings[0].size -= 1;
    let (space, vt, fs) = plan.graph(&packet, mappings).unwrap();
    assert!(space.check(&vt).is_err());
    assert!(space.check(&fs).is_ok());
}

#[test]
fn indexed_flat_attributes_keep_fp32_and_respect_the_primitive_provoking_vertex() {
    for mask in 0..4 {
        let uv = if mask & 1 != 0 { "flat " } else { "" };
        let color = if mask & 2 != 0 { "flat " } else { "" };
        let vertex = format!(
            "#version 330 core\nlayout(location=0) in vec3 pos; layout(location=1) in vec2 uv; layout(location=2) in vec4 color; {uv}out vec2 coord;{color}out vec4 shade;uniform mat4 mvp;void main(){{coord=uv;shade=color;gl_Position=mvp*vec4(pos,1.0);gl_PointSize=3.0;}}"
        );
        let frag = format!(
            "#version 330 core\n{uv}in vec2 coord;{color}in vec4 shade;uniform sampler2D image;layout(location=0)out vec4 result;void main(){{result=texture(image,coord)*shade;}}"
        );
        let vs = graphics::compile_uv_vertex(&vertex).unwrap();
        let fs = graphics::compile_sampled_fragment(&frag).unwrap();
        let p = graphics::link(&vs, &fs).unwrap();
        assert_eq!(p.flat_mask(), mask);
        let draws = [BatchDraw {
            triangle: INPUT,
            program: &p,
            uniforms: &[1.; 16],
        }; 6];
        let mut plan = Plan::new(&draws).unwrap();
        plan.textures.fill(Some(TextureInfo::probe(aux(6, 4096))));
        for (i, s) in plan.states.iter_mut().enumerate() {
            *s = RasterState {
                primitive: [Points, Lines, Triangles][i / 2],
                programmable_point_size: i < 2,
                first_provoking: i % 2 == 1,
                position_z: Some([0.; 3]),
                uv: Some([[0., 0.], [0.25, 0.5], [0.5, 0.75]]),
                colors: Some([[0., 0., 1., 1.], [0., 1., 0., 1.], [1., 0., 0., 1.]]),
                ..Default::default()
            };
        }
        let mut packet = plan.encode(BASE, 0x809).unwrap();
        let m = maps(plan.mode);
        assert!(valid(&plan, &packet, m));
        for (i, g) in packet.draws.iter().enumerate() {
            let line = (2..4).contains(&i);
            let first = i % 2 == 1;
            assert_eq!((word(g, 320) >> 8) & 1, u32::from(line && first));
            assert_eq!((word(g, 232) >> 15) & 1, u32::from(line || first));
            assert_eq!(ptr(g, 848), (191 << 22) | 1);
            assert_eq!(ptr(g, 856), (191 << 22) | 2);
            assert_eq!(ptr(g, 864), (199 << 22) | 3);
        }
        packet.draws[3][321] ^= 1;
        assert!(!valid(&plan, &packet, m));
    }
}

#[test]
fn point_coordinates_can_feed_a_texture_without_a_user_varying() {
    let v=graphics::compile_shader(Shader::Vertex,"#version 330 core\nlayout(location=0) in vec2 position;void main(){gl_Position=vec4(position,0.0,1.0);}").unwrap();
    let f=graphics::compile_sampled_fragment("#version 330 core\nuniform sampler2D image; layout(location=0)out vec4 outcolor;void main(){outcolor=texture(image,gl_PointCoord);}").unwrap();
    let p = graphics::link(&v, &f).unwrap();
    assert!(p.reads_point_coord() && !p.writes_point_size());
    let draws = [BatchDraw {
        triangle: INPUT,
        program: &p,
        uniforms: &[],
    }];
    let mut plan = Plan::new(&draws).unwrap();
    plan.states[0] = RasterState {
        primitive: Points,
        primitive_size: 11.,
        flip_y: true,
        ..Default::default()
    };
    plan.textures[0] = Some(TextureInfo::probe(aux(6, 4096)));
    let mut image = plan.encode(BASE, 0x809).unwrap();
    let (space, first, second) = plan.graph(&image, map()).unwrap();
    assert_eq!(space.check(&first).unwrap().handles(), &[1, 3, 4, 6]);
    assert_eq!(space.check(&second).unwrap().handles(), &[1, 2, 3, 4, 5, 6]);
    let g = &image.draws[0];
    assert_eq!(word(g, 780), 16);
    assert_eq!(word(g, 812), 16);
    assert_eq!((ptr(g, 400), ptr(g, 408)), (0, 0));
    image.draws[0][352] ^= 64;
    assert!(!valid(&plan, &image, map()));
    plan.states[0].programmable_point_size = true;
    assert!(plan.encode(BASE, 0x809).is_err());
}
