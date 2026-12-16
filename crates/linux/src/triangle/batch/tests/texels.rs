//! Exercise the same encoder the Linux submission path uses. Distinguish
//! recorded UBO selections from the size and address of each bound view.
use super::*;
use crate::triangle::raster::TextureSource;
use g31_bifrost::texel::{Format, View};
use g31_compiler::graphics::{compile_sampled_fragment, compile_shader, link};
#[path = "../../../../../compiler/tests/texel_buffer/decode.rs"]
mod decode;
#[path = "../../../../../compiler/tests/graphics/clauses.rs"]
mod vertex_clauses;

#[test]
fn gl_instance_id_is_private_to_each_vs_bank_across_non_aligned_batch_splits() {
    let vs = compile_shader(
        ShaderStage::Vertex,
        "#version 330 core
        layout(location=0) in vec2 position;
        void main(){gl_Position=vec4(position.x+float(gl_InstanceID),position.y,0.0,1.0);}",
    )
    .unwrap();
    let fs = compile_sampled_fragment(
        "#version 330 core
        layout(std140) uniform Select {int pick;} selection;
        uniform samplerBuffer src;out vec4 result;
        void main(){result=texelFetch(src,selection.pick);}",
    )
    .unwrap();
    let p = link(&vs, &fs).unwrap();
    assert!(p.reads_instance_id() && p.buffer_sampler());
    assert_eq!(p.uniform_words(), 1);
    assert_eq!(p.draw_slots(), [None; 3]);
    let pixels = [0, 255, 0, 255, 255, 0, 0, 255];
    let texture = binding(6, &pixels, Format::Rgba8Unorm);
    let view = texture.texels().unwrap();
    let mut seen = Vec::new();
    for (first, count) in [(0, 2), (2, 3), (5, 2), (7, 2)] {
        let inputs = (first..first + count)
            .map(|i| [f32::from_bits((i % 2) as u32)])
            .collect::<Vec<_>>();
        let draws = inputs
            .iter()
            .map(|uniforms| BatchDraw {
                program: &p,
                uniforms,
                triangle: INPUT,
            })
            .collect::<Vec<_>>();
        let mut plan = Plan::new(&draws).unwrap();
        plan.link_blends().unwrap();
        plan.textures.fill(Some(texture));
        for (i, state) in plan.states.iter_mut().enumerate() {
            state.instance_id = ((i + first) / 3) as u32;
            state.primitive_id = ((i + first) % 3) as u32;
        }
        let packet = plan.encode(BASE, 0x809).unwrap();
        let (space, vt, fs) = plan.graph(&packet, map()).unwrap();
        space.check(&vt).unwrap();
        space.check(&fs).unwrap();
        for (i, g) in packet.draws.iter().enumerate() {
            let geometry = BASE.geometry + (i * GEOMETRY_BYTES) as u64;
            assert_eq!(ptr(g, 112), geometry + triangle::VS_PUSH as u64);
            let pairs = (decode::word(g, 496) >> 15) & 127;
            let vp = (0..pairs as usize * 2)
                .map(|slot| decode::word(g, triangle::VS_PUSH + 4 * slot))
                .collect::<Vec<_>>();
            let ordinal = (first + i) / 3;
            seen.push(vp[6]);
            let code = &plan.code[..p.fragment_entry()];
            let actual = vertex_clauses::model(code, &vp, [-0.75, 0., 0., 1.])[0];
            assert_eq!(actual, Some([8. + 32. * ordinal as f32, 32., 0.5, 1.]));
            let (color, read) = decode::Memory {
                geometry,
                shader: (BASE.code, &plan.code),
                descriptor: (view.table.gpu_va, &view.descriptor),
                data: (view.source.gpu_va, &pixels),
            }
            .run(g);
            let at = (i + first) % 2 * 4;
            assert_eq!(read, at);
            assert_eq!(
                color.map(|x| (f32::from_bits(x) * 255.) as u8),
                pixels[at..at + 4]
            );
        }
        plan.states[0].instance_id = u32::MAX;
        assert!(plan.encode(BASE, 0x809).is_err());
    }
    assert_eq!(seen, [0, 0, 0, 1, 1, 1, 2, 2, 2]);
}
#[test]
fn indirect_draws_cannot_reuse_one_instance_id_for_every_slice() {
    let vs = compile_shader(
        ShaderStage::Vertex,
        "#version 330 core
        layout(location=0) in vec2 p;void main(){gl_Position=vec4(p,float(gl_InstanceID),1.0);}",
    )
    .unwrap();
    let fs = compile_shader(
        ShaderStage::Fragment,
        "#version 330 core
        out vec4 result;void main(){result=vec4(1.0);}",
    )
    .unwrap();
    let p = link(&vs, &fs).unwrap();
    assert!(crate::validate_gles_indirect(&p, [32; 2], false, RasterState::default()).is_err());
}

fn binding(handle: u32, bytes: &[u8], format: Format) -> TextureInfo {
    let map_bo = |id: u32| Mapping {
        handle: id,
        generation: id.into(),
        reservation: id.into(),
        gpu_va: u64::from(id + 1) << 24,
        size: 4096,
        ..map()[0]
    };
    let table = map_bo(handle);
    let source = map_bo(handle + 1);
    let size = bytes.len() as u64;
    let view = View {
        gpu: source.gpu_va,
        bytes: source.size,
        offset: 0,
        size,
        format,
    }
    .prepare(table.gpu_va)
    .unwrap();
    TextureInfo {
        source: TextureSource::Texels(source, size, format, *view.descriptor()),
        size: [view.texels(), 1],
        levels: 0,
        ..TextureInfo::probe(table)
    }
}

#[test]
fn recorded_indices_and_formats_survive_chaining_and_resource_validation() {
    let vs = compile_shader(
        ShaderStage::Vertex,
        "#version 330 core\nin vec2 p;void main(){gl_Position=vec4(p,0.0,1.0);}",
    )
    .unwrap();
    let fs=compile_sampled_fragment("#version 330 core\nlayout(std140) uniform Select {int pick;};uniform samplerBuffer t;\nout vec4 c;void main(){c=texelFetch(t,pick);}").unwrap();
    let program = link(&vs, &fs).unwrap();
    let raw: &[u8] = &[
        23, 31, 45, 189, 21, 43, 65, 87, 97, 53, 11, 239, 91, 113, 135, 157,
    ];
    let floating: [u8; 16] = [0f32, 0., 1., 1.]
        .map(f32::to_le_bytes)
        .as_flattened()
        .try_into()
        .unwrap();
    let rgba = binding(6, raw, Format::Rgba8Unorm);
    let r = binding(8, raw, Format::R8Unorm);
    let wide = binding(10, &floating, Format::Rgba32Float);
    let cases = [
        (rgba, raw, 1, 4, [21, 43, 65, 87]),
        (rgba, raw, 3, 12, [91, 113, 135, 157]),
        (r, raw, 5, 5, [43, 0, 0, 255]),
        (wide, &floating[..], 0, 0, [0, 0, 255, 255]),
        (wide, &floating[..], 1, 0, [0; 4]),
        (rgba, raw, u32::MAX, 0, [0; 4]),
    ];
    let slots = cases.map(|(_, _, i, _, _)| [f32::from_bits(i)]);
    let draws = slots.each_ref().map(|uniforms| BatchDraw {
        program: &program,
        uniforms,
        triangle: INPUT,
    });
    let mut plan = Plan::new(&draws).unwrap();
    plan.link_blends().unwrap();
    let mut maps = map();
    maps[0].size = 1 << 16;
    assert!(plan.encode(BASE, 0x809).is_err());
    plan.textures.fill(Some(TextureInfo::probe(rgba.mapping)));
    assert!(plan.encode(BASE, 0x809).is_err());
    for (i, item) in cases.iter().enumerate() {
        plan.textures[i] = Some(item.0);
    }
    let packet = plan.encode(BASE, 0x809).unwrap();
    let (space, vt, fs) = plan.graph(&packet, maps).unwrap();
    assert_eq!(
        space.check(&vt).unwrap().handles(),
        [1, 3, 4, 6, 7, 8, 9, 10, 11]
    );
    assert_eq!(
        space.check(&fs).unwrap().handles(),
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    );
    for (i, (image, bytes, _, expected, rgba)) in cases.into_iter().enumerate() {
        let b = image.texels().unwrap();
        let decoder = decode::Memory {
            geometry: BASE.geometry + (i * GEOMETRY_BYTES) as u64,
            shader: (BASE.code, &plan.code),
            descriptor: (b.table.gpu_va, &b.descriptor),
            data: (b.source.gpu_va, bytes),
        };
        let (out, at) = decoder.run(&packet.draws[i]);
        assert_eq!(at, expected);
        assert_eq!(out.map(|v| (f32::from_bits(v) * 255.).round() as u8), rgba);
    }
    plan.textures.swap(0, 3);
    assert!(plan.graph(&packet, maps).is_err());
}

// An index supplied by a flat integer attribute is an exact 32-bit word.
// The two triangles in each instance get distinct provoking values. The
// fragment shader must see the original ordinal if a split crosses them.
#[test]
fn signed_flat_texel_indices_keep_their_bits_when_instances_cross_batches() {
    let pixels = [10, 37, 58, 101, 175, 231];
    let texture = binding(6, &pixels, Format::R8Unorm);
    let view = texture.texels().unwrap();
    let fs = compile_sampled_fragment(
        "#version 330 core
        uniform samplerBuffer src;flat in int coord;out vec4 result;
        void main(){result=texelFetch(src,coord);}",
    )
    .unwrap();
    for (coordinate, step) in [
        ("first", 0),
        ("first+gl_InstanceID", 1),
        ("first+2*gl_InstanceID", 2),
        ("first+gl_InstanceID*3", 3),
        ("first+5*gl_InstanceID", 5),
    ] {
        let source=format!("#version 330 core
            layout(location=0) in vec2 pos;layout(location=1) in int first;flat out int coord;
            void main(){{gl_Position=vec4(pos.x+float(gl_InstanceID),pos.y,0.0,1.0);coord={coordinate};}}");
        let vs = compile_shader(ShaderStage::Vertex, &source).unwrap();
        let p = link(&vs, &fs).unwrap();
        assert_eq!(p.flat_integer_attribute(), Some("first"));
        assert_eq!(p.flat_integer_location(), Some(1));
        assert_eq!(p.uniform_words(), 0);
        assert!(
            p.push_for_buffer(INPUT.size, &[], 0, &view.prepare().unwrap())
                .is_err()
        );
        let words = [
            1i32,
            3,
            1,
            3,
            -1,
            -4,
            0x01000001,
            0x7f800001,
            -16_777_217,
            -16_777_216,
        ];
        let ordinal = |i: usize| if i < 8 { (i / 2) as u32 } else { 8_388_609 };
        for window in [0..3, 3..6, 6..8, 8..10] {
            let start = window.start;
            let draws = vec![
                BatchDraw {
                    program: &p,
                    triangle: INPUT,
                    uniforms: &[]
                };
                window.len()
            ];
            let mut plan = Plan::new(&draws).unwrap();
            plan.textures.fill(Some(texture));
            assert!(plan.encode(BASE, 0x809).is_err());
            for (state, i) in plan.states.iter_mut().zip(window.clone()) {
                state.flat_integer = Some(words[i] as u32);
                state.instance_id = ordinal(i);
                state.primitive_id = (i % 2) as u32;
            }
            let encoded = plan.encode(BASE, 0x809).unwrap();
            let (space, vs, fs) = plan.graph(&encoded, map()).unwrap();
            assert_eq!(space.check(&vs).unwrap().handles(), [1, 3, 4, 6, 7]);
            assert_eq!(space.check(&fs).unwrap().handles(), [1, 2, 3, 4, 5, 6, 7]);
            for (i, job) in window.zip(&encoded.draws) {
                let (rgba, at) = decode::Memory {
                    geometry: BASE.geometry + ((i - start) * GEOMETRY_BYTES) as u64,
                    shader: (BASE.code, &plan.code),
                    descriptor: (view.table.gpu_va, &view.descriptor),
                    data: (view.source.gpu_va, &pixels),
                }
                .run(job);
                let expected = words[i] + step * ordinal(i) as i32;
                let valid = (0..pixels.len() as i32).contains(&expected);
                let offset = if valid { expected as usize } else { 0 };
                let target = if valid {
                    [pixels[offset], 0, 0, 255]
                } else {
                    [0; 4]
                };
                assert_eq!(at, offset);
                assert_eq!(
                    rgba.map(|v| (f32::from_bits(v) * 255.).round() as u8),
                    target
                );
            }
        }
    }
}

// A captured count must not retain either a descriptor or a texel BO.
#[test]
fn size_only_jobs_have_no_hidden_buffer_references() {
    let vs = compile_shader(
        ShaderStage::Vertex,
        "#version 330 core
    in vec2 v;void main(){gl_Position=vec4(v,0.0,1.0);}",
    )
    .unwrap();
    let fs = compile_sampled_fragment(
        "#version 330 core
    uniform samplerBuffer src;out vec4 color;void main(){color=vec4(float(textureSize(src)));}",
    )
    .unwrap();
    let p = link(&vs, &fs).unwrap();
    assert_eq!(p.sampler(), Some("src"));
    assert!(p.size_only() && !p.needs_sampled_image());
    let counts = [1, 65536, 17];
    let draws = [BatchDraw {
        program: &p,
        triangle: INPUT,
        uniforms: &[],
    }; 3];
    let mut plan = Plan::new(&draws).unwrap();
    for (s, count) in plan.states.iter_mut().zip(counts) {
        s.texel_extent = Some(count);
    }
    let mut packet = plan.encode(BASE, 0x809).unwrap();
    let (space, vt, fs) = plan.graph(&packet, map()).unwrap();
    assert_eq!(space.check(&vt).unwrap().handles(), [1, 3, 4]);
    assert_eq!(space.check(&fs).unwrap().handles(), [1, 2, 3, 4, 5]);
    for (i, g) in packet.draws.iter().enumerate() {
        let m = decode::Memory {
            geometry: BASE.geometry + (i * GEOMETRY_BYTES) as u64,
            shader: (BASE.code, &plan.code),
            descriptor: (0, &[]),
            data: (0, &[]),
        };
        let (out, read) = m.execute(g);
        assert_eq!(read, None);
        assert_eq!(out.map(f32::from_bits), [counts[i] as f32; 4]);
    }
    let at = triangle::FS_PUSH + 4 * usize::from(p.extent_slot().unwrap());
    // The FS bank address is a relocation. Its owner is established in
    // graph(), and the actual VA is checked when sealing the JS1 chain.
    packet.draws[1][368] ^= 1;
    let (space, vt, _) = plan.graph(&packet, map()).unwrap();
    assert!(space.check(&vt).is_err());
    packet.draws[1][368] ^= 1;
    for offset in [352, 360, 384, 392, 520, 524, 561, at, at + 2] {
        let mask = if offset == 561 { 128 } else { 1 };
        packet.draws[1][offset] ^= mask;
        assert!(
            plan.graph(&packet, map()).is_err(),
            "changed field {offset}"
        );
        packet.draws[1][offset] ^= mask;
    }
    for value in [None, Some(0), Some(65537), Some(u32::MAX)] {
        plan.states[1].texel_extent = value;
        assert!(plan.encode(BASE, 0x809).is_err());
        assert!(plan.graph(&packet, map()).is_err());
    }
    plan.states[1].texel_extent = Some(17);
    assert!(plan.graph(&packet, map()).is_err());
    plan.states[1].texel_extent = Some(65536);
    for image in [
        TextureInfo::probe(map()[0]),
        binding(6, &[0; 16], Format::R8Unorm),
    ] {
        plan.textures[1] = Some(image);
        assert!(plan.encode(BASE, 0x809).is_err());
        assert!(plan.graph(&packet, map()).is_err());
    }
}

#[test]
fn retaining_the_full_view_changes_residency_but_not_the_size_result() {
    let vs = compile_shader(
        ShaderStage::Vertex,
        "#version 330 core
        in vec2 v;void main(){gl_Position=vec4(v,0.0,1.0);}",
    )
    .unwrap();
    let fs=compile_sampled_fragment("#version 330 core
        uniform samplerBuffer src;out vec4 color;void main(){int n=textureSize(src);color=vec4(float(n));}").unwrap();
    let mut program = link(&vs, &fs).unwrap();
    let code = program.code().to_owned();
    let slot = program.extent_slot();
    let count = program.push_for_extent(INPUT.size, &[], 0, 7).unwrap();
    program.require_texel_storage();
    assert_eq!(program.code(), code);
    assert_eq!(program.texel_count_slot(), slot);
    assert!(program.needs_sampled_image() && !program.size_only());
    let bytes = [13; 28];
    let image = binding(6, &bytes, Format::Rgba8Unorm);
    let view = image.texels().unwrap();
    assert_eq!(
        program
            .push_for_buffer(INPUT.size, &[], 0, &view.prepare().unwrap())
            .unwrap(),
        count
    );
    let draws = [BatchDraw {
        program: &program,
        triangle: INPUT,
        uniforms: &[],
    }];
    let mut plan = Plan::new(&draws).unwrap();
    assert!(plan.encode(BASE, 0x809).is_err());
    plan.textures[0] = Some(image);
    plan.states[0].texel_extent = Some(7);
    assert!(plan.encode(BASE, 0x809).is_err());
    plan.states[0].texel_extent = None;
    let packet = plan.encode(BASE, 0x809).unwrap();
    let (space, vt, fs) = plan.graph(&packet, map()).unwrap();
    assert_eq!(space.check(&vt).unwrap().handles(), [1, 3, 4, 6, 7]);
    assert_eq!(space.check(&fs).unwrap().handles(), [1, 2, 3, 4, 5, 6, 7]);
    let m = decode::Memory {
        geometry: BASE.geometry,
        shader: (BASE.code, &plan.code),
        descriptor: (view.table.gpu_va, &view.descriptor),
        data: (view.source.gpu_va, &bytes),
    };
    assert_eq!(m.execute(&packet.draws[0]), ([7f32.to_bits(); 4], None));
}

#[test]
fn preflight_separates_count_only_buffer_and_2d_sources() {
    let vs = compile_shader(
        ShaderStage::Vertex,
        "#version 330 core
        in vec2 p;void main(){gl_Position=vec4(p,0.0,1.0);}",
    )
    .unwrap();
    let program = |expr: &str| {
        let src = format!(
            "#version 330 core\nuniform samplerBuffer t;out vec4 result;void main(){{result={expr};}}"
        );
        let fs = compile_sampled_fragment(&src).unwrap();
        link(&vs, &fs).unwrap()
    };
    let size = program("vec4(float(textureSize(t)))");
    let read = program("texelFetch(t,1)");
    let plain = crate::triangle::sampled::program().unwrap();
    let buf = binding(6, &[0; 8], Format::Rgba8Unorm);
    let image = TextureInfo::probe(buf.mapping);
    for (i, p) in [&size, &read, &plain].into_iter().enumerate() {
        for (j, src) in [None, Some(buf), Some(image)].into_iter().enumerate() {
            assert_eq!(crate::triangle::texel::matches_image(p, src), i == j);
        }
    }
}

// The texture view can be replaced without changing the descriptor VA,
// stride, extent or data VA. Revalidate its conversion class at graph time.
#[test]
fn an_integer_sampler_rejects_a_different_interpretation_of_the_same_bytes() {
    use crate::triangle::texel::matches_image;
    let vs = compile_shader(
        ShaderStage::Vertex,
        "#version 330 core
    in vec2 p;void main(){gl_Position=vec4(p,0.0,1.0);}",
    )
    .unwrap();
    let three = [
        ("samplerBuffer", Format::Rgba8Unorm),
        ("isamplerBuffer", Format::Rgba8Sint),
        ("usamplerBuffer", Format::Rgba8Uint),
    ];
    let memory = [0, 0, 0, 0, 128, 255, 1, 42];
    for (i, (ty, format)) in three.into_iter().enumerate() {
        let src = format!(
            "#version 330 core\nuniform {ty} t;out vec4 result;
            void main(){{result=vec4(texelFetch(t,1));}}"
        );
        let fs = compile_sampled_fragment(&src).unwrap();
        let p = link(&vs, &fs).unwrap();
        let draws = [BatchDraw {
            program: &p,
            triangle: INPUT,
            uniforms: &[],
        }];
        let mut plan = Plan::new(&draws).unwrap();
        let expected = binding(6, &memory, format);
        plan.textures[0] = Some(expected);
        let encoded = plan.encode(BASE, 0x809).unwrap();
        let (space, vt, fs) = plan.graph(&encoded, map()).unwrap();
        assert_eq!(space.check(&vt).unwrap().handles(), [1, 3, 4, 6, 7]);
        assert_eq!(space.check(&fs).unwrap().handles(), [1, 2, 3, 4, 5, 6, 7]);
        let b = expected.texels().unwrap();
        let (out, at) = decode::Memory {
            geometry: BASE.geometry,
            shader: (BASE.code, &plan.code),
            descriptor: (b.table.gpu_va, &b.descriptor),
            data: (b.source.gpu_va, &memory),
        }
        .run(&encoded.draws[0]);
        assert_eq!(at, 4);
        assert_eq!(
            out.map(f32::from_bits),
            [
                [128. / 255., 1., 1. / 255., 42. / 255.],
                [-128., -1., 1., 42.],
                [128., 255., 1., 42.]
            ][i]
        );
        for (j, (_, other)) in three.into_iter().enumerate() {
            let texture = Some(binding(6, &memory, other));
            plan.textures[0] = texture;
            assert_eq!(matches_image(&p, texture), i == j);
            assert_eq!(plan.encode(BASE, 0x809).is_ok(), i == j);
            assert_eq!(plan.graph(&encoded, map()).is_ok(), i == j);
        }
    }
}
