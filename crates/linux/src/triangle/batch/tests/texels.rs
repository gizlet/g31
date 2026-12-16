//! Exercise the same encoder the Linux submission path uses. Distinguish
//! recorded UBO selections from the size and address of each bound view.
use super::*;
use crate::triangle::raster::TextureSource;
use g31_bifrost::texel::{Format, View};
use g31_compiler::graphics::{compile_sampled_fragment, compile_shader, link};
#[path = "../../../../../compiler/tests/texel_buffer/decode.rs"]
mod decode;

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
