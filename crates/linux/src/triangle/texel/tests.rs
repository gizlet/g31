use super::super::{
    Addresses, GEOMETRY_BYTES, INPUT, SampleMode, ShaderStage, batch_graph, triangle,
};
use super::*;
use g31_compiler::graphics::{compile_sampled_fragment, compile_shader, link};
use raster::{TextureInfo, TextureSource};

const N: u64 = 64 * 64 * 4;
const A: Addresses = Addresses {
    geometry: 0x02000000,
    fragment: 0x03000000,
    code: 0x04000000,
    heap: 0x05000000,
    target: 0x06000000,
};
fn allocation(id: u32) -> Mapping {
    Mapping {
        file: 1,
        handle: id,
        generation: id.into(),
        gpu_va: (u64::from(id) + 1) << 24,
        size: match id {
            1 => 16384,
            4 => 2 << 20,
            5 => N,
            _ => 4096,
        },
        reservation: id.into(),
        bda: false,
    }
}
fn map() -> [Mapping; 5] {
    std::array::from_fn(|i| allocation(i as u32 + 1))
}
fn shader() -> Program {
    let vs = compile_shader(
        ShaderStage::Vertex,
        "#version 330 core
        in vec2 position;void main(){gl_Position=vec4(position,0.0,1.0);}",
    )
    .unwrap();
    let fs = compile_sampled_fragment(
        "#version 330 core
        layout(std140) uniform State {int pick;};uniform samplerBuffer palette;
        out vec4 result;void main(){result=texelFetch(palette,pick);}",
    )
    .unwrap();
    link(&vs, &fs).unwrap()
}
fn binding() -> Binding {
    let table = allocation(6);
    let source = allocation(7);
    let size = 1024;
    let format = Format::Rgba8Unorm;
    let prepared = View {
        gpu: source.gpu_va,
        bytes: source.size,
        offset: 0,
        size,
        format,
    }
    .prepare(table.gpu_va)
    .unwrap();
    Binding {
        table,
        source,
        size,
        format,
        descriptor: *prepared.descriptor(),
    }
}
fn info(b: Binding) -> TextureInfo {
    TextureInfo {
        source: TextureSource::Texels(b.source, b.size, b.format, b.descriptor),
        ..TextureInfo::probe(b.table)
    }
}
fn packet(p: &Program, b: Binding, n: usize) -> triangle::Jobs<&[u8]> {
    let mut a = A;
    a.geometry += (n * GEOMETRY_BYTES) as u64;
    let view = b.prepare().unwrap();
    let values = [f32::from_bits(n as u32)];
    let vp = p.push(ShaderStage::Vertex, INPUT.size, &values).unwrap();
    let fp = p.push_for_buffer(INPUT.size, &values, 0, &view).unwrap();
    let mut img = INPUT
        .encode_linked(
            a,
            0x809,
            triangle::Stages {
                code: p.code(),
                fragment_entry: p.fragment_entry(),
                vertex_push: &vp,
                fragment_push: &fp,
                varying: false,
            },
        )
        .unwrap();
    view.bind(&mut img.geometry, a.geometry, p.texel_count_slot().unwrap())
        .unwrap();
    img
}
fn record<'a>(
    p: &'a Program,
    data: &'a [u8; GEOMETRY_BYTES],
    texture: Option<TextureInfo>,
) -> Record<'a> {
    Record {
        packed: None,
        geometry: data,
        counter: None,
        program: Some(p),
        code_bytes: p.code().len() as u64,
        code_offset: 0,
        texture,
        secondary: None,
        multi_textures: None,
        multi_table_off: None,
        ubuf_off: None,
        texel_extent: None,
        fetch: None,
        polygon: None,
        indirect: None,
        blends: [None; 8],
        vertices: 3,
        programmable: false,
    }
}
fn checked(
    records: &[Record<'_>],
    fragment: &[u8],
    maps: [Mapping; 5],
) -> io::Result<[Vec<u32>; 2]> {
    let (space, a, b) = batch_graph(
        maps,
        records,
        (0, fragment),
        0,
        N,
        crate::StorageLayout::Linear,
        [crate::TargetFormat::Rgba8; 8],
        None,
        true,
        SampleMode::Single,
        None,
        [0; 4],
        false,
        false,
    )?;
    let check = |chain| {
        space
            .check(chain)
            .map(|c| c.handles().to_vec())
            .map_err(io::Error::other)
    };
    Ok([check(&a)?, check(&b)?])
}

#[test]
fn both_js_slots_reach_the_validated_table_and_the_texture_data() {
    let program = shader();
    let mut binding = binding();
    for format in [Format::R8Unorm, Format::Rgba8Unorm, Format::Rgba32Float] {
        binding.format = format;
        binding.descriptor = *View {
            gpu: binding.source.gpu_va,
            bytes: binding.source.size,
            offset: 0,
            size: binding.size,
            format,
        }
        .prepare(binding.table.gpu_va)
        .unwrap()
        .descriptor();
        let jobs = packet(&program, binding, 0);
        let validate = |record| checked(&[record], &jobs.fragment, map());
        let (g, src) = (&jobs.geometry, Some(info(binding)));
        assert_eq!(
            validate(record(&program, g, src)).unwrap(),
            [vec![1, 3, 4, 6, 7], vec![1, 2, 3, 4, 5, 6, 7]]
        );
        assert!(validate(record(&program, g, None)).is_err());
        assert!(validate(record(&program, g, Some(TextureInfo::probe(binding.table)))).is_err());
        for i in 0..DESCRIPTOR_BYTES {
            let mut changed = binding;
            changed.descriptor[i] ^= 1;
            assert!(
                validate(record(&program, g, Some(info(changed)))).is_err(),
                "descriptor {i}"
            );
        }
        let count = triangle::FS_PUSH + 4 * usize::from(program.texel_count_slot().unwrap());
        for field in [
            352,
            360,
            368,
            384,
            392,
            520,
            524,
            526,
            561,
            562,
            count,
            count + 3,
        ] {
            let mut bad = *g;
            bad[field] ^= if field == 561 { 128 } else { 1 };
            assert!(
                checked(&[record(&program, &bad, src)], &jobs.fragment, map()).is_err(),
                "job {field}"
            );
        }
    }
}

#[test]
fn source_owner_lease_alias_range_and_generation_rejections() {
    let p = shader();
    let b = binding();
    let jobs = packet(&p, b, 0);
    let accepted = |binding, maps| {
        checked(
            &[record(&p, &jobs.geometry, Some(info(binding)))],
            &jobs.fragment,
            maps,
        )
        .is_ok()
    };
    for mapping in [
        Mapping {
            file: 2,
            ..b.source
        },
        Mapping {
            size: b.size - 1,
            ..b.source
        },
        Mapping {
            handle: 0,
            ..b.source
        },
        Mapping {
            gpu_va: b.source.gpu_va + 64,
            ..b.source
        },
        Mapping {
            reservation: b.table.reservation,
            ..b.source
        },
        Mapping {
            handle: 1,
            generation: 12,
            ..b.source
        },
    ] {
        assert!(!accepted(
            Binding {
                source: mapping,
                ..b
            },
            map()
        ));
    }
    for mapping in [
        Mapping { file: 2, ..b.table },
        Mapping {
            size: 39,
            ..b.table
        },
        Mapping {
            handle: b.source.handle,
            ..b.table
        },
        Mapping {
            gpu_va: b.table.gpu_va + 32,
            ..b.table
        },
    ] {
        assert!(!accepted(
            Binding {
                table: mapping,
                ..b
            },
            map()
        ));
    }
    for size in [0, 1, 1023, 1025, 1026, 1027, 1028, u64::MAX] {
        assert!(!accepted(Binding { size, ..b }, map()));
    }
    assert!(!accepted(
        Binding {
            format: Format::Rgba32Float,
            ..b
        },
        map()
    ));
    for i in 0..5 {
        let mut maps = map();
        maps[i].reservation = b.source.reservation;
        assert!(!accepted(b, maps));
        maps[i].reservation = b.table.reservation;
        assert!(!accepted(b, maps));
    }
}

#[test]
fn reused_read_only_table_never_accepts_an_alternate_descriptor_or_stale_handle() {
    let p = shader();
    let b = binding();
    let one = packet(&p, b, 0);
    let two = packet(&p, b, 1);
    let mut draw = [one.geometry, two.geometry];
    triangle::chain_draws(A.geometry, &mut draw).unwrap();
    let check = |other| {
        checked(
            &[
                record(&p, &draw[0], Some(info(b))),
                record(&p, &draw[1], Some(info(other))),
            ],
            &one.fragment,
            map(),
        )
    };
    assert_eq!(
        check(b).unwrap(),
        [vec![1, 3, 4, 6, 7], vec![1, 2, 3, 4, 5, 6, 7]]
    );
    let mut stale = b;
    stale.source.generation += 1;
    assert!(check(stale).is_err());
    let mut other = b;
    other.source = allocation(8);
    other.descriptor[..8].copy_from_slice(&(other.source.gpu_va | 1).to_le_bytes());
    other.prepare().unwrap();
    assert!(check(other).is_err());
}

#[test]
fn no_unreferenced_attribute_table_on_normal_fragments() {
    let image = INPUT.encode(A, 0x809).unwrap();
    for offset in [384, 392, 524] {
        let mut bad = INPUT.encode(A, 0x809).unwrap();
        bad.geometry[offset] ^= 64;
        assert!(super::super::graph(map(), &bad, N, None).is_err());
    }
    assert!(super::super::graph(map(), &image, N, None).is_ok());
}

#[test]
fn external_stream_in_another_draw_cannot_alias_private_texel_storage() {
    let p = shader();
    let b = binding();
    let jobs = packet(&p, b, 0);
    for id in [b.source.reservation, b.table.reservation, 8] {
        let mut other = record(&p, &jobs.geometry, None);
        let m = Mapping {
            reservation: id,
            ..allocation(8)
        };
        let stream = super::super::vertices::Stream::new(m, map()[4], 0, 8, 3, false).unwrap();
        other.fetch = Some(stream.fetch(0).unwrap());
        let records = [record(&p, &jobs.geometry, Some(info(b))), other];
        assert_eq!(validate_roles(&records, map(), None, None).is_ok(), id == 8);
    }
}

#[test]
fn oversized_extent_that_rounds_to_the_same_descriptor_is_rejected() {
    let mut b = binding();
    b.source.size = 2 << 20;
    b.size = 65536 * 4;
    b.descriptor = *View {
        gpu: b.source.gpu_va,
        bytes: b.source.size,
        offset: 0,
        size: b.size,
        format: b.format,
    }
    .prepare(b.table.gpu_va)
    .unwrap()
    .descriptor();
    b.prepare().unwrap();
    for extra in [1, 3, 4, 4096] {
        assert!(
            Binding {
                size: b.size + extra,
                ..b
            }
            .prepare()
            .is_err()
        );
    }
}
