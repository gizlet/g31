use super::*;
use crate::{
    Filter, SampledImage, Sampler, SamplerParams, Wrap,
    submit::faults,
    triangle::raster::{ImageView, Plane, TextureSource},
};
use g31_bifrost::texture::Format;
use g31_compiler::graphics::{compile_sampled_fragment, compile_uv_vertex, link};

pub(super) fn paired_program() -> Program {
    let vs=compile_uv_vertex("#version 300 es\nprecision highp float;in vec2 position;in vec2 tex;out vec2 uv;void main(){uv=tex;gl_Position=vec4(position,0.0,1.0);}").unwrap();
    let fs=compile_sampled_fragment("#version 300 es\nprecision highp float;in vec2 uv;uniform sampler2D a;uniform sampler2D b;out vec4 color;void main(){color=texture(a,uv)+texture(b,uv);}").unwrap();
    let p = link(&vs, &fs).unwrap();
    assert_eq!(p.sampler(), Some("a"));
    assert_eq!(p.second_sampler(), Some("b"));
    p
}
fn mapping(id: u32, size: u64) -> Mapping {
    Mapping {
        gpu_va: u64::from(id + 1) << 24,
        generation: id.into(),
        handle: id,
        reservation: id.into(),
        size,
        ..map()[0]
    }
}
pub(super) fn trilinear(id: u32) -> TextureInfo {
    let size = [1024; 2];
    let bytes = crate::texture_bytes(size, 11, Format::Rgba8).unwrap();
    TextureInfo {
        size,
        levels: 11,
        sampler: Sampler {
            min: Filter::Linear,
            mag: Filter::Linear,
            mip: Some(Filter::Linear),
            wrap: [Wrap::Repeat; 2],
        },
        ..TextureInfo::probe(mapping(id, bytes.into()))
    }
}
fn verify(p: &Plan<'_>, pkt: &Packet) -> io::Result<[Vec<u32>; 2]> {
    let mut maps = map();
    maps[2].size = 65536;
    let (space, a, b) = p.graph(pkt, maps)?;
    let a = space.check(&a).map_err(io::Error::other)?;
    let b = space.check(&b).map_err(io::Error::other)?;
    Ok([a.handles().to_vec(), b.handles().to_vec()])
}

#[test]
fn independent_mips_filtering_and_shared_sources_survive_both_job_slots() {
    let p = paired_program();
    let draws = crate::triangle::sampled::quad(&p);
    let mut plan = Plan::new(&draws).unwrap();
    for state in &mut plan.states {
        state.uv = Some([[0., 0.], [1., 0.], [0., 1.]]);
    }
    let a = trilinear(6);
    let b = trilinear(7);
    let view = b.rebound(
        mapping(8, 4096),
        Sampler {
            wrap: [Wrap::Clamp; 2],
            ..b.sampler
        },
        SamplerParams {
            bias: 0.5,
            ..Default::default()
        },
    );
    plan.textures.fill(Some(a));
    assert!(plan.encode(BASE, 0x809).is_err());
    plan.secondary = vec![Some(&b), Some(&view)];
    let mut packet = plan.encode(BASE, 0x809).unwrap();
    let pins = [vec![1, 3, 4, 6, 7, 8], vec![1, 2, 3, 4, 5, 6, 7, 8]];
    assert_eq!(verify(&plan, &packet).unwrap(), pins);
    for (i, record) in packet.draws.iter().enumerate() {
        let gpu = BASE.geometry + (i * GEOMETRY_BYTES) as u64;
        assert_eq!(ptr(record, 352), gpu + 2112);
        assert_eq!(ptr(record, 360), gpu + 2176);
        assert_eq!(ptr(record, 520) as u32, 0x20002);
        assert_eq!(ptr(record, 2128), a.mapping.gpu_va + 64);
        assert_eq!(ptr(record, 2160), [b, view][i].mapping.gpu_va + 64);
    }
    assert_ne!(&packet.draws[1][2176..2208], &packet.draws[1][2208..2240]);
    for at in [
        352, 360, 520, 522, 2112, 2128, 2144, 2160, 2176, 2208, 2216, 2239,
    ] {
        packet.draws[1][at] ^= 1;
        assert!(verify(&plan, &packet).is_err(), "byte {at}");
        packet.draws[1][at] ^= 1;
    }
    let mut short = b;
    short.mapping.size -= 1;
    let mut stale = b;
    stale.mapping.generation += 1;
    let mut alias = b;
    alias.mapping.reservation = map()[4].reservation;
    let mut conflict = a;
    conflict.levels = 1;
    conflict.sampler = Sampler::NEAREST;
    for t in [&short, &stale, &alias, &conflict] {
        plan.secondary[1] = Some(t);
        let result = plan.encode(BASE, 0x809).and_then(|pkt| verify(&plan, &pkt));
        assert!(result.is_err(), "accepted {t:?}");
    }
    plan.secondary.fill(Some(&a));
    let shared = plan.encode(BASE, 0x809).unwrap();
    assert_eq!(
        verify(&plan, &shared).unwrap(),
        [vec![1, 3, 4, 6], vec![1, 2, 3, 4, 5, 6]]
    );
}

fn plane(d: &Device, id: u32) -> SampledImage {
    let b = Buffer::retirement_fixture_at(d, id);
    let texels = Buffer::retirement_fixture_at(d, id + 1);
    SampledImage::new(ImageView {
        info: TextureInfo {
            source: TextureSource::Plane(Plane {
                mapping: texels.mapping(),
                depth_pair: false,
                layout: crate::StorageLayout::Linear,
                stride: 64,
                offset: 0,
                format: Format::Rgba8,
            }),
            ..TextureInfo::probe(b.mapping())
        },
        buffer: b,
        source: Some(texels),
        second: None,
        attachment_load: false,
    })
}
#[test]
fn pairs_reject_foreign_or_nested_views_and_pin_each_plane_only_during_use() {
    let device = faults::fixture();
    let a = plane(&device, 6);
    let b = plane(&device, 8);
    let pair = device.sample_pair(&a, &b).unwrap();
    assert!(device.sample_pair(&a, &pair).is_err());
    assert!(device.sample_pair(&pair, &a).is_err());
    assert!(
        device
            .sample_pair(&a, &plane(&faults::fixture(), 8))
            .is_err()
    );
    assert!(
        device
            .resample(&pair, Sampler::NEAREST, SamplerParams::default())
            .is_err()
    );
    let p = paired_program();
    let draws = crate::triangle::sampled::quad(&p);
    let mut plan = Plan::new(&draws).unwrap();
    plan.bind_texture(0, &pair).unwrap();
    plan.bind_texture(1, &pair).unwrap();
    assert_eq!(plan.sampled_planes.len(), 2);
    let pixels = b.source.as_ref().unwrap();
    let writer = pixels.begin_image_write(None).unwrap();
    assert!(SampleReads::acquire(&plan.sampled_planes).is_err());
    writer.complete();
    let reads = SampleReads::acquire(&plan.sampled_planes).unwrap();
    for view in [&a, &b] {
        assert!(
            view.source
                .as_ref()
                .unwrap()
                .begin_image_write(None)
                .is_err()
        );
    }
    drop(reads);
    drop(pixels.begin_image_write(None).unwrap());
    assert!(pair.validate(&device).is_err());
}
