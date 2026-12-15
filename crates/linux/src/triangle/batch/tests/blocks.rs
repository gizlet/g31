//! A sampled shader with an immutable compressed or high precision upload.
//! The geometry and fragment jobs must both close over its *original* BO.
use super::*;
use crate::{
    BlockFormat, Filter, Sampler, SamplerParams, TextureFormat as Format, texture_bytes,
    triangle::{raster::TextureSource, sampled},
};

fn allocation(handle: u32, size: u64) -> Mapping {
    Mapping {
        handle,
        generation: handle.into(),
        reservation: handle.into(),
        gpu_va: u64::from(handle + 1) << 24,
        size,
        ..map()[0]
    }
}

#[test]
fn sampled_jobs_track_tagged_mips_and_rebound_storage_in_both_slots() {
    let program = sampled::program().unwrap();
    let draws = sampled::quad(&program);
    let size = [45, 29];
    let levels = 6;
    let sampler = Sampler {
        mip: Some(Filter::Linear),
        ..Sampler::NEAREST
    };
    for (format, srgb, mask) in [
        (
            Format::Block(BlockFormat::Astc {
                width: 10,
                height: 6,
            }),
            true,
            1 << 22,
        ),
        (Format::Block(BlockFormat::Etc2Rgba8), false, 1 << 3),
        (Format::Block(BlockFormat::EacR11Snorm), false, 1 << 17),
        (Format::Block(BlockFormat::Bc5Snorm), false, 1 << 13),
        (Format::Block(BlockFormat::Bc1Rgb), true, 1 << 7),
        (Format::R16Snorm, false, 0),
        (Format::Rg16Unorm, false, 0),
        (Format::Rgba16Float, false, 0),
    ] {
        let total = texture_bytes(size, levels, format).unwrap();
        let data = allocation(6, total.into());
        let upload = TextureInfo {
            size,
            levels: levels as u8,
            sampler,
            srgb,
            source: TextureSource::Inline(format),
            ..TextureInfo::probe(data)
        };
        let previous = upload.rebound(
            allocation(7, 4096),
            Sampler::NEAREST,
            SamplerParams::default(),
        );
        let current = previous.rebound(
            allocation(8, 4096),
            sampler,
            SamplerParams {
                bias: 0.5,
                ..Default::default()
            },
        );
        let mut plan = Plan::new(&draws).unwrap();
        plan.texture_features = [mask, 0, 0, 0];
        plan.textures.fill(Some(current));
        let mut packet = plan.encode(BASE, 0x809).unwrap();
        let (mut space, first, last) = plan.graph(&packet, map()).unwrap();
        assert_eq!(space.check(&first).unwrap().handles(), [1, 3, 4, 6, 8]);
        assert_eq!(space.check(&last).unwrap().handles(), [1, 2, 3, 4, 5, 6, 8]);
        space.remove(data.bo()).unwrap();
        space
            .insert(Mapping {
                generation: data.generation + 1,
                ..data
            })
            .unwrap();
        assert!(space.check(&first).is_err());
        assert!(space.check(&last).is_err());
        for at in [352, 360, 520] {
            packet.draws[1][at] ^= 1;
            assert!(
                !plan
                    .graph(&packet, map())
                    .is_ok_and(|(s, a, b)| s.check(&a).is_ok() && s.check(&b).is_ok())
            );
            packet.draws[1][at] ^= 1;
        }
        for bad in [
            Mapping {
                size: data.size - 1,
                ..data
            },
            Mapping { file: 2, ..data },
            Mapping {
                gpu_va: data.gpu_va + 16,
                ..data
            },
            Mapping { handle: 8, ..data },
            map()[4],
        ] {
            plan.textures.fill(Some(TextureInfo {
                source: TextureSource::Levels(bad, format),
                ..current
            }));
            assert!(plan.graph(&packet, map()).is_err(), "{format:?}, {bad:?}");
        }
        plan.textures.fill(Some(current));
        if mask != 0 {
            plan.texture_features = [!mask, u64::MAX, u64::MAX, u64::MAX];
            assert!(plan.graph(&packet, map()).is_err());
            plan.texture_features = [mask, 0, 0, 0];
        }
        plan.textures.fill(Some(upload));
        let inline = plan.encode(BASE, 0x809).unwrap();
        let (space, a, b) = plan.graph(&inline, map()).unwrap();
        assert_eq!(space.check(&a).unwrap().handles(), [1, 3, 4, 6]);
        assert_eq!(space.check(&b).unwrap().handles(), [1, 2, 3, 4, 5, 6]);
        plan.textures.fill(Some(TextureInfo {
            mapping: Mapping {
                size: data.size - 1,
                ..data
            },
            ..upload
        }));
        assert!(plan.graph(&inline, map()).is_err());
    }
}
