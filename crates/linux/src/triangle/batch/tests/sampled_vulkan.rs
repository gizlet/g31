use super::*;
use crate::{
    BlockFormat, LinearMip, Sampler, SamplerParams, TextureFormat as Format,
    triangle::raster::TextureSource,
};

fn sampled() -> Program {
    let words = |src: &[u8]| {
        src.as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect::<Vec<_>>()
    };
    let vs = words(include_bytes!(
        "../../../../../compiler/tests/shaders/vulkan-sampled.vert.spv"
    ));
    let fs = words(include_bytes!(
        "../../../../../compiler/tests/shaders/vulkan-sampled.frag.spv"
    ));
    g31_compiler::graphics::link_spirv(&vs, "main", &fs, "main").unwrap()
}

fn allocation(h: u32, n: u64) -> Mapping {
    Mapping {
        handle: h,
        generation: h.into(),
        reservation: h.into(),
        gpu_va: u64::from(h + 1) << 24,
        size: n,
        ..map()[0]
    }
}

#[test]
fn noncontiguous_native_mips_and_vertex_fetch_share_only_disjoint_writeback_regions() {
    let program = sampled();
    assert_eq!(program.sampled_binding(), Some((0, 0)));
    crate::triangle::vertices::validate_shader(&program).unwrap();
    let draws = [BatchDraw {
        program: &program,
        uniforms: &[],
        triangle: INPUT,
    }; 2];
    let mut maps = map();
    maps[4].size = 128 << 10;
    let target = maps[4];
    let desc = allocation(6, 4096);
    for mode in [SampleMode::Single, SampleMode::Layered4] {
        let layers = u64::from(mode.color_planes());
        let range = 4096..4096 + layers * 16384;
        for (format, feature) in [
            (Format::Bgra8, 0),
            (
                Format::Block(BlockFormat::Astc {
                    width: 12,
                    height: 10,
                }),
                1 << 22,
            ),
        ] {
            let mut levels = [LinearMip::default(); 15];
            levels[0] = LinearMip {
                offset: 128,
                row_pitch: 128,
            };
            levels[1] = LinearMip {
                offset: 2048,
                row_pitch: 64,
            };
            levels[2] = LinearMip {
                offset: range.end as u32,
                row_pitch: 64,
            };
            let tex = TextureInfo {
                mapping: desc,
                size: [13, 11],
                levels: 3,
                clamped: true,
                srgb: true,
                sampler: Sampler::NEAREST,
                params: SamplerParams::default(),
                source: TextureSource::Mips(target, format, levels),
            };
            let mut plan = Plan::new(&draws).unwrap();
            plan.mode = mode;
            plan.output_offset = 4096;
            plan.suballocated = true;
            plan.texture_features = [feature, 0, 0, 0];
            plan.textures.fill(Some(tex));
            plan.stream = Some(
                Stream::checked(target, target, 3072, 8, 6, false, mode, Some(range.clone()))
                    .unwrap(),
            );
            let packet = plan.encode(BASE, 0x809).unwrap();
            let (space, vt, fs) = plan.graph(&packet, maps).unwrap();
            assert_eq!(space.check(&vt).unwrap().handles(), [1, 3, 4, 5, 6]);
            assert_eq!(space.check(&fs).unwrap().handles(), [1, 2, 3, 4, 5, 6]);
            let data = tex.descriptor_with_features(plan.texture_features).unwrap();
            for (i, mip) in levels[..3].iter().enumerate() {
                assert_eq!(
                    ptr(&data, 64 + 16 * i),
                    (target.gpu_va + u64::from(mip.offset)) | format.surface_tag()
                );
            }
            assert!(
                Stream::checked(
                    target,
                    target,
                    4096 - 44,
                    8,
                    6,
                    false,
                    mode,
                    Some(range.clone())
                )
                .is_err()
            );
            assert!(
                Stream::checked(
                    target,
                    target,
                    range.end - 4,
                    8,
                    6,
                    false,
                    mode,
                    Some(range.clone())
                )
                .is_err()
            );
            plan.suballocated = false;
            assert!(plan.graph(&packet, maps).is_err());
            plan.suballocated = true;
            levels[2].offset -= 64;
            plan.textures.fill(Some(TextureInfo {
                source: TextureSource::Mips(target, format, levels),
                ..tex
            }));
            assert!(plan.graph(&packet, maps).is_err());
        }
    }
}
