use super::*;
use g31_bifrost::texture::Wrap;

const GPU: Mapping = Mapping {
    handle: 7,
    generation: 1,
    gpu_va: 0x0400_0000,
    size: 1 << 20,
    reservation: 7,
    file: 1,
    bda: false,
};

fn info(size: [u32; 2], layers: Layers, levels: usize, texels: Texels) -> TextureInfo {
    TextureInfo {
        size,
        levels: levels as u8,
        clamped: true,
        source: TextureSource::Images(None, Images { layers, texels }),
        ..TextureInfo::probe(GPU)
    }
}
fn word(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
/// The whole allocation, whose images have their number in every texel.
fn upload(info: TextureInfo) -> (Plan, Vec<u8>) {
    let images = info.images().unwrap();
    let levels = usize::from(info.levels);
    let plan = Plan::new(images, info.size, levels).unwrap();
    let mut out = vec![0xee; plan.bytes as usize];
    let source: Vec<Vec<u8>> = (0..64 * levels)
        .map(|i| {
            let [w, h] = info.size.map(|n| (n >> (i % levels)).max(1));
            vec![number(i / levels, i % levels); (4 * w * h) as usize]
        })
        .collect();
    let texels = |image: usize, mip: usize| Ok(source[image * levels + mip].as_slice());
    plan.write(info.size, &texels, &mut out).unwrap();
    (plan, out)
}
fn number(image: usize, mip: usize) -> u8 {
    (16 * image + mip + 1) as u8
}

#[test]
fn an_array_has_all_levels_of_a_layer_before_the_next_one() {
    let array = info([20, 6], Layers::Array(3), 3, Texels::Rows(Format::Rgba8));
    let (plan, out) = upload(array);
    let table = array.table(&plan).unwrap();
    assert_eq!((array.surfaces(), table.len()), (9, 9 * 16));
    // Behind the head and the table, in lines of the cache.
    assert_eq!(plan.first, 256);
    let mut at = GPU.gpu_va + 256;
    let head = array.descriptor().unwrap();
    assert_eq!(u64::from(word(&head, 16)), GPU.gpu_va + 64);
    assert_eq!(word(&head, 24), 2);
    for i in 0..9 {
        let (w, h) = [(20, 6), (10, 3), (5, 1)][i % 3];
        let pitch = (4 * w as u32).next_multiple_of(64);
        let entry = &table[16 * i..][..16];
        assert_eq!(u64::from(word(entry, 0)), at);
        assert_eq!([word(entry, 8), word(entry, 12)], [pitch, pitch * h]);
        let offset = (at - GPU.gpu_va) as usize;
        for y in 0..h {
            let row = &out[offset + (pitch * y) as usize..][..4 * w];
            assert!(row.iter().all(|&v| v == number(i / 3, i % 3)), "{i}");
        }
        let tagged = u64::from_le_bytes(entry[..8].try_into().unwrap());
        let strides = u64::from_le_bytes(entry[8..].try_into().unwrap());
        assert_eq!(array.entry(&head, 64, i).unwrap(), [tagged, strides]);
        let bytes = u64::from(pitch * h);
        assert_eq!(array.mip_span(i, tagged, strides).unwrap(), (at, bytes));
        assert!(array.mip_span(i, tagged + 64, strides).is_err());
        at += bytes;
    }
    assert_eq!(at, GPU.gpu_va + u64::from(plan.bytes));
    assert!(array.entry(&head, 64, 9).is_err() || array.mip_span(9, 0, 0).is_err());
}

#[test]
fn a_volume_has_half_as_many_slices_on_each_level() {
    let volume = info([7, 3], Layers::Volume(16), 5, Texels::Rows(Format::Rgba8));
    let (plan, out) = upload(volume);
    let table = volume.table(&plan).unwrap();
    assert_eq!((volume.surfaces(), table.len()), (5, 5 * 16));
    let mut at = plan.first as usize;
    for mip in 0..5 {
        let rows = [3, 1, 1, 1, 1][mip];
        let entry = &table[16 * mip..][..16];
        assert_eq!(u64::from(word(entry, 0)), GPU.gpu_va + at as u64);
        // The stride is that of one slice.
        assert_eq!([word(entry, 8), word(entry, 12)], [64, 64 * rows]);
        let strides = u64::from_le_bytes(entry[8..].try_into().unwrap());
        let span = volume.mip_span(mip, GPU.gpu_va + at as u64, strides);
        assert_eq!(span.unwrap().1, u64::from(64 * rows) * (16 >> mip));
        for slice in 0..16 >> mip {
            assert_eq!(out[at], number(slice, mip), "slice {slice} of level {mip}");
            at += 64 * rows as usize;
        }
    }
    assert_eq!(at, out.len());

    // Another sampler has the same table.
    let rebound = volume.rebound(
        Mapping {
            handle: 8,
            gpu_va: 0x0300_0000,
            size: 4096,
            reservation: 8,
            ..GPU
        },
        Sampler::NEAREST,
        SamplerParams {
            wrap_r: Wrap::Repeat,
            ..Default::default()
        },
    );
    assert_eq!(rebound.separate_storage(), Some(GPU));
    assert!(rebound.shares_table() && !volume.shares_table());
    let head = rebound.descriptor().unwrap();
    assert_eq!(u64::from(word(&head, 16)), GPU.gpu_va + 64);
    assert_eq!(word(&head, 32) >> 8 & 15, 8);
    assert_eq!(
        rebound.entry(&head, 64, 4).unwrap()[0],
        volume.entry(&head, 64, 4).unwrap()[0]
    );
    let short = TextureInfo {
        mapping: Mapping {
            size: u64::from(plan.bytes) - 1,
            ..GPU
        },
        ..volume
    };
    assert!(short.descriptor().is_err());
}

#[test]
fn a_cube_can_be_stored_in_tiles_with_fewer_bits() {
    let gray = Packing::smallest(&[&[7, 7, 7, 255]]);
    for packing in [Packing::RGBA8, gray] {
        let cube = info([32, 32], Layers::Cube, 6, Texels::Tiles(packing));
        let images = cube.images().unwrap();
        let plan = Plan::new(images, [32, 32], 6).unwrap();
        let mut out = vec![0xee; plan.bytes as usize];
        let level = |image: usize, mip: usize| {
            let v = number(image, mip);
            let texels: Vec<u8> = [v, v, v, 255].repeat((32 >> mip) * (32 >> mip));
            Ok(&*texels.leak())
        };
        plan.write([32, 32], &level, &mut out).unwrap();
        let table = cube.table(&plan).unwrap();
        assert_eq!(table.len(), 36 * 16);
        for i in 0..36 {
            let entry = &table[16 * i..][..16];
            let at = (u64::from(word(entry, 0)) - GPU.gpu_va) as usize;
            assert_eq!(out[at], number(i / 6, i % 6), "surface {i}");
            // Whole tiles, also for the small levels.
            assert!(word(entry, 12).is_multiple_of(256));
        }
        let head = cube.descriptor().unwrap();
        assert_eq!(word(&head, 0) >> 4 & 3, 0);
        let border = Sampler {
            wrap: [Wrap::Border; 2],
            ..Sampler::NEAREST
        };
        assert_eq!(images.serves(border), packing == Packing::RGBA8);
    }
}

#[test]
fn sizes_that_no_buffer_has_are_refused() {
    let rows = Texels::Rows(Format::Rgba32Float);
    let plan = |size, layers, levels| {
        let images = Images {
            layers,
            texels: rows,
        };
        Plan::new(images, size, levels)
    };
    assert!(plan([4096; 2], Layers::Array(64), 1).is_err());
    assert!(plan([4096; 2], Layers::Array(2), 13).is_ok());
    assert!(plan([4, 4], Layers::Cube, 0).is_err());
    assert!(plan([4, 4], Layers::Cube, MAX_MIPS + 1).is_err());
}

#[test]
fn lookups_find_memory_behind_the_last_row_of_some_blocks() {
    use g31_bifrost::texture::BlockFormat;
    let bytes = |height, levels| {
        let format = Format::Block(BlockFormat::Astc { width: 8, height });
        let images = Images {
            layers: Layers::Array(3),
            texels: Texels::Rows(format),
        };
        let plan = Plan::new(images, [80, 40], levels).unwrap();
        plan.bytes - plan.first
    };
    // Ten blocks of 16 bytes are in a row, which takes 192 bytes.
    assert_eq!(bytes(8, 1), 3 * 5 * 192);
    assert_eq!(bytes(5, 1), 3 * 8 * 192 + 192);
    assert_eq!(bytes(6, 1), 3 * 7 * 192 + 192);
    // The row behind is as long as those of the last level.
    assert_eq!(bytes(8, 2), 3 * (5 * 192 + 3 * 128));
    assert_eq!(bytes(5, 2), 3 * (8 * 192 + 4 * 128) + 128);
}

#[test]
fn placed_images_have_their_table_behind_the_descriptors() {
    const VIEW: Mapping = Mapping {
        handle: 8,
        gpu_va: 0x0500_0000,
        size: 4096,
        reservation: 8,
        ..GPU
    };
    let at = |offset, row_pitch| LinearMip { offset, row_pitch };
    let mut placement = Placement {
        levels: [LinearMip::default(); MAX_MIPS],
        image: 0x1000,
    };
    placement.levels[..2].copy_from_slice(&[at(0x240, 128), at(0x100, 64)]);
    let placed = |layers, placement| TextureInfo {
        source: TextureSource::Placed(
            GPU,
            Images {
                layers,
                texels: Texels::Rows(Format::Rgba8),
            },
            placement,
        ),
        mapping: VIEW,
        ..info([20, 6], layers, 2, Texels::Rows(Format::Rgba8))
    };
    let array = placed(Layers::Array(3), placement);
    let plan = array.plan(array.images().unwrap()).unwrap();
    let head = array.descriptor().unwrap();
    assert_eq!(u64::from(word(&head, 16)), VIEW.gpu_va + 64);
    assert!(!array.shares_table() && array.shared());
    let table = array.table(&plan).unwrap();
    for (i, entry) in table.as_chunks::<16>().0.iter().enumerate() {
        let (offset, pitch, rows) = [(0x240, 128, 6), (0x100, 64, 3)][i % 2];
        let start = 0x1000 * (i / 2) as u32 + offset;
        assert_eq!(u64::from(word(entry, 0)), GPU.gpu_va + u64::from(start));
        assert_eq!([word(entry, 8), word(entry, 12)], [pitch, pitch * rows]);
        assert_eq!(array.external(i), Some(at(start, pitch)));
    }
    assert_eq!(plan.bytes, 0x2000 + 0x240 + 128 * 6);
    // The slices of a volume are one surface.
    let volume = placed(Layers::Volume(5), placement);
    assert_eq!(volume.surfaces(), 2);
    let plan = volume.plan(volume.images().unwrap()).unwrap();
    assert_eq!(plan.bytes, 0x240 + 5 * 128 * 6);
    // Too narrow rows, or images beyond the end of the memory.
    let mut wrong = placement;
    wrong.levels[0].row_pitch = 64;
    assert!(placed(Layers::Array(3), wrong).descriptor().is_err());
    wrong = placement;
    wrong.image = 1 << 19;
    assert!(placed(Layers::Array(3), wrong).descriptor().is_err());
}
