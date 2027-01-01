//! Tables with the textures and with the samplers that shaders look into.
use super::*;
use crate::triangle::TextureTable;
use encode::Memory;
use raster::tables::DESCRIPTOR;

/// Look at an image and at those behind it. Returns how much room `place`
/// needs for them.
pub(super) fn room(device: &Device, image: &SampledImage) -> io::Result<usize> {
    let (mut views, mut surfaces, mut stays) = (0, 0, false);
    for view in image.views() {
        let tables = view.tables(device)?;
        views += 1;
        surfaces += tables.room();
        stays |= !tables.can_move();
    }
    Ok(match views {
        1 if stays => 0,
        _ => (2 * DESCRIPTOR * views).next_multiple_of(64) + surfaces + 64,
    })
}

/// Addresses of the textures and of the samplers of an image that `room` has
/// looked at, for a draw with this program.
pub(super) fn place(
    image: &SampledImage,
    program: Option<&Program>,
    memory: &mut Memory<'_>,
) -> io::Result<[u64; 2]> {
    let views = image.view_count();
    if views == 1 && !image.known_tables()?.can_move() {
        // The view has just such tables itself.
        let pair = image.info.plane().is_some_and(|p| p.depth_pair);
        let table = TextureTable::new(pair, program);
        return Ok(table.addresses(image.info.mapping.gpu_va));
    }
    let bytes = DESCRIPTOR * views;
    let (table, gpu) = memory.take(2 * bytes, 64);
    for (i, view) in image.views().enumerate() {
        let tables = view.known_tables()?;
        let (surfaces, address) = memory.take(tables.room(), 64);
        let descriptors = tables.place(memory.behind(surfaces), address);
        for (part, descriptor) in descriptors.iter().enumerate() {
            let to = memory.behind(table + part * bytes + i * DESCRIPTOR);
            to[..DESCRIPTOR].copy_from_slice(descriptor);
        }
    }
    Ok([gpu, gpu + bytes as u64])
}

/// All memory besides that of the tables which lookups in these images read.
pub(super) fn buffers<'a>(
    images: impl Iterator<Item = &'a SampledImage>,
) -> io::Result<Vec<Buffer>> {
    let mut buffers: Vec<Buffer> = Vec::new();
    for view in images.flat_map(SampledImage::views) {
        if !view.known_tables()?.can_move() {
            buffers.push(view.buffer.clone());
        }
        buffers.extend(view.source.clone());
    }
    Ok(unique(buffers))
}
