//! Two normalized 2D inputs share the geometry record's spare tables.
//! Keep the original mip arrays and all pixel storage read-only.
use super::{Device, SampledImage, TextureInfo, invalid, io};
use std::sync::Arc;
impl Device {
    /// Bind in linked sampler order. Pixel addresses, mips and filtering
    /// come from two frozen views. The views can share read-only storage.
    pub fn sample_pair(
        &self,
        first: &SampledImage,
        second: &SampledImage,
    ) -> io::Result<SampledImage> {
        for view in [first, second] {
            if view.second.is_some() || view.attachment_load || !ordinary(view.info) {
                return Err(invalid("expected two ordinary sampled images"));
            }
            view.validate(self)?;
        }
        Ok(SampledImage {
            second: Some(Arc::new(second.clone())),
            ..first.clone()
        })
    }
}
pub(in crate::triangle) fn ordinary(info: TextureInfo) -> bool {
    info.texels().is_none() && !info.plane().is_some_and(|p| p.depth_pair)
}
pub(in crate::triangle) fn matches(program: &crate::triangle::Program, second: bool) -> bool {
    program.second_sampler().is_some() == second
        && (!second
            || (program.needs_sampled_image()
                && !program.buffer_sampler()
                && !program.writes_point_size()
                && program.clip_distance_mask() == 0
                && !program.polygon_input()
                && !program.restores_depth()
                && program.interpolator_count() <= 2))
}

pub(in crate::triangle) fn descriptors(
    a: TextureInfo,
    b: TextureInfo,
    features: [u64; 4],
) -> io::Result<[[u8; g31_bifrost::texture::TEXTURE_BYTES]; 2]> {
    if !ordinary(a) || !ordinary(b) {
        return Err(invalid("missing ordinary sampler view"));
    }
    let tables = [
        a.descriptor_with_features(features)?,
        b.descriptor_with_features(features)?,
    ];
    if a.mapping.bo() == b.mapping.bo() && tables[0][64..] != tables[1][64..] {
        return Err(invalid("conflicting mip tables in a single allocation"));
    }
    Ok(tables)
}
