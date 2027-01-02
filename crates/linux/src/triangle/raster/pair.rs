//! Two normalized 2D inputs share the geometry record's spare tables.
//! Keep the original mip arrays and all pixel storage read-only.
use super::{Device, ImageView, SampledImage, TextureInfo, invalid, io};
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
        Ok(SampledImage::new(ImageView {
            second: Some(second.clone()),
            ..ImageView::clone(first)
        }))
    }

    /// Bind ordinary sampled images in linked sampler order.
    pub fn sample_multi(&self, views: &[&SampledImage]) -> io::Result<SampledImage> {
        if views.is_empty() || views.len() > g31_bifrost::texture::pair::MAX_MULTI_SAMPLERS {
            return Err(invalid("wrong number of sampled images"));
        }
        if views.len() == 1 {
            views[0].validate(self)?;
            return Ok(views[0].clone());
        }
        for view in views {
            if view.second.is_some() || view.attachment_load || !ordinary(view.info) {
                return Err(invalid("expected ordinary single sampled images"));
            }
            view.validate(self)?;
        }
        let mut chain = views[views.len() - 1].clone();
        for &view in views[..views.len() - 1].iter().rev() {
            chain = SampledImage::new(ImageView {
                second: Some(chain),
                ..ImageView::clone(view)
            });
        }
        Ok(chain)
    }
}
pub(in crate::triangle) fn ordinary(info: TextureInfo) -> bool {
    info.texels().is_none() && !info.plane().is_some_and(|p| p.depth_pair)
}
pub(in crate::triangle) fn matches_views(
    program: &crate::triangle::Program,
    view_count: usize,
) -> bool {
    if program.is_general() || program.kernel().is_some() {
        return program.sampler_count() == view_count;
    }
    matches(program, view_count == 2) && (view_count <= 2)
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

pub(in crate::triangle) fn multi_descriptors(
    views: &[TextureInfo],
    features: [u64; 4],
) -> io::Result<Vec<[u8; g31_bifrost::texture::TEXTURE_BYTES]>> {
    if views.is_empty() || views.len() > g31_bifrost::texture::pair::MAX_MULTI_SAMPLERS {
        return Err(invalid("wrong number of sampled views"));
    }
    let mut out = Vec::with_capacity(views.len());
    for &v in views {
        if !ordinary(v) {
            return Err(invalid("missing ordinary sampler view"));
        }
        out.push(v.descriptor_with_features(features)?);
    }
    for i in 0..views.len() {
        for j in i + 1..views.len() {
            if views[i].mapping.bo() == views[j].mapping.bo() && out[i][64..] != out[j][64..] {
                return Err(invalid("conflicting mip tables in a single allocation"));
            }
        }
    }
    Ok(out)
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
