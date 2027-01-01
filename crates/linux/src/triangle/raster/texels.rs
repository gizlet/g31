//! Read the complete immutable view with a v7 fragment attribute, independent
//! of sampler filtering, tiling, and mip state. The source and its header
//! own separate page reservations until the last kernel reference retires.
use super::{Device, ImageView, MemoryKind, SampledImage, TextureInfo, TextureSource, invalid};
use crate::{TexelFormat, TextureCharge, require_g31, triangle::texel::Binding};
use g31_bifrost::texel::{DESCRIPTOR_BYTES, MAX_TEXELS, View};
use std::{io, sync::Arc};

fn extent(size: usize, format: TexelFormat) -> io::Result<u32> {
    let stride = format.stride() as usize;
    if size == 0 || !size.is_multiple_of(stride) || size / stride > MAX_TEXELS as usize {
        return Err(invalid(
            "expected one complete, bounded buffer texture view",
        ));
    }
    Ok((size / stride) as u32)
}
impl TextureInfo {
    pub(in crate::triangle) fn texels(self) -> Option<Binding> {
        let TextureSource::Texels(source, size, format, descriptor) = self.source else {
            return None;
        };
        Some(Binding {
            table: self.mapping,
            source,
            size,
            format,
            descriptor,
        })
    }
}

impl Device {
    /// Upload already clipped, whole texels. The reservation covers the
    /// source, and must belong to the upload's texture memory budget.
    pub fn upload_texels(
        &self,
        src: &[u8],
        format: TexelFormat,
        charge: &Arc<TextureCharge>,
    ) -> io::Result<SampledImage> {
        let device = self.info();
        require_g31(
            u64::from(device.gpu_id),
            device.js_present,
            device.shader_present,
        )?;
        let count = extent(src.len(), format)?;
        let size = src.len() as u32;
        let table_charge = charge.descriptor(device.page_size)?;
        let mut pixels = self.allocate(size, MemoryKind::Data)?;
        let mut buffer = self.allocate(DESCRIPTOR_BYTES as u32, MemoryKind::Data)?;
        let source = pixels.mapping();
        let table = buffer.mapping();
        let view = View {
            gpu: source.gpu_va,
            bytes: source.size,
            offset: 0,
            size: u64::from(size),
            format,
        }
        .prepare(table.gpu_va)
        .map_err(io::Error::other)?;
        if count != view.texels() {
            return Err(invalid("mismatched buffer texture formats"));
        }
        let info = TextureInfo {
            size: [count, 1],
            levels: 0,
            source: TextureSource::Texels(source, u64::from(size), format, *view.descriptor()),
            ..TextureInfo::probe(table)
        };
        info.check_owner(self.id(), table, Some(source))?;
        pixels.initialize_data(size, |dst| dst.copy_from_slice(src))?;
        buffer.initialize_data(DESCRIPTOR_BYTES as u32, |dst| {
            dst.copy_from_slice(view.descriptor())
        })?;
        pixels.charge_texture(charge, None)?;
        buffer.charge_texture(&table_charge, Some(&pixels))?;
        Ok(SampledImage::new(ImageView {
            second: None,
            buffer,
            source: Some(pixels),
            info,
            attachment_load: false,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn one_dimensional_texel_view_does_not_expose_backing_padding() {
        for (stride, fmt) in [
            (1, TexelFormat::R8Unorm),
            (2, TexelFormat::Rg8Unorm),
            (4, TexelFormat::Rgba8Unorm),
            (2, TexelFormat::R16Unorm),
            (4, TexelFormat::Rg16Unorm),
            (8, TexelFormat::Rgba16Unorm),
            (2, TexelFormat::R16Float),
            (4, TexelFormat::Rg16Float),
            (8, TexelFormat::Rgba16Float),
            (4, TexelFormat::R32Float),
            (8, TexelFormat::Rg32Float),
            (12, TexelFormat::Rgb32Float),
            (16, TexelFormat::Rgba32Float),
        ] {
            assert_eq!(fmt.stride() as usize, stride);
            let max = MAX_TEXELS as usize * stride;
            assert_eq!(extent(max, fmt).unwrap(), MAX_TEXELS);
            assert_eq!(extent(stride, fmt).unwrap(), 1);
            assert!(extent(max + stride, fmt).is_err());
            assert!(extent(stride - 1, fmt).is_err());
            assert!(extent(0, fmt).is_err());
            assert!(extent(usize::MAX, fmt).is_err());
        }
    }
}
