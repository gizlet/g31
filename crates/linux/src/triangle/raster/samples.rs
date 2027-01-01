//! Images with four samples for each pixel, as shaders read them. Passes store
//! each sample in a plane of its own, so that they are like the layers of an
//! array with rows of texels.
use super::*;
use g31_bifrost::texture::{HEAD_BYTES, Layered, Layers, SURFACE_BYTES};

pub(super) const SAMPLES: u16 = 4;

impl TextureInfo {
    pub(super) fn samples_descriptor(
        self,
        plane: Plane,
        features: [u64; 4],
    ) -> io::Result<[u8; TEXTURE_BYTES]> {
        let bytes = u64::from(plane.stride) * u64::from(self.size[1]);
        let end = u64::from(plane.offset) + u64::from(SAMPLES) * bytes;
        if end > plane.mapping.size || self.levels != 1 || self.mapping.size < TEXTURE_BYTES as u64
        {
            return Err(invalid("incomplete image with samples"));
        }
        let layered = Layered {
            size: self.size,
            format: plane.format,
            srgb: self.srgb,
            layers: Layers::Array(SAMPLES),
            levels: 1,
            tiled: false,
        };
        let table = self.mapping.gpu_va + HEAD_BYTES as u64;
        let head = layered.encode(table, self.sampler, self.params, features);
        let mut out = [0; TEXTURE_BYTES];
        out[..HEAD_BYTES].copy_from_slice(&head.map_err(io::Error::other)?);
        for (i, entry) in (0..u64::from(SAMPLES)).zip(out[HEAD_BYTES..].chunks_mut(SURFACE_BYTES)) {
            let surface = Surface {
                gpu: plane.mapping.gpu_va + u64::from(plane.offset) + i * bytes,
                bytes,
                layout: Layout::Linear {
                    pitch: plane.stride,
                },
            };
            entry.copy_from_slice(&layered.entry(0, &surface).map_err(io::Error::other)?);
        }
        Ok(out)
    }
}

impl Device {
    /// All samples of an image that `allocate_color_msaa4` has made. A shader
    /// reads sample `n` as layer `n` of an array.
    pub fn sample_samples(
        &self,
        image: &Buffer,
        offset: u32,
        size: [u32; 2],
        stride: u32,
        (format, srgb): (Format, bool),
        params: SamplerParams,
    ) -> io::Result<SampledImage> {
        if image.file_id() != self.id()
            || !image.transfer_data()
            || image.storage_layout() != crate::StorageLayout::Linear
        {
            return Err(invalid("invalid image with samples"));
        }
        upload::available(self.info(), format, srgb, Sampler::NEAREST)?;
        params.validate().map_err(io::Error::other)?;
        let buffer = self.allocate_unzeroed(TEXTURE_BYTES as u32)?;
        let info = TextureInfo {
            mapping: buffer.mapping(),
            size,
            levels: 1,
            clamped: true,
            srgb,
            sampler: Sampler::NEAREST,
            params,
            source: TextureSource::Samples(Plane {
                depth_pair: false,
                layout: crate::StorageLayout::Linear,
                mapping: image.mapping(),
                offset,
                stride,
                format,
            }),
        };
        let features = self.info().texture_features;
        buffer.write(0, &info.descriptor_with_features(features)?)?;
        buffer.seal();
        Ok(SampledImage::new(ImageView {
            second: None,
            buffer,
            source: Some(image.clone()),
            info,
            attachment_load: false,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_sample_is_a_layer_in_a_plane_of_its_own() {
        let mapping = |handle, gpu_va, size| Mapping {
            file: 1,
            handle,
            reservation: handle.into(),
            gpu_va,
            size,
            bda: false,
            generation: 0,
        };
        let image = mapping(2, 0x0500_0000, 1 << 16);
        let info = TextureInfo {
            source: TextureSource::Samples(Plane {
                depth_pair: false,
                layout: crate::StorageLayout::Linear,
                mapping: image,
                offset: 0x100,
                stride: 128,
                format: Format::Rgba8,
            }),
            size: [30, 20],
            ..TextureInfo::probe(mapping(1, 0x0400_0000, 4096))
        };
        assert_eq!((info.surfaces(), info.first_texel().unwrap()), (4, 0x100));
        assert!(info.shared() && info.plane().is_none());
        assert_eq!(info.separate_storage(), Some(image));
        let descriptor = info.descriptor().unwrap();
        for i in 0..4 {
            let [address, strides] = info.entry(&descriptor, HEAD_BYTES, i).unwrap();
            let bytes = 128 * 20;
            assert_eq!(address, 0x0500_0100 + i as u64 * bytes);
            assert_eq!(
                info.mip_span(i, address, strides).unwrap(),
                (address, bytes)
            );
        }
        assert!(info.mip_span(4, 0x0500_0100, 0).is_err());
        assert!(info.mip_span(0, 0x0500_0100, 128).is_err());
        let small = TextureInfo {
            size: [30, 200],
            ..info
        };
        assert!(small.descriptor().is_err());
    }
}
