//! Rectangular resolves never sample the destination. Reduce a four-layer
//! source once with the native tile store, then submit a single JS1 chain
//! touching only the selected RGBA8/BGRA8 bytes in each destination row.
use super::*;
use crate::ClearColor;
use crate::blit::Rows;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolveRegion {
    pub src: [u32; 2],
    pub dst: [u32; 2],
    pub extent: [u32; 2],
}

impl ResolveRegion {
    /// Both origins must describe an entire, nonempty pixel rectangle.
    pub fn fits(self, source: [u32; 2], destination: [u32; 2]) -> bool {
        let contains = |at: [u32; 2], size: [u32; 2]| {
            (0..2).all(|i| {
                at[i]
                    .checked_add(self.extent[i])
                    .is_some_and(|end| end <= size[i])
            })
        };
        !self.extent.contains(&0) && contains(self.src, source) && contains(self.dst, destination)
    }
}

impl Device {
    /// Copy a subregion without any rescaling or host mapping. Source and
    /// target formats must match. Both images remain reserved through the
    /// returned fence. No pixels outside the rectangle are written.
    #[allow(
        clippy::too_many_arguments,
        reason = "Full resolve with a checked source/destination region"
    )]
    pub fn resolve_msaa4_region_owned(
        &self,
        src: ColorAttachment<'_>,
        src_offset: u64,
        dst: ColorAttachment<'_>,
        dst_offset: u64,
        region: ResolveRegion,
        inputs: &[&Fence],
    ) -> io::Result<Fence> {
        if !region.fits(src.size, dst.size) || src.bgra != dst.bgra || !dst.buffer.transfer_data() {
            return Err(invalid("invalid four-sample resolve rectangle or format"));
        }
        if src.size == region.extent && dst.size == region.extent {
            return self.resolve_msaa4_owned(src, src_offset, dst, dst_offset, inputs);
        }
        let from = attachment_offset(src_offset)?;
        let to = attachment_offset(dst_offset)?;
        checked(self, src, from)?;
        dst.validate(self, to)?;
        let alias = resolve_alias(
            (
                src.buffer.mapping(),
                from,
                storage_bytes(src.size, src.stride)?,
            ),
            (dst.buffer.mapping(), to, footprint(dst.size, dst.stride)?),
        )?;
        let target = RenderWrite::resolve(src.buffer, dst.buffer, alias)?;
        let (buffer, stride) = self.allocate_color(src.size)?;
        let scratch = ColorAttachment {
            buffer: &buffer,
            size: src.size,
            stride,
            bgra: src.bgra,
        };
        let transfer = Rows::prepare(self, scratch, dst, to, region)?;
        let source = views(self, src, from, false)?;
        let mut draws = Vec::new();
        append(&mut draws, scratch, &source, false)?;
        // Both jobs retain the ownership record. If admitting the copy
        // fails, JS0 still pins its inputs until their last texture read.
        let pass = External {
            input: None,
            writer: Some(RenderWrite::intermediate(&buffer, target.clone())?),
        };
        transfer.submit(self, target, || {
            self.render_pass_inner(
                scratch,
                0,
                ColorLoad::Clear(ClearColor::default()),
                &draws,
                None,
                inputs,
                Some(pass),
                SampleMode::Resolve4,
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn independent_origins_and_rectangles_must_fit_both_images() {
        let region = ResolveRegion {
            src: [9, 1],
            dst: [3, 6],
            extent: [24, 21],
        };
        assert!(region.fits([33, 22], [27, 27]));
        assert!(!region.fits([32, 22], [27, 27]));
        assert!(!region.fits([33, 22], [27, 26]));
        for bad in [
            ResolveRegion {
                src: [u32::MAX, 0],
                ..region
            },
            ResolveRegion {
                dst: [0, u32::MAX],
                ..region
            },
            ResolveRegion {
                extent: [0, 21],
                ..region
            },
            ResolveRegion {
                extent: [24, 0],
                ..region
            },
        ] {
            assert!(!bad.fits([33, 22], [27, 27]));
        }
    }
}
