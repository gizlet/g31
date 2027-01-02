//! A borrowed, linear, single-sample image in application device memory.
//! The surface table references each suballocation directly. Its metadata
//! is private and immutable, distinct from the caller's source BO.
use super::*;
use std::ops::Range;

#[test]
fn complete_fifteen_level_layout_checks_every_rounded_row_and_srgb_usage() {
    let info = crate::submit::faults::fixture().info().clone();
    for format in [Format::Rgba8, Format::Bgra8] {
        for srgb in [false, true] {
            let caps = info.texture_support(format, srgb);
            assert!(caps.sampled && caps.filterable);
            assert!(caps.renderable);
            assert!(!caps.storage);
        }
        let mut end = 64u32;
        let levels = std::array::from_fn::<_, 15, _>(|mip| {
            let pitch = (65536u32 >> mip).max(64);
            let entry = LinearMip {
                offset: end,
                row_pitch: pitch,
            };
            end += pitch;
            entry
        });
        let size = [16384, 1];
        assert!(validate_mips(size, &levels, format, end.into()).is_ok());
        assert!(validate_mips(size, &levels, format, (end - 1).into()).is_err());
        for i in 0..15 {
            let mut wrong = levels;
            wrong[i].offset -= 1;
            assert!(validate_mips(size, &wrong, format, end.into()).is_err());
            wrong = levels;
            wrong[i].row_pitch -= 64;
            assert!(validate_mips(size, &wrong, format, end.into()).is_err());
        }
    }
}

#[test]
fn some_blocks_need_memory_behind_their_last_row() {
    use g31_bifrost::texture::BlockFormat;
    let level = [LinearMip {
        offset: 64,
        row_pitch: 192,
    }];
    for (height, bytes) in [(8, 5 * 192), (5, 9 * 192), (6, 8 * 192)] {
        let format = Format::Block(BlockFormat::Astc { width: 8, height });
        assert!(validate_mips([80, 40], &level, format, 64 + bytes).is_ok());
        assert!(validate_mips([80, 40], &level, format, 63 + bytes).is_err());
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LinearMip {
    pub offset: u32,
    pub row_pitch: u32,
}

impl LinearMip {
    /// The final padded row is part of the GPU access and must fit.
    pub fn range(self, size: [u32; 2], mip: usize, format: Format) -> io::Result<Range<u64>> {
        let rows = upload::layout(size, mip, format)?;
        if !self.offset.is_multiple_of(64)
            || !self.row_pitch.is_multiple_of(64)
            || self.row_pitch < rows.row
        {
            return Err(invalid("invalid external mip offset or pitch"));
        }
        let length = self
            .row_pitch
            .checked_mul(rows.rows)
            .filter(|&n| n <= i32::MAX as u32)
            .ok_or_else(|| invalid("external mip stride exceeds the v7 descriptor"))?;
        let end = self
            .offset
            .checked_add(length)
            .ok_or_else(|| invalid("external image range overflow"))?;
        Ok(u64::from(self.offset)..u64::from(end))
    }
}

pub fn validate_mips(
    size: [u32; 2],
    levels: &[LinearMip],
    format: Format,
    bytes: u64,
) -> io::Result<()> {
    texture_bytes(size, levels.len(), format)?;
    let mut stop = 0;
    let behind = match levels.last() {
        Some(last) if format.reads_behind() => u64::from(last.row_pitch),
        _ => 0,
    };
    for (i, &level) in levels.iter().enumerate() {
        let range = level.range(size, i, format)?;
        if range.start < stop || range.end > bytes {
            return Err(invalid("overlapping, unordered or truncated image levels"));
        }
        stop = range.end;
    }
    if stop + behind > bytes {
        return Err(invalid("no memory behind the last row of blocks"));
    }
    Ok(())
}

impl TextureInfo {
    /// Where a surface is that is not behind the one before.
    pub(in crate::triangle) fn external(self, mip: usize) -> Option<LinearMip> {
        match self.source {
            TextureSource::Mips(_, _, levels) if mip < usize::from(self.levels) => {
                levels.get(mip).copied()
            }
            TextureSource::Placed(..) => self.placed_surface(mip),
            _ => None,
        }
    }
    // The exclusive target lease can cover read-only subresources of
    // the exact same allocation. Every mip must avoid all write layers.
    pub(in crate::triangle) fn separated(
        self,
        target: Mapping,
        output: Range<u64>,
    ) -> io::Result<bool> {
        let TextureSource::Mips(source, format, levels) = self.source else {
            return Ok(false);
        };
        if source != target || output.start >= output.end || output.end > target.size {
            return Ok(false);
        }
        let levels = levels
            .get(..self.levels as usize)
            .ok_or_else(|| invalid("too many external levels"))?;
        validate_mips(self.size, levels, format, source.size)?;
        for (i, &level) in levels.iter().enumerate() {
            let span = level.range(self.size, i, format)?;
            if output.start < span.end && span.start < output.end {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

impl Device {
    /// Bind a read-only image without copying. The producer must have
    /// retired before use. Offsets are absolute from the shared BO base.
    #[allow(
        clippy::too_many_arguments,
        reason = "The image layout and independent sampler state describe one immutable view"
    )]
    pub fn sample_mips(
        &self,
        source: &Buffer,
        size: [u32; 2],
        levels: &[LinearMip],
        format: Format,
        srgb: bool,
        sampler: Sampler,
        params: SamplerParams,
    ) -> io::Result<SampledImage> {
        if source.file_id() != self.id() || !source.transfer_data() {
            return Err(invalid("invalid external texture allocation"));
        }
        upload::available(self.info(), format, srgb, sampler)?;
        params.validate().map_err(io::Error::other)?;
        validate_mips(size, levels, format, source.size())?;
        let mut surfaces = [LinearMip::default(); MAX_MIPS];
        surfaces[..levels.len()].copy_from_slice(levels);
        let buffer = self.allocate_unzeroed(TEXTURE_BYTES as u32)?;
        let info = TextureInfo {
            size,
            sampler,
            params,
            srgb,
            levels: levels.len() as u8,
            clamped: true,
            mapping: buffer.mapping(),
            source: TextureSource::Mips(source.mapping(), format, surfaces),
        };
        buffer.write(
            0,
            &info.descriptor_with_features(self.info().texture_features)?,
        )?;
        Ok(SampledImage::new(ImageView {
            second: None,
            buffer,
            source: Some(source.clone()),
            info,
            attachment_load: false,
        }))
    }
}
