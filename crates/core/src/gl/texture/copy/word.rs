//! Integer copies preserve the entire texel or clamp once when crossing
//! signedness. Publish a separate destination only on success.
use super::*;
use g31_linux::{BufferTransfer, Fence, ImageStoreSource, WordConversion};

pub(super) fn rows(
    src: &Pixels,
    width: u32,
    dst: &mut Pixels,
    pitch: u32,
    area: Rect,
    conversion: Option<WordConversion>,
) {
    let row = area.size[0] as usize * 4;
    for i in 0..area.size[1] {
        let start =
            |[x, y]: [u32; 2], stride: u32| ((y + i) as usize * stride as usize + x as usize) * 4;
        let from = start(area.src, width);
        let to = start(area.dst, pitch);
        let src = &src.bytes[from..from + row];
        let dst = &mut dst.bytes[to..to + row];
        if let Some(conversion) = conversion {
            for (input, output) in src
                .as_chunks::<4>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<4>().0)
            {
                let v = u32::from_ne_bytes(*input);
                let word = match conversion {
                    WordConversion::SignedToUnsigned => (v as i32).max(0) as u32,
                    WordConversion::UnsignedToSigned => v.min(i32::MAX as u32),
                };
                *output = word.to_ne_bytes();
            }
        } else {
            dst.copy_from_slice(src);
        }
    }
}

fn offset(size: [u32; 2], base: u64, stride: u32, at: [u32; 2], extent: [u32; 2]) -> Result<u64> {
    if !base.is_multiple_of(4)
        || !stride.is_multiple_of(4)
        || u64::from(stride) < 4 * u64::from(size[0])
        || extent.contains(&0)
        || (0..2).any(|i| at[i].checked_add(extent[i]).is_none_or(|hi| hi > size[i]))
    {
        return Err(INVALID_OPERATION);
    }
    base.checked_add(u64::from(at[1]) * u64::from(stride))
        .and_then(|v| v.checked_add(u64::from(at[0]) * 4))
        .ok_or(INVALID_OPERATION)
}

fn view(plane: &Plane, at: [u32; 2], extent: [u32; 2]) -> Result<ImageStoreSource<'_>> {
    if plane.samples != 0 || plane.format.to_le_bytes() != *b"AB24" {
        return Err(INVALID_OPERATION);
    }
    let mut view = image::view(plane);
    view.offset = offset(view.size, view.offset, view.stride, at, extent)?;
    view.size = extent;
    Ok(view)
}

fn complete(device: &Device, submission: std::io::Result<Fence>) -> Result<()> {
    submission
        .map_err(|e| {
            if device.is_lost() {
                0x507
            } else if e.kind() == std::io::ErrorKind::OutOfMemory {
                OUT_OF_MEMORY
            } else {
                INVALID_OPERATION
            }
        })?
        .wait(std::time::Duration::from_secs(5))
        .map_err(|_| 0x507u32)
}

impl Plan {
    pub(super) fn conversion(&self) -> Option<WordConversion> {
        match (self.read.image.internal, self.internal) {
            (R32I, R32UI) => Some(WordConversion::SignedToUnsigned),
            (R32UI, R32I) => Some(WordConversion::UnsignedToSigned),
            _ => None,
        }
    }

    pub(super) fn words(&self, device: Option<&Device>, area: Rect) -> Result<Source> {
        let src = &self.read.image;
        let preserved = self.preserved(area);
        if let Source::Owned(pixels) = &src.source
            && preserved.is_none_or(|p| matches!(p.source, Source::Owned(_)))
        {
            return self.host(pixels, area).map(Source::Owned);
        }
        let device = device.ok_or(INVALID_OPERATION)?;
        let dst = Plane::texture_linear(device, self.size, &self.budget)?;
        if let Some(old) = preserved {
            image::seed_word(device, old, &dst)?;
        } else if !area.covers(self.size) {
            // Undefined out-of-frame pixels of a new definition must
            // never expose bytes from a recycled GPU allocation.
            let bytes = u64::from(dst.stride) * u64::from(dst.size[1]);
            complete(
                device,
                device.transfer_buffer(BufferTransfer::Fill(0), &dst.buffer, 0, bytes, &[]),
            )?;
        }
        let out = view(&dst, area.dst, area.size)?;
        match &src.source {
            Source::Rendered(plane) => {
                let local = plane.local(device)?;
                let input = view(&local, area.src, area.size)?;
                let submission = match self.conversion() {
                    Some(c) => device.copy_image_words_clamped(input, out, c, &[]),
                    None => device.copy_image_words(input, out, &[]),
                };
                complete(device, submission)?;
            }
            Source::Owned(pixels) => {
                // Only the old destination was GPU-backed. Upload the
                // tightly packed intersection without reading the GPU.
                let mut patch = Pixels::new(&self.budget, area.size)?;
                rows(
                    pixels,
                    src.size[0],
                    &mut patch,
                    area.size[0],
                    Rect {
                        dst: [0, 0],
                        ..area
                    },
                    self.conversion(),
                );
                out.buffer
                    .write_rows(out.offset, out.stride, 4 * area.size[0], &patch.bytes)
                    .map_err(|_| {
                        if device.is_lost() {
                            0x507
                        } else {
                            INVALID_OPERATION
                        }
                    })?;
            }
            Source::External(_) | Source::Blocks(_) => return Err(INVALID_OPERATION),
        }
        dst.initialized.set_materialized();
        Ok(Source::Rendered(dst))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clipped_windows_use_distinct_offsets_and_pitches() {
        let area = Rect::clip(
            g31_abi::copy::Request {
                target: TARGET,
                level: 1,
                internal: 0,
                border: 0,
                rect: [-1, 1, 6, 3],
                dst: [2, 1],
                sub: true,
                layer: 0,
            },
            [7, 4],
        )
        .unwrap();
        assert_eq!((area.src, area.dst, area.size), ([0, 1], [3, 1], [5, 3]));
        assert_eq!(offset([7, 4], 128, 64, area.src, area.size), Ok(192));
        assert_eq!(offset([9, 5], 256, 128, area.dst, area.size), Ok(396));
        assert_eq!(
            offset([16384, 4096], 4, 65536, [16383, 4095], [1, 1]),
            Ok(1 << 28)
        );
        for (base, stride, at, size) in [
            (2, 64, [0, 0], [1, 1]),
            (4, 63, [0, 0], [1, 1]),
            (4, 24, [0, 0], [1, 1]),
            (u64::MAX - 3, 64, [1, 0], [1, 1]),
            (0, 64, [u32::MAX, 0], [1, 1]),
            (0, 64, [0, 0], [0, 1]),
            (0, 64, [5, 2], [3, 2]),
            (0, 64, [6, 3], [1, 2]),
        ] {
            assert_eq!(
                offset([7, 4], base, stride, at, size),
                Err(INVALID_OPERATION)
            );
        }
    }
}
