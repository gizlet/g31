//! Tile checksums. The GPU keeps one per tile of a color image and skips
//! writing a tile whose checksum did not change since the pass before.
use super::*;
use crate::ClearColor;
use crate::ColorAttachment;
use crate::memory::CrcShape;

/// The color image of a pass that keeps tile checksums.
#[derive(Debug)]
pub(super) struct Checksums {
    color: Buffer,
    shape: CrcShape,
    clear: g31_bifrost::Color,
}

impl Checksums {
    /// None if this image cannot have checksums. Only the caller knows whether
    /// the pass clears all of it and has a depth image. Without one there is no
    /// frame extension to hold the checksums.
    pub(super) fn new(
        color: ColorAttachment<'_>,
        format: crate::TargetFormat,
        offset: u32,
        clear: ClearColor,
    ) -> Option<Self> {
        // This GPU supports up to four bytes per pixel, as Mesa states for v7
        // in `panfrost_should_checksum`. Another process may write an image
        // that was imported or exported.
        if offset != 0 || format.bytes_per_pixel() > 4 || !color.buffer.private_image() {
            return None;
        }
        let order = if color.bgra {
            StoreOrder::Bgra
        } else {
            StoreOrder::Rgba
        };
        Some(Self {
            color: color.buffer.clone(),
            shape: CrcShape {
                size: color.size,
                stride: color.stride,
                bgra: color.bgra,
                format,
                layout: color.buffer.storage_layout(),
            },
            clear: crate::triangle::raster::color_for_target(order, clear, format),
        })
    }

    /// Make the encoded `frame` use the table of checksums, and return that
    /// table for the fragment job. All earlier passes into this image must have
    /// been submitted.
    pub(super) fn bind(&self, device: &Device, frame: &mut [u8]) -> io::Result<Buffer> {
        let (table, row_stride, read) = self.color.acquire_crc(device, self.shape)?;
        let crc = g31_bifrost::Crc {
            gpu: table.gpu_va(),
            row_stride,
            bytes: table.size(),
            read,
        };
        g31_bifrost::apply_crc(frame, self.shape.size, self.clear, crc)
            .map_err(io::Error::other)?;
        Ok(table)
    }

    pub(super) fn submitted(&self, finish: &Fence) {
        self.color.mark_crc_submitted(finish);
    }
}

/// A pass without checksums is about to write these images. As with `bind`,
/// all earlier passes into them must have been submitted.
pub(super) fn drop_checksums<'a>(images: impl IntoIterator<Item = &'a Buffer>) {
    images.into_iter().for_each(Buffer::invalidate_crc);
}

impl Plan<'_> {
    /// The checksums of this pass if it keeps any. It has to clear and store
    /// all of one color image and have a depth image.
    pub(super) fn checksums(&self, dst: &Buffer, depth: Option<&Buffer>) -> Option<Checksums> {
        if !crc_enabled()
            || depth.is_none()
            || !self.allow_crc
            || !self.store_zs
            || self.order != StoreOrder::Rgba
            || self.mode != SampleMode::Single
            || self.mrt.is_some()
        {
            return None;
        }
        let head = self.draws[0].triangle;
        let color = ColorAttachment {
            buffer: dst,
            size: head.size,
            stride: head.stride,
            bgra: false,
        };
        let format = self.target_formats[0];
        Checksums::new(color, format, self.output_offset, head.clear)
    }

    /// Every image this pass writes.
    pub(super) fn written<'a>(
        &'a self,
        dst: &'a Buffer,
        depth: Option<&'a Buffer>,
    ) -> impl Iterator<Item = &'a Buffer> {
        let extra = self.mrt.into_iter().flat_map(|m| m.extra.iter().copied());
        std::iter::once(dst).chain(depth).chain(extra)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TargetFormat as F;
    use crate::submit::{
        Status,
        faults::{fixture, test_fence},
    };
    use crate::triangle::INPUT;
    use g31_bifrost::Color;

    fn images<const N: usize>(d: &Device) -> [Buffer; N] {
        std::array::from_fn(|i| {
            Buffer::batch_fixture(d, 1 + i as u32, MemoryKind::Data, 64 * 64 * 4)
        })
    }

    fn target(buffer: &Buffer) -> ColorAttachment<'_> {
        ColorAttachment {
            buffer,
            size: [64; 2],
            stride: 256,
            bgra: false,
        }
    }

    #[test]
    fn only_private_images_with_small_pixels_can_have_checksums() {
        let d = fixture();
        let [color] = images(&d);
        let dst = target(&color);
        let new =
            |dst, format, offset| Checksums::new(dst, format, offset, [10, 20, 30, 40].into());
        for (format, clear) in [
            (F::Rgba8, Color::Rgba8([10, 20, 30, 40])),
            (F::Srgb8Alpha8, Color::Srgb8Alpha8([56, 79, 96, 40])),
            (F::Rgb565, Color::Rgb565([1, 5, 4])),
            (F::Rg8, Color::Rg8([10, 20])),
            (F::R8, Color::R8(10)),
        ] {
            let checksums = new(dst, format, 0).unwrap();
            assert_eq!(checksums.shape.format, format);
            assert_eq!(checksums.clear, clear);
        }
        let bgra = ColorAttachment { bgra: true, ..dst };
        let checksums = new(bgra, F::Rgba8, 0).unwrap();
        assert!(checksums.shape.bgra);
        assert_eq!(checksums.clear, Color::Bgra8([10, 20, 30, 40]));
        assert!(new(dst, F::Rg16Float, 0).is_some());
        assert!(new(dst, F::Rgba16Float, 0).is_none());
        assert!(new(dst, F::Rgba8, 64).is_none());
    }

    #[test]
    fn a_frame_compares_checksums_only_after_a_pass_that_kept_them() {
        let d = fixture();
        let [color, table] = images(&d);
        let checksums =
            Checksums::new(target(&color), F::Rgba8, 0, [10, 20, 30, 40].into()).unwrap();
        color.crc_fixture(table.clone(), checksums.shape);
        // Four flags: compare and write, for all tiles and for empty ones.
        let bind = || {
            let mut frame = [0; 576];
            // The frame has the extension that holds depth and checksums.
            frame[114] = 1 << 5;
            let used = checksums.bind(&d, &mut frame).unwrap();
            assert_eq!(used.handle(), table.handle());
            assert_eq!(frame[192..200], table.gpu_va().to_le_bytes());
            assert_eq!(frame[242..246], [10, 20, 30, 40]);
            frame[115] >> 4
        };
        assert_eq!(bind(), 0b1010);
        checksums.submitted(&test_fence(&d, Status::Success));
        assert_eq!(bind(), 0b1111);
        drop_checksums([&color]);
        assert_eq!(bind(), 0b1010);
    }

    /// These jobs write an image under a lease that the next pass may use too,
    /// or take none. The inert device rejects them, but not before the old
    /// checksums are gone.
    #[test]
    fn jobs_without_a_lease_of_their_own_drop_the_checksums() {
        let d = fixture();
        let [color, source, job, code] = images(&d);
        let leases = [color.begin_image_write(None).unwrap()];
        let writes: [(&str, &dyn Fn() -> bool); 3] = [
            ("copy", &|| {
                // Any number does as the handle of the new fence.
                d.0.syncobj_pool.lock().unwrap().push(9);
                let (jc, dst) = (job.gpu_va(), [&color]);
                let src = crate::submit::Readers {
                    images: &[&source],
                    beside_others: false,
                };
                d.submit_compute_batch_fast(jc, (&[&job, &code], vec![]), &dst, src, &leases, &[])
                    .is_err()
            }),
            ("clear", &|| {
                d.issue(&job, &color, &[], Stage::Fragment, &[]).is_err()
            }),
            ("single triangle", &|| {
                d.draw_triangle(INPUT, &color, &[]).is_err()
            }),
        ];
        for (name, rejected) in writes {
            color.mark_crc_submitted(&test_fence(&d, Status::Success));
            assert!(color.has_valid_crc());
            assert!(rejected(), "{name}");
            assert!(!color.has_valid_crc(), "{name}");
        }
        leases.into_iter().for_each(crate::ImageWrite::complete);
    }
}
