//! Typed immutable uploads. A compressed row contains whole blocks, even
//! at the right and bottom edges or a 1x1 mip. Every level starts at a
//! cache-line-aligned address in the same allocation as the base image.
use super::*;
use crate::{BlockFormat, DeviceInfo, require_g31, unsupported};
#[cfg(test)]
mod tests;
#[cfg(test)]
mod retirement {
    use super::*;
    use crate::{Buffer, Status, TextureCharge, submit::faults};
    use std::{
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
        time::Duration,
    };

    const PAGE: u32 = 4096;
    fn base(d: &Device, handle: u32) -> SampledImage {
        let buffer = Buffer::retirement_fixture_at(d, handle);
        SampledImage::new(ImageView {
            second: None,
            info: TextureInfo::probe(buffer.mapping()),
            buffer,
            source: None,
            attachment_load: false,
        })
    }
    fn rebound(d: &Device, handle: u32, previous: &SampledImage) -> SampledImage {
        let buffer = Buffer::retirement_fixture_at(d, handle);
        SampledImage::new(ImageView {
            second: None,
            info: previous.info.rebound(
                buffer.mapping(),
                Sampler::NEAREST,
                SamplerParams {
                    bias: 0.5,
                    ..Default::default()
                },
            ),
            buffer,
            source: Some(previous.source.as_ref().unwrap_or(&previous.buffer).clone()),
            attachment_load: false,
        })
    }

    #[test]
    fn timed_out_or_failed_wait_keeps_pages_charged_through_last_retirement_owner() {
        let d = faults::fixture();
        for status in [Status::Active, Status::Unknown, Status::Failed(libc::EIO)] {
            let budget = Arc::new(AtomicUsize::new(0));
            let limit = 3 * PAGE as usize;
            let root = TextureCharge::reserve(&budget, limit, 832, PAGE).unwrap();
            let original = base(&d, 1).with_texture_charge(&root).unwrap();
            let first = root.descriptor(PAGE).unwrap();
            let old = rebound(&d, 2, &original)
                .with_texture_charge(&first)
                .unwrap();
            let second = first.descriptor(PAGE).unwrap();
            let active = rebound(&d, 3, &old).with_texture_charge(&second).unwrap();
            active.validate(&d).unwrap();
            assert_eq!(budget.load(Ordering::Acquire), limit);
            assert!(second.descriptor(PAGE).is_err());
            let gone = Arc::downgrade(&first);
            drop((old, first));
            assert!(gone.upgrade().is_none());
            assert_eq!(budget.load(Ordering::Acquire), 2 * PAGE as usize);
            // These are the only references the worker retains: cloned BOs,
            // with neither a descriptor cache nor a caller-owned sample.
            let js1 = [active.buffer.clone(), active.source.clone().unwrap()];
            let js0 = js1.clone();
            let fence = faults::test_fence(&d, status);
            assert!(fence.wait(Duration::ZERO).is_err());
            drop((fence, active, original, root, second));
            drop(js1);
            assert_eq!(budget.load(Ordering::Acquire), 2 * PAGE as usize);
            assert!(TextureCharge::reserve(&budget, limit, 2 * PAGE, PAGE).is_err());
            let [descriptor, texels] = js0;
            drop(descriptor);
            assert_eq!(budget.load(Ordering::Acquire), PAGE as usize);
            drop(texels);
            assert_eq!(budget.load(Ordering::Acquire), 0);
        }
    }

    #[test]
    fn tokens_match_one_private_allocation_and_the_exact_texel_owner() {
        let d = faults::fixture();
        let budget = Arc::new(AtomicUsize::new(0));
        let limit = 10 * PAGE as usize;
        let reserve = |bytes, page| TextureCharge::reserve(&budget, limit, bytes, page);
        assert!(reserve(10, 512).is_err());
        assert!(reserve(10, 4097).is_err());
        assert!(reserve(u32::MAX, PAGE).is_err());
        assert!(
            base(&d, 1)
                .with_texture_charge(&reserve(PAGE + 1, PAGE).unwrap())
                .is_err()
        );
        assert!(
            base(&d, 1)
                .with_texture_charge(&reserve(10, 2 * PAGE).unwrap())
                .is_err()
        );
        let root = reserve(832, PAGE).unwrap();
        let a = base(&d, 1);
        assert!(a.clone().with_texture_charge(&root).is_err());
        let a = a.with_texture_charge(&root).unwrap();
        assert!(base(&d, 2).with_texture_charge(&root).is_err());
        let view = root.descriptor(PAGE).unwrap();
        assert!(view.descriptor(2 * PAGE).is_err());
        assert!(base(&d, 3).with_texture_charge(&view).is_err());
        let other = base(&d, 4)
            .with_texture_charge(&reserve(832, PAGE).unwrap())
            .unwrap();
        assert!(rebound(&d, 5, &other).with_texture_charge(&view).is_err());
        let charged = rebound(&d, 6, &a).with_texture_charge(&view).unwrap();
        assert!(rebound(&d, 7, &a).with_texture_charge(&view).is_err());
        drop((a, other, charged, view));
        assert!(base(&d, 8).with_texture_charge(&root).is_err());
        drop(root);
        assert_eq!(budget.load(Ordering::Acquire), 0);
        assert_eq!(std::mem::size_of::<Buffer>(), std::mem::size_of::<usize>());
    }
}

/// Native compression capabilities of this render node. A software
/// conversion does not confer support on the original hardware format.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockSupport {
    pub sampled: bool,
    pub filterable: bool,
    pub renderable: bool,
    pub storage: bool,
}

impl DeviceInfo {
    /// On v7 the format index selects the bit in TEXTURE_FEATURES_0.
    /// Mesa pan_props.c and pan_format.c give these only sampler-view use.
    pub fn block_support(&self, format: BlockFormat, srgb: bool) -> BlockSupport {
        self.texture_support(Format::Block(format), srgb)
    }

    /// Native capabilities used by the linear 2D path. The render path
    /// only accepts linear RGBA/BGRA8 writeback. Read-only normalized
    /// and half-float planes can be used for decoded texture storage.
    pub fn texture_support(&self, format: Format, srgb: bool) -> BlockSupport {
        let native = require_g31(u64::from(self.gpu_id), self.js_present, self.shader_present)
            .is_ok()
            && format.valid(srgb)
            && match format {
                Format::Block(b) => b.supported(self.texture_features),
                _ => true,
            };
        BlockSupport {
            sampled: native,
            filterable: native,
            renderable: native
                && match format {
                    Format::Rgba8 | Format::Bgra8 => true,
                    Format::R8Unorm
                    | Format::Rg8Unorm
                    | Format::Rgb565
                    | Format::Rg16Float
                    | Format::Rgba16Float => !srgb,
                    _ => false,
                },
            storage: false,
        }
    }
}

pub(super) fn available(
    device: &DeviceInfo,
    format: Format,
    srgb: bool,
    sampler: Sampler,
) -> io::Result<()> {
    if !format.valid(srgb) {
        return Err(invalid("unsupported encoding for this texture format"));
    }
    if let Format::Block(block) = format {
        let caps = device.block_support(block, srgb);
        let linear = sampler.min == Filter::Linear
            || sampler.mag == Filter::Linear
            || sampler.mip == Some(Filter::Linear);
        if !caps.sampled || linear && !caps.filterable {
            return Err(unsupported(
                "compressed sampling unavailable on this render file",
            ));
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Level {
    pub row: u32,
    pub rows: u32,
    pub pitch: u32,
    pub bytes: u32,
}
pub(super) fn layout([w, h]: [u32; 2], mip: usize, format: Format) -> io::Result<Level> {
    if mip >= MAX_MIPS || !format.fits([w, h]) || !format.valid(false) {
        return Err(invalid("invalid texture format, extent or mip"));
    }
    let [bw, bh] = format.dimensions();
    let width = (w >> mip).max(1);
    let height = (h >> mip).max(1);
    let row = width.div_ceil(bw) * format.block_bytes();
    let rows = height.div_ceil(bh);
    let pitch = row.next_multiple_of(64);
    let bytes = pitch
        .checked_mul(rows)
        .filter(|&n| n <= i32::MAX as u32)
        .ok_or_else(|| invalid("v7 texture layer exceeds signed stride range"))?;
    Ok(Level {
        row,
        rows,
        pitch,
        bytes,
    })
}

/// Bytes behind the last level that have to be mapped as well.
pub(super) fn behind(last: &Level, format: Format) -> u32 {
    if format.reads_behind() { last.pitch } else { 0 }
}

/// Byte span of a contiguous mip chain with the paired texture/sampler
/// descriptors. Round the result up to the device page size for GEM.
pub fn texture_bytes(size: [u32; 2], levels: usize, format: Format) -> io::Result<u32> {
    if !format.fits(size) || levels == 0 || levels > size[0].max(size[1]).ilog2() as usize + 1 {
        return Err(invalid("invalid texture extent or mip count"));
    }
    let mut bytes = sampled::PIXELS as u32;
    let mut last = Level::default();
    for i in 0..levels {
        last = layout(size, i, format)?;
        bytes = bytes
            .checked_add(last.bytes)
            .ok_or_else(|| invalid("mip storage overflow"))?;
    }
    bytes
        .checked_add(behind(&last, format))
        .ok_or_else(|| invalid("mip storage overflow"))
}

pub(super) fn chain_size(
    size: [u32; 2],
    count: usize,
    sampler: Sampler,
    clamped: bool,
    format: Format,
) -> io::Result<u32> {
    let total = texture_bytes(size, count, format)?;
    if !clamped && sampler.mip.is_some() && count != size[0].max(size[1]).ilog2() as usize + 1 {
        return Err(invalid("incomplete mip chain"));
    }
    Ok(total)
}

pub(super) fn tight<'a>(
    size: [u32; 2],
    levels: &[&'a [u8]],
    format: Format,
) -> io::Result<[(&'a [u8], usize); MAX_MIPS]> {
    texture_bytes(size, levels.len(), format)?;
    let mut pitched = [(&[][..], 0usize); MAX_MIPS];
    for (i, src) in levels.iter().enumerate() {
        let Level { row, rows, .. } = layout(size, i, format)?;
        if src.len() != row as usize * rows as usize {
            return Err(invalid("expected tight mip data"));
        }
        pitched[i] = (*src, row as usize);
    }
    Ok(pitched)
}

pub(super) struct Upload<'a> {
    levels: &'a [(&'a [u8], usize)],
    layouts: [Level; MAX_MIPS],
    pub bytes: u32,
}
impl<'a> Upload<'a> {
    pub fn new(
        size: [u32; 2],
        levels: &'a [(&'a [u8], usize)],
        format: Format,
        sampler: Sampler,
        clamped: bool,
    ) -> io::Result<Self> {
        let bytes = chain_size(size, levels.len(), sampler, clamped, format)?;
        let mut layouts = [Level::default(); MAX_MIPS];
        for (i, &(data, source_pitch)) in levels.iter().enumerate() {
            let level = layout(size, i, format)?;
            let width = level.row as usize;
            let end = source_pitch
                .checked_mul(level.rows as usize - 1)
                .and_then(|offset| offset.checked_add(width))
                .ok_or_else(|| invalid("source mip pitch overflow"))?;
            if source_pitch < width || data.len() < end {
                return Err(invalid("source mip overrun"));
            }
            layouts[i] = level;
        }
        Ok(Self {
            levels,
            layouts,
            bytes,
        })
    }

    pub fn write(&self, dst: &mut [u8], descriptor: &[u8; TEXTURE_BYTES]) {
        let (headers, mut pixels) = dst.split_at_mut(sampled::PIXELS);
        headers[..TEXTURE_BYTES].copy_from_slice(descriptor);
        headers[TEXTURE_BYTES..].fill(0);
        for (&(src, source_pitch), level) in self.levels.iter().zip(&self.layouts) {
            let (mip, tail) = pixels.split_at_mut(level.bytes as usize);
            pixels = tail;
            for (y, row) in mip.chunks_exact_mut(level.pitch as usize).enumerate() {
                let (data, padding) = row.split_at_mut(level.row as usize);
                let off = y * source_pitch;
                data.copy_from_slice(&src[off..off + data.len()]);
                padding.fill(0);
            }
        }
    }
}

impl Device {
    /// Upload the entire client-selected mip range without modifying
    /// compressed blocks, normalized 16-bit channels or half-float lanes.
    /// Multi-byte components are little-endian. No conversion is implicit.
    pub fn upload_levels_with_format(
        &self,
        size: [u32; 2],
        levels: &[&[u8]],
        sampler: Sampler,
        params: SamplerParams,
        format: Format,
        srgb: bool,
    ) -> io::Result<SampledImage> {
        self.upload_tight(size, levels, sampler, params, true, (format, srgb))
    }

    pub fn upload_blocks(
        &self,
        size: [u32; 2],
        levels: &[&[u8]],
        sampler: Sampler,
        params: SamplerParams,
        format: BlockFormat,
        srgb: bool,
    ) -> io::Result<SampledImage> {
        self.upload_levels_with_format(size, levels, sampler, params, Format::Block(format), srgb)
    }
}
