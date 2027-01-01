//! Private Vulkan combined image sampling. All input pointers are copied
//! or borrowed through the call only. The returned fence owns every GPU BO.
use super::*;
#[cfg(test)]
mod tests;
use g31_abi::{GraphicsBlit, GraphicsMip, GraphicsSampling};
use g31_blocks::vulkan_format as format;
use g31_linux::{
    BlockFormat, Border, Filter, LinearMip, SampledImage, Sampler, SamplerParams, TextureCharge,
    TextureFormat as Format, Wrap, texture_bytes, validate_mips,
};
use std::{
    io,
    ops::Range,
    sync::{Arc, LazyLock, atomic::AtomicUsize},
};

const MAX_LEVELS: usize = 15;
const LIMIT: usize = 96 << 20;
const INVALID: io::ErrorKind = io::ErrorKind::InvalidInput;
const OOM: io::ErrorKind = io::ErrorKind::OutOfMemory;

/// The colors of `VkBorderColor`.
pub(super) fn border(color: u32) -> Option<Border> {
    Some(match color {
        0 => Border::Float([0.; 4]),
        1 => Border::Integer([0; 4]),
        2 => Border::Float([0., 0., 0., 1.]),
        3 => Border::Integer([0, 0, 0, 1]),
        4 => Border::Float([1.; 4]),
        5 => Border::Integer([1; 4]),
        _ => return None,
    })
}

struct View {
    size: [u32; 2],
    levels: [LinearMip; MAX_LEVELS],
    count: usize,
    format: Format,
    srgb: bool,
    sampler: Sampler,
    params: SamplerParams,
}
impl View {
    fn parse(source: &GraphicsSampling, levels: &[GraphicsMip]) -> io::Result<Self> {
        if levels.len() != source.level_count as usize
            || !(1..=MAX_LEVELS).contains(&levels.len())
            || !matches!(source.samples, 1 | 4)
            || source.alpha_to_coverage > 1
            || source.samples == 1 && source.alpha_to_coverage != 0
            || source.mip_lod_bias.abs() > g31_linux::MAX_LOD_BIAS
        {
            return Err(INVALID.into());
        }
        let (format, srgb) = format(source.format).ok_or(INVALID)?;
        let filter = |v| match v {
            0 => Ok(Filter::Nearest),
            1 => Ok(Filter::Linear),
            _ => Err(INVALID),
        };
        let wrap = |v| match v {
            0 => Ok(Wrap::Repeat),
            1 => Ok(Wrap::Mirrored),
            2 => Ok(Wrap::Clamp),
            3 => Ok(Wrap::Border),
            _ => Err(INVALID),
        };
        let sampler = Sampler {
            min: filter(source.min_filter)?,
            mag: filter(source.mag_filter)?,
            mip: Some(filter(source.mipmap_mode)?),
            wrap: [wrap(source.address_mode_u)?, wrap(source.address_mode_v)?],
        };
        let params = SamplerParams {
            min_lod: source.min_lod,
            max_lod: source.max_lod,
            bias: source.mip_lod_bias,
            border: border(source.border_color).ok_or(INVALID)?,
            swizzle: [0, 1, 2, 3],
            ..SamplerParams::default()
        };
        params.validate().map_err(|_| INVALID)?;
        let mut mips = [LinearMip::default(); MAX_LEVELS];
        for (dst, src) in mips.iter_mut().zip(levels) {
            if src.reserved != 0 {
                return Err(INVALID.into());
            }
            *dst = LinearMip {
                offset: u32::try_from(src.offset).map_err(|_| INVALID)?,
                row_pitch: src.row_pitch,
            };
        }
        let view = Self {
            size: [source.width, source.height],
            format,
            srgb,
            levels: mips,
            count: levels.len(),
            sampler,
            params,
        };
        validate_mips(view.size, view.mips(), format, u32::MAX.into())?;
        Ok(view)
    }

    fn mips(&self) -> &[LinearMip] {
        &self.levels[..self.count]
    }
    fn extent(&self, i: usize) -> [u32; 2] {
        self.size.map(|d| (d >> i).max(1))
    }
    fn check(&self, bytes: u64, target: Option<Range<u64>>) -> io::Result<()> {
        validate_mips(self.size, self.mips(), self.format, bytes)?;
        if let Some(target) = target {
            for (i, &level) in self.mips().iter().enumerate() {
                let input = level.range(self.size, i, self.format)?;
                if input.start < target.end && target.start < input.end {
                    return Err(INVALID.into());
                }
            }
        }
        Ok(())
    }

    fn sample(
        &self,
        device: &Device,
        buffer: &Buffer,
        dst: ColorAttachment<'_>,
        range: Range<u64>,
    ) -> io::Result<SampledImage> {
        if buffer.file_id() != device.id()
            || dst.buffer.file_id() != device.id()
            || buffer.is_heap()
            || dst.buffer.is_heap()
            || range.end > dst.buffer.size()
            || buffer.image_failed()
            || dst.buffer.image_failed()
        {
            return Err(INVALID.into());
        }
        self.check(
            buffer.size(),
            buffer.shares_image(dst.buffer).then_some(range),
        )?;
        if let Format::Block(block) = self.format {
            let support = device.info().block_support(block, self.srgb);
            let filtered = self.sampler.min == Filter::Linear
                || self.sampler.mag == Filter::Linear
                || self.sampler.mip == Some(Filter::Linear);
            if !support.sampled || filtered && !support.filterable {
                let _read = buffer.image_read()?;
                return self.decode(device, block, |at, bytes| buffer.read(at, bytes));
            }
        }
        device.sample_mips(
            buffer,
            self.size,
            self.mips(),
            self.format,
            self.srgb,
            self.sampler,
            self.params,
        )
    }

    // Compressed source memory is read-only and may be shared across
    // descriptor sets. Bound the sum of CPU staging and live fallback BOs.
    fn decode(
        &self,
        device: &Device,
        block: BlockFormat,
        read: impl FnMut(u64, &mut [u8]) -> io::Result<()>,
    ) -> io::Result<SampledImage> {
        static BUDGET: LazyLock<Arc<AtomicUsize>> = LazyLock::new(Default::default);
        self.convert(
            block,
            device.info().page_size,
            &BUDGET,
            read,
            |format, data, charge| {
                device
                    .upload_levels_with_format(
                        self.size,
                        data,
                        self.sampler,
                        self.params,
                        format,
                        self.srgb,
                    )?
                    .with_texture_charge(charge)
            },
        )
    }

    fn convert<T>(
        &self,
        block: BlockFormat,
        page: u32,
        budget: &Arc<AtomicUsize>,
        mut read: impl FnMut(u64, &mut [u8]) -> io::Result<()>,
        send: impl FnOnce(Format, &[&[u8]], &Arc<TextureCharge>) -> io::Result<T>,
    ) -> io::Result<T> {
        let dst = g31_blocks::decoded_format(block, self.srgb).ok_or(INVALID)?;
        let gpu = TextureCharge::reserve(
            budget,
            LIMIT,
            texture_bytes(self.size, self.count, dst)?,
            page,
        )?;
        let [bw, bh] = block.dimensions();
        let mut largest = 0;
        let mut total = 0u32;
        for (i, level) in self.mips().iter().enumerate() {
            let dim = self.extent(i);
            let bytes = dim[1].div_ceil(bh) * level.row_pitch;
            largest = largest.max(bytes);
            total = total
                .checked_add(
                    u32::try_from(dst.level_bytes(dim).map_err(|_| INVALID)?).map_err(|_| OOM)?,
                )
                .ok_or(OOM)?;
        }
        let _cpu =
            TextureCharge::reserve(budget, LIMIT, total.checked_add(largest).ok_or(OOM)?, page)?;
        let mut scratch = Vec::new();
        scratch
            .try_reserve_exact(largest as usize)
            .map_err(|_| OOM)?;
        scratch.resize(largest as usize, 0);
        let mut decoded: [Vec<u8>; MAX_LEVELS] = std::array::from_fn(|_| Vec::new());
        for (i, (level, data)) in self.mips().iter().zip(&mut decoded).enumerate() {
            let size = self.extent(i);
            let pitch = level.row_pitch as usize;
            let row = (size[0].div_ceil(bw) * block.block_bytes()) as usize;
            let rows = size[1].div_ceil(bh) as usize;
            let visible = (rows - 1) * pitch + row;
            read(level.offset.into(), &mut scratch[..visible])?;
            for y in 1..rows {
                scratch.copy_within(y * pitch..y * pitch + row, y * row);
            }
            let size_out = dst.level_bytes(size).map_err(|_| INVALID)?;
            data.try_reserve_exact(size_out).map_err(|_| OOM)?;
            data.resize(size_out, 0);
            if g31_blocks::decode(block, self.srgb, size, &scratch[..row * rows], data)
                .map_err(|_| INVALID)?
                != dst
            {
                return Err(INVALID.into());
            }
        }
        send(
            dst,
            &decoded.each_ref().map(Vec::as_slice)[..self.count],
            &gpu,
        )
    }
}

pub(super) unsafe extern "C" fn sampled_binding(
    pipeline: Handle,
    set: *mut u32,
    binding: *mut u32,
) -> i32 {
    if pipeline.is_null()
        || !pipeline.cast::<Program>().is_aligned()
        || set.is_null()
        || !set.is_aligned()
        || binding.is_null()
        || !binding.is_aligned()
        || set == binding
    {
        return -1;
    }
    // SAFETY: the ICD owns the compiled pipeline and supplies two live outputs.
    let Some((s, b)) = (unsafe { &*pipeline.cast::<Program>() }).sampled_binding() else {
        return 0;
    };
    unsafe {
        set.write(s);
        binding.write(b);
    }
    1
}

unsafe fn view(source: &GraphicsSampling) -> io::Result<View> {
    if source.source.is_null()
        || !source.source.cast::<Buffer>().is_aligned()
        || !(1..=15).contains(&source.level_count)
        || source.levels.is_null()
        || !source.levels.is_aligned()
    {
        return Err(INVALID.into());
    }
    // SAFETY: The ICD retains all level descriptors for the duration of submit.
    View::parse(source, unsafe {
        std::slice::from_raw_parts(source.levels, source.level_count as usize)
    })
}

pub(super) unsafe extern "C" fn submit_sampled(
    device: Handle,
    pipeline: Handle,
    draw: *const GraphicsDraw,
    source: *const GraphicsSampling,
) -> Handle {
    unsafe { draw_sampled(device, pipeline, draw, source, None, None) }
}

pub(super) unsafe fn draw_sampled(
    device: Handle,
    pipeline: Handle,
    draw: *const GraphicsDraw,
    source: *const GraphicsSampling,
    parameters: Option<super::DrawParameters>,
    rect: Option<[u32; 4]>,
) -> Handle {
    if device.is_null()
        || !device.cast::<Device>().is_aligned()
        || pipeline.is_null()
        || !pipeline.cast::<Program>().is_aligned()
        || draw.is_null()
        || !draw.is_aligned()
        || source.is_null()
        || !source.is_aligned()
    {
        return null_mut();
    }
    // SAFETY: Request pointers and tokens are borrowed from a live ICD invocation.
    let (draw, source) = unsafe { (&*draw, &*source) };
    if !valid(draw, true, source.samples)
        || !draw.target.cast::<Buffer>().is_aligned()
        || !draw.vertices.cast::<Buffer>().is_aligned()
    {
        return null_mut();
    }
    let Ok(view) = (unsafe { view(source) }) else {
        return null_mut();
    };
    let (d, p, target, src, vbo) = unsafe {
        (
            &*device.cast::<Device>(),
            &*pipeline.cast::<Program>(),
            &*draw.target.cast::<Buffer>(),
            &*source.source.cast::<Buffer>(),
            &*draw.vertices.cast::<Buffer>(),
        )
    };
    let dst = ColorAttachment {
        buffer: target,
        size: [draw.width, draw.height],
        stride: draw.row_pitch,
        bgra: draw.bgra != 0,
    };
    let at = draw.target_offset;
    let len = u64::from(draw.row_pitch) * u64::from(draw.height) * u64::from(source.samples);
    if p.sampled_binding().is_none()
        || vbo.file_id() != d.id()
        || draw.vertex_offset + u64::from(draw.vertex_count - 1) * u64::from(draw.vertex_stride) + 8
            > vbo.size()
    {
        return null_mut();
    }
    let vertices = VertexBatch {
        draw: parameters,
        program: p,
        buffer: vbo,
        offset: draw.vertex_offset,
        stride: draw.vertex_stride,
        count: draw.vertex_count,
    };
    let clear = unsafe { draw.clear.cast::<[u8; 4]>().as_ref() }.copied();
    let coverage = (source.samples == 4).then_some((
        (source.sample_mask & 15) as u16,
        source.alpha_to_coverage != 0,
    ));
    crate::fence::issue(|| {
        let image = view.sample(d, src, dst, at..at + len)?;
        match rect {
            Some(r) => {
                d.render_scissored_at(dst, at as u32, clear, vertices, Some(&image), coverage, r)
            }
            None => d.render_sampled_at(dst, at as u32, clear, vertices, &image, coverage),
        }
    })
}

pub(super) unsafe extern "C" fn blit_sampled(
    device: Handle,
    source: *const GraphicsSampling,
    dst: *const GraphicsTarget,
    region: *const GraphicsBlit,
) -> Handle {
    if device.is_null()
        || !device.cast::<Device>().is_aligned()
        || source.is_null()
        || !source.is_aligned()
        || dst.is_null()
        || !dst.is_aligned()
        || region.is_null()
        || !region.is_aligned()
    {
        return null_mut();
    }
    // SAFETY: the ICD owns every descriptor and image through return.
    let (source, target, region) = unsafe { (&*source, &*dst, &*region) };
    let Some(stop) = end(target, 1) else {
        return null_mut();
    };
    if source.samples != 1
        || source.level_count != 1
        || source.alpha_to_coverage != 0
        || source.min_filter != source.mag_filter
        || source.address_mode_u != 2
        || source.address_mode_v != 2
        || !target.target.cast::<Buffer>().is_aligned()
    {
        return null_mut();
    }
    let Ok(view) = (unsafe { view(source) }) else {
        return null_mut();
    };
    let (d, src, bo) = unsafe {
        (
            &*device.cast::<Device>(),
            &*source.source.cast::<Buffer>(),
            &*target.target.cast::<Buffer>(),
        )
    };
    let dst = ColorAttachment {
        buffer: bo,
        size: [target.width, target.height],
        stride: target.row_pitch,
        bgra: target.bgra != 0,
    };
    crate::fence::issue(|| {
        let image = view.sample(d, src, dst, target.target_offset..stop)?;
        d.blit_sampled_at(
            dst,
            target.target_offset as u32,
            &image,
            region.src,
            region.dst,
        )
    })
}
