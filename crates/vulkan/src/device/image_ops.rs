//! Linear single-subresource image transfers. All API rectangles are reduced
//! to checked BO spans during recording. Never keep a pointer to input
//! structs, copy row padding or implement an image copy on the host.
use super::*;
use image::Binding;
use vk::{BufferUsageFlags as B, ImageLayout as L, ImageUsageFlags as U};

fn range(r: vk::ImageSubresourceRange) -> Result {
    if r.aspect_mask != vk::ImageAspectFlags::COLOR
        || r.base_mip_level != 0
        || r.base_array_layer != 0
        || !matches!(r.level_count, 1 | vk::REMAINING_MIP_LEVELS)
        || !matches!(r.layer_count, 1 | vk::REMAINING_ARRAY_LAYERS)
    {
        return Err(INVALID);
    }
    Ok(())
}

fn usage(layout: L) -> Result<U> {
    match layout {
        L::GENERAL | L::PRESENT_SRC_KHR => Ok(U::empty()),
        L::TRANSFER_SRC_OPTIMAL => Ok(U::TRANSFER_SRC),
        L::TRANSFER_DST_OPTIMAL => Ok(U::TRANSFER_DST),
        L::COLOR_ATTACHMENT_OPTIMAL | L::ATTACHMENT_OPTIMAL => Ok(U::COLOR_ATTACHMENT),
        _ => Err(UNSUPPORTED),
    }
}
pub(super) unsafe fn transition(
    stream: &queue::Buffer,
    device: vk::Device,
    handle: vk::Image,
    r: vk::ImageSubresourceRange,
    old: L,
    new: L,
    sync2: bool,
) -> Result {
    range(r)?;
    let image = unsafe { handle.get()? };
    if !sync2 && (old == L::ATTACHMENT_OPTIMAL || new == L::ATTACHMENT_OPTIMAL) {
        return Err(UNSUPPORTED);
    }
    // With synchronization2, equal layout values express a pure memory
    // dependency. In particular, UNDEFINED -> UNDEFINED discards nothing.
    if sync2 && old == new {
        return stream
            .image_layout(image.binding(device, U::empty())?, None, None)
            .map_err(error);
    }
    let mut flags = usage(new)?;
    if !matches!(old, L::UNDEFINED | L::PREINITIALIZED) {
        flags |= usage(old)?;
    }
    let image = image.binding(device, flags)?;
    stream
        .image_layout(image, (old != L::UNDEFINED).then_some(old), Some(new))
        .map_err(error)
}

fn require<'a>(
    stream: &queue::Buffer,
    d: vk::Device,
    im: &'a image::Image,
    layout: L,
    access: U,
) -> Result<&'a Arc<Binding>> {
    if layout != L::GENERAL && usage(layout)? != access {
        return Err(INVALID);
    }
    let binding = im.binding(d, access)?;
    stream
        .image_layout(binding, Some(layout), None)
        .map_err(error)?;
    Ok(binding)
}

fn color(f: vk::Format, v: vk::ClearColorValue) -> Result<u32> {
    // SAFETY: all four variants consist of exactly four 32-bit words.
    // Select the member by the image's numeric class.
    let pixels = unsafe {
        match f {
            vk::Format::R8G8B8A8_UINT => v.uint32.map(|c| c.min(255) as u8),
            vk::Format::R8G8B8A8_SINT => v.int32.map(|c| c.clamp(-128, 127) as u8),
            vk::Format::R8G8B8A8_UNORM | vk::Format::B8G8R8A8_UNORM => {
                let mut rgba = v
                    .float32
                    .map(|x| (x.clamp(0., 1.) * 255.).round_ties_even() as u8);
                if f == vk::Format::B8G8R8A8_UNORM {
                    rgba.swap(0, 2);
                }
                rgba
            }
            _ => return Err(UNSUPPORTED),
        }
    };
    Ok(u32::from_le_bytes(pixels))
}

unsafe extern "system" fn clear(
    cmd: vk::CommandBuffer,
    image: vk::Image,
    layout: L,
    value: *const vk::ClearColorValue,
    n: u32,
    ranges: *const vk::ImageSubresourceRange,
) {
    unsafe {
        command::record_op(cmd, |stream, _| {
            if n == 0 || n as usize > queue::MAX_OPS {
                return Err(INVALID);
            }
            for r in items(ranges, n)? {
                range(*r)?
            }
            let dst = require(
                stream,
                cmd.get()?.device,
                image.get()?,
                layout,
                U::TRANSFER_DST,
            )?;
            let word = color(dst.format, items(value, 1)?[0])?;
            let bytes = 4 * u64::from(dst.size[0]);
            let height = u64::from(dst.size[1]);
            let offset = dst.backing.offset;
            if bytes == dst.stride {
                return transfer::fill_span(stream, &dst.backing, offset, bytes * height, word);
            }
            for y in 0..height {
                transfer::fill_span(stream, &dst.backing, offset + y * dst.stride, bytes, word)?;
            }
            Ok(())
        })
    }
}

type Spans = Vec<(u64, u64, u64)>;
#[derive(Clone, Copy)]
struct Plane {
    start: u64,
    pitch: u64,
}

impl Plane {
    fn image(
        i: &Binding,
        layers: vk::ImageSubresourceLayers,
        offset: vk::Offset3D,
        extent: vk::Extent3D,
    ) -> Result<Self> {
        if layers.aspect_mask != vk::ImageAspectFlags::COLOR
            || layers.mip_level != 0
            || layers.base_array_layer != 0
            || layers.layer_count != 1
            || offset.z != 0
            || extent.depth != 1
            || extent.width == 0
            || extent.height == 0
        {
            return Err(INVALID);
        }
        let x = u32::try_from(offset.x).map_err(|_| INVALID)?;
        let y = u32::try_from(offset.y).map_err(|_| INVALID)?;
        if x.checked_add(extent.width).is_none_or(|n| n > i.size[0])
            || y.checked_add(extent.height).is_none_or(|n| n > i.size[1])
        {
            return Err(INVALID);
        }
        // Image extent, pitch and binding were bounded by the allocation.
        Ok(Self {
            start: i.backing.offset + u64::from(y) * i.stride + u64::from(x) * 4,
            pitch: i.stride,
        })
    }
    fn buffer(base: u64, size: u64, r: &vk::BufferImageCopy) -> Result<Self> {
        let e = r.image_extent;
        let row = if r.buffer_row_length == 0 {
            e.width
        } else {
            r.buffer_row_length
        };
        if row < e.width
            || (r.buffer_image_height != 0 && r.buffer_image_height < e.height)
            || !r.buffer_offset.is_multiple_of(4)
            || e.height == 0
            || e.width == 0
        {
            return Err(INVALID);
        }
        let pitch = u64::from(row) * 4;
        // VUID-...-bufferRowLength-09108 also applies to a single row,
        // where the last addressed byte alone cannot detect a bad pitch.
        if pitch > i32::MAX as u64 {
            return Err(INVALID);
        }
        let last = u64::from(e.height - 1)
            .checked_mul(pitch)
            .and_then(|n| n.checked_add(u64::from(e.width) * 4))
            .and_then(|n| n.checked_add(r.buffer_offset))
            .ok_or(INVALID)?;
        if last > size {
            return Err(INVALID);
        }
        Ok(Self {
            start: base + r.buffer_offset,
            pitch,
        })
    }
    fn rows(self, dst: Self, e: vk::Extent3D, list: &mut Spans) -> Result {
        let width = u64::from(e.width) * 4;
        let height = e.height as usize;
        let (count, len) = if self.pitch == width && dst.pitch == width {
            (1, width * height as u64)
        } else {
            (height, width)
        };
        if count > queue::MAX_OPS - list.len() {
            return Err(OOM);
        }
        list.try_reserve(count).map_err(|_| OOM)?;
        for y in 0..count as u64 {
            list.push((self.start + y * self.pitch, dst.start + y * dst.pitch, len));
        }
        Ok(())
    }
}

unsafe fn buffer_copy<const UPLOAD: bool>(
    cmd: vk::CommandBuffer,
    b: vk::Buffer,
    img: vk::Image,
    layout: L,
    regions: impl ExactSizeIterator<Item = Result<vk::BufferImageCopy>>,
) {
    unsafe {
        command::record_op(cmd, |stream, _| {
            if regions.len() == 0 || regions.len() > queue::MAX_OPS {
                return Err(INVALID);
            }
            let d = cmd.get()?.device;
            let i = require(
                stream,
                d,
                img.get()?,
                layout,
                if UPLOAD {
                    U::TRANSFER_DST
                } else {
                    U::TRANSFER_SRC
                },
            )?;
            let buffer = b.get()?;
            let binding = buffer.backing(
                d,
                if UPLOAD {
                    B::TRANSFER_SRC
                } else {
                    B::TRANSFER_DST
                },
            )?;
            let mut list = Vec::new();
            for r in regions {
                let r = r?;
                let image = Plane::image(i, r.image_subresource, r.image_offset, r.image_extent)?;
                let buf = Plane::buffer(binding.offset, buffer.size, &r)?;
                let (src, dst) = if UPLOAD { (buf, image) } else { (image, buf) };
                src.rows(dst, r.image_extent, &mut list)?;
            }
            let (src, dst) = if UPLOAD {
                (binding, &i.backing)
            } else {
                (&i.backing, binding)
            };
            transfer::copy_spans(stream, src, dst, list)
        })
    }
}

unsafe fn image_copy(
    cmd: vk::CommandBuffer,
    a: vk::Image,
    old: L,
    b: vk::Image,
    new: L,
    regions: impl ExactSizeIterator<Item = Result<vk::ImageCopy>>,
) {
    unsafe {
        command::record_op(cmd, |stream, _| {
            if regions.len() == 0 || regions.len() > queue::MAX_OPS {
                return Err(INVALID);
            }
            let d = cmd.get()?.device;
            let a = require(stream, d, a.get()?, old, U::TRANSFER_SRC)?;
            let b = require(stream, d, b.get()?, new, U::TRANSFER_DST)?;
            let mut list = Vec::new();
            for region in regions {
                let r = region?;
                let src = Plane::image(a, r.src_subresource, r.src_offset, r.extent)?;
                let dst = Plane::image(b, r.dst_subresource, r.dst_offset, r.extent)?;
                src.rows(dst, r.extent, &mut list)?;
            }
            transfer::copy_spans(stream, &a.backing, &b.backing, list)
        })
    }
}

unsafe fn input<'a, T>(cmd: vk::CommandBuffer, p: *const T, n: u32) -> Option<&'a [T]> {
    if n as usize <= queue::MAX_OPS
        && let Ok(data) = unsafe { items(p, n) }
    {
        return Some(data);
    }
    unsafe { command::record_op(cmd, |_, _| Err(INVALID)) };
    None
}
unsafe extern "system" fn upload(
    cmd: vk::CommandBuffer,
    b: vk::Buffer,
    i: vk::Image,
    l: L,
    n: u32,
    p: *const vk::BufferImageCopy,
) {
    unsafe {
        if let Some(data) = input(cmd, p, n) {
            buffer_copy::<true>(cmd, b, i, l, data.iter().copied().map(Ok))
        }
    }
}
unsafe extern "system" fn download(
    cmd: vk::CommandBuffer,
    i: vk::Image,
    l: L,
    b: vk::Buffer,
    n: u32,
    p: *const vk::BufferImageCopy,
) {
    unsafe {
        if let Some(data) = input(cmd, p, n) {
            buffer_copy::<false>(cmd, b, i, l, data.iter().copied().map(Ok))
        }
    }
}
unsafe extern "system" fn copy(
    cmd: vk::CommandBuffer,
    a: vk::Image,
    old: L,
    b: vk::Image,
    new: L,
    n: u32,
    p: *const vk::ImageCopy,
) {
    unsafe {
        if let Some(data) = input(cmd, p, n) {
            image_copy(cmd, a, old, b, new, data.iter().copied().map(Ok))
        }
    }
}
fn row(r: &vk::BufferImageCopy2<'_>) -> Result<vk::BufferImageCopy> {
    if r.s_type != vk::StructureType::BUFFER_IMAGE_COPY_2 || !r.p_next.is_null() {
        return Err(INVALID);
    }
    Ok(vk::BufferImageCopy {
        buffer_offset: r.buffer_offset,
        buffer_row_length: r.buffer_row_length,
        buffer_image_height: r.buffer_image_height,
        image_subresource: r.image_subresource,
        image_offset: r.image_offset,
        image_extent: r.image_extent,
    })
}
fn rect(r: &vk::ImageCopy2<'_>) -> Result<vk::ImageCopy> {
    if r.s_type != vk::StructureType::IMAGE_COPY_2 || !r.p_next.is_null() {
        return Err(INVALID);
    }
    Ok(vk::ImageCopy {
        src_subresource: r.src_subresource,
        src_offset: r.src_offset,
        dst_subresource: r.dst_subresource,
        dst_offset: r.dst_offset,
        extent: r.extent,
    })
}
macro_rules! info {
    ($cmd:expr,$p:expr,$kind:ident) => {{
        let Some(record) = input($cmd, $p, 1) else {
            return;
        };
        let info = &record[0];
        if info.s_type != vk::StructureType::$kind || !info.p_next.is_null() {
            return command::record_op($cmd, |_, _| Err(INVALID));
        }
        let Some(data) = input($cmd, info.p_regions, info.region_count) else {
            return;
        };
        (info, data)
    }};
}
unsafe extern "system" fn upload2(
    cmd: vk::CommandBuffer,
    p: *const vk::CopyBufferToImageInfo2<'_>,
) {
    unsafe {
        let (i, data) = info!(cmd, p, COPY_BUFFER_TO_IMAGE_INFO_2);
        buffer_copy::<true>(
            cmd,
            i.src_buffer,
            i.dst_image,
            i.dst_image_layout,
            data.iter().map(row),
        )
    }
}
unsafe extern "system" fn download2(
    cmd: vk::CommandBuffer,
    p: *const vk::CopyImageToBufferInfo2<'_>,
) {
    unsafe {
        let (i, data) = info!(cmd, p, COPY_IMAGE_TO_BUFFER_INFO_2);
        buffer_copy::<false>(
            cmd,
            i.dst_buffer,
            i.src_image,
            i.src_image_layout,
            data.iter().map(row),
        )
    }
}
unsafe extern "system" fn copy2(cmd: vk::CommandBuffer, p: *const vk::CopyImageInfo2<'_>) {
    unsafe {
        let (i, data) = info!(cmd, p, COPY_IMAGE_INFO_2);
        image_copy(
            cmd,
            i.src_image,
            i.src_image_layout,
            i.dst_image,
            i.dst_image_layout,
            data.iter().map(rect),
        )
    }
}
pub(super) fn lookup(name: &[u8]) -> vk::PFN_vkVoidFunction {
    match name {
        b"vkCmdClearColorImage" => entry!(clear, vk::PFN_vkCmdClearColorImage),
        b"vkCmdCopyBufferToImage" => entry!(upload, vk::PFN_vkCmdCopyBufferToImage),
        b"vkCmdCopyImageToBuffer" => entry!(download, vk::PFN_vkCmdCopyImageToBuffer),
        b"vkCmdCopyImage" => entry!(copy, vk::PFN_vkCmdCopyImage),
        b"vkCmdCopyBufferToImage2" => entry!(upload2, vk::PFN_vkCmdCopyBufferToImage2),
        b"vkCmdCopyImageToBuffer2" => entry!(download2, vk::PFN_vkCmdCopyImageToBuffer2),
        b"vkCmdCopyImage2" => entry!(copy2, vk::PFN_vkCmdCopyImage2),
        _ => None,
    }
}
