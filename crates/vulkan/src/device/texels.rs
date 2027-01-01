//! Buffers that shaders read as rows of texels.
use super::*;
use g31_abi::vk as abi;
use std::sync::Weak;

/// Texels in a view, `maxTexelBufferElements`.
pub(crate) const MAX_TEXELS: u32 = 65536;
/// Views start at multiples of this in their memory.
pub(crate) const ALIGNMENT: u64 = 64;

/// The bytes of a texel, if shaders can fetch those of this format from a
/// buffer.
pub(crate) fn bytes(format: vk::Format) -> Option<u32> {
    use vk::Format as F;
    Some(match format {
        F::R8_UNORM | F::R8_SNORM | F::R8_UINT | F::R8_SINT => 1,
        F::R8G8_UNORM
        | F::R8G8_SNORM
        | F::R8G8_UINT
        | F::R8G8_SINT
        | F::R16_UNORM
        | F::R16_SNORM
        | F::R16_UINT
        | F::R16_SINT
        | F::R16_SFLOAT => 2,
        F::R8G8B8A8_UNORM
        | F::R8G8B8A8_SNORM
        | F::R8G8B8A8_UINT
        | F::R8G8B8A8_SINT
        | F::B8G8R8A8_UNORM
        | F::A8B8G8R8_UNORM_PACK32
        | F::A8B8G8R8_SNORM_PACK32
        | F::A8B8G8R8_UINT_PACK32
        | F::A8B8G8R8_SINT_PACK32
        | F::A2B10G10R10_UNORM_PACK32
        | F::A2B10G10R10_UINT_PACK32
        | F::B10G11R11_UFLOAT_PACK32
        | F::R16G16_UNORM
        | F::R16G16_SNORM
        | F::R16G16_UINT
        | F::R16G16_SINT
        | F::R16G16_SFLOAT
        | F::R32_UINT
        | F::R32_SINT
        | F::R32_SFLOAT => 4,
        F::R16G16B16A16_UNORM
        | F::R16G16B16A16_UINT
        | F::R16G16B16A16_SINT
        | F::R16G16B16A16_SFLOAT
        | F::R32G32_UINT
        | F::R32G32_SINT
        | F::R32G32_SFLOAT => 8,
        F::R32G32B32A32_UINT | F::R32G32B32A32_SINT | F::R32G32B32A32_SFLOAT => 16,
        _ => return None,
    })
}

const FETCHED: vk::BufferUsageFlags = vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER;
const STORED: vk::BufferUsageFlags = vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER;

/// A view keeps neither its buffer nor the memory.
pub(super) struct View {
    pub(super) device: vk::Device,
    backing: Weak<memory::Backing>,
    format: vk::Format,
    offset: u64,
    texels: u32,
    /// What its buffer was made for.
    usage: vk::BufferUsageFlags,
}
impl Object for vk::BufferView {
    type Data = Arc<View>;
}

impl View {
    unsafe fn new(device: vk::Device, info: &vk::BufferViewCreateInfo<'_>) -> Result<Self> {
        if info.s_type != vk::StructureType::BUFFER_VIEW_CREATE_INFO {
            return Err(INVALID);
        }
        if !info.p_next.is_null() || !info.flags.is_empty() {
            return Err(UNSUPPORTED);
        }
        // SAFETY: the application owns the buffer during this call.
        let buffer = unsafe { info.buffer.get()? };
        let backing = buffer.backing(device, vk::BufferUsageFlags::empty())?;
        let usage = buffer.usage;
        let size = u64::from(bytes(info.format).ok_or(UNSUPPORTED)?);
        let rest = buffer.size.checked_sub(info.offset).ok_or(INVALID)?;
        let whole = info.range == vk::WHOLE_SIZE;
        let range = if whole {
            rest / size * size
        } else {
            info.range
        };
        let texels = u32::try_from(range / size).map_err(|_| INVALID)?;
        if range > rest
            || !range.is_multiple_of(size)
            || !info.offset.is_multiple_of(ALIGNMENT)
            || !(1..=MAX_TEXELS).contains(&texels)
            || !usage.intersects(FETCHED | STORED)
        {
            return Err(INVALID);
        }
        Ok(Self {
            device,
            backing: Arc::downgrade(backing),
            format: info.format,
            offset: info.offset,
            texels,
            usage,
        })
    }

    /// For lookups, or for loads and stores.
    pub(super) fn resolve(&self, device: vk::Device, stored: bool) -> Result<Resolved> {
        let fits = match stored {
            true => self.usage.contains(STORED) && image::stored(self.format),
            false => self.usage.contains(FETCHED),
        };
        let backing = self.backing.upgrade().filter(|b| b.memory.live());
        let backing = backing.filter(|_| self.device == device && fits);
        let backing = backing.ok_or(INVALID)?;
        Ok(Resolved {
            memory: backing.memory.clone(),
            offset: backing.offset + self.offset,
            format: self.format,
            texels: self.texels,
        })
    }
}

/// What a draw reads. It holds the memory.
pub(super) struct Resolved {
    pub memory: Arc<memory::Allocation>,
    /// From the start of the memory.
    offset: u64,
    format: vk::Format,
    texels: u32,
}

impl Resolved {
    pub fn range(&self) -> std::ops::Range<u64> {
        let bytes = u64::from(self.texels) * u64::from(bytes(self.format).unwrap_or(0));
        self.offset..self.offset + bytes
    }

    /// The application can write to the memory at any time, so the GPU has to
    /// read the texels where they are.
    pub fn describe(&self) -> abi::BoundTexture {
        let row = self.texels * bytes(self.format).unwrap_or(0);
        let mut bound = abi::BoundTexture {
            bo: self.memory.bo,
            base_offset: self.offset,
            width: self.texels,
            height: 1,
            mip_count: 1,
            layer_count: 1,
            format: self.format.as_raw() as u32,
            view_type: abi::VIEW_TYPE_BUFFER,
            is_render_target: 1,
            ..Default::default()
        };
        bound.mip_offsets[0] = self.offset;
        bound.mip_pitches[0] = row.next_multiple_of(ALIGNMENT as u32);
        bound
    }

    /// The same for loads and stores.
    pub fn stored(&self) -> abi::BoundImage {
        let range = self.range();
        let bytes = range.end - range.start;
        abi::BoundImage {
            bo: self.memory.bo,
            offset: self.offset,
            bytes,
            size: [self.texels, 1, 1],
            row: bytes as u32,
            layer: bytes as u32,
        }
    }

    pub fn texel_bytes(&self) -> u32 {
        bytes(self.format).unwrap_or(0)
    }
}

unsafe extern "system" fn create_view(
    device: vk::Device,
    info: *const vk::BufferViewCreateInfo<'_>,
    alloc: Alloc<'_>,
    out: *mut vk::BufferView,
) -> vk::Result {
    // SAFETY: the application provides the description and room for a handle.
    status(|| unsafe {
        if out.is_null() || !out.is_aligned() {
            return Err(INVALID);
        }
        out.write(vk::BufferView::null());
        let view = View::new(device, &items(info, 1)?[0])?;
        create(out, alloc, Arc::new(view))
    })
}

pub(super) fn lookup(name: &[u8]) -> vk::PFN_vkVoidFunction {
    match name {
        b"vkCreateBufferView" => entry!(create_view, vk::PFN_vkCreateBufferView),
        b"vkDestroyBufferView" => {
            entry!(destroy::<vk::BufferView>, vk::PFN_vkDestroyBufferView)
        }
        _ => None,
    }
}
