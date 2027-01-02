//! Buffer transfers are immutable from recording onward. No VkBuffer
//! handle, VkBufferCopy pointer or caller-provided update data survives.
use super::{
    memory::{Allocation, Backing, Buffer},
    *,
};
#[cfg(test)]
use g31_execution::{Access, Mode, Stage};
use std::sync::Weak;
use vk::BufferUsageFlags as Usage;

enum Source<M> {
    Copy(M, u64),
    /// The same bytes over and over again.
    Pattern([u8; 16]),
    Update(Arc<Vec<u8>>),
}

pub(crate) struct Transfer<M, I = ()> {
    source: Source<M>,
    destination: M,
    offset: u64,
    bytes: u64,
    dst_image: Option<I>,
}

// A recording does not extend the validity of a destroyed Vulkan object.
// Once admitted to the queue, a job keeps both BOs through retirement.
pub(crate) type Recorded = Transfer<Weak<Backing>, Weak<image::Binding>>;
pub(crate) type Invocation = Transfer<Arc<Allocation>, Arc<image::Binding>>;

impl Recorded {
    #[cfg(all(test, target_os = "linux"))]
    pub(crate) fn seal(&self, h: &mut sha2::Sha256) -> Option<()> {
        use sha2::Digest;
        let Source::Pattern(word) = &self.source else {
            return None;
        };
        h.update(&word[..4]);
        h.update(self.destination.as_ptr().addr().to_le_bytes());
        h.update(self.offset.to_le_bytes());
        h.update(self.bytes.to_le_bytes());
        Some(())
    }
    pub(crate) fn retained_bytes(&self) -> usize {
        match &self.source {
            Source::Update(data) => data.capacity() + size_of::<Vec<u8>>(),
            _ => 0,
        }
    }
    pub(crate) fn resolve(&self) -> std::result::Result<Invocation, Error> {
        let live = |binding: &Weak<Backing>| {
            binding
                .upgrade()
                .filter(|b| b.memory.live())
                .map(|b| b.memory.clone())
                .ok_or(Error::StaleObject)
        };
        let dst_image = match &self.dst_image {
            Some(img) => Some(
                img.upgrade()
                    .filter(|i| i.live())
                    .ok_or(Error::StaleObject)?,
            ),
            None => None,
        };
        Ok(Invocation {
            source: match &self.source {
                Source::Copy(src, offset) => Source::Copy(live(src)?, *offset),
                Source::Pattern(word) => Source::Pattern(*word),
                Source::Update(data) => Source::Update(data.clone()),
            },
            destination: live(&self.destination)?,
            offset: self.offset,
            bytes: self.bytes,
            dst_image,
        })
    }
}

impl Invocation {
    // Private GPU copies are an implementation of vertex fetch. The public
    // VkBuffer only needs VERTEX_BUFFER usage. Never require TRANSFER_SRC or
    // read across a hole between attributes, even when the BO is larger.
    pub(super) fn pad_vertices(
        src: &Arc<Allocation>,
        at: u64,
        stride: u32,
        valid: u8,
        dst: &Arc<Allocation>,
    ) -> std::result::Result<[Option<Self>; 3], Error> {
        if valid > 2
            // An earlier indexed draw may already have grown the private BO.
            || dst.size < 24
            || Arc::ptr_eq(src, dst)
            || !at.is_multiple_of(4)
            || !stride.is_multiple_of(4)
        {
            return Err(Error::InvalidRange);
        }
        let mut ops = [
            Some(Self {
                source: Source::Pattern([0; 16]),
                destination: dst.clone(),
                offset: 0,
                bytes: 24,
                dst_image: None,
            }),
            None,
            None,
        ];
        for i in 0..valid {
            let start = at
                .checked_add(u64::from(i) * u64::from(stride))
                .ok_or(Error::InvalidRange)?;
            if start.checked_add(8).is_none_or(|end| end > src.size) {
                return Err(Error::InvalidRange);
            }
            ops[usize::from(i) + 1] = Some(Self {
                source: Source::Copy(src.clone(), start),
                destination: dst.clone(),
                offset: u64::from(i) * 8,
                bytes: 8,
                dst_image: None,
            });
        }
        Ok(ops)
    }

    /// What it reads, and what it writes.
    #[cfg(test)]
    pub(crate) fn accesses(&self) -> (Option<Access>, Access) {
        let access = |memory: &Arc<Allocation>, start, mode| {
            // The ICD allocates a unique BO for each DeviceMemory and has
            // no imported alias path. VkBuffer bindings share this identity.
            let id = Arc::as_ptr(memory) as u64;
            Access {
                allocation: id,
                reservation: id,
                bytes: start..start + self.bytes,
                image: None,
                stage: Stage::Transfer,
                mode,
                owner: Some(0),
            }
        };
        let read = match &self.source {
            Source::Copy(src, offset) => Some(access(src, *offset, Mode::Read)),
            _ => None,
        };
        (read, access(&self.destination, self.offset, Mode::Write))
    }

    pub(crate) fn belongs_to(&self, render: &Arc<queue::Render>) -> bool {
        let same = |a: &Allocation| a.render.as_ref().is_some_and(|r| Arc::ptr_eq(r, render));
        same(&self.destination)
            && match &self.source {
                Source::Copy(src, _) => same(src),
                _ => true,
            }
    }

    /// Whether the GPU can do it, so that nobody has to wait.
    pub(crate) fn has_words(&self) -> bool {
        let from = match &self.source {
            Source::Copy(_, at) => *at,
            Source::Pattern(_) | Source::Update(_) => 0,
        };
        (from | self.offset | self.bytes).is_multiple_of(4)
    }

    /// Carry out transfers one after the other, behind everything so far.
    pub(crate) fn execute(
        all: &[&Self],
        session: &graphics::vk_fast::Session,
    ) -> std::result::Result<(), Error> {
        let descs = all.iter().map(|transfer| transfer.describe());
        session.transfer(&descs.collect::<std::result::Result<Vec<_>, _>>()?)?;
        all.iter()
            .for_each(|transfer| transfer.bump_image_generation());
        Ok(())
    }

    fn describe(&self) -> std::result::Result<g31_abi::vk::Transfer, Error> {
        let mut desc = g31_abi::vk::Transfer {
            from: ptr::null_mut(),
            from_offset: 0,
            to: self.destination.bo,
            to_offset: self.offset,
            bytes: self.bytes,
            data: ptr::null(),
            pattern: [0; 4],
        };
        match &self.source {
            Source::Copy(from, at) => (desc.from, desc.from_offset) = (from.bo, *at),
            Source::Update(data) if data.len() as u64 == self.bytes => desc.data = data.as_ptr(),
            Source::Update(_) => return Err(Error::InvalidRange),
            Source::Pattern(bytes) => {
                let words = bytes.as_chunks::<4>().0;
                desc.pattern = [0, 1, 2, 3].map(|i| u32::from_le_bytes(words[i]));
            }
        }
        if desc.to.is_null() || (desc.from.is_null() && matches!(self.source, Source::Copy(..))) {
            return Err(Error::DeviceLost);
        }
        Ok(desc)
    }

    pub(crate) fn bump_image_generation(&self) {
        if let Some(img) = &self.dst_image {
            img.written();
        }
    }

    pub(crate) fn start(
        &self,
    ) -> std::result::Result<(&'static g31_abi::Api, g31_abi::Handle), Error> {
        let render = self.destination.render.as_ref().ok_or(Error::DeviceLost)?;
        if !self.belongs_to(render) || !supported(render.api) || self.destination.bo.is_null() {
            return Err(Error::DeviceLost);
        }
        let (source, start, word, data) = match &self.source {
            Source::Copy(src, start) if !src.bo.is_null() => (src.bo, *start, 0, ptr::null()),
            Source::Copy(..) => return Err(Error::DeviceLost),
            Source::Pattern(texels) => {
                let words = texels.as_chunks::<4>().0;
                if words.iter().any(|word| *word != words[0]) {
                    return Err(Error::InvalidRange);
                }
                let word = u32::from_le_bytes(words[0]);
                (ptr::null_mut(), 0, word, ptr::null())
            }
            Source::Update(data) => (ptr::null_mut(), 0, 0, data.as_ptr()),
        };
        // SAFETY: ranges are absolute BO offsets checked when recorded.
        // The core stages inline bytes before returning its owned fence.
        let fence = unsafe {
            (render.api.transfer_buffer)(
                render.device,
                source,
                start,
                self.destination.bo,
                self.offset,
                self.bytes,
                word,
                data,
            )
        };
        Ok((render.api, fence))
    }
}

fn supported(api: &g31_abi::Api) -> bool {
    api.header.supports(
        g31_abi::MAJOR,
        g31_abi::MINOR,
        g31_abi::API_BYTES,
        g31_abi::BUFFER_TRANSFER,
    )
}

fn target(buffer: &Buffer, device: vk::Device) -> Result<&Arc<Backing>> {
    let binding = buffer.backing(device, Usage::TRANSFER_DST)?;
    if binding
        .memory
        .render
        .as_ref()
        .is_some_and(|r| !supported(r.api))
    {
        return Err(UNSUPPORTED);
    }
    Ok(binding)
}

fn record_copy(
    stream: &queue::Buffer,
    device: vk::Device,
    source: &Buffer,
    destination: &Buffer,
    regions: impl ExactSizeIterator<Item = Result<vk::BufferCopy>>,
) -> Result {
    let src = source.backing(device, Usage::TRANSFER_SRC)?;
    let dst = target(destination, device)?;
    if regions.len() == 0 {
        return Err(INVALID);
    }
    if regions.len() > queue::MAX_OPS {
        return Err(OOM);
    }
    let mut list = Vec::new();
    list.try_reserve_exact(regions.len()).map_err(|_| OOM)?;
    for region in regions {
        let r = region?;
        if r.size == 0
            || r.src_offset
                .checked_add(r.size)
                .is_none_or(|end| end > source.size)
            || r.dst_offset
                .checked_add(r.size)
                .is_none_or(|end| end > destination.size)
        {
            return Err(INVALID);
        }
        list.push((src.offset + r.src_offset, dst.offset + r.dst_offset, r.size));
    }
    copy_spans(stream, src, dst, list, None)
}

/// Offsets have already been checked against each bound resource and
/// translated into allocation coordinates. Check the *union* for aliases.
pub(super) fn copy_spans(
    stream: &queue::Buffer,
    src: &Arc<Backing>,
    dst: &Arc<Backing>,
    list: Vec<(u64, u64, u64)>,
    dst_image: Option<&Arc<image::Binding>>,
) -> Result {
    if !supported_binding(dst) {
        return Err(UNSUPPORTED);
    }
    if Arc::ptr_eq(&src.memory, &dst.memory) {
        // Compare every destination with the entire source union, including
        // cross-region overlap through different bindings of the same BO.
        let mut reads = Vec::new();
        reads.try_reserve_exact(list.len()).map_err(|_| OOM)?;
        reads.extend(list.iter().map(|&(s, _, n)| (s, s + n)));
        reads.sort_unstable();
        let mut high = 0;
        for (_, end) in &mut reads {
            high = high.max(*end);
            *end = high;
        }
        for &(_, d, n) in &list {
            let count = reads.partition_point(|&(start, _)| start < d + n);
            if count != 0 && reads[count - 1].1 > d {
                return Err(INVALID);
            }
        }
    }
    let last = list.len().saturating_sub(1);
    for (idx, (start, offset, bytes)) in list.into_iter().enumerate() {
        stream
            .transfer(Recorded {
                source: Source::Copy(Arc::downgrade(src), start),
                destination: Arc::downgrade(dst),
                offset,
                bytes,
                dst_image: (idx == last)
                    .then(|| dst_image.map(Arc::downgrade))
                    .flatten(),
            })
            .map_err(error)?;
    }
    Ok(())
}
/// The pattern of a word.
fn repeated(word: u32) -> [u8; 16] {
    let bytes = word.to_le_bytes();
    std::array::from_fn(|i| bytes[i % 4])
}
fn supported_binding(dst: &Backing) -> bool {
    dst.memory.render.as_ref().is_none_or(|r| supported(r.api))
}
pub(super) fn fill_span(
    stream: &queue::Buffer,
    dst: &Arc<Backing>,
    offset: u64,
    bytes: u64,
    texels: [u8; 16],
    dst_image: Option<&Arc<image::Binding>>,
) -> Result {
    if !supported_binding(dst) {
        return Err(UNSUPPORTED);
    }
    stream
        .transfer(Recorded {
            source: Source::Pattern(texels),
            destination: Arc::downgrade(dst),
            offset,
            bytes,
            dst_image: dst_image.map(Arc::downgrade),
        })
        .map_err(error)
}

unsafe extern "system" fn copy(
    cmd: vk::CommandBuffer,
    src: vk::Buffer,
    dst: vk::Buffer,
    count: u32,
    regions: *const vk::BufferCopy,
) {
    unsafe {
        command::record_op(cmd, |stream, _| {
            record_copy(
                stream,
                cmd.get()?.device,
                src.get()?,
                dst.get()?,
                items(regions, count)?.iter().copied().map(Ok),
            )
        })
    }
}

unsafe extern "system" fn copy2(cmd: vk::CommandBuffer, info: *const vk::CopyBufferInfo2<'_>) {
    unsafe {
        command::record_op(cmd, |stream, _| {
            let info = &items(info, 1)?[0];
            if info.s_type != vk::StructureType::COPY_BUFFER_INFO_2 {
                return Err(INVALID);
            }
            let regions = items(info.p_regions, info.region_count)?.iter().map(|r| {
                if r.s_type != vk::StructureType::BUFFER_COPY_2 {
                    return Err(INVALID);
                }
                Ok(vk::BufferCopy {
                    src_offset: r.src_offset,
                    dst_offset: r.dst_offset,
                    size: r.size,
                })
            });
            record_copy(
                stream,
                cmd.get()?.device,
                info.src_buffer.get()?,
                info.dst_buffer.get()?,
                regions,
            )
        })
    }
}

unsafe extern "system" fn fill(
    cmd: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: u64,
    size: u64,
    word: u32,
) {
    unsafe {
        command::record_op(cmd, |stream, _| {
            let buffer = buffer.get()?;
            let binding = target(buffer, cmd.get()?.device)?;
            buffer.validate_barrier(offset, size)?;
            if !offset.is_multiple_of(4) || (size != vk::WHOLE_SIZE && !size.is_multiple_of(4)) {
                return Err(INVALID);
            }
            // WHOLE_SIZE fills only complete words. Ignore a 1..3-byte tail.
            let bytes = if size == vk::WHOLE_SIZE {
                (buffer.size - offset) & !3
            } else {
                size
            };
            if bytes == 0 {
                return Ok(());
            }
            stream
                .transfer(Recorded {
                    source: Source::Pattern(repeated(word)),
                    destination: Arc::downgrade(binding),
                    offset: binding.offset + offset,
                    bytes,
                    dst_image: None,
                })
                .map_err(error)
        })
    }
}

unsafe extern "system" fn update(
    cmd: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: u64,
    bytes: u64,
    data: *const c_void,
) {
    unsafe {
        command::record_op(cmd, |stream, _| {
            let buffer = buffer.get()?;
            let binding = target(buffer, cmd.get()?.device)?;
            if !offset.is_multiple_of(4) || !bytes.is_multiple_of(4) || bytes > 65536 {
                return Err(INVALID);
            }
            buffer.validate_barrier(offset, bytes)?;
            let source = items(data.cast::<u8>(), bytes as u32)?;
            let mut owned = Vec::new();
            owned.try_reserve_exact(source.len()).map_err(|_| OOM)?;
            owned.extend_from_slice(source);
            stream
                .transfer(Recorded {
                    source: Source::Update(Arc::new(owned)),
                    destination: Arc::downgrade(binding),
                    offset: binding.offset + offset,
                    bytes,
                    dst_image: None,
                })
                .map_err(error)
        })
    }
}

pub(super) fn lookup(name: &[u8]) -> vk::PFN_vkVoidFunction {
    match name {
        b"vkCmdCopyBuffer" => entry!(copy, vk::PFN_vkCmdCopyBuffer),
        b"vkCmdCopyBuffer2" => entry!(copy2, vk::PFN_vkCmdCopyBuffer2),
        b"vkCmdFillBuffer" => entry!(fill, vk::PFN_vkCmdFillBuffer),
        b"vkCmdUpdateBuffer" => entry!(update, vk::PFN_vkCmdUpdateBuffer),
        _ => None,
    }
}

#[cfg(test)]
mod tests;
