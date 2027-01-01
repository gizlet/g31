//! Compute shaders from the general compiler. Their jobs are in flight beside
//! the passes of a session. The kernel lets jobs that name the same buffer run
//! one after the other, so only the CPU has to wait for what they change.
use super::*;
use g31_compiler::graphics::{
    DriverWord, MAX_GROUPS, MAX_IMAGES, MAX_LOCAL, MAX_SHARED, MAX_THREADS, STAGE_BUFFERS,
    SpirvKernel, TRANSLATED_BUFFERS, link_spirv_compute,
};
use std::ops::Range;

const _: () = assert!(TRANSLATED_BUFFERS as usize <= abi::MAX_KERNEL_BUFFERS);
const _: () = assert!(MAX_IMAGES == abi::MAX_KERNEL_IMAGES);
const _: () = assert!(g31_compiler::graphics::NEXT_ELEMENT == abi::NEXT_ELEMENT);
const _: () = {
    assert!(STAGE_BUFFERS == abi::MAX_STAGE_BUFFERS);
    assert!(MAX_GROUPS == abi::MAX_KERNEL_GROUPS);
    assert!(MAX_THREADS == abi::MAX_KERNEL_THREADS);
    assert!(MAX_SHARED == abi::MAX_KERNEL_SHARED);
    let (ours, theirs) = (MAX_LOCAL, abi::MAX_KERNEL_LOCAL);
    assert!(ours[0] == theirs[0] && ours[1] == theirs[1] && ours[2] == theirs[2]);
};
/// Dispatches that go to the GPU in one piece at most.
const MAX_BATCH: usize = 256;
/// A shader can read so many bytes from the start of any block, also if there
/// is no buffer.
const LEAST: u32 = abi::KERNEL_ALIGNMENT as u32;

struct VkKernel {
    inner: SpirvKernel,
    /// Its code for the device with this number.
    code: Mutex<Option<(u64, Buffer)>>,
    /// The end of the push constants that it reads.
    push_bytes: u32,
}

impl VkKernel {
    fn code(&self, device: &Device) -> io::Result<Buffer> {
        let mut known = self.code.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((id, code)) = &*known
            && *id == device.id()
        {
            return Ok(code.clone());
        }
        let code = device.kernel_code(&self.inner.program)?;
        *known = Some((device.id(), code.clone()));
        Ok(code)
    }
}

/// A dispatch with everything that its shader reads.
pub(super) struct Ready<'a> {
    pub(super) program: &'a Program,
    pub(super) code: Buffer,
    pub(super) uniforms: Vec<f32>,
    pub(super) image: Option<SampledImage>,
    pub(super) groups: [u32; 3],
}

/// Dispatches that go to the GPU together.
#[derive(Default)]
pub(super) struct Batch<'a> {
    pub(super) ready: Vec<Ready<'a>>,
    pub(super) buffers: Vec<Buffer>,
    /// The reservations of the images that they use.
    images: Vec<u64>,
    /// What their shaders can change, by the reservation of the memory.
    changed: Vec<(u64, Range<u64>)>,
    /// Buffers only for these dispatches, and how much of each is in use.
    pub(super) staging: Vec<(Buffer, u64)>,
}

/// The bytes of a buffer that a shader can read.
pub(super) struct Block {
    pub buffer: Buffer,
    /// Where they are in it, and for the GPU.
    pub start: u64,
    pub address: u32,
    pub bytes: u32,
}

impl Block {
    /// What the driver puts into a word, if that is about one of these blocks.
    pub fn word(blocks: &[Self], what: DriverWord) -> Option<u32> {
        let of = |k: u8| blocks.get(usize::from(k));
        Some(match what {
            DriverWord::Address(k) => of(k)?.address,
            DriverWord::Size(k) => of(k)?.bytes,
            // No access goes over the end of the last whole word.
            DriverWord::Last(k, bytes) => (of(k)?.bytes & !3).saturating_sub(bytes.into()),
            _ => return None,
        })
    }
}

impl SessionState {
    /// A part of a buffer as a block. Without a buffer there is nothing in it.
    ///
    /// # Safety
    /// The caller keeps the buffer.
    pub(super) unsafe fn block(
        &mut self,
        device: &Device,
        bound: abi::BoundBuffer,
    ) -> io::Result<Block> {
        let bo = if bound.bo.is_null() || !bound.bo.cast::<Buffer>().is_aligned() {
            None
        } else {
            // SAFETY: as for this function.
            let bo = unsafe { &*bound.bo.cast::<Buffer>() };
            (bound.offset < bo.size() && bound.range != 0).then_some(bo)
        };
        let (buffer, start, bytes) = match bo {
            Some(bo) => {
                let bytes = bound.range.min(bo.size() - bound.offset);
                (bo.clone(), bound.offset, bytes)
            }
            None => (self.nothing(device)?, 0, 0),
        };
        Ok(Block {
            address: u32::try_from(buffer.gpu_va() + start).map_err(io::Error::other)?,
            bytes: u32::try_from(bytes).map_err(io::Error::other)?,
            buffer,
            start,
        })
    }

    /// Wait for the dispatches that use a buffer, so that the CPU can.
    pub(super) fn settle_kernels(&mut self, bo: &Buffer) -> io::Result<()> {
        let res = bo.mapping().reservation;
        while let Some(i) = self.kernels.iter().position(|(r, _)| *r == res) {
            let (_, fence) = self.kernels.swap_remove(i);
            if let Err(e) = fence.wait(WAIT_TIMEOUT) {
                let _ = self.drain_all();
                return Err(e);
            }
            self.kernels.retain(|(_, f)| f.id() != fence.id());
        }
        Ok(())
    }

    /// Sixteen bytes of zeros for the blocks that have no buffer.
    fn nothing(&mut self, device: &Device) -> io::Result<Buffer> {
        if let Some(bo) = &self.nothing {
            return Ok(bo.clone());
        }
        let bo = device.allocate(LEAST, MemoryKind::Data)?;
        Ok(self.nothing.insert(bo).clone())
    }
}

/// What a lookup in this texture can reach in its memory, or some more.
fn reach(texture: &abi::BoundTexture) -> Range<u64> {
    let levels = (texture.mip_count as usize).min(abi::MAX_MIPS);
    let places = texture.mip_offsets[..levels]
        .iter()
        .zip(&texture.mip_pitches);
    let ends = places.enumerate().map(|(i, (at, &row))| {
        let rows = (texture.height >> i).max(1);
        at + u64::from(row) * u64::from(rows)
    });
    let layers = u64::from(texture.base_layer) + u64::from(texture.layer_count);
    let end = ends.max().unwrap_or(texture.base_offset);
    texture.base_offset..end.saturating_add(layers * texture.layer_stride)
}

/// # Safety
/// The caller keeps the image, and its memory during the command.
unsafe fn memory_of(image: &abi::BoundImage) -> Option<&Buffer> {
    if image.bo.is_null() || !image.bo.cast::<Buffer>().is_aligned() {
        return None;
    }
    // SAFETY: as for this function.
    let bo = unsafe { &*image.bo.cast::<Buffer>() };
    let end = image.offset.checked_add(image.bytes)?;
    (end <= bo.size() && !image.size.contains(&0)).then_some(bo)
}

/// # Safety
/// The caller keeps what `desc` names during its command.
unsafe fn prepare<'a>(
    session: &VkSession,
    st: &mut SessionState,
    batch: &mut Batch<'a>,
    desc: &abi::DispatchDesc,
    groups: [u32; 3],
) -> io::Result<()> {
    let slice = |count: u32| count as usize;
    // SAFETY: the caller keeps the kernel, and the arrays have these lengths.
    let (kernel, buffers, images, textures, push) = unsafe {
        let kernel: &'a VkKernel = &*desc.kernel.cast::<VkKernel>();
        let buffers = match slice(desc.buffer_count) {
            0 => &[][..],
            n => std::slice::from_raw_parts(desc.buffers, n),
        };
        let images = match slice(desc.image_count) {
            0 => &[][..],
            n => std::slice::from_raw_parts(desc.images, n),
        };
        let textures = match slice(desc.texture_count) {
            0 => &[][..],
            n => std::slice::from_raw_parts(desc.textures, n),
        };
        let push = match slice(desc.push_bytes) {
            0 => &[][..],
            n => std::slice::from_raw_parts(desc.push, n),
        };
        (kernel, buffers, images, textures, push)
    };
    let program = &kernel.inner.program;
    let what = program.kernel().ok_or_else(|| refused!())?;
    if buffers.len() != kernel.inner.buffers.len()
        || images.len() != kernel.inner.images.len()
        || textures.len() < kernel.inner.samplers.len()
    {
        return Err(refused!());
    }
    // The texture unit can have old texels of what these dispatches change.
    let is_changed = |texture: &abi::BoundTexture| {
        let bo = texture.bo.cast::<Buffer>();
        if batch.changed.is_empty() || bo.is_null() || !bo.is_aligned() {
            return false;
        }
        // SAFETY: the caller keeps it during the command.
        let res = unsafe { &*bo }.mapping().reservation;
        let seen = reach(texture);
        let mut changed = batch.changed.iter();
        changed.any(|(r, at)| *r == res && at.start < seen.end && seen.start < at.end)
    };
    if textures.iter().any(is_changed) {
        batch.submit(session, st)?;
    }
    let mut blocks = Vec::with_capacity(buffers.len());
    for (&bound, own) in buffers.iter().zip(&what.buffers) {
        // SAFETY: the caller keeps it during the command.
        let block = unsafe { st.block(&session.device, bound)? };
        if own.changed {
            let range = block.start..block.start + u64::from(block.bytes);
            let changed = (block.buffer.mapping().reservation, range);
            batch.changed.push(changed);
        }
        blocks.push(block);
    }
    let mut used: Vec<_> = blocks.iter().map(|block| block.buffer.clone()).collect();
    // The words of an image in the order of `ImageWord`. Without an image there are no
    // texels, but the address still has to be one that the shader can read from.
    let mut found = [[0; 6]; MAX_IMAGES];
    for (own, words) in what.images.iter().zip(&mut found) {
        if !own.used {
            continue;
        }
        let image = images.get(own.binding as usize).ok_or_else(|| refused!())?;
        // SAFETY: the caller keeps it during the command.
        let Some(bo) = (unsafe { memory_of(image) }) else {
            let bo = st.nothing(&session.device)?;
            words[0] = bo.gpu_va() as u32;
            used.push(bo);
            continue;
        };
        let address = u32::try_from(bo.gpu_va() + image.offset).map_err(io::Error::other)?;
        let [width, height, layers] = image.size;
        *words = [address, width, height, layers, image.row, image.layer];
        let res = bo.mapping().reservation;
        if own.changed {
            let range = image.offset..image.offset + image.bytes;
            batch.changed.push((res, range));
        }
        batch.images.push(res);
        used.push(bo.clone());
    }

    let mut uniforms = vec![0f32; program.uniform_words()];
    for copy in &kernel.inner.uniform_copies {
        for i in 0..copy.words {
            let at = (copy.src_word + i) as usize * 4;
            let word = push
                .get(at..at + 4)
                .map_or([0; 4], |b| [b[0], b[1], b[2], b[3]]);
            let to = uniforms.get_mut((copy.dst_word + i) as usize);
            *to.ok_or_else(|| refused!())? = f32::from_le_bytes(word);
        }
    }
    put_sizes(
        &kernel.inner.texture_sizes,
        &kernel.inner.samplers,
        textures,
        &mut uniforms,
    );
    for &(word, what) in &what.driver {
        let number = match what {
            DriverWord::Groups(axis) => groups[usize::from(axis)],
            DriverWord::Image(k, word) => found[usize::from(k)][word as usize],
            of_block => Block::word(&blocks, of_block).ok_or_else(|| refused!())?,
        };
        uniforms[usize::from(word)] = f32::from_bits(number);
    }

    // The last ones are there for their size only.
    let textures = &textures[..program.sampler_count()];
    let mut targets = Vec::new();
    let (device, budget) = (&session.device, &session.budget);
    let image = resolve_draw_texture(device, budget, st, textures, &mut targets, None)?;
    batch.images.extend(targets.iter().map(|(res, _)| *res));
    let code = kernel.code(&session.device)?;
    for bo in used {
        if !batch.buffers.iter().any(|b| b.handle() == bo.handle()) {
            batch.buffers.push(bo);
        }
    }
    batch.ready.push(Ready {
        program,
        code,
        uniforms,
        image,
        groups,
    });
    Ok(())
}

impl Batch<'_> {
    pub(super) fn is_full(&self) -> bool {
        self.ready.len() >= MAX_BATCH
    }

    pub(super) fn submit(&mut self, session: &VkSession, st: &mut SessionState) -> io::Result<()> {
        let batch = std::mem::take(self);
        if batch.ready.is_empty() {
            return Ok(());
        }
        st.throttle()?;
        let dispatches: Vec<_> = batch
            .ready
            .iter()
            .map(|ready| g31_linux::Dispatch {
                program: ready.program,
                uniforms: &ready.uniforms,
                image: ready.image.as_ref(),
                code: &ready.code,
                groups: ready.groups,
            })
            .collect();
        let buffers: Vec<&Buffer> = batch.buffers.iter().collect();
        let mut waits = Vec::new();
        st.collect_waits(&batch.images, &[], &mut waits);
        let waits: Vec<&Fence> = waits.iter().collect();
        let leases = &st.active_writes;
        let run = |device: &Device| device.dispatch(&dispatches, &buffers, &[], leases, &waits);
        let fence = match run(&session.pooled) {
            Err(e) if out_of_memory(&e) && !session.device.is_lost() => {
                session.pool.purge();
                run(&session.pooled)?
            }
            result => result?,
        };
        // What the CPU knows about buffers is no longer true.
        st.buffers_changed();
        for bo in &batch.buffers {
            let res = bo.mapping().reservation;
            st.kernels.push((res, fence.clone()));
        }
        for (bo, _) in batch.staging {
            session.pool.retire_data(bo, &fence);
        }
        st.record_rw_fence(fence, &batch.images, &[]);
        Ok(())
    }
}

/// # Safety
/// The caller keeps what `descs` name during its command.
unsafe fn dispatch_all(session: &VkSession, descs: &[abi::DispatchDesc]) -> io::Result<()> {
    let mut st = session.state.lock().unwrap_or_else(|e| e.into_inner());
    // Copies and passes that nobody has waited for yet come first.
    st.flush_pending_work(&session.pooled)?;
    session.pooled.submit_chain()?;
    let mut batch = Batch::default();
    let mut failure = Ok(());
    for desc in descs {
        if desc.kernel.is_null() || !desc.kernel.cast::<VkKernel>().is_aligned() {
            failure = Err(refused!());
            continue;
        }
        let mut groups = desc.groups;
        if !desc.arguments.is_null() {
            // The dispatches so far can write to them.
            batch.submit(session, &mut st)?;
            // SAFETY: the caller keeps it during the command.
            let bo = unsafe { &*desc.arguments.cast::<Buffer>() };
            let mut bytes = [0; 12];
            st.read_bo(bo, desc.arguments_offset, &mut bytes)?;
            let words = bytes.as_chunks::<4>().0;
            groups = std::array::from_fn(|i| u32::from_le_bytes(words[i]));
        }
        if groups.contains(&0) {
            continue;
        }
        let done = if groups.iter().any(|&n| n > abi::MAX_KERNEL_GROUPS) {
            Err(refused!())
        } else {
            // SAFETY: as for this function.
            unsafe { prepare(session, &mut st, &mut batch, desc, groups) }
        };
        // Do without a dispatch that fails, but not without the others.
        if done.is_err() {
            failure = done;
        }
        if batch.is_full() {
            batch.submit(session, &mut st)?;
        }
    }
    batch.submit(session, &mut st)?;
    failure
}

pub(crate) unsafe extern "C" fn dispatch_vk(
    session: Handle,
    descs: *const abi::DispatchDesc,
    count: u32,
) -> i32 {
    if session.is_null()
        || !session.cast::<VkSession>().is_aligned()
        || descs.is_null()
        || !descs.is_aligned()
    {
        return -1;
    }
    // SAFETY: the caller keeps the session, and what the descriptions name.
    let (s, result) = unsafe {
        let s = &*session.cast::<VkSession>();
        let descs = std::slice::from_raw_parts(descs, count as usize);
        (s, dispatch_all(s, descs))
    };
    s.outcome("a dispatch", result)
}

pub(crate) unsafe extern "C" fn read_vk_buffer(
    session: Handle,
    buffer: Handle,
    offset: u64,
    data: *mut u8,
    bytes: usize,
) -> i32 {
    if session.is_null()
        || !session.cast::<VkSession>().is_aligned()
        || buffer.is_null()
        || !buffer.cast::<Buffer>().is_aligned()
        || data.is_null()
        || bytes > isize::MAX as usize
    {
        return -1;
    }
    // SAFETY: the caller keeps both of them, and lends so many bytes.
    let (s, bo, out) = unsafe {
        (
            &*session.cast::<VkSession>(),
            &*buffer.cast::<Buffer>(),
            std::slice::from_raw_parts_mut(data, bytes),
        )
    };
    let mut st = s.state.lock().unwrap_or_else(|e| e.into_inner());
    let read = st
        .flush_pending_work(&s.pooled)
        .and_then(|()| st.read_bo(bo, offset, out));
    match read {
        Ok(()) => 0,
        Err(e) => {
            report(format_args!("a buffer cannot be read: {e}"));
            -1
        }
    }
}

pub(crate) unsafe extern "C" fn compile_vk_kernel(
    words: *const u32,
    count: usize,
    entry: *const c_char,
) -> Handle {
    if words.is_null() || !words.is_aligned() || !(5..=65536).contains(&count) || entry.is_null() {
        return null_mut();
    }
    // SAFETY: the caller lends a string and so many words.
    let (words, entry) = unsafe {
        let words = std::slice::from_raw_parts(words, count);
        (words, CStr::from_ptr(entry).to_str())
    };
    let Some(inner) = entry.ok().and_then(|e| link_spirv_compute(words, e).ok()) else {
        return null_mut();
    };
    if inner.samplers.len() > abi::MAX_SAMPLERS
        || inner.uniform_copies.iter().any(|c| c.set != PUSH_SET)
    {
        return null_mut();
    }
    let ends = inner
        .uniform_copies
        .iter()
        .map(|c| 4 * (c.src_word + c.words));
    let push_bytes = ends.max().unwrap_or(0);
    allocate(VkKernel {
        inner,
        code: Mutex::new(None),
        push_bytes,
    })
    .cast()
}

pub(crate) unsafe extern "C" fn destroy_vk_kernel(kernel: Handle) {
    unsafe { release(kernel.cast::<VkKernel>()) }
}

pub(crate) unsafe extern "C" fn vk_kernel_info(kernel: Handle, out: *mut abi::KernelInfo) -> bool {
    if kernel.is_null()
        || !kernel.cast::<VkKernel>().is_aligned()
        || out.is_null()
        || !out.is_aligned()
    {
        return false;
    }
    // SAFETY: the caller keeps the kernel.
    let kernel = unsafe { &*kernel.cast::<VkKernel>() };
    let Some(what) = kernel.inner.program.kernel() else {
        return false;
    };
    let mut info = abi::KernelInfo {
        local_size: what.local_size,
        push_bytes: kernel.push_bytes,
        buffer_count: kernel.inner.buffers.len() as u32,
        image_count: kernel.inner.images.len() as u32,
        sampler_count: kernel.inner.samplers.len() as u32,
        ..Default::default()
    };
    let buffers = kernel.inner.buffers.iter().zip(&what.buffers);
    for (to, (from, block)) in info.buffers.iter_mut().zip(buffers) {
        *to = abi::KernelBuffer {
            set: from.set,
            binding: from.binding,
            uniform: from.uniform.into(),
            changed: block.changed.into(),
        };
    }
    for own in &what.images {
        let k = own.binding as usize;
        let (Some(from), Some(to)) = (kernel.inner.images.get(k), info.images.get_mut(k)) else {
            return false;
        };
        *to = abi::KernelImage {
            set: from.set,
            binding: from.binding,
            buffer: from.buffer.into(),
            bytes: own.format.bytes(),
            changed: own.changed.into(),
        };
    }
    for (to, from) in info.samplers.iter_mut().zip(&kernel.inner.samplers) {
        *to = sampler_binding(from);
    }
    // SAFETY: there is room for one.
    unsafe { out.write(info) };
    true
}
