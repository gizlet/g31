//! Dispatches of programs from the general compiler. Their shaders read whole
//! buffers where the GPU has them, and change them in place.
use super::super::handoff::jobs;
use super::*;
use crate::gl::texture::MAX_TEXELS;
use crate::gl::texture::image::{Texels, find, in_buffer};
use g31_compiler::graphics::{DriverWord, Image, ImageShape, ImageWord};
use g31_linux::BufferTransfer;

/// A shader can read so many bytes from the start of any block, also if there
/// is no buffer or a smaller one.
const LEAST: usize = 16;

/// A buffer object that some blocks have a part of.
struct Used<'a> {
    store: &'a Store,
    bytes: StoreGuard<'a>,
    buffer: Buffer,
    /// Where the bytes start there.
    at: u64,
    /// What a new write for the buffer takes over. None if nothing changes it.
    write: Option<(Arc<Charge>, Option<Arc<Heir>>)>,
}

impl Binding {
    /// Whether a draw that is still to be submitted reads this memory.
    fn draws_from(&self, buffer: &Buffer) -> bool {
        let aside = self.inputs.aside.iter().flat_map(|r| &r.pending);
        let mut draws = self.inputs.pending.iter().chain(aside);
        draws.any(|p| {
            p.general_mesh
                .as_ref()
                .is_some_and(|m| m.mesh.reads_from(buffer))
        })
    }

    fn device_for_jobs(&self) -> Result<Device> {
        let device = self.frames.device.as_ref().ok_or(INVALID_OPERATION)?;
        Ok(match &self.batch_pool {
            Some(pool) => device.with_batch_pool(pool),
            None => device.clone(),
        })
    }
}

/// Memory for a buffer of `len` bytes that a shader changes.
fn allocate(
    storage: &Bindings,
    device: &Device,
    bytes: &Bytes,
    len: usize,
) -> Result<(Buffer, Arc<Charge>)> {
    let room = len + LEAST;
    let size = room.next_multiple_of(device.info().page_size as usize);
    let charge = Charge::reserve(&bytes.gpu_budget, size)?;
    // To read results from memory without a cache takes ten times as long.
    let kind = match device.info().drm_version[1] {
        6.. => MemoryKind::Cached,
        _ => MemoryKind::Data,
    };
    let buffer = match storage.spares.take(device, room as u32, kind) {
        Some(buffer) => buffer,
        None => device
            .allocate(room as u32, kind)
            .map_err(|e| classify(device, e))?,
    };
    Ok((buffer, Arc::new(charge)))
}

/// A buffer object that a dispatch needs.
struct Need {
    store: Store,
    /// Whether the shader changes something in it.
    changes: bool,
    /// Where the last of its blocks starts.
    start: usize,
}

/// Change a part of a buffer object that has the newest bytes of a store. It
/// keeps having them. Returns what stands for its contents then, or None if
/// that is not possible or no better than to bring all of them back.
pub(in crate::gl::vertex) fn write_resident(
    c: &mut Binding,
    bytes: &Bytes,
    from: usize,
    src: &[u8],
) -> Result<Option<Arc<Write>>> {
    let Some(write) = bytes.resident() else {
        return Ok(None);
    };
    if src.len() == bytes.data.len()
        || !(from | src.len()).is_multiple_of(4)
        || c.draws_from(&write.buffer)
    {
        return Ok(None);
    }
    if write.failed.load(Ordering::Acquire) {
        return Err(CONTEXT_LOST);
    }
    let device = &c.device_for_jobs()?;
    if write.buffer.file_id() != device.id() {
        return Ok(None);
    }
    let changed = write.buffer.write_idle(from as u64, src);
    if changed.map_err(|e| classify(device, e))? {
        return Ok(Some(write.clone()));
    }
    // The GPU is not done with it, so it also makes this change.
    let Some((slab, offset)) = c.inputs.upload_ring.alloc_write(device, src) else {
        return Ok(None);
    };
    let from_ring = BufferTransfer::Copy {
        buffer: &slab,
        offset,
    };
    let count = src.len() as u64;
    let copied = device.transfer_buffer(from_ring, &write.buffer, from as u64, count, &[]);
    let Ok(fence) = copied else {
        return Ok(None);
    };
    let known = write.known.lock().unwrap_or_else(|e| e.into_inner());
    let storage = &mut c.inputs.storage;
    let write = Arc::new(Write {
        projection: None,
        target: write.target.clone(),
        buffer: write.buffer.clone(),
        fence,
        failed: storage.failed.clone(),
        _charge: write._charge.clone(),
        heir: write.heir.clone(),
        known: Mutex::new(known.clone()),
    });
    storage.track(write.clone(), None);
    storage.issued += 1;
    Ok(Some(write))
}

/// Find the bytes of a store on the GPU, or bring them there.
fn place<'a>(c: &mut Binding, device: &Device, need: &'a Need) -> Result<Used<'a>> {
    let (store, changes) = (&need.store, need.changes);
    let mut bytes = lock(store);
    if bytes.mapping.is_some() {
        return Err(INVALID_OPERATION);
    }
    let failed = |w: &Arc<Write>| w.failed.load(Ordering::Acquire);
    if bytes.writes.iter().any(failed) {
        return Err(CONTEXT_LOST);
    }
    let len = bytes.data.len();
    let found = bytes.written_on(device, 0..len);
    if found.is_none() {
        bytes.sync_range(0..len)?;
    }
    let drawn = found.as_ref().is_some_and(|(b, _)| c.draws_from(b));
    let storage = &c.inputs.storage;
    let roomy = |(buffer, at): &(Buffer, u64)| {
        let end = at + (need.start + LEAST) as u64;
        end <= buffer.size()
    };
    let mut at = 0;
    let (buffer, write) = match found {
        Some(found) if !changes && roomy(&found) => (found.0, None),
        Some(found) if roomy(&found) && !drawn => {
            let buffer = found.0;
            let last = bytes.writes.back().ok_or(INVALID_OPERATION)?;
            let write = (last._charge.clone(), last.heir.clone());
            (buffer, Some(write))
        }
        Some((buffer, _)) => {
            // Draws that come before the dispatch still need what is there,
            // or there is too little behind the start of a block.
            let (copy, charge) = allocate(storage, device, &bytes, len)?;
            let from = BufferTransfer::Copy {
                buffer: &buffer,
                offset: 0,
            };
            let count = len.next_multiple_of(4) as u64;
            device
                .transfer_buffer(from, &copy, 0, count, &[])
                .map_err(|e| classify(device, e))?;
            let heir = Heir::new(storage, &copy);
            (copy, Some((charge, Some(heir))))
        }
        None => {
            // What changes for each dispatch goes into the ring.
            let ring = &mut c.inputs.upload_ring;
            let kept = match changes {
                true => None,
                false => bytes
                    .on_gpu(device, ring, 0..len)
                    .or_else(|| Some((bytes.gpu_copy(device)?, 0))),
            };
            match kept.filter(roomy) {
                Some((buffer, start)) => {
                    at = start;
                    (buffer, None)
                }
                None => {
                    let (buffer, charge) = allocate(storage, device, &bytes, len)?;
                    let copied = buffer.write(0, &bytes.data);
                    copied.map_err(|e| classify(device, e))?;
                    let heir = Heir::new(storage, &buffer);
                    (buffer, Some((charge, Some(heir))))
                }
            }
        }
    };
    Ok(Used {
        store,
        bytes,
        buffer,
        at,
        write,
    })
}

/// What a shader finds in its image units, but for the texels of buffers.
pub(in crate::gl) fn find_images(c: &mut Binding, images: &[Image]) -> Result<Vec<Option<Texels>>> {
    let mut found: Vec<_> = images.iter().map(|_| None).collect();
    if !images.iter().any(|image| image.used) {
        return Ok(found);
    }
    let device = c.device_for_jobs()?;
    // Only those that the shader changes can still move to other memory.
    for changed in [true, false] {
        for (place, image) in found.iter_mut().zip(images) {
            if image.used && image.changed == changed && image.shape != ImageShape::Line {
                *place = find(c, &device, image)?;
            }
        }
    }
    Ok(found)
}

/// The textures of a draw or a dispatch that are in memory which passes write.
pub(in crate::gl::vertex) fn sampled_images(state: &Recorded) -> Vec<&Buffer> {
    let samples = state.texture.iter().chain(state.second_texture.as_deref());
    let samples = samples.chain(&state.extra_textures);
    samples.filter_map(|sample| sample.gpu_buffer()).collect()
}

/// Run the shader of a program for `groups`, none of which is zero. `state` has
/// its uniforms and textures, and `images` what `find_images` has found.
pub(in crate::gl) fn dispatch_kernel(
    c: &mut Binding,
    state: &Recorded,
    groups: [u32; 3],
    images: &[Option<Texels>],
) -> Result<()> {
    progress(c, false)?;
    let kernel = state.program.kernel().ok_or(INVALID_OPERATION)?;
    let device = c.device_for_jobs()?;
    let of = |pick: fn(&Image) -> bool| {
        let known = kernel.images.iter().zip(images);
        known.filter_map(move |(image, texels)| texels.as_ref().filter(|_| pick(image)))
    };
    let changed = of(|image| image.changed).map(|texels| &texels.buffer);
    let changed: Vec<&Buffer> = changed.collect();
    let loaded = of(|image| image.read && !image.changed).map(|texels| &texels.buffer);
    let mut read: Vec<&Buffer> = loaded.collect();
    let sampled = sampled_images(state);
    read.extend(&sampled);
    let leases = jobs::lease(c, &changed, &read)?;
    read.truncate(read.len() - sampled.len());
    match submit(
        c,
        &device,
        state,
        groups,
        images,
        [&changed, &read],
        &leases,
    ) {
        Ok(fence) => leases.submitted(c, fence),
        Err(code) => {
            leases.give_back();
            if code == CONTEXT_LOST {
                super::super::give_up(&mut c.inputs.submission_failed);
            }
            Err(code)
        }
    }
}

fn submit(
    c: &mut Binding,
    device: &Device,
    state: &Recorded,
    groups: [u32; 3],
    images: &[Option<Texels>],
    [changed, read]: [&[&Buffer]; 2],
    leases: &jobs::Images,
) -> Result<Fence> {
    let program = &state.program;
    let kernel = program.kernel().ok_or(INVALID_OPERATION)?;

    // Each buffer object once, in an order that all contexts have.
    let storage = &c.inputs.storage;
    let buffers = kernel.buffers.iter();
    let buffers = buffers.map(|b| (storage.slots.get(b.binding as usize), b.changed));
    let counters = kernel.counters.iter();
    let counters = counters.map(|b| (storage.counters.get(b.binding as usize), b.changed));
    let blocks = buffers.chain(counters).map(|(slot, changed)| {
        let bound = slot.and_then(Option::as_ref);
        let part = bound.map(|bound| (bound.store.clone(), bound.span.clone()));
        (part, changed)
    });
    // The images with the texels of buffers come behind them.
    let lines = kernel.images.iter().map(|image| {
        let part = (image.used && image.shape == ImageShape::Line)
            .then(|| in_buffer(c, image))
            .flatten();
        (part.map(|(store, span)| (store.0, span)), image.changed)
    });
    let first_image = kernel.buffers.len() + kernel.counters.len();
    let blocks: Vec<_> = blocks.chain(lines).collect();
    let mut needs: Vec<Need> = Vec::new();
    for (part, changed) in &blocks {
        let Some((store, span)) = part else {
            continue;
        };
        let start = span.as_ref().map_or(0, |span| span.start);
        let known = needs
            .iter_mut()
            .find(|need| Arc::ptr_eq(&need.store, store));
        match known {
            Some(need) => {
                need.changes |= changed;
                need.start = need.start.max(start);
            }
            None => needs.push(Need {
                store: store.clone(),
                changes: *changed,
                start,
            }),
        }
    }
    needs.sort_unstable_by_key(|need| Arc::as_ptr(&need.store));
    let mut used = Vec::with_capacity(needs.len());
    for need in &needs {
        // An empty one is as good as none.
        if lock(&need.store).data.is_empty() {
            continue;
        }
        used.push(place(c, device, need)?);
    }

    // Address and size of each block.
    let mut parts = Vec::with_capacity(blocks.len());
    let mut nothing = None;
    let mut missing = || -> Result<u64> {
        if nothing.is_none() {
            let empty = device.allocate(LEAST as u32, MemoryKind::Data);
            nothing = Some(empty.map_err(|e| classify(device, e))?);
        }
        Ok(nothing.as_ref().map_or(0, Buffer::gpu_va))
    };
    for (k, (block, _)) in blocks.into_iter().enumerate() {
        let found = block.and_then(|(store, span)| {
            let of = used.iter().find(|u| Arc::ptr_eq(u.store, &store))?;
            let len = of.bytes.data.len();
            let span = span.map_or(0..len, |s| s.start.min(len)..s.end.min(len));
            let start = of.buffer.gpu_va() + of.at + span.start as u64;
            (!span.is_empty()).then_some((start, span.len() as u32))
        });
        let (address, bytes) = match found {
            Some(found) => found,
            // Most images are somewhere else.
            None if k >= first_image => (0, 0),
            None => (missing()?, 0),
        };
        parts.push((u32::try_from(address).map_err(|_| OUT_OF_MEMORY)?, bytes));
    }

    let mut values = state.values.to_vec();
    for &(word, what) in &kernel.driver {
        let part = |k: u8| parts[usize::from(k)];
        let number = match what {
            DriverWord::Address(k) => part(k).0,
            DriverWord::Size(k) => part(k).1,
            // No access goes over the end of the last whole word.
            DriverWord::Last(k, bytes) => (part(k).1 & !3).saturating_sub(bytes.into()),
            DriverWord::Groups(axis) => groups[usize::from(axis)],
            DriverWord::Image(k, word) => {
                let k = usize::from(k);
                let (address, bytes) = parts[first_image + k];
                let texels = bytes / kernel.images[k].format.bytes();
                match (&images[k], word) {
                    (Some(texels), word) => texels.word(word),
                    (None, ImageWord::Address) if address == 0 => missing()? as u32,
                    (None, ImageWord::Address) => address,
                    (None, ImageWord::Width) => texels.min(MAX_TEXELS as u32),
                    (None, _) => 0,
                }
            }
        };
        values[usize::from(word)] = f32::from_bits(number);
    }
    let failed = |e| classify(device, e);
    let image = state.texture.as_ref().map(|sample| {
        let (second, more) = (state.second_texture.as_deref(), &state.extra_textures);
        let others = crate::gl::texture::Others::Join;
        sample.prepare_draw_all(device, second, more, &[], &[], others)
    });
    let image = image.transpose().map_err(failed)?;
    let code = c
        .inputs
        .storage
        .codes
        .get(device, program, Device::kernel_code);
    let code = code.map_err(failed)?;
    let dispatch = g31_linux::Dispatch {
        program,
        uniforms: &values,
        image: image.as_ref().map(|prepared| &prepared.image),
        code: &code,
        groups,
    };
    let buffers = used.iter().map(|u| &u.buffer).chain(&nothing);
    let buffers: Vec<&Buffer> = buffers.chain(changed.iter().copied()).collect();
    let fence = device
        .dispatch(&[dispatch], &buffers, read, leases.all(), &leases.waits())
        .map_err(failed)?;
    let storage = &mut c.inputs.storage;
    if used.iter().all(|u| u.write.is_none()) {
        storage.track(Write::nowhere(storage, &code, fence.clone()), None);
        storage.issued += 1;
    }
    for mut changed in used {
        let Some((charge, heir)) = changed.write else {
            continue;
        };
        let write = Arc::new(Write {
            projection: None,
            target: 0..changed.bytes.data.len(),
            buffer: changed.buffer,
            fence: fence.clone(),
            failed: storage.failed.clone(),
            _charge: charge,
            heir,
            known: Mutex::default(),
        });
        // All others are older, and for a part of the same bytes.
        changed.bytes.writes.clear();
        changed.bytes.writes.push_back(write.clone());
        storage.track(write, None);
        storage.issued += 1;
    }
    Ok(fence)
}
