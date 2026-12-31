//! Dispatches of programs from the general compiler. Their shaders read whole
//! buffers where the GPU has them, and change them in place.
use super::*;
use g31_compiler::graphics::DriverWord;
use g31_linux::BufferTransfer;

/// A shader can read so many bytes from the start of any block, also if there
/// is no buffer or a smaller one.
const LEAST: usize = 16;

/// A buffer object that some blocks have a part of.
struct Used<'a> {
    store: &'a Store,
    bytes: StoreGuard<'a>,
    buffer: Buffer,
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
    let buffer = match storage.spares.take(device, room as u32) {
        Some(buffer) => buffer,
        None => device
            .allocate(room as u32, MemoryKind::Data)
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

/// Find the bytes of a store on the GPU, or bring them there.
fn place<'a>(c: &Binding, device: &Device, need: &'a Need) -> Result<Used<'a>> {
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
    let storage = &c.inputs.storage;
    let roomy = |buffer: &Buffer| (need.start + LEAST) as u64 <= buffer.size();
    let (buffer, write) = match found {
        Some((buffer, _)) if !changes && roomy(&buffer) => (buffer, None),
        Some((buffer, _)) if roomy(&buffer) && !c.draws_from(&buffer) => {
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
            let kept = (!changes).then(|| bytes.gpu_copy(device)).flatten();
            match kept.filter(roomy) {
                Some(buffer) => (buffer, None),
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
        write,
    })
}

/// Run the shader of a program for `groups`, none of which is zero. `state` has
/// its uniforms and textures.
pub(in crate::gl) fn dispatch_kernel(
    c: &mut Binding,
    state: &Recorded,
    groups: [u32; 3],
) -> Result<()> {
    progress(c, false)?;
    let device = &c.device_for_jobs()?;
    let program = &state.program;
    let kernel = program.kernel().ok_or(INVALID_OPERATION)?;

    // Each buffer object once, in an order that all contexts have.
    let mut needs: Vec<Need> = Vec::new();
    let mut blocks = Vec::with_capacity(kernel.buffers.len());
    for block in &kernel.buffers {
        let slot = c.inputs.storage.slots.get(block.binding as usize);
        let bound = slot.and_then(Option::as_ref);
        if let Some(bound) = bound {
            let start = bound.span.as_ref().map_or(0, |span| span.start);
            let known = needs
                .iter_mut()
                .find(|need| Arc::ptr_eq(&need.store, &bound.store));
            match known {
                Some(need) => {
                    need.changes |= block.changed;
                    need.start = need.start.max(start);
                }
                None => needs.push(Need {
                    store: bound.store.clone(),
                    changes: block.changed,
                    start,
                }),
            }
        }
        blocks.push(bound.map(|bound| (bound.store.clone(), bound.span.clone())));
    }
    needs.sort_unstable_by_key(|need| Arc::as_ptr(&need.store));
    let lost = |c: &mut Binding, code| {
        if code == CONTEXT_LOST {
            super::super::give_up(&mut c.inputs.submission_failed);
        }
        code
    };
    let mut used = Vec::with_capacity(needs.len());
    for need in &needs {
        // An empty one is as good as none.
        if lock(&need.store).data.is_empty() {
            continue;
        }
        match place(c, device, need) {
            Ok(found) => used.push(found),
            Err(code) => return Err(lost(c, code)),
        }
    }

    // Address and size of each block.
    let mut parts = Vec::with_capacity(blocks.len());
    let mut nothing = None;
    for block in blocks {
        let found = block.and_then(|(store, span)| {
            let of = used.iter().find(|u| Arc::ptr_eq(u.store, &store))?;
            let len = of.bytes.data.len();
            let span = span.map_or(0..len, |s| s.start.min(len)..s.end.min(len));
            let start = of.buffer.gpu_va() + span.start as u64;
            (!span.is_empty()).then_some((start, span.len() as u32))
        });
        let (address, bytes) = match found {
            Some(found) => found,
            None => {
                if nothing.is_none() {
                    let empty = device.allocate(LEAST as u32, MemoryKind::Data);
                    nothing = Some(empty.map_err(|e| classify(device, e))?);
                }
                (nothing.as_ref().map_or(0, Buffer::gpu_va), 0)
            }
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
    let buffers: Vec<&Buffer> = buffers.collect();
    let fence = device.dispatch(&[dispatch], &buffers, &[]).map_err(failed);
    let fence = match fence {
        Ok(fence) => fence,
        Err(code) => {
            drop(used);
            return Err(lost(c, code));
        }
    };
    let storage = &mut c.inputs.storage;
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
        });
        // All others are older, and for a part of the same bytes.
        changed.bytes.writes.clear();
        changed.bytes.writes.push_back(write.clone());
        storage.track(write, None);
        storage.issued += 1;
    }
    Ok(())
}
