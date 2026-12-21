//! Freeze GL inputs while their stores are locked. Every operation that
//! depends on earlier GPU work runs after all those locks are released.
use super::*;

enum Source {
    Producer(Arc<Write>),
    Private {
        buffer: Buffer,
        span: Range<usize>,
        writes: Vec<Arc<Write>>,
    },
}

pub(super) fn pinned<T>(
    span: &Range<usize>,
    history: &VecDeque<Arc<T>>,
    range: impl Fn(&T) -> &Range<usize>,
) -> Result<Vec<Arc<T>>> {
    let mut writes = Vec::new();
    for write in history {
        let part = range(write);
        if span.start < part.end && part.start < span.end && !part.is_empty() {
            writes.try_reserve(1).map_err(|_| OUT_OF_MEMORY)?;
            writes.push(write.clone());
        }
    }
    Ok(writes)
}

fn stage(device: &Device, w: &Window<'_>) -> Result<Frozen<Source>> {
    let b = w.store;
    let len = w.span.len();
    let direct = indirect::existing(
        &w.span,
        b.writes.iter().map(|p| (&p.target, p.projection.is_some())),
    );
    let (buffer, offset, charge) = if let Some((index, offset)) = direct {
        let write = &b.writes[index];
        (
            Source::Producer(write.clone()),
            offset,
            write._charge.clone(),
        )
    } else {
        let size = len
            .checked_next_multiple_of(device.info().page_size as usize)
            .ok_or(OUT_OF_MEMORY)?;
        let charge = Arc::new(Charge::reserve(&b.gpu_budget, size)?);
        let writes = pinned(&w.span, &b.writes, |w| &w.target)?;
        let buffer = device
            .allocate(
                u32::try_from(len).map_err(|_| OUT_OF_MEMORY)?,
                MemoryKind::Data,
            )
            .map_err(|e| classify(device, e))?;
        // This BO has never been submitted. Writing its shadow once needs
        // neither a predecessor fence nor a second full-size host copy.
        let shadow = b.data.get(w.span.clone()).ok_or(INVALID_OPERATION)?;
        buffer.write(0, shadow).map_err(|e| classify(device, e))?;
        (
            Source::Private {
                buffer,
                span: w.span.clone(),
                writes,
            },
            0,
            charge,
        )
    };
    Ok(Frozen {
        buffer,
        offset,
        bytes: len as u64,
        _charge: charge,
    })
}

fn complete(device: &Device, source: Frozen<Source>) -> Result<Buffer> {
    let start = Instant::now();
    let buffer = match source.buffer {
        Source::Producer(write) => indirect::source(device, &write, start)?,
        Source::Private {
            buffer,
            span,
            writes,
        } => {
            for write in writes {
                indirect::overlay(device, &span, &buffer, &write, start)?;
            }
            buffer
        }
    };
    if buffer.file_id() != device.id()
        || buffer.is_heap()
        || source
            .offset
            .checked_add(source.bytes)
            .is_none_or(|end| end > buffer.size())
    {
        return Err(INVALID_OPERATION);
    }
    Ok(buffer)
}

// The command can be orphaned, deleted or overwritten as soon as the
// call returns. Pin its precise input and its charge like an indirect draw.
// Never keep a GL store lock during a producer wait, import or transfer.
pub(super) fn stage_command<T>(
    store: &Store,
    span: Range<usize>,
    capture: impl FnOnce(&Window<'_>) -> Result<T>,
) -> Result<T> {
    let bytes = lock(store);
    // Revalidate the window if a shared context changed the data store
    // after the initial offset check.
    if bytes.mapping.is_some() || span.end > bytes.data.len() {
        return Err(INVALID_OPERATION);
    }
    if bytes
        .writes
        .iter()
        .any(|w| w.failed.load(Ordering::Acquire))
    {
        return Err(CONTEXT_LOST);
    }
    capture(&Window {
        store: &bytes,
        span,
    })
}

pub(in crate::gl::vertex::storage) fn freeze_command(
    device: &Device,
    store: &Store,
    span: Range<usize>,
) -> Result<Frozen> {
    let pending = stage_command(store, span, |w| stage(device, w))?;
    let offset = pending.offset;
    let bytes = pending.bytes;
    let charge = pending._charge.clone();
    Ok(Frozen {
        buffer: complete(device, pending)?,
        offset,
        bytes,
        _charge: charge,
    })
}

/// Like `freeze_command`, but a live producer that fully covers the window
/// and belongs to this render file is not waited for on the CPU. Its fence
/// is returned instead and must become an in_sync of the caller's job,
/// which then also chains its read lease behind that exact writer. Every
/// other source (private overlays, foreign files, finished or failed
/// writes) takes the original waiting path.
pub(in crate::gl::vertex::storage) fn freeze_command_chained(
    device: &Device,
    store: &Store,
    span: Range<usize>,
) -> Result<(Frozen, Option<Fence>)> {
    let pending = stage_command(store, span, |w| stage(device, w))?;
    if let Source::Producer(write) = &pending.buffer
        && let Some(fence) = chainable(device, write)
    {
        let buffer = write.buffer.clone();
        if buffer.is_heap()
            || pending
                .offset
                .checked_add(pending.bytes)
                .is_none_or(|end| end > buffer.size())
        {
            return Err(INVALID_OPERATION);
        }
        return Ok((
            Frozen {
                buffer,
                offset: pending.offset,
                bytes: pending.bytes,
                _charge: pending._charge,
            },
            // Negative control only: omit the in_sync. The Linux read lease
            // must then refuse to chain, so the dispatch fails visibly.
            (!fault_unchained()).then_some(fence),
        ));
    }
    let offset = pending.offset;
    let bytes = pending.bytes;
    let charge = pending._charge.clone();
    Ok((
        Frozen {
            buffer: complete(device, pending)?,
            offset,
            bytes,
            _charge: charge,
        },
        None,
    ))
}

fn fault_unchained() -> bool {
    static FAULT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FAULT.get_or_init(|| std::env::var_os("G31_FAULT_UNCHAINED_STORAGE").is_some())
}

fn chainable(device: &Device, write: &Write) -> Option<Fence> {
    (write.buffer.file_id() == device.id()
        && write.fence.file_id() == device.id()
        && !write.failed.load(Ordering::Acquire)
        && write.fence.status() == Status::Active)
        .then(|| write.fence.clone())
}

// Plan::freeze calls stage once per distinct window. Preserve its subview
// offsets and budget references while replacing each source with its slot.
// Three slots cover all command, vertex and optional index inputs.
pub(super) fn prepare<P, T: Clone>(
    c: &Binding,
    offset: usize,
    width: u32,
    mut stage: impl FnMut(&Window<'_>) -> Result<Frozen<P>>,
    mut complete: impl FnMut(Frozen<P>) -> Result<T>,
) -> Result<DrawInputs<T>> {
    let mut sources = [None, None, None];
    let views = capture(c, offset, width, |plan| {
        let mut slots = sources.iter_mut().enumerate();
        plan.freeze(|w| {
            let (index, slot) = slots.next().ok_or(INVALID_OPERATION)?;
            let src = stage(w)?;
            let view = Frozen {
                buffer: index,
                offset: src.offset,
                bytes: src.bytes,
                _charge: src._charge.clone(),
            };
            *slot = Some(src);
            Ok(view)
        })
    })?;
    // capture returned only owned data. Even a failed wait or import must
    // release every remaining source, destination and budget reservation.
    let mut ready = [None, None, None];
    for (dst, source) in ready.iter_mut().zip(sources) {
        *dst = source.map(&mut complete).transpose()?;
    }
    let resolve = |v: Frozen<usize>| -> Result<Frozen<T>> {
        let buffer = ready
            .get(v.buffer)
            .and_then(Option::as_ref)
            .ok_or(INVALID_OPERATION)?;
        Ok(Frozen {
            buffer: buffer.clone(),
            offset: v.offset,
            bytes: v.bytes,
            _charge: v._charge,
        })
    };
    let indices = if let Some((idx, width)) = views.indices {
        Some((resolve(idx)?, width))
    } else {
        None
    };
    Ok(DrawInputs {
        command: resolve(views.command)?,
        vertices: resolve(views.vertices)?,
        stride: views.stride,
        indices,
    })
}

pub(super) fn freeze(c: &Binding, offset: usize, width: u32) -> Result<DrawInputs> {
    prepare(
        c,
        offset,
        width,
        |w| stage(c.frames.device.as_ref().ok_or(INVALID_OPERATION)?, w),
        |s| complete(c.frames.device.as_ref().ok_or(INVALID_OPERATION)?, s),
    )
}
