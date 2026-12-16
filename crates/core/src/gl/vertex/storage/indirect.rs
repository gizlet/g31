//! GL stores have a CPU shadow and an ordered list of GPU-written intervals.
//! Use a live GPU producer or assemble exactly the requested interval with
//! GPU overlays. Never copy a GPU-written argument into the CPU shadow.
use super::*;
use g31_linux::{BufferTransfer, RobustProgram};
use std::os::fd::AsFd;

#[cfg(test)]
mod tests;

const COMMAND: usize = 12;

fn writable(
    span: Option<Range<usize>>,
    capacity: usize,
    local: u32,
    indexed: bool,
) -> Range<usize> {
    let bound = span.unwrap_or(0..capacity);
    let start = bound.start.min(capacity);
    let bytes = bound.end.min(capacity).saturating_sub(start);
    let step = 4 * local as usize;
    let groups = if indexed { COUNTS[0] as usize } else { 1 };
    let size = (bytes / step).min(groups) * step;
    start..start + size
}

// Match overlapping writes in issue order. Each destination byte names
// the latest covering write or the unchanged shadow if none covers it.
pub(super) fn pieces(
    wanted: &Range<usize>,
    written: &Range<usize>,
    projection: Option<&geometry::Projection>,
    mut copy: impl FnMut(usize, usize, usize) -> Result<()>,
) -> Result<()> {
    let mut next = wanted.start.max(written.start);
    let end = wanted.end.min(written.end);
    while next < end {
        let pos = next - written.start;
        let (src, len) = match projection {
            None => (pos, end - next),
            Some(p) => p.segment(pos).ok_or(INVALID_OPERATION)?,
        };
        let n = len.min(end - next);
        copy(src, next - wanted.start, n)?;
        next += n;
    }
    Ok(())
}

pub(super) fn source(device: &Device, write: &Write) -> Result<Buffer> {
    write.wait(TIMEOUT)?;
    if write.buffer.file_id() == device.id() {
        return Ok(write.buffer.clone());
    }
    // Shared contexts may have different DRM files. Import the producer's
    // storage after its own fence, never its file-local numeric handle.
    let fd = write.buffer.export().map_err(|e| classify(device, e))?;
    device.import(fd.as_fd()).map_err(|e| classify(device, e))
}

fn initialize(device: &Device, bytes: &Bytes, wanted: Range<usize>, dst: &Buffer) -> Result<()> {
    let shadow = bytes.data.get(wanted.clone()).ok_or(INVALID_OPERATION)?;
    dst.write(0, shadow).map_err(|e| classify(device, e))?;
    for w in &bytes.writes {
        if wanted.start >= w.target.end || w.target.start >= wanted.end {
            continue;
        }
        overlay(device, &wanted, dst, w)?;
    }
    Ok(())
}

// Apply just one retained write, in producer order. Drawing can own the
// source independently of its GL store. Dispatch keeps its existing path.
pub(super) fn overlay(
    device: &Device,
    wanted: &Range<usize>,
    dst: &Buffer,
    w: &Write,
) -> Result<()> {
    let src = source(device, w)?;
    pieces(wanted, &w.target, w.projection.as_ref(), |from, to, len| {
        // Each transfer takes an exclusive destination lease.
        let copy = BufferTransfer::Copy {
            buffer: &src,
            offset: from as u64,
        };
        let fence = device
            .transfer_buffer(copy, dst, to as u64, len as u64, &[])
            .map_err(|e| classify(device, e))?;
        fence.wait(TIMEOUT).map_err(|_| CONTEXT_LOST)
    })
}

// Preserve a bounded interval queue without ever forcing a command-producing
// write into the CPU shadow. At capacity, include the nearest pending range
// in the private snapshot. The shader's writable bound remains unchanged.
fn snapshot<'a>(
    target: &Range<usize>,
    writes: impl ExactSizeIterator<Item = &'a Range<usize>>,
) -> Range<usize> {
    if target.is_empty() || writes.len() < MAX_PENDING {
        return target.clone();
    }
    writes
        .map(|old| target.start.min(old.start) & !3..target.end.max(old.end))
        .min_by_key(Range::len)
        .unwrap_or_else(|| target.clone())
}

pub(super) fn existing<'a>(
    command: &Range<usize>,
    writes: impl DoubleEndedIterator<Item = (&'a Range<usize>, bool)> + ExactSizeIterator,
) -> Option<(usize, u64)> {
    let (n, (write, projected)) = writes
        .enumerate()
        .rev()
        .find(|(_, (w, _))| command.start < w.end && w.start < command.end)?;
    if projected || !covered(command, write) {
        return None;
    }
    let offset = command.start - write.start;
    offset.is_multiple_of(4).then_some((n, offset as u64))
}

fn input(device: &Device, bytes: &Bytes, command: Range<usize>) -> Result<(Buffer, u64)> {
    if bytes.mapping.is_some() || command.end > bytes.data.len() {
        return Err(INVALID_OPERATION);
    }
    if let Some((index, offset)) = existing(
        &command,
        bytes
            .writes
            .iter()
            .map(|w| (&w.target, w.projection.is_some())),
    ) {
        return Ok((source(device, &bytes.writes[index])?, offset));
    }
    let assembled = device
        .allocate(COMMAND as u32, MemoryKind::Data)
        .map_err(|e| classify(device, e))?;
    initialize(device, bytes, command, &assembled)?;
    Ok((assembled, 0))
}

pub(in crate::gl) fn dispatch_indirect(
    c: &mut Binding,
    slot: u32,
    kernel: &ScalarKernel,
    words: &[u32],
    local: [u32; 3],
    offset: isize,
) -> Result<()> {
    let (source, command) = arguments(c, offset)?;
    progress(c, false)?;
    let device = c.frames.device.as_ref().ok_or(INVALID_OPERATION)?;
    let buffers = &mut c.inputs.storage;
    let result = issue(
        device, buffers, &source, command, slot, kernel, words, local,
    );
    if result == Err(CONTEXT_LOST) {
        c.inputs.submission_failed = true;
        buffers.failed.store(true, Ordering::Release);
    }
    result
}

#[allow(
    clippy::too_many_arguments,
    reason = "Keep the captured executable and command independent of the mutable GL binding"
)]
fn issue(
    device: &Device,
    buffers: &mut Bindings,
    source: &Store,
    command: Range<usize>,
    slot: u32,
    kernel: &ScalarKernel,
    words: &[u32],
    local: [u32; 3],
) -> Result<()> {
    let indexed = kernel.indexed();
    output_bytes(indexed, local, [1; 3])?;
    if words.len() != usize::from(kernel.stats().input_words) {
        return Err(INVALID_OPERATION);
    }
    let binding = buffers
        .slots
        .get(slot as usize)
        .ok_or(INVALID_OPERATION)?
        .as_ref();
    let target_store = binding.map_or(source, |b| &b.store).clone();
    let span = binding.map(|b| b.span.clone());
    // Snapshot before taking the output lock. Both names may refer to the
    // same store, and named stores may be rebound or orphaned independently.
    let (args, arg_offset) = input(device, &lock(source), command)?;
    let mut bytes = lock(&target_store);
    if bytes.mapping.is_some() {
        return Err(INVALID_OPERATION);
    }
    if bytes
        .writes
        .iter()
        .any(|w| w.failed.load(Ordering::Acquire))
    {
        return Err(CONTEXT_LOST);
    }
    let bound = span.map_or(0..0, |b| writable(b, bytes.data.len(), local[0], indexed));
    let target = snapshot(&bound, bytes.writes.iter().map(|w| &w.target));
    let next = buffers.issued.checked_add(1).ok_or(OUT_OF_MEMORY)?;
    buffers.pending.try_reserve(1).map_err(|_| OUT_OF_MEMORY)?;
    if !target.is_empty() {
        bytes.writes.try_reserve(1).map_err(|_| OUT_OF_MEMORY)?;
    }
    // A one-byte dummy binding lets the helper accept only a legal no-op
    // when the application provided no space for even one complete group.
    // Never publish this allocation in the GL store.
    let len = target.len().max(1);
    let size = len.next_multiple_of(device.info().page_size as usize);
    let charge = match Charge::reserve(&bytes.gpu_budget, size) {
        Ok(c) => c,
        Err(_) => {
            buffers.poll(true)?;
            Charge::reserve(&bytes.gpu_budget, size)?
        }
    };
    let output = device
        .allocate(len as u32, MemoryKind::Data)
        .map_err(|e| classify(device, e))?;
    if !target.is_empty() {
        // The upper bound is known but the actual group count is not. A
        // short or empty dispatch must preserve the unmodified suffix.
        initialize(device, &bytes, target.clone(), &output)?;
    }
    let program = if indexed {
        RobustProgram::Indexed(kernel, words)
    } else {
        RobustProgram::Scalar(kernel, words)
    };
    let prior = bytes
        .writes
        .back()
        .filter(|w| w.buffer.file_id() == device.id())
        .map(|w| &w.fence);
    let fence = device
        .dispatch_indirect(
            program,
            local[0],
            &output,
            (bound.start - target.start) as u64,
            bound.len().max(1) as u64,
            false,
            &args,
            arg_offset,
            prior.as_slice(),
        )
        .map_err(|e| classify(device, e))?;
    let write = Arc::new(Write {
        projection: None,
        buffer: output,
        target,
        fence,
        failed: buffers.failed.clone(),
        _charge: Arc::new(charge),
    });
    if !write.target.is_empty() {
        bytes
            .writes
            .retain(|old| !covered(&old.target, &write.target));
        bytes.writes.push_back(write.clone());
    }
    buffers.pending.push_back(write);
    buffers.issued = next;
    Ok(())
}
