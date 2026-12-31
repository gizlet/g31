//! One shared uint counter and optional per-invocation old values.
//! Materialize the preceding version by GPU copies, including when the
//! input command lives in another interval of the very same GL store.
use super::*;
use crate::gl::compute::Dispatch;
use g31_linux::{AtomicProgram, Dispatch1D};

#[cfg(test)]
mod tests;

// Both kinds may return one old word per invocation. An image word
// lives in another allocation. Its stream has no leading counter.
#[derive(Clone, Copy)]
pub(super) enum Operand<'a> {
    Counter(AtomicProgram),
    Vector(&'a g31_linux::VectorKernel, &'a [u32]),
    Image {
        program: g31_linux::ImageWord,
        image: Option<g31_linux::ImageStoreSource<'a>>,
        xy: [i32; 2],
    },
}
impl<'a> From<AtomicProgram> for Operand<'a> {
    fn from(program: AtomicProgram) -> Self {
        Self::Counter(program)
    }
}
impl Operand<'_> {
    fn needs_buffer(self) -> bool {
        match self {
            Self::Counter(_) | Self::Vector(..) => true,
            Self::Image { program, .. } => program.return_values(),
        }
    }
    fn submit(
        self,
        device: &Device,
        launch: Launch,
        args: Option<&frozen::Frozen>,
        out: Option<(&Buffer, u64, u64)>,
        deps: &[&Fence],
    ) -> Result<(Fence, Option<g31_linux::IndirectImageResult>)> {
        match (self, launch, args) {
            (Self::Vector(kernel, words), Launch::Vector(grid), None) => device
                .dispatch_vector(
                    kernel,
                    grid,
                    words,
                    out.ok_or(INVALID_OPERATION)?,
                    None,
                    deps,
                )
                .map(|f| (f, None)),
            (Self::Counter(p), Launch::Direct(grid), None) => {
                let (buffer, off, len) = out.ok_or(INVALID_OPERATION)?;
                device
                    .dispatch_atomic(p, grid, buffer, off, len, deps)
                    .map(|f| (f, None))
            }
            (Self::Counter(p), Launch::Indirect(width), Some(cmd)) => {
                let (buffer, off, len) = out.ok_or(INVALID_OPERATION)?;
                device
                    .dispatch_atomic_indirect(
                        p,
                        width,
                        buffer,
                        off,
                        len,
                        &cmd.buffer,
                        cmd.offset,
                        deps,
                    )
                    .map(|f| (f, None))
            }
            (Self::Image { program, image, xy }, Launch::Direct(grid), None) => device
                .dispatch_image_word(program, grid, image, xy, out, deps)
                .map(|f| (f, None)),
            (Self::Image { program, image, xy }, Launch::Indirect(width), Some(cmd)) => device
                .dispatch_image_word_indirect(
                    program,
                    width,
                    image,
                    xy,
                    out.filter(|o| o.2 != 0),
                    &cmd.buffer,
                    cmd.offset,
                    deps,
                )
                .map(|(f, r)| (f, Some(r))),
            _ => return Err(INVALID_OPERATION),
        }
        .map_err(|e| classify(device, e))
    }
}

#[derive(Clone, Copy)]
enum Launch {
    Direct(Dispatch1D),
    Vector(g31_linux::ImageStoreGrid),
    Indirect(u32),
}

#[derive(Debug, PartialEq, Eq)]
struct Layout {
    // Only bound is accessible to the new program. The private output
    // can also subsume an older interval at the history limit.
    bound: Range<usize>,
    target: Range<usize>,
    seed: Range<usize>,
}

impl Launch {
    fn range(
        self,
        program: Operand<'_>,
        span: &Range<usize>,
        capacity: usize,
    ) -> Result<Range<usize>> {
        let start = span.start;
        let n = span.end.min(capacity).saturating_sub(start);
        if n < 4 {
            // No user bytes may be referenced. The hardware helper can
            // still retire a legal NULL without reading the command here.
            return match self {
                Self::Indirect(_) => Ok(0..0),
                Self::Direct(_) | Self::Vector(_) => Err(INVALID_OPERATION),
            };
        }
        let program = match program {
            Operand::Vector(kernel, _) => {
                let Self::Vector(grid) = self else {
                    return Err(INVALID_OPERATION);
                };
                let len =
                    usize::try_from(kernel.storage_bytes(grid).map_err(|_| INVALID_OPERATION)?)
                        .map_err(|_| OUT_OF_MEMORY)?;
                return if len <= n {
                    Ok(start..start + len)
                } else {
                    Err(INVALID_OPERATION)
                };
            }
            Operand::Image { program, .. } => {
                let len = match self {
                    Self::Vector(_) => return Err(INVALID_OPERATION),
                    Self::Direct(grid) => {
                        usize::try_from(program.output_bytes(grid)).map_err(|_| OUT_OF_MEMORY)?
                    }
                    Self::Indirect(width) => {
                        let stride = 4 * width as usize;
                        stride * (n / stride).min(COUNTS[0] as usize)
                    }
                };
                return if len > n {
                    Err(INVALID_OPERATION)
                } else {
                    Ok(start..start + len)
                };
            }
            Operand::Counter(p) => p,
        };
        let len = match self {
            Self::Vector(_) => return Err(INVALID_OPERATION),
            Self::Direct(grid) => {
                usize::try_from(program.output_bytes(grid)).map_err(|_| OUT_OF_MEMORY)?
            }
            Self::Indirect(local) if program.return_values => {
                // Leave the complete prefix of legal whole workgroups.
                // The helper faults on a larger count instead of dropping
                // any atomic side effects. A zero grid still fits.
                let stride = 4 * local as usize;
                4 + stride * ((n - 4) / stride).min(COUNTS[0] as usize)
            }
            Self::Indirect(_) => 4,
        };
        if len > n {
            return Err(INVALID_OPERATION);
        }
        Ok(start..start + len)
    }

    fn layout(self, program: Operand<'_>, span: &Range<usize>, bytes: &Bytes) -> Result<Layout> {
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
        let bound = self.range(program, span, bytes.data.len())?;
        let mut layout = self.windows(bound, bytes.writes.iter().map(|w| &w.target));
        let overwrite = match (self, program) {
            (Self::Direct(_), Operand::Image { .. }) => true,
            (Self::Vector(grid), Operand::Vector(kernel, _)) => kernel.overwrites_storage(grid),
            _ => false,
        };
        if overwrite && layout.bound == layout.target {
            // Only discard the previous contents when every byte of this
            // exact snapshot is unconditionally replaced on the GPU.
            layout.seed = layout.bound.start..layout.bound.start;
        }
        Ok(layout)
    }
    fn windows<'a>(
        self,
        bound: Range<usize>,
        history: impl ExactSizeIterator<Item = &'a Range<usize>>,
    ) -> Layout {
        let target = indirect::snapshot(&bound, history);
        let seed = if matches!(self, Self::Direct(_)) && target == bound {
            // Direct launches replace every old-value slot. The first
            // word alone is both a read and a write.
            bound.start..bound.start + 4
        } else {
            target.clone()
        };
        Layout {
            bound,
            target,
            seed,
        }
    }
}

fn intersects(a: &Range<usize>, b: &Range<usize>) -> bool {
    !a.is_empty() && !b.is_empty() && a.start < b.end && b.start < a.end
}

// Upload only holes left by the preceding GPU writes. These ranges can
// overlap, be out of order or represent strided transform feedback.
// The history is bounded, so no auxiliary sort or full host copy is needed.
fn holes<'a>(
    span: &Range<usize>,
    writes: impl Iterator<Item = &'a Range<usize>> + Clone,
    mut copy: impl FnMut(Range<usize>) -> Result<()>,
) -> Result<()> {
    let mut at = span.start;
    while at < span.end {
        let mut next = span.end;
        let mut skip = at;
        for range in writes.clone() {
            if range.is_empty() || range.end <= at {
                continue;
            }
            if range.start <= at {
                skip = skip.max(range.end);
            } else {
                next = next.min(range.start);
            }
        }
        if skip > at {
            at = skip;
        } else {
            copy(at..next)?;
            at = next;
        }
    }
    Ok(())
}

// A later writer must cover every byte the earlier one contributes
// to this seed. Always observe producer completion, including failures.
// Keep the entire history pinned for revalidation and CPU gap filling.
fn overlays<T>(
    seed: &Range<usize>,
    writes: &[T],
    prune: bool,
    range: impl Fn(&T) -> &Range<usize>,
    mut wait: impl FnMut(&T) -> Result<()>,
    mut copy: impl FnMut(&T) -> Result<()>,
) -> Result<()> {
    for (i, w) in writes.iter().enumerate() {
        if prune && i + 1 < writes.len() {
            let target = range(w);
            let part = target.start.max(seed.start)..target.end.min(seed.end);
            if writes[i + 1..]
                .iter()
                .any(|next| covered(&part, range(next)))
            {
                wait(w)?;
                continue;
            }
        }
        copy(w)?;
    }
    Ok(())
}

fn same_writes<'a, T: 'a>(pinned: &[Arc<T>], now: impl Iterator<Item = &'a Arc<T>>) -> bool {
    pinned.iter().map(Arc::as_ptr).eq(now.map(Arc::as_ptr))
}

struct Snapshot {
    layout: Layout,
    writes: Vec<Arc<Write>>,
    charge: Arc<Charge>,
}
impl Snapshot {
    fn pin(layout: Layout, b: &Bytes, page: usize) -> Result<Self> {
        let n = layout
            .target
            .len()
            .max(4)
            .checked_next_multiple_of(page)
            .ok_or(OUT_OF_MEMORY)?;
        let charge = Arc::new(Charge::reserve(&b.gpu_budget, n)?);
        let mut writes = Vec::new();
        for w in &b.writes {
            if intersects(&layout.seed, &w.target) {
                writes.try_reserve(1).map_err(|_| OUT_OF_MEMORY)?;
                writes.push(w.clone());
            }
        }
        Ok(Self {
            layout,
            writes,
            charge,
        })
    }
    fn current(&self, b: &Bytes, layout: &Layout) -> bool {
        self.layout == *layout
            && same_writes(
                &self.writes,
                b.writes
                    .iter()
                    .filter(|w| intersects(&layout.seed, &w.target)),
            )
    }
}

pub(in crate::gl) fn dispatch_atomic(
    c: &mut Binding,
    slot: u32,
    program: AtomicProgram,
    local: u32,
    request: Dispatch,
) -> Result<()> {
    let result = issue(c, slot, Operand::Counter(program), local, request).map(|_| ());
    if result == Err(CONTEXT_LOST) {
        c.inputs.storage.failed.store(true, Ordering::Release);
        super::super::lose(c);
    }
    result
}

pub(super) fn issue(
    c: &mut Binding,
    slot: u32,
    program: Operand<'_>,
    local: u32,
    request: Dispatch,
) -> Result<(Fence, Option<image::Indirect>)> {
    let (launch, command) = match (program, request) {
        (Operand::Vector(kernel, _), Dispatch::Direct([x, y, 1])) => (
            Launch::Vector(
                g31_linux::ImageStoreGrid::new([x, y], kernel.local())
                    .map_err(|_| INVALID_OPERATION)?,
            ),
            None,
        ),
        (Operand::Vector(..), _) => return Err(INVALID_OPERATION),
        (_, Dispatch::Direct([x, 1, 1])) => (
            Launch::Direct(Dispatch1D::new(x, local).map_err(|_| INVALID_OPERATION)?),
            None,
        ),
        (_, Dispatch::Indirect(offset)) if (1..=LOCAL[0]).contains(&local) => {
            (Launch::Indirect(local), Some(arguments(c, offset)?))
        }
        _ => return Err(INVALID_OPERATION),
    };
    if matches!(program, Operand::Counter(_) | Operand::Vector(..)) {
        progress(c, false)?;
    }
    let device = c.frames.device.as_ref().ok_or(INVALID_OPERATION)?;
    let buffers = &mut c.inputs.storage;
    if !program.needs_buffer()
        || (matches!(program, Operand::Image { .. })
            && buffers
                .slots
                .get(slot as usize)
                .ok_or(INVALID_OPERATION)?
                .is_none())
    {
        let args = command
            .map(|(s, r)| frozen::freeze_command(device, &s, r))
            .transpose()?;
        let (fence, outcome) = program.submit(device, launch, args.as_ref(), None, &[])?;
        return Ok((fence, image::completion(args, outcome)));
    }
    let (store, span) = match buffers.slots.get(slot as usize).ok_or(INVALID_OPERATION)? {
        Some(b) => (b.store.clone(), b.span.clone().unwrap_or(0..usize::MAX)),
        None => {
            // Use only the share group's budget, never the command bytes
            // themselves, as backing for an empty output.
            let (source, _) = command.as_ref().ok_or(INVALID_OPERATION)?;
            (source.clone(), 0..0)
        }
    };
    let next = buffers.issued.checked_add(1).ok_or(OUT_OF_MEMORY)?;
    buffers.pending.try_reserve(1).map_err(|_| OUT_OF_MEMORY)?;
    let args = command
        .map(|(s, r)| frozen::freeze_command(device, &s, r))
        .transpose()?;
    // A full overwrite need not allocate a new SSBO when the last private
    // generation is idle. Keep the store locked through submission so a
    // peer cannot capture the old data after the exclusivity check.
    if let (Launch::Vector(grid), Operand::Vector(kernel, words)) = (launch, program)
        && kernel.overwrites_storage(grid)
    {
        let mut b = lock(&store);
        let layout = launch.layout(program, &span, &b)?;
        if layout.seed.is_empty()
            && let Some(last) = b.writes.back_mut()
            && let Some(w) = Arc::get_mut(last)
            && w.target == layout.bound
            && w.projection.is_none()
            && Arc::ptr_eq(&w.failed, &buffers.failed)
            && Arc::strong_count(&w._charge) == 1
            && w.buffer
                .reusable_vector_output(device, layout.bound.len() as u32, &w.fence)
        {
            let fence = device
                .dispatch_vector(
                    kernel,
                    grid,
                    words,
                    (&w.buffer, 0, layout.bound.len() as u64),
                    None,
                    &[],
                )
                .map_err(|e| classify(device, e))?;
            w.fence = fence.clone();
            buffers.track(last.clone(), None);
            buffers.issued = next;
            return Ok((fence, None));
        }
        // At most one spare per store. Drop it on a span change, a failed
        // producer or a lost device rather than keeping its memory.
        if b.vector_spare.as_ref().is_some_and(|w| {
            w.target != layout.bound || w.failed.load(Ordering::Acquire) || device.is_lost()
        }) {
            b.vector_spare = None;
        }
        // The newest output can still be read by a GPU consumer (a
        // dispatch chained on it). Ping-pong to the superseded one whose
        // readers have all retired; the same exclusivity checks apply.
        if layout.seed.is_empty()
            && let Some(spare) = b.vector_spare.as_mut()
            && let Some(w) = Arc::get_mut(spare)
            && w.target == layout.bound
            && w.projection.is_none()
            && Arc::ptr_eq(&w.failed, &buffers.failed)
            && Arc::strong_count(&w._charge) == 1
            && w.buffer
                .reusable_vector_output(device, layout.bound.len() as u32, &w.fence)
        {
            let fence = device
                .dispatch_vector(
                    kernel,
                    grid,
                    words,
                    (&w.buffer, 0, layout.bound.len() as u64),
                    None,
                    &[],
                )
                .map_err(|e| classify(device, e))?;
            w.fence = fence.clone();
            let write = b.vector_spare.take().ok_or(INVALID_OPERATION)?;
            supersede(&mut b, write.clone());
            buffers.track(write, None);
            buffers.issued = next;
            return Ok((fence, None));
        }
    }
    let page = device.info().page_size as usize;
    let start = Instant::now();
    let mut drained = false;
    loop {
        let pending = {
            let b = lock(&store);
            Snapshot::pin(launch.layout(program, &span, &b)?, &b, page)
        };
        let prepared = match pending {
            Err(OUT_OF_MEMORY) if !drained => {
                drained = true;
                buffers.poll(true)?;
                continue;
            }
            other => other?,
        };
        let layout = &prepared.layout;
        let output = device
            .allocate(layout.target.len().max(4) as u32, MemoryKind::Data)
            .map_err(|e| classify(device, e))?;
        // No GL buffer lock crosses an import or a wait. A previous writer
        // can belong to a shared context with a different DRM file.
        overlays(
            &layout.seed,
            &prepared.writes,
            c.prune_atomic_copies,
            |w| &w.target,
            |w| w.wait(TIMEOUT.saturating_sub(start.elapsed())),
            |w| indirect::overlay(device, &layout.seed, &output, w, start),
        )?;
        let mut b = lock(&store);
        let current = launch.layout(program, &span, &b)?;
        if !prepared.current(&b, &current) {
            // A peer changed the history while we waited. Never submit a
            // stale counter, and never replay an already submitted atomic.
            if start.elapsed() >= TIMEOUT {
                return Err(OUT_OF_MEMORY);
            }
            continue;
        }
        if !layout.target.is_empty() {
            b.writes.try_reserve(1).map_err(|_| OUT_OF_MEMORY)?;
        }
        holes(
            &layout.seed,
            prepared.writes.iter().map(|w| &w.target),
            |gap| {
                let offset = gap.start - layout.target.start;
                output
                    .write(offset as u64, &b.data[gap])
                    .map_err(|e| classify(device, e))
            },
        )?;
        let prior = b
            .writes
            .back()
            .filter(|w| w.buffer.file_id() == device.id())
            .map(|w| &w.fence);
        let offset = (layout.bound.start - layout.target.start) as u64;
        let len = layout.bound.len() as u64;
        let (fence, outcome) = program.submit(
            device,
            launch,
            args.as_ref(),
            Some((&output, offset, len)),
            prior.as_slice(),
        )?;
        let write = Arc::new(Write {
            projection: None,
            buffer: output,
            target: prepared.layout.target,
            fence: fence.clone(),
            failed: buffers.failed.clone(),
            _charge: prepared.charge,
            heir: None,
            known: Mutex::default(),
        });
        if !write.target.is_empty() {
            supersede(&mut b, write.clone());
        }
        let indirect = if matches!(program, Operand::Image { .. }) {
            buffers.track(write, None);
            image::completion(args, outcome)
        } else {
            buffers.track(write, args);
            None
        };
        buffers.issued = next;
        return Ok((fence, indirect));
    }
}

// Append `write`, dropping every older write it fully covers. Keep the
// newest dropped private write of the same span as the store's spare.
fn supersede(b: &mut Bytes, write: Arc<Write>) {
    if let Some(old) = supersede_in(
        &mut b.writes,
        write,
        |w| &w.target,
        |w| w.projection.is_none(),
    ) {
        b.vector_spare = Some(old);
    }
}

fn supersede_in<T>(
    writes: &mut VecDeque<Arc<T>>,
    write: Arc<T>,
    target: impl Fn(&T) -> &Range<usize>,
    eligible: impl Fn(&T) -> bool,
) -> Option<Arc<T>> {
    let mut newest = None;
    writes.retain(|old| {
        if covered(target(old), target(&write)) {
            newest = Some(old.clone());
            false
        } else {
            true
        }
    });
    let spare = newest
        .filter(|old| eligible(old) && target(old) == target(&write) && !Arc::ptr_eq(old, &write));
    writes.push_back(write);
    spare
}
