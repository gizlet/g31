//! One shared uint counter and optional per-invocation old values.
//! Materialize the preceding version by GPU copies, including when the
//! input command lives in another interval of the very same GL store.
use super::*;
use crate::gl::compute::Dispatch;
use g31_linux::{AtomicProgram, Dispatch1D};

#[cfg(test)]
mod tests;

#[derive(Clone, Copy)]
enum Launch {
    Direct(Dispatch1D),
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
        program: AtomicProgram,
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
                Self::Direct(_) => Err(INVALID_OPERATION),
            };
        }
        let len = match self {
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

    fn layout(self, program: AtomicProgram, span: &Range<usize>, bytes: &Bytes) -> Result<Layout> {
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
        Ok(self.windows(bound, bytes.writes.iter().map(|w| &w.target)))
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
    let result = issue(c, slot, program, local, request);
    if result == Err(CONTEXT_LOST) {
        c.inputs.storage.failed.store(true, Ordering::Release);
        c.inputs.submission_failed = true;
    }
    result
}

fn issue(
    c: &mut Binding,
    slot: u32,
    program: AtomicProgram,
    local: u32,
    request: Dispatch,
) -> Result<()> {
    let (launch, command) = match request {
        Dispatch::Direct([x, 1, 1]) => (
            Launch::Direct(Dispatch1D::new(x, local).map_err(|_| INVALID_OPERATION)?),
            None,
        ),
        Dispatch::Indirect(offset) if (1..=LOCAL[0]).contains(&local) => {
            (Launch::Indirect(local), Some(arguments(c, offset)?))
        }
        _ => return Err(INVALID_OPERATION),
    };
    progress(c, false)?;
    let device = c.frames.device.as_ref().ok_or(INVALID_OPERATION)?;
    let buffers = &mut c.inputs.storage;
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
        .map(|(s, r)| draw::freeze_command(device, &s, r))
        .transpose()?;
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
        for w in &prepared.writes {
            indirect::overlay(device, &layout.seed, &output, w, start)?;
        }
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
        let fence = match (launch, &args) {
            (Launch::Direct(grid), None) => {
                device.dispatch_atomic(program, grid, &output, offset, len, prior.as_slice())
            }
            (Launch::Indirect(width), Some(command)) => device.dispatch_atomic_indirect(
                program,
                width,
                &output,
                offset,
                len,
                &command.buffer,
                command.offset,
                prior.as_slice(),
            ),
            _ => return Err(INVALID_OPERATION),
        }
        .map_err(|e| classify(device, e))?;
        let write = Arc::new(Write {
            projection: None,
            buffer: output,
            target: prepared.layout.target,
            fence,
            failed: buffers.failed.clone(),
            _charge: prepared.charge,
        });
        if !write.target.is_empty() {
            b.writes.retain(|old| !covered(&old.target, &write.target));
            b.writes.push_back(write.clone());
        }
        buffers.track(write, args);
        buffers.issued = next;
        return Ok(());
    }
}
