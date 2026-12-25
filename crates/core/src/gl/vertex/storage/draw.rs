//! Pin an indirect command and all its input windows at the GL call.
//! No command word, index or vertex produced by the GPU is mapped here.
use super::*;

mod upload;
pub(super) use upload::{freeze_command, freeze_command_chained};

#[cfg(test)]
mod tests;

#[derive(Clone, Debug)]
pub(in crate::gl::vertex) struct Frozen<T = Buffer> {
    pub buffer: T,
    pub offset: u64,
    pub bytes: u64,
    // A GL orphan may discard the producer's history before this draw.
    _charge: Arc<Charge>,
}

#[derive(Debug)]
pub(in crate::gl::vertex) struct DrawInputs<T = Buffer> {
    pub command: Frozen<T>,
    pub vertices: Frozen<T>,
    pub stride: u32,
    pub indices: Option<(Frozen<T>, u32)>,
}

struct Window<'a> {
    store: &'a Bytes,
    span: Range<usize>,
}

struct Plan<'a> {
    command: Window<'a>,
    vertices: Window<'a>,
    stride: u32,
    indices: Option<(Window<'a>, u32)>,
}

// Match feedback and copy's pointer ordering. Validate *all* participating
// bindings before the first allocation or GPU transfer. Aliases take one
// lock and cannot observe different versions of the same GL store.
fn capture<T>(
    c: &Binding,
    offset: usize,
    width: u32,
    finish: impl FnOnce(Plan<'_>) -> Result<T>,
) -> Result<T> {
    if c.client != Client::Es || c.legacy.in_begin() {
        return Err(INVALID_OPERATION);
    }
    if c.inputs.submission_failed || c.inputs.storage.failed.load(Ordering::Acquire) {
        return Err(CONTEXT_LOST);
    }
    if !offset.is_multiple_of(4) {
        return Err(INVALID_VALUE);
    }
    let size = match width {
        0 => 16,
        1 | 2 | 4 => 20,
        _ => return Err(INVALID_ENUM),
    };
    if width != 0
        && c.inputs
            .feedback
            .restart(c.client, width as usize)
            .is_some()
    {
        return Err(INVALID_OPERATION);
    }
    let command = c.inputs.storage.draw.as_ref().ok_or(INVALID_OPERATION)?;
    let input = c.inputs.vaos.indirect(width != 0)?;
    let mut stores = [command, input.vertices, input.indices.unwrap_or(command)];
    stores.sort_unstable_by_key(|s| Arc::as_ptr(s));
    let mut guards = Vec::new();
    guards
        .try_reserve_exact(stores.len())
        .map_err(|_| OUT_OF_MEMORY)?;
    for (i, &store) in stores.iter().enumerate() {
        if i > 0 && Arc::ptr_eq(store, stores[i - 1]) {
            continue;
        }
        let b = lock(store);
        if b.mapping.is_some() {
            return Err(INVALID_OPERATION);
        }
        if b.writes.iter().any(|w| w.failed.load(Ordering::Acquire)) {
            return Err(CONTEXT_LOST);
        }
        guards.push((store, b));
    }
    let bytes = |store: &Store| {
        guards
            .iter()
            .find(|(s, _)| Arc::ptr_eq(s, store))
            .map(|(_, b)| &**b)
            .ok_or(INVALID_OPERATION)
    };
    let args = bytes(command)?;
    let end = offset
        .checked_add(size)
        .filter(|&n| n <= args.data.len())
        .ok_or(INVALID_OPERATION)?;
    let vertices = bytes(input.vertices)?;
    let len = vertices.data.len();
    let indices = if let Some(store) = input.indices {
        let b = bytes(store)?;
        Some((
            Window {
                store: b,
                span: 0..b.data.len(),
            },
            width,
        ))
    } else {
        None
    };
    finish(Plan {
        command: Window {
            store: args,
            span: offset..end,
        },
        vertices: Window {
            store: vertices,
            span: input.offset.min(len)..len,
        },
        stride: input.stride,
        indices,
    })
}

impl<T: Clone> Frozen<T> {
    fn empty(&self) -> Self {
        // An empty input has no addressable bytes. Reuse a pinned BO
        // without allocating a dummy store or widening the logical range.
        Self {
            buffer: self.buffer.clone(),
            offset: 0,
            bytes: 0,
            _charge: self._charge.clone(),
        }
    }
    fn subview(&self, owner: &Window<'_>, wanted: &Window<'_>) -> Option<Self> {
        if !std::ptr::eq(owner.store, wanted.store) || !covered(&wanted.span, &owner.span) {
            return None;
        }
        let offset = self
            .offset
            .checked_add((wanted.span.start - owner.span.start) as u64)?;
        offset.is_multiple_of(4).then(|| Self {
            buffer: self.buffer.clone(),
            offset,
            bytes: wanted.span.len() as u64,
            _charge: self._charge.clone(),
        })
    }
}

impl Plan<'_> {
    fn freeze<T: Clone>(
        &self,
        mut prepare: impl FnMut(&Window<'_>) -> Result<Frozen<T>>,
    ) -> Result<DrawInputs<T>> {
        // The EBO covers its entire store and the VBO covers a suffix.
        // Reuse either when it already contains the requested window.
        let index = self
            .indices
            .as_ref()
            .filter(|(w, _)| !w.span.is_empty())
            .map(|(w, _)| prepare(w))
            .transpose()?;
        let from_index = |w: &Window<'_>| index.as_ref()?.subview(&self.indices.as_ref()?.0, w);
        let vertex = if self.vertices.span.is_empty() {
            None
        } else {
            Some(match from_index(&self.vertices) {
                Some(v) => v,
                None => prepare(&self.vertices)?,
            })
        };
        let command = match from_index(&self.command)
            .or_else(|| vertex.as_ref()?.subview(&self.vertices, &self.command))
        {
            Some(v) => v,
            None => prepare(&self.command)?,
        };
        let vertices = vertex.unwrap_or_else(|| command.empty());
        let indices = self
            .indices
            .as_ref()
            .map(|(_, w)| (index.unwrap_or_else(|| command.empty()), *w));
        Ok(DrawInputs {
            command,
            vertices,
            stride: self.stride,
            indices,
        })
    }
}

pub(in crate::gl::vertex) fn draw_inputs(
    c: &mut Binding,
    offset: usize,
    width: u32,
) -> Result<DrawInputs> {
    progress(c, false)?;
    let result = upload::freeze(c, offset, width);
    if matches!(result, Err(CONTEXT_LOST)) {
        c.inputs.storage.failed.store(true, Ordering::Release);
        c.inputs.submission_failed = true;
    }
    result
}

#[cfg(test)]
pub(in crate::gl::vertex) fn inspect_draw(
    c: &Binding,
    offset: usize,
    width: u32,
) -> Result<DrawInputs<usize>> {
    capture(c, offset, width, |plan| {
        let describe = |w: &Window<'_>| -> Result<Frozen<usize>> {
            Ok(Frozen {
                buffer: std::ptr::from_ref(w.store).addr(),
                offset: w.span.start as u64,
                bytes: w.span.len() as u64,
                _charge: Arc::new(Charge::reserve(&w.store.gpu_budget, 0)?),
            })
        };
        let indices = if let Some((w, width)) = plan.indices.as_ref() {
            Some((describe(w)?, *width))
        } else {
            None
        };
        Ok(DrawInputs {
            command: describe(&plan.command)?,
            vertices: describe(&plan.vertices)?,
            stride: plan.stride,
            indices,
        })
    })
}
