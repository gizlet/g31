//! A packed GS buffer stays GPU-resident for rendering and feedback.
//! Materialize requested fields in the GL store only on a CPU access,
//! at the same sync point as a normal transform-feedback Write.
use super::super::geometry::{Batch, PipelineKind};
use super::*;
use g31_compiler::graphics::FeedbackProgram;
use g31_linux::GeometryOutput;

const STRIDE: usize = g31_compiler::geometry::VERTEX as usize;
struct Field {
    src: Range<usize>,
    offset: usize,
}
pub(super) struct Projection {
    stride: usize,
    fields: Vec<Field>,
}
impl Projection {
    /// Translate a packed GL byte to its physical geometry stream and
    /// return the number of adjacent bytes that belong to the same field.
    pub(super) fn segment(&self, byte: usize) -> Option<(usize, usize)> {
        let at = byte % self.stride;
        let field = self
            .fields
            .iter()
            .find(|f| at >= f.offset && at - f.offset < f.src.len())?;
        let skip = at - field.offset;
        let start = (byte / self.stride)
            .checked_mul(STRIDE)?
            .checked_add(field.src.start + skip)?;
        Some((start, field.src.len() - skip))
    }

    fn new(layout: &FeedbackProgram, slot: usize, varying: &str) -> Result<Self> {
        let stride = layout.strides()[slot] as usize;
        let mut fields = Vec::new();
        let mut written = 0;
        for v in layout
            .outputs()
            .iter()
            .filter(|v| v.buffer as usize == slot)
        {
            let src = match v.name.as_str() {
                "gl_Position" => 0..16,
                "gl_PointSize" => 32..36,
                name if name == varying => 16..32,
                _ => return Err(INVALID_OPERATION),
            };
            if v.components as usize * 4 != src.len() || v.offset as usize != written {
                return Err(INVALID_OPERATION);
            }
            fields.push(Field {
                src,
                offset: written,
            });
            written += v.components as usize * 4;
        }
        if stride == 0 || written != stride {
            return Err(INVALID_OPERATION);
        }
        Ok(Self { stride, fields })
    }
    fn copy(&self, raw: &[u8], dst: &mut [u8]) {
        for (vertex, row) in raw
            .as_chunks::<STRIDE>()
            .0
            .iter()
            .zip(dst.chunks_exact_mut(self.stride))
        {
            for f in &self.fields {
                row[f.offset..f.offset + f.src.len()].copy_from_slice(&vertex[f.src.clone()]);
            }
        }
    }
    pub(super) fn read(&self, buffer: &Buffer, dst: &mut [u8]) -> std::io::Result<()> {
        const CHUNK: usize = 256;
        let mut scratch = [0; CHUNK * STRIDE];
        for (i, part) in dst.chunks_mut(CHUNK * self.stride).enumerate() {
            let raw = &mut scratch[..part.len() / self.stride * STRIDE];
            buffer.read_ended((i * CHUNK * STRIDE) as u64, raw)?;
            self.copy(raw, part);
        }
        Ok(())
    }
}

fn reserve_output(
    slot: &mut Option<Arc<Charge>>,
    budget: &Arc<AtomicUsize>,
    bytes: usize,
) -> Result<Arc<Charge>> {
    if let Some(shared) = slot {
        if !Arc::ptr_eq(budget, &shared.budget) || shared.bytes != bytes {
            return Err(INVALID_OPERATION);
        }
        return Ok(shared.clone());
    }
    let charge = Arc::new(Charge::reserve(budget, bytes)?);
    *slot = Some(charge.clone());
    Ok(charge)
}
struct Destination {
    store: Store,
    span: Range<usize>,
    projection: Option<Projection>,
}

fn counts(command: &[u8; 32], cap: usize, width: usize, invocations: usize) -> Result<usize> {
    let [
        vertices,
        instances,
        first,
        reserved,
        _,
        complete,
        list,
        calls,
    ] = command
        .as_chunks::<4>()
        .0
        .first_chunk::<8>()
        .unwrap()
        .map(u32::from_le_bytes);
    let produced = complete as usize;
    if produced > cap
        || list != vertices
        || produced * width != vertices as usize
        || instances != 1
        || first != 0
        || reserved != 0
        || calls as usize != invocations
    {
        return Err(CONTEXT_LOST);
    }
    Ok(produced)
}

fn destinations(
    storage: &Bindings,
    capture: &feedback::Capture,
    state: &Recorded,
    atomic: bool,
) -> Result<Vec<Destination>> {
    let mut targets = Vec::new();
    let feedback_count = capture.targets.len();
    if feedback_count > 0 {
        let layout = state.program.feedback().ok_or(INVALID_OPERATION)?;
        for (slot, t) in capture.targets.iter().enumerate() {
            targets.push(Destination {
                store: t.store.clone(),
                span: t.range.clone(),
                projection: Some(Projection::new(
                    layout,
                    slot,
                    state.program.varying().ok_or(INVALID_OPERATION)?,
                )?),
            });
        }
    }
    if atomic {
        let binding = storage.slots[0].as_ref().ok_or(INVALID_OPERATION)?;
        let span = binding.output(lock(&binding.store).data.len(), 4)?;
        targets.push(Destination {
            store: binding.store.clone(),
            span,
            projection: None,
        });
    }
    for (i, t) in targets.iter().enumerate() {
        if t.span.is_empty()
            || targets[..i].iter().any(|prev| {
                Arc::ptr_eq(&prev.store, &t.store)
                    && prev.span.start < t.span.end
                    && t.span.start < prev.span.end
            })
        {
            return Err(INVALID_OPERATION);
        }
    }

    Ok(targets)
}

/// A collision can be in the last batch even when the first batch fits.
/// Validate the entire potential append range before any user work.
pub(in crate::gl::vertex) fn preflight_geometry(
    storage: &Bindings,
    capture: &feedback::Capture,
    state: &Recorded,
    atomic: bool,
) -> Result<()> {
    for target in destinations(storage, capture, state, atomic)? {
        let bytes = lock(&target.store);
        if bytes.mapping.is_some() || target.span.end > bytes.data.len() {
            return Err(INVALID_OPERATION);
        }
        if bytes
            .writes
            .iter()
            .any(|w| w.failed.load(Ordering::Acquire))
        {
            return Err(CONTEXT_LOST);
        }
    }
    Ok(())
}

pub(in crate::gl::vertex) struct GeometryJob<'a> {
    pub batch: &'a Batch<'a>,
    pub inputs: &'a [&'a Fence],
    pub shader: &'a Geometry,
    pub state: &'a Recorded,
    pub vertices: &'a [g31_linux::Vertex],
    pub per_instance: u32,
    pub capture: feedback::Capture,
    pub query: bool,
}

/// All slots, ranges and host reservations must be valid before submitting
/// a shader with side effects. No application store aliases a private BO.
pub(in crate::gl::vertex) fn publish_geometry(
    storage: &mut Bindings,
    device: &Device,
    job: GeometryJob<'_>,
) -> Result<(GeometryOutput, usize, usize)> {
    let GeometryJob {
        batch,
        inputs,
        shader,
        state,
        vertices,
        per_instance,
        capture,
        query,
    } = job;
    let width = shader.output_vertices() as usize;
    let capacity = capture.generated;
    let feedback_count = capture.targets.len();
    let targets = destinations(storage, &capture, state, batch.counter)?;
    if storage.failed.load(Ordering::Acquire) || device.is_lost() {
        return Err(CONTEXT_LOST);
    }
    storage.poll(storage.pending.len() + targets.len() > MAX_PENDING)?;
    storage
        .generated
        .try_reserve(1)
        .map_err(|_| OUT_OF_MEMORY)?;
    let mut stores = targets.iter().map(|t| t.store.clone()).collect::<Vec<_>>();
    stores.sort_unstable_by_key(Arc::as_ptr);
    stores.dedup_by(|a, b| Arc::ptr_eq(a, b));
    let mut locked = Vec::new();
    for store in &stores {
        let mut b = lock(store);
        if b.mapping.is_some() {
            return Err(INVALID_OPERATION);
        }
        if b.writes.len() + targets.len() > MAX_PENDING
            || b.writes
                .back()
                .is_some_and(|w| w.buffer.file_id() != device.id())
        {
            let n = b.data.len();
            b.sync_range(0..n)?;
        }
        if b.writes.iter().any(|w| w.failed.load(Ordering::Acquire)) {
            return Err(CONTEXT_LOST);
        }
        b.writes
            .try_reserve(targets.len())
            .map_err(|_| OUT_OF_MEMORY)?;
        locked.push(b);
    }
    storage
        .pending
        .try_reserve(targets.len())
        .map_err(|_| OUT_OF_MEMORY)?;
    storage
        .issued
        .checked_add(targets.len() as u64)
        .ok_or(OUT_OF_MEMORY)?;
    let which = |t: &Destination| {
        stores
            .iter()
            .position(|s| Arc::ptr_eq(s, &t.store))
            .unwrap()
    };
    let mut charges = Vec::new();
    let mut vertex_charge: Option<Arc<Charge>> = None;
    let mut initial = 0;
    let page = device.info().page_size as usize;
    let vertex_size = batch.vertex_bytes;
    for t in &targets {
        let b = &mut locked[which(t)];
        if t.span.end > b.data.len() {
            return Err(INVALID_OPERATION);
        }
        let size = if t.projection.is_none() {
            b.sync_range(t.span.clone())?;
            initial = u32::from_le_bytes(
                b.data[t.span.clone()]
                    .try_into()
                    .map_err(|_| INVALID_OPERATION)?,
            );
            4
        } else {
            vertex_size
        };
        // All XFB slots project the same dense VBO. Charge it once even
        // for separate stores and keep the reservation until the last
        // alias retires. The atomic counter owns its own allocation.
        let rounded = size.next_multiple_of(page);
        charges.push(if t.projection.is_some() {
            reserve_output(&mut vertex_charge, &b.gpu_budget, rounded)?
        } else {
            Arc::new(Charge::reserve(&b.gpu_budget, rounded)?)
        });
    }
    let args = state
        .values
        .get(..shader.vertex.uniform_words())
        .ok_or(INVALID_OPERATION)?;
    let output = match &batch.kind {
        PipelineKind::GS(p) => device.expand_geometry_with_counter(
            &shader.vertex,
            args,
            vertices,
            p,
            batch.first,
            per_instance,
            inputs,
            initial,
        ),
        PipelineKind::Patch(p) => device.expand_tessellation(
            &shader.vertex,
            args,
            vertices,
            p,
            batch.first,
            per_instance,
            inputs,
            initial,
        ),
    }
    .map_err(|e| classify(device, e))?;
    storage.generated.push_back(output.indirect_fence().clone());
    // Only an application counter or an append cursor needs this summary.
    // Raster submission never uses the number read here to pick a draw.
    let generated = if query || feedback_count != 0 {
        output.wait(TIMEOUT).map_err(|_| CONTEXT_LOST)?;
        let mut data = [0; 32];
        output
            .indirect()
            .read(0, &mut data)
            .map_err(|_| CONTEXT_LOST)?;
        counts(&data, capacity, width, batch.segments as usize)?
    } else {
        0
    };
    let written = capture.written.min(generated);
    for (t, charge) in targets.into_iter().zip(charges) {
        let bytes = &mut locked[which(&t)];
        let (buffer, target) = if let Some(ref layout) = t.projection {
            if written == 0 {
                continue;
            }
            (
                output.vertices(),
                t.span.start..t.span.start + written * width * layout.stride,
            )
        } else {
            (output.counter().ok_or(CONTEXT_LOST)?, t.span)
        };
        let w = Arc::new(Write {
            target,
            buffer: buffer.clone(),
            fence: output.vertex_fence().clone(),
            projection: t.projection,
            failed: storage.failed.clone(),
            _charge: charge,
            heir: None,
            known: Mutex::default(),
        });
        bytes.writes.retain(|old| !covered(&old.target, &w.target));
        bytes.writes.push_back(w.clone());
        storage.issued += 1;
        if w.projection.is_some() {
            storage.last_feedback = storage.issued;
        }
        storage.track(w, None);
    }
    Ok((output, generated, written))
}

#[cfg(test)]
mod tests {
    use super::*;
    use g31_compiler::graphics::{self, Stage};

    #[test]
    fn separate_cursors_share_one_allocation_until_the_last_store_releases_it() {
        let budget = Arc::new(AtomicUsize::new(0));
        let mut slot = None;
        let a = reserve_output(&mut slot, &budget, 0x10000).unwrap();
        let b = reserve_output(&mut slot, &budget, 0x10000).unwrap();
        assert!(Arc::ptr_eq(&a, &b));
        assert!(reserve_output(&mut slot, &Arc::new(AtomicUsize::new(0)), 0x10000).is_err());
        assert!(reserve_output(&mut slot, &budget, 0x8000).is_err());
        drop(slot);
        drop(a);
        assert_eq!(budget.load(Ordering::Acquire), 0x10000);
        drop(b);
        assert_eq!(budget.load(Ordering::Acquire), 0);
    }
    #[test]
    fn command_rejects_partial_primitives_forged_invocations_and_out_of_range_counts() {
        let inspect = |cmd: [u32; 8]| {
            counts(
                &cmd.map(u32::to_le_bytes).as_flattened().try_into().unwrap(),
                4,
                3,
                7,
            )
        };
        let valid = [9, 1, 0, 0, 12, 3, 9, 7];
        assert_eq!(inspect(valid), Ok(3));
        assert_eq!(inspect([0, 1, 0, 0, 1, 0, 0, 7]), Ok(0));
        for field in [0, 1, 2, 3, 5, 6, 7] {
            let mut forged = valid;
            forged[field] ^= 1;
            assert_eq!(inspect(forged), Err(CONTEXT_LOST));
        }
        assert_eq!(inspect([15, 1, 0, 0, 15, 5, 15, 7]), Err(CONTEXT_LOST));
    }
    #[test]
    fn feedback_projects_exactly_the_requested_words_in_application_order() {
        let vs=graphics::compile_shader(Stage::Vertex,"#version 330 core\nlayout(location=0) in vec4 p;out vec4 tint;void main(){gl_Position=p;tint=p;gl_PointSize=1.;}").unwrap();
        let names = ["tint", "gl_PointSize", "gl_Position"];
        let raw: Vec<u8> = (0..36u32).flat_map(u32::to_le_bytes).collect();
        let channels = [&[4u32, 5, 6, 7][..], &[8][..], &[0, 1, 2, 3][..]];
        for interleaved in [false, true] {
            let program =
                graphics::link_with_feedback(&vs, None, 0, &[], 1, &names, interleaved).unwrap();
            let layout = program.feedback().unwrap();
            for slot in 0..layout.strides().len() {
                let p = Projection::new(layout, slot, "tint").unwrap();
                let mut bytes = vec![0xa5; 3 * p.stride + 12];
                p.copy(&raw, &mut bytes[4..4 + 3 * p.stride]);
                let mut expected = vec![0xa5; 4];
                for v in 0..3 {
                    for (i, fields) in channels.iter().enumerate() {
                        if interleaved || slot == i {
                            expected
                                .extend(fields.iter().flat_map(|&f| (f + v * 12).to_le_bytes()));
                        }
                    }
                }
                expected.extend([0xa5; 8]);
                assert_eq!(bytes, expected);
                // Mixed indirect parameters can straddle field and vertex
                // boundaries. The GPU slices must match packed GL storage.
                for start in 0..=expected.len() - 12 {
                    let mut command = [0xa5; 12];
                    super::indirect::pieces(
                        &(start..start + 12),
                        &(4..4 + 3 * p.stride),
                        Some(&p),
                        |src, dst, n| {
                            command[dst..dst + n].copy_from_slice(&raw[src..src + n]);
                            Ok(())
                        },
                    )
                    .unwrap();
                    assert_eq!(command, expected[start..start + 12]);
                }
            }
        }
    }
}
