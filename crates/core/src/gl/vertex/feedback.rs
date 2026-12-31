//! Transform feedback objects own the indexed bindings and append cursor.
//! The generic buffer binding belongs to the context. ES can park a paused
//! object and continue recording with a different object on the same thread.
use super::*;
use g31_compiler::graphics::Program;
use std::ops::Range;
mod general;
pub(super) const BUFFER: u32 = 0x8c8e;
const OBJECT: u32 = 0x8e22;
const BINDING: u32 = 0x8c8f;
const START: u32 = 0x8c84;
const SIZE: u32 = 0x8c85;
const SLOTS: usize = 4;
pub(super) const DISCARD: u32 = 0x8c89;
const RESTART: u32 = 0x8f9d;
const FIXED: u32 = 0x8d69;

/// Host tests can inspect a capture request at the GPU boundary. They
/// never supply simulated bytes to a buffer or expose a mock render node.
#[cfg(test)]
pub(super) type Snapshot = (Vec<Range<usize>>, Vec<g31_linux::Vertex>, Vec<f32>);
#[derive(Default)]
pub(super) struct Bindings {
    pub generic: Option<Store>,
    #[cfg(test)]
    pub(super) trace: Option<Vec<Snapshot>>,
    default: Object,
    objects: HashMap<u32, Option<Object>>,
    last: u32,
    bound: u32,
    pub discard: bool,
    restart: bool,
    index: u32,
    codes: general::Codes,
}
#[derive(Default)]
struct Object {
    slots: [Option<Slot>; SLOTS],
    run: Option<Run>,
}
struct Slot {
    store: Store,
    span: Option<Range<usize>>,
}
struct Run {
    name: u32,
    _hold: FeedbackHold,
    program: Arc<Program>,
    paused: bool,
    mode: u32,
    vertices: usize,
}

impl Bindings {
    fn object(&self) -> &Object {
        if self.bound == 0 {
            &self.default
        } else {
            self.objects[&self.bound].as_ref().unwrap()
        }
    }
    fn object_mut(&mut self) -> &mut Object {
        if self.bound == 0 {
            &mut self.default
        } else {
            self.objects.get_mut(&self.bound).unwrap().as_mut().unwrap()
        }
    }
    pub fn forget(&mut self, store: &Store) {
        if self.generic.as_ref().is_some_and(|s| Arc::ptr_eq(s, store)) {
            self.generic = None
        }
        for slot in &mut self.object_mut().slots {
            if slot.as_ref().is_some_and(|s| Arc::ptr_eq(&s.store, store)) {
                *slot = None
            }
        }
    }
    /// Whether some index starts another strip or fan.
    pub fn restarts(&self) -> bool {
        self.restart
    }
    pub fn restart(&self, client: Client, width: usize) -> Option<u32> {
        self.restart.then(|| {
            if client == Client::Es {
                u32::MAX >> (32 - width * 8)
            } else {
                self.index
            }
        })
    }
    pub fn indexed(&self, client: Client, key: u32, index: u32) -> Result<i64> {
        let slot = self
            .object()
            .slots
            .get(index as usize)
            .ok_or(INVALID_VALUE)?
            .as_ref();
        // GL 3.3 §6.1.9 distinguishes no binding from a base binding.
        // ES 3.2 §6.6.1 returns zero for either case.
        if slot.is_none() && client == Client::Desktop && matches!(key, START | SIZE) {
            return Ok(-1);
        }
        let span = slot.and_then(|s| s.span.as_ref());
        Ok(match key {
            BINDING => slot.map_or(0, |s| i64::from(lock(&s.store).name)),
            START => span.map_or(0, |r| r.start as i64),
            SIZE => span.map_or(0, |r| r.len() as i64),
            _ => return Err(INVALID_ENUM),
        })
    }
    pub fn integer(&self, client: Client, key: u32) -> Result<i32> {
        let run = &self.object().run;
        Ok(match key {
            BINDING => number(&self.generic),
            DISCARD => self.discard.into(),
            RESTART if client == Client::Desktop => self.restart.into(),
            FIXED if client == Client::Es => self.restart.into(),
            0x8f9e if client == Client::Desktop => self.index as i32,
            0x8c80 => 4,
            0x8c8a => 64,
            0x8c8b => SLOTS as i32,
            0x8e25 if client == Client::Es => self.bound as i32,
            0x8e23 if client == Client::Es => run.as_ref().is_some_and(|r| r.paused).into(),
            0x8e24 if client == Client::Es => run.is_some().into(),
            _ => return Err(INVALID_ENUM),
        })
    }
}
impl Inputs {
    pub(in crate::gl) fn feedback_running(&self) -> bool {
        self.feedback
            .object()
            .run
            .as_ref()
            .is_some_and(|r| !r.paused)
    }
    pub(in crate::gl) fn feedback_uses(&self, program: u32) -> bool {
        let f = &self.feedback;
        std::iter::once(&f.default)
            .chain(f.objects.values().flatten())
            .any(|o| o.run.as_ref().is_some_and(|r| r.name == program))
    }
    pub(in crate::gl) fn discard(&self) -> bool {
        self.feedback.discard
    }
    pub(in crate::gl) fn feedback_flag(
        &mut self,
        client: Client,
        key: u32,
        on: Option<bool>,
    ) -> Result<bool> {
        let slot = match key {
            DISCARD => &mut self.feedback.discard,
            RESTART if client == Client::Desktop => &mut self.feedback.restart,
            FIXED if client == Client::Es => &mut self.feedback.restart,
            _ => return Err(INVALID_ENUM),
        };
        if let Some(on) = on {
            *slot = on
        }
        Ok(*slot)
    }
}

pub(super) fn bind_buffer(
    c: &mut Binding,
    index: u32,
    name: u32,
    range: Option<(isize, isize)>,
) -> Result<()> {
    let f = &mut c.inputs.feedback;
    if f.object().run.is_some() {
        return Err(INVALID_OPERATION);
    }
    if index as usize >= SLOTS {
        return Err(INVALID_VALUE);
    }
    let span = match range {
        Some((offset, size)) if name != 0 => {
            if offset < 0
                || size <= 0
                || offset % 4 != 0
                || (c.client == Client::Es && size % 4 != 0)
            {
                return Err(INVALID_VALUE);
            }
            Some(offset as usize..offset.checked_add(size).ok_or(INVALID_VALUE)? as usize)
        }
        _ => None,
    };
    let store = lock(&c.objects)
        .buffers
        .bind(name, c.client == Client::Es || c.compatibility)?;
    // Desktop GL 3.3 §2.9.1 validates both ends against the current
    // allocation. ES 3.2 permits ranges before storage is specified.
    if c.client == Client::Desktop
        && let (Some(s), Some(range)) = (&store, &span)
        && range.end > lock(s).data.len()
    {
        return Err(INVALID_VALUE);
    }
    f.generic = store.clone();
    f.object_mut().slots[index as usize] = store.map(|store| Slot { store, span });
    Ok(())
}

extern "C" fn restart_index(index: u32) {
    command(|c| {
        if c.client != Client::Desktop {
            return Err(INVALID_OPERATION);
        }
        c.inputs.feedback.index = index;
        Ok(())
    })
}
fn es(c: &Binding) -> Result<()> {
    if c.client != Client::Es {
        Err(INVALID_OPERATION)
    } else {
        Ok(())
    }
}
unsafe extern "C" fn generate(n: i32, ids: *mut u32) {
    command(|c| {
        es(c)?;
        let f = &mut c.inputs.feedback;
        // SAFETY: same n-name output span as GenTransformFeedbacks.
        unsafe { generate_local(&mut f.objects, &mut f.last, n, ids) }
    })
}
unsafe extern "C" fn delete(n: i32, ids: *const u32) {
    command(|c| {
        es(c)?;
        if n < 0 || n != 0 && ids.is_null() {
            return Err(INVALID_VALUE);
        }
        let f = &mut c.inputs.feedback;
        let name = |i: usize| {
            // SAFETY: both passes stay within the n live input names.
            unsafe { ids.add(i).read_unaligned() }
        };
        for i in 0..n as usize {
            if f.objects
                .get(&name(i))
                .and_then(Option::as_ref)
                .is_some_and(|obj| obj.run.is_some())
            {
                return Err(INVALID_OPERATION);
            }
        }
        for i in 0..n as usize {
            let id = name(i);
            if f.objects.remove(&id).is_some() && id == f.bound {
                f.bound = 0
            }
        }
        Ok(())
    })
}
extern "C" fn is_object(id: u32) -> u8 {
    command(|c| {
        es(c)?;
        Ok(c.inputs
            .feedback
            .objects
            .get(&id)
            .is_some_and(Option::is_some)
            .into())
    })
}
extern "C" fn bind(target: u32, id: u32) {
    command(|c| {
        es(c)?;
        if target != OBJECT {
            return Err(INVALID_ENUM);
        }
        if c.inputs.feedback_running() {
            return Err(INVALID_OPERATION);
        }
        let f = &mut c.inputs.feedback;
        if id != 0 {
            f.objects
                .get_mut(&id)
                .ok_or(INVALID_OPERATION)?
                .get_or_insert_with(Object::default);
        }
        f.bound = id;
        Ok(())
    })
}
extern "C" fn begin(mode: u32) {
    command(|c| {
        if !matches!(mode, 0 | 1 | TRIANGLES) {
            return Err(INVALID_ENUM);
        }
        c.has_stages()?;
        if c.geometry().is_some_and(|g| g.output_class() != mode) {
            return Err(INVALID_OPERATION);
        }
        let obj = c.inputs.feedback.object();
        if obj.run.is_some() {
            return Err(INVALID_OPERATION);
        }
        let program = c.feedback_program()?;
        let xfb = program.feedback().ok_or(INVALID_OPERATION)?;
        if xfb.strides().is_empty() || xfb.strides().len() > SLOTS {
            return Err(INVALID_OPERATION);
        }
        for slot in &obj.slots[..xfb.strides().len()] {
            let store = &slot.as_ref().ok_or(INVALID_OPERATION)?.store;
            if lock(store).mapping.is_some() {
                return Err(INVALID_OPERATION);
            }
        }
        let run = Run {
            name: c.current(),
            _hold: c.hold_feedback()?,
            program,
            paused: false,
            mode,
            vertices: 0,
        };
        c.inputs.feedback.object_mut().run = Some(run);
        Ok(())
    })
}
fn resumable(c: &Binding) -> Result<()> {
    let run = c
        .inputs
        .feedback
        .object()
        .run
        .as_ref()
        .ok_or(INVALID_OPERATION)?;
    if !run.paused || c.current() != run.name || !Arc::ptr_eq(&run.program, &c.feedback_program()?)
    {
        return Err(INVALID_OPERATION);
    }
    Ok(())
}
extern "C" fn end() {
    command(|c| {
        if c.inputs
            .feedback
            .object()
            .run
            .as_ref()
            .is_some_and(|r| r.paused)
        {
            resumable(c)?
        }
        c.inputs
            .feedback
            .object_mut()
            .run
            .take()
            .ok_or(INVALID_OPERATION)?;
        Ok(())
    })
}
extern "C" fn pause() {
    command(|c| {
        es(c)?;
        let run = c
            .inputs
            .feedback
            .object_mut()
            .run
            .as_mut()
            .ok_or(INVALID_OPERATION)?;
        if run.paused {
            return Err(INVALID_OPERATION);
        }
        run.paused = true;
        Ok(())
    })
}
extern "C" fn resume() {
    command(|c| {
        es(c)?;
        resumable(c)?;
        c.inputs.feedback.object_mut().run.as_mut().unwrap().paused = false;
        Ok(())
    })
}
pub(super) struct Target {
    pub store: Store,
    pub range: Range<usize>,
}
pub(super) struct Capture {
    pub targets: Vec<Target>,
    pub vertices: usize,
    pub generated: usize,
    pub written: usize,
}
fn width(mode: u32) -> Result<usize> {
    match mode {
        0 => Ok(1),
        1 => Ok(2),
        TRIANGLES => Ok(3),
        _ => Err(INVALID_OPERATION),
    }
}
fn complete(
    strides: &[u32],
    capacities: &[usize],
    cursor: usize,
    vertices: usize,
    width: usize,
) -> Result<usize> {
    if strides.len() != capacities.len() || strides.is_empty() || !vertices.is_multiple_of(width) {
        return Err(INVALID_OPERATION);
    }
    let mut count = vertices;
    for (&stride, &capacity) in strides.iter().zip(capacities) {
        let available = capacity
            .checked_div(stride as usize)
            .ok_or(INVALID_OPERATION)?;
        count = count.min(available.saturating_sub(cursor));
    }
    Ok(count / width * width)
}
impl Capture {
    /// For a draw that is only a draw.
    pub fn none() -> Self {
        Self {
            targets: Vec::new(),
            vertices: 0,
            generated: 0,
            written: 0,
        }
    }
}
impl Bindings {
    pub fn advance_geometry(&mut self, vertices: usize) -> Result<()> {
        if vertices > 0 {
            let run = self.object_mut().run.as_mut().ok_or(INVALID_OPERATION)?;
            run.vertices = run.vertices.checked_add(vertices).ok_or(OUT_OF_MEMORY)?;
        }
        Ok(())
    }
    pub fn validate_mode(&self, mode: u32) -> Result<()> {
        if self
            .object()
            .run
            .as_ref()
            .is_some_and(|r| !r.paused && r.mode != mode)
        {
            return Err(INVALID_OPERATION);
        }
        Ok(())
    }
    pub fn plan(&self, mode: u32, vertices: usize, program: &Arc<Program>) -> Result<Capture> {
        self.validate_mode(mode)?;
        let width = width(mode)?;
        let mut capture = Capture {
            targets: Vec::new(),
            vertices: 0,
            generated: vertices / width,
            written: 0,
        };
        let obj = self.object();
        let Some(run) = obj.run.as_ref().filter(|r| !r.paused) else {
            return Ok(capture);
        };
        // Clip-mask variants may have different code but share their capture layout.
        if program.feedback().map(|f| f.strides()) != run.program.feedback().map(|f| f.strides()) {
            return Err(INVALID_OPERATION);
        }
        let strides = program.feedback().ok_or(INVALID_OPERATION)?.strides();
        capture
            .targets
            .try_reserve_exact(strides.len())
            .map_err(|_| OUT_OF_MEMORY)?;
        let mut capacities = [0; SLOTS];
        for (i, slot) in obj.slots[..strides.len()].iter().enumerate() {
            let slot = slot.as_ref().ok_or(INVALID_OPERATION)?;
            let b = lock(&slot.store);
            if b.mapping.is_some() {
                return Err(INVALID_OPERATION);
            }
            let span = slot.span.clone().unwrap_or(0..b.data.len());
            capacities[i] = span.end.min(b.data.len()).saturating_sub(span.start);
            capture.targets.push(Target {
                store: slot.store.clone(),
                range: span,
            });
        }
        let n = complete(
            strides,
            &capacities[..strides.len()],
            run.vertices,
            vertices,
            width,
        )?;
        if n == 0 {
            capture.targets.clear();
            return Ok(capture);
        }
        capture.vertices = n;
        capture.written = n / width;
        for (t, &stride) in capture.targets.iter_mut().zip(strides) {
            // The minimum capacity above bounds every multiply and sum.
            let step = stride as usize;
            let start = t.range.start + run.vertices * step;
            t.range = start..start + n * step;
        }
        Ok(capture)
    }
}
impl Inputs {
    /// Submit the captured prefix before advancing any of the GL cursors.
    /// The remainder still contributes to PRIMITIVES_GENERATED.
    pub(super) fn captured(
        &mut self,
        device: Option<&g31_linux::Device>,
        plan: Capture,
        discard: Option<(&Recorded, &[g31_linux::Vertex])>,
    ) -> Result<()> {
        if plan.written > 0 {
            let packed;
            let (record, vertices) = if let Some((record, vertices)) = discard {
                (
                    record,
                    vertices.get(..plan.vertices).ok_or(INVALID_OPERATION)?,
                )
            } else {
                let packet = self.pending.last().ok_or(INVALID_OPERATION)?;
                packed = packet.capture_vertices(plan.vertices)?;
                (&packet.state, packed.as_slice())
            };
            match device {
                Some(d) => {
                    let (program, values) = (&record.program, &record.values);
                    let feedback = program.feedback().ok_or(INVALID_OPERATION)?;
                    storage::capture(
                        &mut self.storage,
                        d,
                        &plan.targets,
                        feedback.strides(),
                        [vertices.len(); 2],
                        |targets, before| {
                            d.transform_feedback(program, values, vertices, targets, before)
                        },
                    )?;
                }
                #[cfg(test)]
                None if self.feedback.trace.is_some() => {
                    self.feedback.trace.as_mut().unwrap().push((
                        plan.targets.iter().map(|t| t.range.clone()).collect(),
                        vertices.to_vec(),
                        record.values.to_vec(),
                    ));
                }
                None => return Err(INVALID_OPERATION),
            }
            self.feedback
                .object_mut()
                .run
                .as_mut()
                .ok_or(INVALID_OPERATION)?
                .vertices += plan.vertices;
        }
        self.queries.record(plan.generated, plan.written);
        Ok(())
    }
}
impl Packet {
    fn capture_vertices(&self, count: usize) -> Result<Vec<g31_linux::Vertex>> {
        self.vertex_range(0..count)
    }
    pub(super) fn vertex_range(&self, range: Range<usize>) -> Result<Vec<g31_linux::Vertex>> {
        let mut out = Vec::new();
        out.try_reserve_exact(range.len())
            .map_err(|_| OUT_OF_MEMORY)?;
        let width = self.raster.primitive_vertices();
        for v in range {
            let (t, i) = (v / width, v % width);
            let [x, y] = self.vertices.get(t).ok_or(INVALID_OPERATION)?[i];
            let z = self.position_z.as_ref().map_or(0., |z| z[t][i]);
            let w = self.position_w.as_ref().map_or(1., |w| w[t][i]);
            out.push(g31_linux::Vertex {
                position: [x, y, z, w],
                uv: self.uv.as_ref().map_or([0.; 2], |uv| uv[t][i]),
                color: self.colors.as_ref().map_or([1.; 4], |c| c[t][i]),
            });
        }
        Ok(out)
    }
}

pub(super) fn lookup(n: &[u8]) -> *const c_void {
    match n {
        b"glBeginTransformFeedback" => begin as _,
        b"glEndTransformFeedback" => end as _,
        b"glPauseTransformFeedback" => pause as _,
        b"glResumeTransformFeedback" => resume as _,
        b"glGenTransformFeedbacks" => generate as _,
        b"glDeleteTransformFeedbacks" => delete as _,
        b"glIsTransformFeedback" => is_object as _,
        b"glBindTransformFeedback" => bind as _,
        b"glPrimitiveRestartIndex" => restart_index as _,
        _ => null(),
    }
}
