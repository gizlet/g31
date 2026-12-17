//! Snapshot the linked vertex inputs at draw time. Buffer writes, name
//! deletion and reuse of client memory cannot alter a pending packet.
#[cfg(test)]
#[path = "framebuffer/application.rs"]
mod application;
mod budget;
mod buffer;
#[cfg(test)]
mod capture;
#[cfg(test)]
#[path = "framebuffer/clear/tests.rs"]
mod clears;
mod feedback;
mod geometry;
mod gpu_draw;
pub(super) mod handoff;
mod indexed;
mod multi;
mod polygon;
pub(super) mod query;
mod storage;
mod stream;
mod vao;
use super::{MAX_ATTRIBS, dispatch::current, objects::*};
use g31_abi::Handle;
use std::{
    collections::{HashMap, VecDeque},
    ffi::c_void,
    ptr::null,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};
pub(in crate::gl) use storage::uniform::{
    UniformRead, gather_uniforms, points as uniform_binding_limit,
};
pub(super) use storage::{
    dispatch, dispatch_atomic, dispatch_image, dispatch_indirect, dispatch_word, finish, indirect,
    retire_images,
};
pub(super) use vao::{CurrentAttribute, CurrentValues};

const INVALID_ENUM: u32 = 0x500;
const TRIANGLES: u32 = 4;
const PATCHES: u32 = 0x000e;
const ARRAY: u32 = 0x8892;
const ELEMENT: u32 = 0x8893;
const LIMIT: usize = 64 << 20;
// Four full 8192-quad desktop batches. The byte budget below usually
// binds first for workloads with many small draws and uniform snapshots.
pub(super) const MAX_TRIANGLES: usize = 65_536;
fn command<T: Default>(f: impl FnOnce(&mut Binding) -> Result<T>) -> T {
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        let result = f(c);
        if matches!(result, Err(0x0507)) {
            c.inputs.submission_failed = true;
        }
        result
    })
}
struct Bytes {
    texels: super::texture::TexelCache,
    mapping: Option<buffer::Mapping>,
    writes: VecDeque<Arc<storage::Write>>,
    gpu_budget: Arc<AtomicUsize>,
    name: u32,
    usage: u32,
    version: u64,
    data: Vec<u8>,
    budget: Arc<AtomicUsize>,
}
impl Bytes {
    #[inline]
    fn bump(&mut self) {
        self.version = self.version.wrapping_add(1);
    }
    fn resize(&mut self, n: usize) -> Result<()> {
        let old = self.data.len();
        let growing = n.saturating_sub(old);
        if growing > 0 {
            self.budget
                .try_update(Ordering::AcqRel, Ordering::Acquire, |live| {
                    live.checked_add(growing).filter(|v| *v <= LIMIT)
                })
                .map_err(|_| OUT_OF_MEMORY)?;
            if self.data.try_reserve_exact(growing).is_err() {
                self.budget.fetch_sub(growing, Ordering::AcqRel);
                return Err(OUT_OF_MEMORY);
            }
        }
        self.data.resize(n, 0);
        if old > n {
            self.data.shrink_to_fit();
            self.budget.fetch_sub(old - n, Ordering::AcqRel);
        }
        Ok(())
    }
}
impl Drop for Bytes {
    fn drop(&mut self) {
        self.budget.fetch_sub(self.data.len(), Ordering::AcqRel);
    }
}
type Store = Arc<Mutex<Bytes>>;

/// A buffer texture retains an object, never a borrowed client pointer or a
/// lookup by reusable name. Keep the byte store private to vertex code.
#[derive(Clone)]
pub(super) struct TextureStore(Store);
impl TextureStore {
    pub(super) fn info(&self) -> (u32, usize) {
        let store = lock(&self.0);
        (store.name, store.data.len())
    }
}
impl Names {
    pub(super) fn texture_store(&self, name: u32) -> Result<TextureStore> {
        self.buffers
            .get(&name)
            .and_then(Clone::clone)
            .map(TextureStore)
            .ok_or(INVALID_OPERATION)
    }
}

#[derive(Default)]
pub(super) struct Names {
    buffers: HashMap<u32, Option<Store>>,
    last: u32,
    budget: Arc<AtomicUsize>,
    gpu_budget: Arc<AtomicUsize>,
}
fn reserve_names<T>(map: &mut HashMap<u32, Option<T>>, cursor: &mut u32, n: usize) -> Result<u32> {
    if n == 0 {
        return Ok(0);
    }
    if map.len().saturating_add(n) > 65536 {
        return Err(OUT_OF_MEMORY);
    }
    // ES/compatibility can implicitly create names, including values ahead
    // of our cursor. Find a free interval without replacing those objects.
    let mut next = *cursor;
    let mut free = 0usize;
    while free < n {
        next = next.checked_add(1).ok_or(OUT_OF_MEMORY)?;
        free = if map.contains_key(&next) { 0 } else { free + 1 };
    }
    map.try_reserve(n).map_err(|_| OUT_OF_MEMORY)?;
    let start = next - (n as u32 - 1);
    for key in start..=next {
        map.insert(key, None);
    }
    *cursor = next;
    Ok(start)
}
/// # Safety
/// The output span has room for n generated GLuint names.
unsafe fn generate_local<T>(
    map: &mut HashMap<u32, Option<T>>,
    last: &mut u32,
    n: i32,
    out: *mut u32,
) -> Result<()> {
    if n < 0 || n > 0 && out.is_null() {
        return Err(INVALID_VALUE);
    }
    let start = reserve_names(map, last, n as usize)?;
    for i in 0..n as usize {
        // SAFETY: the caller provides n slots, possibly unaligned.
        unsafe { out.add(i).write_unaligned(start + i as u32) }
    }
    Ok(())
}
impl Names {
    fn gen_names(&mut self, n: usize) -> Result<u32> {
        reserve_names(&mut self.buffers, &mut self.last, n)
    }
    fn bind(&mut self, k: u32, implicit: bool) -> Result<Option<Store>> {
        if k == 0 {
            return Ok(None);
        }
        if !self.buffers.contains_key(&k) {
            if !implicit {
                return Err(INVALID_OPERATION);
            }
            if self.buffers.len() >= 65536 {
                return Err(OUT_OF_MEMORY);
            }
            self.buffers.try_reserve(1).map_err(|_| OUT_OF_MEMORY)?;
            self.buffers.insert(k, None);
        }
        let slot = self.buffers.get_mut(&k).ok_or(INVALID_OPERATION)?;
        Ok(Some(
            slot.get_or_insert_with(|| {
                Arc::new(Mutex::new(Bytes {
                    texels: Default::default(),
                    mapping: None,
                    writes: VecDeque::new(),
                    gpu_budget: self.gpu_budget.clone(),
                    name: k,
                    usage: 0x88e4,
                    version: 0,
                    data: Vec::new(),
                    budget: self.budget.clone(),
                }))
            })
            .clone(),
        ))
    }
}
#[derive(Default)]
pub(super) struct Inputs {
    budget: budget::Usage,
    storage: storage::Bindings,
    uniform: storage::uniform::Bindings,
    feedback: feedback::Bindings,
    queries: query::Queries,
    submission_failed: bool,
    flight: Option<stream::Flight>,
    detached: handoff::Queue,
    open_batches: handoff::OpenBatches,
    client_unit: u32,
    vaos: vao::Arrays,
    array: Option<Store>,
    copy_read: Option<Store>,
    copy_write: Option<Store>,
    pixel_pack: Option<Store>,
    pixel_unpack: Option<Store>,
    texture_buffer: Option<Store>,
    clear: Option<u32>,
    load_dirty: bool,
    reset_zs: bool,
    clears: Vec<(usize, super::raster::State, u32, [u8; 4])>,
    depth: f32,
    stencil: u8,
    pending: Vec<Packet>,
    // A GPU argument stream can only own a complete, isolated color pass.
    gpu_draw: Option<Box<gpu_draw::Packet>>,
    #[cfg(test)]
    inspect_indirect: bool,
    barriers: Vec<usize>,
}
type FlatWords = Vec<[[u32; 1]; 3]>;
type ExtraStreams = Vec<[[[f32; 4]; 3]; 3]>;
struct Packet {
    // Bind once to this Begin/End generation. A reusable query name
    // must never redirect packets recorded before a restart or deletion.
    occlusion: Option<query::Occlusion>,
    generated: Option<Box<geometry::Generated>>,
    // Primitive restart does not reset the ID. Each new instance does.
    per_instance: usize,
    edges: polygon::Edges,
    // A materialized blend equation can carry four full float constants.
    // Keep the eight routes once per API draw, shared by all its triangles.
    blends: [g31_linux::BlendMode; 8],
    state: Recorded,
    raster: super::raster::State,
    uv: Option<Vec<[[f32; 2]; 3]>>,
    vertices: Vec<[[f32; 2]; 3]>,
    position_z: Option<Vec<[f32; 3]>>,
    position_w: Option<Vec<[f32; 3]>>,
    colors: Option<Vec<[[f32; 4]; 3]>>,
    flat_integer: Option<FlatWords>,
    extra: Option<ExtraStreams>,
    indexed: Option<Box<indexed::Capture>>,
}
impl Packet {
    fn mesh(&self) -> bool {
        self.extra.is_some() || self.indexed.is_some()
    }
    fn primitives(&self) -> usize {
        if let Some(indexed) = &self.indexed {
            return indexed.mesh.triangles();
        }
        self.generated
            .as_ref()
            .map_or(self.vertices.len(), |g| g.capacity)
    }
    fn triangle_state(
        &self,
        index: usize,
        mut state: g31_linux::RasterState,
    ) -> g31_linux::RasterState {
        state.uv = self.uv.as_ref().map(|uv| uv[index]);
        state.position_z = self.position_z.as_ref().map(|z| z[index]);
        state.position_w = self.position_w.as_ref().map(|w| w[index]);
        state.colors = self.colors.as_ref().map(|colors| colors[index]);
        state
    }
}
impl Inputs {
    #[cfg(test)]
    pub(in crate::gl) fn pending_edges(&self) -> Vec<u8> {
        self.pending
            .iter()
            .flat_map(|packet| (0..packet.primitives()).map(|i| packet.edges.at(i)))
            .collect()
    }
    pub(in crate::gl) fn record_generated(&mut self, n: usize) {
        self.queries.record(n, 0)
    }
    fn target(&mut self, target: u32, client: Client) -> Result<&mut Option<Store>> {
        match target {
            ARRAY => Ok(&mut self.array),
            feedback::BUFFER => Ok(&mut self.feedback.generic),
            ELEMENT => Ok(&mut self.vaos.active_mut()?.element),
            0x8f36 => Ok(&mut self.copy_read),
            0x8f37 => Ok(&mut self.copy_write),
            0x88eb => Ok(&mut self.pixel_pack),
            0x88ec => Ok(&mut self.pixel_unpack),
            0x8c2a => Ok(&mut self.texture_buffer),
            storage::uniform::TARGET => Ok(&mut self.uniform.generic),
            storage::SHADER if client == Client::Es => Ok(&mut self.storage.generic),
            storage::INDIRECT if client == Client::Es => Ok(&mut self.storage.indirect),
            storage::DRAW if client == Client::Es => Ok(&mut self.storage.draw),
            _ => Err(INVALID_ENUM),
        }
    }
    fn forget(&mut self, store: &Store) {
        let forget = |slot: &mut Option<Store>| {
            if slot.as_ref().is_some_and(|s| Arc::ptr_eq(s, store)) {
                *slot = None;
            }
        };
        forget(&mut self.array);
        forget(&mut self.copy_read);
        forget(&mut self.copy_write);
        forget(&mut self.pixel_pack);
        forget(&mut self.pixel_unpack);
        forget(&mut self.texture_buffer);
        self.storage.forget(store);
        self.uniform.forget(store);
        self.feedback.forget(store);
        if let Ok(array) = self.vaos.active_mut() {
            forget(&mut array.element);
            for attribute in array
                .attrs
                .iter_mut()
                .chain(array.conventional.values_mut())
            {
                forget(&mut attribute.buffer)
            }
        }
    }
    #[cfg(test)]
    fn capture(
        &self,
        first: usize,
        count: usize,
        index: Option<(usize, usize)>,
    ) -> Result<Vec<[[f32; 2]; 3]>> {
        // SAFETY: these unit fixtures use only buffer-backed data.
        unsafe {
            let order = vao::VertexOrder::new(&self.vaos, first, count, index, 1, 0)?;
            self.vaos.gather(0, &order)
        }
    }
}
fn number(slot: &Option<Store>) -> i32 {
    slot.as_ref().map_or(0, |store| lock(store).name as i32)
}
pub(super) fn integer(c: &Binding, name: u32) -> Result<i32> {
    match name {
        0x8c8f | 0x8c89 | 0x8f9d | 0x8f9e | 0x8d69 | 0x8c80 | 0x8c8a | 0x8c8b | 0x8e23..=0x8e25 => {
            c.inputs.feedback.integer(c.client, name)
        }
        0x85b5 => Ok(c.inputs.vaos.bound as i32),
        0x8869 => Ok(MAX_ATTRIBS as i32),
        0x8894 => Ok(number(&c.inputs.array)),
        0x8895 => Ok(number(&c.inputs.vaos.active()?.element)),
        0x8f36 => Ok(number(&c.inputs.copy_read)),
        0x8f37 => Ok(number(&c.inputs.copy_write)),
        0x88ed => Ok(number(&c.inputs.pixel_pack)),
        0x88ef => Ok(number(&c.inputs.pixel_unpack)),
        0x8c2a => Ok(number(&c.inputs.texture_buffer)),
        0x8a28 | 0x8a2f | 0x8a30 | 0x8a34 => storage::uniform::integer(c, name),
        _ if c.client == Client::Es => storage::integer(c, name),
        _ if c.compatibility => vao::conventional::integer(c, name),
        _ => Err(INVALID_ENUM),
    }
}

fn pixel_range<T>(
    store: &Store,
    offset: usize,
    bytes: usize,
    f: impl FnOnce(&mut [u8]) -> Result<T>,
) -> Result<T> {
    let mut storage = lock(store);
    if storage.mapping.is_some() {
        return Err(INVALID_OPERATION);
    }
    let end = offset
        .checked_add(bytes)
        .filter(|v| *v <= storage.data.len())
        .ok_or(INVALID_OPERATION)?;
    storage.sync_range(offset..end)?;
    f(&mut storage.data[offset..end])
}

pub(super) fn with_pack<T>(
    c: &Binding,
    f: impl FnOnce(Option<&mut [u8]>) -> Result<T>,
) -> Result<T> {
    let Some(store) = &c.inputs.pixel_pack else {
        return f(None);
    };
    let mut bytes = storage::readable(store)?;
    bytes.bump();
    f(Some(&mut bytes.data))
}

pub(super) fn has_unpack(c: &Binding) -> bool {
    c.inputs.pixel_unpack.is_some()
}

/// Borrow a GL upload span through the texture copy. With no PBO the GL
/// caller supplies the storage, including null for uninitialized images.
pub(super) fn unpack<T>(
    c: &Binding,
    offset: usize,
    bytes: usize,
    f: impl FnOnce(*const c_void) -> Result<T>,
) -> Result<T> {
    match &c.inputs.pixel_unpack {
        Some(store) => pixel_range(store, offset, bytes, |span| f(span.as_ptr().cast())),
        None => f(std::ptr::with_exposed_provenance(offset)),
    }
}

unsafe extern "C" fn generate(n: i32, out: *mut u32) {
    command(|c| {
        if n < 0 || (n > 0 && out.is_null()) {
            return Err(INVALID_VALUE);
        }
        let start = lock(&c.objects).buffers.gen_names(n as usize)?;
        // SAFETY: caller supplies a writable array of n buffer names.
        for i in 0..n {
            unsafe { out.add(i as usize).write(start + i as u32) }
        }
        Ok(())
    })
}
extern "C" fn is_buffer(k: u32) -> u8 {
    command(|c| {
        Ok(lock(&c.objects)
            .buffers
            .buffers
            .get(&k)
            .is_some_and(Option::is_some) as u8)
    })
}
extern "C" fn bind_buffer(target: u32, name: u32) {
    command(|c| {
        if target == ELEMENT {
            vao::require(c)?
        }
        let implicit = c.client == Client::Es || c.compatibility;
        let slot = c.inputs.target(target, c.client)?;
        *slot = lock(&c.objects).buffers.bind(name, implicit)?;
        Ok(())
    })
}
unsafe extern "C" fn delete(n: i32, keys: *const u32) {
    command(|c| {
        if n < 0 || (n > 0 && keys.is_null()) {
            return Err(INVALID_VALUE);
        }
        let mut group = lock(&c.objects);
        // The supplied array can itself be a mapping of any deleted buffer.
        // Hold unique stores until the last name has been read. Duplicate
        // and unknown names cannot allocate beyond the live name table.
        let mut removed = Vec::new();
        removed
            .try_reserve_exact((n as usize).min(group.buffers.buffers.len()))
            .map_err(|_| OUT_OF_MEMORY)?;
        for i in 0..n as usize {
            // SAFETY: caller supplied n readable names.
            let key = unsafe { keys.add(i).read() };
            if let Some(store) = group.buffers.buffers.remove(&key) {
                group.buffers.last = group.buffers.last.min(key - 1);
                if let Some(store) = store {
                    removed.push(store);
                }
            }
        }
        for store in removed {
            // Inactive VAOs retain the automatic unmap's resulting bytes.
            let _ = lock(&store).unmap();
            c.inputs.forget(&store);
        }
        Ok(())
    })
}
unsafe extern "C" fn data(target: u32, size: isize, src: *const c_void, usage: u32) {
    command(|c| {
        if !matches!(usage,0x88e0..=0x88e2|0x88e4..=0x88e6|0x88e8..=0x88ea) {
            return Err(INVALID_ENUM);
        }
        let n = usize::try_from(size).map_err(|_| INVALID_VALUE)?;
        let mut b = lock(
            c.inputs
                .target(target, c.client)?
                .as_ref()
                .ok_or(INVALID_OPERATION)?,
        );
        b.resize(n)?;
        // BufferData replaces all bytes. The dispatching context still
        // retains any old output until glFinish or normal retirement.
        b.writes.clear();
        b.usage = usage;
        if src.is_null() {
            b.data.fill(0)
        } else if n > 0 {
            // SAFETY: the source is a caller-owned byte span. Retain the
            // previous mapping through this copy in case src aliases it.
            unsafe { std::ptr::copy_nonoverlapping(src.cast(), b.data.as_mut_ptr(), n) }
        }
        b.mapping = None;
        b.bump();
        Ok(())
    })
}
unsafe extern "C" fn subdata(target: u32, offset: isize, size: isize, src: *const c_void) {
    command(|c| {
        let n = usize::try_from(size).map_err(|_| INVALID_VALUE)?;
        let from = usize::try_from(offset).map_err(|_| INVALID_VALUE)?;
        let mut b = lock(
            c.inputs
                .target(target, c.client)?
                .as_ref()
                .ok_or(INVALID_OPERATION)?,
        );
        if b.mapping.is_some() {
            return Err(INVALID_OPERATION);
        }
        let end = from
            .checked_add(n)
            .filter(|end| *end <= b.data.len())
            .ok_or(INVALID_VALUE)?;
        if n > 0 {
            if src.is_null() {
                return Err(INVALID_VALUE);
            }
            b.sync_range(from..end)?;
            let dst = &mut b.data[from..end];
            // SAFETY: both ranges have n bytes and no mapped pointers are exposed.
            unsafe { std::ptr::copy_nonoverlapping(src.cast(), dst.as_mut_ptr(), n) }
            b.bump();
        }
        Ok(())
    })
}
unsafe extern "C" fn attribute(
    index: u32,
    size: i32,
    ty: u32,
    normalized: u8,
    stride: i32,
    pointer: *const c_void,
) {
    vao::set(
        index,
        vao::Format {
            size,
            ty,
            normalized: normalized != 0,
            integer: false,
        },
        stride,
        pointer as usize,
    )
}
extern "C" fn enabled(index: u32) {
    vao::enable(index, true)
}
extern "C" fn disabled(index: u32) {
    vao::enable(index, false)
}
fn admit(c: &Binding, n: usize) -> Result<()> {
    if c.inputs.submission_failed || pending_indirect(c) {
        return Err(INVALID_OPERATION);
    }
    c.frames.require_draw()?;
    if c.raster.dual_blend() && c.frames.selected_slots() & !1 != 0 {
        return Err(INVALID_OPERATION);
    }
    c.inputs.budget.check_count(n)
}

/// Append one immutable capture. Programmable and compatibility draws
/// consume the same attachment checks and per-pass triangle budget.
#[allow(
    clippy::too_many_arguments,
    reason = "All streams must be captured with the same primitive and program"
)]
fn append(
    c: &mut Binding,
    class: u32,
    edges: polygon::Edges,
    state: Recorded,
    vertices: Vec<[[f32; 2]; 3]>,
    uv: Option<Vec<[[f32; 2]; 3]>>,
    position_z: Option<Vec<[f32; 3]>>,
    position_w: Option<Vec<[f32; 3]>>,
    colors: Option<Vec<[[f32; 4]; 3]>>,
    flat_integer: Option<FlatWords>,
    extra: Option<ExtraStreams>,
) -> Result<()> {
    if extra.is_some() != state.program.four_attributes().is_some()
        || extra.as_ref().is_some_and(|arrays| {
            arrays.len() != vertices.len()
                || arrays
                    .iter()
                    .flatten()
                    .flatten()
                    .flatten()
                    .any(|x| !x.is_finite())
        })
    {
        return Err(INVALID_OPERATION);
    }
    if uv
        .as_ref()
        .is_some_and(|coords| coords.len() != vertices.len())
        || uv.is_some() != state.program.uv_attribute().is_some()
        || position_z
            .as_ref()
            .is_some_and(|v| v.len() != vertices.len())
        || position_z.is_some() != (state.program.position_components() >= 3)
        || position_w
            .as_ref()
            .is_some_and(|v| v.len() != vertices.len())
        || position_w.is_some() != (state.program.position_components() == 4)
        || colors.as_ref().is_some_and(|v| v.len() != vertices.len())
        || colors.is_some() != state.program.color_attribute().is_some()
        || flat_integer
            .as_ref()
            .is_some_and(|v| v.len() != vertices.len())
        || flat_integer.is_some() != state.program.flat_integer_attribute().is_some()
    {
        return Err(INVALID_OPERATION);
    }
    if vertices.is_empty() {
        return Ok(());
    }
    admit(c, vertices.len())?;
    if vertices
        .iter()
        .chain(uv.iter().flatten())
        .flatten()
        .flatten()
        .chain(position_z.iter().flatten().flatten())
        .chain(position_w.iter().flatten().flatten())
        .chain(colors.iter().flatten().flatten().flatten())
        .any(|v| !v.is_finite())
    {
        return Err(INVALID_OPERATION);
    }
    let active = c.frames.draw_slots() & state.program.output_mask();
    let raster = c
        .raster
        .for_primitive(c.client, class, state.program.writes_point_size())?
        .with_secondary(state.program.dual_source())
        .routed(active);
    let packet = Packet {
        occlusion: c.inputs.queries.occlusion(),
        generated: None,
        per_instance: vertices.len(),
        edges,
        blends: raster.blends(),
        state,
        vertices,
        uv,
        position_z,
        position_w,
        colors,
        flat_integer,
        extra,
        indexed: None,
        raster,
    };
    enqueue(c, packet)
}

fn enqueue(c: &mut Binding, packet: Packet) -> Result<()> {
    let page = c
        .frames
        .device
        .as_ref()
        .map_or(4096, |d| d.info().page_size as usize);
    if c.frames.default_bound() && packet.raster.uses_stencil() {
        c.frames.default_stencil_dirty = true;
    }
    c.inputs.push_packet(packet, page)
}

pub(super) type LegacyDraw = (
    u8,
    Recorded,
    [[f32; 2]; 3],
    Option<[[f32; 2]; 3]>,
    Option<[[f32; 4]; 3]>,
);

/// One immutable texture and matrix snapshot for a completed legacy batch.
/// The caller has already assembled winding, current attributes and UVs.
pub(super) fn append_legacy_texture(
    c: &mut Binding,
    state: Recorded,
    vertices: &[super::legacy::Vertex],
) -> Result<()> {
    let (rows, tail) = vertices.as_chunks::<3>();
    if !tail.is_empty() {
        return Err(INVALID_OPERATION);
    }
    let count = rows.len();
    admit(c, count)?;
    c.inputs.check_draw(&state, count, 0)?;
    fn column<T>(len: usize) -> Result<Vec<T>> {
        let mut result = Vec::new();
        result.try_reserve_exact(len).map_err(|_| OUT_OF_MEMORY)?;
        Ok(result)
    }
    let mut points = column(count)?;
    let mut z = column(count)?;
    let mut uv = column(count)?;
    let mut colors = column(count)?;
    let mut masks = column(count)?;
    for tri in rows {
        points.push(tri.map(|v| [v.position[0], v.position[1]]));
        z.push(tri.map(|v| v.position[2]));
        uv.push(tri.map(|v| [v.texcoord[0], v.texcoord[1]]));
        colors.push(tri.map(|v| v.color));
        masks.push(
            tri.iter()
                .enumerate()
                .fold(0, |m, (i, v)| m | (u8::from(v.edge) << i)),
        );
    }
    append(
        c,
        TRIANGLES,
        polygon::Edges::PerPrimitive(masks),
        state,
        points,
        Some(uv),
        Some(z),
        None,
        Some(colors),
        None,
        None,
    )
}

/// Publish all triangles from one compatibility primitive as a unit. A
/// rejected triangle leaves every previously accepted packet untouched.
pub(super) fn append_legacy(c: &mut Binding, class: u32, draws: Vec<LegacyDraw>) -> Result<()> {
    if draws.is_empty() {
        return Ok(());
    }
    admit(c, draws.len())?;
    let previous = c.inputs.pending.len();
    let usage = c.inputs.budget;
    fn single<T>(points: T) -> Result<Vec<T>> {
        let mut data = Vec::new();
        data.try_reserve_exact(1).map_err(|_| OUT_OF_MEMORY)?;
        data.push(points);
        Ok(data)
    }
    let result = draws
        .into_iter()
        .try_for_each(|(edges, state, vertices, uv, colors)| {
            let z = colors.as_ref().map(|_| single([0.; 3])).transpose()?;
            append(
                c,
                class,
                polygon::Edges::Uniform(edges),
                state,
                single(vertices)?,
                uv.map(single).transpose()?,
                z,
                None,
                colors.map(single).transpose()?,
                None,
                None,
            )
        });
    if result.is_err() {
        c.inputs.pending.truncate(previous);
        c.inputs.budget = usage;
    }
    result
}

/// Bounds describe the raw indices before base-vertex addition. They are
/// a hint, never authorization to read outside an index or vertex buffer.
struct IndexRange {
    start: u32,
    end: u32,
    with_base: bool,
}

struct Draw {
    first: i32,
    count: i32,
    index: Option<(usize, usize)>,
    instances: i32,
    base: i32,
}

/// # Safety
/// Client indices and enabled client arrays, where allowed by the active
/// profile, are readable through return for the requested vertices.
unsafe fn draw(
    mode: u32,
    first: i32,
    count: i32,
    index: Option<(usize, usize)>,
    instances: Option<i32>,
    base: i32,
    range: Option<IndexRange>,
) {
    command(|c| {
        // Compatibility display lists forbid the instanced commands,
        // even when the supplied instance count is one.
        if instances.is_some() && c.legacy.compiling() {
            return Err(INVALID_OPERATION);
        }
        if let Some(bounds) = range {
            // The 3.1 compatibility profile has DrawRangeElements but
            // does not advertise ARB_draw_elements_base_vertex.
            if bounds.with_base && c.compatibility {
                return Err(INVALID_OPERATION);
            }
            if bounds.end < bounds.start {
                return Err(INVALID_VALUE);
            }
        }
        let draw = Draw {
            first,
            count,
            index,
            instances: instances.unwrap_or(1),
            base,
        };
        // SAFETY: the call retains all client storage during capture.
        unsafe { draw.record(c, mode) }
    })
}

impl Draw {
    /// # Safety
    /// Every client stream selected by this draw stays readable until return.
    unsafe fn record(self, c: &mut Binding, mode: u32) -> Result<()> {
        let Self {
            first,
            count,
            index,
            instances,
            base,
        } = self;
        if pending_indirect(c) {
            return Err(INVALID_OPERATION);
        }
        if first < 0 || count < 0 || instances < 0 {
            return Err(INVALID_VALUE);
        }
        // Feedback and geometry can submit before a deferred color pass.
        // Neither may overtake the preceding desktop timer marker.
        c.inputs.queries.finish_timers()?;
        if c.compatibility && c.current() == 0 {
            // SAFETY: same client array lifetime as the programmable draw.
            return unsafe {
                vao::conventional::draw(
                    c,
                    mode,
                    first as usize,
                    count as usize,
                    index,
                    instances as usize,
                    base,
                )
            };
        }
        let count = count as usize;
        let instances = instances as usize;
        let restart =
            index.is_some_and(|(_, width)| c.inputs.feedback.restart(c.client, width).is_some());
        let (class, width, primitives) = match mode {
            0 => (0, 1, count),
            1 => (1, 2, count / 2),
            2 => (1, 2, if count >= 2 { count } else { 0 }),
            3 => (1, 2, count.saturating_sub(1)),
            TRIANGLES => (TRIANGLES, 3, count / 3),
            PATCHES if c.client == Client::Es => (
                PATCHES,
                c.patch_vertices as usize,
                count / c.patch_vertices as usize,
            ),
            5 | 6 => (TRIANGLES, 3, count.saturating_sub(2)),
            7 if c.compatibility => (TRIANGLES, 3, count / 4 * 2),
            8 if c.compatibility => (TRIANGLES, 3, (count / 2).saturating_sub(1) * 2),
            9 if c.compatibility => (TRIANGLES, 3, count.saturating_sub(2)),
            _ => return Err(INVALID_ENUM),
        };
        let discard = c.inputs.discard();
        vao::require(c)?;
        c.validate_blend()?;
        let geometry = c.geometry();
        if geometry.as_ref().is_some_and(|g| g.patches.is_some()) != (mode == PATCHES)
            || mode != PATCHES
                && geometry
                    .as_ref()
                    .and_then(|g| g.shader.as_ref())
                    .is_some_and(|s| s.input_vertices as usize != width)
        {
            return Err(INVALID_OPERATION);
        }
        c.inputs
            .feedback
            .validate_mode(geometry.as_ref().map_or(class, |g| g.output_class()))?;
        if primitives == 0 || instances == 0 {
            return c.inputs.vaos.validate_empty_draw(index.is_some());
        }
        let count = if !restart && matches!(mode, 1 | TRIANGLES | PATCHES) {
            primitives * width
        } else {
            count
        };
        let maximum = primitives.checked_mul(instances).ok_or(OUT_OF_MEMORY)?;
        if count > g31_linux::MAX_FEEDBACK_VERTICES
            || maximum.saturating_mul(width) > g31_linux::MAX_FEEDBACK_VERTICES
        {
            return Err(OUT_OF_MEMORY);
        }
        if !discard {
            admit(c, if restart { 0 } else { maximum })?;
        } else if lost(c) {
            return Err(0x507);
        }
        let state = if discard {
            c.record_discard()?
        } else {
            c.record()?
        };
        if !discard && state.program.vertex_only() {
            return Err(INVALID_OPERATION);
        }
        let dense = state.program.four_attributes().is_some();
        if dense
            && (mode != TRIANGLES
                || geometry.is_some()
                || c.raster.polygon_mode()
                || c.inputs.feedback_running())
        {
            return Err(INVALID_OPERATION);
        }
        let flat = state.program.flat_integer_attribute().is_some();
        if flat
            && (!matches!(mode, TRIANGLES | 5 | 6)
                || geometry.is_some()
                || discard
                || c.raster.polygon_mode()
                || c.inputs.feedback_running()
                || !state.program.buffer_sampler()
                || state.program.position_components() != 2)
        {
            return Err(INVALID_OPERATION);
        }
        let rotations = if matches!(mode, 5 | 6) && c.raster.first_provoking() && !discard {
            primitives.div_ceil(size_of::<usize>())
        } else {
            0
        };
        let scratch = count
            + rotations
            + if mode != TRIANGLES || restart {
                primitives * width
            } else {
                0
            };
        if !discard && !restart && mode != PATCHES {
            c.inputs.check_draw(&state, maximum, scratch)?
        }
        if dense
            && mode == TRIANGLES
            && !discard
            && !restart
            && geometry.is_none()
            && !c.inputs.feedback_running()
            && c.indexed_lists
            && let Some(idx_spec) = index
            && instances >= 2
            && let Some(capture) =
                indexed::try_cached(c, &state, idx_spec, count, instances, base, maximum)?
        {
            capture.enqueue(c, state)?;
            return Ok(());
        }
        let arrays = &c.inputs.vaos;
        // SAFETY: the GL client retains the indices and arrays through draw.
        let mut order = unsafe {
            vao::VertexOrder::primitives(c, mode, first as usize, count, index, instances, base)?
        };
        let total = order.indices.len() * order.instances;
        if total == 0 {
            return Ok(());
        }
        if let Some(gs) = geometry {
            c.inputs
                .check_capture(total, order.indices.len(), scratch)?;
            // SAFETY: each enabled attribute remains readable through Draw.
            let vertices = unsafe { arrays.vertices(&order, &state)? };
            return geometry::draw(c, gs, state, &vertices, instances, discard);
        }
        let plan = c.inputs.feedback.plan(class, total, &state.program)?;
        if discard {
            c.inputs
                .check_capture(total, order.indices.len(), scratch)?;
            // SAFETY: the same borrow covers point, line and triangle streams.
            let vertices = unsafe { arrays.vertices(&order, &state)? };
            return c
                .inputs
                .captured(c.frames.device.as_ref(), plan, Some((&state, &vertices)));
        }
        let n = total / width;
        let work = order.indices.len()
            + rotations
            + plan.vertices * size_of::<g31_linux::Vertex>() / size_of::<usize>();
        c.inputs.check_draw(&state, n, scratch.max(work))?;
        if dense
            && index.is_some()
            && !restart
            && c.indexed_lists
            && let Some(capture) =
                indexed::capture(c, &state, &order, index.unwrap(), count, base, n)?
        {
            let old = c.inputs.budget;
            capture.enqueue(c, state)?;
            return Self::complete(c, old, plan, &order, n / instances);
        }
        let [position, texture, color, integer] = state.locations.map(usize::from);
        let has_position = state.program.active_attribute().is_some();
        let mut flat_integer = None;
        let (vertices, position_z, position_w) = match state.program.position_components() {
            2 if flat && has_position => {
                // SAFETY: the draw retains the source arrays until capture completes.
                let (xy, words) = unsafe { arrays.gather_flat(position, integer, &order)? };
                flat_integer = Some(words);
                (xy, None, None)
            }
            2 if flat => {
                // SAFETY: only the active integer attribute is read.
                flat_integer = Some(unsafe { arrays.gather_integer::<1>(integer, &order, true)? });
                (zeros(n)?, None, None)
            }
            2 if has_position => (unsafe { arrays.gather(position, &order)? }, None, None),
            2 => (zeros(n)?, None, None),
            width @ (3 | 4) if has_position => {
                // Keep XY packed for the existing triangle encoding. Capture
                // XYZW in one read so VBO updates cannot split a position.
                let mut z = Vec::new();
                z.try_reserve_exact(n).map_err(|_| OUT_OF_MEMORY)?;
                let mut w = (width == 4).then(Vec::new);
                if let Some(w) = &mut w {
                    w.try_reserve_exact(n).map_err(|_| OUT_OF_MEMORY)?;
                }
                let xy = unsafe {
                    arrays.gather_with(
                        position,
                        state.program.active_attribute()
                            == Some(g31_compiler::graphics::COMPAT_VERTEX),
                        &order,
                        |triangle| {
                            z.push(triangle.map(|[_, _, z, _]| z));
                            if let Some(w) = &mut w {
                                w.push(triangle.map(|[_, _, _, w]| w));
                            }
                            triangle.map(|[x, y, _, _]| [x, y])
                        },
                    )?
                };
                (xy, Some(z), w)
            }
            3 => (zeros(n)?, Some(zeros(n)?), None),
            4 => {
                let mut w = zeros(n)?;
                w.fill([1.; 3]);
                (zeros(n)?, Some(zeros(n)?), Some(w))
            }
            _ => return Err(INVALID_OPERATION),
        };
        let uv = state
            .program
            .uv_attribute()
            .map(|_| unsafe { arrays.gather(texture, &order) })
            .transpose()?;
        let colors = state
            .program
            .color_attribute()
            .map(|_| unsafe { arrays.gather(color, &order) })
            .transpose()?;
        let extra = if dense {
            // One allocation per packet. Each triangle can then borrow all
            // three arrays with one pointer, even in the deferred MRT path.
            // SAFETY: the VAO is pinned through the draw. Reusing the same
            // element order gives each attribute exactly one row per triangle.
            let mut data = unsafe {
                arrays.gather_with(texture, false, &order, |rows| {
                    [
                        rows.map(|[x, y, z, _]| [x, y, z, 1.]),
                        [[0.; 4]; 3],
                        [[0.; 4]; 3],
                    ]
                })?
            };
            for (slot, location) in [(1, color), (2, integer)] {
                let mut dst = data.iter_mut();
                // SAFETY: same VAO and order. A unit result avoids a second
                // allocation while accessing the buffers one at a time.
                unsafe {
                    arrays.gather_with(location, false, &order, |rows| {
                        dst.next().expect("identical vertex order")[slot] = rows;
                    })?
                };
            }
            Some(data)
        } else {
            None
        };
        let old = c.inputs.budget;
        let edges = if order.boundary.is_empty() {
            polygon::Edges::Uniform(7)
        } else {
            polygon::Edges::PerPrimitive(std::mem::take(&mut order.boundary))
        };
        append(
            c,
            class,
            edges,
            state,
            vertices,
            uv,
            position_z,
            position_w,
            colors,
            flat_integer,
            extra,
        )?;
        Self::complete(c, old, plan, &order, n / instances)
    }

    fn complete(
        c: &mut Binding,
        old: budget::Usage,
        plan: feedback::Capture,
        order: &vao::VertexOrder,
        per_instance: usize,
    ) -> Result<()> {
        let outcome = c.inputs.captured(c.frames.device.as_ref(), plan, None);
        if outcome.is_err() {
            c.inputs.pending.pop();
            c.inputs.budget = old;
        } else if let Some(packet) = c.inputs.pending.last_mut() {
            packet.per_instance = per_instance;
            order.prepare_raster(packet)
        }
        outcome
    }
}

fn zeros<T: Default>(n: usize) -> Result<Vec<T>> {
    let mut data = Vec::new();
    data.try_reserve_exact(n).map_err(|_| OUT_OF_MEMORY)?;
    data.resize_with(n, T::default);
    Ok(data)
}

unsafe extern "C" fn arrays(mode: u32, first: i32, count: i32) {
    // SAFETY: GL draw entry points require readable client arrays.
    unsafe { draw(mode, first, count, None, None, 0, None) }
}
unsafe extern "C" fn instanced_arrays(mode: u32, first: i32, count: i32, instances: i32) {
    unsafe { draw(mode, first, count, None, Some(instances), 0, None) }
}
fn index_width(ty: u32) -> Result<usize> {
    match ty {
        0x1401 => Ok(1),
        0x1403 => Ok(2),
        0x1405 => Ok(4),
        _ => Err(INVALID_ENUM),
    }
}
unsafe fn indexed(
    mode: u32,
    count: i32,
    ty: u32,
    offset: *const c_void,
    instances: Option<i32>,
    base: i32,
    range: Option<IndexRange>,
) {
    let bytes = match index_width(ty) {
        Ok(width) => width,
        Err(e) => return super::dispatch::record_error(e),
    };
    // SAFETY: the GL caller supplies valid client indices and attributes
    // when the active VAO does not supply corresponding buffer bindings.
    unsafe {
        draw(
            mode,
            0,
            count,
            Some((offset as usize, bytes)),
            instances,
            base,
            range,
        )
    }
}
unsafe extern "C" fn elements(mode: u32, count: i32, ty: u32, offset: *const c_void) {
    unsafe { indexed(mode, count, ty, offset, None, 0, None) }
}
unsafe extern "C" fn base_elements(
    mode: u32,
    count: i32,
    ty: u32,
    offset: *const c_void,
    base: i32,
) {
    unsafe { indexed(mode, count, ty, offset, None, base, None) }
}

unsafe extern "C" fn range_elements(
    mode: u32,
    start: u32,
    end: u32,
    count: i32,
    ty: u32,
    offset: *const c_void,
) {
    let range = IndexRange {
        start,
        end,
        with_base: false,
    };
    // SAFETY: the same client storage contract applies as to DrawElements.
    unsafe { indexed(mode, count, ty, offset, None, 0, Some(range)) }
}

unsafe extern "C" fn range_base_elements(
    mode: u32,
    start: u32,
    end: u32,
    count: i32,
    ty: u32,
    offset: *const c_void,
    base: i32,
) {
    let range = IndexRange {
        start,
        end,
        with_base: true,
    };
    // SAFETY: the original index stream is borrowed only through this call.
    unsafe { indexed(mode, count, ty, offset, None, base, Some(range)) }
}
unsafe extern "C" fn instanced_elements(
    mode: u32,
    count: i32,
    ty: u32,
    offset: *const c_void,
    instances: i32,
) {
    unsafe { indexed(mode, count, ty, offset, Some(instances), 0, None) }
}
unsafe extern "C" fn instanced_base_elements(
    mode: u32,
    count: i32,
    ty: u32,
    offset: *const c_void,
    instances: i32,
    base: i32,
) {
    unsafe { indexed(mode, count, ty, offset, Some(instances), base, None) }
}

/// A pass boundary is part of the deferred stream. Both window surfaces
/// and user FBOs can keep recording without forcing a CPU wait here.
extern "C" fn blend_barrier() {
    current(|c| {
        if c.client != Client::Es || c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        if lost(c) {
            return Err(0x507);
        }
        if pending_indirect(c) {
            return Err(INVALID_OPERATION);
        }
        if has_work(c) {
            c.inputs.push_barrier()?
        }
        Ok(())
    })
}

pub(super) extern "C" fn begin(color: u32) {
    current(|c| {
        if c.inputs.submission_failed || pending_indirect(c) {
            return Err(INVALID_OPERATION);
        }
        if c.inputs.observed() {
            return Err(INVALID_OPERATION);
        }
        c.inputs.discard_packets();
        c.inputs.clear = Some(color);
        c.inputs.load_dirty = false;
        Ok(())
    })
}
pub(super) extern "C" fn configure(w: u32, h: u32, depth_stencil: bool) {
    current(|c| {
        if c.inputs.has_work() {
            return Err(INVALID_OPERATION);
        }
        c.frames.default_zs = depth_stencil;
        c.frames.default_stencil_dirty = false;
        c.raster.initialize(w, h);
        c.inputs.depth = 1.;
        c.inputs.stencil = 0;
        Ok(())
    })
}
pub(super) extern "C" fn clear_mask(mask: u32, color: u32) -> u32 {
    current(|c| Ok(clear_bound(c, mask, color, c.raster).err().unwrap_or(0)))
}

/// Record a clear while holding the binding. Per-command overrides are
/// stored in the packet without changing the context's glClear values.
pub(super) fn clear_bound(
    c: &mut Binding,
    mask: u32,
    color: u32,
    state: super::raster::State,
) -> Result<()> {
    if c.legacy.in_begin() || c.inputs.submission_failed || pending_indirect(c) {
        return Err(INVALID_OPERATION);
    }
    if mask & !0x4500 != 0 {
        return Err(INVALID_VALUE);
    }
    c.frames.require_draw()?;
    if c.inputs.discard() {
        return Ok(());
    }
    let (depth, stencil) = c.frames.aspects();
    let slots = c.frames.draw_slots();
    let state = state.routed(if mask & 0x4000 != 0 { slots } else { 0 });
    let aspects = if slots != 0 { 0x4000 } else { 0 }
        | if depth { 0x100 } else { 0 }
        | if stencil { 0x400 } else { 0 };
    let zs = depth || stencil;
    let mask = mask & aspects;
    if mask == 0 || state.scissor_box().is_some_and(|r| r[2] == 0 || r[3] == 0) {
        return Ok(());
    }
    // When the default D24S8 stencil plane has never been dirtied, clearing
    // COLOR | DEPTH is bit-identical to resetting D24S8 with stencil = 0.
    // This keeps standard `glClear(COLOR | DEPTH)` frames on the fast clear
    // & packed-list path instead of falling back to per-triangle streamed ops.
    let default_clean_stencil = c.frames.default_bound()
        && c.frames.default_zs
        && !c.frames.default_stencil_dirty
        && mask == (0x4000 | 0x100)
        && state.valid_zs_clear(mask);
    if mask & 0x4000 != 0
        && state.full_clear(c.frames.all_slots())
        && !c.inputs.observed()
        && (!zs
            || (mask == aspects || default_clean_stencil)
                && state.valid_zs_clear(mask)
                && c.frames.full_zs_view())
    {
        c.inputs.clear = Some(color);
        c.inputs.load_dirty = true;
        c.inputs.reset_zs = zs;
        c.inputs.discard_packets();
        let (depth_val, stencil_val) = state.ds_clear();
        (c.inputs.depth, c.inputs.stencil) = if default_clean_stencil {
            (depth_val, 0)
        } else {
            (depth_val, stencil_val)
        };
        if c.frames.default_bound() && mask & 0x400 != 0 {
            c.frames.default_stencil_dirty = stencil_val != 0;
        }
        return Ok(());
    }
    let rgba = color.to_le_bytes();
    // Exclude fully masked clears before charging two triangles. Actual
    // storage orientation and height are applied when the packet submits.
    let patch = state.rect_clear(0, false, zs, mask, rgba)?;
    if state.written() == 0 && patch.depth.is_none() && patch.stencil.is_none() {
        return Ok(());
    }
    if c.frames.default_bound() && patch.stencil.is_some() {
        c.frames.default_stencil_dirty = true;
    }
    c.inputs.push_clear(state, mask, rgba)
}
impl Inputs {
    fn has_work(&self) -> bool {
        // EGL, GLX and FBO flushes use !pending() as a success shortcut.
        // A failed prefix must keep blocking that shortcut until teardown.
        self.submission_failed
            || self.flight.is_some()
            || self.load_dirty
            || self.gpu_draw.is_some()
            || !self.pending.is_empty()
            || !self.clears.is_empty()
    }

    fn prepare_arrays(&self, ops: usize, mesh: bool, trace: bool, arrays: bool) -> bool {
        // The original packet already has one program, uniform bank,
        // texture binding and raster state for all its primitives.
        let release = !cfg!(any(test, debug_assertions));
        if release && !self.pending.is_empty() {
            return self
                .triangle_runs(ops, &mut [0; g31_linux::MAX_PACKED_DRAWS], mesh)
                .is_some();
        }
        let scissored = release
            && !self.pending.is_empty()
            && self
                .pending
                .iter()
                .all(|p| p.raster.scissor_box().is_some());
        let pass_cap = if scissored {
            g31_linux::MAX_PACKED_DRAWS * g31_linux::MAX_PACKED_TRIANGLES
        } else {
            g31_linux::MAX_PACKED_PASS_TRIANGLES
        };
        let textured = || {
            arrays
                && (g31_linux::MAX_PACKED_TRIANGLES..=pass_cap).contains(&ops)
                && self
                    .pending
                    .iter()
                    .all(|p| p.state.texture.is_some() && p.state.program.uv_attribute().is_some())
        };
        (mesh && (trace || self.pending.iter().any(Packet::mesh)) || textured())
            && self
                .triangle_runs(ops, &mut [0; g31_linux::MAX_PACKED_DRAWS], mesh)
                .is_some()
    }

    // Preserve API draw boundaries. Two commands that look identical
    // can still name different generations of uniforms or texture data.
    // Only one ordinary triangle pass can use the list encoder.
    fn triangle_runs<'a>(
        &self,
        ops: usize,
        sizes: &'a mut [usize],
        enable_mesh: bool,
    ) -> Option<&'a [usize]> {
        use g31_linux::{
            MAX_MESH_PASS_TRIANGLES, MAX_PACKED_DRAWS, MAX_PACKED_PASS_TRIANGLES,
            MAX_PACKED_TRIANGLES,
        };
        let release = !cfg!(any(test, debug_assertions));
        let mesh = enable_mesh && self.pending.iter().any(Packet::mesh);
        let scissored = !mesh
            && release
            && !self.pending.is_empty()
            && self
                .pending
                .iter()
                .all(|p| p.raster.scissor_box().is_some());
        let (pass_limit, packet_limit) = if mesh || release {
            (MAX_MESH_PASS_TRIANGLES, MAX_MESH_PASS_TRIANGLES)
        } else if scissored {
            (
                MAX_PACKED_DRAWS * MAX_PACKED_TRIANGLES,
                MAX_PACKED_TRIANGLES,
            )
        } else {
            (MAX_PACKED_PASS_TRIANGLES, MAX_PACKED_TRIANGLES)
        };
        let min_tris = if release { 1 } else { 2 };
        if self.clear.is_none()
            || self.pending.is_empty()
            || !self.clears.is_empty()
            || !self.barriers.is_empty()
            || self.gpu_draw.is_some()
            || ops > pass_limit
        {
            return None;
        }
        let sizes = sizes.get_mut(..self.pending.len())?;
        let mut total = 0usize;
        for (slot, packet) in sizes.iter_mut().zip(&self.pending) {
            let n = packet.primitives();
            if !(min_tris..=packet_limit).contains(&n)
                || packet.per_instance == 0
                || !n.is_multiple_of(packet.per_instance)
                || packet.mesh() && !mesh
                || !packet.mesh() && packet.per_instance != n
                || packet.occlusion.is_some()
                || packet.generated.is_some()
                || packet.flat_integer.is_some()
                || packet.position_w.is_some()
                || packet.raster.expands()
                || packet.raster.passes() != 1
            {
                return None;
            }
            total = total.checked_add(n)?;
            *slot = n;
        }
        (total == ops).then_some(sizes)
    }

    fn observed(&self) -> bool {
        self.pending.iter().any(|p| p.occlusion.is_some())
    }

    fn submitted(&mut self, success: bool) {
        if !success {
            for q in self.pending.iter().filter_map(|p| p.occlusion.as_ref()) {
                q.mark_failed();
            }
        }
        self.discard_packets();
        self.clear = None;
        self.load_dirty = false;
        self.reset_zs = false;
        self.submission_failed |= !success;
    }
}
/// Inactive images can be sampled or busy in another context. Do not
/// convert or acquire them just because they are attached to the FBO.
pub(super) fn written_slots(c: &Binding) -> u8 {
    if let Some(packet) = &c.inputs.gpu_draw {
        // A preceding full clear still writes the single attachment.
        return if c.inputs.clear.is_some() {
            1
        } else {
            packet.written_slots()
        };
    }
    if c.inputs.clear.is_some() {
        return c.frames.all_slots();
    }
    let clears = c
        .inputs
        .clears
        .iter()
        .fold(0, |bits, (_, s, _, _)| bits | s.written());
    c.inputs
        .pending
        .iter()
        .fold(clears, |bits, p| bits | p.raster.written())
}
pub(super) fn pending_indirect(c: &Binding) -> bool {
    c.inputs.gpu_draw.is_some()
}
pub(super) fn has_work(c: &Binding) -> bool {
    c.inputs.has_work()
}
pub(super) fn lose(c: &mut Binding) {
    c.inputs.submission_failed = true;
}
pub(super) fn lost(c: &Binding) -> bool {
    c.inputs.submission_failed
}
pub(super) extern "C" fn pending() -> bool {
    current(|c| Ok(has_work(c) || handoff::pending(c)))
}
pub(super) unsafe extern "C" fn flush(
    render: Handle,
    storage: Handle,
    width: u32,
    height: u32,
    stride: u32,
    format: u32,
) -> i32 {
    // SAFETY: the caller borrows both handles for this synchronous flush.
    unsafe {
        flush_depth(
            render,
            storage,
            width,
            height,
            stride,
            format,
            std::ptr::null_mut(),
            false,
        )
    }
}
pub(super) unsafe extern "C" fn flush_depth(
    render: Handle,
    storage: Handle,
    width: u32,
    height: u32,
    stride: u32,
    format: u32,
    aux: Handle,
    preserve: bool,
) -> i32 {
    // SAFETY: the current surface lends these handles through this call.
    unsafe {
        surface(
            render, storage, width, height, stride, format, aux, preserve, true,
        )
    }
}

pub(super) unsafe extern "C" fn poll_occlusion(
    render: Handle,
    storage: Handle,
    width: u32,
    height: u32,
    stride: u32,
    format: u32,
    aux: Handle,
    preserve: bool,
) -> i32 {
    if super::framebuffer::bound(false) {
        return super::framebuffer::flush_with(false);
    }
    // SAFETY: snapshot handle contents before starting a deferred pass.
    unsafe {
        surface(
            render, storage, width, height, stride, format, aux, preserve, false,
        )
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "shared implementation of the surface ABI callbacks"
)]
unsafe fn surface(
    render: Handle,
    storage: Handle,
    width: u32,
    height: u32,
    stride: u32,
    format: u32,
    aux: Handle,
    preserve: bool,
    wait: bool,
) -> i32 {
    if let Some(code) = stream::before_flush(wait) {
        return code;
    }
    // SAFETY: the caller pins the destination and its render file through return.
    let (Some(device), Some(dst)) = (
        unsafe { render.cast::<g31_linux::Device>().as_ref() },
        unsafe { storage.cast::<g31_linux::Buffer>().as_ref() },
    ) else {
        return -1;
    };
    if !matches!(&format.to_le_bytes(), b"AB24" | b"XB24" | b"AR24" | b"XR24") {
        return g31_abi::INVALID_LAYOUT;
    }
    let target = super::framebuffer::Plane {
        samples: 0,
        buffer: dst.clone(),
        size: [width, height],
        stride,
        format,
        offset: 0,
        initialized: Arc::default(),
    };
    if width > 16384 || height > 16384 {
        return g31_abi::INVALID_LAYOUT;
    }
    // SAFETY: optional D24S8 token is kept alive by the same surface.
    let depth =
        unsafe { aux.cast::<g31_linux::Buffer>().as_ref() }.map(|b| super::framebuffer::Plane {
            samples: 0,
            buffer: b.clone(),
            stride: (width * 4).next_multiple_of(64),
            offset: 0,
            size: [width, height],
            format: 0x88f0,
            initialized: Arc::new(super::framebuffer::DepthState::new(preserve)),
        });
    let mut colors: super::framebuffer::Colors = Default::default();
    colors[0] = Some(target);
    flush_target_mode(device, &colors, depth.as_ref(), true, wait)
}
enum Flush {
    Rejected(i32),
    Streaming(gpu_draw::Running),
    Indirect(Box<gpu_draw::Submission>),
    Active {
        fence: g31_linux::Fence,
        write: Vec<g31_linux::ImageWrite>,
        depth_publish: super::framebuffer::DepthPublish,
        _reads: Vec<Option<super::texture::Prepared>>,
    },
}

impl Flush {
    // Keep both destination and sampled leases live through the last fence.
    // The retirement worker only needs the Linux device and its BOs.
    fn wait(self, depth: Option<&super::framebuffer::Plane>, lost: impl FnOnce()) -> i32 {
        match self {
            Self::Rejected(code) => code,
            Self::Streaming(stream) => {
                if stream.wait(std::time::Duration::from_secs(5)).is_err() {
                    lost();
                    -1
                } else {
                    0
                }
            }
            Self::Indirect(draw) => {
                if draw.execute().is_err() {
                    lost();
                    -1
                } else {
                    0
                }
            }
            Self::Active {
                fence,
                write,
                depth_publish,
                _reads,
            } => {
                if fence.wait(std::time::Duration::from_secs(5)).is_err() {
                    lost();
                    return -1;
                }
                if let Some(zs) = depth {
                    zs.initialized.publish(depth_publish)
                }
                for lease in write {
                    lease.complete()
                }
                0
            }
        }
    }
}

fn valid_target(device: &g31_linux::Device, dst: &super::framebuffer::Plane) -> bool {
    let [width, height] = dst.size;
    (1..=16384).contains(&width)
        && (1..=16384).contains(&height)
        && dst.stride >= width * 4
        && dst.stride.is_multiple_of(64)
        && dst.offset.is_multiple_of(64)
        && matches!(dst.samples, 0 | 4)
        && u64::from(dst.offset)
            + u64::from(height) * u64::from(dst.stride) * u64::from(dst.samples.max(1))
            <= dst.buffer.size()
        && dst.buffer.file_id() == device.id()
        && !dst.buffer.is_heap()
}

pub(super) use stream::before_flush;
pub(super) fn flush_target_mode(
    device: &g31_linux::Device,
    colors: &super::framebuffer::Colors,
    depth: Option<&super::framebuffer::Plane>,
    flip_y: bool,
    wait: bool,
) -> i32 {
    if colors
        .iter()
        .flatten()
        .any(|dst| !valid_target(device, dst))
    {
        return g31_abi::INVALID_LAYOUT;
    }
    if !wait {
        return stream::launch(device, colors, depth, flip_y);
    }
    let job = match current(|c| Ok(Some(submit_bound(c, device, colors, depth, flip_y, false)))) {
        Some(Ok(job)) => job,
        Some(Err(error)) => {
            super::dispatch::record_error(error);
            return if error == OUT_OF_MEMORY {
                g31_abi::NO_MEMORY
            } else {
                g31_abi::INVALID_LAYOUT
            };
        }
        None => return g31_abi::INVALID_LAYOUT,
    };
    // The public API releases the binding lock before the terminal wait.
    job.wait(depth, || {
        current(|c| {
            c.inputs.submission_failed = true;
            Ok(())
        })
    })
}

/// Flush from inside a current-binding operation. Do not retain shared
/// object or texture locks while preparing a pass. No path reenters current.
pub(super) fn flush_bound(
    c: &mut Binding,
    device: &g31_linux::Device,
    colors: &super::framebuffer::Colors,
    depth: Option<&super::framebuffer::Plane>,
    flip_y: bool,
) -> i32 {
    if let Some(code) = stream::before_bound(c, true) {
        return code;
    }
    if colors
        .iter()
        .flatten()
        .any(|dst| !valid_target(device, dst))
    {
        return g31_abi::INVALID_LAYOUT;
    }
    match submit_bound(c, device, colors, depth, flip_y, false) {
        Ok(job) => job.wait(depth, || c.inputs.submission_failed = true),
        Err(OUT_OF_MEMORY) => g31_abi::NO_MEMORY,
        Err(_) => g31_abi::INVALID_LAYOUT,
    }
}

pub(super) struct ChainedWrite {
    leases: Option<Vec<g31_linux::ImageWrite>>,
    pub(super) fs_wait: g31_linux::Fence,
}
impl ChainedWrite {
    pub(super) fn new(leases: Vec<g31_linux::ImageWrite>, fs_wait: g31_linux::Fence) -> Self {
        Self {
            leases: Some(leases),
            fs_wait,
        }
    }
    fn take_leases(&mut self) -> Vec<g31_linux::ImageWrite> {
        self.leases.take().unwrap_or_default()
    }
}
impl Drop for ChainedWrite {
    fn drop(&mut self) {
        if let Some(leases) = self.leases.take() {
            self.fs_wait.on_complete(move |ok| {
                if ok {
                    for lease in leases {
                        lease.complete();
                    }
                } else {
                    drop(leases);
                }
            });
        }
    }
}

fn submit_bound(
    c: &mut Binding,
    device: &g31_linux::Device,
    colors: &super::framebuffer::Colors,
    depth: Option<&super::framebuffer::Plane>,
    flip_y: bool,
    deferred: bool,
) -> Result<Flush> {
    submit_bound_with(c, device, colors, depth, flip_y, deferred, None)
}

fn submit_bound_with(
    c: &mut Binding,
    device: &g31_linux::Device,
    colors: &super::framebuffer::Colors,
    depth: Option<&super::framebuffer::Plane>,
    flip_y: bool,
    deferred: bool,
    mut chained: Option<ChainedWrite>,
) -> Result<Flush> {
    use g31_linux::{ColorLoad, MrtColor};
    let dst = colors.iter().flatten().next().ok_or(INVALID_OPERATION)?;
    let count = colors
        .iter()
        .rposition(Option::is_some)
        .ok_or(INVALID_OPERATION)?
        + 1;
    if pending_indirect(c) {
        // The Linux group, including its Keep snapshots, owns the write
        // lease. Acquiring a second one below would conflict with itself.
        return gpu_draw::take(c, device, colors, flip_y);
    }
    // The indexed pass keeps an implicit destination alpha of one for X
    // formats even when no other draw buffer is selected. In release mode,
    // fixed-function blends never read destination alpha and scanout ignores X.
    let opaque_needs_mrt = dst.opaque()
        && (cfg!(any(test, debug_assertions))
            || c.inputs.pending.iter().any(|p| {
                matches!(
                    p.blends[0],
                    g31_linux::BlendMode::Logic(_)
                        | g31_linux::BlendMode::Arithmetic(_)
                        | g31_linux::BlendMode::Advanced(_)
                )
            }));
    let multi = count > 1
        || opaque_needs_mrt
        || !c.inputs.barriers.is_empty()
        || c.inputs.pending.iter().any(|p| {
            p.generated.is_some() || p.raster.expands() || p.state.program.output_mask() & !1 != 0
        });
    let clear_rgba = |v: u32| -> [u8; 4] {
        let mut bytes = v.to_le_bytes();
        if dst.opaque() {
            bytes[3] = 255;
        }
        bytes
    };
    let target = stream::color(dst);
    let (has_depth, has_stencil) = c.frames.aspects();
    let i = &mut c.inputs;
    if i.submission_failed {
        return Ok(Flush::Rejected(-1));
    }
    let needs_bands = g31_linux::Device::needs_fragment_bands(
        dst.size,
        i.pending
            .iter()
            .map(|p| (&*p.state.program, p.primitives() * p.raster.passes())),
    );
    if (needs_bands || c.force_tile_rows) && (deferred || multi || dst.samples == 4) {
        return Err(INVALID_OPERATION);
    }
    let attached = if flip_y {
        c.frames.default_zs
    } else {
        depth.is_some()
    };
    let mut images = Vec::new();
    if images.try_reserve_exact(i.pending.len()).is_err() {
        return Ok(Flush::Rejected(g31_abi::NO_MEMORY));
    }
    let local;
    let plane = if attached {
        let p = if let Some(p) = depth {
            p
        } else {
            let Ok(p) = super::framebuffer::Plane::allocate(device, dst.size) else {
                return Ok(Flush::Rejected(g31_abi::NO_MEMORY));
            };
            local = p;
            &local
        };
        Some(p)
    } else {
        None
    };
    let (effective_reset_zs, clear_depth, clear_stencil, prior_materialized) = if i.reset_zs {
        (true, i.depth, i.stencil, false)
    } else if !flip_y && let Some(p) = depth {
        if let Some((d, s)) = p.initialized.uniform_clear() {
            (true, d, s, false)
        } else {
            (false, i.depth, i.stencil, p.initialized.is_materialized())
        }
    } else {
        (
            false,
            i.depth,
            i.stencil,
            depth.is_some_and(|p| p.initialized.is_materialized()),
        )
    };
    let elide_zs = !flip_y
        && dst.samples == 0
        && effective_reset_zs
        && i.clears.is_empty()
        && depth.is_some_and(|p| !p.buffer.is_imported())
        && i.pending.iter().all(|p| !p.raster.uses_zs());
    let ds = if elide_zs {
        None
    } else {
        plane.map(|p| g31_linux::DepthStencil {
            buffer: &p.buffer,
            stride: p.stride,
            clear_depth,
            clear_stencil,
        })
    };
    let depth_publish = if elide_zs {
        super::framebuffer::DepthPublish::UniformClear(clear_depth, clear_stencil)
    } else {
        super::framebuffer::DepthPublish::Materialized
    };
    for packet in &i.pending {
        if let Some(generation) = packet.occlusion.as_ref()
            && let Err(code) = generation.report(device)
        {
            if code == 0x507 {
                i.submission_failed = true;
                return Ok(Flush::Rejected(-1));
            }
            return Err(code);
        }
        match packet
            .state
            .texture
            .as_ref()
            .map(|s| s.prepare_draw(device, packet.state.second_texture.as_deref()))
            .transpose()
        {
            Ok(t) => images.push(t),
            Err(e) if deferred && e.kind() == std::io::ErrorKind::WouldBlock => {
                // A sampled shared image may still have a writer. No
                // command has escaped and the exact packet can retry.
                return Ok(Flush::Rejected(g31_abi::BUSY));
            }
            Err(e) => {
                return Ok(Flush::Rejected(
                    if e.kind() == std::io::ErrorKind::OutOfMemory {
                        g31_abi::NO_MEMORY
                    } else {
                        g31_abi::INVALID_LAYOUT
                    },
                ));
            }
        }
    }
    let permit = if deferred {
        match device.reserve_stream() {
            Ok(value) => Some(if multi { value } else { value.single_target() }),
            Err(_) if device.is_lost() => {
                i.submission_failed = true;
                return Ok(Flush::Rejected(-1));
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                return Ok(Flush::Rejected(g31_abi::BUSY));
            }
            Err(_) => return Err(OUT_OF_MEMORY),
        }
    } else {
        None
    };
    let prepared = if deferred {
        polygon::Prepared::plan(i, dst.size, has_depth)
    } else {
        polygon::Prepared::new(device, i, dst.size, has_depth)
    };
    let expanded = match prepared {
        Ok(sources) => sources,
        Err(0x507) => {
            i.submission_failed = true;
            return Ok(Flush::Rejected(-1));
        }
        Err(e) => return Err(e),
    };
    let layout = stream::Layout {
        multi,
        flip_y,
        attached: attached && !elide_zs,
        has_depth: has_depth && !elide_zs,
        has_stencil: has_stencil && !elide_zs,
        operations: i.operation_count(),
    };
    enum Direct<'a> {
        Lists(g31_linux::PreparedLists<'a>),
        Ordered(stream::Commands<'a>),
    }
    // Ultra-fast baked single-draw IndexedMesh path: bypasses PreparedLists,
    // Plan, and full descriptor re-encoding whenever a retired baked slot
    // already holds the static hardware descriptors and staged mesh inputs.
    if !deferred
        && !multi
        && dst.samples == 0
        && (!dst.bgra() || !cfg!(any(test, debug_assertions)))
        && !needs_bands
        && !c.force_tile_rows
        && !c.trace_lists
        && c.mesh_lists
        && c.packed_triangles
        && c.batch_pool.is_some()
        && c.batch_encoder.is_none()
        && !i.observed()
        && (ds.is_none() || effective_reset_zs)
        && let Some(clear_color) = i.clear
        && i.pending.len() == 1
        && images[0].is_none()
        && i.pending[0].raster.passes() == 1
        && let Some(indexed) = &i.pending[0].indexed
    {
        let packet = &i.pending[0];
        let state = layout.raster(packet, dst.size[1], 0)?;
        let (mut state, external) =
            polygon::state_for(packet, state, 0, 0, dst.size, layout.has_depth)?;
        if !external {
            state.uv = None;
            state.colors = None;
            state.position_z = None;
            let write = if chained.is_some() {
                Vec::new()
            } else {
                let buffers = colors
                    .iter()
                    .flatten()
                    .map(|p| &p.buffer)
                    .chain(plane.map(|z| &z.buffer));
                match super::framebuffer::acquire_writes(buffers) {
                    Ok(write) => write,
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        return Ok(Flush::Rejected(g31_abi::BUSY));
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::OutOfMemory => {
                        return Ok(Flush::Rejected(g31_abi::NO_MEMORY));
                    }
                    Err(_) => return Ok(Flush::Rejected(g31_abi::INVALID_LAYOUT)),
                }
            };
            let forward = c.forward_pixels.then(|| device.with_forward_pixel_kill());
            let dev = forward.as_ref().unwrap_or(device);
            let pooled = c.batch_pool.as_ref().map(|pool| dev.with_batch_pool(pool));
            let packed_device = pooled.as_ref().unwrap_or(dev);
            match packed_device.try_submit_indexed_fast(
                &indexed.mesh,
                &packet.state.program,
                &packet.state.values,
                state,
                target,
                u64::from(dst.offset),
                clear_rgba(clear_color),
                ds,
                chained.as_ref().map(|prev| &prev.fs_wait),
            ) {
                Ok(Some(fence)) => {
                    drop(expanded);
                    i.submitted(true);
                    let write = chained.as_mut().map_or(write, ChainedWrite::take_leases);
                    return Ok(Flush::Active {
                        fence,
                        write,
                        depth_publish,
                        _reads: images,
                    });
                }
                Ok(None) => {
                    // Cold slot miss before any GPU submission: restore the
                    // untouched leases so the standard path can acquire cleanly.
                    for lease in write {
                        lease.complete();
                    }
                }
                Err(_) => {
                    drop(expanded);
                    i.submitted(false);
                    return Ok(Flush::Rejected(-1));
                }
            }
        }
    }
    let commands = if deferred {
        None
    } else {
        let lists = if (c.mesh_lists || c.packed_arrays)
            && c.packed_triangles
            && !multi
            && dst.samples == 0
            && (!dst.bgra() || !cfg!(any(test, debug_assertions)))
            && !needs_bands
            && !c.force_tile_rows
            && (ds.is_none() || effective_reset_zs)
            && let Some(color) = i.clear
            && i.prepare_arrays(
                layout.operations,
                c.mesh_lists,
                c.trace_lists,
                c.packed_arrays,
            ) {
            layout.lists(dst.size, dst.stride, clear_rgba(color), &i.pending, &images)?
        } else {
            None
        };
        Some(match lists {
            Some(batch) => Direct::Lists(batch),
            None => {
                Direct::Ordered(layout.commands(dst, &i.pending, &i.clears, &images, &expanded)?)
            }
        })
    };
    let load = i
        .clear
        .map_or(ColorLoad::Keep, |v| ColorLoad::Clear(clear_rgba(v)));
    // Acquire only after preparing the sampled inputs. A busy alias
    // fails without waiting under the context lock or changing storage.
    // When chaining on the same local FBO via Direct::Lists, reuse the
    // predecessor's active write leases and chain JS0 on its fence instead.
    let use_chained = chained.is_some() && matches!(commands, Some(Direct::Lists(_)));
    if !use_chained && let Some(prev) = chained.take() {
        if prev
            .fs_wait
            .wait(std::time::Duration::from_secs(5))
            .is_err()
        {
            drop(prev);
            i.submission_failed = true;
            return Err(0x507);
        }
        drop(prev);
    }
    let write = if use_chained {
        Vec::new()
    } else {
        let buffers = colors
            .iter()
            .flatten()
            .map(|p| &p.buffer)
            .chain(plane.map(|z| &z.buffer));
        match super::framebuffer::acquire_writes(buffers) {
            Ok(write) => write,
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                return Ok(Flush::Rejected(g31_abi::BUSY));
            }
            Err(e) if e.kind() == std::io::ErrorKind::OutOfMemory => {
                return Ok(Flush::Rejected(g31_abi::NO_MEMORY));
            }
            Err(_) => return Ok(Flush::Rejected(g31_abi::INVALID_LAYOUT)),
        }
    };
    let restore = ds.is_some() && !effective_reset_zs && prior_materialized;
    // Use a local view. Context ownership serializes successive passes,
    // and submissions through other views of the same file stay independent.
    let threaded = c
        .batch_encoder
        .as_ref()
        .filter(|_| !deferred)
        .map(|e| device.with_batch_encoder(e));
    let device = threaded.as_ref().unwrap_or(device);
    let Some(commands) = commands else {
        let submission = stream::Submission {
            permit: permit.ok_or(INVALID_OPERATION)?,
            images,
            expanded,
            write,
            colors: colors.clone(),
            depth: if elide_zs { None } else { plane.cloned() },
            depth_state: plane.map(|p| (p.initialized.clone(), depth_publish)),
            zs: (clear_depth, clear_stencil),
            count,
            layout,
            restore,
        };
        return Ok(submission.start(device, i));
    };
    // The pool belongs to this context, not its share group. Only pass
    // the view to an entire packed submission. Ordered fallback and
    // deferred continuations still use the original device.
    let forward = (c.forward_pixels && !multi && dst.samples == 0 && !i.observed() && !restore)
        .then(|| device.with_forward_pixel_kill());
    let device = forward.as_ref().unwrap_or(device);
    let pooled = c
        .batch_pool
        .as_ref()
        .filter(|_| !multi && dst.samples == 0 && !i.observed() && !restore)
        .map(|pool| device.with_batch_pool(pool));
    let packed_device = pooled.as_ref().unwrap_or(device);
    let submitted = match commands {
        Direct::Lists(mut batch) => {
            if c.trace_lists {
                batch.trace_timestamps();
            }
            packed_device.submit_lists_after(
                batch,
                target,
                u64::from(dst.offset),
                ds,
                &[],
                chained.as_ref().map(|prev| &prev.fs_wait),
            )
        }
        Direct::Ordered(stream::Commands { ops, mrt }) => {
            if multi {
                let targets = colors.each_ref().map(|p| {
                    p.as_ref().map(|plane| MrtColor {
                        opaque: plane.opaque(),
                        target: stream::color(plane),
                        offset: u64::from(plane.offset),
                        load,
                    })
                });
                device.render_pass_streamed_mrt_ordered(
                    &targets[..count],
                    &mrt,
                    ds,
                    restore,
                    dst.samples,
                    &[],
                    &i.barriers,
                )
            } else if dst.samples == 4 {
                device.render_pass_streamed_msaa4(
                    target,
                    u64::from(dst.offset),
                    load,
                    &ops,
                    ds,
                    restore,
                    &[],
                )
            } else {
                let offset = u64::from(dst.offset);
                let mut sizes = [0; g31_linux::MAX_PACKED_DRAWS];
                let tiled = if needs_bands || c.force_tile_rows {
                    packed_device.try_render_tiled_with_limit(
                        target,
                        offset,
                        load,
                        &ops,
                        ds,
                        restore,
                        &[],
                        c.force_tile_rows,
                        c.tile_row_limit,
                    )
                } else {
                    Ok(None)
                };
                let candidate = match tiled {
                    Ok(None) if needs_bands || c.force_tile_rows => return Err(INVALID_OPERATION),
                    Ok(None)
                        if c.packed_triangles
                            && !restore
                            && (!dst.bgra() || !cfg!(any(test, debug_assertions)))
                            && let Some(runs) =
                                i.triangle_runs(ops.len(), &mut sizes, c.mesh_lists) =>
                    {
                        packed_device.try_render_packed(
                            target,
                            offset,
                            load,
                            &ops,
                            runs,
                            ds,
                            restore,
                            &[],
                        )
                    }
                    other => other,
                };
                // Only a preflight decline may replay through the per-triangle
                // path. A submit error could already have written the attachment.
                match candidate {
                    Ok(Some(fence)) => Ok(fence),
                    Ok(None) => {
                        device.render_pass_streamed(target, offset, load, &ops, ds, restore, &[])
                    }
                    Err(e) => Err(e),
                }
            }
        }
    };
    drop(expanded);
    // A submitted or uncertain batch must never be replayed. Earlier
    // allocation/validation errors leave the recorded commands intact.
    i.submitted(submitted.is_ok());
    let write = if submitted.is_ok() {
        chained.as_mut().map_or(write, ChainedWrite::take_leases)
    } else {
        write
    };
    Ok(match submitted {
        Ok(fence) => Flush::Active {
            fence,
            write,
            depth_publish,
            _reads: images,
        },
        Err(_) => Flush::Rejected(-1),
    })
}
pub(super) fn lookup(name: &[u8]) -> *const c_void {
    for entry in [feedback::lookup(name), query::lookup(name)] {
        if !entry.is_null() {
            return entry;
        }
    }
    let storage = storage::lookup(name);
    if !storage.is_null() {
        return storage;
    }
    let conventional = vao::conventional::lookup(name);
    if !conventional.is_null() {
        return conventional;
    }
    let mapped = buffer::lookup(name);
    if !mapped.is_null() {
        return mapped;
    }
    match name {
        b"glBlendBarrier" => blend_barrier as _,
        b"glGenBuffers" | b"glGenBuffersARB" => generate as _,
        b"glBindBuffer" | b"glBindBufferARB" => bind_buffer as _,
        b"glDeleteBuffers" | b"glDeleteBuffersARB" => delete as _,
        b"glIsBuffer" | b"glIsBufferARB" => is_buffer as _,
        b"glBufferData" | b"glBufferDataARB" => data as _,
        b"glBufferSubData" | b"glBufferSubDataARB" => subdata as _,
        b"glVertexAttribPointer" => attribute as _,
        b"glEnableVertexAttribArray" => enabled as _,
        b"glDisableVertexAttribArray" => disabled as _,
        b"glDrawArrays" => arrays as _,
        b"glDrawArraysIndirect" => gpu_draw::arrays as _,
        b"glDrawElementsIndirect" => gpu_draw::elements as _,
        b"glDrawElements" => elements as _,
        b"glDrawElementsBaseVertex" => base_elements as _,
        b"glDrawRangeElements" => range_elements as _,
        b"glDrawRangeElementsBaseVertex" => range_base_elements as _,
        b"glMultiDrawArrays" => multi::arrays as _,
        b"glMultiDrawElements" => multi::elements as _,
        b"glMultiDrawElementsBaseVertex" => multi::base_elements as _,
        b"glDrawArraysInstanced" | b"glDrawArraysInstancedARB" => instanced_arrays as _,
        b"glDrawElementsInstanced" | b"glDrawElementsInstancedARB" => instanced_elements as _,
        b"glDrawElementsInstancedBaseVertex" => instanced_base_elements as _,
        _ => vao::lookup(name),
    }
}

#[cfg(test)]
mod tests {
    use super::super::dispatch::table;
    use super::*;
    use std::ptr::null_mut;
    #[test]
    fn captures_interleaved_vertices_shared_with_element_indices() {
        let mut names = Names::default();
        let name = names.gen_names(1).unwrap();
        let buf = names.bind(name, false).unwrap().unwrap();
        let mut inputs = Inputs::default();
        let array = inputs.vaos.active_mut().unwrap();
        array.element = Some(buf.clone());
        let v = &mut array.attrs[0];
        v.offset = 4;
        v.stride = 12;
        v.enabled = true;
        v.buffer = Some(buf.clone());
        v.set_vec2();
        let points = [[0.0f32, 0.5], [-1.0, 0.0], [0.25, 1.0]];
        {
            let mut b = lock(&buf);
            b.resize(36).unwrap();
            b.data[..3].copy_from_slice(&[2, 1, 0]);
            for (ix, p) in points.iter().enumerate() {
                let at = 4 + ix * 12;
                b.data[at..at + 4].copy_from_slice(&p[0].to_le_bytes());
                b.data[at + 4..at + 8].copy_from_slice(&p[1].to_le_bytes());
            }
            assert_eq!(b.resize(LIMIT + 1), Err(OUT_OF_MEMORY));
            assert_eq!(b.data.len(), 36);
        }
        let captured = inputs.capture(0, 3, Some((0, 1))).unwrap();
        assert_eq!(inputs.capture(0, 3, None).unwrap(), [points]);
        assert!(inputs.capture(0, 3, Some((usize::MAX, 4))).is_err());
        lock(&buf).data.fill(0);
        inputs.forget(&buf);
        assert_eq!(captured, [[points[2], points[1], points[0]]]);
        assert!(inputs.capture(0, 3, None).is_err());
        names.buffers.remove(&name);
        drop(buf);
        assert_eq!(names.budget.load(Ordering::Acquire), 0);
    }
    #[test]
    fn rejected_bound_flush_preserves_work_without_reentering_current() {
        // SAFETY: the bound context owns only recorded, CPU-side state.
        unsafe {
            let api = &*table();
            let ctx = (api.create)(0x30a0, null_mut());
            assert!(!ctx.is_null() && (api.bind)(ctx));
            (api.configure)(8, 8, false);
            assert!(!pending());
            assert_eq!(clear_mask(0x4000, 0x0102_0304), 0);
            assert!(current(|c| {
                assert!(has_work(c));
                let code = Flush::Rejected(g31_abi::BUSY).wait(None, || {
                    c.inputs.submission_failed = true;
                });
                assert_eq!(code, g31_abi::BUSY);
                assert!(!c.inputs.submission_failed);
                assert_eq!(c.inputs.clear, Some(0x0102_0304));
                Ok(has_work(c))
            }));
            assert!(pending());
            assert!((api.unbind)(ctx));
            (api.destroy)(ctx);
        }
    }

    #[test]
    fn attachment_preservation_and_clear_order_are_immutable() {
        // SAFETY: no device is created, this only observes the sealed operations.
        unsafe {
            let t = &*table();
            let context = (t.create)(0x30a0, null_mut());
            assert!((t.bind)(context));
            (t.configure)(64, 48, true);
            assert_eq!(clear_mask(0x4500, 0xff11_2233), 0);
            assert!(pending());
            assert!(current(|c| Ok(c.inputs.reset_zs)));
            let enable: extern "C" fn(u32) =
                std::mem::transmute((t.get_proc)(c"glEnable".as_ptr()));
            let scissor: extern "C" fn(i32, i32, i32, i32) =
                std::mem::transmute((t.get_proc)(c"glScissor".as_ptr()));
            enable(0x0c11);
            scissor(2, 3, 7, 5);
            assert_eq!(clear_mask(0x4000, 0x1122_3344), 0);
            scissor(4, 8, 1, 2);
            assert_eq!(clear_mask(0x500, 0), 0);
            current(|c| {
                assert_eq!(c.inputs.clears.len(), 2);
                let (_, state, mask, color) = c.inputs.clears[0];
                let first = state.rect_clear(48, true, true, mask, color)?;
                assert_eq!(first.scissor, Some([2, 40, 7, 5]));
                assert_eq!(first.color, [0x44, 0x33, 0x22, 0x11]);
                assert_eq!(first.color_mask, 15);
                assert!(first.depth.is_none() && first.stencil.is_none());
                let (_, state, mask, color) = c.inputs.clears[1];
                let second = state.rect_clear(48, false, true, mask, color)?;
                assert_eq!(second.scissor, Some([4, 8, 1, 2]));
                assert_eq!(second.depth, Some(1.));
                assert_eq!(second.stencil, Some((0, 255)));
                assert_eq!(second.color_mask, 0);
                Ok(())
            });
            assert!((t.unbind)(context));
            (t.destroy)(context);
        }
    }

    #[test]
    fn capture_survives_deletion_and_bad_flush_does_not_eat_work() {
        // SAFETY: use the private table for the lifetime of this context.
        unsafe {
            let api = &*table();
            let ctx = (api.create)(0x30a0, null_mut());
            assert!(!ctx.is_null() && (api.bind)(ctx));
            current(|c| {
                let p;
                {
                    let mut t = lock(&c.objects);
                    p = t.new_program()?;
                    for (stage, src) in [
                        (
                            g31_compiler::graphics::Stage::Vertex,
                            include_str!("../../../compiler/tests/shaders/gradient.vert"),
                        ),
                        (
                            g31_compiler::graphics::Stage::Fragment,
                            include_str!("../../../compiler/tests/shaders/gradient.frag"),
                        ),
                    ] {
                        let s = t.new_shader(stage)?;
                        let shader = t.shader_mut(s)?;
                        shader.source = Arc::from(src);
                        shader.compile(c.client);
                        assert!(shader.compiled());
                        t.attach(p, s, c.client)?;
                    }
                }
                c.link(p)?;
                c.use_program(p)
            });
            let mut names = [0; 2];
            generate(2, names.as_mut_ptr());
            assert_eq!(is_buffer(names[0]), 0);
            let raw = [0.5f32, 0.5, -0.5, -0.5, 0.5, -0.5];
            bind_buffer(ARRAY, names[0]);
            data(ARRAY, 24, raw.as_ptr().cast(), 0x88e4);
            enabled(0);
            attribute(0, 2, 0x1406, 0, 0, null());
            bind_buffer(ELEMENT, names[1]);
            data(ELEMENT, 3, [2u8, 0, 1].as_ptr().cast(), 0x88e4);
            begin(0x12345678);
            arrays(TRIANGLES, 0, 4);
            elements(TRIANGLES, 3, 0x1401, null());
            subdata(ARRAY, 0, 24, [0u8; 24].as_ptr().cast());
            delete(2, names.as_ptr());
            assert_eq!(is_buffer(names[0]), 0);
            assert!(pending());
            assert_eq!(flush(null_mut(), null_mut(), 32, 32, 128, 0), -1);
            current(|c| {
                assert_eq!(c.inputs.pending.len(), 2);
                assert_eq!(c.inputs.pending[0].vertices[0][0], [0.5, 0.5]);
                assert_eq!(c.inputs.pending[1].vertices[0][0], [0.5, -0.5]);
                Ok(())
            });
            begin(0);
            assert!(!pending());
            assert!((api.unbind)(ctx));
            (api.destroy)(ctx);
        }
    }
}
