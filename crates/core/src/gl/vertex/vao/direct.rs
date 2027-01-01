//! Meshes that the GPU reads from the buffers of the application, or from a
//! copy of just those bytes that the draw needs.
use super::*;
use g31_linux::{
    Buffer, Device, DirectBuf, GeneralMesh, IndexType, MAX_DIRECT_BUFFERS, MeshPart, PartIndices,
    Primitive, RawAttrFmt, RawAttrSpec, Strip,
};
use std::ops::Range;

/// Buffer objects that a mesh can refer to.
const OBJECTS: usize = 8;
/// Offsets of attributes stay below this.
const REACH: usize = u16::MAX as usize - 64;

/// Where copies of vertices and indices go.
pub(in crate::gl::vertex) struct Uploads<'a> {
    pub device: &'a g31_linux::Device,
    pub ring: &'a mut g31_linux::UploadRing,
    /// The inputs that the shader reads as integers, if this is for a draw.
    pub integers: g31_linux::Integers,
}

pub(super) struct Found {
    pub mesh: Arc<GeneralMesh>,
    /// Both triangles of a mesh that has no more, if the CPU knows them.
    pub corners: Option<XyPair>,
    /// The mesh stays right until one of its buffers changes.
    pub lasting: bool,
}

/// Which vertices a draw reads.
#[derive(Clone, Copy)]
pub(super) struct Span {
    pub first: usize,
    pub count: usize,
    pub instances: usize,
}

/// The last mesh of an array object, and what the next one can have in common
/// with it. Programs fill their buffers once and then draw one part after the
/// other, each with another texture.
#[derive(Default)]
pub(super) struct Last {
    found: Option<Box<Shared>>,
    /// Whether a mesh has come since the array object has changed.
    settled: bool,
    /// Meshes in a row that had nothing in common with the ones before.
    changes: u8,
}

struct Shared {
    mesh: Arc<GeneralMesh>,
    device: u64,
    /// The arrays of the shader's inputs.
    locations: [u8; MAX_INPUTS],
    inputs: usize,
    /// Where the mesh starts in the arrays.
    first: usize,
    /// All of the vertices in one piece with those of the mesh.
    vertices: Range<usize>,
    indices: Option<SharedIndices>,
    /// An array for each buffer with vertices, and the version of its bytes.
    stores: [(u8, u64); MAX_DIRECT_BUFFERS],
    buffers: usize,
    /// How many draws have read these buffers since then.
    uses: u32,
}

/// Indices in one piece with those of a mesh.
#[derive(Clone)]
struct SharedIndices {
    /// The address and the version of the buffer object.
    store: (usize, u64),
    /// The bytes in it, and where the GPU has the first of them.
    piece: Range<usize>,
    at: u64,
    kind: IndexType,
}

impl Last {
    /// The array object changes.
    #[inline]
    pub fn forget(&mut self) {
        self.settled = false;
        if self.found.is_some() {
            self.found = None;
        }
    }
}

struct Indices {
    buffer: Buffer,
    offset: u64,
    count: usize,
    width: IndexType,
    /// The index of the first vertex in the span.
    first: usize,
    lasting: bool,
    /// All that the GPU has beside them, if they come from a buffer object.
    beside: Option<SharedIndices>,
}

/// The vertices of two triangles, and whether the draw depends on knowing
/// where they are.
struct Corners {
    of: [usize; 6],
    needed: bool,
}

#[derive(Clone, Copy)]
enum Source<'a> {
    Store(&'a Store),
    /// Memory of the application.
    Client,
    /// Values of arrays that are disabled.
    Constants,
    /// The numbers of the vertices.
    Numbers,
}

/// Attributes that lie next to each other in one vertex.
#[derive(Clone, Copy)]
struct Group<'a> {
    source: Source<'a>,
    stride: usize,
    divisor: u32,
    /// The bytes that they take in the first vertex.
    start: usize,
    end: usize,
}

impl Group<'_> {
    /// The group with one more attribute, if it belongs there.
    fn with(self, other: Self) -> Option<Self> {
        let same = match (self.source, other.source) {
            (Source::Store(a), Source::Store(b)) => Arc::ptr_eq(a, b),
            (Source::Client, Source::Client) | (Source::Constants, Source::Constants) => true,
            _ => false,
        };
        let (start, end) = (self.start.min(other.start), self.end.max(other.end));
        let fits = end - start <= REACH && (self.stride == 0 || end - start <= self.stride);
        (same && fits && self.stride == other.stride && self.divisor == other.divisor)
            .then_some(Self { start, end, ..self })
    }

    /// Whether the bytes are not going to change with every draw.
    fn settled(&self) -> bool {
        match self.source {
            Source::Store(store) => settled(store),
            Source::Client => false,
            Source::Constants | Source::Numbers => true,
        }
    }
}

fn settled(store: &Store) -> bool {
    store.is_static.load(Ordering::Acquire) || store.version.load(Ordering::Acquire) <= 2
}

/// Buffer objects without repetitions.
#[derive(Default)]
struct Objects {
    list: [Option<Buffer>; OBJECTS],
    handles: [u32; OBJECTS],
    count: usize,
}

impl Objects {
    fn add(&mut self, buffer: Buffer) -> Option<u8> {
        let handle = buffer.handle();
        if let Some(at) = self.handles[..self.count].iter().position(|&h| h == handle) {
            return Some(at as u8);
        }
        let at = self.count;
        *self.list.get_mut(at)? = Some(buffer);
        self.handles[at] = handle;
        self.count += 1;
        Some(at as u8)
    }
}

pub(super) struct Direct<'a> {
    uploads: Uploads<'a>,
    arrays: &'a Arrays,
    array: &'a Array,
    /// Where the inputs of the shader come from.
    locations: &'a [u8],
    /// What becomes of the vertices.
    primitive: Primitive,
}

impl<'a> Direct<'a> {
    /// # Safety
    /// Arrays and indices that are not in buffers have to be readable for all
    /// vertices of the draws that follow.
    pub unsafe fn new(
        uploads: Uploads<'a>,
        arrays: &'a Arrays,
        array: &'a Array,
        locations: &'a [u8],
        primitive: Primitive,
    ) -> Self {
        Self {
            uploads,
            arrays,
            array,
            locations,
            primitive,
        }
    }

    /// Whether `vertices` are the two triangles that the CPU can look at.
    fn quad(&self, vertices: usize, instances: usize) -> bool {
        vertices == 6 && instances == 1 && self.primitive == Primitive::Triangles
    }

    /// Whether `vertices` are whole primitives, and not too many of them.
    pub fn whole(&self, vertices: usize, instances: usize) -> bool {
        let corners = self.primitive.vertices();
        let primitives = (vertices / corners).saturating_mul(instances);
        vertices.is_multiple_of(corners)
            && (1..=g31_linux::MAX_MESH_PASS_TRIANGLES).contains(&primitives)
    }

    pub fn arrays(&mut self, span: Span) -> Result<Option<Found>> {
        let corners = self.quad(span.count, span.instances).then_some(Corners {
            of: [0, 1, 2, 3, 4, 5],
            needed: false,
        });
        let found = self.mesh(span, None, corners)?;
        self.remember(span, found.as_ref(), None);
        Ok(found)
    }

    /// A strip or a fan. All of them share the indices of their primitives.
    pub fn row(&mut self, span: Span, strip: Strip, needs_corners: bool) -> Result<Option<Found>> {
        let corners = self.primitive.vertices();
        let count = corners * (span.count + 1).saturating_sub(corners);
        if !self.whole(count, span.instances) {
            return Ok(None);
        }
        let Uploads { device, ring, .. } = &mut self.uploads;
        let Some(order) = ring.order(device, strip, span.count) else {
            return Ok(None);
        };
        let indices = Indices {
            buffer: order,
            offset: 0,
            count,
            width: IndexType::U16,
            first: 0,
            lasting: true,
            beside: None,
        };
        let quad = span.count == 4 && self.quad(count, span.instances);
        let corners = quad.then_some(Corners {
            of: if strip == Strip::Fan {
                [0, 1, 2, 0, 2, 3]
            } else {
                [0, 1, 2, 2, 1, 3]
            },
            needed: needs_corners,
        });
        self.mesh(span, Some(indices), corners)
    }

    /// Lines from each vertex to the next one, and from the last one back to
    /// the first.
    pub fn closed(&mut self, span: Span) -> Result<Option<Found>> {
        let count = 2 * span.count;
        let Ok(last) = u16::try_from(span.count.wrapping_sub(1)) else {
            return Ok(None);
        };
        if last == 0 || !self.whole(count, span.instances) {
            return Ok(None);
        }
        let ends = (0..last).map(|i| [i, i + 1]).chain([[last, 0]]);
        let list: Vec<u8> = ends.flatten().flat_map(u16::to_le_bytes).collect();
        let Uploads { device, ring, .. } = &mut self.uploads;
        let Some((buffer, offset)) = ring.alloc_write(device, &list) else {
            return Ok(None);
        };
        let indices = Indices {
            buffer,
            offset,
            count,
            width: IndexType::U16,
            first: 0,
            lasting: false,
            beside: None,
        };
        self.mesh(span, Some(indices), None)
    }

    /// A strip, a fan or a loop with indices. The GPU gets a list.
    pub fn indexed_row(
        &mut self,
        (offset, width): (usize, usize),
        count: usize,
        instances: usize,
        base_vertex: i32,
        mode: u32,
        restart: Option<u32>,
    ) -> Result<Option<Found>> {
        let Some(kind) = IndexType::from_byte_width(width).filter(|_| width != 0) else {
            return Ok(None);
        };
        let Some(bytes) = count.checked_mul(width) else {
            return Ok(None);
        };
        let mut lasting = false;
        let (list, range) = if let Some(store) = &self.array.element {
            lasting = settled(store);
            let mut data = lock_raw(store);
            if data.mapping.is_some()
                || !data.writes.is_empty()
                || offset
                    .checked_add(bytes)
                    .is_none_or(|end| end > data.data.len())
            {
                return Ok(None);
            }
            data.settle(offset..offset + bytes);
            row_list(kind, &data.data[offset..offset + bytes], mode, restart)
        } else if offset != 0 {
            // SAFETY: as the caller of `new` promised.
            let slice = unsafe { std::slice::from_raw_parts(offset as *const u8, bytes) };
            row_list(kind, slice, mode, restart)
        } else {
            return Ok(None);
        };
        if !self.whole(list.len() / width, instances) {
            return Ok(None);
        }
        // To make a short one again takes less than a buffer of its own does.
        const LONG: usize = 1 << 14;
        lasting &= list.len() >= LONG;
        let Uploads { device, ring, .. } = &mut self.uploads;
        let place = if lasting {
            Buffer::with_bytes(device, &list).map(|buffer| (buffer, 0))
        } else {
            ring.alloc_write(device, &list)
        };
        let Some((buffer, at)) = place else {
            return Ok(None);
        };
        let indices = Indices {
            buffer,
            offset: at,
            count: list.len() / width,
            width: kind,
            first: 0,
            lasting,
            beside: None,
        };
        let quad = self.quad(indices.count, instances);
        let corners = first_indices(kind, &list).filter(|_| quad);
        self.indexed(indices, range, corners, instances, base_vertex)
    }

    /// Primitives with `count` indices at `offset`, each with `width` bytes.
    pub fn elements(
        &mut self,
        (offset, width): (usize, usize),
        count: usize,
        instances: usize,
        base_vertex: i32,
        hint: Option<(u32, u32)>,
        restart: Option<u32>,
    ) -> Result<Option<Found>> {
        let Some(kind) = IndexType::from_byte_width(width).filter(|_| width != 0) else {
            return Ok(None);
        };
        let Some(bytes) = count.checked_mul(width) else {
            return Ok(None);
        };
        // The caller's range can be much too large.
        let hint = hint
            .filter(|_| restart.is_none())
            .filter(|&(start, end)| end >= start && ((end - start) as usize) < 2 * count.max(8));
        let quad = self.quad(count, instances);
        let look = |slice: &[u8], known: Option<(u32, u32)>| {
            let range = known.unwrap_or_else(|| index_range(kind, slice));
            (range, quad.then(|| first_indices(kind, slice)).flatten())
        };
        let Uploads { device, ring, .. } = &mut self.uploads;
        let mut beside = None;
        let (buffer, at, lasting, (range, corners)) = if let Some(store) = &self.array.element {
            let mut data = lock_raw(store);
            if data.mapping.is_some()
                || !data.writes.is_empty()
                || !offset.is_multiple_of(width)
                || offset
                    .checked_add(bytes)
                    .is_none_or(|end| end > data.data.len())
            {
                return Ok(None);
            }
            let known = hint.or_else(|| data.index_ranges.get((offset, count, width)));
            let found = if let Some((buffer, at, cpu)) = data.find_in_ring(offset, offset + bytes) {
                if buffer.file_id() != device.id() || !at.is_multiple_of(width as u64) {
                    return Ok(None);
                }
                let seen = match (cpu, known) {
                    (Some(slice), _) => look(slice, known),
                    (None, Some(range)) => (range, None),
                    (None, None) => return Ok(None),
                };
                let found = (buffer.clone(), at, false, seen);
                data.record_hit();
                found
            } else if let Some((buffer, at)) = data.on_gpu(device, ring, offset..offset + bytes) {
                let seen = look(&data.data[offset..offset + bytes], known);
                (buffer, at, data.gpu_cache.is_some(), seen)
            } else {
                return Ok(None);
            };
            if known.is_none() {
                data.index_ranges.put((offset, count, width), found.3.0);
            }
            let piece = data.around(offset..offset + bytes);
            beside = (found.1)
                .checked_sub((offset - piece.start) as u64)
                .map(|at| SharedIndices {
                    store: (Arc::as_ptr(store) as usize, data.version),
                    piece,
                    at,
                    kind,
                });
            found
        } else if offset != 0 {
            // SAFETY: as the caller of `new` promised.
            let slice = unsafe { std::slice::from_raw_parts(offset as *const u8, bytes) };
            let seen = look(slice, hint);
            let Some((buffer, at)) = ring.alloc_write(device, slice) else {
                return Ok(None);
            };
            (buffer, at, false, seen)
        } else {
            return Ok(None);
        };
        if restart.is_some_and(|v| (range.0..=range.1).contains(&v)) {
            return Ok(None);
        }
        let indices = Indices {
            buffer,
            offset: at,
            count,
            width: kind,
            first: 0,
            lasting,
            beside,
        };
        self.indexed(indices, range, corners, instances, base_vertex)
    }

    /// Primitives whose indices are in `range`.
    fn indexed(
        &mut self,
        indices: Indices,
        range: (u32, u32),
        corners: Option<[usize; 6]>,
        instances: usize,
        base_vertex: i32,
    ) -> Result<Option<Found>> {
        let [low, high] = [range.0 as usize, range.1 as usize];
        if GeneralMesh::is_sparse(high.saturating_sub(low) + 1, indices.count, instances) {
            return Ok(None);
        }
        // A draw has at least the vertices of one primitive.
        let least = self.primitive.vertices();
        if high + 1 < low + least && (self.array.element.is_none() || self.reads_client()) {
            // The application may not have so many there.
            return Ok(None);
        }
        let first = low.min((high + 1).saturating_sub(least));
        let vertices = (high - first + 1).max(least);
        let limit = match indices.width {
            IndexType::U32 => 6 * g31_linux::MAX_MESH_PASS_TRIANGLES,
            _ => 65_536,
        };
        let start = i64::from(base_vertex) + first as i64;
        let Some(start) = usize::try_from(start).ok().filter(|_| vertices <= limit) else {
            return Ok(None);
        };
        let span = Span {
            first: start,
            count: vertices,
            instances,
        };
        let corners = corners.map(|of| Corners {
            of: of.map(|v| v.wrapping_sub(first)),
            needed: false,
        });
        let beside = indices.beside.clone();
        let found = self.mesh(span, Some(Indices { first, ..indices }), corners)?;
        self.remember(span, found.as_ref(), beside);
        Ok(found)
    }

    /// Note what a mesh can have in common with the next one.
    fn remember(&self, span: Span, found: Option<&Found>, indices: Option<SharedIndices>) {
        // Others find a mesh that lasts by all that it is made of.
        let Some(found) = found.filter(|f| !f.lasting && span.instances == 1) else {
            return;
        };
        let mut last = self.array.last.borrow_mut();
        if let Some(before) = last.found.take().filter(|b| b.uses != 0) {
            // Those draws have not counted yet.
            for &(location, _) in &before.stores[..before.buffers] {
                if let Some(store) = &self.array.attrs[usize::from(location)].buffer {
                    lock_raw(store).record_hits(before.uses);
                }
            }
        }
        // Do not spend time on it while a program fills its buffers or changes
        // the array object for every draw, but find out when that ends.
        if !std::mem::replace(&mut last.settled, true) {
            return;
        }
        let changes = last.changes;
        last.changes = changes.wrapping_add(1).max(8);
        if changes >= 8 && !changes.is_multiple_of(8) {
            return;
        }
        let mut vertices = 0..usize::MAX;
        let mut stores = [(0, 0); MAX_DIRECT_BUFFERS];
        let mut buffers = 0;
        let mut locations = [0; MAX_INPUTS];
        for (&location, known) in self.locations.iter().zip(&mut locations) {
            *known = location;
            let Some(attr) = self.array.attrs.get(usize::from(location)) else {
                return;
            };
            let (Some(store), true, 0) = (&attr.buffer, attr.enabled, attr.divisor) else {
                return;
            };
            let format = gl_attr_to_raw_fmt(attr.ty, attr.size, attr.normalized, attr.integer);
            let Some((_, size)) = format else {
                return;
            };
            let stride = if attr.stride == 0 { size } else { attr.stride };
            let start = attr.offset + span.first * stride;
            let data = lock_raw(store);
            let piece = data.around(start..start + (span.count - 1) * stride + size);
            let low = piece.start.saturating_sub(attr.offset).div_ceil(stride);
            let high = piece.end.saturating_sub(attr.offset + size) / stride + 1;
            vertices = vertices.start.max(low)..vertices.end.min(high);
            let known = |&(other, _): &(u8, u64)| {
                let other = self.array.attrs[usize::from(other)].buffer.as_ref();
                other.is_some_and(|other| Arc::ptr_eq(other, store))
            };
            if !stores[..buffers].iter().any(known) {
                let Some(free) = stores.get_mut(buffers) else {
                    return;
                };
                *free = (location, data.version);
                buffers += 1;
            }
        }
        last.found = Some(Box::new(Shared {
            mesh: found.mesh.clone(),
            device: self.uploads.device.id(),
            locations,
            inputs: self.locations.len(),
            first: span.first,
            vertices,
            indices,
            stores,
            buffers,
            uses: 0,
        }));
    }

    /// Whether neither the indices nor the vertices are going to change with
    /// every draw.
    pub fn settled(&self) -> bool {
        let attrs = self.locations.iter().map(|&at| usize::from(at));
        self.array.element.as_ref().is_some_and(settled)
            && attrs.into_iter().all(|at| {
                let attr = self.array.attrs.get(at).filter(|a| a.enabled);
                attr.is_none_or(|a| a.buffer.as_ref().is_some_and(settled))
            })
    }

    /// Whether some vertices are in memory of the application.
    fn reads_client(&self) -> bool {
        let attrs = &self.array.attrs;
        self.locations.iter().any(|&at| {
            attrs
                .get(usize::from(at))
                .is_some_and(|a| a.enabled && a.client)
        })
    }

    fn mesh(
        &mut self,
        span: Span,
        indices: Option<Indices>,
        corners: Option<Corners>,
    ) -> Result<Option<Found>> {
        let mut groups: [Option<Group<'a>>; MAX_DIRECT_BUFFERS] = [None; MAX_DIRECT_BUFFERS];
        let mut used = 0;
        let mut constants = [[0; 16]; MAX_INPUTS];
        let mut constant_count = 0;
        // The format, the group and the first byte of each input.
        let mut inputs = [(RawAttrFmt::F32_4, 0, 0); MAX_INPUTS];
        for (slot, (input, &location)) in inputs.iter_mut().zip(self.locations).enumerate() {
            let location = usize::from(location);
            let attr = self.array.attrs.get(location);
            let (format, group) = if location == VERTEX_NUMBER {
                let group = Group {
                    source: Source::Numbers,
                    stride: 4,
                    divisor: 0,
                    start: 0,
                    end: 4,
                };
                (RawAttrFmt::F32_1, group)
            } else if let Some(attr) = attr.filter(|a| a.enabled) {
                if span.instances == 1 && attr.divisor != 0 {
                    return Ok(None);
                }
                let Attribute { ty, size, .. } = *attr;
                let format = gl_attr_to_raw_fmt(ty, size, attr.normalized, attr.integer);
                let Some((format, bytes)) = format else {
                    return Ok(None);
                };
                let source = match &attr.buffer {
                    Some(store) => Source::Store(store),
                    None if attr.client && attr.offset != 0 => Source::Client,
                    None => return Ok(None),
                };
                let stride = if attr.stride == 0 { bytes } else { attr.stride };
                let Some(end) = attr.offset.checked_add(bytes) else {
                    return Ok(None);
                };
                if bytes > stride || stride > usize::from(u16::MAX) || !attr.is_aligned(stride) {
                    return Ok(None);
                }
                // The GPU counts in vertices, which a large one would exceed.
                let instances = u32::try_from(span.instances).unwrap_or(u32::MAX);
                let group = Group {
                    source,
                    stride,
                    divisor: attr.divisor.min(instances),
                    start: attr.offset,
                    end,
                };
                (format, group)
            } else {
                let value = self.arrays.values.get(location).ok_or(INVALID_VALUE)?;
                let words = if self.uploads.integers.contains(slot) {
                    value.words()
                } else {
                    let value = value.floats();
                    if value.iter().any(|v| !v.is_finite()) {
                        return Ok(None);
                    }
                    value.map(f32::to_bits)
                };
                let start = 16 * constant_count;
                constants[constant_count] = words
                    .map(u32::to_le_bytes)
                    .as_flattened()
                    .try_into()
                    .unwrap();
                constant_count += 1;
                let group = Group {
                    source: Source::Constants,
                    stride: 0,
                    divisor: 0,
                    start,
                    end: start + 16,
                };
                (RawAttrFmt::F32_4, group)
            };
            let known = groups[..used].iter_mut().flatten().enumerate();
            let mut place = None;
            for (i, g) in known {
                if let Some(both) = g.with(group) {
                    *g = both;
                    place = Some(i);
                    break;
                }
            }
            let at = place.unwrap_or(used);
            if at == used {
                let Some(free) = groups.get_mut(at) else {
                    return Ok(None);
                };
                *free = Some(group);
                used += 1;
            }
            *input = (format, at, group.start);
        }
        // Constants are copied for each draw. Triangles that do not change can
        // be packed together with them once.
        if constant_count != 0
            && self.primitive == Primitive::Triangles
            && groups[..used].iter().flatten().all(Group::settled)
        {
            return Ok(None);
        }
        let mut objects = Objects::default();
        let mut lasting = constant_count == 0;
        let index = indices.as_ref().map(|i| {
            lasting &= i.lasting;
            let slot = objects
                .add(i.buffer.clone())
                .expect("the first one has room");
            (slot, i.offset, i.count, i.width)
        });
        let mut places = [(
            0,
            DirectBuf {
                offset: 0,
                stride: 0,
                bytes: 0,
            },
        ); MAX_DIRECT_BUFFERS];
        let mut divisors = [0; MAX_DIRECT_BUFFERS];
        let mut settled = (1 << used) - 1;
        let mut found = None;
        for (i, group) in groups[..used].iter().flatten().enumerate() {
            let (first, count) = match group.divisor {
                0 => (span.first, span.count),
                d => (0, (span.instances - 1) / d as usize + 1),
            };
            let from = first
                .checked_mul(group.stride)
                .and_then(|n| n.checked_add(group.start));
            let bytes = (count - 1)
                .checked_mul(group.stride)
                .and_then(|n| n.checked_add(group.end - group.start))
                .filter(|&n| n <= u32::MAX as usize - 64);
            let (Some(from), Some(bytes)) = (from, bytes) else {
                return Ok(None);
            };
            let Some(to) = from.checked_add(bytes) else {
                return Ok(None);
            };
            // Positions are the first input.
            let look = |slice: &[u8]| {
                let c = corners
                    .as_ref()
                    .filter(|_| i == inputs[0].1 && group.divisor == 0)?;
                let offset = inputs[0].2 - group.start;
                xy_pair(slice, inputs[0].0, offset, group.stride, c.of)
            };
            let Uploads { device, ring, .. } = &mut self.uploads;
            let (buffer, at, xy) = match group.source {
                Source::Store(store) => {
                    let mut data = lock_raw(store);
                    if data.mapping.is_some() || to > data.data.len() {
                        return Ok(None);
                    }
                    if let Some((buffer, at)) = data.written_on(device, from..to) {
                        lasting = false;
                        settled &= !(1 << i);
                        (buffer, at, None)
                    } else if !data.writes.is_empty() {
                        return Ok(None);
                    } else if let Some((buffer, at, cpu)) = data.find_in_ring(from, to) {
                        if buffer.file_id() != device.id() {
                            return Ok(None);
                        }
                        let mut small = [0; 256];
                        let xy = match (cpu, small.get_mut(..bytes)) {
                            (Some(slice), _) => look(slice),
                            (None, Some(small)) if corners.is_some() => {
                                buffer.read(at, small).ok().and_then(|()| look(small))
                            }
                            _ => None,
                        };
                        let found = (buffer.clone(), at, xy);
                        data.record_hit();
                        lasting = false;
                        found
                    } else if let Some((buffer, at)) = data.on_gpu(device, ring, from..to) {
                        lasting &= data.gpu_cache.is_some();
                        (buffer, at, look(&data.data[from..to]))
                    } else {
                        return Ok(None);
                    }
                }
                Source::Client => {
                    // SAFETY: as the caller of `new` promised.
                    let slice = unsafe { std::slice::from_raw_parts(from as *const u8, bytes) };
                    let Some((buffer, at)) = ring.alloc_write(device, slice) else {
                        return Ok(None);
                    };
                    lasting = false;
                    (buffer, at, look(slice))
                }
                Source::Constants => {
                    let slice = &constants.as_flattened()[..bytes];
                    let Some((buffer, at)) = ring.alloc_write(device, slice) else {
                        return Ok(None);
                    };
                    (buffer, at, None)
                }
                Source::Numbers => {
                    let Some(buffer) = ring.numbers(device, first + count) else {
                        return Ok(None);
                    };
                    (buffer, from as u64, None)
                }
            };
            if buffer.file_id() != device.id() {
                return Ok(None);
            }
            let Some(slot) = objects.add(buffer) else {
                return Ok(None);
            };
            found = found.or(xy);
            divisors[i] = group.divisor;
            places[i] = (
                slot,
                DirectBuf {
                    offset: at,
                    stride: group.stride as u32,
                    bytes: bytes as u32,
                },
            );
        }
        if found.is_none() && corners.is_some_and(|c| c.needed) {
            return Ok(None);
        }
        let specs: [RawAttrSpec; MAX_INPUTS] = std::array::from_fn(|i| {
            let (fmt, group, start) = inputs[i];
            let group = groups[group].expect("every input has one");
            RawAttrSpec {
                fmt,
                buf_idx: inputs[i].1 as u8,
                offset: start.saturating_sub(group.start),
                stride: group.stride,
            }
        });
        let first = indices.map_or(0, |i| i.first);
        let mesh = GeneralMesh::new_direct_dedup_ext(
            self.uploads.device,
            self.primitive,
            objects.list,
            objects.count,
            index,
            places,
            divisors,
            used,
            &specs[..self.locations.len()],
            span.count,
            span.instances,
            None,
        )
        .and_then(|mesh| mesh.starting_at(first as u32));
        Ok(mesh.ok().map(|mesh| Found {
            mesh: Arc::new(mesh.with_settled(settled)),
            corners: found,
            lasting,
        }))
    }
}

impl Arrays {
    /// The mesh of a list that goes on in the buffers which the last one has
    /// read. None if it takes a closer look.
    ///
    /// The span has the first vertex, the number of vertices or indices, and what
    /// the application adds to each index.
    pub(in crate::gl::vertex) fn part(
        &self,
        device: &Device,
        locations: &[u8],
        primitive: Primitive,
        index: Option<(usize, usize)>,
        (first, count, base_vertex): (usize, usize, i32),
        hint: Option<(u32, u32)>,
    ) -> Option<GeneralMesh> {
        if buffer::any_mapped() || device.is_lost() {
            return None;
        }
        let array = self.active().ok()?;
        let mut last = array.last.borrow_mut();
        let shared = last.found.as_mut()?;
        let same = |&(location, version): &(u8, u64)| {
            let store = array.attrs[usize::from(location)].buffer.as_ref();
            store.is_some_and(|store| {
                !store.dirty.load(Ordering::Acquire)
                    && store.version.load(Ordering::Acquire) == version
            })
        };
        if shared.device != device.id()
            || shared.locations[..shared.inputs] != *locations
            || !shared.stores[..shared.buffers].iter().all(same)
        {
            return None;
        }
        let (start, vertices, indices) = match index {
            None => (first, count, None),
            Some((offset, width)) => {
                let own = shared.indices.as_ref()?;
                let store = array.element.as_ref()?;
                let end = offset.checked_add(count.checked_mul(width)?)?;
                if own.kind.byte_width() != width
                    || offset & (width - 1) != 0
                    || own.store.0 != Arc::as_ptr(store) as usize
                    || offset < own.piece.start
                    || end > own.piece.end
                {
                    return None;
                }
                let (low, high) = own.range(store, (offset, count, width), hint)?;
                // A draw has at least the vertices of one primitive.
                let least = primitive.vertices();
                let low = low.min((high + 1).saturating_sub(least));
                let vertices = (high - low + 1).max(least);
                if GeneralMesh::is_sparse(vertices, count, 1) {
                    return None;
                }
                let indices = PartIndices {
                    offset: own.at + (offset - own.piece.start) as u64,
                    count,
                    first: low as u32,
                };
                let start = i64::from(base_vertex) + low as i64;
                (usize::try_from(start).ok()?, vertices, Some(indices))
            }
        };
        if start < shared.vertices.start || start.checked_add(vertices)? > shared.vertices.end {
            return None;
        }
        let part = MeshPart {
            primitive,
            by: i32::try_from(start as i64 - shared.first as i64).ok()?,
            vertices,
            indices,
        };
        let mesh = GeneralMesh::shifted(&shared.mesh, part)?;
        shared.uses += 1;
        last.changes = 0;
        Some(mesh)
    }
}

impl SharedIndices {
    /// The smallest and the largest of some indices in the piece.
    fn range(
        &self,
        store: &Store,
        of: (usize, usize, usize),
        hint: Option<(u32, u32)>,
    ) -> Option<(usize, usize)> {
        let (offset, count, _) = of;
        let mut data = lock_raw(store);
        if data.version != self.store.1 || data.mapping.is_some() || !data.writes.is_empty() {
            return None;
        }
        // The caller's range can be much too large.
        let hint =
            hint.filter(|&(low, high)| high >= low && ((high - low) as usize) < 2 * count.max(8));
        let known = hint.or_else(|| data.index_ranges.get(of));
        let range = match known {
            Some(range) => range,
            None => {
                let range = offset..offset + count * self.kind.byte_width();
                let ring = data.find_in_ring(range.start, range.end);
                let slice = match ring {
                    Some((_, _, bytes)) => bytes?,
                    // The draw that has brought the piece to the GPU has
                    // settled all of it.
                    None => data.data.get(range)?,
                };
                let found = index_range(self.kind, slice);
                data.index_ranges.put(of, found);
                found
            }
        };
        if data.has_overlays() {
            data.record_hit();
        }
        Some((range.0 as usize, range.1 as usize))
    }
}

/// What `mode` draws if its vertices are a list.
pub(in crate::gl::vertex) const fn list_of(mode: u32) -> Option<Primitive> {
    match mode {
        0 => Some(Primitive::Points),
        1 => Some(Primitive::Lines),
        4 => Some(Primitive::Triangles),
        _ => None,
    }
}

/// The vertices that a range of indices refers to.
#[derive(Clone, Copy)]
struct IndexSpan {
    /// Offset, count and width of the indices.
    of: (usize, usize, usize),
    range: (u32, u32),
    round: u32,
}

/// The smallest and the largest index in parts of a buffer. A frame can draw
/// hundreds of them, so each has one place where it can be.
#[derive(Default)]
pub(in crate::gl::vertex) struct IndexRanges {
    table: Vec<IndexSpan>,
    /// Entries of earlier rounds are gone.
    round: u32,
}

impl IndexRanges {
    const BITS: u32 = 8;

    fn place((offset, count, width): (usize, usize, usize)) -> usize {
        let key = (offset as u32 / width.max(1) as u32).wrapping_add((count as u32) << 16);
        (key.wrapping_mul(0x9e37_79b1) >> (u32::BITS - Self::BITS)) as usize
    }

    fn get(&self, of: (usize, usize, usize)) -> Option<(u32, u32)> {
        let span = self.table.get(Self::place(of))?;
        (span.round == self.round && span.of == of).then_some(span.range)
    }

    fn put(&mut self, of: (usize, usize, usize), range: (u32, u32)) {
        let span = IndexSpan {
            of,
            range,
            round: self.round,
        };
        if self.table.is_empty() {
            // No draw is empty.
            let none = IndexSpan {
                of: (0, 0, 0),
                ..span
            };
            self.table.resize(1 << Self::BITS, none);
        }
        self.table[Self::place(of)] = span;
    }

    /// The indices have changed.
    pub fn clear(&mut self) {
        if !self.table.is_empty() {
            self.round = self.round.wrapping_add(1);
        }
    }
}

/// The smallest and the largest index.
fn index_range(kind: IndexType, slice: &[u8]) -> (u32, u32) {
    match kind {
        IndexType::U8 => {
            let low = slice.iter().min().copied().unwrap_or(0);
            let high = slice.iter().max().copied().unwrap_or(0);
            (low.into(), high.into())
        }
        IndexType::U16 => {
            let (low, high) = min_max_u16_le(slice);
            (low.into(), high.into())
        }
        IndexType::U32 => {
            let values = slice
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| u32::from_le_bytes(*w));
            values.fold((u32::MAX, 0), |(low, high), v| (low.min(v), high.max(v)))
        }
        IndexType::None => (0, 0),
    }
}

/// The primitives of rows as a list, and the smallest and the largest index in
/// it. Triangles that have a vertex twice are left out.
fn row_list(
    kind: IndexType,
    slice: &[u8],
    mode: u32,
    restart: Option<u32>,
) -> (Vec<u8>, (u32, u32)) {
    /// Of strips or loops.
    fn lines<const N: usize>(
        slice: &[u8],
        closed: bool,
        restart: Option<u32>,
        number: impl Fn([u8; N]) -> u32,
    ) -> (Vec<u8>, (u32, u32)) {
        let mut list = Vec::with_capacity(2 * slice.len());
        let (mut low, mut high) = (u32::MAX, 0);
        let vertices = slice.as_chunks::<N>().0;
        for row in vertices.split(|&v| restart == Some(number(v))) {
            let [first, .., last] = row else {
                // No line has only one end.
                continue;
            };
            for ends in row.array_windows::<2>() {
                list.extend_from_slice(ends.as_flattened());
            }
            if closed {
                list.extend_from_slice([*last, *first].as_flattened());
            }
            for &vertex in row {
                low = low.min(number(vertex));
                high = high.max(number(vertex));
            }
        }
        (list, (low, high))
    }
    fn triangles<const N: usize>(
        slice: &[u8],
        fan: bool,
        restart: Option<u32>,
        number: impl Fn([u8; N]) -> u32,
    ) -> (Vec<u8>, (u32, u32)) {
        let mut list = Vec::with_capacity(3 * slice.len());
        let (mut low, mut high) = (u32::MAX, 0);
        // The last two vertices of a strip, or the first and the last one of
        // a fan.
        let mut kept = [[0; N]; 2];
        let mut count = 0;
        for &vertex in slice.as_chunks::<N>().0 {
            let value = number(vertex);
            if restart == Some(value) {
                count = 0;
                continue;
            }
            if count < 2 {
                kept[count] = vertex;
                count += 1;
                continue;
            }
            let [a, b] = kept;
            if a != b && b != vertex && a != vertex {
                let turned = !fan && count % 2 == 1;
                let triangle = if turned {
                    [b, a, vertex]
                } else {
                    [a, b, vertex]
                };
                list.extend_from_slice(triangle.as_flattened());
                for v in [number(a), number(b), value] {
                    low = low.min(v);
                    high = high.max(v);
                }
            }
            kept = if fan { [a, vertex] } else { [b, vertex] };
            count += 1;
        }
        (list, (low, high))
    }
    let byte = |[v]: [u8; 1]| v.into();
    let short = |v| u16::from_le_bytes(v).into();
    let word = u32::from_le_bytes;
    let (loops, fans) = (mode == 2, mode == 6);
    match (kind, mode) {
        (IndexType::None, _) => (Vec::new(), (0, 0)),
        (IndexType::U8, 2 | 3) => lines(slice, loops, restart, byte),
        (IndexType::U16, 2 | 3) => lines(slice, loops, restart, short),
        (IndexType::U32, 2 | 3) => lines(slice, loops, restart, word),
        (IndexType::U8, _) => triangles(slice, fans, restart, byte),
        (IndexType::U16, _) => triangles(slice, fans, restart, short),
        (IndexType::U32, _) => triangles(slice, fans, restart, word),
    }
}

fn first_indices(kind: IndexType, slice: &[u8]) -> Option<[usize; 6]> {
    let width = kind.byte_width();
    if width == 0 || slice.len() < 6 * width {
        return None;
    }
    Some(std::array::from_fn(|i| {
        let mut word = [0; 4];
        word[..width].copy_from_slice(&slice[i * width..][..width]);
        u32::from_le_bytes(word) as usize
    }))
}

/// Where two triangles are.
fn xy_pair(
    slice: &[u8],
    format: RawAttrFmt,
    offset: usize,
    stride: usize,
    vertices: [usize; 6],
) -> Option<XyPair> {
    if !matches!(
        format,
        RawAttrFmt::F32_2 | RawAttrFmt::F32_3 | RawAttrFmt::F32_4
    ) {
        return None;
    }
    let mut points = [[0.; 2]; 6];
    for (point, vertex) in points.iter_mut().zip(vertices) {
        let at = vertex.checked_mul(stride)?.checked_add(offset)?;
        let bytes = slice.get(at..at.checked_add(8)?)?;
        let (words, _) = bytes.as_chunks::<4>();
        *point = [f32::from_le_bytes(words[0]), f32::from_le_bytes(words[1])];
    }
    let [a, b, c, d, e, f] = points;
    Some([[a, b, c], [d, e, f]])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attributes_of_one_vertex_share_a_group() {
        let group = |source, start, end| Group {
            source,
            stride: 20,
            divisor: 0,
            start,
            end,
        };
        let client = |start, end| group(Source::Client, start, end);
        let both = client(1008, 1016).with(client(1000, 1008)).unwrap();
        assert_eq!((both.start, both.end), (1000, 1016));
        assert_eq!(both.with(client(1016, 1020)).unwrap().end, 1020);
        // More than a vertex apart, or read in another way.
        assert!(both.with(client(1016, 1024)).is_none());
        assert!(both.with(client(3000, 3008)).is_none());
        assert!(
            both.with(Group {
                stride: 24,
                ..client(1016, 1020)
            })
            .is_none()
        );
        assert!(
            both.with(Group {
                divisor: 1,
                ..client(1016, 1020)
            })
            .is_none()
        );
        assert!(both.with(group(Source::Constants, 1016, 1020)).is_none());
        // Constants have no stride.
        let constant = |start| Group {
            stride: 0,
            ..group(Source::Constants, start, start + 16)
        };
        let all = (1..16).fold(constant(0), |g, i| g.with(constant(16 * i)).unwrap());
        assert_eq!((all.start, all.end), (0, 256));
    }

    #[test]
    fn indices_of_every_width_give_their_range() {
        let words = [7u32, 3, 250, 9, 3, 8, 100];
        let bytes = |width: usize| -> Vec<u8> {
            words
                .iter()
                .flat_map(|w| w.to_le_bytes()[..width].to_vec())
                .collect()
        };
        for (kind, width) in [(IndexType::U8, 1), (IndexType::U16, 2), (IndexType::U32, 4)] {
            assert_eq!(index_range(kind, &bytes(width)), (3, 250));
            assert_eq!(
                first_indices(kind, &bytes(width)),
                Some([7, 3, 250, 9, 3, 8])
            );
            assert_eq!(first_indices(kind, &bytes(width)[..5 * width]), None);
        }
    }

    #[test]
    fn ranges_of_indices_are_known_until_they_change() {
        let mut ranges = IndexRanges::default();
        let of = |i: usize| (12 * i, 6 + 6 * (i % 7), 2);
        assert_eq!(ranges.get(of(3)), None);
        for i in 0..64 {
            ranges.put(of(i), (i as u32, i as u32 + 3));
            assert_eq!(ranges.get(of(i)), Some((i as u32, i as u32 + 3)));
        }
        let known = (0..64).filter(|&i| ranges.get(of(i)).is_some()).count();
        assert!(known > 48, "{known}");
        ranges.clear();
        assert!((0..64).all(|i| ranges.get(of(i)).is_none()));
        assert_eq!(ranges.get((0, 0, 0)), None);
        ranges.put(of(5), (1, 2));
        assert_eq!(ranges.get(of(5)), Some((1, 2)));
    }

    #[test]
    fn rows_with_indices_become_lists() {
        let row = |kind, words: &[u32], mode, restart| {
            let width = IndexType::byte_width(kind);
            let bytes: Vec<u8> = words
                .iter()
                .flat_map(|w| w.to_le_bytes()[..width].to_vec())
                .collect();
            let (list, range) = row_list(kind, &bytes, mode, restart);
            let list: Vec<u32> = list
                .chunks(width)
                .map(|w| w.iter().rev().fold(0, |v, &b| v << 8 | u32::from(b)))
                .collect();
            (list, range)
        };
        for (kind, end) in [
            (IndexType::U8, 0xff),
            (IndexType::U16, 0xffff),
            (IndexType::U32, u32::MAX),
        ] {
            let (list, range) = row(kind, &[7, 3, 9, 4, 5], 5, None);
            assert_eq!(list, [7, 3, 9, 9, 3, 4, 9, 4, 5]);
            assert_eq!(range, (3, 9));
            let (list, _) = row(kind, &[7, 3, 9, 4, 5], 6, None);
            assert_eq!(list, [7, 3, 9, 7, 9, 4, 7, 4, 5]);
            // Another row starts with its own winding, and one that is too
            // short has no triangle.
            let words = [1, 2, 3, 4, end, 20, 21, end, 5, 6, 7];
            let (list, range) = row(kind, &words, 5, Some(end));
            assert_eq!(list, [1, 2, 3, 3, 2, 4, 5, 6, 7]);
            assert_eq!(range, (1, 7));
            let words = [9, 1, 2, end, 20, end, end, 5, 6, end];
            let (list, range) = row(kind, &words, 3, Some(end));
            assert_eq!(list, [9, 1, 1, 2, 5, 6]);
            assert_eq!(range, (1, 9));
            // A loop of two vertices goes there and back.
            let (list, _) = row(kind, &words, 2, Some(end));
            assert_eq!(list, [9, 1, 1, 2, 2, 9, 5, 6, 6, 5]);
            // Two strips that share vertices without area.
            let (list, _) = row(kind, &[1, 2, 3, 4, 4, 5, 5, 6, 7], 5, None);
            assert_eq!(list, [1, 2, 3, 3, 2, 4, 5, 6, 7]);
            assert!(row(kind, &[1, 1, 1, 2], 5, None).0.is_empty());
            // Without a restart that index is one like any other.
            let (list, range) = row(kind, &[end, 8], 3, None);
            assert_eq!((list, range), (vec![end, 8], (8, end)));
        }
    }

    #[test]
    fn corners_are_read_at_their_vertices() {
        let vertices: Vec<u8> = (0..4 * 5u32)
            .flat_map(|i| (i as f32).to_le_bytes())
            .collect();
        let pair = |stride, offset, of| xy_pair(&vertices, RawAttrFmt::F32_2, offset, stride, of);
        let found = pair(20, 8, [0, 1, 2, 2, 1, 3]).unwrap();
        assert_eq!(found[0], [[2., 3.], [7., 8.], [12., 13.]]);
        assert_eq!(found[1], [[12., 13.], [7., 8.], [17., 18.]]);
        assert!(pair(20, 8, [0, 1, 2, 2, 1, 4]).is_none());
        assert!(pair(20, 8, [0, 1, 2, 2, 1, usize::MAX]).is_none());
        assert!(xy_pair(&vertices, RawAttrFmt::F16_2, 8, 20, [0; 6]).is_none());
    }
}
