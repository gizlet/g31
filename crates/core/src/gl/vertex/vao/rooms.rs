//! Vertices that lie in the memory of the application.
//!
//! Programs without buffers of their own make many small draws, and the vertices
//! of all those look alike. They get places one after the other in a room, which
//! is one mesh for the GPU. No draw needs buffers and a layout of its own then,
//! and one that differs in nothing but its vertices from the draw before goes on
//! with the mesh of that one.
use super::*;
use g31_linux::{
    Device, DirectBuf, GeneralMesh, IndexType, MAX_DIRECT_BUFFERS, MeshPart, PartIndices,
    Primitive, RawAttrSpec, Reserved, Strip, UploadRing,
};
use std::ops::Range;

/// A draw with more vertices has memory of its own.
const MOST: usize = 128;
/// The same for its indices, and for those that an earlier draw needs to go on.
const MOST_INDICES: usize = 3 * MOST;
/// Vertices in the first room of a kind, and in the largest one. A room has three
/// times as many indices.
const SMALLEST: usize = 128;
const LARGEST: usize = 4096;
/// So many kinds of vertices can take turns.
const KINDS: usize = 4;

/// A draw that few vertices are enough for.
pub(in crate::gl::vertex) struct Few {
    primitive: Primitive,
    strip: Option<Strip>,
    first: usize,
    count: usize,
    /// The address and the width of the indices.
    index: Option<(usize, usize)>,
    base_vertex: i32,
}

impl Few {
    /// None if there are too many, or if a room is not made for it.
    pub fn new(
        mode: u32,
        first: usize,
        count: usize,
        index: Option<(usize, usize)>,
        base_vertex: i32,
    ) -> Option<Self> {
        let (primitive, strip) = match mode {
            0 => (Primitive::Points, None),
            1 => (Primitive::Lines, None),
            3 => (Primitive::Lines, Some(Strip::Lines)),
            4 => (Primitive::Triangles, None),
            5 => (Primitive::Triangles, Some(Strip::Triangles)),
            6 => (Primitive::Triangles, Some(Strip::Fan)),
            _ => return None,
        };
        let most = if index.is_some() { MOST_INDICES } else { MOST };
        let fits = count <= most && !(index.is_some() && strip.is_some());
        fits.then_some(Self {
            primitive,
            strip,
            first,
            count,
            index,
            base_vertex,
        })
    }
}

/// An input of the shader, as the application describes it.
struct Input {
    location: u8,
    group: u8,
    /// Bytes from the attribute that leads the group.
    offset: isize,
    stride: usize,
    size: i32,
    ty: u32,
    normalized: bool,
    integer: bool,
}

/// Attributes that lie next to each other in a vertex.
struct Group {
    /// The location of the one that the others are found from, and how many bytes the
    /// vertex has in front of it.
    lead: u8,
    before: usize,
    bytes: usize,
    stride: usize,
    /// The address of the first vertex, as far as alignment depends on it.
    skew: usize,
}

/// Draws whose vertices lie in the same way.
struct Kind {
    inputs: Vec<Input>,
    groups: Vec<Group>,
    specs: Vec<RawAttrSpec>,
    /// Vertices of the next room.
    size: usize,
    room: Option<Room>,
}

struct Room {
    device: u64,
    memory: Reserved,
    /// All of it.
    mesh: Arc<GeneralMesh>,
    /// Where each group has its first vertex, and where the indices begin.
    starts: [usize; MAX_DIRECT_BUFFERS],
    indices_at: usize,
    size: usize,
    /// Vertices and indices that are taken.
    vertices: usize,
    indices: usize,
}

#[derive(Default)]
pub(in crate::gl::vertex) struct Rooms {
    kinds: Vec<Kind>,
    last: usize,
    /// The one that gives way to the next kind.
    oldest: usize,
}

/// What has become of the vertices of a draw.
pub(in crate::gl::vertex) enum Place {
    Own(GeneralMesh),
    /// The draw before has so many more of them.
    Joined(usize),
}

impl Kind {
    /// None unless all of these inputs come from the memory of the application.
    fn of(array: &Array, locations: &[u8]) -> Option<Self> {
        struct Ends {
            lead: u8,
            start: usize,
            end: usize,
            stride: usize,
        }
        let mut all: Vec<Ends> = Vec::new();
        let mut inputs = Vec::with_capacity(locations.len());
        let mut formats = Vec::with_capacity(locations.len());
        for &location in locations {
            let attr = array.attrs.get(usize::from(location));
            let attr = attr.filter(|a| a.is_client())?;
            let (format, bytes) =
                gl_attr_to_raw_fmt(attr.ty, attr.size, attr.normalized, attr.integer)?;
            let stride = if attr.stride == 0 { bytes } else { attr.stride };
            if bytes > stride || stride > usize::from(u16::MAX) || !attr.is_aligned(stride) {
                return None;
            }
            let (start, end) = (attr.offset, attr.offset.checked_add(bytes)?);
            let beside =
                |g: &Ends| g.stride == stride && g.end.max(end) - g.start.min(start) <= stride;
            let group = match all.iter().position(beside) {
                Some(i) => {
                    all[i].start = all[i].start.min(start);
                    all[i].end = all[i].end.max(end);
                    i
                }
                None => {
                    all.push(Ends {
                        lead: location,
                        start,
                        end,
                        stride,
                    });
                    all.len() - 1
                }
            };
            let lead = array.attrs[usize::from(all[group].lead)].offset;
            inputs.push(Input {
                location,
                group: group as u8,
                offset: start.wrapping_sub(lead) as isize,
                stride: attr.stride,
                size: attr.size,
                ty: attr.ty,
                normalized: attr.normalized,
                integer: attr.integer,
            });
            formats.push((format, start, stride));
        }
        if all.len() > MAX_DIRECT_BUFFERS {
            return None;
        }
        let specs = inputs.iter().zip(formats).map(|(input, format)| {
            let (fmt, start, stride) = format;
            RawAttrSpec {
                fmt,
                buf_idx: input.group,
                offset: start - all[usize::from(input.group)].start,
                stride,
            }
        });
        let specs = specs.collect();
        let groups = all.iter().map(|g| Group {
            lead: g.lead,
            before: array.attrs[usize::from(g.lead)].offset - g.start,
            bytes: g.end - g.start,
            stride: g.stride,
            skew: g.start % 4,
        });
        Some(Self {
            groups: groups.collect(),
            inputs,
            specs,
            size: SMALLEST,
            room: None,
        })
    }

    /// Whether the arrays have such vertices for these inputs now.
    fn fits(&self, array: &Array, locations: &[u8]) -> bool {
        let mut inputs = self.inputs.iter().zip(locations);
        self.inputs.len() == locations.len()
            && inputs.all(|(input, &location)| {
                let attr = array.attrs.get(usize::from(location));
                let lead = usize::from(self.groups[usize::from(input.group)].lead);
                input.location == location
                    && attr.is_some_and(|attr| {
                        attr.is_client()
                            && attr.ty == input.ty
                            && attr.size == input.size
                            && attr.stride == input.stride
                            && attr.normalized == input.normalized
                            && attr.integer == input.integer
                            && attr.offset.wrapping_sub(array.attrs[lead].offset) as isize
                                == input.offset
                    })
            })
    }

    /// An empty room.
    fn build(&mut self, ring: &mut UploadRing, device: &Device) -> Option<&mut Room> {
        self.room = None;
        let size = self.size;
        self.size = (2 * size).min(LARGEST);
        let mut starts = [0; MAX_DIRECT_BUFFERS];
        let mut end = 0;
        for (start, group) in starts.iter_mut().zip(&self.groups) {
            *start = end + group.skew;
            end = (*start + size * group.stride).next_multiple_of(64);
        }
        let indices_at = end;
        let memory = ring.reserve(device, indices_at + 2 * 3 * size)?;
        let mut buffers = [const { None }; 8];
        buffers[0] = Some(memory.slab().clone());
        let mut places = [(
            0,
            DirectBuf {
                offset: 0,
                stride: 0,
                bytes: 0,
            },
        ); MAX_DIRECT_BUFFERS];
        for ((place, group), start) in places.iter_mut().zip(&self.groups).zip(starts) {
            place.1 = DirectBuf {
                offset: memory.start() + start as u64,
                stride: group.stride as u32,
                bytes: ((size - 1) * group.stride + group.bytes) as u32,
            };
        }
        let indices = memory.start() + indices_at as u64;
        let mesh = GeneralMesh::new_direct_dedup_ext(
            device,
            Primitive::Triangles,
            buffers,
            1,
            Some((0, indices, 3 * size, IndexType::U16)),
            places,
            [0; MAX_DIRECT_BUFFERS],
            self.groups.len(),
            &self.specs,
            size,
            1,
            None,
        )
        .ok()?
        // No job writes there.
        .with_settled((1 << self.groups.len()) - 1);
        Some(self.room.insert(Room {
            device: device.id(),
            memory,
            mesh: Arc::new(mesh),
            starts,
            indices_at,
            size,
            vertices: 0,
            indices: 0,
        }))
    }
}

/// The primitives of a draw as a list.
enum List<'a> {
    /// The vertices as they come.
    Plain,
    Strip(Strip),
    /// Indices of the application, and the smallest of them.
    Given(&'a [u8], usize, u32),
}

impl List<'_> {
    /// Indices that it has for so many vertices.
    fn len(&self, vertices: usize) -> usize {
        match self {
            Self::Plain => vertices,
            Self::Strip(strip) => strip.indices_of(vertices),
            Self::Given(bytes, width, _) => bytes.len() / width,
        }
    }
}

/// Number `i` of a list of indices with this width.
fn index(bytes: &[u8], width: usize, i: usize) -> u32 {
    let mut word = [0; 4];
    word[..width].copy_from_slice(&bytes[i * width..][..width]);
    u32::from_le_bytes(word)
}

impl Few {
    /// The vertices that it reads in the arrays, and what it makes of them.
    ///
    /// # Safety
    /// Its indices have to be readable.
    unsafe fn list<'a>(&self) -> Option<(Range<usize>, List<'a>)> {
        let Some((address, width)) = self.index else {
            let list = self.strip.map_or(List::Plain, List::Strip);
            return Some((self.first..self.first.checked_add(self.count)?, list));
        };
        if address == 0 || !matches!(width, 1 | 2 | 4) {
            return None;
        }
        // SAFETY: as the caller promised.
        let bytes = unsafe { std::slice::from_raw_parts(address as *const u8, self.count * width) };
        let all = (0..self.count).map(|i| index(bytes, width, i));
        let (low, high) = all.fold((u32::MAX, 0), |(low, high), v| (low.min(v), high.max(v)));
        let first = usize::try_from(i64::from(low) + i64::from(self.base_vertex)).ok()?;
        let count = (high.checked_sub(low)? as usize).checked_add(1)?;
        (count <= MOST).then(|| (first..first + count, List::Given(bytes, width, low)))
    }
}

impl Rooms {
    /// Brings the vertices of a draw into a room. With `before`, which is the mesh of
    /// the last draw, this one goes on with that if it can. None if the draw has to
    /// find another way, such as the first one of its kind.
    ///
    /// # Safety
    /// Arrays and indices that are not in buffers have to be readable for all
    /// vertices of the draw.
    pub unsafe fn take(
        &mut self,
        ring: &mut UploadRing,
        device: &Device,
        arrays: &Arrays,
        locations: &[u8],
        few: &Few,
        before: Option<&mut GeneralMesh>,
    ) -> Option<Place> {
        let array = arrays.active().ok()?;
        if few.index.is_some() && array.element.is_some() || buffer::any_mapped() {
            return None;
        }
        let kind = self.find(array, locations)?;
        // SAFETY: as the caller promised.
        let (range, list) = unsafe { few.list()? };
        let count = range.len();
        if count < few.primitive.vertices() {
            return None;
        }
        let plain = matches!(list, List::Plain);
        let space = |room: &Room, indices| {
            room.device == device.id()
                && room.vertices + count <= room.size
                && room.indices + indices <= 3 * room.size
        };
        // The draw before can go on if its vertices are the last ones here. It needs
        // indices if this one does.
        let joined = before.and_then(|mesh| {
            let room = kind.room.as_ref()?;
            let (vertices, indices) = mesh.place_in(&room.mesh)?;
            let list_end = room.index_offset(room.indices);
            let bare = indices.is_empty();
            let own = if bare && !plain { mesh.vertices() } else { 0 };
            let new = if bare && plain { 0 } else { list.len(count) };
            (mesh.primitive() == few.primitive
                && vertices.end == room.vertices as i64
                && (bare || indices.end == list_end)
                && own <= MOST_INDICES
                && space(room, own + new))
            .then_some((mesh, own, new))
        });
        let (mut own, mut new) = (0, if plain { 0 } else { list.len(count) });
        if let Some(joined) = &joined {
            (own, new) = (joined.1, joined.2);
        } else if !kind.room.as_ref().is_some_and(|room| space(room, new)) {
            kind.build(ring, device)?;
        }
        let Kind { groups, room, .. } = kind;
        let room = room.as_mut()?;
        let first = room.vertices;
        let written = room.memory.fill(|to| {
            for (group, start) in groups.iter().zip(room.starts) {
                let lead = array.attrs[usize::from(group.lead)].offset;
                let from = (lead - group.before).wrapping_add(range.start * group.stride);
                let bytes = (count - 1) * group.stride + group.bytes;
                // SAFETY: as the caller promised.
                let src = unsafe { std::slice::from_raw_parts(from as *const u8, bytes) };
                to.put(start + first * group.stride, src);
            }
            let mut at = room.indices_at + 2 * room.indices;
            if own != 0 {
                to.put_numbers(at, own, (first - own) as u16..first as u16);
                at += 2 * own;
            }
            if new != 0 {
                let base = first as u16;
                match list {
                    List::Plain => to.put_numbers(at, new, base..base + count as u16),
                    List::Strip(strip) => {
                        to.put_numbers(at, new, strip.indices(count).map(|v| base + v));
                    }
                    List::Given(bytes, width, low) => {
                        // Another thread can change them in the meantime.
                        let last = count as u32 - 1;
                        let all = (0..new).map(|i| index(bytes, width, i));
                        let near = all.map(|v| base + v.wrapping_sub(low).min(last) as u16);
                        to.put_numbers(at, new, near);
                    }
                }
            }
        });
        if !written {
            kind.room = None;
            return None;
        }
        let indices = PartIndices {
            offset: room.index_offset(room.indices),
            count: own + new,
            first: first as u32,
        };
        room.vertices += count;
        room.indices += own + new;
        let Some((mesh, ..)) = joined else {
            let part = MeshPart {
                primitive: few.primitive,
                by: first as i32,
                vertices: count,
                indices: (new != 0).then_some(indices),
            };
            return GeneralMesh::shifted(&room.mesh, part).map(Place::Own);
        };
        let whole = mesh.vertices() + count;
        let indices = (new != 0).then(|| PartIndices {
            offset: indices.offset - 2 * mesh.indices_len() as u64,
            count: mesh.indices_len() + own + new,
            first: (first + count - whole) as u32,
        });
        mesh.go_on(count, indices).then_some(Place::Joined(count))
    }

    /// The kind of these vertices. None if it is a new one: many programs have only one
    /// draw like that, and do not need a room.
    fn find(&mut self, array: &Array, locations: &[u8]) -> Option<&mut Kind> {
        let fits = |kind: &Kind| kind.fits(array, locations);
        if !self.kinds.get(self.last).is_some_and(fits) {
            let Some(at) = self.kinds.iter().position(fits) else {
                let kind = Kind::of(array, locations)?;
                if self.kinds.len() < KINDS {
                    self.kinds.push(kind);
                } else {
                    self.kinds[self.oldest] = kind;
                    self.oldest = (self.oldest + 1) % KINDS;
                }
                return None;
            };
            self.last = at;
        }
        self.kinds.get_mut(self.last)
    }

    /// Leave the slabs of earlier frames to the ring.
    pub fn end_frame(&mut self, ring: &UploadRing) {
        for kind in &mut self.kinds {
            let old = |room: &Room| !ring.is_active(room.memory.slab());
            if kind.room.as_ref().is_some_and(old) {
                kind.room = None;
                kind.size = (kind.size / 2).max(SMALLEST);
            }
        }
    }
}

impl Room {
    /// Where index `i` is in the slab.
    fn index_offset(&self, i: usize) -> u64 {
        self.memory.start() + (self.indices_at + 2 * i) as u64
    }
}

impl Attribute {
    /// Whether the vertices are in the memory of the application, one after the other.
    fn is_client(&self) -> bool {
        self.client
            && self.enabled
            && self.divisor == 0
            && self.buffer.is_none()
            && self.offset != 0
    }
}

impl Arrays {
    /// Whether the first input of a shader comes from the memory of the application, which
    /// only the array object without a name can have. Few draws mix those with buffers.
    pub fn reads_client(&self, locations: &[u8]) -> bool {
        let first = locations.first().filter(|_| self.bound == 0);
        let attr = first.and_then(|&at| self.zero.attrs.get(usize::from(at)));
        attr.is_some_and(Attribute::is_client)
    }
}
