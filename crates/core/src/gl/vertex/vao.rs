//! Vertex array objects are private to a context. Only their buffer
//! references are shared. Deleting a name detaches the *current* array,
//! preserving every inactive VAO and every other context's storage pins.
use super::*;
mod again;
pub(super) mod bindings;
pub(super) mod conventional;
mod direct;
pub(super) use direct::{IndexRanges, Uploads, list_of};
#[cfg(test)]
mod gather;
mod indexed;
use indexed::{XyPair, gl_attr_to_raw_fmt, min_max_u16_le};
mod integer;
mod rooms;
pub(super) use rooms::{Few, Place, Rooms};

const MAX: usize = super::MAX_ATTRIBS;
const CURRENT: u32 = 0x8626;
const FLOAT: u32 = 0x1406;
const HALF: u32 = 0x140b;
const FIXED: u32 = 0x140c;
const DOUBLE: u32 = 0x140a;
const SIGNED_PACKED: u32 = 0x8d9f;
const UNSIGNED_PACKED: u32 = 0x8368;
const BGRA: i32 = 0x80e1;

#[derive(Clone)]
pub(super) struct Attribute {
    pub buffer: Option<Store>,
    // An offset in a deleted buffer never becomes a client pointer.
    client: bool,
    pub enabled: bool,
    pub offset: usize,
    pub stride: usize,
    size: i32,
    ty: u32,
    normalized: bool,
    integer: bool,
    divisor: u32,
}

impl Attribute {
    /// Whether the components of all vertices start at multiples of their size. The GPU
    /// reads no others.
    fn is_aligned(&self, stride: usize) -> bool {
        let size = match self.ty {
            0x1400 | 0x1401 => 1,
            0x1402 | 0x1403 | HALF => 2,
            _ => 4usize,
        };
        (self.offset | stride).is_multiple_of(size)
    }
    pub(super) fn with_offset(&self, offset: usize) -> Self {
        Self {
            buffer: None,
            client: self.client,
            enabled: self.enabled,
            offset,
            stride: self.stride,
            size: self.size,
            ty: self.ty,
            normalized: self.normalized,
            integer: self.integer,
            divisor: self.divisor,
        }
    }
}

impl Default for Attribute {
    fn default() -> Self {
        Self {
            buffer: None,
            client: false,
            enabled: false,
            offset: 0,
            stride: 0,
            size: 4,
            ty: FLOAT,
            normalized: false,
            integer: false,
            divisor: 0,
        }
    }
}

#[derive(Default)]
pub(super) struct Array {
    pub element: Option<Store>,
    pub attrs: [Attribute; MAX],
    pub conventional: HashMap<u32, Attribute>,
    bindings: Option<Box<bindings::Bindings>>,
    mesh_cache: std::cell::RefCell<Option<indexed::CachedMesh>>,
    general_mesh_cache: std::cell::RefCell<indexed::GeneralMeshCache>,
    last_general_hit: std::cell::Cell<usize>,
    index_remap_cache: std::cell::RefCell<Vec<indexed::CachedIndexRemap>>,
    next_remap: std::cell::Cell<usize>,
    last_dyn_remap: std::cell::Cell<(usize, u64, usize, usize, usize, i32)>,
    quad_ebo_cache: std::cell::RefCell<Option<indexed::CachedQuadEbo>>,
    last: std::cell::RefCell<direct::Last>,
    again: std::cell::RefCell<again::Again>,
}

#[derive(Clone, Copy)]
enum Value {
    Initial,
    Float([f32; 4]),
    Signed([i32; 4]),
    Unsigned([u32; 4]),
}
/// Copy only current register values. Array enables and backing stores
/// are client state and must never be referenced by the server stack.
pub(in crate::gl) struct CurrentValues([Value; MAX]);
impl CurrentValues {
    pub(in crate::gl) fn save(c: &Binding) -> Self {
        Self(c.inputs.vaos.values)
    }
    pub(in crate::gl) fn restore(self, c: &mut Binding) {
        c.inputs.vaos.values = self.0;
    }
}
impl Value {
    fn floats(self) -> [f32; 4] {
        match self {
            Self::Initial => [0., 0., 0., 1.],
            Self::Float(v) => v,
            Self::Signed(v) => v.map(|x| x as f32),
            Self::Unsigned(v) => v.map(|x| x as f32),
        }
    }
    fn ints(self) -> [i32; 4] {
        match self {
            Self::Initial => [0, 0, 0, 1],
            Self::Float(v) => v.map(|x| x.round_ties_even() as i32),
            Self::Signed(v) => v,
            Self::Unsigned(v) => v.map(|x| x as i32),
        }
    }
    fn is_integer(self) -> bool {
        matches!(self, Self::Signed(_) | Self::Unsigned(_))
    }
    /// The words that an attribute of integers has.
    fn words(self) -> [u32; 4] {
        match self {
            Self::Initial => [0, 0, 0, 1],
            Self::Float(v) => v.map(f32::to_bits),
            Self::Signed(v) => v.map(|x| x as u32),
            Self::Unsigned(v) => v,
        }
    }
    /// The same bits in the lanes of floats, for a mesh that does not depend
    /// on the types of a shader. None if a float is not finite.
    fn lanes(self) -> Option<[f32; 4]> {
        match self {
            Self::Initial => Some(self.floats()),
            Self::Float(v) => v.iter().all(|v| v.is_finite()).then_some(v),
            Self::Signed(_) | Self::Unsigned(_) => Some(self.words().map(f32::from_bits)),
        }
    }
}

pub(super) struct Arrays {
    pub bound: u32,
    zero: Array,
    named: super::super::FastMap<Option<Array>>,
    cursor: u32,
    values: [Value; MAX],
}
impl Default for Arrays {
    fn default() -> Self {
        Self {
            bound: 0,
            zero: Array::default(),
            named: super::super::FastMap::default(),
            cursor: 0,
            values: [Value::Initial; MAX],
        }
    }
}

/// What an attribute at `VERTEX_NUMBER` reads.
fn vertex_number(index: usize) -> [f32; 4] {
    [index as f32, 0., 0., 1.]
}

impl Arrays {
    pub fn active(&self) -> Result<&Array> {
        if self.bound == 0 {
            return Ok(&self.zero);
        }
        self.named
            .get(&self.bound)
            .and_then(Option::as_ref)
            .ok_or(INVALID_OPERATION)
    }
    pub fn active_mut(&mut self) -> Result<&mut Array> {
        let array = if self.bound == 0 {
            &mut self.zero
        } else {
            self.named
                .get_mut(&self.bound)
                .and_then(Option::as_mut)
                .ok_or(INVALID_OPERATION)?
        };
        // Its attributes can change.
        array.last.get_mut().forget();
        array.again.get_mut().forget();
        Ok(array)
    }
    /// Array objects that a program keeps while its buffers come and go.
    fn lasting(&mut self) -> impl Iterator<Item = &mut Array> {
        let active = self.named.get_mut(&self.bound).and_then(Option::as_mut);
        [Some(&mut self.zero), active].into_iter().flatten()
    }
    /// Some buffers are gone or have other data, so that meshes with them are
    /// of no use any more.
    pub(super) fn doubt_meshes(&mut self) {
        for array in self.lasting() {
            array.general_mesh_cache.get_mut().doubt();
            array.again.get_mut().forget();
        }
    }
    /// Give back a few of these. A frame has no time for thousands.
    pub(super) fn sweep_meshes(&mut self) {
        for array in self.lasting() {
            if array.general_mesh_cache.get_mut().sweep(64) {
                array.index_remap_cache.get_mut().retain(|r| !r.is_dead());
            }
        }
    }
    fn unmapped_attributes(&self) -> Result<&Array> {
        let array = self.active()?;
        if !buffer::any_mapped() {
            return Ok(array);
        }
        // Non-persistent mappings invalidate every enabled array, including
        // locations omitted by the linked executable. Drop each lock before
        // touching another binding since stores can alias.
        for attr in array.attrs.iter().chain(array.conventional.values()) {
            if attr.enabled
                && let Some(store) = &attr.buffer
                && store.dirty.load(Ordering::Acquire)
                && lock(store).mapping.is_some()
            {
                return Err(INVALID_OPERATION);
            }
        }
        Ok(array)
    }
    /// What indirect draws ask for beyond others: an array object of the
    /// application, and a buffer for each array that it enables, even if the
    /// shader omits it.
    pub(super) fn validate_indirect(&self, indexed: bool) -> Result<()> {
        if self.bound == 0 {
            return Err(INVALID_OPERATION);
        }
        let array = self.unmapped_attributes()?;
        if array.attrs.iter().any(|v| v.enabled && v.buffer.is_none())
            || indexed && array.element.is_none()
        {
            return Err(INVALID_OPERATION);
        }
        Ok(())
    }

    pub(super) fn validate_empty_draw(&self, indexed: bool) -> Result<()> {
        // No indices will be read. Avoid syncing GPU writes to the CPU.
        let array = self.unmapped_attributes()?;
        if indexed
            && let Some(store) = &array.element
            && lock_raw(store).mapping.is_some()
        {
            return Err(INVALID_OPERATION);
        }
        Ok(())
    }
    /// Fast path for 4-vertex `GL_TRIANGLE_STRIP` draws with `float2..4`
    /// position + UV attributes (common in post-fx/bloom/blit passes). Reads
    /// both attributes in a single VBO lock (or directly from client arrays)
    /// without constructing `VertexOrder`, returning the 2 strip triangles
    /// `[[0, 1, 2], [2, 1, 3]]`.
    ///
    /// # Safety
    /// For enabled client arrays, the GL caller keeps vertices `first..first+4`
    /// readable through this draw.
    #[allow(clippy::type_complexity)]
    pub unsafe fn gather_strip4_xyuv(
        &self,
        pos_loc: usize,
        uv_loc: usize,
        first: usize,
    ) -> Result<Option<(Vec<[[f32; 2]; 3]>, Vec<[[f32; 2]; 3]>)>> {
        let array = self.unmapped_attributes()?;
        let pos = array.attrs.get(pos_loc).ok_or(INVALID_VALUE)?;
        let uv = array.attrs.get(uv_loc).ok_or(INVALID_VALUE)?;
        if !pos.enabled
            || !uv.enabled
            || pos.integer
            || uv.integer
            || pos.divisor != 0
            || uv.divisor != 0
            || pos.ty != FLOAT
            || uv.ty != FLOAT
            || !matches!(pos.size, 2..=4)
            || !matches!(uv.size, 2..=4)
        {
            return Ok(None);
        }
        let pos_eb = pos.size as usize * 4;
        let uv_eb = uv.size as usize * 4;
        let pos_stride = if pos.stride == 0 { pos_eb } else { pos.stride };
        let uv_stride = if uv.stride == 0 { uv_eb } else { uv.stride };
        let Some(last_v) = first.checked_add(3) else {
            return Err(INVALID_OPERATION);
        };
        let read_vbo_range = |bytes: &mut super::Bytes,
                              lo: usize,
                              hi: usize,
                              attr_off: usize,
                              stride: usize|
         -> Result<[[f32; 2]; 4]> {
            if hi > bytes.data.len() {
                return Err(INVALID_OPERATION);
            }
            let mut gpu_scratch = Vec::new();
            let (ov_idx, ov_base, use_scratch) = match bytes.resolve_range(lo, hi) {
                Some((oi, base)) => (oi, base, false),
                None if bytes.read_ring(lo, hi, &mut gpu_scratch) => (None, lo, true),
                None => {
                    bytes.flush_overlays();
                    (None, 0, false)
                }
            };
            let data: &[u8] = if use_scratch {
                gpu_scratch.as_slice()
            } else {
                bytes.slice_for(ov_idx)
            };
            let mut pts = [[0.0f32; 2]; 4];
            for (k, pt) in pts.iter_mut().enumerate() {
                let o = attr_off + (first + k) * stride - ov_base;
                *pt = [
                    f32::from_le_bytes(data[o..o + 4].try_into().unwrap()),
                    f32::from_le_bytes(data[o + 4..o + 8].try_into().unwrap()),
                ];
            }
            Ok(pts)
        };
        let (p, u) = match (&pos.buffer, &uv.buffer) {
            (Some(pb), Some(ub)) if Arc::ptr_eq(pb, ub) => {
                let p_lo = pos
                    .offset
                    .checked_add(first.checked_mul(pos_stride).ok_or(INVALID_OPERATION)?)
                    .ok_or(INVALID_OPERATION)?;
                let p_hi = pos
                    .offset
                    .checked_add(last_v.checked_mul(pos_stride).ok_or(INVALID_OPERATION)?)
                    .and_then(|v| v.checked_add(pos_eb))
                    .ok_or(INVALID_OPERATION)?;
                let u_lo = uv
                    .offset
                    .checked_add(first.checked_mul(uv_stride).ok_or(INVALID_OPERATION)?)
                    .ok_or(INVALID_OPERATION)?;
                let u_hi = uv
                    .offset
                    .checked_add(last_v.checked_mul(uv_stride).ok_or(INVALID_OPERATION)?)
                    .and_then(|v| v.checked_add(uv_eb))
                    .ok_or(INVALID_OPERATION)?;
                let lo = p_lo.min(u_lo);
                let hi = p_hi.max(u_hi);
                let mut bytes = storage::readable_raw(pb)?;
                if hi > bytes.data.len() {
                    return Err(INVALID_OPERATION);
                }
                let mut gpu_scratch = Vec::new();
                let (ov_idx, ov_base, use_scratch) = match bytes.resolve_range(lo, hi) {
                    Some((oi, base)) => (oi, base, false),
                    None if bytes.read_ring(lo, hi, &mut gpu_scratch) => (None, lo, true),
                    None => {
                        bytes.flush_overlays();
                        (None, 0, false)
                    }
                };
                let data: &[u8] = if use_scratch {
                    gpu_scratch.as_slice()
                } else {
                    bytes.slice_for(ov_idx)
                };
                let mut pts = [[0.0f32; 2]; 4];
                let mut uvs = [[0.0f32; 2]; 4];
                for k in 0..4 {
                    let po = pos.offset + (first + k) * pos_stride - ov_base;
                    pts[k] = [
                        f32::from_le_bytes(data[po..po + 4].try_into().unwrap()),
                        f32::from_le_bytes(data[po + 4..po + 8].try_into().unwrap()),
                    ];
                    let uo = uv.offset + (first + k) * uv_stride - ov_base;
                    uvs[k] = [
                        f32::from_le_bytes(data[uo..uo + 4].try_into().unwrap()),
                        f32::from_le_bytes(data[uo + 4..uo + 8].try_into().unwrap()),
                    ];
                }
                (pts, uvs)
            }
            (Some(pb), Some(ub)) => {
                let p_lo = pos
                    .offset
                    .checked_add(first.checked_mul(pos_stride).ok_or(INVALID_OPERATION)?)
                    .ok_or(INVALID_OPERATION)?;
                let p_hi = pos
                    .offset
                    .checked_add(last_v.checked_mul(pos_stride).ok_or(INVALID_OPERATION)?)
                    .and_then(|v| v.checked_add(pos_eb))
                    .ok_or(INVALID_OPERATION)?;
                let u_lo = uv
                    .offset
                    .checked_add(first.checked_mul(uv_stride).ok_or(INVALID_OPERATION)?)
                    .ok_or(INVALID_OPERATION)?;
                let u_hi = uv
                    .offset
                    .checked_add(last_v.checked_mul(uv_stride).ok_or(INVALID_OPERATION)?)
                    .and_then(|v| v.checked_add(uv_eb))
                    .ok_or(INVALID_OPERATION)?;
                let pts = {
                    let mut bytes = storage::readable_raw(pb)?;
                    read_vbo_range(&mut bytes, p_lo, p_hi, pos.offset, pos_stride)?
                };
                let uvs = {
                    let mut bytes = storage::readable_raw(ub)?;
                    read_vbo_range(&mut bytes, u_lo, u_hi, uv.offset, uv_stride)?
                };
                (pts, uvs)
            }
            (None, None) if pos.client && uv.client => {
                let mut pts = [[0.0f32; 2]; 4];
                let mut uvs = [[0.0f32; 2]; 4];
                for k in 0..4 {
                    // SAFETY: caller guarantees client arrays stay readable through draw.
                    let ps = unsafe { pos.row(None, first + k, pos_eb)? };
                    pts[k] = [
                        f32::from_le_bytes(ps[0..4].try_into().unwrap()),
                        f32::from_le_bytes(ps[4..8].try_into().unwrap()),
                    ];
                    let us = unsafe { uv.row(None, first + k, uv_eb)? };
                    uvs[k] = [
                        f32::from_le_bytes(us[0..4].try_into().unwrap()),
                        f32::from_le_bytes(us[4..8].try_into().unwrap()),
                    ];
                }
                (pts, uvs)
            }
            _ => return Ok(None),
        };
        let mut verts = Vec::new();
        verts.try_reserve_exact(2).map_err(|_| OUT_OF_MEMORY)?;
        verts.push([p[0], p[1], p[2]]);
        verts.push([p[2], p[1], p[3]]);
        let mut uvs = Vec::new();
        uvs.try_reserve_exact(2).map_err(|_| OUT_OF_MEMORY)?;
        uvs.push([u[0], u[1], u[2]]);
        uvs.push([u[2], u[1], u[3]]);
        Ok(Some((verts, uvs)))
    }

    /// # Safety
    /// For enabled client arrays, the GL caller keeps every indexed element
    /// readable through this draw. No client borrow survives capture.
    pub unsafe fn gather<const N: usize>(
        &self,
        location: usize,
        order: &VertexOrder,
    ) -> Result<Vec<[[f32; N]; 3]>> {
        const { assert!(N >= 2 && N <= 4) }
        // SAFETY: the transformation only takes the requested prefix.
        unsafe {
            self.gather_with(location, false, order, |tri| {
                tri.map(|lanes| std::array::from_fn(|i| lanes[i]))
            })
        }
    }

    /// # Safety
    /// Same client-array lifetime as gather. The callback runs with the
    /// relevant buffer locked and must not re-enter the GL context.
    pub unsafe fn gather_with<T>(
        &self,
        location: usize,
        conventional_position: bool,
        order: &VertexOrder,
        mut convert: impl FnMut([[f32; 4]; 3]) -> T,
    ) -> Result<Vec<T>> {
        let array = self.active()?;
        if location == VERTEX_NUMBER {
            let mut out = Vec::new();
            out.try_reserve_exact(order.indices.len() / order.width * order.instances)
                .map_err(|_| OUT_OF_MEMORY)?;
            for (_, ids) in order.rows() {
                let mut tri = [[0.; 4]; 3];
                for (dst, &id) in tri.iter_mut().zip(ids) {
                    *dst = vertex_number(id);
                }
                out.push(convert(tri));
            }
            return Ok(out);
        }
        let generic = array.attrs.get(location).ok_or(INVALID_VALUE)?;
        let attr = if conventional_position && !generic.enabled {
            array
                .conventional
                .get(&conventional::VERTEX)
                .filter(|a| a.enabled)
                .unwrap_or(generic)
        } else {
            generic
        };
        if attr.enabled && attr.integer {
            return Err(INVALID_OPERATION);
        }
        // Fast typed paths for common VBO float2/3/4 and RGBA8 normalized attributes.
        if attr.enabled
            && attr.divisor == 0
            && order.width == 3
            && order.instances == 1
            && let Some(store) = &attr.buffer
            && (attr.ty == FLOAT && matches!(attr.size, 2..=4)
                || attr.ty == 0x1401 && attr.size == 4 && attr.normalized)
        {
            let draws = order.indices.len() / 3;
            let mut out = Vec::new();
            out.try_reserve_exact(draws).map_err(|_| OUT_OF_MEMORY)?;
            let mut bytes = storage::readable_raw(store)?;
            if draws == 0 {
                return Ok(out);
            }
            let elem_bytes = if attr.ty == FLOAT {
                attr.size as usize * 4
            } else {
                4
            };
            let stride = if attr.stride == 0 {
                elem_bytes
            } else {
                attr.stride
            };
            let max_idx = order.indices.iter().copied().max().unwrap_or(0);
            let end = attr
                .offset
                .checked_add(max_idx.checked_mul(stride).ok_or(INVALID_OPERATION)?)
                .and_then(|v| v.checked_add(elem_bytes))
                .ok_or(INVALID_OPERATION)?;
            if end > bytes.data.len() {
                return Err(INVALID_OPERATION);
            }
            let min_idx = if !bytes.has_overlays() {
                0
            } else {
                order.indices.iter().copied().min().unwrap_or(0)
            };
            let range_lo = attr.offset + min_idx * stride;
            let mut gpu_scratch = Vec::new();
            let (ov_idx, ov_base, use_scratch) = match bytes.resolve_range(range_lo, end) {
                Some((oi, base)) => (oi, base, false),
                None if bytes.read_ring(range_lo, end, &mut gpu_scratch) => (None, range_lo, true),
                None => {
                    bytes.flush_overlays();
                    (None, 0, false)
                }
            };
            let data: &[u8] = if use_scratch {
                gpu_scratch.as_slice()
            } else {
                bytes.slice_for(ov_idx)
            };
            let base = if ov_base == 0 && !use_scratch {
                &data[attr.offset..end]
            } else {
                // `ov_base <= attr.offset + min_idx * stride`, so for each `idx >= min_idx`,
                // `(attr.offset + idx * stride) - ov_base` is in bounds of `data`.
                data
            };
            let base_shift = if ov_base == 0 && !use_scratch {
                0usize
            } else {
                attr.offset.wrapping_sub(ov_base)
            };
            if attr.ty == FLOAT {
                let mut convert = convert;
                match attr.size {
                    2 => {
                        for tri in order.indices.as_chunks::<3>().0 {
                            let v = tri.map(|idx| {
                                let o = base_shift.wrapping_add(idx * stride);
                                [
                                    f32::from_le_bytes(base[o..o + 4].try_into().unwrap()),
                                    f32::from_le_bytes(base[o + 4..o + 8].try_into().unwrap()),
                                    0.,
                                    1.,
                                ]
                            });
                            out.push(convert(v));
                        }
                    }
                    3 => {
                        for tri in order.indices.as_chunks::<3>().0 {
                            let v = tri.map(|idx| {
                                let o = base_shift.wrapping_add(idx * stride);
                                [
                                    f32::from_le_bytes(base[o..o + 4].try_into().unwrap()),
                                    f32::from_le_bytes(base[o + 4..o + 8].try_into().unwrap()),
                                    f32::from_le_bytes(base[o + 8..o + 12].try_into().unwrap()),
                                    1.,
                                ]
                            });
                            out.push(convert(v));
                        }
                    }
                    _ => {
                        for tri in order.indices.as_chunks::<3>().0 {
                            let v = tri.map(|idx| {
                                let o = base_shift.wrapping_add(idx * stride);
                                [
                                    f32::from_le_bytes(base[o..o + 4].try_into().unwrap()),
                                    f32::from_le_bytes(base[o + 4..o + 8].try_into().unwrap()),
                                    f32::from_le_bytes(base[o + 8..o + 12].try_into().unwrap()),
                                    f32::from_le_bytes(base[o + 12..o + 16].try_into().unwrap()),
                                ]
                            });
                            out.push(convert(v));
                        }
                    }
                }
            } else {
                let mut convert = convert;
                for tri in order.indices.as_chunks::<3>().0 {
                    let v = tri.map(|idx| {
                        let o = base_shift.wrapping_add(idx * stride);
                        [
                            U8_NORM[base[o] as usize],
                            U8_NORM[base[o + 1] as usize],
                            U8_NORM[base[o + 2] as usize],
                            U8_NORM[base[o + 3] as usize],
                        ]
                    });
                    out.push(convert(v));
                }
            }
            return Ok(out);
        }
        // SAFETY: gather_rows_with_attr borrows exactly the source authorized above.
        self.gather_rows_with_attr(
            attr,
            order,
            || Ok(self.values[location].floats()),
            |a, data, index| unsafe { a.read_source(data, index) },
            convert,
        )
    }

    // Both floating-point and integer attributes use the same assembled
    // elements. The decode callback owns the scalar type and reads only
    // actual vertices, never the padding of a point or line record.
    #[cfg(test)]
    fn gather_rows<L: Copy + Default, T>(
        &self,
        attr: &Attribute,
        order: &VertexOrder,
        current: impl FnOnce() -> Result<[L; 4]>,
        mut read: impl FnMut(Option<&[u8]>, usize) -> Result<[L; 4]>,
        convert: impl FnMut([[L; 4]; 3]) -> T,
    ) -> Result<Vec<T>> {
        self.gather_rows_with_attr(
            attr,
            order,
            current,
            |_, data, index| read(data, index),
            convert,
        )
    }

    fn gather_rows_with_attr<L: Copy + Default, T>(
        &self,
        attr: &Attribute,
        order: &VertexOrder,
        current: impl FnOnce() -> Result<[L; 4]>,
        mut read: impl FnMut(&Attribute, Option<&[u8]>, usize) -> Result<[L; 4]>,
        mut convert: impl FnMut([[L; 4]; 3]) -> T,
    ) -> Result<Vec<T>> {
        if !(1..=3).contains(&order.width) || !order.indices.len().is_multiple_of(order.width) {
            return Err(INVALID_OPERATION);
        }
        let draws = (order.indices.len() / order.width)
            .checked_mul(order.instances)
            .ok_or(OUT_OF_MEMORY)?;
        let mut out = Vec::new();
        out.try_reserve_exact(draws).map_err(|_| OUT_OF_MEMORY)?;
        if !attr.enabled {
            let value = current()?;
            out.resize_with(draws, || convert([value; 3]));
            return Ok(out);
        }
        let mut bytes = attr
            .buffer
            .as_ref()
            .map(storage::readable_raw)
            .transpose()?;
        if bytes.is_none() && (self.bound != 0 || !attr.client) {
            return Err(INVALID_OPERATION);
        }
        // The byte guard above spans this whole gather. Never reuse a
        // decoded value across attributes, API calls or client pointers.
        if draws == 0 {
            return Ok(out);
        }
        let mut adj_attr: Option<Attribute> = None;
        let mut ov_idx: Option<usize> = None;
        let mut gpu_scratch = Vec::new();
        let mut use_scratch = false;
        let mut el_base = 0usize;
        if let Some(b) = bytes.as_mut()
            && b.has_overlays()
        {
            let range = (|| -> Option<(usize, usize, usize)> {
                let word = scalar_bytes(attr.ty).ok()?;
                let count = if attr.size == BGRA {
                    4
                } else {
                    attr.size as usize
                };
                let elem_bytes = if matches!(attr.ty, SIGNED_PACKED | UNSIGNED_PACKED) {
                    4
                } else {
                    word * count
                };
                let stride = if attr.stride == 0 {
                    elem_bytes
                } else {
                    attr.stride
                };
                let (min_el, max_el) = if attr.divisor != 0 {
                    (0usize, (order.instances - 1) / (attr.divisor as usize))
                } else {
                    let mut lo = usize::MAX;
                    let mut hi = 0usize;
                    for &idx in &order.indices {
                        lo = lo.min(idx);
                        hi = hi.max(idx);
                    }
                    (lo, hi)
                };
                let lo = attr.offset.checked_add(min_el.checked_mul(stride)?)?;
                let hi = attr
                    .offset
                    .checked_add(max_el.checked_mul(stride)?)?
                    .checked_add(elem_bytes)?;
                if hi > b.data.len() {
                    return None;
                }
                Some((lo, hi, min_el))
            })();
            match range.and_then(|(lo, hi, min_el)| {
                let (oi, base) = b.resolve_range(lo, hi)?;
                Some((oi, base, lo, min_el))
            }) {
                Some((oi, base, lo, min_el)) => {
                    ov_idx = oi;
                    if base != 0 {
                        if attr.offset >= base {
                            adj_attr = Some(attr.with_offset(attr.offset - base));
                        } else {
                            adj_attr = Some(attr.with_offset(lo - base));
                            el_base = min_el;
                        }
                    }
                }
                None => {
                    if let Some((lo, hi, min_el)) = range
                        && b.read_ring(lo, hi, &mut gpu_scratch)
                    {
                        adj_attr = Some(attr.with_offset(0));
                        el_base = min_el;
                        use_scratch = true;
                    } else {
                        b.flush_overlays();
                    }
                }
            }
        }
        let use_attr = adj_attr.as_ref().unwrap_or(attr);
        let data = if use_scratch {
            Some(gpu_scratch.as_slice())
        } else {
            bytes.as_ref().map(|b| b.slice_for(ov_idx))
        };
        if let Some(data) = data {
            let divisor = use_attr.divisor as usize;
            if divisor != 0 {
                let per_instance = order.indices.len() / order.width;
                for first in (0..order.instances).step_by(divisor) {
                    let mut tri = [[L::default(); 4]; 3];
                    let value = read(use_attr, Some(data), first / divisor)?;
                    tri[..order.width].fill(value);
                    // The checked total bounds this product. convert can
                    // append a second output even when T is zero-sized.
                    let rows = (order.instances - first).min(divisor) * per_instance;
                    for _ in 0..rows {
                        out.push(convert(tri));
                    }
                }
                return Ok(out);
            }
            if order.instances > 1 {
                return cached_rows::<256, _, _>(
                    order,
                    out,
                    |v| read(use_attr, Some(data), v - el_base),
                    convert,
                );
            }
            // Adjacent faces often share vertices. Probe only the first
            // two complete triangles so sequential arrays keep the direct path.
            if order.width == 3
                && let Some(pair) = order.indices.first_chunk::<6>()
                && pair[3..].iter().any(|v| pair[..3].contains(v))
            {
                return cached_rows::<8, _, _>(
                    order,
                    out,
                    |v| read(use_attr, Some(data), v - el_base),
                    convert,
                );
            }
        }
        for (instance, indices) in order.rows() {
            let mut tri = [[L::default(); 4]; 3];
            for (dst, &vertex) in tri.iter_mut().zip(indices) {
                *dst = read(use_attr, data, use_attr.element(vertex, instance) - el_base)?;
            }
            out.push(convert(tri));
        }
        Ok(out)
    }
}

// Limit scratch to 8 KiB for f32/u32 lanes, independent of the largest
// element index. Separate this frame from the ordinary single-draw path.
// A colliding tag only costs another checked read, never a wrong value.
#[inline(never)]
fn cached_rows<const SLOTS: usize, L: Copy + Default, T>(
    order: &VertexOrder,
    mut out: Vec<T>,
    mut read: impl FnMut(usize) -> Result<[L; 4]>,
    mut convert: impl FnMut([[L; 4]; 3]) -> T,
) -> Result<Vec<T>> {
    let mut cache = [None; SLOTS];
    for (_, indices) in order.rows() {
        let mut tri = [[L::default(); 4]; 3];
        for (dst, &vertex) in tri.iter_mut().zip(indices) {
            let entry = &mut cache[vertex % SLOTS];
            *dst = match *entry {
                Some((key, value)) if key == vertex => value,
                _ => {
                    let value = read(vertex)?;
                    *entry = Some((vertex, value));
                    value
                }
            };
        }
        out.push(convert(tri));
    }
    Ok(out)
}

impl Arrays {
    /// Capture non-rasterized vertices in their assembled order. No
    /// expression evaluation happens during this copy of the GL inputs.
    /// # Safety
    /// Indexed client vertex memory is readable for the duration of draw.
    pub(super) unsafe fn vertices(
        &self,
        order: &VertexOrder,
        record: &Recorded,
    ) -> Result<Vec<g31_linux::Vertex>> {
        let n = order
            .indices
            .len()
            .checked_mul(order.instances)
            .ok_or(OUT_OF_MEMORY)?;
        let mut out = Vec::new();
        out.try_reserve_exact(n).map_err(|_| OUT_OF_MEMORY)?;
        if n == 0 {
            return Ok(out);
        }
        out.resize(n, g31_linux::Vertex::default());
        let array = self.active()?;
        let inputs = [
            record.program.active_attribute(),
            record.program.uv_attribute(),
            record.program.color_attribute(),
        ];
        for (stream, (name, loc)) in inputs.into_iter().zip(record.locations).enumerate() {
            let Some(name) = name else { continue };
            if usize::from(loc) == VERTEX_NUMBER {
                for block in out.chunks_mut(order.indices.len()) {
                    for (vertex, &index) in block.iter_mut().zip(&order.indices) {
                        vertex.position = vertex_number(index);
                    }
                }
                continue;
            }
            let attr = &array.attrs[loc as usize];
            let attr = if name == g31_compiler::graphics::COMPAT_VERTEX && !attr.enabled {
                array
                    .conventional
                    .get(&conventional::VERTEX)
                    .filter(|a| a.enabled)
                    .unwrap_or(attr)
            } else {
                attr
            };
            let pin = if attr.enabled {
                if attr.integer {
                    return Err(INVALID_OPERATION);
                }
                let pin = attr.buffer.as_ref().map(storage::readable).transpose()?;
                if pin.is_none() && (self.bound != 0 || !attr.client) {
                    return Err(INVALID_OPERATION);
                }
                pin
            } else {
                None
            };
            let data = pin.as_ref().map(|b| b.data.as_slice());
            for (instance, block) in out.chunks_mut(order.indices.len()).enumerate() {
                for (vertex, &index) in block.iter_mut().zip(&order.indices) {
                    let lanes = if attr.enabled {
                        let src = attr.element(index, instance);
                        // SAFETY: same live client or locked VBO contract as gather.
                        unsafe { attr.read_source(data, src)? }
                    } else {
                        self.values[loc as usize].floats()
                    };
                    match stream {
                        0 => vertex.position = lanes,
                        1 => vertex.uv = [lanes[0], lanes[1]],
                        _ => vertex.color = lanes,
                    }
                }
            }
        }
        Ok(out)
    }
}

/// Capture the element stream once, before locking any vertex inputs.
/// Element and array bindings are allowed to alias the very same store.
pub(super) struct VertexOrder {
    // Each record holds up to three lanes. Never fetch padding indices.
    width: usize,
    rotate: Vec<bool>,
    pub(super) boundary: Vec<u8>,
    pub(super) indices: Vec<usize>,
    pub(super) instances: usize,
}
// Drop incomplete patches independently on either side of a restart.
// In-place compaction never reads beyond the captured element buffer.
fn patch_indices(mut indices: Vec<usize>, width: usize) -> Result<Vec<usize>> {
    if !(1..=32).contains(&width) {
        return Err(INVALID_VALUE);
    }
    let mut end = 0;
    let mut start = 0;
    for i in 0..=indices.len() {
        if i == indices.len() || indices[i] == usize::MAX {
            let n = (i - start) / width * width;
            indices.copy_within(start..start + n, end);
            end += n;
            start = i + 1;
        }
    }
    indices.truncate(end);
    Ok(indices)
}
impl VertexOrder {
    fn rows(&self) -> impl Iterator<Item = (usize, &[usize])> {
        (0..self.instances).flat_map(|i| self.indices.chunks_exact(self.width).map(move |v| (i, v)))
    }

    /// # Safety
    /// Count and the expanded triangle budget are validated by draw. Expand
    /// indices before reading any attribute so every stream sees the same
    /// winding and the same provoking vertex, including across JM batches.
    pub unsafe fn primitives(
        c: &Binding,
        mode: u32,
        first: usize,
        count: usize,
        index: Option<(usize, usize)>,
        instances: usize,
        base: i32,
    ) -> Result<Self> {
        let arrays = &c.inputs.vaos;
        let restart = index.and_then(|(_, w)| c.inputs.feedback.restart(c.client, w));
        let flags = c.compatibility
            && c.raster.polygon_mode()
            && !c.inputs.discard()
            && matches!(mode, TRIANGLES | 7 | 9);
        if mode == TRIANGLES && restart.is_none() && !flags {
            return unsafe { Self::new(arrays, first, count, index, instances, base) };
        }
        let mut input =
            unsafe { Self::elements(arrays, first, count, index, instances, base, restart)? };
        if mode == PATCHES {
            input.width = c.patch_vertices as usize;
            input.indices = patch_indices(input.indices, input.width)?;
            return Ok(input);
        }
        if c.raster.first_provoking() && matches!(mode, 5 | 6) && !c.inputs.discard() {
            // GL 3.3 table 2.14 selects the first non-center vertex of
            // a fan, and vertex i of a strip regardless of its winding.
            input
                .rotate
                .try_reserve_exact(count.saturating_sub(2))
                .map_err(|_| OUT_OF_MEMORY)?;
            for segment in input.indices.split(|&i| i == usize::MAX) {
                input
                    .rotate
                    .extend((0..segment.len().saturating_sub(2)).map(|i| mode == 6 || i % 2 != 0));
            }
        }
        if c.raster.polygon_mode() && matches!(mode, 7..=9) && !c.inputs.discard() {
            for part in input.indices.split(|&i| i == usize::MAX) {
                let n = match mode {
                    7 => part.len() / 4 * 2,
                    8 => (part.len() / 2).saturating_sub(1) * 2,
                    _ => part.len().saturating_sub(2),
                };
                input.boundary.try_reserve(n).map_err(|_| OUT_OF_MEMORY)?;
                input
                    .boundary
                    .extend((0..n).map(|i| crate::gl::legacy::boundary(mode, i, n)));
            }
        }
        let mut order = input.assemble(mode, restart.is_some())?;
        if flags {
            // SAFETY: each edge attribute uses the same live client-array
            // or VBO contract as every other enabled vertex input.
            unsafe {
                conventional::boundary_flags(c, &mut order)?;
            }
        }
        Ok(order)
    }

    /// Preserve the feedback order. Rotate only the copy that will be
    /// rasterized, after the vertex-only job has captured its immutable input.
    pub(super) fn prepare_raster(&self, packet: &mut Packet) {
        if self.rotate.is_empty() {
            return;
        }
        for (i, rotate) in self
            .rotate
            .iter()
            .cycle()
            .take(packet.vertices.len())
            .copied()
            .enumerate()
        {
            if rotate {
                packet.vertices[i].rotate_left(1);
                if let Some(uv) = &mut packet.uv {
                    uv[i].rotate_left(1)
                }
                if let Some(z) = &mut packet.position_z {
                    z[i].rotate_left(1)
                }
                if let Some(w) = &mut packet.position_w {
                    w[i].rotate_left(1)
                }
                if let Some(colors) = &mut packet.colors {
                    colors[i].rotate_left(1)
                }
                if let Some(words) = &mut packet.flat_integer {
                    words[i].rotate_left(1)
                }
            }
        }
    }
    fn assemble(mut self, mode: u32, restart: bool) -> Result<Self> {
        self.width = match mode {
            0 => 1,
            1..=3 => 2,
            _ => 3,
        };
        if restart {
            let mut indices = Vec::new();
            // Compare restart markers before adding base_vertex. Each
            // resulting segment starts with fresh winding and fan origin.
            for part in self
                .indices
                .split(|i| *i == usize::MAX)
                .filter(|p| !p.is_empty())
            {
                let mut segment = Vec::new();
                segment
                    .try_reserve_exact(part.len())
                    .map_err(|_| OUT_OF_MEMORY)?;
                segment.extend_from_slice(part);
                let (_, out) = crate::gl::legacy::expand(mode, segment)?;
                indices.try_reserve(out.len()).map_err(|_| OUT_OF_MEMORY)?;
                indices.extend(out);
            }
            self.indices = indices;
        } else {
            self.indices = crate::gl::legacy::expand(mode, self.indices)?.1;
        }
        if self.indices.len().saturating_mul(self.instances) > g31_linux::MAX_FEEDBACK_VERTICES {
            return Err(OUT_OF_MEMORY);
        }
        Ok(self)
    }

    /// # Safety
    /// On the default ES/compatibility VAO without an element buffer,
    /// the caller supplies count readable indices of the selected width.
    pub unsafe fn new(
        arrays: &Arrays,
        first: usize,
        count: usize,
        index: Option<(usize, usize)>,
        instances: usize,
        base_vertex: i32,
    ) -> Result<Self> {
        if instances == 0
            || !count.is_multiple_of(3)
            || (count / 3)
                .checked_mul(instances)
                .is_none_or(|n| n > MAX_TRIANGLES)
        {
            return Err(OUT_OF_MEMORY);
        }
        // SAFETY: the checked triangle count bounds the copied index data.
        unsafe { Self::elements(arrays, first, count, index, instances, base_vertex, None) }
    }

    /// # Safety
    /// The caller budgets a finite count and provides any client indices
    /// through return. Fixed-function draws expand primitive modes later.
    unsafe fn elements(
        arrays: &Arrays,
        first: usize,
        count: usize,
        index: Option<(usize, usize)>,
        instances: usize,
        base_vertex: i32,
        restart: Option<u32>,
    ) -> Result<Self> {
        let array = arrays.unmapped_attributes()?;
        let mut indices = Vec::new();
        indices
            .try_reserve_exact(count)
            .map_err(|_| OUT_OF_MEMORY)?;
        if let Some((at, width)) = index {
            if !matches!(width, 1 | 2 | 4) {
                return Err(INVALID_ENUM);
            }
            let len = count.checked_mul(width).ok_or(INVALID_OPERATION)?;
            let mut bytes = array
                .element
                .as_ref()
                .map(storage::readable_raw)
                .transpose()?;
            if bytes.as_ref().is_some_and(|b| b.mapping.is_some())
                || bytes.is_none() && arrays.bound != 0
            {
                return Err(INVALID_OPERATION);
            }
            let mut gpu_scratch = Vec::new();
            let mut use_scratch = false;
            let (ov_idx, adj_at) = if let Some(b) = bytes.as_mut() {
                let end = at.checked_add(len).ok_or(INVALID_OPERATION)?;
                if end > b.data.len() {
                    return Err(INVALID_OPERATION);
                }
                match b.resolve_range(at, end) {
                    Some((oi, base)) => (oi, at - base),
                    None if b.read_ring(at, end, &mut gpu_scratch) => {
                        use_scratch = true;
                        (None, 0)
                    }
                    None => {
                        b.flush_overlays();
                        (None, at)
                    }
                }
            } else {
                (None, at)
            };
            let data = if use_scratch {
                Some(gpu_scratch.as_slice())
            } else {
                bytes.as_ref().map(|b| b.slice_for(ov_idx))
            };
            // SAFETY: require() rejected a missing Core VAO. Only the
            // default ES/compatibility VAO can reach the client path.
            let stream = unsafe { source(data, adj_at, 0, len)? };
            for part in stream.chunks_exact(width) {
                let mut raw = [0; 4];
                raw[..width].copy_from_slice(part);
                let value = u32::from_le_bytes(raw);
                if Some(value) == restart {
                    indices.push(usize::MAX);
                    continue;
                }
                let n = i64::from(value) + i64::from(base_vertex);
                if n < 0 {
                    return Err(INVALID_OPERATION);
                }
                // Base-vertex addition promotes narrow indices to unsigned
                // 32-bit arithmetic. Overflow wraps at 32 bits, not usize.
                indices.push(n as u32 as usize);
            }
        } else {
            indices.extend(first..first.checked_add(count).ok_or(INVALID_OPERATION)?);
        }
        Ok(Self {
            indices,
            instances,
            width: 3,
            rotate: Vec::new(),
            boundary: Vec::new(),
        })
    }
}

// Reject null and small residual offsets before pointer arithmetic. The
// upper bounds and actual lifetime of client storage are the GL caller's
// responsibility, as for glBufferData and glReadPixels.
pub(super) const CLIENT_MIN: usize = 1 << 16;

/// # Safety
/// Without a buffer, base + offset must address len readable client bytes
/// until the returned slice is consumed within this draw.
unsafe fn source(buffer: Option<&[u8]>, base: usize, offset: usize, len: usize) -> Result<&[u8]> {
    let start = base.checked_add(offset).ok_or(INVALID_OPERATION)?;
    let end = start.checked_add(len).ok_or(INVALID_OPERATION)?;
    if let Some(data) = buffer {
        return data.get(start..end).ok_or(INVALID_OPERATION);
    }
    if base < CLIENT_MIN || len > isize::MAX as usize {
        return Err(INVALID_OPERATION);
    }
    // SAFETY: app-owned memory is borrowed only while decoding a single
    // packed attribute or the indices. Neither needs natural alignment.
    Ok(unsafe { std::slice::from_raw_parts(std::ptr::with_exposed_provenance(start), len) })
}

pub(super) fn require(c: &Binding) -> Result<()> {
    if c.client == Client::Desktop && !c.compatibility && c.inputs.vaos.bound == 0 {
        return Err(INVALID_OPERATION);
    }
    Ok(())
}

unsafe extern "C" fn generate_vao(n: i32, out: *mut u32) {
    command(|c| {
        if n < 0 || n > 0 && out.is_null() {
            return Err(INVALID_VALUE);
        }
        let arrays = &mut c.inputs.vaos;
        let first = reserve_names(&mut arrays.named, &mut arrays.cursor, n as usize)?;
        for i in 0..n as usize {
            // SAFETY: caller supplies n writable names.
            unsafe { out.add(i).write(first + i as u32) }
        }
        Ok(())
    })
}
extern "C" fn bind(name: u32) {
    vertices(|c| {
        let arrays = &mut c.inputs.vaos;
        if name != 0 {
            arrays
                .named
                .get_mut(&name)
                .ok_or(INVALID_OPERATION)?
                .get_or_insert_with(Array::default);
        }
        arrays.bound = name;
        Ok(())
    })
}
extern "C" fn is_vao(name: u32) -> u8 {
    command(|c| {
        Ok(u8::from(
            c.inputs.vaos.named.get(&name).is_some_and(Option::is_some),
        ))
    })
}

unsafe extern "C" fn delete_vao(n: i32, names: *const u32) {
    command(|c| {
        if n < 0 || n > 0 && names.is_null() {
            return Err(INVALID_VALUE);
        }
        let arrays = &mut c.inputs.vaos;
        for i in 0..n as usize {
            // SAFETY: caller supplies n readable names.
            let name = unsafe { names.add(i).read() };
            if arrays.named.remove(&name).is_some() {
                if arrays.bound == name {
                    arrays.bound = 0
                }
                arrays.cursor = arrays.cursor.min(name - 1);
            }
        }
        Ok(())
    })
}

fn location(index: u32) -> Result<usize> {
    if (index as usize) < MAX {
        Ok(index as usize)
    } else {
        Err(INVALID_VALUE)
    }
}

pub(super) fn enable(index: u32, value: bool) {
    vertices(|c| {
        let i = location(index)?;
        if c.inputs.vaos.bound == 0 {
            if c.client != Client::Es && !c.compatibility {
                return Err(INVALID_OPERATION);
            }
            c.inputs.vaos.zero.attrs[i].enabled = value;
            return Ok(());
        }
        c.inputs.vaos.active_mut()?.attrs[i].enabled = value;
        Ok(())
    })
}
extern "C" fn divisor(index: u32, n: u32) {
    vertices(|c| {
        let i = location(index)?;
        require(c)?;
        let array = c.inputs.vaos.active_mut()?;
        array.attrs[i].divisor = n;
        if array.bindings.is_some() {
            array.own_binding(i, false);
        }
        Ok(())
    })
}

#[derive(Clone, Copy)]
pub(super) struct Format {
    pub size: i32,
    pub ty: u32,
    pub normalized: bool,
    pub integer: bool,
}
fn scalar_bytes(ty: u32) -> Result<usize> {
    match ty {
        0x1400 | 0x1401 => Ok(1),
        0x1402 | 0x1403 | HALF => Ok(2),
        0x1404 | 0x1405 | FLOAT | FIXED | SIGNED_PACKED | UNSIGNED_PACKED => Ok(4),
        DOUBLE => Ok(8),
        _ => Err(INVALID_ENUM),
    }
}
impl Format {
    fn validate(self, client: Client) -> Result<()> {
        if !(1..=4).contains(&self.size)
            && !(self.size == BGRA && client == Client::Desktop && !self.integer)
        {
            return Err(INVALID_VALUE);
        }
        scalar_bytes(self.ty)?;
        if self.integer && !matches!(self.ty, 0x1400..=0x1405)
            || client == Client::Es && self.ty == DOUBLE
            || client == Client::Desktop && self.ty == FIXED
        {
            return Err(INVALID_ENUM);
        }
        if (matches!(self.ty, SIGNED_PACKED | UNSIGNED_PACKED) && !matches!(self.size, 4 | BGRA))
            || self.size == BGRA
                && (!self.normalized
                    || !matches!(self.ty, 0x1401 | SIGNED_PACKED | UNSIGNED_PACKED))
        {
            return Err(INVALID_OPERATION);
        }
        Ok(())
    }
}

pub(super) fn set(index: u32, mut format: Format, stride: i32, offset: usize) {
    vertices(|c| {
        format.ty = super::super::texture::asked::type_of(c.client, format.ty);
        let index = location(index)?;
        if stride < 0 {
            return Err(INVALID_VALUE);
        }
        let fast_valid = !format.integer
            && (1..=4).contains(&format.size)
            && matches!(format.ty, FLOAT | 0x1400 | 0x1401 | 0x1402 | 0x1403 | HALF);
        if !fast_valid {
            format.validate(c.client)?;
        }
        require(c)?;
        let client = c.inputs.array.is_none() && offset != 0;
        if client && (c.inputs.vaos.bound != 0 || offset < CLIENT_MIN) {
            return Err(INVALID_OPERATION);
        }
        let array_ref = &c.inputs.array;
        let array = c.inputs.vaos.active_mut()?;
        let attr = &mut array.attrs[index];
        let Format {
            size,
            ty,
            normalized,
            integer,
        } = format;
        let stride = stride as usize;
        let same_buf = match (&attr.buffer, array_ref) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        if same_buf
            && array.bindings.is_none()
            && attr.client == client
            && attr.offset == offset
            && attr.size == size
            && attr.ty == ty
            && attr.normalized == normalized
            && attr.integer == integer
            && attr.stride == stride
        {
            return Ok(());
        }
        if !same_buf {
            attr.buffer = array_ref.clone();
        }
        attr.client = client;
        attr.offset = offset;
        attr.size = size;
        attr.ty = ty;
        attr.normalized = normalized;
        attr.integer = integer;
        attr.stride = stride;
        if array.bindings.is_some() {
            array.own_binding(index, true);
        }
        Ok(())
    })
}

extern "C" fn integer_pointer(index: u32, size: i32, ty: u32, stride: i32, ptr: *const c_void) {
    set(
        index,
        Format {
            size,
            ty,
            normalized: false,
            integer: true,
        },
        stride,
        ptr as usize,
    )
}

fn signed(n: i32, bits: u32, normalized: bool) -> f32 {
    if !normalized {
        return n as f32;
    }
    ((n as f64) / ((1u64 << (bits - 1)) - 1) as f64).max(-1.) as f32
}
const U8_NORM: [f32; 256] = {
    let mut t = [0.0f32; 256];
    let mut i = 0;
    while i < 256 {
        t[i] = (i as f64 / 255.0) as f32;
        i += 1;
    }
    t
};

fn unsigned(n: u32, bits: u32, normalized: bool) -> f32 {
    if !normalized {
        return n as f32;
    }
    if bits == 8 && n < 256 {
        return U8_NORM[n as usize];
    }
    ((n as f64) / ((1u64 << bits) - 1) as f64) as f32
}

fn half(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let e = (bits >> 10) & 31;
    let frac = u32::from(bits & 1023);
    match e {
        0 => (if sign == 0 { 1. } else { -1. }) * (frac as f32 / 16_777_216.),
        31 => f32::from_bits(sign | 0x7f80_0000 | (frac << 13)),
        _ => f32::from_bits(sign | ((u32::from(e) + 112) << 23) | (frac << 13)),
    }
}

impl Attribute {
    #[cfg(test)]
    pub fn set_vec2(&mut self) {
        self.size = 2;
    }
    #[cfg(test)]
    fn read(&self, data: &[u8], index: usize) -> Result<[f32; 4]> {
        // SAFETY: the buffer-backed path never dereferences client memory.
        unsafe { self.read_source(Some(data), index) }
    }
    fn element(&self, vertex: usize, instance: usize) -> usize {
        if self.divisor == 0 {
            vertex
        } else {
            instance / self.divisor as usize
        }
    }

    unsafe fn row<'a>(
        &self,
        data: Option<&'a [u8]>,
        index: usize,
        bytes: usize,
    ) -> Result<&'a [u8]> {
        let stride = if self.stride == 0 { bytes } else { self.stride };
        let offset = index.checked_mul(stride).ok_or(INVALID_OPERATION)?;
        // SAFETY: callers hold the live store or the authorized client span.
        unsafe { source(data, self.offset, offset, bytes) }
    }
    unsafe fn read_source(&self, data: Option<&[u8]>, index: usize) -> Result<[f32; 4]> {
        let word = scalar_bytes(self.ty)?;
        let count = if self.size == BGRA {
            4
        } else {
            self.size as usize
        };
        let packed = matches!(self.ty, SIGNED_PACKED | UNSIGNED_PACKED);
        let bytes = if packed { 4 } else { word * count };
        // SAFETY: the source remains live for this draw.
        let src = unsafe { self.row(data, index, bytes)? };
        let mut out = [0., 0., 0., 1.];
        let n = self.normalized;
        if packed {
            let value = u32::from_le_bytes(src.try_into().unwrap());
            for (i, lane) in out.iter_mut().enumerate() {
                let bits = if i == 3 { 2 } else { 10 };
                let raw = (value >> (i * 10)) & ((1u32 << bits) - 1);
                *lane = if self.ty == SIGNED_PACKED {
                    signed(((raw << (32 - bits)) as i32) >> (32 - bits), bits, n)
                } else {
                    unsigned(raw, bits, n)
                };
            }
        } else {
            for (dst, src) in out.iter_mut().zip(src.chunks_exact(word)) {
                *dst = match self.ty {
                    0x1400 => signed(i32::from(src[0] as i8), 8, n),
                    0x1401 => unsigned(u32::from(src[0]), 8, n),
                    0x1402 => signed(
                        i32::from(i16::from_le_bytes(src.try_into().unwrap())),
                        16,
                        n,
                    ),
                    0x1403 => unsigned(
                        u32::from(u16::from_le_bytes(src.try_into().unwrap())),
                        16,
                        n,
                    ),
                    0x1404 => signed(i32::from_le_bytes(src.try_into().unwrap()), 32, n),
                    0x1405 => unsigned(u32::from_le_bytes(src.try_into().unwrap()), 32, n),
                    FLOAT => f32::from_le_bytes(src.try_into().unwrap()),
                    HALF => half(u16::from_le_bytes(src.try_into().unwrap())),
                    FIXED => i32::from_le_bytes(src.try_into().unwrap()) as f32 / 65536.,
                    DOUBLE => f64::from_le_bytes(src.try_into().unwrap()) as f32,
                    _ => return Err(INVALID_ENUM),
                }
            }
        }
        if self.size == BGRA {
            out.swap(0, 2)
        }
        Ok(out)
    }

    unsafe fn read_raw_words(&self, data: Option<&[u8]>, index: usize) -> Result<[u32; 4]> {
        let word = scalar_bytes(self.ty)?;
        let count = self.size as usize;
        if !(1..=4).contains(&count) {
            return Err(INVALID_OPERATION);
        }
        let bytes = word * count;
        // SAFETY: the source remains live for this draw.
        let src = unsafe { self.row(data, index, bytes)? };
        let mut out = [0u32, 0, 0, 1];
        for (dst, lane) in out.iter_mut().zip(src.chunks_exact(word)) {
            *dst = match self.ty {
                0x1400 => i32::from(lane[0] as i8) as u32,
                0x1401 => u32::from(lane[0]),
                0x1402 => i32::from(i16::from_le_bytes(lane.try_into().unwrap())) as u32,
                0x1403 => u32::from(u16::from_le_bytes(lane.try_into().unwrap())),
                0x1404 => u32::from_le_bytes(lane.try_into().unwrap()),
                0x1405 => u32::from_le_bytes(lane.try_into().unwrap()),
                _ => return Err(INVALID_ENUM),
            };
        }
        Ok(out)
    }
}

// Store the validated index and actual values, never the application's
// source pointer or the context that originally built the display list.
#[derive(Clone, Copy)]
pub(in crate::gl) struct CurrentAttribute {
    index: usize,
    value: Value,
}
impl CurrentAttribute {
    pub(in crate::gl) fn apply(self, c: &mut Binding) -> Result<()> {
        // Vertex zero can alias glVertex in a compatibility primitive.
        // Never swallow a potential vertex as a current-value change.
        if self.index == 0 && c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        c.inputs.vaos.values[self.index] = self.value;
        Ok(())
    }
}

fn set_current(c: &mut Binding, index: usize, value: Value) -> Result<()> {
    let attr = CurrentAttribute { index, value };
    if c.compatibility {
        crate::gl::legacy::current_attribute(c, attr)
    } else {
        attr.apply(c)
    }
}
fn change(index: u32, value: Value) {
    within(|c| set_current(c, location(index)?, value))
}

extern "C" fn attrib1(index: u32, x: f32) {
    change(index, Value::Float([x, 0., 0., 1.]))
}
extern "C" fn attrib2(index: u32, x: f32, y: f32) {
    change(index, Value::Float([x, y, 0., 1.]))
}
extern "C" fn attrib3(index: u32, x: f32, y: f32, z: f32) {
    change(index, Value::Float([x, y, z, 1.]))
}
extern "C" fn attrib4(index: u32, x: f32, y: f32, z: f32, w: f32) {
    change(index, Value::Float([x, y, z, w]))
}
extern "C" fn attrib_i(index: u32, x: i32, y: i32, z: i32, w: i32) {
    within(|c| set_current(c, location(index)?, Value::Signed([x, y, z, w])))
}
extern "C" fn attrib_u(index: u32, x: u32, y: u32, z: u32, w: u32) {
    within(|c| set_current(c, location(index)?, Value::Unsigned([x, y, z, w])))
}

unsafe extern "C" fn attrib_vec<const N: usize>(index: u32, src: *const f32) {
    within(|c| {
        let index = location(index)?;
        if src.is_null() {
            return Err(INVALID_VALUE);
        }
        let mut values = [0., 0., 0., 1.];
        // SAFETY: the caller supplies one to four readable floats.
        values[..N].copy_from_slice(&unsafe { src.cast::<[f32; N]>().read_unaligned() });
        set_current(c, index, Value::Float(values))
    })
}

fn value(c: &Binding, index: u32, key: u32) -> Result<(Value, usize)> {
    let i = location(index)?;
    if key == CURRENT {
        if index == 0 && c.compatibility {
            return Err(INVALID_OPERATION);
        }
        return Ok((c.inputs.vaos.values[i], 4));
    }
    require(c)?;
    let array = c.inputs.vaos.active()?;
    let a = &array.attrs[i];
    let n = match key {
        _ if let Some(n) = bindings::attribute(array, i, key) => n,
        0x8622 => a.enabled as i32,
        0x8623 => a.size,
        0x8624 => a.stride as i32,
        0x8625 => a.ty as i32,
        0x886a => a.normalized as i32,
        0x88fd => a.integer as i32,
        0x88fe => a.divisor as i32,
        0x889f => number(&a.buffer),
        _ => return Err(INVALID_ENUM),
    };
    Ok((Value::Signed([n, 0, 0, 0]), 1))
}
unsafe extern "C" fn query<T: Copy + FromValue>(index: u32, key: u32, out: *mut T) {
    command(|c| {
        if out.is_null() {
            return Err(INVALID_VALUE);
        }
        let (v, count) = value(c, index, key)?;
        let converted = T::convert(v);
        // SAFETY: GL getters write four lanes only for CURRENT and one otherwise.
        unsafe { std::ptr::copy_nonoverlapping(converted.as_ptr(), out, count) }
        Ok(())
    })
}
trait FromValue: Sized {
    fn convert(v: Value) -> [Self; 4];
}
impl FromValue for f32 {
    fn convert(v: Value) -> [Self; 4] {
        v.floats()
    }
}
impl FromValue for i32 {
    fn convert(v: Value) -> [Self; 4] {
        v.ints()
    }
}
impl FromValue for u32 {
    fn convert(v: Value) -> [Self; 4] {
        // Both integer getters return the actual four words. A cross-type
        // CURRENT query is undefined; keep the underlying float bits in
        // that case, including the initial f32 one in the last lane.
        match v {
            Value::Signed(words) => words.map(|x| x as u32),
            Value::Unsigned(words) => words,
            Value::Initial | Value::Float(_) => v.floats().map(f32::to_bits),
        }
    }
}
unsafe extern "C" fn query_signed(index: u32, key: u32, out: *mut i32) {
    // SAFETY: signed and unsigned integer results have identical layout.
    unsafe { query::<u32>(index, key, out.cast()) }
}
impl FromValue for f64 {
    fn convert(v: Value) -> [Self; 4] {
        v.floats().map(f64::from)
    }
}

unsafe extern "C" fn pointer(index: u32, key: u32, out: *mut *mut c_void) {
    command(|c| {
        let i = location(index)?;
        if key != 0x8645 {
            return Err(INVALID_ENUM);
        }
        if out.is_null() {
            return Err(INVALID_VALUE);
        }
        require(c)?;
        // SAFETY: one writable pointer output, no array fetch during a query.
        unsafe { out.write(c.inputs.vaos.active()?.attrs[i].offset as *mut c_void) }
        Ok(())
    })
}

pub(super) fn lookup(name: &[u8]) -> *const c_void {
    match name {
        b"glGenVertexArrays" => generate_vao as _,
        b"glBindVertexArray" => bind as _,
        b"glDeleteVertexArrays" => delete_vao as _,
        b"glIsVertexArray" => is_vao as _,
        b"glVertexAttribDivisor" => divisor as _,
        b"glVertexAttribIPointer" => integer_pointer as _,
        b"glGetVertexAttribiv" => query::<i32> as _,
        b"glGetVertexAttribIiv" => query_signed as _,
        b"glGetVertexAttribIuiv" => query::<u32> as _,
        b"glGetVertexAttribfv" => query::<f32> as _,
        b"glGetVertexAttribdv" => query::<f64> as _,
        b"glGetVertexAttribPointerv" => pointer as _,
        b"glVertexAttrib1f" => attrib1 as _,
        b"glVertexAttrib2f" => attrib2 as _,
        b"glVertexAttrib3f" => attrib3 as _,
        b"glVertexAttrib4f" => attrib4 as _,
        b"glVertexAttrib1fv" => attrib_vec::<1> as _,
        b"glVertexAttrib2fv" => attrib_vec::<2> as _,
        b"glVertexAttrib3fv" => attrib_vec::<3> as _,
        b"glVertexAttrib4fv" => attrib_vec::<4> as _,
        b"glVertexAttribI4i" => attrib_i as _,
        b"glVertexAttribI4ui" => attrib_u as _,
        _ => {
            let f = bindings::lookup(name);
            if f.is_null() {
                integer::lookup(name)
            } else {
                f
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::dispatch::table;
    use super::*;
    use std::ptr::null_mut;

    unsafe fn error(api: &g31_abi::GlApi) -> u32 {
        // SAFETY: the core table owns the GL ABI name and function.
        let f = unsafe {
            std::mem::transmute::<*const c_void, extern "C" fn() -> u32>((api.get_proc)(
                c"glGetError".as_ptr(),
            ))
        };
        f()
    }

    #[test]
    fn obj02_detached_vao_pins_deleted_store_across_name_reuse() {
        // SAFETY: only private CPU contexts, no GPU command submission.
        unsafe {
            let api = &*table();
            let a = (api.create)(0x30a0, null_mut());
            let b = (api.create)(0x30a0, a);
            assert!(!a.is_null() && !b.is_null() && (api.bind)(a));
            let mut arrays = [0; 2];
            let mut name = 0;
            generate_vao(2, arrays.as_mut_ptr());
            generate(1, &mut name);
            assert_eq!(is_vao(arrays[0]), 0);
            bind(arrays[0]);
            assert_eq!(is_vao(arrays[0]), 1);
            bind_buffer(ARRAY, name);
            bind_buffer(ELEMENT, name);
            let payload = [0u8, 1, 2, 0xff, 10, 11, 20, 21, 30, 31];
            data(ARRAY, 10, payload.as_ptr().cast(), 0x88e4);
            attribute(0, 2, 0x1401, 0, 0, 4usize as *const c_void);
            enable(0, true);
            let old = current(|c| Ok(Arc::downgrade(c.inputs.array.as_ref().unwrap())));
            bind(arrays[1]);
            assert_eq!(current(|c| integer(c, 0x8895)), 0);
            assert_eq!(current(|c| integer(c, 0x8894)), name as i32);
            bind_buffer(ELEMENT, name);
            assert!((api.bind)(b));
            assert_eq!(is_vao(arrays[0]), 0);
            assert_eq!(is_buffer(name), 1);
            bind_buffer(ARRAY, name);
            assert!((api.bind)(a));
            delete(1, &name);
            assert_eq!(is_buffer(name), 0);
            assert_eq!(current(|c| integer(c, 0x8894)), 0);
            assert_eq!(current(|c| integer(c, 0x8895)), 0);
            let mut replacement = 0;
            generate(1, &mut replacement);
            assert_eq!(replacement, name);
            bind_buffer(ARRAY, replacement);
            data(ARRAY, 10, [0u8; 10].as_ptr().cast(), 0x88e4);
            bind(arrays[0]);
            assert_eq!(current(|c| integer(c, 0x8895)), name as i32);
            let captured = current(|c| c.inputs.capture(0, 3, Some((0, 1))));
            assert_eq!(captured, [[[10., 11.], [20., 21.], [30., 31.]]]);
            assert!((api.bind)(b));
            subdata(ARRAY, 4, 2, [42u8, 43].as_ptr().cast());
            bind_buffer(ARRAY, 0);
            assert!((api.bind)(a));
            let changed = current(|c| c.inputs.capture(0, 3, Some((0, 1))));
            assert_eq!(changed[0][0], [42., 43.]);
            assert_eq!(captured[0][0], [10., 11.]);
            assert!(old.upgrade().is_some());
            delete_vao(1, arrays.as_ptr());
            assert_eq!(current(|c| integer(c, 0x85b5)), 0);
            assert!(old.upgrade().is_none());
            assert_eq!(is_buffer(replacement), 1);
            assert_eq!(error(api), 0);
            assert!((api.unbind)(a));
            (api.destroy)(a);
            (api.destroy)(b);
        }
    }

    #[test]
    fn profile_rules_attribute_queries_and_default_components() {
        // SAFETY: checked GL ABI input and output storage for each entry point.
        unsafe {
            let api = &*table();
            for (client, core) in [
                (0x30a2, true),
                (0x30a0, false),
                (g31_abi::DESKTOP_COMPAT, false),
            ] {
                let ctx = (api.create)(client, null_mut());
                assert!((api.bind)(ctx));
                enable(1, true);
                assert_eq!(error(api), if core { INVALID_OPERATION } else { 0 });
                let mut vao = 0;
                generate_vao(1, &mut vao);
                bind(vao);
                let mut buffer = 0;
                generate(1, &mut buffer);
                bind_buffer(ARRAY, buffer);
                attribute(1, 1, 0x1402, 1, 7, 5usize as *const c_void);
                enable(1, true);
                divisor(1, 2);
                bind_buffer(ARRAY, 0);
                for (param, expected) in [
                    (0x8622, 1),
                    (0x8623, 1),
                    (0x8624, 7),
                    (0x8625, 0x1402),
                    (0x886a, 1),
                    (0x88fd, 0),
                    (0x88fe, 2),
                    (0x889f, buffer as i32),
                ] {
                    let mut out = [-9i32; 2];
                    query(1, param, out.as_mut_ptr());
                    assert_eq!(out, [expected, -9]);
                }
                let mut offset = null_mut();
                pointer(1, 0x8645, &mut offset);
                assert_eq!(offset as usize, 5);
                attrib2(1, 3., 5.);
                bind(0);
                let mut values = [-1.; 4];
                query::<f32>(1, CURRENT, values.as_mut_ptr());
                assert_eq!(values, [3., 5., 0., 1.]);
                bind(vao);
                attribute(1, 5, FLOAT, 0, 0, null());
                assert_eq!(error(api), INVALID_VALUE);
                let mut saved = 0i32;
                query(1, 0x8623, &mut saved);
                assert_eq!(saved, 1);
                bind(vao + 5);
                assert_eq!(error(api), INVALID_OPERATION);
                assert_eq!(current(|c| integer(c, 0x85b5)), vao as i32);
                assert_eq!(error(api), 0);
                assert!((api.unbind)(ctx));
                (api.destroy)(ctx);
            }
        }
    }

    #[test]
    fn client_memory_is_explicit_and_never_inferred_from_a_detached_buffer() {
        let xyz = [[1f32, 2., 3.], [4., 5., 6.], [7., 8., 9.]];
        let indices = [u32::MAX, 0, 1];
        // SAFETY: all accepted client reads address these two arrays. An
        // intentionally address-shaped VBO offset must remain an offset.
        unsafe {
            let api = &*table();
            for mode in [0x30a0, g31_abi::DESKTOP_COMPAT, 0x30a2] {
                let ctx = (api.create)(mode, null_mut());
                assert!((api.bind)(ctx));
                let addr = xyz.as_ptr().cast();
                let order = |c: &Binding, base| {
                    VertexOrder::new(
                        &c.inputs.vaos,
                        0,
                        3,
                        Some((indices.as_ptr() as usize, 4)),
                        1,
                        base,
                    )
                };
                attribute(1, 3, FLOAT, 0, 0, addr);
                if mode == 0x30a2 {
                    assert_eq!(error(api), INVALID_OPERATION);
                } else {
                    enable(1, true);
                    assert_eq!(error(api), 0);
                    let mut ptr = null_mut();
                    pointer(1, 0x8645, &mut ptr);
                    assert_eq!(ptr.cast_const(), addr);
                    let captured = current(|c| c.inputs.vaos.gather::<3>(1, &order(c, 1)?));
                    assert_eq!(captured, [xyz]);
                    current(|c| {
                        assert!(order(c, -1).is_err());
                        Ok(())
                    });
                    let mut name = 0;
                    generate(1, &mut name);
                    bind_buffer(ARRAY, name);
                    attribute(1, 3, FLOAT, 0, 0, addr);
                    delete(1, &name);
                    current(|c| {
                        let vao = &c.inputs.vaos;
                        let order = VertexOrder::new(vao, 0, 3, None, 1, 0)?;
                        assert_eq!(vao.gather::<3>(1, &order), Err(INVALID_OPERATION));
                        Ok(())
                    });
                    assert_eq!(error(api), 0);
                }
                let mut name = 0;
                generate_vao(1, &mut name);
                bind(name);
                attribute(1, 3, FLOAT, 0, 0, addr);
                assert_eq!(error(api), INVALID_OPERATION);
                current(|c| {
                    assert!(order(c, 1).is_err());
                    Ok(())
                });
                assert!((api.unbind)(ctx));
                (api.destroy)(ctx);
            }
        }
    }

    #[test]
    fn packed_and_normalized_decoding_checks_the_complete_element() {
        let mut a = Attribute {
            size: 2,
            ty: 0x1400,
            normalized: true,
            ..Default::default()
        };
        assert_eq!(a.read(&[128, 127], 0), Ok([-1., 1., 0., 1.]));
        a.ty = 0x1403;
        assert_eq!(a.read(&[0, 0, 255, 255], 0), Ok([0., 1., 0., 1.]));
        a.ty = HALF;
        assert_eq!(a.read(&[0, 0x3c, 0, 0xc0], 0), Ok([1., -2., 0., 1.]));
        assert_eq!(half(1), 2.0f32.powi(-24));
        assert!(half(0x7e01).is_nan());
        a.ty = FIXED;
        a.size = 1;
        assert_eq!(
            a.read(&(-32768i32).to_le_bytes(), 0),
            Ok([-0.5, 0., 0., 1.])
        );
        a.ty = SIGNED_PACKED;
        a.size = 4;
        let packed = 512u32 | (511 << 10) | (2 << 30);
        assert_eq!(a.read(&packed.to_le_bytes(), 0), Ok([-1., 1., 0., -1.]));
        a.ty = UNSIGNED_PACKED;
        assert_eq!(
            a.read(&(1023u32 | 3 << 30).to_le_bytes(), 0),
            Ok([1., 0., 0., 1.])
        );
        a.ty = 0x1401;
        a.size = BGRA;
        assert_eq!(a.read(&[0, 255, 255, 0], 0), Ok([1., 1., 0., 0.]));
        assert_eq!(a.read(&[0, 0, 0], 0), Err(INVALID_OPERATION));
        assert_eq!(a.read(&[0; 8], usize::MAX), Err(INVALID_OPERATION));
        let packed = Format {
            size: 3,
            ty: UNSIGNED_PACKED,
            integer: false,
            normalized: true,
        };
        assert_eq!(packed.validate(Client::Es), Err(INVALID_OPERATION));
    }

    #[test]
    fn instancing_repeats_selected_attribute_and_uses_context_constants() {
        let mut names = Names::default();
        let buffer = names.bind(71, true).unwrap().unwrap();
        let mut vaos = Arrays::default();
        {
            let mut store = lock(&buffer);
            store.resize(4).unwrap();
            store.data.copy_from_slice(&[32, 40, 64, 80]);
        }
        vaos.zero.attrs[0] = Attribute {
            size: 2,
            ty: 0x1401,
            enabled: true,
            divisor: 2,
            buffer: Some(buffer),
            ..Default::default()
        };
        vaos.values[1] = Value::Float([4., 3., 2., 1.]);
        // SAFETY: all arrays use VAO buffers or disabled generic values.
        let order = unsafe { VertexOrder::new(&vaos, 0, 3, None, 3, 0).unwrap() };
        let captured = unsafe { vaos.gather::<2>(0, &order).unwrap() };
        assert_eq!(
            captured,
            [[[32., 40.]; 3], [[32., 40.]; 3], [[64., 80.]; 3]]
        );
        assert_eq!(
            unsafe { vaos.gather::<2>(1, &order).unwrap() },
            [[[4., 3.]; 3]; 3]
        );
        assert!(unsafe { VertexOrder::new(&vaos, 0, 3, None, usize::MAX, 0).is_err() });
    }
}
