//! Buffer-backed vec2 attributes. Draws retain copied positions and uniform
//! words, so later uploads and name deletion cannot modify queued work.
use super::{dispatch::current, objects::*};
use g31_abi::Handle;
use std::{
    collections::HashMap,
    ffi::c_void,
    ptr::null,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

const INVALID_ENUM: u32 = 0x500;
const TRIANGLES: u32 = 4;
const ARRAY: u32 = 0x8892;
const ELEMENT: u32 = 0x8893;
const LIMIT: usize = 64 << 20;
struct Bytes {
    data: Vec<u8>,
    budget: Arc<AtomicUsize>,
}
impl Bytes {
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

#[derive(Default)]
pub(super) struct Names {
    buffers: HashMap<u32, Option<Store>>,
    last: u32,
    budget: Arc<AtomicUsize>,
}
impl Names {
    fn gen_names(&mut self, n: usize) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        if self.buffers.len().saturating_add(n) > 65536 {
            return Err(OUT_OF_MEMORY);
        }
        let end = self
            .last
            .checked_add(u32::try_from(n).map_err(|_| OUT_OF_MEMORY)?)
            .ok_or(OUT_OF_MEMORY)?;
        self.buffers.try_reserve(n).map_err(|_| OUT_OF_MEMORY)?;
        let start = self.last + 1;
        for k in start..=end {
            self.buffers.insert(k, None);
        }
        self.last = end;
        Ok(start)
    }
    fn bind(&mut self, k: u32) -> Result<Option<Store>> {
        if k == 0 {
            return Ok(None);
        }
        let slot = self.buffers.get_mut(&k).ok_or(INVALID_OPERATION)?;
        Ok(Some(
            slot.get_or_insert_with(|| {
                Arc::new(Mutex::new(Bytes {
                    data: Vec::new(),
                    budget: self.budget.clone(),
                }))
            })
            .clone(),
        ))
    }
}
#[derive(Default)]
struct Attribute {
    buffer: Option<Store>,
    offset: usize,
    stride: usize,
    enabled: bool,
}
#[derive(Default)]
pub(super) struct Inputs {
    array: Option<Store>,
    element: Option<Store>,
    attribute: Attribute,
    uv: Attribute,
    clear: Option<u32>,
    zs: bool,
    depth: f32,
    stencil: u8,
    pending: Vec<Packet>,
}
struct Packet {
    state: Recorded,
    raster: super::raster::State,
    uv: Option<Vec<[[f32; 2]; 3]>>,
    vertices: Vec<[[f32; 2]; 3]>,
}
impl Inputs {
    fn target(&mut self, target: u32) -> Result<&mut Option<Store>> {
        match target {
            ARRAY => Ok(&mut self.array),
            ELEMENT => Ok(&mut self.element),
            _ => Err(INVALID_ENUM),
        }
    }
    fn forget(&mut self, store: &Store) {
        for slot in [
            &mut self.array,
            &mut self.element,
            &mut self.attribute.buffer,
            &mut self.uv.buffer,
        ] {
            if slot.as_ref().is_some_and(|b| Arc::ptr_eq(b, store)) {
                *slot = None
            }
        }
    }
    fn capture(
        &self,
        first: usize,
        count: usize,
        index: Option<(usize, usize)>,
    ) -> Result<Vec<[[f32; 2]; 3]>> {
        self.gather(&self.attribute, first, count, index)
    }
    fn gather(
        &self,
        v: &Attribute,
        first: usize,
        count: usize,
        index: Option<(usize, usize)>,
    ) -> Result<Vec<[[f32; 2]; 3]>> {
        if !v.enabled {
            return Err(INVALID_OPERATION);
        }
        let store = v.buffer.as_ref().ok_or(INVALID_OPERATION)?;
        if let Some((at, width)) = index {
            let indices = self.element.as_ref().ok_or(INVALID_OPERATION)?;
            let size = count.checked_mul(width).ok_or(INVALID_OPERATION)?;
            let end = at.checked_add(size).ok_or(INVALID_OPERATION)?;
            // Copy indices before borrowing vertices. The same object may be
            // both the element array and the source of vertex attributes.
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(size).map_err(|_| OUT_OF_MEMORY)?;
            bytes.extend_from_slice(lock(indices).data.get(at..end).ok_or(INVALID_OPERATION)?);
            g31_linux::indexed_pairs(&lock(store).data, v.offset, v.stride, &bytes, width, 0)
        } else {
            g31_linux::vertex_pairs(&lock(store).data, v.offset, v.stride, first, count)
        }
        .map_err(|_| INVALID_OPERATION)
    }
}

unsafe extern "C" fn generate(n: i32, out: *mut u32) {
    current(|c| {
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
    current(|c| {
        Ok(lock(&c.objects)
            .buffers
            .buffers
            .get(&k)
            .is_some_and(Option::is_some) as u8)
    })
}
extern "C" fn bind_buffer(target: u32, name: u32) {
    current(|c| {
        let slot = c.inputs.target(target)?;
        *slot = lock(&c.objects).buffers.bind(name)?;
        Ok(())
    })
}
unsafe extern "C" fn delete(n: i32, keys: *const u32) {
    current(|c| {
        if n < 0 || (n > 0 && keys.is_null()) {
            return Err(INVALID_VALUE);
        }
        let mut group = lock(&c.objects);
        for i in 0..n as usize {
            // SAFETY: caller supplied n readable names.
            let key = unsafe { keys.add(i).read() };
            if let Some(Some(store)) = group.buffers.buffers.remove(&key) {
                c.inputs.forget(&store)
            }
        }
        Ok(())
    })
}
unsafe extern "C" fn data(target: u32, size: isize, src: *const c_void, usage: u32) {
    current(|c| {
        if !matches!(usage,0x88e0..=0x88e2|0x88e4..=0x88e6|0x88e8..=0x88ea) {
            return Err(INVALID_ENUM);
        }
        let n = usize::try_from(size).map_err(|_| INVALID_VALUE)?;
        let mut b = lock(c.inputs.target(target)?.as_ref().ok_or(INVALID_OPERATION)?);
        b.resize(n)?;
        if src.is_null() {
            b.data.fill(0)
        } else if n > 0 {
            // SAFETY: the source is a caller-owned byte span, never retained.
            unsafe { std::ptr::copy_nonoverlapping(src.cast(), b.data.as_mut_ptr(), n) }
        }
        Ok(())
    })
}
unsafe extern "C" fn subdata(target: u32, offset: isize, size: isize, src: *const c_void) {
    current(|c| {
        let n = usize::try_from(size).map_err(|_| INVALID_VALUE)?;
        let from = usize::try_from(offset).map_err(|_| INVALID_VALUE)?;
        let mut b = lock(c.inputs.target(target)?.as_ref().ok_or(INVALID_OPERATION)?);
        let dst = b
            .data
            .get_mut(from..from.checked_add(n).ok_or(INVALID_VALUE)?)
            .ok_or(INVALID_VALUE)?;
        if n > 0 {
            if src.is_null() {
                return Err(INVALID_VALUE);
            }
            // SAFETY: both ranges have n bytes and no mapped pointers are exposed.
            unsafe { std::ptr::copy_nonoverlapping(src.cast(), dst.as_mut_ptr(), n) }
        }
        Ok(())
    })
}
unsafe extern "C" fn attribute(
    index: u32,
    size: i32,
    ty: u32,
    _normalized: u8,
    stride: i32,
    pointer: *const c_void,
) {
    current(|c| {
        if index > 1 || size != 2 || stride < 0 {
            return Err(INVALID_VALUE);
        }
        if ty != 0x1406 {
            return Err(INVALID_ENUM);
        }
        let buffer = c.inputs.array.clone().ok_or(INVALID_OPERATION)?;
        let attr = if index == 0 {
            &mut c.inputs.attribute
        } else {
            &mut c.inputs.uv
        };
        attr.buffer = Some(buffer);
        attr.offset = pointer as usize;
        attr.stride = stride as usize;
        Ok(())
    })
}
fn enable(index: u32, value: bool) {
    current(|c| {
        if index > 1 {
            return Err(INVALID_VALUE);
        }
        if index == 0 {
            c.inputs.attribute.enabled = value;
        } else {
            c.inputs.uv.enabled = value;
        }
        Ok(())
    })
}
extern "C" fn enabled(index: u32) {
    enable(index, true)
}
extern "C" fn disabled(index: u32) {
    enable(index, false)
}
fn draw(mode: u32, first: i32, count: i32, index: Option<(usize, usize)>) {
    current(|c| {
        if mode != TRIANGLES {
            return Err(INVALID_ENUM);
        }
        if first < 0 || count < 0 {
            return Err(INVALID_VALUE);
        }
        let count = (count as usize) / 3 * 3;
        if count == 0 {
            return Ok(());
        }
        if c.inputs.clear.is_none() {
            return Err(INVALID_OPERATION);
        }
        let queued: usize = c.inputs.pending.iter().map(|p| p.vertices.len()).sum();
        if queued + count / 3 > g31_linux::MAX_BATCH_DRAWS {
            return Err(OUT_OF_MEMORY);
        }
        let state = c.record()?;
        let vertices = if state.program.active_attribute().is_some() {
            c.inputs.capture(first as usize, count, index)?
        } else {
            let mut v = Vec::new();
            v.try_reserve_exact(count / 3).map_err(|_| OUT_OF_MEMORY)?;
            v.resize(count / 3, [[0.; 2]; 3]);
            v
        };
        let uv = if state.program.uv_attribute().is_some() {
            Some(
                c.inputs
                    .gather(&c.inputs.uv, first as usize, count, index)?,
            )
        } else {
            None
        };
        c.inputs.pending.try_reserve(1).map_err(|_| OUT_OF_MEMORY)?;
        c.inputs.pending.push(Packet {
            state,
            vertices,
            uv,
            raster: c.raster,
        });
        Ok(())
    })
}
extern "C" fn arrays(mode: u32, first: i32, count: i32) {
    draw(mode, first, count, None)
}
unsafe extern "C" fn elements(mode: u32, count: i32, ty: u32, offset: *const c_void) {
    let n = match ty {
        0x1401 => 1,
        0x1403 => 2,
        0x1405 => 4,
        _ => {
            super::dispatch::record_error(INVALID_ENUM);
            return;
        }
    };
    draw(mode, 0, count, Some((offset as usize, n)))
}

pub(super) extern "C" fn begin(color: u32) {
    current(|c| {
        c.inputs.pending.clear();
        c.inputs.clear = Some(color);
        Ok(())
    })
}
pub(super) extern "C" fn configure(w: u32, h: u32, depth_stencil: bool) {
    current(|c| {
        if !c.inputs.pending.is_empty() {
            return Err(INVALID_OPERATION);
        }
        c.raster.initialize(w, h);
        c.inputs.zs = depth_stencil;
        c.inputs.depth = 1.;
        c.inputs.stencil = 0;
        Ok(())
    })
}
pub(super) extern "C" fn clear_mask(mask: u32, color: u32) -> u32 {
    current(|c| {
        if mask & !(0x4000 | 0x100 | 0x400) != 0 {
            return Ok(INVALID_VALUE);
        }
        if mask & 0x4000 != 0 && !c.raster.full_clear() {
            return Ok(INVALID_OPERATION);
        }
        if c.inputs.zs {
            if !c.inputs.pending.is_empty() && mask != 0x4500 {
                return Ok(INVALID_OPERATION);
            }
            if !c.raster.valid_zs_clear(mask) {
                return Ok(INVALID_OPERATION);
            }
            let (depth, stencil) = c.raster.ds_clear();
            if mask & 0x100 != 0 {
                c.inputs.depth = depth
            }
            if mask & 0x400 != 0 {
                c.inputs.stencil = stencil
            }
        }
        if mask & 0x4000 != 0 {
            c.inputs.pending.clear();
            c.inputs.clear = Some(color);
        }
        Ok(0)
    })
}
pub(super) extern "C" fn pending() -> bool {
    current(|c| Ok(!c.inputs.pending.is_empty()))
}
pub(super) unsafe extern "C" fn flush(
    render: Handle,
    storage: Handle,
    width: u32,
    height: u32,
    stride: u32,
    format: u32,
) -> i32 {
    let count = current(|c| {
        let count: usize = c.inputs.pending.iter().map(|p| p.vertices.len()).sum();
        if count == 0 {
            c.inputs.clear = None;
        }
        Ok(count)
    });
    if count == 0 {
        return 0;
    }
    // SAFETY: the caller pins both handles for the entire submission.
    let (Some(device), Some(dst)) = (
        unsafe { render.cast::<g31_linux::Device>().as_ref() },
        unsafe { storage.cast::<g31_linux::Buffer>().as_ref() },
    ) else {
        return -1;
    };
    let bgra = match &format.to_le_bytes() {
        b"AR24" | b"XR24" => true,
        b"AB24" | b"XB24" => false,
        _ => return g31_abi::INVALID_LAYOUT,
    };
    let mut draws = Vec::new();
    if draws.try_reserve_exact(count).is_err() {
        return g31_abi::NO_MEMORY;
    }
    // Validate and reserve all host state before consuming packets. After
    // this point a failed or uncertain submission must never be replayed.
    if width == 0
        || height == 0
        || width > 16384
        || height > 16384
        || stride < width * 4
        || !stride.is_multiple_of(64)
        || u64::from(height) * u64::from(stride) > dst.size()
        || dst.file_id() != device.id()
        || dst.is_heap()
    {
        return g31_abi::INVALID_LAYOUT;
    }
    let mut images = Vec::new();
    if images.try_reserve_exact(count).is_err() {
        return g31_abi::NO_MEMORY;
    }
    let Some((depth, stencil, zs)) =
        current(|c| Ok(Some((c.inputs.depth, c.inputs.stencil, c.inputs.zs))))
    else {
        return -1;
    };
    let pitch = (width * 4).next_multiple_of(64);
    let storage = if zs {
        let Ok(depth) = device.allocate(pitch * height, g31_linux::MemoryKind::Data) else {
            return g31_abi::NO_MEMORY;
        };
        Some(depth)
    } else {
        None
    };
    let depth = storage.as_ref().map(|buffer| g31_linux::DepthStencil {
        buffer,
        stride: pitch,
        clear_depth: depth,
        clear_stencil: stencil,
    });
    // Keep queued work recoverable on resource preparation failures. A
    // submitted command is consumed only once, even on an unknown result.
    let prepared = current(|c| {
        for packet in &c.inputs.pending {
            let sample = match packet
                .state
                .texture
                .as_ref()
                .map(|s| s.prepare(device))
                .transpose()
            {
                Ok(t) => t,
                Err(e) => {
                    return Ok(Some(if e.kind() == std::io::ErrorKind::OutOfMemory {
                        g31_abi::NO_MEMORY
                    } else {
                        g31_abi::INVALID_LAYOUT
                    }));
                }
            };
            images.push(sample);
        }
        Ok(Some(0))
    });
    if prepared != Some(0) {
        return prepared.unwrap_or(-1);
    }
    let Some((clear, commands)) = current(|c| {
        Ok(c.inputs
            .clear
            .take()
            .map(|bg| (bg, std::mem::take(&mut c.inputs.pending))))
    }) else {
        return -1;
    };
    for (packet, image) in commands.iter().zip(&images) {
        let Ok(mut state) = packet.raster.resolve(height, true, zs) else {
            return g31_abi::INVALID_LAYOUT;
        };
        for (i, points) in packet.vertices.iter().enumerate() {
            state.uv = packet.uv.as_ref().map(|v| v[i]);
            draws.push(g31_linux::RasterDraw {
                state,
                texture: image.as_ref(),
                draw: g31_linux::BatchDraw {
                    program: &packet.state.program,
                    uniforms: &packet.state.values,
                    triangle: g31_linux::Triangle {
                        size: [width, height],
                        stride,
                        points: *points,
                        clear: clear.to_le_bytes(),
                        color: [0; 4],
                    },
                },
            });
        }
    }
    let submitted = device.draw_raster_batch(&draws, dst, bgra, depth, &[]);
    if submitted
        .and_then(|f| f.wait(std::time::Duration::from_secs(5)))
        .is_ok()
    {
        0
    } else {
        -1
    }
}
pub(super) fn lookup(name: &[u8]) -> *const c_void {
    match name {
        b"glGenBuffers" => generate as _,
        b"glBindBuffer" => bind_buffer as _,
        b"glDeleteBuffers" => delete as _,
        b"glIsBuffer" => is_buffer as _,
        b"glBufferData" => data as _,
        b"glBufferSubData" => subdata as _,
        b"glVertexAttribPointer" => attribute as _,
        b"glEnableVertexAttribArray" => enabled as _,
        b"glDisableVertexAttribArray" => disabled as _,
        b"glDrawArrays" => arrays as _,
        b"glDrawElements" => elements as _,
        _ => null(),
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
        let buf = names.bind(name).unwrap().unwrap();
        let mut inputs = Inputs {
            element: Some(buf.clone()),
            attribute: Attribute {
                offset: 4,
                stride: 12,
                enabled: true,
                buffer: Some(buf.clone()),
            },
            ..Inputs::default()
        };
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
