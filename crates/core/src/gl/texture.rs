//! Per-share-group texture names and per-context units. A recording pins the
//! selected image and sampler together. A subsequent upload may mutate a
//! unique CPU store, but never an in-flight or externally owned generation.
use super::framebuffer::{Plane, synchronize};
use super::{dispatch::current, objects::*};
use crate::interop::{self, Image};
use g31_linux::{Device, Filter, SampledImage, Sampler, Wrap};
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
const TARGET: u32 = 0x0de1;
pub(super) const UNIT0: u32 = 0x84c0;
pub(super) const UNITS: usize = 32;
const RGBA: u32 = 0x1908;
const RGBA8: u32 = 0x8058;
const RGB: u32 = 0x1907;
const BGRA: u32 = 0x80e1;
const RED: u32 = 0x1903;
const RG: u32 = 0x8227;
const U8: u32 = 0x1401;
const MAX_STORAGE: usize = 96 << 20;
const NEAREST: i32 = 0x2600;
const LINEAR: i32 = 0x2601;
const REPEAT: i32 = 0x2901;
const CLAMP: i32 = 0x812f;
const MIRRORED: i32 = 0x8370;
const MAG_FILTER: u32 = 0x2800;
const MIN_FILTER: u32 = 0x2801;
const WRAP_S: u32 = 0x2802;
const WRAP_T: u32 = 0x2803;
const MAX_LEVEL: u32 = 0x813d;
const BASE_LEVEL: u32 = 0x813c;

struct Pixels {
    budget: Arc<AtomicUsize>,
    bytes: Vec<u8>,
}
impl Pixels {
    fn new(budget: &Arc<AtomicUsize>, size: [u32; 2]) -> Result<Self> {
        let len = (size[0] as usize)
            .checked_mul(size[1] as usize)
            .and_then(|v| v.checked_mul(4))
            .ok_or(OUT_OF_MEMORY)?;
        budget
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                n.checked_add(len).filter(|n| *n <= MAX_STORAGE)
            })
            .map_err(|_| OUT_OF_MEMORY)?;
        let mut bytes = Vec::new();
        if bytes.try_reserve_exact(len).is_err() {
            budget.fetch_sub(len, Ordering::AcqRel);
            return Err(OUT_OF_MEMORY);
        }
        bytes.resize(len, 0);
        Ok(Self {
            budget: budget.clone(),
            bytes,
        })
    }
}
impl Drop for Pixels {
    fn drop(&mut self) {
        self.budget.fetch_sub(self.bytes.len(), Ordering::AcqRel);
    }
}
enum Source {
    Owned(Pixels),
    External(Arc<Image>),
    Rendered(Plane),
}
impl Source {
    fn buffer(&self) -> Option<&g31_linux::Buffer> {
        match self {
            Self::Rendered(p) => Some(&p.buffer),
            Self::External(img) => Some(&img.planes[0].buffer),
            Self::Owned(_) => None,
        }
    }
}
struct Level {
    size: [u32; 2],
    source: Source,
    gpu: Mutex<Option<(u64, Sampler, SampledImage)>>,
}
impl Level {
    fn new(size: [u32; 2], source: Source) -> Self {
        Self {
            size,
            source,
            gpu: Mutex::new(None),
        }
    }
}
#[derive(Clone)]
pub(super) struct Sample {
    level: Arc<Level>,
    chain: Option<Arc<Mips>>,
    sampler: Sampler,
}
struct Mips {
    levels: Vec<Arc<Level>>,
    gpu: Mutex<Option<(u64, Sampler, SampledImage)>>,
}
/// Hold a shared source through submission and the terminal fragment wait.
/// A descriptor cache entry itself must not keep a permanent read lease.
pub(super) struct Prepared {
    pub(super) image: SampledImage,
    _read: Option<g31_linux::ImageRead>,
}
impl Sample {
    pub(super) fn prepare(&self, device: &Device) -> std::io::Result<Prepared> {
        // The same level can be recorded before another context fails
        // to finish writing it. Recheck even on a descriptor cache hit.
        let pin = self
            .level
            .source
            .buffer()
            .map(|b| b.image_read())
            .transpose()?;
        Ok(Prepared {
            image: self.descriptor(device)?,
            _read: pin,
        })
    }

    fn descriptor(&self, device: &Device) -> std::io::Result<SampledImage> {
        let level = &self.level;
        if let Some(mips) = &self.chain {
            let mut gpu = lock(&mips.gpu);
            if let Some((id, params, image)) = &*gpu
                && *id == device.id()
                && *params == self.sampler
            {
                return Ok(image.clone());
            }
            let mut src = [&[][..]; 15];
            for (dst, level) in src.iter_mut().zip(&mips.levels) {
                let Source::Owned(data) = &level.source else {
                    return Err(std::io::ErrorKind::Unsupported.into());
                };
                *dst = &data.bytes;
            }
            let image = device.upload_levels_clamped(
                level.size,
                &src[..mips.levels.len()],
                self.sampler,
            )?;
            *gpu = Some((device.id(), self.sampler, image.clone()));
            return Ok(image);
        }
        let mut cache = lock(&level.gpu);
        if let Some((id, params, image)) = &*cache
            && *id == device.id()
            && *params == self.sampler
        {
            return Ok(image.clone());
        }
        let result = match &level.source {
            Source::Rendered(p) => device.sample_linear_with_sampler(
                &p.buffer,
                p.offset,
                level.size,
                p.stride,
                p.format,
                self.sampler,
            )?,
            Source::Owned(pixels) => {
                device.upload_rgba8_with_sampler(level.size, &pixels.bytes, self.sampler)?
            }
            Source::External(image) => {
                let p = &image.planes[0];
                device.sample_linear_with_sampler(
                    &p.buffer,
                    p.offset,
                    level.size,
                    p.stride,
                    image.format,
                    self.sampler,
                )?
            }
        };
        *cache = Some((device.id(), self.sampler, result.clone()));
        Ok(result)
    }
}

#[derive(Debug, Clone, Copy)]
struct Params {
    min: i32,
    mag: i32,
    s: i32,
    t: i32,
    max_level: i32,
}
impl Default for Params {
    fn default() -> Self {
        Self {
            min: 0x2702,
            mag: LINEAR,
            s: REPEAT,
            t: REPEAT,
            max_level: 1000,
        }
    }
}
impl Params {
    fn set(&mut self, p: u32, v: i32) -> Result<()> {
        match p {
            MIN_FILTER if matches!(v, NEAREST | LINEAR | 0x2700..=0x2703) => self.min = v,
            MAG_FILTER if matches!(v, NEAREST | LINEAR) => self.mag = v,
            WRAP_S | WRAP_T if matches!(v, REPEAT | CLAMP | MIRRORED) => {
                if p == WRAP_S {
                    self.s = v
                } else {
                    self.t = v
                }
            }
            BASE_LEVEL if v == 0 => {}
            MAX_LEVEL if v >= 0 => self.max_level = v,
            BASE_LEVEL | MAX_LEVEL => return Err(INVALID_VALUE),
            _ => return Err(INVALID_ENUM),
        }
        Ok(())
    }
    fn get(self, p: u32) -> Result<i32> {
        Ok(match p {
            MIN_FILTER => self.min,
            MAG_FILTER => self.mag,
            WRAP_S => self.s,
            WRAP_T => self.t,
            MAX_LEVEL => self.max_level,
            BASE_LEVEL => 0,
            _ => return Err(INVALID_ENUM),
        })
    }
    fn sampler(self, mip: bool) -> Sampler {
        let wrap = |v| match v {
            CLAMP => Wrap::Clamp,
            MIRRORED => Wrap::Mirrored,
            _ => Wrap::Repeat,
        };
        Sampler {
            min: if matches!(self.min, NEAREST | 0x2700 | 0x2702) {
                Filter::Nearest
            } else {
                Filter::Linear
            },
            mag: if self.mag == LINEAR {
                Filter::Linear
            } else {
                Filter::Nearest
            },
            wrap: [wrap(self.s), wrap(self.t)],
            mip: if mip {
                Some(if self.min >= 0x2702 {
                    Filter::Linear
                } else {
                    Filter::Nearest
                })
            } else {
                None
            },
        }
    }
}
#[derive(Default)]
pub(super) struct Texture {
    params: Params,
    level: Option<Arc<Level>>,
    higher: [Option<Arc<Level>>; 14],
    chain: Option<Arc<Mips>>,
    immutable: bool,
}
fn mip_extent(base: [u32; 2], index: usize) -> [u32; 2] {
    base.map(|n| (n >> index).max(1))
}
fn levels_for(size: [u32; 2]) -> usize {
    size[0]
        .max(size[1])
        .checked_ilog2()
        .map_or(0, |n| n as usize + 1)
}
impl Texture {
    fn at_mut(&mut self, index: i32) -> Result<&mut Option<Arc<Level>>> {
        if index == 0 {
            return Ok(&mut self.level);
        }
        self.higher
            .get_mut(index.wrapping_sub(1) as usize)
            .ok_or(INVALID_VALUE)
    }
    fn snapshot(&mut self) -> Result<Sample> {
        let base = self.level.as_ref().ok_or(INVALID_OPERATION)?;
        if base.size.contains(&0) || base.source.buffer().is_some_and(|b| b.image_failed()) {
            return Err(INVALID_OPERATION);
        }
        let mut n = levels_for(base.size).min(self.params.max_level as usize + 1);
        if self.immutable {
            n = n.min(1 + self.higher.iter().take_while(|l| l.is_some()).count());
        }
        let mip = self.params.min >= 0x2700 && n > 1;
        if mip
            && self
                .chain
                .as_ref()
                .is_none_or(|chain| chain.levels.len() != n)
        {
            let mut levels = Vec::new();
            levels.try_reserve_exact(n).map_err(|_| OUT_OF_MEMORY)?;
            for i in 0..n {
                let level = if i == 0 {
                    base
                } else {
                    self.higher[i - 1].as_ref().ok_or(INVALID_OPERATION)?
                };
                if level.size != mip_extent(base.size, i)
                    || !matches!(level.source, Source::Owned(_))
                {
                    return Err(INVALID_OPERATION);
                }
                levels.push(level.clone());
            }
            self.chain = Some(Arc::new(Mips {
                levels,
                gpu: Mutex::new(None),
            }));
        }
        Ok(Sample {
            level: base.clone(),
            chain: if mip { self.chain.clone() } else { None },
            sampler: self.params.sampler(mip),
        })
    }
}
pub(super) type Slot = Arc<Mutex<Texture>>;
pub(super) fn dimensions(slot: &Slot) -> Option<[u32; 2]> {
    Some(lock(slot).level.as_ref()?.size)
}
pub(super) fn render_target(slot: &Slot, device: &Device) -> Result<Plane> {
    let mut tex = lock(slot);
    let old = tex.level.as_ref().ok_or(INVALID_OPERATION)?;
    let size = old.size;
    match &old.source {
        Source::External(source) => Plane::imported(source)?.local(device),
        Source::Rendered(plane) => plane.local(device),
        Source::Owned(store) => {
            let plane = Plane::allocate(device, size)?;
            for (i, row) in store.bytes.chunks_exact(size[0] as usize * 4).enumerate() {
                plane
                    .buffer
                    .write(i as u64 * u64::from(plane.stride), row)
                    .map_err(|_| INVALID_OPERATION)?;
            }
            tex.level = Some(Arc::new(Level::new(size, Source::Rendered(plane.clone()))));
            tex.chain = None;
            Ok(plane)
        }
    }
}
#[derive(Default)]
pub(super) struct Names {
    names: HashMap<u32, Option<Slot>>,
    last: u32,
    budget: Arc<AtomicUsize>,
}
impl Names {
    pub(super) fn lookup(&self, id: u32) -> Result<Slot> {
        self.names
            .get(&id)
            .and_then(Clone::clone)
            .ok_or(INVALID_OPERATION)
    }
    fn generate(&mut self, n: usize) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        if self.names.len().saturating_add(n) > 65536 {
            return Err(OUT_OF_MEMORY);
        }
        self.names.try_reserve(n).map_err(|_| OUT_OF_MEMORY)?;
        // Legacy binding can create an arbitrary unused name ahead of
        // the generator. Never replace such a texture with a reservation.
        let mut next = self.last;
        let mut free = 0;
        while free < n {
            next = next.checked_add(1).ok_or(OUT_OF_MEMORY)?;
            free = if self.names.contains_key(&next) {
                0
            } else {
                free + 1
            };
        }
        self.last = next;
        let first = next - (n as u32 - 1);
        for id in first..=self.last {
            self.names.insert(id, None);
        }
        Ok(first)
    }
    fn acquire(&mut self, key: u32, implicit: bool) -> Result<Slot> {
        if !self.names.contains_key(&key) && implicit {
            if self.names.len() >= 65536 {
                return Err(OUT_OF_MEMORY);
            }
            self.names.try_reserve(1).map_err(|_| OUT_OF_MEMORY)?;
            self.names.insert(key, None);
        }
        let slot = self.names.get_mut(&key).ok_or(INVALID_OPERATION)?;
        Ok(slot.get_or_insert_with(Slot::default).clone())
    }
}
#[derive(Clone, Copy)]
struct Unpack {
    alignment: usize,
    row_length: usize,
    skip_pixels: usize,
    skip_rows: usize,
}
impl Default for Unpack {
    fn default() -> Self {
        Self {
            alignment: 4,
            row_length: 0,
            skip_pixels: 0,
            skip_rows: 0,
        }
    }
}
struct Rows {
    start: usize,
    pitch: usize,
    row_bytes: usize,
    format: u32,
}
impl Unpack {
    fn rows(self, size: [u32; 2], format: u32, ty: u32) -> Result<Rows> {
        if ty != U8 {
            return Err(INVALID_ENUM);
        }
        let bpp = match format {
            RGBA | BGRA => 4,
            RGB => 3,
            RED => 1,
            RG => 2,
            _ => return Err(INVALID_ENUM),
        };
        let [w, h] = size.map(|n| n as usize);
        let width = if self.row_length == 0 {
            w
        } else {
            self.row_length
        };
        let pitch = width
            .checked_mul(bpp)
            .and_then(|v| v.checked_next_multiple_of(self.alignment))
            .ok_or(INVALID_VALUE)?;
        let start = self
            .skip_rows
            .checked_mul(pitch)
            .and_then(|v| v.checked_add(self.skip_pixels.checked_mul(bpp)?))
            .ok_or(INVALID_VALUE)?;
        let row_bytes = w.checked_mul(bpp).ok_or(INVALID_VALUE)?;
        start
            .checked_add(
                pitch
                    .checked_mul(h.saturating_sub(1))
                    .ok_or(INVALID_VALUE)?,
            )
            .and_then(|v| v.checked_add(row_bytes))
            .filter(|v| *v <= isize::MAX as usize)
            .ok_or(INVALID_VALUE)?;
        Ok(Rows {
            start,
            pitch,
            row_bytes,
            format,
        })
    }
}
impl Rows {
    /// SAFETY: the caller provides the required source bytes in the unpack
    /// layout, excluding padding beyond the last active row.
    unsafe fn copy(
        &self,
        base: *const c_void,
        size: [u32; 2],
        dst: &mut [u8],
        at: [u32; 2],
        dst_width: u32,
    ) {
        if size.contains(&0) {
            return;
        }
        let w = size[0] as usize;
        for y in 0..size[1] as usize {
            let from = self.start + y * self.pitch;
            let offset = 4 * ((at[1] as usize + y) * dst_width as usize + at[0] as usize);
            let output = &mut dst[offset..offset + 4 * w];
            // SAFETY: checked end arithmetic, caller guarantees active rows.
            let row =
                unsafe { std::slice::from_raw_parts(base.cast::<u8>().add(from), self.row_bytes) };
            if self.format == RGBA {
                output.copy_from_slice(row);
                continue;
            }
            for (p, rgba) in row
                .chunks_exact(self.row_bytes / w)
                .zip(output.as_chunks_mut::<4>().0)
            {
                *rgba = match self.format {
                    RGB => [p[0], p[1], p[2], 255],
                    BGRA => [p[2], p[1], p[0], p[3]],
                    RED => [p[0], 0, 0, 255],
                    _ => [p[0], p[1], 0, 255],
                }
            }
        }
    }
}

#[derive(Default)]
pub(super) struct Units {
    active: usize,
    default_texture: Slot,
    textures: [Option<Slot>; UNITS],
    unpack: Unpack,
}
impl Units {
    fn unit(&self, i: usize) -> &Slot {
        self.textures[i].as_ref().unwrap_or(&self.default_texture)
    }
    fn active(&self, target: u32) -> Result<&Slot> {
        if target != TARGET {
            return Err(INVALID_ENUM);
        }
        Ok(self.unit(self.active))
    }
    pub(super) fn capture(&self, index: i32) -> Result<Sample> {
        if !(0..UNITS as i32).contains(&index) {
            return Err(INVALID_OPERATION);
        }
        lock(self.unit(index as usize)).snapshot()
    }
}
unsafe extern "C" fn generate(n: i32, out: *mut u32) {
    current(|c| {
        if n < 0 || (n > 0 && out.is_null()) {
            return Err(INVALID_VALUE);
        }
        let first = lock(&c.objects).textures.generate(n as usize)?;
        // SAFETY: caller supplied space for n texture names.
        for i in 0..n {
            unsafe { out.add(i as usize).write(first + i as u32) }
        }
        Ok(())
    })
}
unsafe extern "C" fn delete(n: i32, ptr: *const u32) {
    if !synchronize() {
        return;
    }
    current(|c| {
        if n < 0 || (n > 0 && ptr.is_null()) {
            return Err(INVALID_VALUE);
        }
        let mut objects = lock(&c.objects);
        for i in 0..n as usize {
            // SAFETY: caller supplies n readable names.
            let key = unsafe { ptr.add(i).read() };
            if let Some(Some(tex)) = objects.textures.names.remove(&key) {
                c.frames.forget_texture(&tex);
                for (unit, slot) in c.textures.textures.iter_mut().enumerate() {
                    if slot.as_ref().is_some_and(|v| Arc::ptr_eq(v, &tex)) {
                        *slot = None;
                        if c.compatibility {
                            c.legacy.bound_texture(unit, 0);
                        }
                    }
                }
            }
        }
        Ok(())
    })
}
extern "C" fn is_texture(id: u32) -> u8 {
    current(|c| {
        Ok(lock(&c.objects)
            .textures
            .names
            .get(&id)
            .is_some_and(Option::is_some) as u8)
    })
}
extern "C" fn bind(target: u32, id: u32) {
    current(|c| {
        if target != TARGET {
            return Err(INVALID_ENUM);
        }
        if c.compatibility {
            return super::legacy::bind_texture(c, id);
        }
        bind_name(c, id)
    })
}
pub(super) fn bind_name(c: &mut Binding, id: u32) -> Result<()> {
    let tex = if id == 0 {
        None
    } else {
        Some(lock(&c.objects).textures.acquire(id, c.compatibility)?)
    };
    c.textures.textures[c.textures.active] = tex;
    if c.compatibility {
        c.legacy.bound_texture(c.textures.active, id);
    }
    Ok(())
}
pub(super) fn select(c: &mut Binding, unit: u32) -> Result<()> {
    let id = unit.wrapping_sub(UNIT0) as usize;
    if id >= UNITS {
        return Err(INVALID_ENUM);
    }
    c.textures.active = id;
    if c.compatibility {
        c.legacy.select_texture(id);
    }
    Ok(())
}
extern "C" fn active(unit: u32) {
    current(|c| {
        if c.compatibility {
            super::legacy::active_texture(c, unit)
        } else {
            select(c, unit)
        }
    })
}
extern "C" fn pixel_store(name: u32, value: i32) {
    current(|c| {
        let n = usize::try_from(value).map_err(|_| INVALID_VALUE)?;
        let unpack = &mut c.textures.unpack;
        match name {
            0x0cf5 if matches!(n, 1 | 2 | 4 | 8) => unpack.alignment = n,
            0x0cf5 => return Err(INVALID_VALUE),
            0x0cf2 => unpack.row_length = n,
            0x0cf3 => unpack.skip_rows = n,
            0x0cf4 => unpack.skip_pixels = n,
            _ => return Err(INVALID_ENUM),
        }
        Ok(())
    })
}
pub(super) fn parameter(c: &Binding, target: u32, p: u32, v: i32) -> Result<()> {
    lock(c.textures.active(target)?).params.set(p, v)
}
extern "C" fn param(target: u32, p: u32, v: i32) {
    current(|c| {
        if c.compatibility {
            super::legacy::parameter(c, target, p, v)
        } else {
            parameter(c, target, p, v)
        }
    })
}
extern "C" fn paramf(target: u32, p: u32, v: f32) {
    param(target, p, v.round() as i32)
}
unsafe extern "C" fn get_param(target: u32, p: u32, out: *mut i32) {
    current(|c| {
        if out.is_null() {
            return Err(INVALID_VALUE);
        }
        let v = lock(c.textures.active(target)?).params.get(p)?;
        // SAFETY: only scalar pnames are accepted.
        unsafe { out.write(v) }
        Ok(())
    })
}
fn extent(width: i32, height: i32) -> Result<[u32; 2]> {
    if !(0..=16384).contains(&width) || !(0..=16384).contains(&height) {
        return Err(INVALID_VALUE);
    }
    Ok([width as u32, height as u32])
}
unsafe extern "C" fn image(
    target: u32,
    level: i32,
    internal: i32,
    w: i32,
    h: i32,
    border: i32,
    format: u32,
    ty: u32,
    src: *const c_void,
) {
    if !synchronize() {
        return;
    }
    current(|c| {
        let slot = c.textures.active(target)?;
        if !(0..=14).contains(&level) || border != 0 || w > 16384 >> level || h > 16384 >> level {
            return Err(INVALID_VALUE);
        }
        if !matches!(
            (internal as u32, format),
            (RGBA | RGBA8, RGBA | BGRA)
                | (RGB | 0x8051, RGB)
                | (RED | 0x8229, RED)
                | (RG | 0x822b, RG)
        ) {
            return Err(INVALID_OPERATION);
        }
        let size = extent(w, h)?;
        let rows = c.textures.unpack.rows(size, format, ty)?;
        let budget = lock(&c.objects).textures.budget.clone();
        let mut texture = lock(slot);
        if texture.immutable {
            return Err(INVALID_OPERATION);
        }
        let mut bytes = Pixels::new(&budget, size)?;
        if !src.is_null() {
            // SAFETY: glTexImage2D owns no caller memory after this call.
            unsafe {
                rows.copy(src, size, &mut bytes.bytes, [0; 2], size[0]);
            }
        }
        *texture.at_mut(level)? = Some(Arc::new(Level::new(size, Source::Owned(bytes))));
        texture.chain = None;
        Ok(())
    })
}
unsafe extern "C" fn sub(
    target: u32,
    level: i32,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    format: u32,
    ty: u32,
    src: *const c_void,
) {
    if !synchronize() {
        return;
    }
    current(|c| {
        if !(0..=14).contains(&level) || x < 0 || y < 0 {
            return Err(INVALID_VALUE);
        }
        let size = extent(w, h)?;
        let at = [x as u32, y as u32];
        let rows = c.textures.unpack.rows(size, format, ty)?;
        let budget = lock(&c.objects).textures.budget.clone();
        let mut tex = lock(c.textures.active(target)?);
        tex.chain = None;
        let old = tex.at_mut(level)?.as_mut().ok_or(INVALID_OPERATION)?;
        let full = old.size;
        if (0..2).any(|i| at[i].checked_add(size[i]).is_none_or(|end| end > full[i])) {
            return Err(INVALID_VALUE);
        }
        if size.contains(&0) {
            return Ok(());
        }
        if src.is_null() {
            return Err(INVALID_VALUE);
        }
        if let Source::Rendered(existing) = &old.source {
            let mut data = Pixels::new(&budget, size)?;
            // SAFETY: validated rectangle and client rows, copied before any writes.
            unsafe { rows.copy(src, size, &mut data.bytes, [0; 2], size[0]) }
            // A draw on the default surface may sample this level even
            // after unbinding the FBO that produced it. Preserve that BO.
            let forked = Arc::strong_count(old) > 1;
            let device = c.frames.device.as_ref().ok_or(INVALID_OPERATION)?;
            let p = if forked {
                let replacement = Plane::allocate(device, full)?;
                if size != full {
                    let src = existing.local(device)?;
                    // Preserve a stable source until the snapshot copy's
                    // JS0 completion, even if another context draws to it.
                    let _read = src.buffer.image_read().map_err(|_| INVALID_OPERATION)?;
                    let target = g31_linux::ColorAttachment {
                        buffer: &replacement.buffer,
                        size: full,
                        stride: replacement.stride,
                        bgra: false,
                    };
                    let prior = g31_linux::ColorAttachment {
                        buffer: &src.buffer,
                        size: full,
                        stride: src.stride,
                        bgra: src.bgra(),
                    };
                    device
                        .render_pass(
                            target,
                            g31_linux::ColorLoad::FromAt(prior, src.offset),
                            &[],
                            None,
                            &[],
                        )
                        .and_then(|f| f.wait(std::time::Duration::from_secs(5)))
                        .map_err(|_| INVALID_OPERATION)?;
                }
                replacement
            } else {
                existing.local(device)?
            };
            for (i, bytes) in data.bytes.chunks_exact(size[0] as usize * 4).enumerate() {
                let offset = u64::from(p.offset)
                    + (i as u64 + u64::from(at[1])) * u64::from(p.stride)
                    + u64::from(at[0]) * 4;
                p.buffer
                    .write(offset, bytes)
                    .map_err(|_| INVALID_OPERATION)?;
            }
            if forked {
                *old = Arc::new(Level::new(full, Source::Rendered(p)));
            }
            return Ok(());
        }
        let Source::Owned(store) = &old.source else {
            return Err(INVALID_OPERATION);
        };
        if Arc::strong_count(old) > 1 {
            let mut replacement = Pixels::new(&store.budget, full)?;
            if size != full {
                replacement.bytes.copy_from_slice(&store.bytes);
            }
            *old = Arc::new(Level::new(full, Source::Owned(replacement)));
        }
        let unique = Arc::get_mut(old).ok_or(INVALID_OPERATION)?;
        *lock(&unique.gpu) = None;
        let Source::Owned(store) = &mut unique.source else {
            return Err(INVALID_OPERATION);
        };
        // SAFETY: the destination rectangle is inside the allocation and the source uses the checked unpack layout.
        unsafe {
            rows.copy(src, size, &mut store.bytes, at, full[0]);
        }
        Ok(())
    })
}
extern "C" fn storage(target: u32, levels: i32, format: u32, w: i32, h: i32) {
    if !synchronize() {
        return;
    }
    current(|c| {
        if format != RGBA8 {
            return Err(INVALID_ENUM);
        }
        let size = extent(w, h)?;
        if size.contains(&0) || levels < 1 {
            return Err(INVALID_VALUE);
        }
        if levels as usize > levels_for(size) {
            return Err(INVALID_OPERATION);
        }
        let budget = lock(&c.objects).textures.budget.clone();
        let mut tex = lock(c.textures.active(target)?);
        if tex.immutable {
            return Err(INVALID_OPERATION);
        }
        // Commit the immutable store only after every allocation succeeded.
        let mut next = Texture {
            params: tex.params,
            immutable: true,
            ..Default::default()
        };
        for i in 0..levels {
            let shape = mip_extent(size, i as usize);
            let store = Pixels::new(&budget, shape)?;
            *next.at_mut(i)? = Some(Arc::new(Level::new(shape, Source::Owned(store))));
        }
        *tex = next;
        Ok(())
    })
}
extern "C" fn image_target(target: u32, key: g31_abi::Handle) {
    if !synchronize() {
        return;
    }
    current(|c| {
        let slot = c.textures.active(target)?;
        let img = interop::image(key).ok_or(INVALID_VALUE)?;
        if img.planes.len() != 1
            || !matches!(
                &img.format.to_le_bytes(),
                b"AR24" | b"AB24" | b"XR24" | b"XB24"
            )
            || img.planes[0].modifier != 0
            || !img.planes[0].offset.is_multiple_of(64)
            || !img.planes[0].stride.is_multiple_of(64)
        {
            return Err(INVALID_OPERATION);
        }
        let mut tex = lock(slot);
        if tex.immutable {
            return Err(INVALID_OPERATION);
        }
        tex.chain = None;
        tex.higher.fill(None);
        tex.level = Some(Arc::new(Level::new(
            [img.width, img.height],
            Source::External(img),
        )));
        Ok(())
    })
}
// Build mip levels from an application upload in its original linear color
// space. Each destination texel covers a rational rectangle of source
// texels. Exact area weights include the trailing row and column of NPOT
// levels, and exactly one rounding step is used for each channel.
fn shrink(source: &Level) -> Result<Arc<Level>> {
    let Source::Owned(pixels) = &source.source else {
        return Err(INVALID_OPERATION);
    };
    if source.size.contains(&0) {
        return Err(INVALID_OPERATION);
    }
    let next = mip_extent(source.size, 1);
    let mut dst = Pixels::new(&pixels.budget, next)?;
    let [w, h] = source.size.map(|v| v as usize);
    let [nw, nh] = next.map(|v| v as usize);
    let total = (w * h) as u64;
    for y in 0..nh {
        for x in 0..nw {
            let (x0, y0) = (x * w, y * h);
            let (x1, y1) = (x0 + w, y0 + h);
            let mut sum = [0u64; 4];
            for py in y0 / nh..y1.div_ceil(nh) {
                let wy = y1.min((py + 1) * nh) - y0.max(py * nh);
                for px in x0 / nw..x1.div_ceil(nw) {
                    let wx = x1.min((px + 1) * nw) - x0.max(px * nw);
                    let at = (py * w + px) * 4;
                    for (channel, v) in sum.iter_mut().enumerate() {
                        *v += u64::from(pixels.bytes[at + channel]) * (wy * wx) as u64;
                    }
                }
            }
            let at = 4 * (y * nw + x);
            dst.bytes[at..at + 4].copy_from_slice(&sum.map(|v| ((v + total / 2) / total) as u8));
        }
    }
    Ok(Arc::new(Level::new(next, Source::Owned(dst))))
}
extern "C" fn generate_mipmap(target: u32) {
    if !synchronize() {
        return;
    }
    current(|c| {
        let mut tex = lock(c.textures.active(target)?);
        let base = tex.level.as_ref().ok_or(INVALID_OPERATION)?;
        let max = levels_for(base.size)
            .saturating_sub(1)
            .min(tex.params.max_level as usize);
        let mut previous = base.clone();
        let mut levels = tex.higher.clone();
        for slot in levels.iter_mut().take(max) {
            if tex.immutable && slot.is_none() {
                break;
            }
            previous = shrink(&previous)?;
            *slot = Some(previous.clone());
        }
        tex.higher = levels;
        tex.chain = None;
        Ok(())
    })
}
pub(super) fn lookup(name: &[u8]) -> *const c_void {
    match name {
        b"glGenTextures" => generate as _,
        b"glDeleteTextures" => delete as _,
        b"glIsTexture" => is_texture as _,
        b"glActiveTexture" | b"glActiveTextureARB" => active as _,
        b"glBindTexture" => bind as _,
        b"glPixelStorei" => pixel_store as _,
        b"glTexParameteri" => param as _,
        b"glTexParameterf" => paramf as _,
        b"glGetTexParameteriv" => get_param as _,
        b"glTexImage2D" => image as _,
        b"glTexSubImage2D" => sub as _,
        b"glTexStorage2D" => storage as _,
        b"glGenerateMipmap" | b"glGenerateMipmapEXT" => generate_mipmap as _,
        b"glEGLImageTargetTexture2DOES" => image_target as _,
        _ => null(),
    }
}

#[cfg(test)]
mod tests {
    use super::super::dispatch::table;
    use super::*;
    use std::ptr::null_mut;
    #[test]
    fn odd_pyramid_and_mutation_keep_exact_per_draw_levels() {
        let _ctx = Session::open();
        let mut bitmap = [0u8; 5 * 3 * 4];
        for (i, pixel) in bitmap.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            *pixel = [
                if i % 5 == 4 { 255 } else { 0 },
                if i / 5 == 2 { 255 } else { 0 },
                0,
                255,
            ];
        }
        // SAFETY: exactly three tight rows.
        unsafe {
            image(
                TARGET,
                0,
                RGBA8 as i32,
                5,
                3,
                0,
                RGBA,
                U8,
                bitmap.as_ptr().cast(),
            );
        }
        generate_mipmap(TARGET);
        let a = checked_capture();
        let pyramid = &a.chain.as_ref().unwrap().levels;
        assert_eq!(
            pyramid.iter().map(|p| p.size).collect::<Vec<_>>(),
            [[5, 3], [2, 1], [1, 1]]
        );
        let Source::Owned(last) = &pyramid[2].source else {
            unreachable!()
        };
        assert_eq!(last.bytes, [51, 85, 0, 255]);
        let patch = [99u8; 4];
        // SAFETY: one RGBA8 pixel.
        unsafe {
            sub(TARGET, 2, 0, 0, 1, 1, RGBA, U8, patch.as_ptr().cast());
        }
        let b = checked_capture();
        let next = &b.chain.as_ref().unwrap().levels;
        assert!(Arc::ptr_eq(&pyramid[0], &next[0]) && Arc::ptr_eq(&pyramid[1], &next[1]));
        assert!(!Arc::ptr_eq(&pyramid[2], &next[2]));
        assert_eq!(last.bytes, [51, 85, 0, 255]);
        param(TARGET, MAX_LEVEL, 1);
        assert_eq!(checked_capture().chain.unwrap().levels.len(), 2);
        param(TARGET, MAX_LEVEL, 0);
        assert!(checked_capture().chain.is_none());
    }
    #[test]
    fn immutable_mip_range_ends_at_allocated_level() {
        let _ctx = Session::open();
        storage(TARGET, 3, RGBA8, 32, 16);
        let sample = checked_capture();
        assert_eq!(sample.chain.unwrap().levels.len(), 3);
        assert_eq!(sample.sampler.mip, Some(Filter::Linear));
        let fresh = checked_capture();
        let before = fresh.chain.unwrap();
        // SAFETY: level three is unallocated and must not consume the pointer.
        unsafe { sub(TARGET, 3, 0, 0, 1, 1, RGBA, U8, null()) };
        assert!(Arc::ptr_eq(
            &before.levels[2],
            &checked_capture().chain.unwrap().levels[2]
        ));
    }
    struct Session(g31_abi::Handle);
    impl Session {
        fn open() -> Self {
            // SAFETY: use the process-lifetime core shader table and own the returned handle.
            unsafe {
                let gl = &*table();
                let ctx = (gl.create)(0x30a0, null_mut());
                assert!(!ctx.is_null() && (gl.bind)(ctx));
                Self(ctx)
            }
        }
    }
    impl Drop for Session {
        fn drop(&mut self) {
            // SAFETY: last client of the test binding.
            unsafe {
                let gl = &*table();
                (gl.unbind)(self.0);
                (gl.destroy)(self.0);
            }
        }
    }
    fn checked_capture() -> Sample {
        current(|c| Ok(Some(c.textures.capture(0)?))).expect("valid sample")
    }
    fn rgba(sample: &Sample) -> &[u8] {
        match &sample.level.source {
            Source::Owned(p) => &p.bytes,
            _ => panic!("unexpected GPU storage"),
        }
    }
    #[test]
    fn stride_skips_and_tight_final_row_are_preserved() {
        let _session = Session::open();
        let mut id = 0;
        // SAFETY: checked calls consume the input synchronously; no DRM node is opened.
        unsafe { generate(1, &mut id) }
        assert_ne!(id, 0);
        assert_eq!(is_texture(id), 0);
        bind(TARGET, id);
        assert_eq!(is_texture(id), 1);
        param(TARGET, MIN_FILTER, NEAREST);
        pixel_store(0x0cf2, 3);
        pixel_store(0x0cf3, 1);
        pixel_store(0x0cf4, 1);
        let mut input = [0x7bu8; 33];
        input[15..21].copy_from_slice(&[1, 2, 3, 4, 5, 6]);
        input[27..33].copy_from_slice(&[7, 8, 9, 10, 11, 12]);
        // SAFETY: each of the requested RGB rows has 6 readable bytes.
        unsafe {
            image(
                TARGET,
                0,
                RGB as i32,
                2,
                2,
                0,
                RGB,
                U8,
                input.as_ptr().cast(),
            )
        }
        input.fill(0);
        let old = checked_capture();
        assert_eq!(
            rgba(&old),
            [1, 2, 3, 255, 4, 5, 6, 255, 7, 8, 9, 255, 10, 11, 12, 255]
        );
        pixel_store(0x0cf2, 0);
        pixel_store(0x0cf3, 0);
        pixel_store(0x0cf4, 0);
        param(TARGET, WRAP_S, CLAMP);
        // SAFETY: update one pixel of a still-referenced texture.
        unsafe {
            sub(
                TARGET,
                0,
                1,
                0,
                1,
                1,
                BGRA,
                U8,
                [33u8, 22, 11, 255].as_ptr().cast(),
            )
        }
        let next = checked_capture();
        assert_ne!(old.sampler, next.sampler);
        assert!(!Arc::ptr_eq(&old.level, &next.level));
        assert_eq!(&rgba(&old)[4..8], [4, 5, 6, 255]);
        assert_eq!(&rgba(&next)[4..8], [11, 22, 33, 255]);
        assert_eq!(&rgba(&old)[8..], &rgba(&next)[8..]);
        // SAFETY: returned name remains valid through deletion.
        unsafe { delete(1, &id) }
        assert_eq!(is_texture(id), 0);
        assert_eq!(rgba(&old)[0], 1);
        let budget = current(|c| Ok(Some(lock(&c.objects).textures.budget.clone()))).unwrap();
        assert_eq!(budget.load(Ordering::Acquire), 32);
        drop((old, next));
        assert_eq!(budget.load(Ordering::Acquire), 0);
    }

    #[test]
    fn immutable_storage_and_rejected_uploads_leave_previous_image() {
        let _session = Session::open();
        storage(TARGET, 1, RGBA8, 2, 2);
        let old = checked_capture();
        // SAFETY: a null pointer is valid for storage allocation. All invalid ranges
        // must be rejected before any source access.
        unsafe {
            image(TARGET, 0, RGBA as i32, 4, 4, 0, RGBA, U8, null());
            sub(TARGET, 0, 2, 1, 1, 1, RGBA, U8, null());
        }
        image_target(TARGET, std::ptr::dangling_mut::<u8>().cast());
        let next = checked_capture();
        assert!(Arc::ptr_eq(&old.level, &next.level));
        assert_eq!(rgba(&next), [0u8; 16]);
        let huge = Unpack {
            alignment: 8,
            row_length: i32::MAX as usize,
            skip_rows: i32::MAX as usize,
            skip_pixels: 0,
        };
        assert!(huge.rows([3, 2], RGBA, U8).is_err());
        assert!(Pixels::new(&Arc::default(), [16384, 16384]).is_err());
    }

    #[test]
    fn independent_unit_and_sampler_state() {
        let _session = Session::open();
        let mut ids = [0; 2];
        // SAFETY: caller supplies the two writable names.
        unsafe { generate(2, ids.as_mut_ptr()) }
        for (index, id) in ids.iter().enumerate() {
            active(UNIT0 + index as u32);
            bind(TARGET, *id);
            let src = [index as u8, 2, 3, 4];
            // SAFETY: valid RGBA8 input.
            unsafe {
                image(
                    TARGET,
                    0,
                    RGBA as i32,
                    1,
                    1,
                    0,
                    RGBA,
                    U8,
                    src.as_ptr().cast(),
                )
            }
        }
        active(UNIT0 + 32); // invalid, must not change unit 1
        param(TARGET, MAG_FILTER, NEAREST);
        current(|c| {
            let a = c.textures.capture(0)?;
            let b = c.textures.capture(1)?;
            assert_eq!(rgba(&a)[0], 0);
            assert_eq!(rgba(&b)[0], 1);
            assert_eq!(a.sampler.mag, Filter::Linear);
            assert_eq!(b.sampler.mag, Filter::Nearest);
            assert!(c.textures.capture(-1).is_err());
            assert!(c.textures.capture(32).is_err());
            Ok(())
        });
    }
}
