//! Linux dma-buf import and export. EGL borrows input fds and owns a core
//! registry entry. Texture and renderbuffer siblings retain independent pins.
use super::{
    entry::accept,
    state::{Display, Result, display},
    *,
};
use g31_abi::interop::{FORMATS, INVALID, ImageDesc, Interop, NV12, Plane};
use std::os::fd::{FromRawFd, IntoRawFd, OwnedFd};

const DMA_BUF: u32 = 0x3270;
const WIDTH: i32 = 0x3057;
const HEIGHT: i32 = 0x3056;
const FOURCC: i32 = 0x3271;
const PRESERVE: i32 = 0x30d2;
const FD0: i32 = 0x3272;
const FD3: i32 = 0x3440;
const MOD: i32 = 0x3443;

pub struct Imported {
    key: usize,
    table: &'static Interop,
    desc: ImageDesc,
}
impl Drop for Imported {
    fn drop(&mut self) {
        (self.table.destroy_image)(self.key as P);
    }
}

#[derive(Clone, Copy, Default)]
struct Input {
    fd: Option<i32>,
    offset: Option<u32>,
    stride: Option<u32>,
    low: Option<u32>,
    high: Option<u32>,
}
impl Input {
    fn set(&mut self, field: i32, value: i32) -> Result<()> {
        match field {
            0 => self.fd = Some(value),
            1 => self.offset = Some(value.try_into().map_err(|_| BAD_ACCESS)?),
            2 => self.stride = Some(value.try_into().map_err(|_| BAD_ACCESS)?),
            _ => return Err(BAD_ATTRIBUTE),
        }
        Ok(())
    }
    fn finish(self) -> Result<Plane> {
        let modifier = match (self.low, self.high) {
            (None, None) => INVALID,
            (Some(l), Some(h)) => u64::from(h) << 32 | u64::from(l),
            _ => return Err(BAD_PARAMETER),
        };
        if modifier != 0 && modifier != INVALID {
            return Err(BAD_MATCH);
        }
        Ok(Plane {
            fd: self.fd.filter(|n| *n >= 0).ok_or(BAD_PARAMETER)?,
            offset: self.offset.ok_or(BAD_PARAMETER)?,
            stride: self.stride.ok_or(BAD_PARAMETER)?,
            pad: 0,
            modifier,
        })
    }
    fn present(self) -> bool {
        self.fd.is_some()
            || self.offset.is_some()
            || self.stride.is_some()
            || self.low.is_some()
            || self.high.is_some()
    }
}

unsafe fn parse<T: Copy + TryInto<i64>>(attrs: *const T) -> Result<ImageDesc> {
    if attrs.is_null() {
        return Err(BAD_PARAMETER);
    }
    let mut desc = ImageDesc {
        colorspace: 0x327f,
        range: 0x3283,
        horizontal: 0x3284,
        vertical: 0x3284,
        ..Default::default()
    };
    let mut fields = [Input::default(); 4];
    let mut ended = false;
    for i in 0..128 {
        // SAFETY: the caller supplies EGL_NONE-terminated pairs in the exact
        // integer width of its entry point. A terminator has no value word.
        let key = unsafe { attrs.add(i * 2).read() }
            .try_into()
            .ok()
            .and_then(|v: i64| v.try_into().ok())
            .ok_or(BAD_ATTRIBUTE)?;
        if key == NONE as i32 {
            ended = true;
            break;
        }
        let raw = unsafe { attrs.add(i * 2 + 1).read() }
            .try_into()
            .map_err(|_| BAD_ATTRIBUTE)?;
        if (MOD..MOD + 8).contains(&key) {
            if !(i64::from(i32::MIN)..=i64::from(u32::MAX)).contains(&raw) {
                return Err(BAD_ATTRIBUTE);
            }
            let p = &mut fields[((key - MOD) / 2) as usize];
            if (key - MOD) % 2 == 0 {
                p.low = Some(raw as u32)
            } else {
                p.high = Some(raw as u32)
            }
            continue;
        }
        let value = i32::try_from(raw).map_err(|_| BAD_ATTRIBUTE)?;
        match key {
            WIDTH => desc.width = value.try_into().map_err(|_| BAD_PARAMETER)?,
            HEIGHT => desc.height = value.try_into().map_err(|_| BAD_PARAMETER)?,
            FOURCC => desc.format = value as u32,
            PRESERVE if matches!(value, 0 | 1) => (),
            FD0..=0x327a => fields[((key - FD0) / 3) as usize].set((key - FD0) % 3, value)?,
            FD3..=0x3442 => fields[3].set(key - FD3, value)?,
            0x327b if (0x327f..=0x3281).contains(&value) => desc.colorspace = value as u32,
            0x327c if (0x3282..=0x3283).contains(&value) => desc.range = value as u32,
            0x327d if (0x3284..=0x3285).contains(&value) => desc.horizontal = value as u32,
            0x327e if (0x3284..=0x3285).contains(&value) => desc.vertical = value as u32,
            _ => return Err(BAD_ATTRIBUTE),
        }
    }
    if !ended {
        return Err(BAD_ATTRIBUTE);
    }
    if desc.width == 0 || desc.height == 0 || desc.format == 0 {
        return Err(BAD_PARAMETER);
    }
    if !FORMATS.contains(&desc.format) {
        return Err(BAD_MATCH);
    }
    desc.count = if desc.format == NV12 { 2 } else { 1 };
    for (i, input) in fields.into_iter().enumerate() {
        if i >= desc.count as usize {
            if input.present() {
                return Err(BAD_ATTRIBUTE);
            }
            continue;
        }
        desc.planes[i] = input.finish()?;
        desc.end(i).ok_or(BAD_ACCESS)?;
    }
    Ok(desc)
}

unsafe fn create<T: Copy + TryInto<i64>>(d: P, ctx: P, target: u32, buffer: P, p: *const T) -> P {
    accept(display(d, |s| {
        let render = s.ready()?;
        if target != DMA_BUF || !buffer.is_null() || !ctx.is_null() {
            return Err(BAD_PARAMETER);
        }
        // SAFETY: exact attribute width is selected at the public ABI.
        let mut desc = unsafe { parse(p) }?;
        let table = state::interop()?;
        s.images.try_reserve(1).map_err(|_| BAD_ALLOC)?;
        // SAFETY: render retains the core device through this import.
        let handle = unsafe { (table.import_image)(render.handle, &desc) };
        if handle.is_null() {
            return Err(BAD_ACCESS);
        }
        // SAFETY: get normalized metadata without borrowing the caller's fds.
        if !unsafe { (table.describe_image)(handle, &mut desc) } {
            (table.destroy_image)(handle);
            return Err(BAD_ALLOC);
        }
        s.images.insert(
            handle as usize,
            Imported {
                key: handle as usize,
                table,
                desc,
            },
        );
        Ok(handle)
    }))
}
unsafe extern "C" fn create_khr(d: P, c: P, t: u32, b: P, a: *const i32) -> P {
    // SAFETY: KHR uses EGLint.
    unsafe { create(d, c, t, b, a) }
}
unsafe extern "C" fn create_core(d: P, c: P, t: u32, b: P, a: *const isize) -> P {
    // SAFETY: EGL 1.5 uses pointer-sized EGLAttrib.
    unsafe { create(d, c, t, b, a) }
}
extern "C" fn destroy(d: P, image: P) -> u32 {
    accept(display(d, |s| {
        s.ready()?;
        s.images.remove(&(image as usize)).ok_or(BAD_PARAMETER)?;
        Ok(1)
    }))
}
fn count(n: i32, total: usize, has_output: bool) -> Result<usize> {
    if n < 0 || (n > 0 && !has_output) {
        return Err(BAD_PARAMETER);
    }
    Ok(if n == 0 { total } else { total.min(n as usize) })
}
unsafe extern "C" fn formats(d: P, n: i32, out: *mut i32, len: *mut i32) -> u32 {
    accept(display(d, |s| {
        s.ready()?;
        if len.is_null() {
            return Err(BAD_PARAMETER);
        }
        let limit = count(n, FORMATS.len(), !out.is_null())?;
        // SAFETY: all writes limited to the client's declared count.
        unsafe {
            if n > 0 {
                std::ptr::copy_nonoverlapping(FORMATS.as_ptr().cast::<i32>(), out, limit)
            }
            len.write(limit as i32);
        }
        Ok(1)
    }))
}
unsafe extern "C" fn modifiers(
    d: P,
    format: i32,
    n: i32,
    out: *mut u64,
    external: *mut u32,
    len: *mut i32,
) -> u32 {
    accept(display(d, |s| {
        s.ready()?;
        if !FORMATS.contains(&(format as u32)) || len.is_null() {
            return Err(BAD_PARAMETER);
        }
        count(n, 1, !out.is_null())?;
        // SAFETY: linear is the sole qualified allocation layout here.
        unsafe {
            if n > 0 {
                out.write(0);
                if !external.is_null() {
                    external.write(u32::from(format as u32 == NV12))
                }
            }
            len.write(1);
        }
        Ok(1)
    }))
}

fn lookup(s: &Display, key: P) -> Result<&Imported> {
    s.ready()?;
    s.images.get(&(key as usize)).ok_or(BAD_PARAMETER)
}
unsafe extern "C" fn export_query(
    d: P,
    image: P,
    format: *mut i32,
    n: *mut i32,
    mods: *mut u64,
) -> u32 {
    accept(display(d, |s| {
        let image = lookup(s, image)?;
        // SAFETY: EGL permits optional output pointers, with arrays sized for all planes.
        unsafe {
            if !format.is_null() {
                format.write(image.desc.format as i32)
            }
            if !n.is_null() {
                n.write(image.desc.count as i32)
            }
            if !mods.is_null() {
                for (i, p) in image
                    .desc
                    .planes
                    .iter()
                    .enumerate()
                    .take(image.desc.count as usize)
                {
                    mods.add(i).write(p.modifier)
                }
            }
        }
        Ok(1)
    }))
}
unsafe extern "C" fn export(
    d: P,
    image: P,
    fds: *mut i32,
    strides: *mut i32,
    offsets: *mut i32,
) -> u32 {
    accept(display(d, |s| {
        let object = lookup(s, image)?;
        let n = object.desc.count as usize;
        let mut owned: [Option<OwnedFd>; 4] = [None, None, None, None];
        if !fds.is_null() {
            for (i, fd) in owned.iter_mut().take(n).enumerate() {
                let raw = (object.table.export_image)(image, i as u32);
                if raw < 0 {
                    return Err(BAD_ALLOC);
                }
                // SAFETY: the export returns a fresh descriptor. Partial
                // failures close all earlier fds before touching user output.
                *fd = Some(unsafe { OwnedFd::from_raw_fd(raw) });
            }
        }
        for (i, owned) in owned.into_iter().take(n).enumerate() {
            let plane = object.desc.planes[i];
            // SAFETY: the optional arrays contain n writable elements.
            unsafe {
                if let Some(fd) = owned {
                    fds.add(i).write(fd.into_raw_fd())
                }
                if !strides.is_null() {
                    strides.add(i).write(plane.stride as i32)
                }
                if !offsets.is_null() {
                    offsets.add(i).write(plane.offset as i32)
                }
            }
        }
        Ok(1)
    }))
}
pub fn proc(name: &[u8]) -> Proc {
    match name {
        b"eglCreateImage" => create_core as Proc,
        b"eglCreateImageKHR" => create_khr as Proc,
        b"eglDestroyImage" | b"eglDestroyImageKHR" => destroy as Proc,
        b"eglQueryDmaBufFormatsEXT" => formats as Proc,
        b"eglQueryDmaBufModifiersEXT" => modifiers as Proc,
        b"eglExportDMABUFImageQueryMESA" => export_query as Proc,
        b"eglExportDMABUFImageMESA" => export as Proc,
        _ => null(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn descriptor() -> Vec<i32> {
        vec![
            WIDTH,
            17,
            HEIGHT,
            9,
            FOURCC,
            FORMATS[0] as i32,
            FD0,
            10,
            FD0 + 1,
            64,
            FD0 + 2,
            128,
            MOD,
            0,
            MOD + 1,
            0,
            NONE as i32,
        ]
    }
    fn decode(a: &[i32]) -> Result<ImageDesc> {
        assert_eq!(a.last(), Some(&(NONE as i32)));
        // SAFETY: tests contain complete pairs and EGL_NONE.
        unsafe { parse(a.as_ptr()) }
    }
    #[test]
    fn narrow_and_wide_lists_agree_and_keep_fd_borrowed() {
        let values = descriptor();
        let wide: Vec<_> = values.iter().map(|n| *n as isize).collect();
        let d = decode(&values).unwrap();
        // SAFETY: a valid EGLAttrib array ending with EGL_NONE.
        assert_eq!(unsafe { parse(wide.as_ptr()) }, Ok(d));
        assert_eq!(d.planes[0].offset, 64);
        assert_eq!(d.end(0), Some(64 + 128 * 8 + 68));
    }
    #[test]
    fn malformed_attribute_combinations_fail_before_import() {
        let mut a = descriptor();
        a[14] = NONE as i32;
        assert_eq!(decode(&a), Err(BAD_PARAMETER));
        let mut a = descriptor();
        a[13] = 1;
        assert_eq!(decode(&a), Err(BAD_MATCH));
        let mut a = descriptor();
        a[11] = 64;
        assert_eq!(decode(&a), Err(BAD_ACCESS));
        let mut a = descriptor();
        a.splice(16..16, [FD0 + 3, 11]);
        assert_eq!(decode(&a), Err(BAD_ATTRIBUTE));
        assert_eq!(count(-1, 2, true), Err(BAD_PARAMETER));
        assert_eq!(count(0, 5, false), Ok(5));
        assert_eq!(count(2, 5, true), Ok(2));
    }
    #[test]
    fn independent_nv12_planes_and_color_hints() {
        let mut values = descriptor();
        values[5] = NV12 as i32;
        values.splice(
            16..16,
            [
                FD0 + 3,
                10,
                FD0 + 4,
                2048,
                FD0 + 5,
                96,
                MOD + 2,
                0,
                MOD + 3,
                0,
                0x327b,
                0x3280,
                0x327c,
                0x3282,
                0x327d,
                0x3285,
            ],
        );
        let desc = decode(&values).unwrap();
        assert_eq!(desc.count, 2);
        assert_eq!(desc.end(1), Some(2048 + 96 * 4 + 18));
        assert_eq!(desc.horizontal, 0x3285);
        values[27] = 0;
        assert_eq!(decode(&values), Err(BAD_ATTRIBUTE));
    }
}
