//! Runtime 1 uses Wayland 1.26.0. Match egl/wayland-egl-backend.h version 3.
//! Source archive https://deb.debian.org/debian/pool/main/w/wayland/wayland_1.26.0.orig.tar.xz
//! SHA-256 64176eaa46e4969903e286f8e5ef8331affc17fdf03ac9b58381d2b23162b7a3
//! Header SHA-256 67c2d417bed6020ce80ddc1c0e76eaf8f1f0e13b2103e9549188034324104824

use super::Error;
use std::{
    ffi::c_void,
    ptr,
    sync::{
        Mutex, MutexGuard,
        atomic::{AtomicUsize, Ordering},
    },
};
type Ptr = *mut c_void;

#[repr(C)]
struct Native {
    version: isize,
    width: i32,
    height: i32,
    dx: i32,
    dy: i32,
    attached_width: i32,
    attached_height: i32,
    private: Ptr,
    resize: Option<unsafe extern "C" fn(*mut Native, Ptr)>,
    destroy: Option<unsafe extern "C" fn(Ptr)>,
    surface: Ptr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Geometry {
    /// wl_egl_window uses buffer pixels. Never multiply them by scale twice.
    pub pixels: [i32; 2],
    pub offset: [i32; 2],
    pub scale: i32,
    pub revision: u64,
}
impl Geometry {
    pub fn logical(self) -> Result<[i32; 2], Error> {
        if self.scale < 1 || self.pixels.iter().any(|n| *n <= 0 || *n % self.scale != 0) {
            return Err(Error::InvalidGeometry);
        }
        Ok(self.pixels.map(|n| n / self.scale))
    }
}

struct Entry {
    id: usize,
    native: usize,
    surface: usize,
    geometry: Geometry,
    failed: bool,
}
fn bindings() -> MutexGuard<'static, Vec<Entry>> {
    static TABLE: Mutex<Vec<Entry>> = Mutex::new(Vec::new());
    TABLE.lock().unwrap_or_else(|e| e.into_inner())
}

unsafe extern "C" fn resize(native: *mut Native, token: Ptr) {
    let mut table = bindings();
    let Some(entry) = table
        .iter_mut()
        .find(|e| e.id == token as usize && e.native == native as usize)
    else {
        return;
    };
    // SAFETY: the matching registered libwayland-egl object is live for its own callback.
    let n = unsafe { &*native };
    let old = entry.geometry;
    // More than one resize can arrive before a commit. Accumulate offsets
    // from each move, and apply the total once on the next attachment.
    let (Some(x), Some(y), Some(revision)) = (
        old.offset[0].checked_add(n.dx),
        old.offset[1].checked_add(n.dy),
        old.revision.checked_add(1),
    ) else {
        entry.failed = true;
        return;
    };
    entry.geometry = Geometry {
        pixels: [n.width, n.height],
        offset: [x, y],
        revision,
        ..old
    };
}

unsafe fn detach(id: usize) {
    let mut table = bindings();
    if let Some(i) = table.iter().position(|e| e.id == id) {
        let entry = table.swap_remove(i);
        // SAFETY: libwayland-egl calls destroy before free. If destruction
        // was earlier the registry lookup failed, so no stale read occurs.
        let native = unsafe { &mut *(entry.native as *mut Native) };
        if native.private as usize == id {
            native.private = ptr::null_mut();
            native.resize = None;
            native.destroy = None;
        }
    }
}
unsafe extern "C" fn destroy(token: Ptr) {
    // SAFETY: this callback is issued while libwayland-egl still owns its window.
    unsafe { detach(token as usize) }
}

#[derive(Debug)]
pub struct Window {
    id: usize,
}
impl Window {
    /// # Safety
    /// This requires a live, properly aligned libwayland-egl window from the
    /// caller's explicit Wayland platform. The caller serializes native
    /// resize/destroy with operations on this lease. The destruction
    /// callback must run before the C owner frees its window.
    pub unsafe fn attach(native: Ptr) -> Result<Self, Error> {
        if native.is_null() || !(native as usize).is_multiple_of(align_of::<Native>()) {
            return Err(Error::BadWindow);
        }
        let window = native.cast::<Native>();
        // SAFETY: the version prefix is the only field assumed before the ABI check.
        if unsafe { window.cast::<isize>().read() } != 3 {
            return Err(Error::AbiMismatch);
        }
        let mut table = bindings();
        // SAFETY: the v3 representation is pinned above and probed in tests.
        let n = unsafe { &mut *window };
        if !n.private.is_null()
            || n.resize.is_some()
            || n.destroy.is_some()
            || table
                .iter()
                .any(|e| e.native == native as usize || e.surface == n.surface as usize)
        {
            return Err(Error::AlreadyBound);
        }
        if n.surface.is_null() {
            return Err(Error::BadWindow);
        }
        let geometry = Geometry {
            pixels: [n.width, n.height],
            offset: [n.dx, n.dy],
            scale: 1,
            revision: 1,
        };
        geometry.logical()?;
        table.try_reserve(1).map_err(|_| Error::OutOfMemory)?;
        static NEXT: AtomicUsize = AtomicUsize::new(1);
        let id = NEXT
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |x| x.checked_add(1))
            .map_err(|_| Error::OutOfMemory)?;
        table.push(Entry {
            id,
            native: native as usize,
            surface: n.surface as usize,
            geometry,
            failed: false,
        });
        // This cookie is only a lookup key, never a pointer to a Rust object.
        n.private = ptr::without_provenance_mut(id);
        n.resize = Some(resize);
        n.destroy = Some(destroy);
        Ok(Self { id })
    }

    pub fn id(&self) -> usize {
        self.id
    }
    pub fn surface(&self) -> Result<Ptr, Error> {
        bindings()
            .iter()
            .find(|e| e.id == self.id)
            .map(|e| e.surface as Ptr)
            .ok_or(Error::BadWindow)
    }
    pub fn geometry(&self) -> Result<Geometry, Error> {
        let table = bindings();
        let e = table
            .iter()
            .find(|e| e.id == self.id)
            .ok_or(Error::BadWindow)?;
        if e.failed {
            return Err(Error::InvalidGeometry);
        }
        e.geometry.logical()?;
        Ok(e.geometry)
    }

    /// The application supplies the scale at the same time as pixel size.
    /// Buffer size and offsets are independently checked on every commit.
    pub fn set_scale(&self, scale: i32) -> Result<(), Error> {
        let mut table = bindings();
        let e = table
            .iter_mut()
            .find(|e| e.id == self.id)
            .ok_or(Error::BadWindow)?;
        if e.geometry.scale != scale {
            let revision = e
                .geometry
                .revision
                .checked_add(1)
                .ok_or(Error::InvalidGeometry)?;
            let updated = Geometry {
                scale,
                revision,
                ..e.geometry
            };
            updated.logical()?;
            e.geometry = updated;
        }
        Ok(())
    }

    pub fn attached(&self, geometry: Geometry) -> Result<(), Error> {
        let mut table = bindings();
        let e = table
            .iter_mut()
            .find(|e| e.id == self.id)
            .ok_or(Error::BadWindow)?;
        if e.failed || e.geometry != geometry {
            return Err(Error::Stale);
        }
        // SAFETY: the registration pins this native identity until its C
        // destructor or the owning EGL surface drops the registration.
        let native = unsafe { &mut *(e.native as *mut Native) };
        native.attached_width = geometry.pixels[0];
        native.attached_height = geometry.pixels[1];
        native.dx = 0;
        native.dy = 0;
        e.geometry.offset = [0, 0];
        Ok(())
    }
}
impl Drop for Window {
    fn drop(&mut self) {
        // SAFETY: detach looks up the generation before accessing its window.
        unsafe { detach(self.id) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> Native {
        Native {
            version: 3,
            width: 640,
            height: 480,
            dx: 0,
            dy: 0,
            attached_width: 0,
            attached_height: 0,
            private: ptr::null_mut(),
            resize: None,
            destroy: None,
            surface: ptr::null_mut(),
        }
    }
    #[test]
    fn lp64_header_and_unknown_version() {
        assert_eq!(size_of::<Native>(), 64);
        assert_eq!(std::mem::offset_of!(Native, private), 32);
        assert_eq!(std::mem::offset_of!(Native, resize), 40);
        assert_eq!(std::mem::offset_of!(Native, destroy), 48);
        assert_eq!(std::mem::offset_of!(Native, surface), 56);
        let mut version = 2isize;
        // SAFETY: pass only the complete version prefix, never read a tail.
        assert_eq!(
            unsafe { Window::attach(ptr::from_mut(&mut version).cast()) }.unwrap_err(),
            Error::AbiMismatch
        );
    }
    #[test]
    fn resize_scale_destroy_and_rebind() {
        let mut win = fixture();
        let mut key = 0u32;
        win.surface = ptr::from_mut(&mut key).cast();
        let p = ptr::from_mut(&mut win);
        // SAFETY: this fixture exactly matches the pinned C representation.
        unsafe {
            let window = Window::attach(p.cast()).unwrap();
            assert_eq!(Window::attach(p.cast()).unwrap_err(), Error::AlreadyBound);
            let old = window.geometry().unwrap();
            let cookie = win.private;
            win.width = 1280;
            win.height = 960;
            win.dx = 4;
            win.dy = -3;
            (win.resize.unwrap())(p, cookie);
            win.dx = -1;
            win.dy = 5;
            (win.resize.unwrap())(p, cookie);
            window.set_scale(2).unwrap();
            let g = window.geometry().unwrap();
            assert_eq!(g.logical().unwrap(), [640, 480]);
            assert_eq!(g.offset, [3, 2]);
            assert_eq!(window.attached(old), Err(Error::Stale));
            window.attached(g).unwrap();
            assert_eq!([win.attached_width, win.attached_height], [1280, 960]);
            assert_eq!(window.geometry().unwrap().offset, [0, 0]);
            drop(window);
            assert!(win.private.is_null() && win.resize.is_none() && win.destroy.is_none());
            let replacement = Window::attach(p.cast()).unwrap();
            destroy(cookie);
            assert!(replacement.geometry().is_ok());
            (win.destroy.unwrap())(win.private);
            assert_eq!(replacement.geometry(), Err(Error::BadWindow));
            drop(replacement);
        }
    }
}
