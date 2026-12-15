//! DRI3 direct buffers with per-presentation idle fences. Server acceptance
//! is not display completion. Only the idle fence allows backing-store reuse.
//! The application retains its X event queue, including ConfigureNotify.
use super::{
    P,
    drawable::{Drawable, Kind},
    events::{Feedback, Listener},
    x11::{Client, Library, Screen},
};
use std::{
    os::fd::{AsRawFd, FromRawFd, OwnedFd},
    sync::{Arc, OnceLock, Weak},
    time::{Duration, Instant},
};
use x11rb::{
    connection::Connection,
    protocol::{dri3, present, sync, xproto},
};

struct Allocator {
    allocate: unsafe extern "C" fn() -> i32,
    _lib: Library,
}

fn idle_fd() -> Option<OwnedFd> {
    static FNS: OnceLock<Option<Allocator>> = OnceLock::new();
    let alloc = FNS
        .get_or_init(|| {
            let lib = Library::load(c"libxshmfence.so.1")?;
            // SAFETY: xshmfence_alloc_shm takes no arguments and returns a new fd.
            let allocate = unsafe {
                std::mem::transmute::<P, unsafe extern "C" fn() -> i32>(
                    lib.lookup(c"xshmfence_alloc_shm")?,
                )
            };
            Some(Allocator {
                allocate,
                _lib: lib,
            })
        })
        .as_ref()?;
    // SAFETY: own a newly allocated shared memory file after success.
    let fd = unsafe { (alloc.allocate)() };
    if fd < 0 {
        return None;
    }
    Some(unsafe { OwnedFd::from_raw_fd(fd) })
}

struct Image {
    feedback: Feedback,
    screen: Arc<Screen>,
    owner: Weak<Client>,
    bo: P,
    stride: u32,
    extent: [u16; 2],
    depth: u8,
    pixmap: Option<u32>,
    idle: Option<u32>,
}

// SAFETY: the core BO is thread safe. The drawable mutex serializes
// presentation and access to a given image.
unsafe impl Send for Image {}

impl Drop for Image {
    fn drop(&mut self) {
        if let Some(owner) = self.owner.upgrade() {
            if let Some(fence) = self.idle.take()
                && let Ok(req) = sync::destroy_fence(&owner.conn, fence)
            {
                let _ = req.check();
            }
            if let Some(pixmap) = self.pixmap.take()
                && let Ok(req) = xproto::free_pixmap(&owner.conn, pixmap)
            {
                let _ = req.check();
            }
        }
        if let Some(r) = &self.screen.render {
            // SAFETY: one owned BO. The server holds its own dma-buf reference
            // for pending Present operations, independent of this GEM handle.
            unsafe { (r.api.destroy)(self.bo) }
        }
    }
}

impl Image {
    fn create(c: &Arc<Client>, draw: &Drawable) -> Option<Self> {
        let r = draw.screen.render.as_ref()?;
        let [width, height] = draw.extent;
        if !matches!(draw.depth, 24 | 32) {
            return None;
        }
        let (bo, stride) = match draw.kind {
            Kind::Pixmap | Kind::LegacyPixmap => {
                let reply = dri3::buffers_from_pixmap(&c.conn, draw.native)
                    .ok()?
                    .reply()
                    .ok()?;
                if reply.buffers.len() != 1
                    || reply.strides.len() != 1
                    || reply.offsets != [0]
                    || reply.modifier != 0
                    || reply.width != width
                    || reply.height != height
                    || reply.bpp != 32
                    || reply.depth != draw.depth
                {
                    return None;
                }
                let stride = reply.strides[0];
                if !stride.is_multiple_of(64) || stride < u32::from(width) * 4 {
                    return None;
                }
                let size = stride.checked_mul(height.into())?;
                // SAFETY: the reply retains the original fd until import returns.
                (
                    unsafe { (r.api.import)(r.handle, reply.buffers[0].as_raw_fd(), size.into()) },
                    stride,
                )
            }
            _ => {
                let stride = (u32::from(width) * 4).checked_next_multiple_of(64)?;
                let size = stride.checked_mul(height.into())?;
                // SAFETY: a live screen pins the render device.
                (unsafe { (r.api.create)(r.handle, size) }, stride)
            }
        };
        if bo.is_null() {
            return None;
        }
        let mut image = Self {
            feedback: Feedback::default(),
            screen: draw.screen.clone(),
            owner: Arc::downgrade(c),
            bo,
            stride,
            extent: draw.extent,
            depth: draw.depth,
            pixmap: None,
            idle: None,
        };
        if matches!(draw.kind, Kind::Window | Kind::Native) {
            let formats = dri3::get_supported_modifiers(&c.conn, draw.native, draw.depth, 32)
                .ok()?
                .reply()
                .ok()?;
            if !formats.window_modifiers.contains(&0) && !formats.screen_modifiers.contains(&0) {
                return None;
            }
            // SAFETY: export transfers ownership of a fresh PRIME fd.
            let fd = unsafe { (r.api.export)(bo) };
            if fd < 0 {
                return None;
            }
            let owned = unsafe { OwnedFd::from_raw_fd(fd) };
            let pixmap = c.conn.generate_id().ok()?;
            dri3::pixmap_from_buffers(
                &c.conn,
                pixmap,
                draw.native,
                width,
                height,
                stride,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                draw.depth,
                32,
                0,
                vec![owned],
            )
            .ok()?
            .check()
            .ok()?;
            image.pixmap = Some(pixmap);
        }
        Some(image)
    }

    fn reap(&mut self, c: &Client) -> Option<bool> {
        let Some(fence) = self.idle else {
            return Some(true);
        };
        let reply = sync::query_fence(&c.conn, fence).ok()?.reply().ok()?;
        // CompleteNotify describes a frame disposition, including skips.
        // It never substitutes for the server's idle fence.
        if !reply.triggered || self.feedback.completed.is_none() {
            return Some(false);
        }
        sync::destroy_fence(&c.conn, fence).ok()?.check().ok()?;
        self.idle = None;
        Some(true)
    }

    fn present(&mut self, c: &Client, window: u32, serial: u32) -> Option<()> {
        let pixmap = self.pixmap?;
        if self.idle.is_some() {
            return None;
        }
        let fence = c.conn.generate_id().ok()?;
        dri3::fence_from_fd(&c.conn, window, fence, false, idle_fd()?)
            .ok()?
            .check()
            .ok()?;
        self.idle = Some(fence);
        self.feedback = Feedback::new(serial, pixmap, fence);
        // No application events are consumed here. Until the idle fence
        // signals, even a successful CompleteNotify cannot make this free.
        present::pixmap(
            &c.conn,
            window,
            pixmap,
            serial,
            0,
            0,
            0,
            0,
            0,
            0,
            fence,
            0,
            0,
            0,
            0,
            &[],
        )
        .ok()?
        .check()
        .ok()?;
        Some(())
    }

    fn flush(&mut self, gl: &g31_abi::GlApi) -> Option<()> {
        let device = self.screen.render.as_ref()?;
        let format = if self.depth == 24 { b"XR24" } else { b"AR24" };
        // SAFETY: the image owns a linear, sufficiently-sized storage BO.
        // The core performs the single BGRA swizzle at hardware writeback.
        let status = unsafe {
            (gl.flush)(
                device.handle,
                self.bo,
                self.extent[0].into(),
                self.extent[1].into(),
                self.stride,
                u32::from_le_bytes(*format),
            )
        };
        (status == 0).then_some(())
    }

    fn read(&self, rect: [u32; 4], out: &mut [u8]) -> Option<()> {
        let device = self.screen.render.as_ref()?;
        let [x, y, w, h] = rect;
        if x.checked_add(w)? > self.extent[0].into() || y.checked_add(h)? > self.extent[1].into() {
            return None;
        }
        let bytes = w as usize * 4;
        if bytes == 0 || out.len() != bytes * h as usize {
            return None;
        }
        for (j, row) in out.chunks_mut(bytes).enumerate() {
            let offset = (u64::from(self.extent[1]) - 1 - u64::from(y) - j as u64)
                * u64::from(self.stride)
                + u64::from(x) * 4;
            // SAFETY: checked bounds and exclusive destination row.
            if unsafe { (device.api.transfer)(self.bo, offset, row.as_mut_ptr(), row.len(), false) }
                != 0
            {
                return None;
            }
            for pixel in row.as_chunks_mut::<4>().0 {
                pixel.swap(0, 2);
                if self.depth == 24 {
                    pixel[3] = 255
                }
            }
        }
        Some(())
    }
}

#[derive(Default)]
pub struct Targets {
    listener: Option<Listener>,
    back: Option<Image>,
    submitted: Vec<Image>,
    serial: u32,
}

impl Drawable {
    fn image(&mut self, c: &Arc<Client>) -> Option<&mut Image> {
        self.resize(c)?;
        if self
            .targets
            .back
            .as_ref()
            .is_some_and(|img| img.extent != self.extent)
        {
            self.targets.back = None;
        }
        let started = Instant::now();
        while self.targets.back.is_none() {
            if let Some(listener) = &self.targets.listener {
                listener.dispatch(|event| {
                    for image in &mut self.targets.submitted {
                        image.feedback.apply(event)
                    }
                })?;
            }
            let mut index = 0;
            while index < self.targets.submitted.len() {
                let image = &mut self.targets.submitted[index];
                if !image.reap(c)? {
                    index += 1;
                    continue;
                }
                let ready = self.targets.submitted.swap_remove(index);
                if ready.extent == self.extent && self.targets.back.is_none() {
                    self.targets.back = Some(ready)
                }
            }
            if self.targets.back.is_some() {
                break;
            }
            if self.targets.submitted.len() < 3 {
                self.targets.back = Some(Image::create(c, self)?);
                break;
            }
            // Back pressure on a full three-image window is normal. Only
            // the caller's frame is waiting, never Xlib's event dispatcher.
            // Keep all pins if the display fails to retire any image.
            if started.elapsed() >= Duration::from_secs(2) {
                return None;
            }
            std::thread::sleep(Duration::from_millis(1));
            self.resize(c)?;
        }
        self.targets.back.as_mut()
    }
    pub fn flush(&mut self, c: &Arc<Client>, gl: &g31_abi::GlApi) -> Option<()> {
        self.image(c)?.flush(gl)
    }
    pub fn read(&mut self, c: &Arc<Client>, rect: [u32; 4], out: &mut [u8]) -> Option<()> {
        self.image(c)?.read(rect, out)
    }
    pub fn swap(&mut self, c: &Arc<Client>) -> Option<()> {
        if !matches!(self.kind, Kind::Window | Kind::Native) {
            return Some(());
        }
        if self.targets.listener.is_none() {
            self.targets.listener = Some(Listener::create(c, self.native)?);
        }
        self.image(c)?;
        self.targets.submitted.try_reserve(1).ok()?;
        self.targets.serial = self.targets.serial.wrapping_add(1);
        let mut image = self.targets.back.take()?;
        image.present(c, self.native, self.targets.serial)?;
        self.targets.submitted.push(image);
        Some(())
    }
}
