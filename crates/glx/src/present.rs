//! DRI3 direct buffers with per-presentation idle fences. Server acceptance
//! is not display completion. Only the idle fence allows backing-store reuse.
//! The application retains its X event queue, including ConfigureNotify.
use super::{
    P,
    drawable::{Drawable, Kind},
    events::{Feedback, Listener},
    x11::{Client, Library, Screen},
};
use g31_abi as abi;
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

// The D24S8 attachment follows the GLX drawable, independent of the X
// visual's color depth and the rotating set of Present pixmaps.
struct DepthBuffer {
    api: &'static abi::Api,
    token: P,
}
// SAFETY: this is a core buffer like Image::bo, accessed under the same lock.
unsafe impl Send for DepthBuffer {}
impl Drop for DepthBuffer {
    fn drop(&mut self) {
        // SAFETY: one owned token from this resident table.
        unsafe { (self.api.destroy)(self.token) }
    }
}

struct Depth<T> {
    extent: [u16; 2],
    storage: T,
    initialized: bool,
}
impl<T> Depth<T> {
    fn write(
        slot: &mut Option<Self>,
        extent: [u16; 2],
        allocate: impl FnOnce(u32) -> Option<T>,
        submit: impl FnOnce(&T, bool) -> i32,
    ) -> Option<()> {
        if slot.as_ref().is_none_or(|d| d.extent != extent) {
            if extent.iter().any(|v| !(1..=16384).contains(v)) {
                return None;
            }
            let [width, height] = extent.map(u32::from);
            let len = (width * 4).next_multiple_of(64).checked_mul(height)?;
            *slot = Some(Self {
                extent,
                storage: allocate(len)?,
                initialized: false,
            });
        }
        let depth = slot.as_mut()?;
        if submit(&depth.storage, depth.initialized) != 0 {
            return None;
        }
        depth.initialized = true;
        Some(())
    }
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
        if let Some(owner) = self.owner.upgrade()
            && let Some(_live) = owner.subscriptions.connected()
        {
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

    fn flush(&self, gl: &abi::GlApi, depth: Option<&mut Option<Depth<DepthBuffer>>>) -> Option<()> {
        let device = self.screen.render.as_ref()?;
        let format = u32::from_le_bytes(if self.depth == 24 { *b"XR24" } else { *b"AR24" });
        let [width, height] = self.extent.map(u32::from);
        if let Some(depth) = depth {
            if !device.api.header.supports(
                abi::MAJOR,
                abi::MINOR,
                abi::API_BYTES,
                abi::FRAMEBUFFER | abi::SURFACE_DEPTH,
            ) {
                return None;
            }
            // SAFETY: the negotiated FrameApi includes the flush_depth tail.
            let frame = unsafe { (gl.framebuffer)().as_ref()? };
            return Depth::write(
                depth,
                self.extent,
                |len| {
                    // SAFETY: our screen pins the render device.
                    let token = unsafe { (device.api.create)(device.handle, len) };
                    if token.is_null() {
                        return None;
                    }
                    Some(DepthBuffer {
                        api: device.api,
                        token,
                    })
                },
                // SAFETY: the drawable mutex pins both attachments until return.
                |d, preserve| unsafe {
                    (frame.flush_depth)(
                        device.handle,
                        self.bo,
                        width,
                        height,
                        self.stride,
                        format,
                        d.token,
                        preserve,
                    )
                },
            );
        }
        // SAFETY: the image owns a linear, sufficiently-sized storage BO.
        // The core performs the single BGRA swizzle at hardware writeback.
        let status =
            unsafe { (gl.flush)(device.handle, self.bo, width, height, self.stride, format) };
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
    depth: Option<Depth<DepthBuffer>>,
    back: Option<Image>,
    submitted: Vec<Image>,
}

impl Targets {
    pub fn listen(&mut self, c: &Arc<Client>, window: u32) -> Option<&Listener> {
        if self.listener.is_none() {
            self.listener = Some(Listener::create(c, window)?);
        }
        self.listener.as_ref()
    }
    pub fn resized(&mut self) {
        self.depth = None;
        self.back = None;
        // Old submitted images remain pinned until the server retires them.
    }
    pub fn detach(&mut self) {
        // Stop Present notifications before deleting GLX and pixmap XIDs.
        self.listener = None;
        self.submitted.clear();
        self.resized();
    }
}

impl Drawable {
    fn image(&mut self, c: &Arc<Client>) -> Option<&mut Image> {
        self.resize(c)?;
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
        self.image(c)?;
        let Targets { back, depth, .. } = &mut self.targets;
        back.as_ref()?
            .flush(gl, self.depth_stencil.then_some(depth))
    }
    pub fn read(&mut self, c: &Arc<Client>, rect: [u32; 4], out: &mut [u8]) -> Option<()> {
        self.image(c)?.read(rect, out)
    }
    pub fn swap(&mut self, c: &Arc<Client>) -> Option<()> {
        if !matches!(self.kind, Kind::Window | Kind::Native) {
            return Some(());
        }
        self.targets.listen(c, self.native)?;
        self.image(c)?;
        self.targets.submitted.try_reserve(1).ok()?;
        let serial = self.targets.listener.as_ref()?.next_serial()?;
        let mut image = self.targets.back.take()?;
        image.present(c, self.native, serial)?;
        self.targets.submitted.push(image);
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::rc::Rc;

    #[test]
    fn depth_survives_flush_boundaries_and_is_replaced_on_resize() {
        let mut depth = None;
        let first = Rc::new(());
        // The D24S8 row pitch is independent of the color pixmap's stride.
        let size = [17, 3];
        assert!(
            Depth::write(
                &mut depth,
                size,
                |len| {
                    assert_eq!(len, 128 * 3);
                    Some(first.clone())
                },
                |_, preserve| {
                    assert!(!preserve);
                    abi::BUSY
                }
            )
            .is_none()
        );
        for expected in [false, true, true] {
            Depth::write(
                &mut depth,
                size,
                |_| panic!("reallocated a live attachment"),
                |d, preserve| {
                    assert!(Rc::ptr_eq(d, &first));
                    assert_eq!(preserve, expected);
                    0
                },
            )
            .unwrap();
        }
        assert_eq!(Rc::strong_count(&first), 2);
        Depth::write(
            &mut depth,
            [2, 3],
            |len| {
                assert_eq!(len, 64 * 3);
                Some(Rc::new(()))
            },
            |d, preserve| {
                assert!(!preserve);
                assert!(!Rc::ptr_eq(d, &first));
                0
            },
        )
        .unwrap();
        assert_eq!(Rc::strong_count(&first), 1);
    }

    #[test]
    fn depth_requires_valid_geometry_and_successful_allocation() {
        let mut depth: Option<Depth<()>> = None;
        for size in [[0, 3], [1, 0], [16385, 1], [1, 65535]] {
            assert!(
                Depth::write(&mut depth, size, |_| unreachable!(), |_, _| unreachable!()).is_none()
            );
        }
        assert!(
            Depth::write(
                &mut depth,
                [16384; 2],
                |len| {
                    assert_eq!(len, 1 << 30);
                    None
                },
                |_, _| unreachable!()
            )
            .is_none()
        );
        assert!(depth.is_none());
    }
}
