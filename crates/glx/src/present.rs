//! DRI3 direct buffers with per-presentation idle fences. Server acceptance
//! is not display completion. Only the idle fence allows backing-store reuse.
//! The application retains its X event queue, including ConfigureNotify.
use super::{
    P,
    context::Context,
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

pub(super) fn flush_result(status: i32) -> Result<(), u32> {
    match status {
        0 => Ok(()),
        -1 => Err(0x507),
        abi::NO_MEMORY => Err(0x505),
        _ => Err(0x502),
    }
}

pub(super) fn poll_result(code: i32) -> Result<(), u32> {
    match code {
        abi::OCCLUSION_PENDING | abi::OCCLUSION_RETRY => Ok(()),
        _ => flush_result(code),
    }
}
struct Depth<T> {
    extent: [u16; 2],
    storage: T,
    initialized: bool,
    submitted: bool,
}
impl<T> Depth<T> {
    fn ensure(
        slot: &mut Option<Self>,
        extent: [u16; 2],
        allocate: impl FnOnce(u32) -> Option<T>,
    ) -> Option<&mut Self> {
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
                submitted: false,
            });
        }
        slot.as_mut()
    }
    fn observed(&mut self, rc: i32) {
        match rc {
            0 => {
                self.initialized = true;
                self.submitted = false;
            }
            abi::OCCLUSION_PENDING => self.submitted = true,
            _ => (),
        }
    }
    fn write(
        slot: &mut Option<Self>,
        extent: [u16; 2],
        allocate: impl FnOnce(u32) -> Option<T>,
        submit: impl FnOnce(&T, bool) -> i32,
    ) -> Result<(), u32> {
        let depth = Self::ensure(slot, extent, allocate).ok_or(0x505u32)?;
        flush_result(submit(&depth.storage, depth.initialized || depth.submitted))?;
        depth.submitted = false;
        depth.initialized = true;
        Ok(())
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

    fn format(&self) -> u32 {
        u32::from_le_bytes(if self.depth == 24 { *b"XR24" } else { *b"AR24" })
    }
    fn allocate_depth(&self, len: u32) -> Option<DepthBuffer> {
        let device = self.screen.render.as_ref()?;
        // SAFETY: our screen pins the render device.
        let token = unsafe { (device.api.create)(device.handle, len) };
        (!token.is_null()).then(|| DepthBuffer {
            api: device.api,
            token,
        })
    }
    fn flush(
        &self,
        gl: &abi::GlApi,
        depth: Option<&mut Option<Depth<DepthBuffer>>>,
    ) -> Result<(), u32> {
        let device = self.screen.render.as_ref().ok_or(0x502u32)?;
        let format = self.format();
        let [width, height] = self.extent.map(u32::from);
        if let Some(depth) = depth {
            if !device.api.header.supports(
                abi::MAJOR,
                abi::MINOR,
                abi::API_BYTES,
                abi::FRAMEBUFFER | abi::SURFACE_DEPTH,
            ) {
                return Err(0x502);
            }
            // SAFETY: the negotiated FrameApi includes the flush_depth tail.
            let frame = unsafe { (gl.framebuffer)().as_ref() }.ok_or(0x502u32)?;
            return Depth::write(
                depth,
                self.extent,
                |len| self.allocate_depth(len),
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
        flush_result(status)
    }

    unsafe fn read(&self, gl: &abi::GlApi, request: abi::pixel::Request) -> Result<(), u32> {
        let device = self.screen.render.as_ref().ok_or(0x502u32)?;
        let source = abi::pixel::Source {
            size: self.extent.map(u32::from),
            offset: 0,
            stride: self.stride,
            top_down: true,
            bgra: true,
            opaque: self.depth == 24,
        };
        // SAFETY: the drawable mutex pins this image. The core holds the
        // context and pack destination while fetching private source rows.
        unsafe {
            abi::pixel::read(gl, request, false, source, |at, row| {
                if (device.api.transfer)(self.bo, at, row.as_mut_ptr(), row.len(), false) == 0 {
                    Ok(())
                } else {
                    Err(0x502)
                }
            })
        }
    }
}

#[derive(Default)]
pub struct Targets {
    listener: Option<Listener>,
    depth: Option<Depth<DepthBuffer>>,
    back: Option<Image>,
    submitted: Vec<Image>,
    // Weak identity prevents a different context sharing this drawable
    // from releasing or publishing an unfinished back image.
    polling: Option<Weak<Context>>,
}

// An expired weak reference is still a reservation. Only a successful
// retirement or disposal of the target itself can remove it.
pub(super) fn available_to<T>(pin: &Option<Weak<T>>, owner: &Arc<T>) -> bool {
    pin.as_ref()
        .is_none_or(|p| std::ptr::eq(p.as_ptr(), Arc::as_ptr(owner)))
}
impl Targets {
    pub(super) fn polling(&self) -> bool {
        self.polling.is_some()
    }
    pub(super) fn available(&self, owner: &Arc<Context>) -> bool {
        available_to(&self.polling, owner)
    }
    pub(super) fn retired(&mut self, owner: &Arc<Context>) {
        if self.polling() && self.available(owner) {
            self.polling = None;
            if let Some(depth) = &mut self.depth
                && depth.submitted
            {
                depth.observed(0);
            }
        }
    }
    pub fn listen(&mut self, c: &Arc<Client>, window: u32) -> Option<&Listener> {
        if self.listener.is_none() {
            self.listener = Some(Listener::create(c, window)?);
        }
        self.listener.as_ref()
    }
    pub fn resized(&mut self) {
        self.depth = None;
        self.back = None;
        self.polling = None;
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
        if self.targets.polling() {
            return None;
        }
        self.acquire_image(c, true)?;
        self.targets.back.as_mut()
    }
    fn acquire_image(&mut self, c: &Arc<Client>, wait: bool) -> Option<bool> {
        if !wait && self.targets.back.is_some() {
            return Some(true);
        }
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
            if !wait {
                return Some(false);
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
        Some(true)
    }

    pub(super) fn poll_query(
        &mut self,
        c: &Arc<Client>,
        query: &abi::GlOcclusion,
        owner: &Arc<Context>,
    ) -> Result<(), u32> {
        if !self.targets.available(owner) || !self.acquire_image(c, false).ok_or(0x502u32)? {
            return Ok(());
        }
        let Targets { back, depth, .. } = &mut self.targets;
        let image = back.as_ref().ok_or(0x502u32)?;
        let device = image.screen.render.as_ref().ok_or(0x502u32)?;
        let depth = if self.depth_stencil {
            Some(
                Depth::ensure(depth, image.extent, |len| image.allocate_depth(len))
                    .ok_or(0x505u32)?,
            )
        } else {
            None
        };
        let (token, preserve) = depth.as_ref().map_or((std::ptr::null_mut(), false), |d| {
            (d.storage.token, d.initialized || d.submitted)
        });
        let [width, height] = image.extent.map(u32::from);
        // SAFETY: the drawable lock pins the attachments until the
        // core has retained any resources needed by an accepted job.
        let rc = unsafe {
            (query.poll)(
                device.handle,
                image.bo,
                width,
                height,
                image.stride,
                image.format(),
                token,
                preserve,
            )
        };
        if let Some(d) = depth {
            d.observed(rc);
        }
        match rc {
            0 => self.targets.polling = None,
            abi::OCCLUSION_PENDING => self.targets.polling = Some(Arc::downgrade(owner)),
            _ => (),
        }
        poll_result(rc)
    }

    pub fn flush(
        &mut self,
        c: &Arc<Client>,
        gl: &g31_abi::GlApi,
        owner: &Arc<Context>,
    ) -> Result<(), u32> {
        if !self.targets.available(owner) {
            return Err(0x502);
        }
        self.acquire_image(c, true).ok_or(0x502u32)?;
        let Targets { back, depth, .. } = &mut self.targets;
        back.as_ref()
            .ok_or(0x502u32)?
            .flush(gl, self.depth_stencil.then_some(depth))?;
        self.targets.polling = None;
        Ok(())
    }

    pub(super) fn blit_target(
        &mut self,
        c: &Arc<Client>,
        zs: bool,
    ) -> Result<abi::blit::Target, u32> {
        self.image(c).ok_or(0x502u32)?;
        let Targets { back, depth, .. } = &mut self.targets;
        let image = back.as_ref().ok_or(0x502u32)?;
        let depth = if zs && self.depth_stencil {
            Depth::ensure(depth, image.extent, |len| image.allocate_depth(len))
                .ok_or(0x505u32)?
                .storage
                .token
        } else {
            std::ptr::null_mut()
        };
        Ok(abi::blit::Target {
            storage: image.bo,
            depth,
            size: image.extent.map(u32::from),
            stride: image.stride,
            format: image.format(),
        })
    }
    pub(super) fn blit_complete(&mut self, zs: bool) {
        if zs
            && self.depth_stencil
            && let Some(depth) = &mut self.targets.depth
        {
            depth.initialized = true;
            depth.submitted = false;
        }
    }
    /// # Safety
    /// Without a bound PBO the application owns writable memory through
    /// the last requested packed pixel.
    pub unsafe fn read(
        &mut self,
        c: &Arc<Client>,
        gl: &abi::GlApi,
        request: abi::pixel::Request,
    ) -> Result<(), u32> {
        unsafe { self.image(c).ok_or(0x502u32)?.read(gl, request) }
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
    fn a_foreign_drawable_owner_must_not_consume_an_accepted_batch() {
        let owner = Arc::new(1);
        let other = Arc::new(1);
        let held = Some(Arc::downgrade(&owner));
        assert!(available_to(&held, &owner));
        assert!(!available_to(&held, &other));
        drop(owner);
        assert!(!available_to(&held, &other));
        assert!(available_to(&None, &other));
    }

    #[test]
    fn accepted_depth_is_preserved_on_resume_without_marking_a_retry_as_complete() {
        let mut slot = None;
        let extent = [4, 3];
        let d = Depth::ensure(&mut slot, extent, |_| Some(1u32)).unwrap();
        d.observed(abi::OCCLUSION_RETRY);
        assert!(!d.initialized && !d.submitted);
        d.observed(abi::OCCLUSION_PENDING);
        assert!(!d.initialized && d.submitted);
        d.observed(abi::OCCLUSION_RETRY);
        assert!(!d.initialized && d.submitted);
        Depth::write(
            &mut slot,
            extent,
            |_| panic!("same size"),
            |_, preserve| {
                assert!(preserve);
                0
            },
        )
        .unwrap();
        let d = slot.unwrap();
        assert!(d.initialized && !d.submitted);
        assert_eq!(poll_result(abi::OCCLUSION_PENDING), Ok(()));
        assert_eq!(poll_result(abi::OCCLUSION_RETRY), Ok(()));
        assert_eq!(poll_result(-1), Err(0x507));
        assert_eq!(poll_result(abi::NO_MEMORY), Err(0x505));
    }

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
            .is_err()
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
    fn depth_selected_for_blit_is_the_next_draws_attachment() {
        let mut slot = None;
        let depth = Depth::ensure(&mut slot, [17, 3], Some).unwrap();
        assert_eq!(depth.storage, 128 * 3);
        assert!(!depth.initialized);
        depth.initialized = true;
        let result = Depth::write(
            &mut slot,
            [17, 3],
            |_| unreachable!(),
            |storage, restore| {
                assert!(restore);
                assert_eq!(*storage, 128 * 3);
                -1
            },
        );
        assert_eq!(result, Err(0x507));
        let resized = Depth::ensure(&mut slot, [4, 4], Some).unwrap();
        assert_eq!(resized.storage, 256);
        assert!(!resized.initialized);
        assert_eq!(flush_result(abi::BUSY), Err(0x502));
        assert_eq!(flush_result(abi::NO_MEMORY), Err(0x505));
    }

    #[test]
    fn depth_requires_valid_geometry_and_successful_allocation() {
        let mut depth: Option<Depth<()>> = None;
        for size in [[0, 3], [1, 0], [16385, 1], [1, 65535]] {
            assert!(
                Depth::write(&mut depth, size, |_| unreachable!(), |_, _| unreachable!()).is_err()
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
            .is_err()
        );
        assert!(depth.is_none());
    }
}
