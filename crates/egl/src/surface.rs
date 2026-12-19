//! Render targets. An EGL swap publishes the completed native buffer. Only
//! the display owner can lock that front buffer and issue a KMS page flip.
use super::*;
use g31_abi::{
    Api,
    surface::{Image, SurfaceInfo, SurfaceRegistry},
};
use std::sync::Arc;
mod wayland;

pub(crate) fn registry(api: &'static Api) -> &'static SurfaceRegistry {
    // SAFETY: SURFACES negotiation guarantees a process-lifetime immutable table.
    unsafe { &*(api.surfaces)() }
}
pub(crate) struct Render {
    pub(crate) api: &'static Api,
    pub(crate) handle: P,
}
// SAFETY: the underlying g31_linux::Device supports concurrent operations and
// is destroyed exactly once at final Arc release.
unsafe impl Send for Render {}
unsafe impl Sync for Render {}
impl Drop for Render {
    fn drop(&mut self) {
        // SAFETY: exclusive owner of the device clone.
        unsafe { (self.api.close)(self.handle) }
    }
}

struct Storage {
    render: Arc<Render>,
    bo: P,
}
impl Drop for Storage {
    fn drop(&mut self) {
        // SAFETY: the pbuffer owns exactly one allocation.
        unsafe { (self.render.api.destroy)(self.bo) }
    }
}
#[derive(Clone, Copy)]
struct Window {
    native: P,
    generation: u64,
    registry: &'static SurfaceRegistry,
}
struct Lease {
    window: Window,
    image: Image,
}
impl Lease {
    fn publish(mut self) -> bool {
        let ticket = std::mem::take(&mut self.image.ticket);
        (self.window.registry.publish)(self.window.native, self.window.generation, ticket)
    }
}
impl Drop for Lease {
    fn drop(&mut self) {
        if self.image.ticket != 0 {
            (self.window.registry.cancel)(
                self.window.native,
                self.window.generation,
                self.image.ticket,
            );
        }
    }
}
enum Target {
    Offscreen(Storage, u32),
    Native(Window, Option<Lease>),
    Wayland(wayland::Chain),
}
#[derive(Clone, Copy)]
struct Layout {
    swap_rb: bool,
    opaque: bool,
}
impl Layout {
    fn from_fourcc(v: u32) -> Option<Self> {
        let bytes = v.to_le_bytes();
        if !matches!(&bytes, b"XR24" | b"AR24" | b"XB24" | b"AB24") {
            return None;
        }
        Some(Self {
            swap_rb: bytes[1] == b'R',
            opaque: bytes[0] == b'X',
        })
    }
    fn fourcc(self) -> u32 {
        u32::from_le_bytes(match (self.swap_rb, self.opaque) {
            (true, true) => *b"XR24",
            (true, false) => *b"AR24",
            (false, true) => *b"XB24",
            (false, false) => *b"AB24",
        })
    }
    fn source(self, size: [u32; 2], image: &Image) -> g31_abi::pixel::Source {
        g31_abi::pixel::Source {
            size,
            offset: u64::from(image.offset),
            stride: image.stride,
            top_down: true,
            bgra: self.swap_rb,
            opaque: self.opaque,
        }
    }
}
struct DepthBuffer {
    api: &'static Api,
    token: P,
    initialized: bool,
    submitted: bool,
    size: [u32; 2],
}
impl Drop for DepthBuffer {
    fn drop(&mut self) {
        // SAFETY: the surface owns this core-issued, optional BO.
        unsafe { (self.api.destroy)(self.token) }
    }
}
pub(crate) struct Surface {
    pub(crate) config_id: i32,
    pub(crate) depth_stencil: bool,
    depth: Option<DepthBuffer>,
    target: Target,
    pub(crate) size: [u32; 2],
    layout: Layout,
    pub(crate) swaps: u64,
    // Keep the accepted default attachments stable until retirement.
    pub(super) polling: bool,
    failed: bool,
}
// SAFETY: exclusive context ownership and the surface mutex serialize operations.
// The only native pointer is a generation-checked registry key, never dereferenced.
unsafe impl Send for Surface {}
impl Drop for Surface {
    fn drop(&mut self) {
        // An abandoned poll can still have an in-flight writer. Close
        // the native generation before dropping (and cancelling) its
        // ticket, otherwise another EGLSurface could reuse that slot.
        if self.polling {
            self.lose();
        }
    }
}
fn linear_size(width: u32, height: u32) -> Option<(u32, u32)> {
    if width == 0 || height == 0 || width > 16384 || height > 16384 {
        return None;
    }
    let pitch = width.checked_mul(4)?.checked_next_multiple_of(64)?;
    Some((pitch, pitch.checked_mul(height)?))
}
impl Surface {
    pub(crate) fn is_native(&self) -> bool {
        matches!(self.target, Target::Native(..))
    }

    pub(crate) fn native_key(&self) -> Option<(usize, u64)> {
        match &self.target {
            Target::Native(w, _) => Some((w.native as usize, w.generation)),
            Target::Wayland(w) => Some((w.native, w.id as u64)),
            _ => None,
        }
    }
    pub(crate) fn pbuffer(device: Arc<Render>, size: [u32; 2], opaque: bool) -> Result<Self, i32> {
        let (stride, bytes) = linear_size(size[0], size[1]).ok_or(BAD_ALLOC)?;
        // SAFETY: render remains alive throughout this allocation and the BO lifetime.
        let bo = unsafe { (device.api.create)(device.handle, bytes) };
        if bo.is_null() {
            return Err(BAD_ALLOC);
        }
        Ok(Self {
            config_id: 0,
            depth_stencil: false,
            depth: None,
            target: Target::Offscreen(Storage { render: device, bo }, stride),
            size,
            layout: Layout {
                swap_rb: false,
                opaque,
            },
            swaps: 0,
            polling: false,
            failed: false,
        })
    }
    pub(crate) fn window(
        api: &'static Api,
        device: P,
        device_generation: u64,
        native: P,
        format: u32,
    ) -> Result<Self, i32> {
        let mut info = SurfaceInfo::default();
        let registry = registry(api);
        // SAFETY: describe takes an opaque lookup key and a writable output.
        if !unsafe { (registry.describe)(native, &mut info) } {
            return Err(BAD_NATIVE_WINDOW);
        }
        if device_generation == 0
            || (registry.device_generation)(device) != device_generation
            || info.device != device
            || info.format != format
            || info.flags & 4 == 0
        {
            return Err(BAD_MATCH);
        }
        linear_size(info.width, info.height).ok_or(BAD_MATCH)?;
        Ok(Self {
            config_id: 0,
            depth_stencil: false,
            depth: None,
            target: Target::Native(
                Window {
                    native,
                    generation: info.generation,
                    registry,
                },
                None,
            ),
            size: [info.width, info.height],
            layout: Layout::from_fourcc(info.format).ok_or(BAD_MATCH)?,
            swaps: 0,
            polling: false,
            failed: false,
        })
    }
    pub(crate) unsafe fn wayland_window(
        session: Arc<std::sync::Mutex<crate::wayland::Session>>,
        render: Arc<Render>,
        native: P,
        format: u32,
    ) -> Result<Self, i32> {
        // SAFETY: explicit native platform, display and wl_egl_window from the EGL caller.
        let chain = unsafe { wayland::Chain::create(session, render, native, format) }?;
        let size = chain.size()?;
        Ok(Self {
            config_id: 0,
            depth_stencil: false,
            depth: None,
            size,
            layout: Layout::from_fourcc(format).ok_or(BAD_MATCH)?,
            target: Target::Wayland(chain),
            swaps: 0,
            polling: false,
            failed: false,
        })
    }
    pub(crate) fn dimensions(&mut self) -> Result<[u32; 2], i32> {
        if !self.polling
            && let Target::Wayland(chain) = &self.target
        {
            self.size = chain.size()?
        }
        Ok(self.size)
    }

    fn image(&mut self) -> Result<Image, i32> {
        self.acquire_image(true)?.ok_or(BAD_ACCESS)
    }
    fn acquire_image(&mut self, wait: bool) -> Result<Option<Image>, i32> {
        if self.failed {
            return Err(BAD_SURFACE);
        }
        match &mut self.target {
            Target::Wayland(w) => {
                if !self.polling {
                    self.size = w.size()?;
                }
                w.image(self.size, wait)
            }
            Target::Offscreen(s, stride) => Ok(Some(Image {
                render: s.render.handle,
                storage: s.bo,
                stride: *stride,
                ..Image::default()
            })),
            Target::Native(w, lease) => {
                if let Some(current) = lease {
                    return Ok(Some(current.image));
                }
                let mut image = Image::default();
                // SAFETY: acquire writes a unique ticket and pins both borrowed handles.
                if !unsafe { (w.registry.acquire)(w.native, w.generation, &mut image) } {
                    return Err(BAD_ALLOC);
                }
                let acquired = Lease { window: *w, image };
                if image.offset != 0 || image.stride < self.size[0] * 4 || image.stride % 64 != 0 {
                    return Err(BAD_MATCH);
                }
                *lease = Some(acquired);
                Ok(Some(image))
            }
        }
    }
    // Depth belongs to the logical surface. Flushes and blits must reuse
    // the same D24S8 allocation across color-buffer rotation.
    fn ensure_depth(&mut self, render: P) -> Result<&mut DepthBuffer, i32> {
        if self.depth.as_ref().is_none_or(|d| d.size != self.size) {
            let api = match &self.target {
                Target::Offscreen(s, _) => s.render.api,
                _ => state::api()?,
            };
            let (_, len) = linear_size(self.size[0], self.size[1]).ok_or(BAD_ALLOC)?;
            // SAFETY: the active image keeps its render token alive.
            let token = unsafe { (api.create)(render, len) };
            if token.is_null() {
                return Err(BAD_ALLOC);
            }
            self.depth = Some(DepthBuffer {
                api,
                token,
                initialized: false,
                submitted: false,
                size: self.size,
            });
        }
        self.depth.as_mut().ok_or(BAD_ALLOC)
    }
    pub(super) fn blit_target(&mut self, zs: bool) -> Result<g31_abi::blit::Target, u32> {
        if self.failed {
            return Err(0x507);
        }
        let image = self.image().map_err(state::gl_error)?;
        if image.storage.is_null() || image.render.is_null() || image.offset != 0 {
            return Err(0x502);
        }
        let depth = if zs && self.depth_stencil {
            self.ensure_depth(image.render)
                .map_err(state::gl_error)?
                .token
        } else {
            null_mut()
        };
        Ok(g31_abi::blit::Target {
            storage: image.storage,
            depth,
            size: self.size,
            stride: image.stride,
            format: self.layout.fourcc(),
        })
    }
    pub(super) fn blit_complete(&mut self, zs: bool) {
        if zs
            && self.depth_stencil
            && let Some(depth) = &mut self.depth
        {
            depth.initialized = true;
            depth.submitted = false;
        }
    }
    pub(super) fn poll_query(
        &mut self,
        query: &g31_abi::GlOcclusion,
        color_only: bool,
    ) -> Result<i32, i32> {
        let Some(img) = self.acquire_image(false)? else {
            return Ok(g31_abi::OCCLUSION_RETRY);
        };
        let [w, h] = self.size;
        let format = self.layout.fourcc();
        let depth = if self.depth_stencil && !color_only {
            Some(self.ensure_depth(img.render)?)
        } else {
            None
        };
        let (token, preserve) = depth.as_ref().map_or((null_mut(), false), |d| {
            (d.token, d.initialized || d.submitted)
        });
        // SAFETY: the surface lock pins both handles until the core
        // has retained the resources needed by any submitted job.
        let rc = unsafe {
            (query.poll)(
                img.render,
                img.storage,
                w,
                h,
                img.stride,
                format,
                token,
                preserve,
            )
        };
        if let Some(d) = depth {
            match rc {
                0 => {
                    d.initialized = true;
                    d.submitted = false;
                }
                g31_abi::OCCLUSION_PENDING => d.submitted = true,
                _ => (),
            }
        }
        match rc {
            0 => self.polling = false,
            g31_abi::OCCLUSION_PENDING => self.polling = true,
            _ => (),
        }
        if !matches!(rc, g31_abi::OCCLUSION_PENDING | g31_abi::OCCLUSION_RETRY) {
            self.check(rc)?;
        }
        Ok(rc)
    }
    pub(crate) fn flush(&mut self, gl: &g31_abi::GlApi, color_only: bool) -> Result<(), i32> {
        if !(gl.pending)() {
            // End the previous color pass even if it did not contain triangles.
            // SAFETY: without packets core only drops the clear marker.
            unsafe {
                (gl.flush)(null_mut(), null_mut(), 0, 0, 0, 0);
            }
            self.polling = false;
            return Ok(());
        }
        let img = self.image()?;
        let format = self.layout.fourcc();
        // Indirect draws never touch the optional default depth plane.
        // Do not allocate one or mark stale contents as initialized.
        if self.depth_stencil && !color_only {
            let [w, h] = self.size;
            let d = self.ensure_depth(img.render)?;
            // SAFETY: surface lock excludes simultaneous use and destruction.
            let rc = unsafe {
                ((*((gl.framebuffer)())).flush_depth)(
                    img.render,
                    img.storage,
                    w,
                    h,
                    img.stride,
                    format,
                    d.token,
                    d.initialized || d.submitted,
                )
            };
            if rc == 0 {
                d.initialized = true;
                d.submitted = false;
                self.polling = false;
            }
            return self.check(rc);
        }
        // SAFETY: exclusive ownership of this frame pins the device and BO.
        let rc = unsafe {
            (gl.flush)(
                img.render,
                img.storage,
                self.size[0],
                self.size[1],
                img.stride,
                format,
            )
        };
        self.check(rc)?;
        self.polling = false;
        Ok(())
    }
    pub(super) fn lose(&mut self) {
        if !self.failed
            && let Target::Native(w, _) = &self.target
        {
            // Stop new leases before the current ticket can be dropped.
            (w.registry.unregister)(w.native, w.generation);
        }
        self.failed = true;
    }
    fn check(&mut self, rc: i32) -> Result<(), i32> {
        if rc == g31_abi::BUSY {
            return Err(BAD_ACCESS);
        }
        if rc == g31_abi::NO_MEMORY {
            return Err(BAD_ALLOC);
        }
        if rc == g31_abi::INVALID_LAYOUT {
            return Err(BAD_MATCH);
        }
        if rc != 0 {
            self.lose();
            return Err(CONTEXT_LOST);
        }
        Ok(())
    }
    /// # Safety
    /// The active GL context owns any bound pixel pack buffer. Otherwise the
    /// caller supplies writable client memory described by the pack state.
    pub(crate) unsafe fn read(
        &mut self,
        api: &Api,
        gl: &g31_abi::GlApi,
        request: g31_abi::pixel::Request,
        es: bool,
    ) -> Result<(), u32> {
        let img = self.image().map_err(state::gl_error)?;
        let source = self.layout.source(self.size, &img);
        // SAFETY: the current native lease pins the BO. The layout code
        // supplies an exclusive staging row for each checked source offset.
        unsafe {
            g31_abi::pixel::read(gl, request, es, source, |at, row| {
                if (api.transfer)(img.storage, at, row.as_mut_ptr(), row.len(), false) == 0 {
                    Ok(())
                } else {
                    Err(0x502)
                }
            })
        }
    }
    pub(crate) fn swap(&mut self) -> Result<(), i32> {
        // A swap after no drawing is legal, but is never first-frame proof.
        self.image()?;
        if let Target::Wayland(w) = &mut self.target {
            w.swap()?;
            self.swaps = self.swaps.wrapping_add(1);
        }
        if let Target::Native(_, lease) = &mut self.target {
            let current = lease.take().ok_or(BAD_SURFACE)?;
            if !current.publish() {
                return Err(BAD_NATIVE_WINDOW);
            }
            if !cfg!(any(test, debug_assertions))
                && let Some(d) = &mut self.depth
            {
                // EGL_SWAP_BEHAVIOR is EGL_BUFFER_DESTROYED, so the default
                // depth/stencil contents are undefined after publishing a swap.
                d.initialized = false;
                d.submitted = false;
            }
            self.swaps = self.swaps.wrapping_add(1);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn abandoned_native_submission_closes_the_generation_before_releasing_the_ticket() {
        use std::cell::Cell;
        thread_local! {static ORDER:Cell<u32>=const{Cell::new(0)};}
        extern "C" fn unregister(_: P, _: u64) {
            ORDER.set(ORDER.get() * 10 + 1)
        }
        extern "C" fn cancel(_: P, _: u64, _: u64) -> bool {
            ORDER.set(ORDER.get() * 10 + 2);
            true
        }
        static TABLE: std::sync::OnceLock<SurfaceRegistry> = std::sync::OnceLock::new();
        let registry = TABLE.get_or_init(|| {
            // SAFETY: the linked core keeps the negotiated table resident.
            let api =
                unsafe { g31_abi::resolve(g31_core::g31_get_api_v1, g31_abi::SURFACES) }.unwrap();
            SurfaceRegistry {
                unregister,
                cancel,
                ..*registry(api)
            }
        });
        let window = Window {
            native: null_mut(),
            generation: 1,
            registry,
        };
        for (polling, failed, expected) in [(false, false, 2), (true, false, 12), (true, true, 12)]
        {
            ORDER.set(0);
            let lease = Lease {
                window,
                image: Image {
                    ticket: 1,
                    ..Default::default()
                },
            };
            let mut surface = Surface {
                config_id: 0,
                depth_stencil: false,
                depth: None,
                target: Target::Native(window, Some(lease)),
                size: [16, 16],
                layout: Layout {
                    swap_rb: false,
                    opaque: false,
                },
                swaps: 0,
                polling,
                failed: false,
            };
            if failed {
                surface.lose();
            }
            drop(surface);
            assert_eq!(ORDER.get(), expected);
        }
    }

    #[test]
    fn stride_preserves_padding_and_rejects_size_overflow() {
        assert_eq!(linear_size(17, 7), Some((128, 896)));
        assert_eq!(linear_size(640, 480), Some((2560, 1_228_800)));
        assert_eq!(linear_size(u32::MAX, 1), None);
        assert_eq!(linear_size(1, 0), None);
    }
    #[test]
    fn drm_and_gl_byte_order_and_display_row_origin() {
        for format in [b"XR24", b"AR24", b"XB24", b"AB24"] {
            let l = Layout::from_fourcc(u32::from_le_bytes(*format)).unwrap();
            assert_eq!(l.fourcc(), u32::from_le_bytes(*format));
            let source = l.source(
                [1, 2],
                &Image {
                    stride: 64,
                    offset: 8,
                    ..Default::default()
                },
            );
            let mut p = [0u8; 4];
            let req = g31_abi::pixel::Request {
                rect: [0, 0, 1, 1],
                format: 0x1908,
                ty: 0x1401,
                data: null_mut(),
            };
            // SAFETY: the four-byte output buffer is supplied explicitly.
            unsafe {
                g31_abi::pixel::read_locked(
                    Default::default(),
                    req,
                    true,
                    source,
                    Some(&mut p),
                    |at, row| {
                        assert_eq!(at, 72);
                        row.copy_from_slice(&[1, 2, 3, 4]);
                        Ok(())
                    },
                )
                .unwrap();
            }
            assert_eq!(p[0], if format[1] == b'R' { 3 } else { 1 });
            assert_eq!(p[2], if format[1] == b'R' { 1 } else { 3 });
            assert_eq!(p[3], if format[0] == b'X' { 255 } else { 4 });
        }
        assert!(Layout::from_fourcc(u32::from_le_bytes(*b"NV12")).is_none());
    }
}
