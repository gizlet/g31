//! Render targets. An EGL swap publishes the completed native buffer. Only
//! the display owner can lock that front buffer and issue a KMS page flip.
use super::*;
use g31_abi::{
    Api,
    surface::{Image, SurfaceInfo, SurfaceRegistry},
};
use std::{slice, sync::Arc};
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
    fn convert(self, rgba: &mut [u8]) {
        if self.swap_rb {
            rgba.swap(0, 2)
        }
        if self.opaque {
            rgba[3] = 255
        }
    }
}
struct DepthBuffer {
    api: &'static Api,
    token: P,
    initialized: bool,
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
    failed: bool,
}
// SAFETY: exclusive context ownership and the surface mutex serialize operations.
// The only native pointer is a generation-checked registry key, never dereferenced.
unsafe impl Send for Surface {}
fn linear_size(width: u32, height: u32) -> Option<(u32, u32)> {
    if width == 0 || height == 0 || width > 16384 || height > 16384 {
        return None;
    }
    let pitch = width.checked_mul(4)?.checked_next_multiple_of(64)?;
    Some((pitch, pitch.checked_mul(height)?))
}
impl Surface {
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
            failed: false,
        })
    }
    pub(crate) fn dimensions(&mut self) -> Result<[u32; 2], i32> {
        if let Target::Wayland(chain) = &self.target {
            self.size = chain.size()?
        }
        Ok(self.size)
    }

    fn image(&mut self) -> Result<Image, i32> {
        if self.failed {
            return Err(BAD_SURFACE);
        }
        match &mut self.target {
            Target::Wayland(w) => {
                self.size = w.size()?;
                w.image(self.size)
            }
            Target::Offscreen(s, stride) => Ok(Image {
                render: s.render.handle,
                storage: s.bo,
                stride: *stride,
                ..Image::default()
            }),
            Target::Native(w, lease) => {
                if let Some(current) = lease {
                    return Ok(current.image);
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
                Ok(image)
            }
        }
    }
    pub(crate) fn flush(&mut self, gl: &g31_abi::GlApi) -> Result<(), i32> {
        if !(gl.pending)() {
            // End the previous color pass even if it did not contain triangles.
            // SAFETY: without packets core only drops the clear marker.
            unsafe {
                (gl.flush)(null_mut(), null_mut(), 0, 0, 0, 0);
            }
            return Ok(());
        }
        let img = self.image()?;
        let format = match (self.layout.swap_rb, self.layout.opaque) {
            (true, true) => b"XR24",
            (true, false) => b"AR24",
            (false, true) => b"XB24",
            (false, false) => b"AB24",
        };
        // Depth belongs to the logical surface. Retain it across color
        // buffers and reads until a resize or final destruction.
        if self.depth_stencil {
            if self.depth.as_ref().is_none_or(|d| d.size != self.size) {
                let api = state::api()?;
                let (_, len) = linear_size(self.size[0], self.size[1]).ok_or(BAD_ALLOC)?;
                // SAFETY: the native image keeps its render token alive.
                let token = unsafe { (api.create)(img.render, len) };
                if token.is_null() {
                    return Err(BAD_ALLOC);
                }
                self.depth = Some(DepthBuffer {
                    api,
                    token,
                    initialized: false,
                    size: self.size,
                });
            }
            let d = self.depth.as_mut().ok_or(BAD_ALLOC)?;
            // SAFETY: surface lock excludes simultaneous use and destruction.
            let rc = unsafe {
                ((*((gl.framebuffer)())).flush_depth)(
                    img.render,
                    img.storage,
                    self.size[0],
                    self.size[1],
                    img.stride,
                    u32::from_le_bytes(*format),
                    d.token,
                    d.initialized,
                )
            };
            if rc == 0 {
                d.initialized = true;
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
                u32::from_le_bytes(*format),
            )
        };
        self.check(rc)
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
            self.failed = true;
            if let Target::Native(w, _) = &mut self.target {
                // The kernel retirement service retains in-flight BO references.
                // Stop new leases before the current ticket can be dropped.
                (w.registry.unregister)(w.native, w.generation);
            }
            return Err(CONTEXT_LOST);
        }
        Ok(())
    }
    /// # Safety
    /// Caller supplies width * height * 4 writable bytes, packed RGBA8.
    pub(crate) unsafe fn read(
        &mut self,
        api: &Api,
        rect: [u32; 4],
        data: *mut u8,
    ) -> Result<(), i32> {
        let [x, y, width, height] = rect;
        self.dimensions()?;
        if width == 0 || height == 0 {
            return Ok(());
        }
        if data.is_null()
            || x.checked_add(width).is_none_or(|v| v > self.size[0])
            || y.checked_add(height).is_none_or(|v| v > self.size[1])
        {
            return Err(BAD_PARAMETER);
        }
        let img = self.image()?;
        let len = width as usize * 4;
        for row in 0..height {
            // GL's origin is the lower left. Display buffers have their origin at the top.
            let offset =
                u64::from(self.size[1] - 1 - y - row) * u64::from(img.stride) + u64::from(x) * 4;
            // SAFETY: the row is within the output size promised by the caller.
            let dst = unsafe { data.add(row as usize * len) };
            // SAFETY: BO reference and exclusive output row are valid until return.
            if unsafe { (api.transfer)(img.storage, offset, dst, len, false) } != 0 {
                return Err(BAD_ACCESS);
            }
            // SAFETY: successful transfer initialized every byte in the row.
            for pixel in unsafe { slice::from_raw_parts_mut(dst, len) }
                .as_chunks_mut::<4>()
                .0
            {
                self.layout.convert(pixel);
            }
        }
        Ok(())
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
            self.swaps = self.swaps.wrapping_add(1);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stride_preserves_padding_and_rejects_size_overflow() {
        assert_eq!(linear_size(17, 7), Some((128, 896)));
        assert_eq!(linear_size(640, 480), Some((2560, 1_228_800)));
        assert_eq!(linear_size(u32::MAX, 1), None);
        assert_eq!(linear_size(1, 0), None);
    }
    #[test]
    fn drm_and_gl_byte_order_roundtrips() {
        for format in [b"XR24", b"AR24", b"XB24", b"AB24"] {
            let l = Layout::from_fourcc(u32::from_le_bytes(*format)).unwrap();
            let mut p = [1, 2, 3, 4];
            l.convert(&mut p);
            assert_eq!(p[0], if format[1] == b'R' { 3 } else { 1 });
            l.convert(&mut p);
            assert_eq!(p, [1, 2, 3, if format[0] == b'X' { 255 } else { 4 }]);
        }
        assert!(Layout::from_fourcc(u32::from_le_bytes(*b"NV12")).is_none());
    }
}
