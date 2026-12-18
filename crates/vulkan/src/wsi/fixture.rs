//! Test-only presentation engine. No DRM or window connection is opened.
use super::*;
use std::{cell::RefCell, collections::HashSet};
thread_local! {static SESSION:RefCell<Option<Arc<Engine>>>=const{RefCell::new(None)};}
pub(super) fn enabled() -> bool {
    SESSION.with_borrow(Option::is_some)
}
pub(crate) fn install(engine: Option<Arc<Engine>>) {
    SESSION.set(engine)
}
pub(super) fn create(_: &vk::HeadlessSurfaceCreateInfoEXT<'_>) -> Result<Arc<dyn Platform>> {
    SESSION.with_borrow(|s| s.clone().map(|x| x as Arc<dyn Platform>).ok_or(LOST))
}
#[derive(Default)]
pub(crate) struct Events {
    pub rendering: bool,
    pub clears: Vec<[u8; 4]>,
    pub synchronous: bool,
    pub size: Option<[u32; 2]>,
    pub busy: bool,
    pub lost: bool,
    pub fail_after: Option<usize>,
    pub registered: HashSet<u64>,
    pub submitted: Vec<u64>,
    pub released: HashSet<u64>,
    pub retired: Vec<u64>,
}
#[derive(Default)]
pub(crate) struct Engine(pub Mutex<Events>);
impl Platform for Engine {
    fn synchronous_present(&self) -> bool {
        self.0.lock().unwrap().synchronous
    }
    fn mailbox(&self) -> bool {
        self.synchronous_present()
    }
    fn status(&self, frame: Frame) -> Result {
        let s = self.0.lock().unwrap();
        if s.lost {
            return Err(LOST);
        }
        if s.size.is_some_and(|size| size != frame.size) {
            return Err(STALE);
        }
        Ok(())
    }
    fn caps(&self, _: &Render) -> Result<Caps> {
        let state = self.0.lock().unwrap();
        if state.lost {
            return Err(LOST);
        }
        Ok(Caps {
            extent: state.size,
            format: vk::Format::B8G8R8A8_UNORM,
            alpha: vk::CompositeAlphaFlagsKHR::OPAQUE,
        })
    }
    fn register(&self, frame: Frame, _: OwnedFd, stride: u32) -> Result {
        let mut s = self.0.lock().unwrap();
        if s.fail_after == Some(s.registered.len()) {
            return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
        }
        if stride < frame.size[0] * 4
            || !stride.is_multiple_of(64)
            || !s.registered.insert(frame.key)
        {
            return Err(INVALID);
        }
        Ok(())
    }
    fn present(&self, key: u64) -> Result {
        let mut s = self.0.lock().unwrap();
        if s.lost || !s.registered.contains(&key) {
            return Err(LOST);
        }
        if s.busy {
            return Err(vk::Result::NOT_READY);
        }
        s.submitted.push(key);
        Ok(())
    }
    fn released(&self, key: u64) -> Result<bool> {
        let mut s = self.0.lock().unwrap();
        if s.lost {
            return Err(LOST);
        }
        Ok(s.released.remove(&key))
    }
    fn retire(&self, key: u64) {
        let mut s = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if s.registered.remove(&key) {
            s.retired.push(key)
        }
    }
}

// Exercise ownership of imported file descriptors without opening any
// hardware. Neither the token nor the Unix socket is passed to a DRM API.
pub(crate) fn render() -> Option<Arc<Render>> {
    use g31_abi::{Api, Graphics, GraphicsDraw, Handle};
    use std::os::fd::IntoRawFd;
    if !enabled() {
        return None;
    }
    unsafe extern "C" fn allocate(_: Handle, _: u32) -> Handle {
        SESSION.with_borrow(|s| {
            s.clone().map_or(ptr::null_mut(), |engine| {
                Box::into_raw(Box::new(engine)).cast()
            })
        })
    }
    unsafe extern "C" fn destroy(bo: Handle) {
        if !bo.is_null() {
            unsafe { drop(Box::from_raw(bo.cast::<Arc<Engine>>())) }
        }
    }
    unsafe extern "C" fn export(_: Handle) -> i32 {
        std::os::unix::net::UnixStream::pair().map_or(-1, |(a, _)| a.into_raw_fd())
    }
    unsafe extern "C" fn capture(_: Handle, pipeline: Handle, p: *const GraphicsDraw) -> Handle {
        let Some(draw) = (unsafe { p.as_ref() }) else {
            return ptr::null_mut();
        };
        if draw.target.is_null()
            || draw.clear.is_null()
            || !pipeline.is_null()
            || draw.vertex_count != 0
            || draw.bgra != 1
            || draw.row_pitch < draw.width * 4
        {
            return ptr::null_mut();
        }
        // Keep the actual render-pass compilation, view validation and
        // queue dependencies. Replace only the final GPU call and fence.
        let engine = unsafe { &*draw.target.cast::<Arc<Engine>>() };
        engine
            .0
            .lock()
            .unwrap()
            .clears
            .push(unsafe { draw.clear.cast::<[u8; 4]>().read_unaligned() });
        Box::into_raw(Box::new(engine.clone())).cast()
    }
    unsafe extern "C" fn poll(token: Handle) -> i32 {
        let engine = unsafe { &*token.cast::<Arc<Engine>>() };
        i32::from(!engine.0.lock().unwrap().rendering)
    }
    // This fixture only models a single-sample presentable image. Never
    // send its recorder tokens through a real core GPU callback.
    unsafe extern "C" fn no_draw4(
        _: Handle,
        _: Handle,
        _: *const g31_abi::GraphicsDraw,
        _: u32,
        _: u32,
    ) -> Handle {
        std::ptr::null_mut()
    }
    unsafe extern "C" fn no_resolve4(
        _: Handle,
        _: *const g31_abi::GraphicsTarget,
        _: *const g31_abi::GraphicsTarget,
    ) -> Handle {
        std::ptr::null_mut()
    }
    unsafe extern "C" fn no_region(
        _: Handle,
        _: *const g31_abi::GraphicsTarget,
        _: *const g31_abi::GraphicsTarget,
        _: *const g31_abi::GraphicsRegion,
    ) -> Handle {
        std::ptr::null_mut()
    }
    unsafe extern "C" fn no_sample(
        _: Handle,
        _: Handle,
        _: *const g31_abi::GraphicsDraw,
        _: *const g31_abi::GraphicsSampling,
    ) -> Handle {
        std::ptr::null_mut()
    }
    unsafe extern "C" fn no_blit(
        _: Handle,
        _: *const g31_abi::GraphicsSampling,
        _: *const g31_abi::GraphicsTarget,
        _: *const g31_abi::GraphicsBlit,
    ) -> Handle {
        std::ptr::null_mut()
    }
    extern "C" fn graphics() -> *const Graphics {
        static DISPATCH: std::sync::OnceLock<Graphics> = std::sync::OnceLock::new();
        DISPATCH.get_or_init(|| {
            let table = unsafe {
                g31_abi::resolve(g31_core::g31_get_api_v1, g31_abi::GRAPHICS_TABLE_FEATURES)
            }
            .unwrap();
            let original = unsafe { &*(table.graphics)() };
            Graphics {
                compile: original.compile,
                destroy: original.destroy,
                submit: capture,
                submit4: no_draw4,
                resolve4: no_resolve4,
                resolve_region4: no_region,
                sampled_binding: original.sampled_binding,
                submit_sampled: no_sample,
                blit_sampled: no_blit,
                gpu_revision: crate::device::graphics::fixture_gpu_revision,
            }
        })
    }
    static TABLE: std::sync::OnceLock<Api> = std::sync::OnceLock::new();
    let api = TABLE.get_or_init(|| {
        let real = unsafe { g31_abi::resolve(g31_core::g31_get_api_v1, 0) }.unwrap();
        Api {
            create: allocate,
            destroy,
            export,
            graphics,
            header: g31_abi::Header::new(
                real.header.features
                    & !(g31_abi::GRAPHICS_PARAMETERS
                        | g31_abi::GRAPHICS_INDEXED
                        | g31_abi::GRAPHICS_INDIRECT
                        | g31_abi::GRAPHICS_COUNT
                        | g31_abi::GRAPHICS_CLEAR
                        | g31_abi::GRAPHICS_SCISSOR
                        | g31_abi::GRAPHICS_VK),
            ),
            fence_status: poll,
            fence_destroy: destroy,
            ..unsafe { ptr::read(real) }
        }
    });
    Some(Arc::new(Render {
        api,
        device: ptr::null_mut(),
    }))
}
