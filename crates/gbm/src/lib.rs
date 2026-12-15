//! GBM C ABI. The caller owns the original DRM fd and keeps devices alive
//! until their last BO/surface is destroyed. All GPU storage is owned and
//! released via the resident core's versioned function table.
mod display;
mod layout;
mod surface;
mod transfer;
use g31_abi::{self as abi, Api, Handle};
#[cfg(test)]
use g31_core as _;
use layout::Layout;
use std::{
    ffi::{c_char, c_void},
    os::fd::{AsRawFd, BorrowedFd, FromRawFd, OwnedFd},
    ptr::{null, null_mut},
    sync::Mutex,
};

// The initial 72-byte registry did not have device pins. Pin methods may
// only be dereferenced after negotiating the extended table capability.
const REQUIRED: u64 = abi::LINEAR | abi::PRIME | abi::SURFACES | abi::DEVICE_PINS | abi::INTEROP;

fn reject<T>(v: T, errno: i32) -> T {
    #[cfg(target_os = "linux")]
    // SAFETY: glibc returns writable errno storage for this thread.
    unsafe {
        *libc::__errno_location() = errno;
    }
    #[cfg(not(target_os = "linux"))]
    let _ = errno;
    v
}

struct Device {
    generation: u64,
    fd: i32,
    core: &'static Api,
    render: Handle,
    kms: Option<display::Display>,
}

impl Device {
    fn display(&self) -> bool {
        self.kms.is_some()
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        if self.generation != 0 {
            // SAFETY: a positive registration guarantees a resident table.
            let registry = unsafe { &*(self.core.surfaces)() };
            (registry.unregister_device)(std::ptr::from_mut(self).cast(), self.generation);
        }
        // SAFETY: open provided this owned render handle.
        unsafe {
            (self.core.close)(self.render);
        }
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn gbm_create_device(fd: i32) -> *mut Device {
    // SAFETY: F_GETFD does not borrow an invalid raw descriptor. Borrow
    // it only after validation, for the lifetime guaranteed by the caller.
    if fd < 0 || unsafe { libc::fcntl(fd, libc::F_GETFD) } < 0 {
        return reject(null_mut(), libc::EBADF);
    }
    let Some(core) = abi::core(REQUIRED) else {
        return reject(null_mut(), libc::ENOSYS);
    };
    // SAFETY: open validates the caller's borrowed DRM file and takes a duplicate.
    let render = unsafe { (core.open)(fd) };
    let (render, kms) = if render.is_null() {
        // SAFETY: the caller retains this file through device destruction.
        match display::Display::open(unsafe { BorrowedFd::borrow_raw(fd) }, core) {
            Ok((display, render)) => (render, Some(display)),
            Err(e) => return reject(null_mut(), e.raw_os_error().unwrap_or(libc::ENODEV)),
        }
    } else {
        (render, None)
    };
    let dev = abi::allocate(Device {
        generation: 0,
        fd,
        core,
        render,
        kms,
    });
    if dev.is_null() {
        return reject(null_mut(), libc::ENOMEM);
    }
    // SAFETY: register only the new GBM identity. The resident core takes
    // its own render pin before this device becomes externally visible.
    let generation = unsafe {
        (core.surfaces)()
            .as_ref()
            .map_or(0, |s| (s.register_device)(dev.cast(), render))
    };
    if generation == 0 {
        // SAFETY: no registration or external references were published.
        unsafe { abi::release(dev) }
        return reject(null_mut(), libc::ENOMEM);
    }
    // SAFETY: still sole owner of the GBM object.
    unsafe {
        (*dev).generation = generation;
    }
    dev
}

#[unsafe(no_mangle)]
unsafe extern "C" fn gbm_device_destroy(device: *mut Device) {
    // SAFETY: final owner returns the exact pointer from gbm_create_device.
    unsafe { abi::release(device) }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn gbm_device_get_fd(device: *mut Device) -> i32 {
    // SAFETY: borrowed live device for this call.
    unsafe { device.as_ref() }.map_or(-1, |d| d.fd)
}

#[unsafe(no_mangle)]
extern "C" fn gbm_device_get_backend_name(device: *mut Device) -> *const c_char {
    if device.is_null() {
        null()
    } else {
        c"g31".as_ptr()
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn gbm_device_is_format_supported(
    device: *mut Device,
    format: u32,
    flags: u32,
) -> i32 {
    // SAFETY: borrowed live device for this query.
    i32::from(
        unsafe { device.as_ref() }.is_some_and(|d| layout::supported(format, flags, d.display())),
    )
}

#[unsafe(no_mangle)]
extern "C" fn gbm_device_get_format_modifier_plane_count(
    device: *mut Device,
    format: u32,
    modifier: u64,
) -> i32 {
    if !device.is_null() && layout::bpp(format).is_some() && modifier == 0 {
        1
    } else {
        reject(-1, libc::EINVAL)
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn gbm_format_get_name(format: u32, desc: *mut c_char) -> *mut c_char {
    if desc.is_null() {
        return reject(null_mut(), libc::EINVAL);
    }
    let [a, b, c, d] = layout::canonical(format).to_le_bytes();
    // SAFETY: gbm_format_name_desc is exactly char name[5].
    unsafe {
        desc.cast::<[u8; 5]>().write([a, b, c, d, 0]);
    }
    desc
}

type Destructor = unsafe extern "C" fn(*mut Bo, *mut c_void);

struct User {
    data: *mut c_void,
    destroy: Option<Destructor>,
}

struct Bo {
    device: *mut Device,
    core: &'static Api,
    storage: Handle,
    scanout: Option<std::sync::Arc<display::Scanout>>,
    layout: Layout,
    export_tag: Mutex<Option<usize>>,
    user: Mutex<User>,
}

impl Drop for Bo {
    fn drop(&mut self) {
        if let Some(tag) = self
            .export_tag
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            // SAFETY: core is resident, INTEROP is negotiated at device creation.
            unsafe {
                ((*(self.core.interop)()).untag_linear)(tag as Handle);
            }
        }
        // SAFETY: only the module that created this opaque BO frees it.
        unsafe {
            (self.core.destroy)(self.storage);
        }
    }
}

#[repr(C)]
union BoHandle {
    ptr: *mut c_void,
    u32: u32,
    u64: u64,
}

unsafe fn allocate_bo(device: *mut Device, layout: Layout, fd: Option<i32>) -> *mut Bo {
    // SAFETY: caller has validated this live device.
    let dev = unsafe { &*device };
    let exported;
    let (scanout, layout, fd) = match (&dev.kms, fd) {
        (Some(kms), None) => {
            let (scanout, actual) = match kms.allocate(layout) {
                Ok(pair) => pair,
                Err(e) => return reject(null_mut(), e.raw_os_error().unwrap_or(libc::EINVAL)),
            };
            exported = match scanout.export() {
                Ok(fd) => fd,
                Err(e) => return reject(null_mut(), e.raw_os_error().unwrap_or(libc::EIO)),
            };
            (Some(scanout), actual, Some(exported.as_raw_fd()))
        }
        (Some(kms), Some(fd)) => match kms.import(fd) {
            Ok(scanout) => (Some(scanout), layout, Some(fd)),
            Err(e) => return reject(null_mut(), e.raw_os_error().unwrap_or(libc::EINVAL)),
        },
        (None, fd) => (None, layout, fd),
    };
    // SAFETY: caller owns any input fd for the call. Core validates the
    // complete plane including stride and offset, and retains its own fd.
    let storage = unsafe {
        match fd {
            Some(fd) => (dev.core.import)(
                dev.render,
                fd,
                u64::from(layout.bytes) + u64::from(layout.offset),
            ),
            None => (dev.core.create)(dev.render, layout.bytes),
        }
    };
    if storage.is_null() {
        return reject(
            null_mut(),
            if fd.is_some() {
                libc::EINVAL
            } else {
                libc::ENOMEM
            },
        );
    }
    abi::allocate(Bo {
        export_tag: Mutex::default(),
        device,
        core: dev.core,
        storage,
        scanout,
        layout,
        user: Mutex::new(User {
            data: null_mut(),
            destroy: None,
        }),
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn gbm_bo_create(
    device: *mut Device,
    width: u32,
    height: u32,
    format: u32,
    flags: u32,
) -> *mut Bo {
    // SAFETY: device is borrowed through allocation.
    let Some(dev) = (unsafe { device.as_ref() }) else {
        return reject(null_mut(), libc::EINVAL);
    };
    let Some(layout) = Layout::linear(width, height, format, flags, dev.display()) else {
        return reject(null_mut(), libc::EINVAL);
    };
    // SAFETY: checked device and nonempty layout.
    unsafe { allocate_bo(device, layout, None) }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn gbm_bo_create_with_modifiers(
    device: *mut Device,
    width: u32,
    height: u32,
    format: u32,
    modifiers: *const u64,
    count: u32,
) -> *mut Bo {
    // SAFETY: legacy modifiers API implies scanout. Same borrowed array.
    unsafe {
        gbm_bo_create_with_modifiers2(
            device,
            width,
            height,
            format,
            modifiers,
            count,
            layout::SCANOUT,
        )
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn gbm_bo_create_with_modifiers2(
    device: *mut Device,
    width: u32,
    height: u32,
    format: u32,
    modifiers: *const u64,
    count: u32,
    flags: u32,
) -> *mut Bo {
    // SAFETY: GBM callers pass a live array for count values, or null and zero.
    if !unsafe { layout::accepts_linear(modifiers, count, flags) } {
        return reject(null_mut(), libc::EINVAL);
    }
    // SAFETY: forward the caller's borrowed device.
    unsafe { gbm_bo_create(device, width, height, format, flags) }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn gbm_bo_import(
    device: *mut Device,
    kind: u32,
    data: *mut c_void,
    flags: u32,
) -> *mut Bo {
    // SAFETY: the device and matching C import record are borrowed.
    let Some(dev) = (unsafe { device.as_ref() }) else {
        return reject(null_mut(), libc::EINVAL);
    };
    if kind == 0x5502 {
        // GBM_BO_IMPORT_EGL_IMAGE
        // SAFETY: the image key itself is opaque. Core validates it before
        // describing it. A successful export creates a new owned PRIME fd.
        let api = unsafe { &*(dev.core.interop)() };
        let mut desc = abi::interop::ImageDesc::default();
        if !unsafe { (api.describe_image)(data, &mut desc) }
            || desc.count != 1
            || desc.planes[0].modifier != 0
        {
            return reject(null_mut(), libc::EINVAL);
        }
        let Some(layout) =
            Layout::linear(desc.width, desc.height, desc.format, flags, dev.display())
                .and_then(|l| l.with_pitch(desc.planes[0].stride, desc.planes[0].offset))
        else {
            return reject(null_mut(), libc::EINVAL);
        };
        let raw = (api.export_image)(data, 0);
        if raw < 0 {
            return reject(null_mut(), libc::EIO);
        }
        let fd = unsafe { OwnedFd::from_raw_fd(raw) };
        // SAFETY: retain the exported fd through the independent BO import.
        return unsafe { allocate_bo(device, layout, Some(fd.as_raw_fd())) };
    }
    let Some((layout, fd)) = (unsafe { Layout::imported(kind, data, flags, dev.display()) }) else {
        return reject(null_mut(), libc::EINVAL);
    };
    // SAFETY: checked device, layout and nonnegative fd.
    unsafe { allocate_bo(device, layout, Some(fd)) }
}

macro_rules! getter {
    ($name:ident, $field:ident) => {
        #[unsafe(no_mangle)]
        unsafe extern "C" fn $name(bo: *mut Bo) -> u32 {
            // SAFETY: read-only query on a borrowed BO.
            unsafe { bo.as_ref() }.map_or(0, |b| b.layout.$field)
        }
    };
}

getter!(gbm_bo_get_width, width);
getter!(gbm_bo_get_height, height);
getter!(gbm_bo_get_stride, stride);
getter!(gbm_bo_get_format, format);

#[unsafe(no_mangle)]
unsafe extern "C" fn gbm_bo_get_bpp(bo: *mut Bo) -> u32 {
    // SAFETY: read-only query on a borrowed BO.
    unsafe { bo.as_ref() }.map_or(0, |b| b.layout.cpp * 8)
}

#[unsafe(no_mangle)]
unsafe extern "C" fn gbm_bo_get_device(bo: *mut Bo) -> *mut Device {
    // SAFETY: GBM device outlives all associated BOs.
    unsafe { bo.as_ref() }.map_or(null_mut(), |b| b.device)
}

#[unsafe(no_mangle)]
unsafe extern "C" fn gbm_bo_get_stride_for_plane(bo: *mut Bo, plane: i32) -> u32 {
    if plane != 0 {
        return reject(0, libc::EINVAL);
    }
    // SAFETY: same borrowed BO.
    unsafe { gbm_bo_get_stride(bo) }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn gbm_bo_get_offset(bo: *mut Bo, plane: i32) -> u32 {
    if plane != 0 {
        return reject(0, libc::EINVAL);
    }
    // SAFETY: read-only query on a borrowed BO.
    unsafe { bo.as_ref() }.map_or(0, |b| b.layout.offset)
}

#[unsafe(no_mangle)]
extern "C" fn gbm_bo_get_modifier(bo: *mut Bo) -> u64 {
    if bo.is_null() {
        return reject(0x00ff_ffff_ffff_ffff, libc::EINVAL);
    }
    0
}

#[unsafe(no_mangle)]
extern "C" fn gbm_bo_get_plane_count(bo: *mut Bo) -> i32 {
    i32::from(!bo.is_null())
}

#[unsafe(no_mangle)]
unsafe extern "C" fn gbm_bo_get_handle(bo: *mut Bo) -> BoHandle {
    // SAFETY: same borrowed BO.
    unsafe { gbm_bo_get_handle_for_plane(bo, 0) }
}

fn visible_handle(render: u32, display: Option<u32>) -> u32 {
    // A GEM name is meaningful only on its originating DRM file. A
    // rejected render image must not escape via its other GEM name.
    if render == 0 {
        return reject(0, libc::EIO);
    }
    display.unwrap_or(render)
}

#[unsafe(no_mangle)]
unsafe extern "C" fn gbm_bo_get_handle_for_plane(bo: *mut Bo, plane: i32) -> BoHandle {
    // SAFETY: query the live core storage borrowed from this BO.
    let handle = unsafe { bo.as_ref() }.filter(|_| plane == 0).map_or_else(
        || reject(0, libc::EINVAL),
        |b| {
            visible_handle(
                unsafe { (b.core.handle)(b.storage) },
                b.scanout.as_ref().map(|s| s.handle),
            )
        },
    );
    BoHandle { u64: handle.into() }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn gbm_bo_get_fd(bo: *mut Bo) -> i32 {
    // SAFETY: same borrowed BO.
    unsafe { gbm_bo_get_fd_for_plane(bo, 0) }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn gbm_bo_get_fd_for_plane(bo: *mut Bo, plane: i32) -> i32 {
    // SAFETY: core transfers ownership of a new fd to the C caller.
    unsafe { bo.as_ref() }.filter(|_| plane == 0).map_or_else(
        || reject(-1, libc::EINVAL),
        |b| {
            // allocate_bo imports the display's exact dma-buf fd into
            // the core. Use its guarded duplicate for either allocation
            // path, so a failed writer cannot be bypassed via KMS.
            let fd = unsafe { (b.core.export)(b.storage) };
            if fd < 0 {
                return reject(-1, libc::EIO);
            }
            let mut tag = b.export_tag.lock().unwrap_or_else(|e| e.into_inner());
            if tag.is_none() {
                let mut desc = abi::interop::ImageDesc {
                    width: b.layout.width,
                    height: b.layout.height,
                    format: b.layout.format,
                    count: 1,
                    ..Default::default()
                };
                desc.planes[0] = abi::interop::Plane {
                    offset: b.layout.offset,
                    stride: b.layout.stride,
                    modifier: 0,
                    ..Default::default()
                };
                // SAFETY: tag_linear takes a separate file reference, and
                // never retains the borrow of this temporary descriptor.
                let key = unsafe { ((*(b.core.interop)()).tag_linear)(fd, &desc) };
                if !key.is_null() {
                    *tag = Some(key as usize)
                }
            }
            fd
        },
    )
}

#[unsafe(no_mangle)]
unsafe extern "C" fn gbm_bo_set_user_data(
    bo: *mut Bo,
    data: *mut c_void,
    destroy: Option<Destructor>,
) {
    // SAFETY: the caller owns this data until destruction or replacement.
    if let Some(b) = unsafe { bo.as_ref() } {
        *b.user.lock().unwrap_or_else(|e| e.into_inner()) = User { data, destroy };
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn gbm_bo_get_user_data(bo: *mut Bo) -> *mut c_void {
    // SAFETY: user data is borrowed without taking ownership.
    unsafe { bo.as_ref() }.map_or(null_mut(), |b| {
        b.user.lock().unwrap_or_else(|e| e.into_inner()).data
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn gbm_bo_destroy(bo: *mut Bo) {
    // SAFETY: callers transfer the last owning pointer. Run the callback
    // without locks while its BO, device and user data are still queryable.
    let Some(b) = (unsafe { bo.as_ref() }) else {
        return;
    };
    let (destroy, data) = {
        let mut user = b.user.lock().unwrap_or_else(|e| e.into_inner());
        (user.destroy.take(), user.data)
    };
    if let Some(destroy) = destroy {
        unsafe { destroy(bo, data) }
    }
    unsafe { abi::release(bo) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use layout::*;

    #[test]
    fn gbm_abi_and_aliases() {
        let legacy = abi::Header::new(abi::LINEAR | abi::PRIME | abi::SURFACES);
        assert!(!legacy.supports(abi::MAJOR, abi::MINOR, abi::API_BYTES, REQUIRED));
        let small = abi::Header {
            bytes: 72,
            ..abi::Header::new(REQUIRED)
        };
        assert!(!small.supports(abi::MAJOR, abi::MINOR, abi::API_BYTES, REQUIRED));
        // SAFETY: exercise raw invalid fd rejection, no actual device opened.
        assert!(unsafe { gbm_create_device(i32::MAX) }.is_null());
        assert_eq!(size_of::<BoHandle>(), 8);
        assert_eq!(size_of::<Import>(), 20);
        assert_eq!(size_of::<ImportModifier>(), 72);
        assert_eq!(std::mem::offset_of!(ImportModifier, modifier), 64);
        let mut name = [0u8; 5];
        for (f, expected) in [(0, b"XR24\0"), (1, b"AR24\0")] {
            // SAFETY: valid five-byte output.
            unsafe {
                gbm_format_get_name(f, name.as_mut_ptr().cast());
            }
            assert_eq!(&name, expected);
        }
        assert!(!supported(0, 1 << 5, false));
        assert!(!supported(0, SCANOUT, false));
        assert!(!supported(u32::from_le_bytes(*b"NV12"), RENDERING, true));
        assert!(supported(1, SCANOUT | RENDERING, true));
    }

    #[test]
    fn rejects_truncated_or_unknown_imports() {
        let data = ImportModifier {
            width: 17,
            height: 4,
            format: 0,
            num_fds: 1,
            fds: [7; 4],
            strides: [128; 4],
            offsets: [64; 4],
            modifier: 0,
        };
        // SAFETY: import validation reads the record and never opens this fd.
        let parse = |d: &ImportModifier| unsafe {
            Layout::imported(FD_MODIFIER, std::ptr::from_ref(d).cast(), RENDERING, false)
        };
        let (l, fd) = parse(&data).unwrap();
        assert_eq!((l.bytes, l.offset, l.stride, fd), (512, 64, 128, 7));
        for invalid in [
            ImportModifier { num_fds: 2, ..data },
            ImportModifier {
                modifier: u64::MAX,
                ..data
            },
            ImportModifier {
                fds: [-1; 4],
                ..data
            },
            ImportModifier {
                offsets: [-1; 4],
                ..data
            },
            ImportModifier {
                strides: [64; 4],
                ..data
            },
            ImportModifier {
                height: u32::MAX,
                ..data
            },
            ImportModifier { width: 0, ..data },
        ] {
            assert!(parse(&invalid).is_none());
        }
    }

    #[test]
    fn scanout_retains_display_namespace_only_for_live_images() {
        assert_eq!(visible_handle(7, Some(42)), 42);
        assert_eq!(visible_handle(7, None), 7);
        assert_eq!(visible_handle(0, Some(42)), 0);
        assert_eq!(visible_handle(0, None), 0);
    }

    #[test]
    fn callback_observes_live_userdata_and_bo() {
        // SAFETY: statically owned ABI table. Null BO storage is valid to destroy.
        let core = unsafe { abi::resolve(g31_core::g31_get_api_v1, abi::LINEAR) }.unwrap();
        let bo = abi::allocate(Bo {
            export_tag: Mutex::default(),
            device: null_mut(),
            core,
            storage: null_mut(),
            scanout: None,
            layout: Layout::linear(7, 3, 1, 0, false).unwrap(),
            user: Mutex::new(User {
                data: null_mut(),
                destroy: None,
            }),
        });
        let mut result = 0u32;
        let mut original = 0u32;
        unsafe extern "C" fn callback(bo: *mut Bo, data: Handle) {
            // SAFETY: test owns this output word through the callback.
            unsafe {
                if gbm_bo_get_user_data(bo) == data {
                    data.cast::<u32>().write(gbm_bo_get_width(bo))
                }
            }
        }
        // SAFETY: locally owned BO and two valid u32 words.
        unsafe {
            gbm_bo_set_user_data(bo, std::ptr::from_mut(&mut original).cast(), Some(callback));
            gbm_bo_set_user_data(bo, std::ptr::from_mut(&mut result).cast(), Some(callback));
            assert_eq!(gbm_bo_get_fd_for_plane(bo, 1), -1);
            assert_eq!(gbm_bo_get_handle_for_plane(bo, -1).u64, 0);
            gbm_bo_destroy(bo);
        }
        assert_eq!((original, result), (0, 7));
    }
}
