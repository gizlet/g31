//! Single owner of DRM objects. All pointers crossing this boundary are opaque.
//! Callers must keep a handle alive until the last invocation using it returns.
mod afbc;
mod compress;
mod compute;
mod fence;
pub mod gl;
mod graphics;
pub mod interop;
mod preload;
pub mod surface;
use g31_abi::{Api, Handle, Header, LINEAR, PRIME, allocate, release};
use g31_linux::{Buffer, Device, MemoryKind};
use std::{
    os::fd::{AsFd, FromRawFd, IntoRawFd, OwnedFd},
    ptr::{null, null_mut},
};

static TABLE: Api = Api {
    header: Header::new(
        LINEAR
            | PRIME
            | g31_abi::CLEAR_RGBA8
            | g31_abi::SURFACES
            | g31_abi::ASYNC_CLEAR
            | g31_abi::DEVICE_PINS
            | g31_abi::SHADER_OBJECTS
            | g31_abi::CONDITIONAL_BIND
            | g31_abi::LINEAR_DRAWS
            | g31_abi::INTEROP
            | g31_abi::RASTER
            | g31_abi::COMPUTE
            | g31_abi::COMPUTE_1D
            | g31_abi::COMPUTE_UNIFORMS
            | g31_abi::COMPUTE_ADDRESS
            | g31_abi::COMPUTE_VISIBILITY
            | g31_abi::COMPUTE_SUBGROUP
            | g31_abi::COMPUTE_BALLOT
            | g31_abi::COMPUTE_LAYOUT
            | g31_abi::COMPUTE_DOT
            | g31_abi::COMPUTE_ROBUST
            | g31_abi::COMPUTE_WORKGROUP
            | g31_abi::COMPUTE_TIMESTAMP
            | g31_abi::COMPUTE_INDIRECT
            | g31_abi::COMPUTE_ATOMIC
            | g31_abi::COMPUTE_SCATTER
            | g31_abi::COMPUTE_VECTOR
            | g31_abi::FRAMEBUFFER
            | g31_abi::SURFACE_DEPTH
            | g31_abi::LEGACY_STATE
            | g31_abi::GL_COMPUTE
            | g31_abi::GL_PIXEL_TRANSFER
            | g31_abi::GL_FRAME_BLIT
            | g31_abi::GL_COPY_TEX
            | g31_abi::GL_COPY_LIST
            | g31_abi::GL_FRAME_HANDOFF
            | g31_abi::GL_OCCLUSION
            | g31_abi::BUFFER_TRANSFER
            | g31_abi::GRAPHICS_VK_FEATURES
            | g31_abi::GRAPHICS_VK_MSAA
            | g31_abi::GRAPHICS_VK_TILE_RESOLVE
            | g31_abi::GRAPHICS_VK_VOLUME
            | g31_abi::GRAPHICS_VK_INPUT
            | g31_abi::GRAPHICS_VK_DEPTH_ONLY
            | g31_abi::GRAPHICS_VK_D16
            | g31_abi::GRAPHICS_VK_DEPTH_CLEAR
            | g31_abi::GRAPHICS_VK_MARK
            | g31_abi::GRAPHICS_VK_COUNT
            | g31_abi::GRAPHICS_VK_CLEAR_WORDS
            | g31_abi::GRAPHICS_VK_KERNELS
            | g31_abi::GRAPHICS_VK_STEPS,
    ),
    open,
    close,
    create,
    import,
    destroy,
    handle,
    export,
    transfer,
    clear,
    surfaces: surface::registry,
    clear_async: fence::clear_async,
    fence_status: fence::fence_status,
    fence_destroy: fence::fence_destroy,
    gl: gl::table,
    interop: interop::table,
    compute: compute::table,
    transfer_buffer,
    graphics: graphics::table,
};

#[unsafe(no_mangle)]
pub extern "C" fn g31_get_api_v1(
    major: u16,
    minor: u16,
    bytes: u32,
    features: u64,
) -> *const Header {
    if TABLE.header.supports(major, minor, bytes, features) {
        &TABLE.header
    } else {
        null()
    }
}

fn duplicate(fd: i32) -> Option<OwnedFd> {
    // SAFETY: no Rust borrow of an unvalidated caller-supplied descriptor.
    let raw = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
    // SAFETY: a nonnegative return transfers a freshly allocated descriptor.
    (raw >= 0).then(|| unsafe { OwnedFd::from_raw_fd(raw) })
}

unsafe extern "C" fn open(fd: i32) -> Handle {
    let Some(file) = duplicate(fd) else {
        return null_mut();
    };
    let dev = Device::from_fd(file.as_fd());
    dev.map_or(null_mut(), |d| allocate(d).cast())
}

unsafe extern "C" fn close(dev: Handle) {
    // SAFETY: transfers the device returned by open. BOs retain their own references.
    unsafe { release(dev.cast::<Device>()) }
}

unsafe extern "C" fn create(dev: Handle, bytes: u32) -> Handle {
    // SAFETY: caller borrows a device from open for the duration of this operation.
    let Some(dev) = (unsafe { dev.cast::<Device>().as_ref() }) else {
        return null_mut();
    };
    dev.allocate(bytes, MemoryKind::Data)
        .map_or(null_mut(), |b| allocate(b).cast())
}

unsafe extern "C" fn import(dev: Handle, fd: i32, min_bytes: u64) -> Handle {
    if fd < 0 || min_bytes == 0 {
        return null_mut();
    }
    // SAFETY: live device and caller's dma-buf descriptor are borrowed for import only.
    let Some(dev) = (unsafe { dev.cast::<Device>().as_ref() }) else {
        return null_mut();
    };
    let Some(file) = duplicate(fd) else {
        return null_mut();
    };
    let Ok(bo) = dev.import(file.as_fd()) else {
        return null_mut();
    };
    if bo.size() < min_bytes {
        return null_mut();
    }
    allocate(bo).cast()
}

unsafe extern "C" fn destroy(bo: Handle) {
    // SAFETY: caller hands back one BO created or imported above.
    unsafe { release(bo.cast::<Buffer>()) }
}
unsafe extern "C" fn handle(bo: Handle) -> u32 {
    // SAFETY: a valid BO is borrowed for the lifetime of the query.
    unsafe { bo.cast::<Buffer>().as_ref() }
        .filter(|b| !b.image_failed())
        .map_or(0, Buffer::handle)
}
unsafe extern "C" fn export(bo: Handle) -> i32 {
    // SAFETY: a valid BO is borrowed and the exported fd is handed to the caller.
    unsafe { bo.cast::<Buffer>().as_ref() }
        .and_then(|b| b.export().ok())
        .map_or(-1, IntoRawFd::into_raw_fd)
}
unsafe extern "C" fn transfer(
    bo: Handle,
    offset: u64,
    data: *mut u8,
    len: usize,
    write: bool,
) -> i32 {
    // SAFETY: caller keeps the BO live for the operation and supplies non-aliasing host memory.
    let Some(b) = (unsafe { bo.cast::<Buffer>().as_ref() }) else {
        return -1;
    };
    if data.is_null()
        || len == 0
        || len > isize::MAX as usize
        || offset
            .checked_add(len as u64)
            .is_none_or(|end| end > b.size())
    {
        return -1;
    }
    let r = if write {
        // SAFETY: caller supplies len readable bytes.
        b.write(offset, unsafe { std::slice::from_raw_parts(data, len) })
    } else {
        // SAFETY: caller supplies len exclusively writable bytes.
        b.read(offset, unsafe { std::slice::from_raw_parts_mut(data, len) })
    };
    if r.is_ok() { 0 } else { -1 }
}

unsafe extern "C" fn transfer_buffer(
    device: Handle,
    src: Handle,
    src_offset: u64,
    dst: Handle,
    dst_offset: u64,
    bytes: u64,
    pattern: u32,
    data: *const u8,
) -> Handle {
    use g31_linux::BufferTransfer;
    // SAFETY: the queue borrows live opaque tokens through submission.
    let (Some(device), Some(dst)) = (unsafe { device.cast::<Device>().as_ref() }, unsafe {
        dst.cast::<Buffer>().as_ref()
    }) else {
        return null_mut();
    };
    if bytes == 0
        || dst_offset
            .checked_add(bytes)
            .is_none_or(|end| end > dst.size())
    {
        return null_mut();
    }
    let source = if !src.is_null() {
        if !data.is_null() || pattern != 0 {
            return null_mut();
        }
        // SAFETY: the same borrowing contract applies to a copy source.
        BufferTransfer::Copy {
            buffer: unsafe { &*src.cast::<Buffer>() },
            offset: src_offset,
        }
    } else if src_offset != 0 || !(dst_offset | bytes).is_multiple_of(4) {
        return null_mut();
    } else if data.is_null() {
        BufferTransfer::Fill(pattern)
    } else {
        if pattern != 0 || bytes > 65536 {
            return null_mut();
        }
        // SAFETY: caller supplies bytes readable through return. The GPU
        // receives a private staging BO instead of this client pointer.
        BufferTransfer::Update(unsafe { std::slice::from_raw_parts(data, bytes as usize) })
    };
    fence::issue(|| device.transfer_buffer(source, dst, dst_offset, bytes, &[]))
}

/// Synchronous clear used by ordered front ends. The all-zero status is
/// returned only after the fragment fence retires without upstream errors.
unsafe extern "C" fn clear(
    dev: Handle,
    bo: Handle,
    width: u32,
    height: u32,
    stride: u32,
    rgba: u32,
) -> i32 {
    // SAFETY: device and destination are borrowed from their owners for this call.
    let (Some(d), Some(b)) = (unsafe { dev.cast::<Device>().as_ref() }, unsafe {
        bo.cast::<Buffer>().as_ref()
    }) else {
        return -1;
    };
    if b.file_id() != d.id() || u64::from(stride) * u64::from(height) > b.size() {
        return -1;
    }
    let fence = match d.clear_rgba8(b, [width, height], stride, rgba.to_le_bytes(), &[]) {
        Ok(f) => f,
        Err(e) if !d.is_lost() => {
            return match e.kind() {
                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::ResourceBusy => g31_abi::BUSY,
                std::io::ErrorKind::OutOfMemory => g31_abi::NO_MEMORY,
                std::io::ErrorKind::InvalidInput => g31_abi::INVALID_LAYOUT,
                _ => -1,
            };
        }
        Err(_) => return -1,
    };
    if fence.wait(std::time::Duration::from_secs(5)).is_ok() {
        0
    } else {
        -1
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn transfer_tail_keeps_the_original_prefix_and_rejects_null_tokens() {
        let old = g31_get_api_v1(1, 0, 144, LINEAR | PRIME | g31_abi::COMPUTE);
        assert!(!old.is_null());
        // SAFETY: the static core provider covers its advertised size.
        let api = unsafe { g31_abi::resolve(g31_get_api_v1, g31_abi::BUFFER_TRANSFER) }.unwrap();
        assert!(std::ptr::eq(old, &api.header));
        assert_eq!(api.header.bytes, 160);
        // SAFETY: NULL opaque handles must be rejected before submission.
        let data = [0u8; 4];
        for update in [std::ptr::null(), data.as_ptr()] {
            assert!(
                unsafe {
                    (api.transfer_buffer)(null_mut(), null_mut(), 0, null_mut(), 0, 4, 0, update)
                }
                .is_null()
            );
        }
    }

    #[test]
    fn stable_address_and_failure_paths() {
        // SAFETY: statically owned table and documented error values.
        unsafe {
            let table = g31_abi::resolve(g31_get_api_v1, PRIME | LINEAR).unwrap();
            assert!(std::ptr::eq(table, &TABLE));
            assert!(g31_abi::resolve(g31_get_api_v1, u64::MAX).is_none());
            assert!((table.open)(-1).is_null());
            assert!((table.open)(i32::MAX).is_null());
            assert!((table.create)(null_mut(), 1).is_null());
            assert!((table.import)(null_mut(), -1, 0).is_null());
            assert_eq!((table.export)(null_mut()), -1);
            assert_eq!((table.transfer)(null_mut(), 0, null_mut(), 0, false), -1);
            (table.close)(null_mut());
            (table.destroy)(null_mut());
        }
    }
}
