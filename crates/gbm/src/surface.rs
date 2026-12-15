//! GBM native window management. EGL publishes completed images through
//! core. Only the GBM caller owns page flips and releases held buffers.
use super::{Bo, Device, abi, gbm_bo_create, gbm_bo_destroy, layout, reject};
use abi::surface::{SLOTS, Slot, SurfaceInfo, SurfaceRegistry};
use std::{ptr::null_mut, sync::Mutex};

struct Surface {
    registry: &'static SurfaceRegistry,
    generation: u64,
    buffers: [*mut Bo; SLOTS],
    held: Mutex<Locks>,
}

#[derive(Default)]
struct Locks {
    front: [bool; SLOTS],
    destroyed: bool,
}

impl Drop for Surface {
    fn drop(&mut self) {
        for bo in self.buffers {
            // SAFETY: Surface owns all its BOs, including partially built
            // arrays with nulls. No held front buffer remains at this point.
            unsafe { gbm_bo_destroy(bo) }
        }
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn gbm_surface_create(
    dev: *mut Device,
    width: u32,
    height: u32,
    format: u32,
    flags: u32,
) -> *mut Surface {
    // SAFETY: device is borrowed and must outlive this native window.
    let Some(d) = (unsafe { dev.as_ref() }) else {
        return reject(null_mut(), libc::EINVAL);
    };
    if !d
        .core
        .header
        .supports(abi::MAJOR, abi::MINOR, abi::API_BYTES, super::REQUIRED)
        || !layout::supported(format, flags | layout::RENDERING, d.display())
    {
        return reject(null_mut(), libc::ENOTSUP);
    }
    // SAFETY: the resident core owns a static table for this negotiated ABI.
    let Some(registry) = (unsafe { (d.core.surfaces)().as_ref() }) else {
        return reject(null_mut(), libc::ENOSYS);
    };
    let mut surface = Surface {
        registry,
        generation: 0,
        buffers: [null_mut(); SLOTS],
        held: Mutex::new(Locks::default()),
    };
    let mut slots = [Slot::default(); SLOTS];
    for (slot, bo) in slots.iter_mut().zip(&mut surface.buffers) {
        // SAFETY: checked GBM device. Register only complete, distinct images.
        *bo = unsafe { gbm_bo_create(dev, width, height, format, flags | layout::RENDERING) };
        let Some(b) = (unsafe { bo.as_ref() }) else {
            return null_mut();
        };
        *slot = Slot {
            bo: bo.cast(),
            storage: b.storage,
            stride: b.layout.stride,
            offset: b.layout.offset,
        };
    }
    let key = abi::allocate(surface);
    if key.is_null() {
        return reject(null_mut(), libc::ENOMEM);
    }
    let info = SurfaceInfo {
        generation: 0,
        device: dev.cast(),
        width,
        height,
        format: layout::canonical(format),
        // The legacy modifiers entry point implies scanout. All native
        // window slots were explicitly created renderable above.
        flags: flags | layout::RENDERING,
    };
    // SAFETY: all three BOs are live for registration. The core clones its
    // own resource pins and uses the opaque key only for equality checks.
    let generation = unsafe { (registry.register)(key.cast(), d.render, &info, slots.as_ptr()) };
    if generation == 0 {
        // SAFETY: unpublished window, no registration or external users.
        unsafe { abi::release(key) }
        return reject(null_mut(), libc::EINVAL);
    }
    // SAFETY: unique ownership before returning the new surface.
    unsafe {
        (*key).generation = generation;
    }
    key
}

#[unsafe(no_mangle)]
unsafe extern "C" fn gbm_surface_create_with_modifiers(
    dev: *mut Device,
    width: u32,
    height: u32,
    format: u32,
    modifiers: *const u64,
    count: u32,
) -> *mut Surface {
    // SAFETY: legacy API implies scanout. Same borrowed modifier array.
    unsafe {
        gbm_surface_create_with_modifiers2(
            dev,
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
unsafe extern "C" fn gbm_surface_create_with_modifiers2(
    dev: *mut Device,
    width: u32,
    height: u32,
    format: u32,
    modifiers: *const u64,
    count: u32,
    flags: u32,
) -> *mut Surface {
    // SAFETY: modifiers are borrowed for count entries, or null and zero.
    if !unsafe { layout::accepts_linear(modifiers, count, flags) } {
        return reject(null_mut(), libc::EINVAL);
    }
    unsafe { gbm_surface_create(dev, width, height, format, flags) }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn gbm_surface_lock_front_buffer(surface: *mut Surface) -> *mut Bo {
    // SAFETY: caller keeps the window alive through this lock operation.
    let Some(s) = (unsafe { surface.as_ref() }) else {
        return reject(null_mut(), libc::EINVAL);
    };
    let mut held = s.held.lock().unwrap_or_else(|e| e.into_inner());
    if held.destroyed {
        return reject(null_mut(), libc::EINVAL);
    }
    let bo = (s.registry.lock_front)(surface.cast(), s.generation).cast();
    let Some(i) = s.buffers.iter().position(|&p| p == bo) else {
        return reject(null_mut(), libc::EAGAIN);
    };
    held.front[i] = true;
    bo
}

#[unsafe(no_mangle)]
unsafe extern "C" fn gbm_surface_has_free_buffers(surface: *mut Surface) -> i32 {
    // SAFETY: caller keeps the window alive through the query.
    let Some(s) = (unsafe { surface.as_ref() }) else {
        return 0;
    };
    i32::from((s.registry.has_free)(surface.cast(), s.generation))
}

#[unsafe(no_mangle)]
unsafe extern "C" fn gbm_surface_release_buffer(surface: *mut Surface, bo: *mut Bo) {
    // SAFETY: held fronts retain the surface until the last release.
    let Some(s) = (unsafe { surface.as_ref() }) else {
        return;
    };
    let mut held = s.held.lock().unwrap_or_else(|e| e.into_inner());
    let Some(i) = s.buffers.iter().position(|&p| p == bo) else {
        return reject((), libc::EINVAL);
    };
    if !held.front[i] {
        return reject((), libc::EINVAL);
    }
    if !held.destroyed && !(s.registry.release)(surface.cast(), s.generation, bo.cast()) {
        return reject((), libc::EINVAL);
    }
    held.front[i] = false;
    if held.destroyed && !held.front.contains(&true) {
        drop(held);
        // SAFETY: the owner already requested destruction, final pin returned.
        unsafe { abi::release(surface) }
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn gbm_surface_destroy(surface: *mut Surface) {
    // SAFETY: sole owner stops new calls. Outstanding held buffers may
    // still be returned, keeping BO user callbacks usable until release.
    let Some(s) = (unsafe { surface.as_ref() }) else {
        return;
    };
    let mut held = s.held.lock().unwrap_or_else(|e| e.into_inner());
    held.destroyed = true;
    (s.registry.unregister)(surface.cast(), s.generation);
    if !held.front.contains(&true) {
        drop(held);
        // SAFETY: no external user of any GBM BO remains. Acquired EGL
        // frames have independent core pins until their tickets finish.
        unsafe { abi::release(surface) }
    }
}
