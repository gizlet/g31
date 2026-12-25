//! Opaque checked vector tokens. SPIR-V owns the local shape and the set
//! of live descriptors. Group counts and physical views belong to a replay.
use super::{Buffer, Handle, allocate, c_char, null_mut, release, robust};
use g31_abi::{VECTOR_IMAGE, VECTOR_UNIFORM, VectorDispatch, VectorInfo};
use g31_compiler::spirv::vector;
use g31_linux::{ImageStoreGrid, ImageStoreSource, VectorKernel};

pub(super) unsafe extern "C" fn limit(device: Handle) -> u32 {
    let d = device.cast::<super::Device>();
    if d.is_null() || !d.is_aligned() {
        return 0;
    }
    // SAFETY: a live render device is retained through this query.
    unsafe { (&*d).vector_limit() }
}

pub(super) unsafe extern "C" fn compile(
    code: *const u32,
    words: usize,
    entry: *const c_char,
    specs: *const u32,
    count: usize,
    out: *mut VectorInfo,
) -> Handle {
    if out.is_null() || !out.is_aligned() {
        return null_mut();
    }
    // SAFETY: the caller lends the complete inputs and an aligned writable
    // reflection record. A rejected module cannot leave stale bindings.
    unsafe { out.write(VectorInfo::default()) };
    let Some(m) =
        (unsafe { super::compile_inputs(code, words, entry, specs, count, vector::compile) })
    else {
        return null_mut();
    };
    let info = VectorInfo {
        storage: m.storage,
        uniform: m.uniform.unwrap_or_default(),
        image: m.image.unwrap_or_default(),
        local: m.kernel.local(),
        shared_bytes: m.kernel.shared_vectors() * 16,
        flags: if m.uniform.is_some() {
            VECTOR_UNIFORM
        } else {
            0
        } | if m.image.is_some() { VECTOR_IMAGE } else { 0 },
    };
    let token = allocate(VectorKernel::from(m.kernel));
    if !token.is_null() {
        unsafe { out.write(info) };
    }
    token.cast()
}
pub(super) unsafe extern "C" fn storage_bytes(token: Handle, x: u32, y: u32) -> u64 {
    if token.is_null() || !token.cast::<VectorKernel>().is_aligned() {
        return 0;
    }
    // SAFETY: the caller retains the immutable vector token through this query.
    let kernel = unsafe { &*token.cast::<VectorKernel>() };
    ImageStoreGrid::new([x, y], kernel.local())
        .and_then(|grid| kernel.storage_bytes(grid))
        .unwrap_or(0)
}
pub(super) unsafe extern "C" fn submit(
    device: Handle,
    token: Handle,
    args: *const VectorDispatch,
) -> Handle {
    if args.is_null() || !args.is_aligned() {
        return null_mut();
    }
    // SAFETY: the fully initialized record and its live storage handles
    // are borrowed through this call. The GPU takes its own references.
    let a = unsafe { &*args };
    let Some((d, k, b)) = (unsafe { robust::handles::<VectorKernel>(device, token, a.storage) })
    else {
        return null_mut();
    };
    let Ok(grid) = ImageStoreGrid::new(a.groups, k.local()) else {
        return null_mut();
    };
    if a.word_count as usize != k.input_words()
        || a.word_count > 4
        || !robust::span(a.offset, a.range, b.size())
    {
        return null_mut();
    }
    let image = if k.writes_image() {
        if a.image.is_null() || !a.image.cast::<Buffer>().is_aligned() {
            return null_mut();
        }
        // SAFETY: the optional image is another live core buffer handle.
        Some(ImageStoreSource {
            buffer: unsafe { &*a.image.cast::<Buffer>() },
            offset: a.image_offset,
            size: a.size,
            stride: a.stride,
        })
    } else {
        if !a.image.is_null() || a.image_offset != 0 || a.size != [0; 2] || a.stride != 0 {
            return null_mut();
        }
        None
    };
    crate::fence::issue(|| {
        d.dispatch_vector(
            k,
            grid,
            &a.words[..k.input_words()],
            (b, a.offset, a.range),
            image,
            &[],
        )
    })
}
pub(super) unsafe extern "C" fn destroy(token: Handle) {
    // SAFETY: null or the caller's last reference to this exact token type.
    unsafe { release(token.cast::<VectorKernel>()) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr::{self, null};
    #[test]
    fn vector_tail_preserves_the_old_prefix_and_owns_reflected_storage_proofs() {
        // SAFETY: the immutable provider and all input arrays outlive each
        // call. A successful token receives exactly one destroy call.
        unsafe {
            let api = g31_abi::resolve(crate::g31_get_api_v1, g31_abi::VECTOR_FEATURES).unwrap();
            let table = api.compute_vector().unwrap();
            assert!(ptr::eq(&table.base, api.compute_scatter().unwrap()));
            let mut old = ptr::read(api);
            old.header.features &= !g31_abi::COMPUTE_VECTOR;
            assert!(old.compute_vector().is_none() && old.compute_scatter().is_some());
            let rows: &[u8] = include_bytes!("../../../compiler/tests/shaders/vector/rows.spv");
            let img: &[u8] = include_bytes!("../../../compiler/tests/shaders/vector/exchange.spv");
            for (bytes, flag) in [(rows, VECTOR_UNIFORM), (img, VECTOR_IMAGE)] {
                let mut info = VectorInfo::default();
                let token = (table.compile_vector)(
                    bytes.as_ptr().cast(),
                    bytes.len() / 4,
                    c"main".as_ptr(),
                    null(),
                    0,
                    &mut info,
                );
                assert!(!token.is_null());
                assert_eq!(
                    (info.storage, info.local, info.flags),
                    ([0, 3], [4, 2], flag)
                );
                assert_eq!((table.vector_storage_bytes)(token, 3, 3), 1152);
                assert_eq!((table.vector_storage_bytes)(token, 3, 0), 0);
                assert_eq!((table.vector_storage_bytes)(token, 65536, 1), 0);
                assert!(
                    (table.submit_vector)(null_mut(), token, &VectorDispatch::default()).is_null()
                );
                (table.destroy_vector)(token);
                assert!((table.compile_vector)(null(), 0, null(), null(), 0, &mut info).is_null());
                assert_eq!(info, VectorInfo::default());
            }
            (table.destroy_vector)(null_mut());
        }
    }
}
