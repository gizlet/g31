//! An immutable SPIR-V executable lives in the core. Vulkan only carries an
//! opaque token and copies the reflected layout at pipeline creation time.
use g31_abi::{Compute, Handle, allocate, release};
use g31_compiler::spirv::{Module, compile_spirv};
use g31_linux::{Buffer, Device};
use std::{
    ffi::{CStr, c_char},
    ptr::null_mut,
};

static TABLE: Compute = Compute {
    compile,
    reflect,
    destroy,
    submit,
    map,
    unmap,
    gpu_id,
};
pub extern "C" fn table() -> *const Compute {
    &TABLE
}
unsafe extern "C" fn compile(
    code: *const u32,
    words: usize,
    name: *const c_char,
    entries: *const u32,
    count: usize,
) -> Handle {
    if code.is_null()
        || !(5..=32768).contains(&words)
        || name.is_null()
        || count > 62
        || (count != 0 && entries.is_null())
    {
        return null_mut();
    }
    // SAFETY: call-site owns the NUL-terminated entry and the bounded bytecode
    // for this call. No pointer provided by the caller survives compilation.
    let Ok(entry) = (unsafe { CStr::from_ptr(name) }).to_str() else {
        return null_mut();
    };
    let bytes = unsafe { std::slice::from_raw_parts(code.cast::<u8>(), words * 4) };
    let mut specs = [(0, 0); 62];
    for (i, v) in specs[..count].iter_mut().enumerate() {
        // SAFETY: each packed specialization pair occupies two u32 words.
        unsafe {
            *v = (
                entries.add(2 * i).read_unaligned(),
                entries.add(2 * i + 1).read_unaligned(),
            )
        }
    }
    match compile_spirv(bytes, entry, &specs[..count]) {
        Ok(module) => allocate(module).cast(),
        Err(_) => null_mut(),
    }
}
unsafe extern "C" fn reflect(
    kernel: Handle,
    set: *mut u32,
    binding: *mut u32,
    bytes: *mut u32,
) -> bool {
    if set.is_null() || binding.is_null() || bytes.is_null() {
        return false;
    }
    // SAFETY: the owner borrows the kernel token and provides three scalar outputs.
    let Some(module) = (unsafe { kernel.cast::<Module>().as_ref() }) else {
        return false;
    };
    unsafe {
        set.write(module.set);
        binding.write(module.binding);
        bytes.write(module.push_bytes)
    }
    true
}
unsafe extern "C" fn destroy(kernel: Handle) {
    // SAFETY: final external ownership of this compile result is transferred back.
    unsafe { release(kernel.cast::<Module>()) }
}
fn constants(module: &Module, block: &[u8]) -> Option<([u32; 62], usize)> {
    let words = usize::from(module.kernel.stats().input_words);
    if block.len() != module.push_bytes as usize
        || !block.len().is_multiple_of(4)
        || words > 62
        || words > block.len() / 4
    {
        return None;
    }
    let mut data = [0; 62];
    for (dest, word) in data[..words].iter_mut().zip(block.as_chunks::<4>().0) {
        *dest = u32::from_le_bytes(*word);
    }
    Some((data, words))
}
unsafe extern "C" fn submit(
    device: Handle,
    kernel: Handle,
    data: *const u8,
    len: usize,
    bo: Handle,
    offset: u64,
) -> Handle {
    // SAFETY: caller retains all three typed core tokens through the submit.
    let (Some(device), Some(kernel), Some(dst)) = (
        unsafe { device.cast::<Device>().as_ref() },
        unsafe { kernel.cast::<Module>().as_ref() },
        unsafe { bo.cast::<Buffer>().as_ref() },
    ) else {
        return null_mut();
    };
    if len != kernel.push_bytes as usize || (len > 0 && data.is_null()) {
        return null_mut();
    }
    // SAFETY: the caller supplies exactly the reflected push range.
    let bytes = if len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(data, len) }
    };
    let Some((values, words)) = constants(kernel, bytes) else {
        return null_mut();
    };
    crate::fence::issue(|| {
        device.dispatch_scalar_at(&kernel.kernel, &values[..words], dst, offset, &[])
    })
}
unsafe extern "C" fn map(bo: Handle, offset: u64, len: usize) -> *mut u8 {
    // SAFETY: caller retains the BO for the entire mapping and synchronizes accesses.
    let Some(bo) = (unsafe { bo.cast::<Buffer>().as_ref() }) else {
        return null_mut();
    };
    unsafe { bo.map_client(offset, len) }.unwrap_or(null_mut())
}
unsafe extern "C" fn unmap(bo: Handle) {
    // SAFETY: mapping owner has finished all host access before this call.
    if let Some(bo) = unsafe { bo.cast::<Buffer>().as_ref() } {
        unsafe { bo.unmap_client() }
    }
}
unsafe extern "C" fn gpu_id(device: Handle) -> u32 {
    // SAFETY: only live, positively identified render devices can be queried.
    unsafe { device.cast::<Device>().as_ref() }.map_or(0, |d| d.info().gpu_id)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn spirv_and_specializations_are_copied_and_reflected() {
        let mut source = include_bytes!("../../compiler/tests/shaders/mad.spv").to_vec();
        // SAFETY: call with the exact sizes of our test-owned byte arrays.
        unsafe {
            let specs = [3, 13];
            let handle = compile(
                source.as_ptr().cast(),
                source.len() / 4,
                c"main".as_ptr(),
                specs.as_ptr(),
                1,
            );
            assert!(!handle.is_null());
            assert!(
                compile(
                    source.as_ptr().cast(),
                    source.len() / 4,
                    c"missing".as_ptr(),
                    specs.as_ptr(),
                    1
                )
                .is_null()
            );
            let invalid = [3, 7, 3, 13];
            assert!(
                compile(
                    source.as_ptr().cast(),
                    source.len() / 4,
                    c"main".as_ptr(),
                    invalid.as_ptr(),
                    2
                )
                .is_null()
            );
            source.fill(0);
            let (mut set, mut binding, mut len) = (99, 99, 99);
            assert!(reflect(handle, &mut set, &mut binding, &mut len));
            assert_eq!((set, binding, len), (0, 0, 12));
            let module = &*handle.cast::<Module>();
            let (push, n) = constants(module, &[1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0]).unwrap();
            assert_eq!(&push[..n], &[1, 2, 3]);
            assert!(constants(module, &[0; 11]).is_none());
            assert!(constants(module, &[0; 16]).is_none());
            assert!(submit(null_mut(), handle, null_mut(), 0, null_mut(), 0).is_null());
            destroy(handle);
        }
    }
}
