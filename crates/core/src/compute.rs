//! An immutable SPIR-V executable lives in the core. Vulkan only carries an
//! opaque token and copies the reflected layout at pipeline creation time.
use g31_abi::{Compute, ComputeUniforms, Handle, UniformWord, Uniforms, allocate, release};
use g31_compiler::spirv::{Module, compile_spirv};
use g31_linux::{Buffer, Device};
use std::{
    ffi::{CStr, c_char},
    ptr::null_mut,
};

mod address;
#[cfg(test)]
mod arithmetic_tests;
mod atomic;
mod ballot;
mod dot;
mod indirect;
mod robust;
mod scatter;
mod subgroup;
mod timestamp;
mod vector;
mod visibility;
mod workgroup;

static TABLE: g31_abi::ComputeVector = g31_abi::ComputeVector {
    base: SCATTER,
    compile_vector: vector::compile,
    vector_storage_bytes: vector::storage_bytes,
    submit_vector: vector::submit,
    destroy_vector: vector::destroy,
    vector_limit: vector::limit,
};
const SCATTER: g31_abi::ComputeScatter = g31_abi::ComputeScatter {
    base: ATOMIC,
    compile_scatter: scatter::compile,
    submit_scatter: scatter::submit,
    destroy_scatter: scatter::destroy,
};
const ATOMIC: g31_abi::ComputeAtomic = g31_abi::ComputeAtomic {
    base: INDIRECT,
    compile_atomic: atomic::compile,
    submit_atomic: atomic::submit,
    submit_atomic_indirect: indirect::atomic,
    destroy_atomic: atomic::destroy,
};
const INDIRECT: g31_abi::ComputeIndirect = g31_abi::ComputeIndirect {
    base: TIMESTAMPS,
    standard: indirect::STANDARD,
    visibility: indirect::VISIBILITY,
    subgroup: indirect::SUBGROUP,
    ballot: indirect::BALLOT,
    dot: indirect::DOT,
    workgroup: indirect::workgroup,
    address: address::submit_indirect,
};
const TIMESTAMPS: g31_abi::ComputeTimestamp = g31_abi::ComputeTimestamp {
    timestamp_info: timestamp::info,
    write_timestamp: timestamp::write,
    read_timestamp: timestamp::read,
    destroy_timestamp: timestamp::destroy,
    base: g31_abi::ComputeWorkgroup {
        workgroup_limit: workgroup::limit,
        compile_workgroup: workgroup::compile,
        destroy_workgroup: workgroup::destroy,
        submit_workgroup: workgroup::submit,
        base: g31_abi::ComputeRobust {
            standard: robust::STANDARD,
            visibility: robust::VISIBILITY,
            subgroup: robust::SUBGROUP,
            ballot: robust::BALLOT,
            dot: robust::DOT,
            uniform_block,
            base: g31_abi::ComputeDot {
                compile_dot: dot::compile,
                destroy_dot: dot::destroy,
                submit_dot: dot::submit,
                base: g31_abi::ComputeLayout {
                    compile_layout,
                    base: g31_abi::ComputeBallot {
                        compile_ballot: ballot::compile,
                        destroy_ballot: ballot::destroy,
                        submit_ballot: ballot::submit,
                        base: g31_abi::ComputeSubgroup {
                            compile_subgroup: subgroup::compile,
                            destroy_subgroup: subgroup::destroy,
                            submit_subgroup: subgroup::submit,
                            base: g31_abi::ComputeVisibility {
                                compile_visibility: visibility::compile,
                                destroy_visibility: visibility::destroy,
                                submit_visibility: visibility::submit,
                                base: g31_abi::ComputeAddress {
                                    buffer_address: address::buffer_address,
                                    compile_address: address::compile,
                                    destroy_address: address::destroy,
                                    submit_address: address::submit,
                                    base: ComputeUniforms {
                                        base: Compute {
                                            compile,
                                            reflect,
                                            destroy,
                                            submit,
                                            map,
                                            unmap,
                                            gpu_id,
                                            grid,
                                            submit_1d,
                                            read_dispatch,
                                        },
                                        uniforms,
                                        read_uniform,
                                    },
                                },
                            },
                        },
                    },
                },
            },
        },
    },
};
pub extern "C" fn table() -> *const Compute {
    // Form the pointer from the full table. The repr(C) base is at byte
    // zero, and negotiated clients may recover the enclosing extension.
    std::ptr::from_ref(&TABLE).cast()
}
/// SAFETY: input arrays and the NUL-terminated entry name are borrowed
/// through this call only. The reflection result must own its data.
unsafe fn reflect_inputs<T, E>(
    code: *const u32,
    words: usize,
    entry: *const c_char,
    specs: *const u32,
    count: usize,
    compiler: impl FnOnce(&[u32], &str, &[[u32; 2]]) -> Result<T, E>,
) -> Option<T> {
    if code.is_null()
        || !code.is_aligned()
        || !(5..=32768).contains(&words)
        || entry.is_null()
        || count > 62
        || count != 0 && (specs.is_null() || !specs.is_aligned())
    {
        return None;
    }
    unsafe {
        let pairs = if count == 0 {
            &[][..]
        } else {
            std::slice::from_raw_parts(specs.cast::<[u32; 2]>(), count)
        };
        compiler(
            std::slice::from_raw_parts(code, words),
            CStr::from_ptr(entry).to_str().ok()?,
            pairs,
        )
        .ok()
    }
}

unsafe extern "C" fn compile(
    code: *const u32,
    words: usize,
    name: *const c_char,
    entries: *const u32,
    count: usize,
) -> Handle {
    // A client using the old prefix has no way to negotiate compact layouts.
    unsafe { compile_input(code, words, name, entries, count, null_mut()) }
}

unsafe extern "C" fn compile_layout(
    code: *const u32,
    words: usize,
    name: *const c_char,
    entries: *const u32,
    count: usize,
    needs_standard: *mut u32,
) -> Handle {
    if needs_standard.is_null() || !needs_standard.is_aligned() {
        return null_mut();
    }
    // SAFETY: a writable output word remains live for the entire call.
    unsafe {
        needs_standard.write(0);
        compile_input(code, words, name, entries, count, needs_standard)
    }
}

// SAFETY: The code, entry and specialization entries are borrowed only
// through the compiler callback. Word data can be unaligned at the ABI.
unsafe fn compile_inputs<T, E>(
    code: *const u32,
    words: usize,
    name: *const c_char,
    entries: *const u32,
    count: usize,
    compiler: impl FnOnce(&[u8], &str, &[(u32, u32)]) -> Result<T, E>,
) -> Option<T> {
    if code.is_null()
        || !(5..=32768).contains(&words)
        || name.is_null()
        || count > 62
        || (count != 0 && entries.is_null())
    {
        return None;
    }
    // SAFETY: call-site owns the NUL-terminated entry and the bounded bytecode
    // for this call. No pointer provided by the caller survives compilation.
    let Ok(entry) = (unsafe { CStr::from_ptr(name) }).to_str() else {
        return None;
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

    compiler(bytes, entry, &specs[..count]).ok()
}

unsafe fn compile_input(
    code: *const u32,
    words: usize,
    name: *const c_char,
    entries: *const u32,
    count: usize,
    needs_standard: *mut u32,
) -> Handle {
    let Some(module) =
        (unsafe { compile_inputs(code, words, name, entries, count, compile_spirv) })
    else {
        return null_mut();
    };
    let compact = module.standard_layout;
    if compact && needs_standard.is_null() {
        return null_mut();
    }
    let result = allocate(module);
    if compact && !result.is_null() {
        // SAFETY: the layout entry point validated the output. The legacy
        // entry point returns above for every program requiring the flag.
        unsafe {
            needs_standard.write(1);
        }
    }
    result.cast()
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
unsafe extern "C" fn uniform_block(
    kernel: Handle,
    index: u32,
    out: *mut g31_abi::UniformBlock,
) -> i32 {
    if out.is_null() || !out.is_aligned() {
        return -1;
    }
    // SAFETY: the caller holds a standard program and a writable record.
    unsafe { out.write(g31_abi::UniformBlock::default()) };
    if kernel.is_null() || !kernel.cast::<Module>().is_aligned() {
        return -1;
    }
    let module = unsafe { &*kernel.cast::<Module>() };
    let Some(block) = module.uniform_blocks.get(index as usize) else {
        return 0;
    };
    unsafe {
        out.write(g31_abi::UniformBlock {
            set: block.set,
            binding: block.binding,
            bytes: block.bytes,
        })
    };
    1
}
unsafe extern "C" fn uniforms(kernel: Handle, out: *mut Uniforms) -> bool {
    if kernel.is_null()
        || !kernel.cast::<Module>().is_aligned()
        || out.is_null()
        || !out.is_aligned()
    {
        return false;
    }
    // SAFETY: the caller borrows a live immutable compiler token and
    // provides space for the full reflection record.
    let module = unsafe { &*kernel.cast::<Module>() };
    if input_bytes(module).is_none() {
        return false;
    }
    let mut reflection = Uniforms {
        count: module.uniforms.len() as u32,
        ..Default::default()
    };
    for (dst, src) in reflection.words.iter_mut().zip(&module.uniforms) {
        if !src.offset.is_multiple_of(4) || src.offset.checked_add(4).is_none() {
            return false;
        }
        *dst = UniformWord {
            set: src.set,
            binding: src.binding,
            offset: src.offset,
        };
    }
    unsafe { out.write(reflection) };
    true
}

/// Read a single already range-checked descriptor component at execution
/// time. The source is a BO and the offset is absolute within that BO.
unsafe extern "C" fn read_uniform(device: Handle, bo: Handle, offset: u64, out: *mut u32) -> bool {
    if device.is_null()
        || !device.cast::<Device>().is_aligned()
        || bo.is_null()
        || !bo.cast::<Buffer>().is_aligned()
        || out.is_null()
        || !out.is_aligned()
        || !offset.is_multiple_of(4)
        || offset.checked_add(4).is_none()
    {
        return false;
    }
    // SAFETY: the dispatch owns both tokens through this synchronous read.
    let (device, buffer) = unsafe { (&*device.cast::<Device>(), &*bo.cast::<Buffer>()) };
    let Ok(value) = device.read_uniform(buffer, offset) else {
        return false;
    };
    unsafe { out.write(value) };
    true
}

unsafe extern "C" fn grid(kernel: Handle, local_x: *mut u32, indexed: *mut u32) -> bool {
    if local_x.is_null() || indexed.is_null() {
        return false;
    }
    // SAFETY: caller holds the immutable compile result and two scalar outputs.
    let Some(module) = (unsafe { kernel.cast::<Module>().as_ref() }) else {
        return false;
    };
    unsafe {
        local_x.write_unaligned(module.local_size[0]);
        indexed.write_unaligned(u32::from(module.kernel.indexed()));
    }
    true
}
unsafe extern "C" fn destroy(kernel: Handle) {
    // SAFETY: final external ownership of this compile result is transferred back.
    unsafe { release(kernel.cast::<Module>()) }
}
fn input_bytes(module: &Module) -> Option<usize> {
    let push = usize::try_from(module.push_bytes).ok()?;
    let total = push.checked_add(module.uniforms.len().checked_mul(4)?)?;
    (push.is_multiple_of(4)
        && total <= 62 * 4
        && usize::from(module.kernel.stats().input_words) * 4 <= total)
        .then_some(total)
}

fn constants(module: &Module, block: &[u8]) -> Option<([u32; 62], usize)> {
    let words = usize::from(module.kernel.stats().input_words);
    if block.len() != input_bytes(module)? {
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
    // SAFETY: the original scalar callback grants exactly one writable word.
    unsafe { issue(device, kernel, data, len, bo, offset, None) }
}
unsafe extern "C" fn submit_1d(
    device: Handle,
    kernel: Handle,
    data: *const u8,
    len: usize,
    bo: Handle,
    offset: u64,
    groups_x: u32,
    range: u64,
) -> Handle {
    // SAFETY: same handle and push lifetime as scalar submission.
    unsafe {
        issue(
            device,
            kernel,
            data,
            len,
            bo,
            offset,
            Some((groups_x, range)),
        )
    }
}

fn span(module: &Module, offset: u64, capacity: u64, dispatch: Option<(u32, u64)>) -> bool {
    let (groups, range) = dispatch.unwrap_or((1, 4));
    let [local, y, z] = module.local_size;
    dispatch.is_some() == module.kernel.indexed()
        && (1..=65535).contains(&groups)
        && (1..=64).contains(&local)
        && (dispatch.is_some() || local == 1)
        && y == 1
        && z == 1
        && offset.is_multiple_of(4)
        && u64::from(groups) * u64::from(local) * 4 <= range
        && offset.checked_add(range).is_some_and(|end| end <= capacity)
}
unsafe fn issue(
    device: Handle,
    kernel: Handle,
    data: *const u8,
    len: usize,
    bo: Handle,
    offset: u64,
    dispatch: Option<(u32, u64)>,
) -> Handle {
    // SAFETY: caller retains all three typed core tokens through the submit.
    let (Some(device), Some(kernel), Some(dst)) = (
        unsafe { device.cast::<Device>().as_ref() },
        unsafe { kernel.cast::<Module>().as_ref() },
        unsafe { bo.cast::<Buffer>().as_ref() },
    ) else {
        return null_mut();
    };
    if !span(kernel, offset, dst.size(), dispatch)
        || Some(len) != input_bytes(kernel)
        || (len > 0 && data.is_null())
    {
        return null_mut();
    }
    // SAFETY: the caller supplies the full push range followed by the
    // reflected uniform words, with no borrowed resources in this slice.
    let bytes = if len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(data, len) }
    };
    let Some((values, words)) = constants(kernel, bytes) else {
        return null_mut();
    };
    crate::fence::issue(|| match dispatch {
        Some((groups, _)) => device.dispatch_1d_at(
            &kernel.kernel,
            &values[..words],
            dst,
            offset,
            groups,
            kernel.local_size[0],
            &[],
        ),
        None => device.dispatch_scalar_at(&kernel.kernel, &values[..words], dst, offset, &[]),
    })
}
unsafe extern "C" fn read_dispatch(device: Handle, bo: Handle, offset: u64, out: *mut u32) -> bool {
    // SAFETY: the queue retains the device and command allocation until
    // this synchronous read returns. No borrowed pointer escapes.
    let (Some(device), Some(bo)) = (unsafe { device.cast::<Device>().as_ref() }, unsafe {
        bo.cast::<Buffer>().as_ref()
    }) else {
        return false;
    };
    if out.is_null() || !offset.is_multiple_of(4) || device.id() != bo.file_id() || device.is_lost()
    {
        return false;
    }
    let mut data = [0; 12];
    if bo.read(offset, &mut data).is_err() {
        return false;
    }
    // SAFETY: Vulkan's dispatch command has exactly three u32 fields.
    for (i, word) in data.as_chunks::<4>().0.iter().enumerate() {
        unsafe {
            out.add(i).write_unaligned(u32::from_le_bytes(*word));
        }
    }
    true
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
    fn grid_callback_and_storage_boundaries() {
        let bytes = include_bytes!("../../compiler/tests/shaders/indexed-vk.spv");
        // SAFETY: compile copies the input and returns a token owned by this test.
        unsafe {
            let h = compile(
                bytes.as_ptr().cast(),
                bytes.len() / 4,
                c"main".as_ptr(),
                std::ptr::null(),
                0,
            );
            assert!(!h.is_null());
            let (mut x, mut indexed) = (0, 0);
            assert!(grid(h, &mut x, &mut indexed));
            assert_eq!((x, indexed), (7, 1));
            assert!(!grid(h, &mut x, null_mut()));
            let module = &*h.cast::<Module>();
            let used = 19 * 7 * 4;
            assert!(span(module, 12, 12 + used, Some((19, used))));
            assert!(!span(module, 12, 12 + used, None));
            for (offset, groups, range) in [
                (10, 19, used),
                (12, 0, used),
                (12, 19, used - 1),
                (12, 19, used + 1),
                (12, 65536, used),
                (12, 1, u64::MAX),
                (u64::MAX - 3, 1, 28),
            ] {
                assert!(!span(module, offset, 12 + used, Some((groups, range))));
            }
            assert!(!read_dispatch(null_mut(), null_mut(), 0, &mut x));
            destroy(h);
        }
    }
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
            let (mut x, mut indexed) = (0, 1);
            assert!(grid(handle, &mut x, &mut indexed));
            assert_eq!((x, indexed), (1, 0));
            let module = &*handle.cast::<Module>();
            assert!(span(module, 4, 8, None));
            assert!(!span(module, 4, 8, Some((1, 4))));
            let (push, n) = constants(module, &[1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0]).unwrap();
            assert_eq!(&push[..n], &[1, 2, 3]);
            assert!(constants(module, &[0; 11]).is_none());
            assert!(constants(module, &[0; 16]).is_none());
            assert!(submit(null_mut(), handle, null_mut(), 0, null_mut(), 0).is_null());
            destroy(handle);
        }
    }
}

#[cfg(test)]
mod uniform_tests;
