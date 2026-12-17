//! One logical invocation with statically bounded storage reads and writes.
//! The token owns the complete lowering. Descriptor bases and user values
//! are resolved separately for every replay.
use super::{Handle, allocate, c_char, null_mut, release, robust};
use g31_abi::ScatterInfo;
use g31_compiler::spirv::scatter;

struct Executable {
    program: g31_linux::scatter::Program,
    mask: u32,
}

pub(super) unsafe extern "C" fn compile(
    code: *const u32,
    words: usize,
    entry: *const c_char,
    specs: *const u32,
    count: usize,
    out: *mut ScatterInfo,
) -> Handle {
    if out.is_null() || !out.is_aligned() {
        return null_mut();
    }
    // SAFETY: the caller owns the output and lends the input arrays and
    // entry point until the compiler has finished building the private IR.
    unsafe { out.write(ScatterInfo::default()) };
    let Some(ir) =
        (unsafe { super::compile_inputs(code, words, entry, specs, count, scatter::compile) })
    else {
        return null_mut();
    };
    let Ok(program) =
        g31_linux::scatter::Program::new(&ir.nodes, &ir.stores, ir.push_bytes, ir.required_bytes)
    else {
        return null_mut();
    };
    let info = ScatterInfo {
        set: ir.set,
        binding: ir.binding,
        push_bytes: ir.push_bytes,
        push_mask: ir.push_mask,
        required_bytes: ir.required_bytes,
        maintenance4: ir.size_id.into(),
    };
    let token = allocate(Executable {
        program,
        mask: ir.push_mask,
    });
    if !token.is_null() {
        // SAFETY: the same output remains live through publication.
        unsafe { out.write(info) };
    }
    token.cast()
}

pub(super) unsafe extern "C" fn destroy(token: Handle) {
    // SAFETY: null or the last retained reference returned by compile.
    unsafe { release(token.cast::<Executable>()) }
}

pub(super) unsafe extern "C" fn submit(
    device: Handle,
    token: Handle,
    push: *const u8,
    bytes: usize,
    bo: Handle,
    offset: u64,
    groups: u32,
    range: u64,
) -> Handle {
    // SAFETY: the caller retains the render file, this slot's token and
    // the bound allocation until the submission owns its references.
    let Some((d, k, b)) = (unsafe { robust::handles::<Executable>(device, token, bo) }) else {
        return null_mut();
    };
    if groups != 1
        || b.file_id() != d.id()
        || !robust::span(offset, range, b.size())
        || range < u64::from(k.program.required_bytes())
        || bytes != k.program.push_bytes() as usize
        || bytes > scatter::MAX_PUSH_BYTES as usize
        || bytes != 0 && push.is_null()
    {
        return null_mut();
    }
    let mut input = [0; scatter::MAX_PUSH_BYTES as usize / 4];
    let input = &mut input[..bytes / 4];
    for (i, word) in input.iter_mut().enumerate() {
        if k.mask & (1 << i) != 0 {
            // SAFETY: only reflected words are initialized by the client.
            *word = u32::from_le(unsafe { push.add(i * 4).cast::<u32>().read_unaligned() });
        }
    }
    crate::fence::issue(|| d.dispatch_scatter(&k.program, input, b, offset, range, &[]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr::{null, null_mut};

    const SPV: &[u8] = include_bytes!("../../../compiler/tests/shaders/draw/indirect.comp.spv");

    #[test]
    fn negotiated_tail_owns_the_complete_guarded_program_and_clears_failed_reflection() {
        let mut bytes = vec![0u8; SPV.len() + 1];
        let start = usize::from(bytes.as_ptr().cast::<u32>().is_aligned());
        bytes[start..start + SPV.len()].copy_from_slice(SPV);
        let code = bytes[start..].as_ptr().cast::<u32>();
        let words = SPV.len() / 4;
        let mut info = ScatterInfo::default();
        // SAFETY: the ABI permits byte-aligned shader input. Both
        // callbacks are owned by this process and the byte array remains
        // live until compilation and negative input checks have returned.
        unsafe {
            let api = g31_abi::resolve(crate::g31_get_api_v1, g31_abi::SCATTER_FEATURES).unwrap();
            let table = api.compute_scatter().unwrap();
            let compile = table.compile_scatter;
            assert!(compile(code, words, c"main".as_ptr(), null(), 0, null_mut()).is_null());
            assert!(compile(code, words, c"main".as_ptr(), null(), 1, &mut info).is_null());
            let token = compile(code, words, c"main".as_ptr(), null(), 0, &mut info);
            assert!(!token.is_null());
            assert_eq!(
                info,
                ScatterInfo {
                    required_bytes: 292,
                    push_bytes: 8,
                    push_mask: 3,
                    ..Default::default()
                }
            );
            assert!(compile(code, words - 1, c"main".as_ptr(), null(), 0, &mut info).is_null());
            assert_eq!(info, ScatterInfo::default());
            bytes.fill(0);
            let kernel = &*token.cast::<Executable>();
            let program = &kernel.program;
            assert_eq!(program.reads().collect::<Vec<_>>(), [0]);
            assert_eq!(program.stores().len(), 46);
            assert_eq!(
                program
                    .stores()
                    .iter()
                    .filter(|s| s.guard.is_some())
                    .count(),
                9
            );
            assert_eq!(program.scratch_bytes(), 332);
            assert!(
                (table.submit_scatter)(null_mut(), token, null(), 0, null_mut(), 0, 1, 292)
                    .is_null()
            );
            (table.destroy_scatter)(token);
            (table.destroy_scatter)(null_mut());
        }
    }
}
