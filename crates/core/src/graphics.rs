//! Diagnostic Vulkan graphics. Compiled programs stay in this DSO. Only
//! immutable command fields and live buffer tokens cross the private ABI.
use g31_abi::{Graphics, GraphicsDraw, Handle, allocate, release};
use g31_compiler::graphics::{Program, link_spirv};
use g31_linux::{Buffer, ColorAttachment, Device, VertexBatch};
use std::{
    ffi::{CStr, c_char},
    ptr::null_mut,
};

static TABLE: Graphics = Graphics {
    compile,
    destroy,
    submit,
};
pub extern "C" fn table() -> *const Graphics {
    &TABLE
}

unsafe extern "C" fn compile(
    vs: *const u32,
    vwords: usize,
    ventry: *const c_char,
    fs: *const u32,
    fwords: usize,
    fentry: *const c_char,
) -> Handle {
    if vs.is_null()
        || fs.is_null()
        || !vs.is_aligned()
        || !fs.is_aligned()
        || !(5..=32768).contains(&vwords)
        || !(5..=32768).contains(&fwords)
        || ventry.is_null()
        || fentry.is_null()
    {
        return null_mut();
    }
    // SAFETY: the ICD borrows aligned SPIR-V arrays and NUL-terminated
    // UTF-8 entry names for the duration of this call only.
    let (Ok(vertex), Ok(fragment)) = (unsafe {
        (
            CStr::from_ptr(ventry).to_str(),
            CStr::from_ptr(fentry).to_str(),
        )
    }) else {
        return null_mut();
    };
    let vs = unsafe { std::slice::from_raw_parts(vs, vwords) };
    let fs = unsafe { std::slice::from_raw_parts(fs, fwords) };
    match link_spirv(vs, vertex, fs, fragment) {
        Ok(program) => allocate(program).cast(),
        Err(_) => null_mut(),
    }
}

unsafe extern "C" fn destroy(pipeline: Handle) {
    // SAFETY: this is the last owner of a successful compile, or NULL.
    unsafe { release(pipeline.cast::<Program>()) }
}

fn valid(draw: &GraphicsDraw, pipeline: bool) -> bool {
    if draw.target.is_null()
        || draw.bgra > 1
        || !draw.target_offset.is_multiple_of(64)
        || draw.target_offset > u64::from(u32::MAX)
        || !(1..=16384).contains(&draw.width)
        || !(1..=16384).contains(&draw.height)
        || !draw.row_pitch.is_multiple_of(64)
        || draw.row_pitch < draw.width * 4
        || draw.target_offset + u64::from(draw.row_pitch) * u64::from(draw.height)
            > u64::from(u32::MAX)
    {
        return false;
    }
    if !pipeline {
        return !draw.clear.is_null()
            && draw.vertices.is_null()
            && draw.vertex_count == 0
            && draw.vertex_stride == 0
            && draw.vertex_offset == 0;
    }
    let seed = if draw.clear.is_null() { 2 } else { 0 };
    !draw.vertices.is_null()
        && draw.vertices != draw.target
        && draw.vertex_count > 0
        && draw.vertex_count.is_multiple_of(3)
        && draw.vertex_count as usize / 3 <= g31_linux::MAX_BATCH_DRAWS - seed
        && draw.vertex_offset.is_multiple_of(4)
        && draw.vertex_stride.is_multiple_of(4)
        && draw.vertex_stride <= 2048
        && draw
            .vertex_offset
            .checked_add(u64::from(draw.vertex_count - 1) * u64::from(draw.vertex_stride) + 8)
            .is_some_and(|end| end <= u64::from(u32::MAX))
}

unsafe extern "C" fn submit(device: Handle, pipeline: Handle, draw: *const GraphicsDraw) -> Handle {
    if device.is_null() || draw.is_null() || !draw.is_aligned() {
        return null_mut();
    }
    // SAFETY: the caller holds the input record and all opaque core
    // handles through return. The queue owns the fence after acceptance.
    let draw = unsafe { &*draw };
    if !valid(draw, !pipeline.is_null()) {
        return null_mut();
    }
    let device = unsafe { &*device.cast::<Device>() };
    let dst = ColorAttachment {
        buffer: unsafe { &*draw.target.cast::<Buffer>() },
        size: [draw.width, draw.height],
        stride: draw.row_pitch,
        bgra: draw.bgra != 0,
    };
    let vertices = if pipeline.is_null() {
        None
    } else {
        Some(VertexBatch {
            program: unsafe { &*pipeline.cast::<Program>() },
            buffer: unsafe { &*draw.vertices.cast::<Buffer>() },
            offset: draw.vertex_offset,
            stride: draw.vertex_stride,
            count: draw.vertex_count,
        })
    };
    // SAFETY: clear is NULL or points at four borrowed color bytes.
    let color = unsafe { draw.clear.cast::<[u8; 4]>().as_ref() }.copied();
    crate::fence::issue(|| {
        device.render_vertices_at(dst, draw.target_offset as u32, color, vertices, &[])
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr;

    #[test]
    fn typed_spirv_callbacks_pin_program_but_borrow_module_bytes_only_for_compile() {
        let words = |bytes: &[u8]| {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect::<Vec<_>>()
        };
        let mut vs = words(include_bytes!(
            "../../compiler/tests/shaders/vulkan-named.vert.spv"
        ));
        let mut fs = words(include_bytes!(
            "../../compiler/tests/shaders/vulkan-named.frag.spv"
        ));
        // SAFETY: use only the core's real static table. The two vectors
        // supply complete modules and all entry strings are NUL terminated.
        unsafe {
            let api = g31_abi::resolve(crate::g31_get_api_v1, g31_abi::GRAPHICS).unwrap();
            assert!(ptr::eq(
                &api.header,
                crate::g31_get_api_v1(1, 0, 152, g31_abi::BUFFER_TRANSFER)
            ));
            let g = (api.graphics)().as_ref().unwrap();
            let build = |name: &CStr, entry: &CStr| {
                (g.compile)(
                    vs.as_ptr(),
                    vs.len(),
                    name.as_ptr(),
                    fs.as_ptr(),
                    fs.len(),
                    entry.as_ptr(),
                )
            };
            assert!(build(c"main", c"paint").is_null());
            assert!(build(c"draw", c"main").is_null());
            assert!(
                (g.compile)(
                    vs.as_ptr(),
                    4,
                    c"draw".as_ptr(),
                    fs.as_ptr(),
                    fs.len(),
                    c"paint".as_ptr()
                )
                .is_null()
            );
            let pipeline = build(c"draw", c"paint");
            assert!(!pipeline.is_null());
            vs.fill(0);
            fs.fill(0);
            let p = &*pipeline.cast::<Program>();
            assert_eq!(p.position_components(), 2);
            assert_eq!(p.attribute_locations(), [Some(0), None, None]);
            assert_eq!(p.interpolator_count(), 1);
            assert!(!p.code().is_empty());
            assert!((g.submit)(null_mut(), pipeline, ptr::null()).is_null());
            (g.destroy)(pipeline);
            (g.destroy)(null_mut());
        }
    }

    #[test]
    fn clear_only_and_vertex_passes_have_distinct_contracts() {
        // Only test record shapes. These pointer tokens never enter submit.
        let color = [13, 61, 4, 255];
        let clear = GraphicsDraw {
            target: ptr::dangling_mut::<u8>().cast(),
            target_offset: 128,
            row_pitch: 128,
            width: 19,
            height: 11,
            bgra: 1,
            clear: color.as_ptr(),
            vertices: null_mut(),
            vertex_offset: 0,
            vertex_stride: 0,
            vertex_count: 0,
        };
        assert!(valid(&clear, false));
        assert!(!valid(&clear, true));
        assert!(!valid(
            &GraphicsDraw {
                clear: ptr::null(),
                ..clear
            },
            false
        ));
        let draw = GraphicsDraw {
            vertices: ptr::dangling_mut::<u32>().cast(),
            vertex_offset: 60,
            vertex_stride: 20,
            vertex_count: 3072,
            ..clear
        };
        assert!(valid(&draw, true));
        assert!(!valid(&draw, false));
        let keep = GraphicsDraw {
            clear: ptr::null(),
            vertex_count: 3066,
            ..draw
        };
        assert!(valid(&keep, true));
        assert!(valid(
            &GraphicsDraw {
                vertex_stride: 0,
                ..keep
            },
            true
        ));
        for bad in [
            GraphicsDraw { bgra: 2, ..draw },
            GraphicsDraw {
                target_offset: 4,
                ..draw
            },
            GraphicsDraw {
                target_offset: 1 << 32,
                ..draw
            },
            GraphicsDraw {
                row_pitch: 64,
                ..draw
            },
            GraphicsDraw {
                row_pitch: u32::MAX - 63,
                ..draw
            },
            GraphicsDraw { width: 0, ..draw },
            GraphicsDraw {
                height: 16385,
                ..draw
            },
            GraphicsDraw {
                vertex_count: 1,
                ..draw
            },
            GraphicsDraw {
                vertex_count: 3069,
                ..keep
            },
            GraphicsDraw {
                vertex_offset: u64::MAX - 3,
                ..draw
            },
            GraphicsDraw {
                vertex_offset: 2,
                ..draw
            },
            GraphicsDraw {
                vertex_stride: 2052,
                ..draw
            },
            GraphicsDraw {
                vertices: draw.target,
                ..draw
            },
        ] {
            assert!(!valid(&bad, true));
        }
    }
}
