//! Exercise the public fixture's sources and patch state before IOCTLs.
use super::*;
use crate::gl::vertex::{geometry, polygon, vao::VertexOrder};

const APP: &str = include_str!("../../../../../egl/tests/tessellation.c");
const CONTROL: u32 = 0x8e88;
const EVALUATION: u32 = 0x8e87;
const PATCHES: u32 = 0x000e;
const VERTICES: u32 = 0x8e72;
type Set = extern "C" fn(u32, i32);
type Get = unsafe extern "C" fn(u32, *mut i32);

fn literal(name: &str) -> String {
    let marker = format!("static const char {name}[] =");
    APP.split_once(&marker)
        .unwrap()
        .1
        .split_once("\";")
        .unwrap()
        .0
        .lines()
        .map(|s| s.trim().trim_matches('"').replace("\\n", "\n"))
        .collect()
}

fn linked(domain: &str, mode: &str, gs: bool) -> u32 {
    let first = literal("version");
    let strings = |text: String| {
        [
            CString::new(first.as_str()).unwrap(),
            CString::new(text).unwrap(),
        ]
    };
    let mut body = literal(&format!("{mode}_mode"));
    if !gs {
        body += &literal("varying");
    }
    body += &literal(&format!("{domain}_eval"));
    body += &literal(if gs { "finish" } else { "shade" });
    let mut sources = vec![
        (0x8b31, strings(literal("vertex"))),
        (CONTROL, strings(literal(&format!("{domain}_control")))),
        (EVALUATION, strings(body)),
    ];
    if gs {
        sources.push((0x8dd9, strings(literal("geometry"))));
    }
    sources.push((0x8b30, strings(literal("fragment"))));
    let p = link_typed(sources, |program| {
        let set = gl!(
            c"glTransformFeedbackVaryings",
            unsafe extern "C" fn(u32, i32, *const *const c_char, u32)
        );
        let outputs = [c"gl_Position", c"tint"].map(|s| s.as_ptr());
        // SAFETY: the names are live through the call.
        unsafe { set(program, 2, outputs.as_ptr(), 0x8c8c) };
    });
    gl!(c"glUseProgram", Cap)(p);
    expect(0);
    p
}

fn number(key: u32) -> i32 {
    let mut guard = [-1; 3];
    let get = gl!(c"glGetIntegerv", Get);
    // SAFETY: these pnames produce scalar results only.
    unsafe {
        get(key, guard.as_mut_ptr().add(1));
    }
    assert_eq!([guard[0], guard[2]], [-1; 2]);
    guard[1]
}

#[test]
fn patch_state_is_per_context_es_only_and_validated_before_use() {
    {
        let _s = setup(true);
        let set = gl!(c"glPatchParameteri", Set);
        assert_eq!(number(VERTICES), 3);
        assert_eq!(number(0x8e7d), 32);
        assert_eq!(number(0x8e7e), 64);
        set(VERTICES, 32);
        for bad in [-1, 0, 33] {
            set(VERTICES, bad);
            expect(INVALID_VALUE);
            assert_eq!(number(VERTICES), 32);
        }
        set(0x8e75, 2);
        expect(INVALID_ENUM);
        draw_mode(PATCHES, 0, 3);
        expect(INVALID_OPERATION);
    }
    {
        let _s = setup(false);
        let make = gl!(c"glCreateShader", extern "C" fn(u32) -> u32);
        for ty in [CONTROL, EVALUATION] {
            assert_eq!(make(ty), 0);
            expect(INVALID_ENUM);
        }
        gl!(c"glPatchParameteri", Set)(VERTICES, 4);
        expect(INVALID_OPERATION);
        assert_eq!(number(VERTICES), -1);
        expect(INVALID_ENUM);
        draw_mode(PATCHES, 0, 4);
        expect(INVALID_ENUM);
    }
}

#[test]
fn linked_interfaces_and_feedback_width_follow_the_last_active_stage() {
    let _s = setup(true);
    for (domain, mode, n, token, spacing, clockwise, class, gs) in [
        ("quad", "quad", 4, 7, 0x8e7c, false, 4, false),
        ("quad", "point", 4, 7, 0x8e7b, false, 0, false),
        ("line", "line", 2, 0x8e7a, 0x202, false, 1, false),
        ("triangle", "triangle", 3, 4, 0x202, false, 4, false),
        ("triangle", "cw", 3, 4, 0x202, true, 4, false),
        ("triangle", "triangle", 3, 4, 0x202, false, 4, true),
    ] {
        let p = linked(domain, mode, gs);
        let query = gl!(c"glGetProgramiv", unsafe extern "C" fn(u32, u32, *mut i32));
        let expected = [
            n,
            token,
            spacing,
            if clockwise { 0x900 } else { 0x901 },
            i32::from(class == 0),
        ];
        for (i, want) in expected.into_iter().enumerate() {
            let mut values = [-1; 3];
            // SAFETY: one writable i32 between guards.
            unsafe {
                query(p, 0x8e75 + i as u32, values.as_mut_ptr().add(1));
            }
            expect(0);
            assert_eq!(values, [-1, want, -1]);
        }
        gl!(c"glPatchParameteri", Set)(VERTICES, n);
        bind_range(0, allocate(1024), 12, 100);
        begin(if class == 0 { 1 } else { 0 });
        expect(INVALID_OPERATION);
        begin(class);
        expect(0);
        draw_mode(TRIANGLES, 0, 3);
        expect(INVALID_OPERATION);
        draw_mode(PATCHES, 0, n - 1);
        expect(0);
        current(|c| {
            let g = c.geometry().unwrap();
            let width = g.output_vertices() as usize;
            let a = geometry::prepare(c, &g, c.record()?, n as usize * 4, 2, 4096, false)?;
            assert_eq!(a.per_instance, 2);
            assert_eq!(a.capture.written, 3 / width);
            assert_eq!(
                a.capture.targets[0].range,
                12..12 + (3 / width) * width * 32
            );
            assert_eq!(a.packet.raster.primitive_vertices(), width);
            let geometry::PipelineKind::Patch(plan) = &a.batches[0].kind else {
                panic!("missing tessellation")
            };
            assert_eq!(plan.patches(), 4);
            assert_eq!(plan.input_vertices(), n as u32);
            assert_eq!(plan.has_geometry(), gs);
            assert!(plan.uses_counter());
            assert_eq!(a.packet.primitives(), plan.segments() as usize);
            Ok(())
        });
        expect(0);
        end();
        expect(0);
        gl!(c"glDeleteProgram", Cap)(p);
    }
}

#[test]
fn instances_and_rank_boundaries_survive_batch_splits() {
    let _s = setup(true);
    for (domain, width, gs, instances) in [("quad", 4, false, 66), ("triangle", 3, true, 90)] {
        let p = linked(domain, domain, gs);
        gl!(c"glPatchParameteri", Set)(VERTICES, width);
        current(|c| {
            let g = c.geometry().unwrap();
            let n = width as usize * 2 * instances;
            let a = geometry::prepare(c, &g, c.record()?, n, instances, 4096, false)?;
            assert_eq!(a.batches.len(), 2);
            let first = &a.batches[0];
            let second = &a.batches[1];
            assert_eq!(first.vertices.start, 0);
            assert_eq!(first.vertices.end, second.vertices.start);
            assert_eq!(second.vertices.end, n);
            assert_eq!(
                second.first as usize * width as usize,
                second.vertices.start
            );
            assert!(second.first.is_multiple_of(2));
            let usage = polygon::Budget::default().with_packet(&a.packet, 4096)?;
            assert_eq!(usage.blocks, [2, 0]);
            assert_eq!(a.packet.primitives(), first.capacity + second.capacity);
            assert!(matches!(
                geometry::prepare(c, &g, c.record()?, 196608, 1, 4096, false),
                Err(OUT_OF_MEMORY)
            ));
            Ok(())
        });
        expect(0);
        gl!(c"glDeleteProgram", Cap)(p);
    }
}

#[test]
fn an_atomic_alias_in_a_later_batch_is_detected_before_the_first_submission() {
    let _s = setup(true);
    let p = linked("quad", "quad", false);
    gl!(c"glPatchParameteri", Set)(VERTICES, 4);
    let b = allocate(512 * 1024);
    bind_range(0, b, 0, 512 * 1024);
    for (offset, overlap) in [(4096 * 3 * 32, true), (4224 * 3 * 32, false)] {
        gl!(c"glBindBufferRange", RangeFn)(0x90d2, 0, b, offset, 16);
        begin(TRIANGLES);
        expect(0);
        current(|c| {
            let g = c.geometry().unwrap();
            let plan = geometry::prepare(c, &g, c.record()?, 66 * 8, 66, 4096, false)?;
            assert_eq!(plan.batches.len(), 2);
            assert_eq!(plan.capture.targets[0].range, 0..4224 * 3 * 32);
            let check = crate::gl::vertex::storage::preflight_geometry(
                &c.inputs.storage,
                &plan.capture,
                &plan.packet.state,
                true,
            );
            assert_eq!(
                check,
                if overlap {
                    Err(INVALID_OPERATION)
                } else {
                    Ok(())
                }
            );
            assert_eq!(c.inputs.operation_count(), 0);
            Ok(())
        });
        expect(0);
        end();
    }
    gl!(c"glDeleteProgram", Cap)(p);
}

#[test]
fn indexed_restart_drops_incomplete_patch_before_repeating_instances() {
    let _s = setup(true);
    gl!(c"glPatchParameteri", Set)(VERTICES, 3);
    let [ebo] = names(gl!(c"glGenBuffers", Generate));
    gl!(c"glBindBuffer", Bind)(ELEMENT, ebo);
    let set = gl!(
        c"glBufferData",
        unsafe extern "C" fn(u32, isize, *const c_void, u32)
    );
    let indices = [0u8, 1, 255, 2, 3, 4, 7, 255, 255, 5, 6, 7, 1, 2];
    // SAFETY: the slice contains the complete element data.
    unsafe {
        set(
            ELEMENT,
            indices.len() as isize,
            indices.as_ptr().cast(),
            0x88e4,
        );
    }
    gl!(c"glEnable", Cap)(0x8d69);
    current(|c| {
        // SAFETY: a zero offset into the bound complete buffer.
        let order =
            unsafe { VertexOrder::primitives(c, PATCHES, 0, indices.len(), Some((0, 1)), 3, 2)? };
        assert_eq!(order.indices, [4, 5, 6, 7, 8, 9]);
        assert_eq!(order.instances, 3);
        Ok(())
    });
    expect(0);
}
