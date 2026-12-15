//! The actual C workload as seen through the public GL dispatch table.
use super::*;
use crate::gl::vertex::geometry;

const GS: u32 = 0x8dd9;
const PROGRAM: &str = include_str!("../../../../../egl/tests/geometry.c");
fn program_for(es: bool, mode: u32) -> u32 {
    let version = PROGRAM
        .split_once("const char *version = es ?")
        .unwrap()
        .1
        .split('"')
        .nth(if es { 1 } else { 3 })
        .unwrap();
    let [vs, fs] =
        super::super::mrt::named_stages(PROGRAM, &format!("\"{version}\""), "vertex", "fragment");
    let kind = match mode {
        0 => "point",
        1 => "line",
        _ => "triangle",
    };
    let multi = es && mode == 0;
    let body = [
        format!("{kind}_layout").as_str(),
        if multi { "multiple" } else { "" },
        if es { "counter_block" } else { "" },
        "entry",
        if es { "count_call" } else { "" },
        if multi { "multi_lane" } else { "single_lane" },
        &format!("{kind}_body"),
    ]
    .into_iter()
    .filter(|s| !s.is_empty())
    .map(|name| {
        let [source, _] = super::super::mrt::named_stages(PROGRAM, "\"\"", name, "fragment");
        source[1].to_str().unwrap().to_owned()
    })
    .collect::<String>();
    let gs = [vs[0].clone(), CString::new(body).unwrap()];
    link_typed([(0x8b31, vs), (GS, gs), (0x8b30, fs)], |p| {
        let set = gl!(
            c"glTransformFeedbackVaryings",
            unsafe extern "C" fn(u32, i32, *const *const c_char, u32)
        );
        let names = [c"gl_Position", c"tint"].map(|n| n.as_ptr());
        // SAFETY: both strings live for the call.
        unsafe { set(p, 2, names.as_ptr(), 0x8c8c) }
    })
}

#[test]
fn real_programs_capture_last_stage_outputs_and_only_budget_internal_draws() {
    for es in [false, true] {
        let _scene = setup(es);
        let integer = gl!(c"glGetIntegerv", unsafe extern "C" fn(u32, *mut i32));
        for (key, value) in [(0x8de0, 64), (0x8e5a, 32), (0x90d7, 1), (0x92cf, 0)] {
            let mut out = [-7; 3];
            // SAFETY: each geometry limit writes one integer.
            unsafe { integer(key, out.as_mut_ptr().add(1)) };
            if es || key == 0x8de0 {
                expect(0);
                assert_eq!(out, [-7, value, -7]);
            } else {
                expect(INVALID_ENUM);
                assert_eq!(out, [-7; 3]);
            }
        }
        for (mode, output, width, n, max) in [(0, 0, 1, 3, 2), (1, 3, 2, 2, 4), (4, 5, 3, 2, 6)] {
            let p = program_for(es, mode);
            let get = gl!(c"glGetProgramiv", unsafe extern "C" fn(u32, u32, *mut i32));
            let lanes = if es && mode == 0 { 2 } else { 1 };
            let keys = [
                (0x8917, mode),
                (0x8918, output),
                (0x8916, max),
                (0x887f, lanes),
            ];
            for &(key, want) in &keys {
                let mut out = [-1; 3];
                // SAFETY: only the middle GLint is a query result.
                unsafe { get(p, key, out.as_mut_ptr().add(1)) }
                if key == 0x887f && !es {
                    expect(INVALID_ENUM);
                    assert_eq!(out, [-1; 3]);
                } else {
                    expect(0);
                    assert_eq!(out, [-1, want as i32, -1]);
                }
            }
            gl!(c"glUseProgram", Cap)(p);
            bind_range(0, allocate(1024), 12, 32 * width as isize + 4);
            begin(if mode == 0 { 1 } else { 0 });
            expect(INVALID_OPERATION);
            begin(mode);
            expect(0);
            let wrong = if mode == 4 { 0 } else { 4 };
            gl!(c"glDrawArrays", extern "C" fn(u32, i32, i32))(wrong, 0, 3);
            expect(INVALID_OPERATION);
            current(|c| {
                let g = c.geometry().unwrap();
                assert_eq!(g.output_class(), mode);
                assert_eq!(g.shader.as_ref().unwrap().kernel.uses_counter(), es);
                assert_eq!(g.vertex.feedback().unwrap().strides(), [16]);
                let state = c.record()?;
                assert_eq!(state.program.feedback().unwrap().strides(), [32]);
                let plan = geometry::prepare(c, &g, state, width * n, 1, 4096, false)?;
                let cap = (n as u32 * lanes * g.shader.as_ref().unwrap().max_primitives) as usize;
                assert_eq!(plan.packet.primitives(), cap);
                assert_eq!(plan.batches[0].segments, n as u32 * lanes);
                assert_eq!(plan.capture.generated, cap);
                assert_eq!(plan.capture.written, 1);
                assert_eq!(plan.capture.targets[0].range, 12..12 + width * 32);
                assert_eq!(plan.per_instance, n as u32);
                assert!(plan.packet.vertices.is_empty());
                assert_eq!(plan.packet.raster.primitive_vertices(), width);
                let usage = crate::gl::vertex::polygon::Budget::default()
                    .with_packet(&plan.packet, 4096)?;
                assert_eq!(usage.blocks, [1, 0]);
                assert!(usage.output >= 5 * 4096);
                Ok(())
            });
            expect(0);
            end();
            expect(0);
            gl!(c"glDeleteProgram", Cap)(p);
        }
    }
}
