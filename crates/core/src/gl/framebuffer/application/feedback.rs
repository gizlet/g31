//! The packaged GLSL goes through the real GL dispatch table. Inspect the
//! native job inputs at the submission boundary with no DRM device present.
use super::mrt::{query, stages};
use super::*;

#[path = "polygon.rs"]
mod boundary;
#[path = "geometry.rs"]
mod geometry_cases;
#[path = "primitives.rs"]
mod primitives;
#[path = "ranges.rs"]
mod ranges;
#[path = "tessellation.rs"]
mod tessellation_cases;

const APP: &str = include_str!("../../../../../egl/tests/feedback.c");
const BUFFER: u32 = 0x8c8e;
const DISCARD: u32 = 0x8c89;
const XFB: u32 = 0x8e22;
const GENERATED: u32 = 0x8c87;
const WRITTEN: u32 = 0x8c88;
type NoArgs = extern "C" fn();
type RangeFn = extern "C" fn(u32, u32, u32, isize, isize);
type ResultFn = unsafe extern "C" fn(u32, u32, *mut u32);

fn program(es: bool, separate: bool, raster: bool) -> u32 {
    let list = stages(APP, es, "fragment");
    let count = if raster || es { 2 } else { 1 };
    let p = link_with_bindings(list.into_iter().take(count), |p| {
        let set = gl!(
            c"glTransformFeedbackVaryings",
            unsafe extern "C" fn(u32, i32, *const *const c_char, u32)
        );
        let names = [c"scalar", c"gl_Position", c"coord", c"tri"].map(|s| s.as_ptr());
        // SAFETY: four NUL-terminated names, copied synchronously.
        unsafe { set(p, 4, names.as_ptr(), if separate { 0x8c8d } else { 0x8c8c }) }
    });
    gl!(c"glUseProgram", Cap)(p);
    let uniform = gl!(
        c"glGetUniformLocation",
        unsafe extern "C" fn(u32, *const c_char) -> i32
    );
    // SAFETY: the static name is terminated.
    let location = unsafe { uniform(p, c"shift".as_ptr()) };
    assert!(location >= 0);
    gl!(c"glUniform4f", extern "C" fn(i32, f32, f32, f32, f32))(location, 0.25, -0.5, 0.25, 1.);
    expect(0);
    current(|c| {
        let p = c.feedback_program()?;
        assert_eq!(p.vertex_only(), !es && !raster);
        let capture = p.feedback().unwrap();
        assert_eq!(
            capture.strides(),
            if separate {
                &[4, 16, 8, 12][..]
            } else {
                &[40][..]
            }
        );
        assert_eq!(
            capture
                .outputs()
                .iter()
                .map(|v| v.components)
                .collect::<Vec<_>>(),
            [1, 4, 2, 3]
        );
        Ok(())
    });
    p
}

fn setup(es: bool) -> Scene {
    let scene = Scene::open(es);
    let points = APP
        .split_once("const GLfloat points[][2] = {")
        .unwrap()
        .1
        .split_once("};")
        .unwrap()
        .0
        .split([',', '{', '}'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.trim_end_matches('f').parse::<f32>().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(points.len(), 16);
    let data = gl!(
        c"glBufferData",
        unsafe extern "C" fn(u32, isize, *const c_void, u32)
    );
    let pointer = gl!(
        c"glVertexAttribPointer",
        unsafe extern "C" fn(u32, i32, u32, u8, i32, *const c_void)
    );
    // SAFETY: the scene's active VAO and buffer are live and writable.
    unsafe {
        data(
            ARRAY,
            size_of_val(points.as_slice()) as isize,
            points.as_ptr().cast(),
            0x88e4,
        );
        pointer(0, 2, 0x1406, 0, 8, null());
    }
    gl!(c"glDisableVertexAttribArray", Cap)(1);
    gl!(c"glEnable", Cap)(DISCARD);
    expect(0);
    scene
}
fn allocate(size: isize) -> u32 {
    let [b] = names(gl!(c"glGenBuffers", Generate));
    gl!(c"glBindBuffer", Bind)(BUFFER, b);
    let data = gl!(
        c"glBufferData",
        unsafe extern "C" fn(u32, isize, *const c_void, u32)
    );
    // SAFETY: null data reserves storage only.
    unsafe { data(BUFFER, size, null(), 0x88e8) };
    expect(0);
    b
}
fn bind_range(i: u32, name: u32, offset: isize, n: isize) {
    gl!(c"glBindBufferRange", RangeFn)(BUFFER, i, name, offset, n)
}
fn begin(mode: u32) {
    gl!(c"glBeginTransformFeedback", Cap)(mode)
}
fn end() {
    gl!(c"glEndTransformFeedback", NoArgs)()
}
fn pause() {
    gl!(c"glPauseTransformFeedback", NoArgs)()
}
fn resume() {
    gl!(c"glResumeTransformFeedback", NoArgs)()
}
fn draw_mode(mode: u32, first: i32, n: i32) {
    let call = gl!(c"glDrawArrays", unsafe extern "C" fn(u32, i32, i32));
    // SAFETY: setup provided eight position entries.
    unsafe { call(mode, first, n) }
}
fn start() -> [u32; 2] {
    let ids = names(gl!(c"glGenQueries", Generate));
    let begin = gl!(c"glBeginQuery", Bind);
    begin(GENERATED, ids[0]);
    begin(WRITTEN, ids[1]);
    expect(0);
    ids
}
fn results(ids: [u32; 2]) -> [u32; 2] {
    let end = gl!(c"glEndQuery", Cap);
    end(WRITTEN);
    end(GENERATED);
    let get = gl!(c"glGetQueryObjectuiv", ResultFn);
    let values = ids.map(|id| {
        let mut dst = [0xfeed; 3];
        // SAFETY: one GLuint, flanked by two untouched values.
        unsafe {
            get(id, 0x8866, dst.as_mut_ptr().add(1));
            assert_eq!((dst[0], dst[2]), (0xfeed, 0xfeed));
            get(id, 0x8867, dst.as_mut_ptr());
        }
        assert_eq!(dst[0], 1);
        dst[1]
    });
    expect(0);
    values
}
fn observe() {
    current(|c| {
        assert!(c.frames.device.is_none());
        c.inputs.feedback.trace = Some(vec![]);
        Ok(())
    })
}
#[test]
fn staged_strips_fans_and_full_buffers_use_complete_primitives() {
    for es in [false, true] {
        let _scene = setup(es);
        observe();
        program(es, false, false);
        let b = allocate(1024);
        bind_range(0, b, 12, 480);
        let q = start();
        begin(TRIANGLES);
        draw_mode(5, 0, 4);
        draw_mode(6, 4, 4);
        end();
        assert_eq!(results(q), [4, 4]);
        assert!(!pending());
        current(|c| {
            let trace = c.inputs.feedback.trace.as_ref().unwrap();
            assert_eq!(trace.len(), 2);
            assert_eq!(trace[0].0[0], 12..252);
            assert_eq!(trace[1].0[0], 252..492);
            assert_eq!(
                trace[0]
                    .1
                    .iter()
                    .map(|v| v.position[..2].to_vec())
                    .collect::<Vec<_>>(),
                [
                    [-1., -1.],
                    [1., -1.],
                    [-1., 1.],
                    [-1., 1.],
                    [1., -1.],
                    [1., 1.]
                ]
            );
            assert_eq!(trace[0].2, [0.25, -0.5, 0.25, 1.]);
            assert_eq!(trace[1].1[3].position, [0., 0., 0., 1.]);
            Ok(())
        });
        program(es, true, false);
        for (i, stride) in [4, 16, 8, 12].into_iter().enumerate() {
            bind_range(
                i as u32,
                allocate(1024),
                12 + 8 * i as isize,
                stride * if i == 2 { 5 } else { 8 },
            );
        }
        let q = start();
        begin(TRIANGLES);
        draw_mode(TRIANGLES, 0, 6);
        // ES refuses a draw if there is no room for all of it.
        expect(if es { 0x502 } else { 0 });
        draw_mode(TRIANGLES, 3, 5);
        end();
        assert_eq!(results(q), if es { [1, 1] } else { [3, 1] });
        current(|c| {
            let t = c.inputs.feedback.trace.as_ref().unwrap();
            assert_eq!(t.len(), 3);
            assert_eq!(t[2].0, [12..24, 20..68, 28..52, 36..72]);
            assert_eq!(t[2].1.len(), 3);
            Ok(())
        });
    }
}

#[test]
fn paused_objects_keep_their_own_cursors_and_program_liveness() {
    let _scene = setup(true);
    observe();
    let p = program(true, false, false);
    let objects = names::<2>(gl!(c"glGenTransformFeedbacks", Generate));
    let bind = gl!(c"glBindTransformFeedback", Bind);
    let is = gl!(c"glIsTransformFeedback", extern "C" fn(u32) -> u8);
    let delete = gl!(
        c"glDeleteTransformFeedbacks",
        unsafe extern "C" fn(i32, *const u32)
    );
    let use_program = gl!(c"glUseProgram", Cap);
    assert_eq!(is(objects[0]), 0);
    bind(XFB, objects[0]);
    assert_eq!(is(objects[0]), 1);
    bind_range(0, allocate(512), 12, 240);
    let q = start();
    begin(0);
    draw_mode(0, 0, 2);
    use_program(0);
    expect(INVALID_OPERATION);
    bind(XFB, objects[1]);
    expect(INVALID_OPERATION);
    pause();
    assert_eq!((query(0x8e24), query(0x8e23)), (1, 1));
    bind_range(0, 0, 0, 0);
    expect(INVALID_OPERATION);
    use_program(0);
    resume();
    expect(INVALID_OPERATION);
    assert_eq!(query(0x8e23), 1);
    use_program(p);
    draw_mode(0, 2, 1);
    bind(XFB, objects[1]);
    assert_eq!(query(0x8e24), 0);
    gl!(c"glLinkProgram", Cap)(p);
    expect(INVALID_OPERATION);
    // SAFETY: both names are valid. Deleting a paused object is forbidden.
    let ids = [objects[1], objects[0]];
    unsafe { delete(2, ids.as_ptr()) };
    expect(INVALID_OPERATION);
    assert_eq!(is(objects[1]), 1);
    bind_range(0, allocate(512), 4, 120);
    begin(0);
    draw_mode(0, 4, 2);
    end();
    bind(XFB, objects[0]);
    resume();
    draw_mode(0, 6, 2);
    end();
    assert_eq!(results(q), [7, 6]);
    current(|c| {
        let t = c.inputs.feedback.trace.as_ref().unwrap();
        assert_eq!(t.len(), 3);
        assert_eq!(
            [t[0].0[0].clone(), t[1].0[0].clone(), t[2].0[0].clone()],
            [12..92, 4..84, 92..172]
        );
        Ok(())
    });
    // SAFETY: neither name now denotes an active object.
    unsafe { delete(2, ids.as_ptr()) };
    assert_eq!(query(0x8e25), 0);
    assert_eq!(is(objects[0]), 0);
}

#[test]
fn es_draws_nothing_with_indices_while_it_captures() {
    let _scene = setup(true);
    observe();
    program(true, false, false);
    bind_range(0, allocate(4096), 28, 1024);
    let [ebo] = names(gl!(c"glGenBuffers", Generate));
    gl!(c"glBindBuffer", Bind)(ELEMENT, ebo);
    let upload = gl!(
        c"glBufferData",
        unsafe extern "C" fn(u32, isize, *const c_void, u32)
    );
    let draw = gl!(
        c"glDrawElements",
        unsafe extern "C" fn(u32, i32, u32, *const c_void)
    );
    // SAFETY: four bytes, which the draws do not leave.
    let draw = |count| unsafe { draw(TRIANGLES, count, 0x1401, null()) };
    unsafe { upload(ELEMENT, 4, [0u8, 1, 2, 3].as_ptr().cast(), 0x88e4) };
    begin(TRIANGLES);
    for count in [0, 1, 3] {
        draw(count);
        expect(INVALID_OPERATION);
    }
    pause();
    draw(3);
    expect(0);
    resume();
    end();
}

#[test]
fn indexed_restart_precedes_base_vertex_and_resets_winding_for_each_instance() {
    let _scene = setup(false);
    observe();
    program(false, false, false);
    bind_range(0, allocate(4096), 28, 1024);
    let [ebo] = names(gl!(c"glGenBuffers", Generate));
    gl!(c"glBindBuffer", Bind)(ELEMENT, ebo);
    let restart = 3u8;
    let indices = [8, 4, 5, 6, restart, 7, 0, 8];
    gl!(c"glPrimitiveRestartIndex", Cap)(3);
    assert_eq!(query(0x8f9e), 3);
    gl!(c"glEnable", Cap)(0x8f9d);
    let upload = gl!(
        c"glBufferData",
        unsafe extern "C" fn(u32, isize, *const c_void, u32)
    );
    let draw = gl!(
        c"glDrawElementsInstanced",
        unsafe extern "C" fn(u32, i32, u32, *const c_void, i32)
    );
    let q = start();
    begin(1);
    // SAFETY: six unsigned bytes after one guard, backed by the EBO.
    unsafe {
        upload(ELEMENT, 8, indices.as_ptr().cast(), 0x88e4);
        draw(3, 6, 0x1401, std::ptr::without_provenance::<c_void>(1), 2);
    }
    end();
    assert_eq!(results(q), [6, 6]);
    current(|c| {
        let t = &c.inputs.feedback.trace.as_ref().unwrap()[0];
        assert_eq!(t.0[0], 28..508);
        assert_eq!(t.1.len(), 12);
        let expected = [
            [0., 0.],
            [0.75, 0.25],
            [0.75, 0.25],
            [-0.5, 0.75],
            [-0.75, -0.5],
            [-1., -1.],
        ];
        for (i, v) in t.1.iter().enumerate() {
            assert_eq!(v.position[..2], expected[i % 6]);
        }
        Ok(())
    });
    let base = gl!(
        c"glDrawElementsBaseVertex",
        unsafe extern "C" fn(u32, i32, u32, *const c_void, i32)
    );
    let q = start();
    begin(TRIANGLES);
    let indices = [1, 2, 4, 5, restart, 2, 4, 5];
    // SAFETY: raw markers are skipped before subtracting one.
    unsafe {
        upload(ELEMENT, 8, indices.as_ptr().cast(), 0x88e4);
        base(5, 8, 0x1401, null(), -1);
    }
    end();
    assert_eq!(results(q), [3, 3]);
    current(|c| {
        let t = &c.inputs.feedback.trace.as_ref().unwrap()[1];
        let expected = [
            [-1., -1.],
            [1., -1.],
            [1., 1.],
            [1., 1.],
            [1., -1.],
            [0., 0.],
            [1., -1.],
            [1., 1.],
            [0., 0.],
        ];
        for (v, e) in t.1.iter().zip(expected) {
            assert_eq!(v.position[..2], e)
        }
        Ok(())
    });
}

#[test]
fn rejected_submission_rolls_back_raster_cursor_and_both_counters() {
    for es in [false, true] {
        let _scene = setup(es);
        program(es, false, true);
        let buffer = allocate(1024);
        bind_range(0, buffer, 12, 240);
        let q = start();
        begin(TRIANGLES);
        assert_eq!(clear_mask(0x4000, 0x335577ff), 0);
        assert!(!pending(), "discard suppresses clears");
        draw_mode(1, 0, 2);
        expect(INVALID_OPERATION);
        gl!(c"glDisable", Cap)(DISCARD);
        draw_mode(TRIANGLES, 0, 3);
        expect(INVALID_OPERATION);
        assert!(!pending(), "no render file is associated");
        observe();
        draw_mode(5, 0, 4);
        end();
        assert_eq!(results(q), [2, 2]);
        current(|c| {
            let p = &c.inputs.pending[0];
            let log = c.inputs.feedback.trace.as_ref().unwrap();
            assert_eq!(log.len(), 1);
            assert_eq!(log[0].0[0], 12..252);
            assert_eq!(p.vertices.len(), 2);
            assert_eq!(p.state.values, log[0].2);
            for (point, v) in p.vertices.iter().flatten().zip(&log[0].1) {
                assert_eq!(*point, v.position[..2]);
            }
            Ok(())
        });
    }
}

fn indexed64(pname: u32, i: u32) -> i64 {
    let call = gl!(
        c"glGetInteger64i_v",
        unsafe extern "C" fn(u32, u32, *mut i64)
    );
    let mut out = [-2; 2];
    // SAFETY: one caller-owned GLint64 followed by a canary.
    unsafe { call(pname, i, out.as_mut_ptr()) }
    expect(0);
    assert_eq!(out[1], -2);
    out[0]
}

#[test]
fn binding_errors_preserve_generic_indexed_and_range_state() {
    for es in [true, false] {
        let _scene = setup(es);
        let p = program(es, false, false);
        let b = allocate(96);
        let first = allocate(96);
        bind_range(0, first, 8, 80);
        expect(0);
        assert_eq!(query(0x8c8f), first);
        for (slot, offset, size) in [(4, 0, 4), (0, 2, 40), (0, 0, 0), (0, -4, 8), (0, 4, -1)] {
            bind_range(slot, b, offset, size);
            expect(INVALID_VALUE);
            assert_eq!(query(0x8c8f), first);
            assert_eq!(indexed64(0x8c8f, 0), i64::from(first));
            assert_eq!((indexed64(0x8c84, 0), indexed64(0x8c85, 0)), (8, 80));
        }
        bind_range(0, b, 4, 41);
        expect(if es { INVALID_VALUE } else { 0 });
        bind_range(0, b, 4, 100);
        expect(if es { 0 } else { INVALID_VALUE });
        assert_eq!(indexed64(0x8c85, 0), if es { 100 } else { 41 });
        let base = gl!(c"glBindBufferBase", extern "C" fn(u32, u32, u32));
        base(BUFFER, 0, b);
        assert_eq!((indexed64(0x8c84, 0), indexed64(0x8c85, 0)), (0, 0));
        begin(0);
        base(BUFFER, 0, 0);
        expect(INVALID_OPERATION);
        gl!(c"glUseProgram", Cap)(p);
        expect(INVALID_OPERATION);
        pause();
        expect(if es { 0 } else { INVALID_OPERATION });
        end();
        expect(0);
        base(BUFFER, 0, 0);
        let absent = if es { 0 } else { -1 };
        assert_eq!(
            (indexed64(0x8c84, 0), indexed64(0x8c85, 0)),
            (absent, absent)
        );
        begin(TRIANGLES);
        expect(INVALID_OPERATION);
        assert_eq!(query(0x8c8f), 0);
        assert_eq!((query(0x8c80), query(0x8c8a), query(0x8c8b)), (4, 64, 4));
    }
}

#[test]
fn generated_and_written_queries_exclude_clear_packets_and_handle_active_deletion() {
    for es in [true, false] {
        let _scene = setup(es);
        let get = gl!(c"glGetQueryObjectuiv", ResultFn);
        let param = gl!(c"glGetQueryiv", unsafe extern "C" fn(u32, u32, *mut i32));
        let is = gl!(c"glIsQuery", extern "C" fn(u32) -> u8);
        let issue = gl!(c"glBeginQuery", Bind);
        let stop = gl!(c"glEndQuery", Cap);
        let delete = gl!(c"glDeleteQueries", unsafe extern "C" fn(i32, *const u32));
        let [a, b] = names(gl!(c"glGenQueries", Generate));
        let mut bits = -1;
        // SAFETY: the output is writable even for the invalid ES query.
        unsafe { param(GENERATED, 0x8864, &mut bits) };
        expect(if es { INVALID_ENUM } else { 0 });
        assert_eq!(bits, if es { -1 } else { 32 });
        assert_eq!(is(a), 0);
        issue(GENERATED, a);
        expect(0);
        assert_eq!(is(a), 1);
        issue(WRITTEN, a);
        expect(INVALID_OPERATION);
        let mut dst = 0xfeedu32;
        // SAFETY: a single output word and a separate immutable name.
        unsafe {
            get(a, 0x8866, &mut dst);
            expect(INVALID_OPERATION);
            assert_eq!(dst, 0xfeed);
            delete(1, &a);
        }
        assert_eq!(is(a), 0);
        issue(GENERATED, b);
        expect(INVALID_OPERATION);
        stop(GENERATED);
        expect(0);
        issue(GENERATED, b);
        draw_mode(2, 0, 3);
        draw_mode(TRIANGLES, 0, 5);
        draw_mode(0, 0, 0);
        assert_eq!(clear_mask(0x4000, 1), 0);
        assert!(!pending());
        stop(GENERATED);
        // SAFETY: one result per query.
        unsafe { get(b, 0x8866, &mut dst) };
        assert_eq!(dst, 4);
        issue(WRITTEN, b);
        expect(INVALID_OPERATION);
        issue(GENERATED, b);
        stop(GENERATED);
        // SAFETY: reusing a name replaces the previous counter.
        unsafe { get(b, 0x8866, &mut dst) };
        assert_eq!(dst, 0);
        expect(0);
    }
}

#[test]
fn overflow_with_no_room_never_submits_even_without_a_device() {
    for es in [false, true] {
        let _scene = setup(es);
        program(es, false, false);
        let b = allocate(4096);
        bind_range(0, b, 12, 116);
        let q = start();
        begin(TRIANGLES);
        draw_mode(5, 0, 6);
        expect(if es { 0x502 } else { 0 });
        end();
        assert_eq!(results(q), [if es { 0 } else { 4 }, 0]);
        assert!(!pending());
        current(|c| {
            let object = lock(&c.objects);
            let store = object.buffers.buffers[&b].as_ref().unwrap();
            let bytes = lock(store);
            assert!(bytes.writes.is_empty() && bytes.data.iter().all(|&v| v == 0));
            Ok(())
        });
    }
}
