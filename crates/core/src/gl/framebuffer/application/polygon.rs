//! The public program exercises binding state through the real GL command
//! table. The corresponding kernel bytecode is tested in g31-compiler.
use super::*;
use g31_linux::Primitive;
const MODE: u32 = 0xb40;
const BOTH: u32 = 0x408;
const POINT: u32 = 0x1b00;
const LINE: u32 = 0x1b01;
const FILL: u32 = 0x1b02;
const SOURCE: &str = include_str!("../../../../../egl/tests/polygon.c");
fn select(face: u32, mode: u32) {
    gl!(c"glPolygonMode", Bind)(face, mode)
}
fn modes() -> [u32; 2] {
    let mut values = [-1; 4];
    let get = gl!(c"glGetIntegerv", unsafe extern "C" fn(u32, *mut i32));
    // SAFETY: GL_POLYGON_MODE has two components.
    unsafe { get(MODE, values.as_mut_ptr().add(1)) }
    expect(0);
    assert_eq!([values[0], values[3]], [-1; 2]);
    [values[1] as u32, values[2] as u32]
}
fn load(fragment: &str) -> u32 {
    let version = SOURCE
        .split_once("const char *text[] = {")
        .unwrap()
        .1
        .split_once(',')
        .unwrap()
        .0;
    let stages = super::super::mrt::named_stages(SOURCE, version, "vertex", fragment);
    let p = link_with_bindings(stages, |p| {
        let set = gl!(
            c"glTransformFeedbackVaryings",
            unsafe extern "C" fn(u32, i32, *const *const c_char, u32)
        );
        let names = [c"gl_Position", c"tint", c"gl_PointSize"].map(|s| s.as_ptr());
        // SAFETY: every string and the complete array are live here.
        unsafe { set(p, 3, names.as_ptr(), 0x8c8c) }
    });
    gl!(c"glUseProgram", Cap)(p);
    let data = gl!(
        c"glBufferData",
        unsafe extern "C" fn(u32, isize, *const c_void, u32)
    );
    let pointer = gl!(
        c"glVertexAttribPointer",
        unsafe extern "C" fn(u32, i32, u32, u8, i32, *const c_void)
    );
    let points = SOURCE
        .split_once("static const Corner triangle[] = {")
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
    assert_eq!(points.len(), 12);
    // SAFETY: the device-less scene has a VBO and only position enabled.
    unsafe {
        data(ARRAY, 48, points.as_ptr().cast(), 0x88e8);
        pointer(0, 4, 0x1406, 0, 0, null());
    }
    gl!(c"glViewport", Rectangle)(0, 0, 64, 64);
    gl!(c"glDisable", Cap)(DISCARD);
    let get = gl!(
        c"glGetUniformLocation",
        unsafe extern "C" fn(u32, *const c_char) -> i32
    );
    for (name, v) in [(c"width", 7.), (c"limit", 0.25)] {
        // SAFETY: both are terminated strings in the fixture's vertex stage.
        let loc = unsafe { get(p, name.as_ptr()) };
        assert!(loc >= 0);
        gl!(c"glUniform1f", extern "C" fn(i32, f32))(loc, v);
    }
    expect(0);
    p
}
#[test]
fn clipping_and_boundary_expansion_leave_user_feedback_counts_and_program_unchanged() {
    let _s = setup(false);
    let p = load("fragment");
    observe();
    assert_eq!(modes(), [FILL, FILL]);
    select(0x404, LINE);
    expect(INVALID_ENUM);
    select(BOTH, 0);
    expect(INVALID_ENUM);
    assert_eq!(modes(), [FILL, FILL]);
    bind_range(0, allocate(512), 12, 384);
    let enable = gl!(c"glEnable", Cap);
    enable(0x3000);
    enable(0x8642);
    enable(0xb44);
    gl!(c"glPolygonOffset", extern "C" fn(f32, f32))(1., 32.);
    enable(0x2a02);
    gl!(c"glDepthRangef", extern "C" fn(f32, f32))(0.75, 0.25);
    gl!(c"glLineWidth", extern "C" fn(f32))(3.);
    let ids = start();
    begin(TRIANGLES);
    for mode in [LINE, POINT, FILL] {
        select(BOTH, mode);
        assert_eq!(modes(), [mode; 2]);
        draw(3);
    }
    end();
    expect(0);
    assert_eq!(results(ids), [3, 3]);
    gl!(c"glUseProgram", Cap)(0);
    gl!(c"glDeleteProgram", Cap)(p);
    current(|c| {
        assert_eq!(c.inputs.operation_count(), 3);
        let log = c.inputs.feedback.trace.as_ref().unwrap();
        assert_eq!(log.len(), 3);
        for (i, packet) in c.inputs.pending.iter().enumerate() {
            assert_eq!(log[i].0[0], 12 + 108 * i..120 + 108 * i);
            assert_eq!(log[i].1, log[0].1);
            assert_eq!(packet.state.program.feedback().unwrap().strides(), [36]);
            let poly = packet.state.program.polygon().unwrap();
            assert_eq!(poly.clip_mask(), 1);
            assert_eq!(poly.flat_mask(), 1);
            assert_eq!((poly.raw_stride(), poly.raster_stride()), (64, 48));
            assert_eq!(poly.capture().feedback().unwrap().strides(), [64]);
            assert_eq!(poly.raster().clip_distance_mask(), 0);
            let source = packet.raster.resolve(64, false, true)?;
            let (pass, params) = packet.raster.polygon_pass(source, 0, [64; 2], true);
            if i < 2 {
                let params = params.unwrap();
                assert_eq!(params.viewport, [64; 2]);
                assert!(params.front_ccw && params.cull_back && !params.cull_front);
                assert_eq!(params.depth_range, [0.75, 0.25]);
                assert_eq!(
                    (params.factor, params.units),
                    if i == 0 { (1., 32.) } else { (0., 0.) }
                );
                assert_eq!(pass.depth_range, [0., 1.]);
                assert!(!pass.cull_front && !pass.cull_back && pass.depth_bias.is_none());
                assert_eq!(
                    pass.primitive,
                    if i == 0 {
                        Primitive::Lines
                    } else {
                        Primitive::Points
                    }
                );
                assert_eq!(pass.programmable_point_size, i == 1);
                if i == 0 {
                    assert_eq!(pass.primitive_size, 3.)
                }
            } else {
                assert!(params.is_none());
                assert_eq!(pass.primitive, Primitive::Triangles);
                assert_eq!(pass.depth_range, [0.75, 0.25]);
            }
        }
        Ok(())
    });
    expect(0);
}

#[test]
fn expanded_output_is_charged_by_page_for_each_bounded_slice() {
    let _s = setup(false);
    load("fragment");
    select(BOTH, LINE);
    gl!(c"glEnable", Cap)(0x3000);
    let ids = start();
    gl!(c"glDrawArraysInstanced", extern "C" fn(u32, i32, i32, i32))(TRIANGLES, 0, 3, 8192);
    expect(0);
    assert_eq!(results(ids), [8192, 0]);
    current(|c| {
        assert_eq!(c.inputs.pending.len(), 1);
        let packet = &c.inputs.pending[0];
        assert_eq!(packet.vertices.len(), 8192);
        // A 4 MiB slice holds 3640 triangles with three 64-byte raw
        // corners and ten pairs of 48-byte output vertices per triangle.
        let budget = |page| polygon::Budget::default().with_packet(packet, page);
        let usage = budget(4096)?;
        assert_eq!(usage.blocks, [3, 0]);
        assert_eq!(usage.scratch, 3 * 3640 * size_of::<g31_linux::Vertex>());
        assert!(usage.host_bytes() > usage.scratch);
        let twice = usage.with_packet(packet, 4096)?;
        assert_eq!(twice.blocks, [6, 0]);
        assert_eq!(twice.scratch, usage.scratch);
        assert_eq!(twice.output, 2 * usage.output);
        assert_eq!(twice.host_bytes(), 2 * usage.host_bytes() - usage.scratch);
        for page in [4096, 16384, 65536] {
            let rounded = |n: usize| (n * 960).next_multiple_of(page);
            assert_eq!(budget(page)?.output, 2 * rounded(3640) + rounded(912));
        }
        assert_eq!(budget(32 << 20), Err(OUT_OF_MEMORY));
        Ok(())
    });
    expect(0);
}

#[test]
fn es_has_no_polygon_mode_or_two_sided_polygon_state() {
    let _s = setup(true);
    select(BOTH, LINE);
    expect(INVALID_OPERATION);
    let get = gl!(c"glGetIntegerv", unsafe extern "C" fn(u32, *mut i32));
    let mut guarded = [-1; 2];
    // SAFETY: two writable components even if a query were accepted.
    unsafe { get(MODE, guarded.as_mut_ptr()) }
    expect(INVALID_ENUM);
    assert_eq!(guarded, [-1; 2]);
}

#[test]
fn ids_ignore_restart_and_generated_edges_but_follow_the_source_instance() {
    let _s = setup(false);
    load("id_fragment");
    let [ebo] = names(gl!(c"glGenBuffers", Generate));
    gl!(c"glBindBuffer", Bind)(ELEMENT, ebo);
    let data = gl!(
        c"glBufferData",
        unsafe extern "C" fn(u32, isize, *const c_void, u32)
    );
    let issue = gl!(
        c"glDrawElementsInstanced",
        unsafe extern "C" fn(u32, i32, u32, *const c_void, i32)
    );
    let indices = [0u8, 2, 1, 17, 0, 1, 2];
    // SAFETY: both complete triangles have indices in range [0,2].
    unsafe { data(ELEMENT, 7, indices.as_ptr().cast(), 0x88e4) };
    gl!(c"glPrimitiveRestartIndex", Cap)(17);
    let enable = gl!(c"glEnable", Cap);
    enable(0x8f9d);
    enable(0xb44);
    enable(0x3000);
    let ids = start();
    for mode in [POINT, LINE, FILL] {
        select(BOTH, mode);
        // SAFETY: zero offset in the bound seven-byte EBO.
        unsafe { issue(TRIANGLES, 7, 0x1401, null(), 2) }
    }
    assert_eq!(results(ids), [12, 0]);
    current(|c| {
        for (i, p) in c.inputs.pending.iter().enumerate() {
            let source = &p.state.program;
            let fs = if i < 2 {
                source.polygon().unwrap().raster()
            } else {
                source
            };
            assert!(fs.reads_primitive_id());
            let base = p.raster.resolve(64, false, true)?;
            for v in 0..4 {
                let (native, expanded) =
                    crate::gl::vertex::polygon::state_for(p, base, v, 0, [64; 2], true).unwrap();
                assert_eq!(native.primitive_id, v as u32 % 2);
                assert_eq!(native.instance_id, v as u32 / 2);
                assert_eq!(expanded, i < 2);
                let words = fs
                    .push_for_primitive(
                        Stage::Fragment,
                        [64; 2],
                        &p.state.values,
                        native.primitive_id,
                    )
                    .unwrap();
                let other = fs
                    .push_for_primitive(
                        Stage::Fragment,
                        [64; 2],
                        &p.state.values,
                        1 - native.primitive_id,
                    )
                    .unwrap();
                assert_ne!(words, other);
            }
        }
        Ok(())
    });
}

#[test]
fn shared_lists_preserve_original_quad_edges_and_distinct_face_modes() {
    // SAFETY: this test owns one desktop compatibility binding.
    let ctx = unsafe { (api().create)(g31_abi::DESKTOP_COMPAT, null_mut()) };
    assert!(!ctx.is_null() && unsafe { (api().bind)(ctx) });
    gl!(c"glNewList", Bind)(1, 0x1300);
    select(0x404, LINE);
    select(0x405, POINT);
    gl!(c"glBegin", Cap)(7);
    let vertex = gl!(c"glVertex2f", extern "C" fn(f32, f32));
    let edge = gl!(c"glEdgeFlag", extern "C" fn(u8));
    edge(0);
    vertex(-1., -1.);
    edge(1);
    vertex(1., -1.);
    vertex(1., 1.);
    vertex(-1., 1.);
    gl!(c"glEnd", NoArgs)();
    gl!(c"glEndList", NoArgs)();
    expect(0);
    assert_eq!(modes(), [FILL, FILL]);
    gl!(c"glCallList", Cap)(1);
    expect(0);
    assert_eq!(modes(), [LINE, POINT]);
    current(|c| {
        assert_eq!(c.inputs.operation_count(), 4);
        assert_eq!(c.inputs.pending.len(), 2);
        for (p, want) in c.inputs.pending.iter().zip([4, 3]) {
            let crate::gl::vertex::polygon::Edges::Uniform(mask) = p.edges else {
                panic!()
            };
            assert_eq!(mask, want);
            let native = p.raster.resolve(64, true, true)?;
            for (side, primitive) in [Primitive::Lines, Primitive::Points]
                .into_iter()
                .enumerate()
            {
                let (pass, params) = p.raster.polygon_pass(native, side, [64; 2], true);
                assert_eq!(pass.primitive, primitive);
                let params = params.unwrap();
                assert_eq!(
                    (params.cull_front, params.cull_back),
                    (side == 1, side == 0)
                );
                assert!(p.state.program.polygon().is_some());
            }
        }
        Ok(())
    });
    // SAFETY: release only the test-owned context.
    unsafe {
        assert!((api().unbind)(ctx));
        (api().destroy)(ctx)
    }
}
