//! Assemble actual GL inputs and inspect the state seen by the native
//! raster and feedback backends. Tests do not associate a render file.
use super::*;
use g31_linux::{DepthBias, MAX_LINE_WIDTH, MAX_POINT_SIZE, Primitive};
const LINE_WIDTH: u32 = 0xb21;
const POINT_SIZE: u32 = 0xb11;
const PROGRAM_SIZE: u32 = 0x8642;
const ORIGIN: u32 = 0x8ca0;
const LOWER: u32 = 0x8ca1;
const UPPER: u32 = 0x8ca2;
const OFFSET: u32 = 0x8037;
fn f32_values<const N: usize>(name: u32) -> [f32; N] {
    let get = gl!(c"glGetFloatv", unsafe extern "C" fn(u32, *mut f32));
    let mut dst = [-37.; 6];
    // SAFETY: only supported scalar or range pnames are requested.
    unsafe { get(name, dst.as_mut_ptr().add(1)) }
    expect(0);
    assert_eq!((dst[0], dst[N + 1]), (-37., -37.));
    dst[1..1 + N].try_into().unwrap()
}

#[test]
fn points_lines_and_loops_fetch_only_live_vertices_and_share_capture_order() {
    for es in [true, false] {
        let _scene = setup(es);
        observe();
        program(es, false, true);
        gl!(c"glDisable", Cap)(DISCARD);
        let b = allocate(2048);
        bind_range(0, b, 12, 1600);
        let q = start();
        begin(0);
        draw_mode(0, 7, 1);
        end();
        begin(1);
        draw_mode(1, 6, 2);
        draw_mode(3, 5, 3);
        draw_mode(2, 4, 4);
        end();
        expect(0);
        assert_eq!(results(q), [8, 8]);
        current(|c| {
            let trace = c.inputs.feedback.trace.as_ref().unwrap();
            assert_eq!(trace.len(), 4);
            assert_eq!(c.inputs.operation_count(), 8);
            for (i, count) in [1, 1, 2, 4].into_iter().enumerate() {
                let packet = &c.inputs.pending[i];
                let kind = if i == 0 {
                    Primitive::Points
                } else {
                    Primitive::Lines
                };
                let n = kind.vertices();
                assert_eq!(packet.vertices.len(), count);
                assert_eq!(trace[i].1.len(), n * count);
                assert_eq!(packet.raster.resolve(16, false, false)?.primitive, kind);
                for (record, chunk) in packet.vertices.iter().zip(trace[i].1.chunks_exact(n)) {
                    for (xy, vertex) in record[..n].iter().zip(chunk) {
                        assert_eq!(*xy, vertex.position[..2]);
                    }
                }
            }
            assert_eq!(trace[0].0[0], 12..52);
            assert_eq!(trace[1].0[0], 12..92);
            assert_eq!(trace[2].0[0], 92..252);
            assert_eq!(trace[3].0[0], 252..572);
            assert_eq!(trace[3].1.last().unwrap().position, trace[3].1[0].position);
            Ok(())
        });
        // The VBO ends at vertex seven. A real ninth input must fail.
        draw_mode(1, 7, 2);
        expect(INVALID_OPERATION);
        assert_eq!(current(|c| Ok(c.inputs.operation_count())), 8);
    }
}

#[test]
fn core_and_es_expose_distinct_size_controls_and_preserve_the_requested_width() {
    for es in [true, false] {
        let _scene = setup(es);
        program(es, false, true);
        gl!(c"glDisable", Cap)(DISCARD);
        let line = gl!(c"glLineWidth", extern "C" fn(f32));
        let point = gl!(c"glPointSize", extern "C" fn(f32));
        assert_eq!(f32_values::<2>(0x846e), [1., MAX_LINE_WIDTH]);
        assert_eq!(
            f32_values::<2>(if es { 0x846d } else { 0xb12 }),
            [1., MAX_POINT_SIZE]
        );
        line(3.5);
        for n in [0., -1., f32::NAN] {
            line(n);
            expect(INVALID_VALUE)
        }
        assert_eq!(f32_values::<1>(LINE_WIDTH), [3.5]);
        draw_mode(1, 0, 2);
        line(10000.);
        draw_mode(1, 2, 2);
        assert_eq!(f32_values::<1>(LINE_WIDTH), [10000.]);
        point(5.);
        expect(if es { INVALID_OPERATION } else { 0 });
        if !es {
            point(0.);
            expect(INVALID_VALUE);
            assert_eq!(query(POINT_SIZE), 5);
            assert_eq!(query(ORIGIN), UPPER);
            gl!(c"glPointParameteri", extern "C" fn(u32, i32))(ORIGIN, LOWER as i32);
            assert_eq!(query(ORIGIN), LOWER);
            gl!(c"glPointParameterf", extern "C" fn(u32, f32))(0x8128, 2.25);
            assert_eq!(f32_values::<1>(0x8128), [2.25]);
        }
        draw_mode(0, 7, 1);
        gl!(c"glEnable", Cap)(PROGRAM_SIZE);
        expect(if es { INVALID_ENUM } else { 0 });
        current(|c| {
            let native = |i: usize| c.inputs.pending[i].raster.resolve(16, false, false);
            assert_eq!(native(0)?.primitive_size, 3.5);
            assert_eq!(native(1)?.primitive_size, MAX_LINE_WIDTH);
            assert_eq!(native(2)?.primitive_size, if es { 1. } else { 5. });
            assert_eq!(native(2)?.point_coord_lower_left, !es);
            assert!(!native(2)?.programmable_point_size);
            Ok(())
        });
    }
}

#[test]
fn depth_bias_and_face_culling_are_polygon_state() {
    let _scene = setup(false);
    program(false, false, true);
    gl!(c"glDisable", Cap)(DISCARD);
    let enable = gl!(c"glEnable", Cap);
    enable(0xb44);
    gl!(c"glCullFace", Cap)(0x408);
    gl!(c"glPolygonOffset", extern "C" fn(f32, f32))(-1.25, 3.);
    enable(OFFSET);
    enable(0x2a01);
    enable(0x2a02);
    gl!(c"glProvokingVertex", Cap)(0x8e4d);
    assert_eq!(query(0x8e4f), 0x8e4d);
    assert_eq!(f32_values::<1>(0x8038), [-1.25]);
    assert_eq!(f32_values::<1>(0x2a00), [3.]);
    draw_mode(0, 0, 1);
    draw_mode(1, 1, 2);
    draw_mode(4, 3, 3);
    gl!(c"glDisable", Cap)(OFFSET);
    gl!(c"glProvokingVertex", Cap)(0x8e4e);
    draw_mode(4, 3, 3);
    expect(0);
    current(|c| {
        let items = &c.inputs.pending;
        for p in &items[..2] {
            let native = p.raster.resolve(16, false, true)?;
            assert!(!native.cull_front && !native.cull_back && native.depth_bias.is_none());
            assert!(native.first_provoking);
        }
        let tri = items[2].raster.resolve(16, false, true)?;
        assert!(tri.cull_front && tri.cull_back && tri.first_provoking);
        assert_eq!(
            tri.depth_bias,
            Some(DepthBias {
                factor: -1.25,
                units: 3.,
                clamp: 0.,
            })
        );
        let last = items[3].raster.resolve(16, false, true)?;
        assert!(!last.first_provoking && last.depth_bias.is_none());
        Ok(())
    });
}

const FIXTURE: &str = include_str!("../../../../../egl/tests/primitives.c");
fn fixture_program(es: bool, vertex: &str, fragment: &str) -> u32 {
    let versions = FIXTURE
        .split_once("const char *text[] = {")
        .unwrap()
        .1
        .split_once("es ? ")
        .unwrap()
        .1
        .split_once(',')
        .unwrap()
        .0;
    let (gles, core) = versions.split_once(" : ").unwrap();
    let version = if es { gles } else { core };
    let flat = vertex == "flat_vertex";
    let stages = super::super::mrt::named_stages(FIXTURE, version, vertex, fragment);
    let p = link_with_bindings(stages, |p| {
        let select = gl!(
            c"glTransformFeedbackVaryings",
            unsafe extern "C" fn(u32, i32, *const *const c_char, u32)
        );
        let vars = [c"gl_Position", c"gl_PointSize", c"tint"].map(|name| name.as_ptr());
        // SAFETY: all three names are static NUL-terminated strings.
        unsafe { select(p, if flat { 3 } else { 2 }, vars.as_ptr(), 0x8c8c) }
    });
    gl!(c"glUseProgram", Cap)(p);
    let get = gl!(
        c"glGetUniformLocation",
        unsafe extern "C" fn(u32, *const c_char) -> i32
    );
    // SAFETY: the shader declares one float scale.
    let loc = unsafe { get(p, c"scale".as_ptr()) };
    assert!(loc >= 0);
    gl!(c"glUniform1f", extern "C" fn(i32, f32))(loc, 2.);
    current(|c| {
        let p = c.feedback_program()?;
        assert_eq!(
            p.feedback().unwrap().strides(),
            [if flat { 36 } else { 20 }]
        );
        assert_eq!(p.flat_mask(), u16::from(flat));
        assert!(p.writes_point_size());
        assert_eq!(p.reads_point_coord(), fragment == "point_fragment");
        Ok(())
    });
    expect(0);
    p
}
fn fixture_positions() {
    let v = FIXTURE
        .split_once("const GLfloat positions[][3] = {")
        .unwrap()
        .1
        .split_once("};")
        .unwrap()
        .0
        .split([',', '{', '}'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.trim_end_matches('f').parse().unwrap())
        .collect::<Vec<f32>>();
    assert_eq!(v.len(), 12);
    let data = gl!(
        c"glBufferData",
        unsafe extern "C" fn(u32, isize, *const c_void, u32)
    );
    let pointer = gl!(
        c"glVertexAttribPointer",
        unsafe extern "C" fn(u32, i32, u32, u8, i32, *const c_void)
    );
    // SAFETY: scene has a VBO and VAO. Supply exactly four vec3s.
    unsafe {
        data(ARRAY, 48, v.as_ptr().cast(), 0x88e4);
        pointer(0, 3, 0x1406, 0, 0, null());
    }
    gl!(c"glViewport", Rectangle)(0, 0, 32, 32);
    gl!(c"glDisable", Cap)(DISCARD);
    observe();
}
#[test]
fn packaged_shaders_keep_per_vertex_sizes_and_clip_coordinates_on_points_and_lines() {
    for es in [true, false] {
        let _scene = setup(es);
        fixture_positions();
        let point = fixture_program(es, "vertex", "point_fragment");
        let line = fixture_program(es, "vertex", "line_fragment");
        let b = allocate(256);
        bind_range(0, b, 12, 228);
        gl!(c"glUseProgram", Cap)(point);
        if !es {
            gl!(c"glEnable", Cap)(PROGRAM_SIZE)
        }
        let q = start();
        begin(0);
        draw_mode(0, 0, 4);
        end();
        assert_eq!(results(q), [4, 4]);
        if !es {
            gl!(c"glDisable", Cap)(PROGRAM_SIZE);
            gl!(c"glPointSize", extern "C" fn(f32))(3.);
            let q = start();
            begin(0);
            draw_mode(0, 0, 4);
            end();
            assert_eq!(results(q), [4, 4]);
        }
        gl!(c"glUseProgram", Cap)(line);
        gl!(c"glLineWidth", extern "C" fn(f32))(3.);
        let q = start();
        begin(1);
        draw_mode(2, 0, 4);
        end();
        assert_eq!(results(q), [4, 4]);
        current(|c| {
            let t = c.inputs.feedback.trace.as_ref().unwrap();
            assert_eq!(t[0].0[0], 12..92);
            assert_eq!(t.last().unwrap().0[0], 12..172);
            if !es {
                assert_eq!(t[0].1, t[1].1);
                assert_eq!(t[0].2, t[1].2);
            }
            assert_eq!(
                t[0].1.iter().map(|v| v.position[2]).collect::<Vec<_>>(),
                [2., 3., 1., 4.]
            );
            let first = &c.inputs.pending[0];
            assert_eq!(first.position_z.as_ref().unwrap()[3][0], 4.);
            let p = first.raster.resolve(32, true, false)?;
            assert!(p.programmable_point_size);
            if !es {
                let fixed = c.inputs.pending[1].raster.resolve(32, true, false)?;
                assert_eq!(fixed.primitive_size, 3.);
                assert!(!fixed.programmable_point_size);
            }
            let lines = c.inputs.pending.last().unwrap();
            let l = lines.raster.resolve(32, true, false)?;
            assert_eq!((l.primitive, l.primitive_size), (Primitive::Lines, 3.));
            assert!(!l.programmable_point_size);
            assert_eq!(lines.position_z.as_ref().unwrap()[3], [4., 2., 0.]);
            Ok(())
        });
    }
}

#[test]
fn first_vertex_rotations_are_raster_only_across_restarts_and_instances() {
    let _scene = setup(false);
    fixture_positions();
    fixture_program(false, "flat_vertex", "flat_fragment");
    let [ebo] = names(gl!(c"glGenBuffers", Generate));
    gl!(c"glBindBuffer", Bind)(ELEMENT, ebo);
    let indices = [0u8, 1, 3, 2, 99, 1, 3, 2];
    let upload = gl!(
        c"glBufferData",
        unsafe extern "C" fn(u32, isize, *const c_void, u32)
    );
    // SAFETY: the VBO has four entries and the EBO contains eight bytes.
    unsafe { upload(ELEMENT, 8, indices.as_ptr().cast(), 0x88e4) }
    gl!(c"glPrimitiveRestartIndex", Cap)(99);
    gl!(c"glEnable", Cap)(0x8f9d);
    bind_range(0, allocate(2048), 12, 36 * 48);
    let issue = gl!(
        c"glDrawElementsInstanced",
        unsafe extern "C" fn(u32, i32, u32, *const c_void, i32)
    );
    let q = start();
    begin(TRIANGLES);
    for convention in [0x8e4e, 0x8e4d] {
        gl!(c"glProvokingVertex", Cap)(convention);
        // SAFETY: offset zero in the currently bound EBO.
        unsafe { issue(5, 8, 0x1401, null(), 2) }
        draw_mode(6, 0, 4);
    }
    end();
    assert_eq!(results(q), [16, 16]);
    current(|c| {
        let packets = &c.inputs.pending;
        let t = c.inputs.feedback.trace.as_ref().unwrap();
        assert_eq!(packets.len(), 4);
        for (a, b) in [(0, 2), (1, 3)] {
            assert_eq!(t[a].1, t[b].1);
            assert_eq!(t[a].2, t[b].2);
            assert!(!packets[a].raster.resolve(32, true, false)?.first_provoking);
            assert!(packets[b].raster.resolve(32, true, false)?.first_provoking);
        }
        // Each source vertex has a unique Z. Verify the same cyclic
        // permutation on every stream, with parity reset at each marker.
        for (i, want) in [
            [[2., 3., 4.], [4., 3., 1.], [3., 4., 1.]].repeat(2),
            vec![[2., 3., 1.], [2., 1., 4.]],
            [[2., 3., 4.], [3., 1., 4.], [3., 4., 1.]].repeat(2),
            vec![[3., 1., 2.], [1., 4., 2.]],
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(packets[i].position_z.as_deref(), Some(want.as_slice()));
            for (xy, z) in packets[i].vertices.iter().zip(want) {
                for (pos, component) in xy.iter().zip(z) {
                    let expected = t[i].1.iter().find(|v| v.position[2] == component).unwrap();
                    assert_eq!(*pos, expected.position[..2]);
                }
            }
        }
        Ok(())
    });
}

#[test]
fn point_and_line_state_queries_respect_scalar_and_vector_output_spans() {
    let _scene = setup(false);
    let mut integer = [-5; 4];
    let mut wide = [-5; 4];
    let mut flags = [4; 4];
    let get = gl!(c"glGetIntegerv", unsafe extern "C" fn(u32, *mut i32));
    let get64 = gl!(c"glGetInteger64v", unsafe extern "C" fn(u32, *mut i64));
    let yes = gl!(c"glGetBooleanv", unsafe extern "C" fn(u32, *mut u8));
    let param = gl!(c"glPointParameteriv", unsafe extern "C" fn(u32, *const i32));
    // SAFETY: two writable values between two guards. The rejected
    // parameter call must not touch its null argument.
    unsafe {
        get(0x846e, integer.as_mut_ptr().add(1));
        get64(0xb12, wide.as_mut_ptr().add(1));
        yes(0xb12, flags.as_mut_ptr().add(1));
        param(ORIGIN, &(LOWER as i32));
        expect(0);
        param(0, null());
        expect(INVALID_ENUM);
    }
    assert_eq!(integer, [-5, 1, MAX_LINE_WIDTH as i32, -5]);
    assert_eq!(wide, [-5, 1, MAX_POINT_SIZE as i64, -5]);
    assert_eq!(flags, [4, 1, 1, 4]);
    assert_eq!(query(ORIGIN), LOWER);
}

#[test]
fn staged_depth_program_separates_polygon_bias_from_point_and_line_state() {
    for es in [false, true] {
        let scene = setup(es);
        fixture_positions();
        let program = fixture_program(es, "depth_vertex", "line_fragment");
        gl!(c"glBindFramebuffer", Bind)(FBO, scene.fb[MS]);
        gl!(c"glEnable", Cap)(0xb71);
        gl!(c"glDepthFunc", Cap)(0x201);
        gl!(c"glDepthMask", extern "C" fn(u8))(1);
        if !es {
            gl!(c"glEnable", Cap)(PROGRAM_SIZE)
        }
        let get = gl!(
            c"glGetUniformLocation",
            unsafe extern "C" fn(u32, *const c_char) -> i32
        );
        // SAFETY: the linked line fragment program declares this uniform.
        let ink = unsafe { get(program, c"ink".as_ptr()) };
        assert!(ink >= 0);
        let set = gl!(c"glPolygonOffset", extern "C" fn(f32, f32));
        gl!(c"glEnable", Cap)(OFFSET);
        for (factor, units) in [(-2., 128.), (1., -128.)] {
            set(factor, units);
            gl!(c"glUniform4f", extern "C" fn(i32, f32, f32, f32, f32))(ink, 1., 0., 0., 1.);
            draw_mode(4, 0, 3);
            draw_mode(0, 2, 1);
            draw_mode(1, 2, 2);
        }
        expect(0);
        current(|c| {
            assert_eq!(c.frames.samples()?, 4);
            assert_eq!(c.inputs.pending.len(), 6);
            for (i, p) in c.inputs.pending.iter().enumerate() {
                let mut state = p.raster.resolve(16, false, true)?;
                p.raster.samples.apply(&mut state, 4);
                assert_eq!(state.depth.unwrap().compare, Compare::Less);
                assert!(state.depth.unwrap().write);
                let (factor, units) = if i < 3 { (-2., 128.) } else { (1., -128.) };
                assert_eq!(
                    state.depth_bias,
                    (i % 3 == 0).then_some(DepthBias {
                        factor,
                        units,
                        clamp: 0.
                    })
                );
                assert_eq!(state.programmable_point_size, i % 3 == 1);
            }
            Ok(())
        });
    }
}
