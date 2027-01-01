//! Replay the application's actual shaders and calls without a GPU. Check
//! every word passed to the vertex and fragment programs after all four
//! draws have been recorded and the source binding has been deleted.
use super::*;

mod clauses {
    include!("../../../../../compiler/tests/graphics/clauses.rs");
}

const CODE: &str = include_str!("../../../../../egl/tests/uniforms.c");
const UBO: u32 = 0x8a11;
const POINT: u32 = 2;
const OTHER: u32 = 5;
type Data = unsafe extern "C" fn(u32, isize, *const c_void, u32);
type Assign = extern "C" fn(u32, u32, u32);

fn text(key: &str, which: usize) -> String {
    let tail = CODE.split_once(key).unwrap().1;
    let body = if key.ends_with("block[] =") {
        tail.split_once("\";").unwrap().0.to_owned() + "\""
    } else {
        tail.split_once("};").unwrap().0.to_string()
    };
    let mut parts = vec![String::new()];
    for (n, s) in body.split('"').enumerate() {
        if n % 2 == 1 {
            parts.last_mut().unwrap().push_str(&s.replace("\\n", "\n"));
        } else if s.contains(',') {
            parts.push(String::new());
        }
    }
    parts.swap_remove(which)
}

fn compile(profile: usize) -> u32 {
    let plain = usize::from(profile == 2);
    let header =
        text("version[] = {", profile) + &text("block[] =", 0) + &text("instance[] = {", plain);
    let sources = ["vertex[] = {", "fragment[] = {"].map(|key| {
        [
            CString::new(header.as_str()).unwrap(),
            CString::new(text(key, plain)).unwrap(),
        ]
    });
    link_with_bindings(sources, |p| {
        if plain != 0 {
            let bind = gl!(
                c"glBindAttribLocation",
                unsafe extern "C" fn(u32, u32, *const c_char)
            );
            // SAFETY: the shader uses this exact zero-terminated identifier.
            unsafe { bind(p, 0, c"position".as_ptr()) };
        }
    })
}

fn tile(i: usize) -> [f32; 20] {
    let mut words = [-37.; 20];
    (words[0], words[1], words[4], words[5]) = if i & 1 == 0 {
        (0., 0.25, -0.5, 0.)
    } else {
        (0.25, 0., 0., 0.5)
    };
    words[8] = if i & 1 == 0 { -0.5 } else { 0.5 };
    words[9] = if i & 2 == 0 { -0.5 } else { 0.5 };
    words[10] = 2.;
    words[16..].copy_from_slice(
        &[
            [0.5, 0., 0., 1.],
            [0., 0.75, 0., 0.5],
            [0., 0., 0.5, 1.],
            [0.25, 1., 0., 0.75],
        ][i],
    );
    words
}

fn upload(target: u32, bytes: &[f32]) {
    let data = gl!(c"glBufferData", Data);
    // SAFETY: complete packed array and exact byte count.
    unsafe {
        data(
            target,
            size_of_val(bytes) as isize,
            bytes.as_ptr().cast(),
            0x88e8,
        )
    };
}

fn prepare(profile: usize) -> (u32, u32, i32, [u32; 2]) {
    let p = compile(profile);
    gl!(c"glUseProgram", extern "C" fn(u32))(p);
    let index = gl!(
        c"glGetUniformBlockIndex",
        unsafe extern "C" fn(u32, *const c_char) -> u32
    );
    let loc = gl!(
        c"glGetUniformLocation",
        unsafe extern "C" fn(u32, *const c_char) -> i32
    );
    // SAFETY: static C strings.
    let (block, bias) = unsafe { (index(p, c"Scene".as_ptr()), loc(p, c"bias".as_ptr())) };
    assert_eq!((block, bias), (0, 0));
    let [vao] = names(gl!(c"glGenVertexArrays", Generate));
    gl!(c"glBindVertexArray", extern "C" fn(u32))(vao);
    let [vbo, a, b] = names(gl!(c"glGenBuffers", Generate));
    gl!(c"glBindBuffer", Bind)(ARRAY, vbo);
    upload(
        ARRAY,
        &[-1., -0.5, 1., -0.5, -1., 0.5, -1., 0.5, 1., -0.5, 1., 0.5],
    );
    let pointer = gl!(
        c"glVertexAttribPointer",
        unsafe extern "C" fn(u32, i32, u32, u8, i32, *const c_void)
    );
    // SAFETY: offset zero into the complete vertex buffer.
    unsafe { pointer(0, 2, 0x1406, 0, 8, null()) };
    gl!(c"glEnableVertexAttribArray", extern "C" fn(u32))(0);
    gl!(c"glViewport", Rectangle)(0, 0, SIDE, SIDE);
    (api().configure)(16, 16, false);
    expect(0);
    (p, block, bias, [a, b])
}

fn session(profile: usize, run: impl FnOnce()) {
    // SAFETY: a fresh unassociated context retained for this thread.
    unsafe {
        let ctx = (api().create)(
            [0x30a2, 0x30a0, g31_abi::DESKTOP_COMPAT][profile],
            null_mut(),
        );
        assert!(!ctx.is_null() && (api().bind)(ctx));
        run();
        assert!((api().unbind)(ctx));
        (api().destroy)(ctx);
    }
}

// Exercise the exact program bytes and arguments captured at glDrawArrays.
// The test-only model implements center coverage for this fixture's flat
// opaque quads. The production driver never invokes a CPU rasterizer.
fn verify_image(packets: &[Packet], expected: impl Fn(usize, usize) -> [u8; 4]) {
    let mut target = [[None; 16]; 16];
    for packet in packets {
        let record = &packet.state;
        let (vs, fs) = record
            .program
            .code()
            .split_at(record.program.fragment_entry());
        let push = |stage| {
            record
                .program
                .push(stage, [16, 16], &record.values)
                .unwrap()
        };
        let vp = push(Stage::Vertex);
        let fp = push(Stage::Fragment);
        let pixel = clauses::model(fs, &fp, [0.; 4])[0].unwrap().map(|v| {
            assert!((0.0..=1.0).contains(&v));
            (v * 255.).round() as u8
        });
        for tri in &packet.vertices {
            let corners = tri.map(|[x, y]| {
                let [u, v, z, w] = clauses::model(vs, &vp, [x, y, 0., 1.])[0].unwrap();
                assert_eq!([z, w], [0.5, 1.]);
                assert!(u.is_finite() && v.is_finite());
                [u, v]
            });
            for (y, row) in target.iter_mut().enumerate() {
                for (x, slot) in row.iter_mut().enumerate() {
                    let inside = (0..3).all(|i| {
                        let [a, b] = corners[i];
                        let [c, d] = corners[(i + 1) % 3];
                        let (dx, dy) = (c - a, d - b);
                        let edge = dx * (y as f32 + 0.5 - b) - dy * (x as f32 + 0.5 - a);
                        edge > 0. || edge == 0. && (dy > 0. || dy == 0. && dx < 0.)
                    });
                    if inside {
                        assert!(slot.replace(pixel).is_none(), "overlap at {x},{y}");
                    }
                }
            }
        }
    }
    for (y, row) in target.iter().enumerate() {
        for (x, pixel) in row.iter().enumerate() {
            assert_eq!(*pixel, Some(expected(x, y)), "pixel {x},{y}");
        }
    }
}

fn recorded() -> Recorded {
    current(|c| c.record().map(Some)).expect("complete uniform sources")
}
fn records_tile(record: &Recorded, i: usize) {
    let expected = tile(i);
    let layout = record.program.blocks();
    assert_eq!(layout.words.len(), 11);
    for (word, actual) in layout.words.iter().zip(&record.values[4..]) {
        assert_eq!(
            actual.to_bits(),
            expected[word.offset as usize / 4].to_bits()
        );
    }
}

#[test]
fn binding_points_belong_to_the_link_but_buffer_ranges_belong_to_the_context() {
    let gl = api();
    let bind = gl!(c"glBindBuffer", Bind);
    let base = gl!(c"glBindBufferBase", Assign);
    let assign = gl!(c"glUniformBlockBinding", Assign);
    let use_program = gl!(c"glUseProgram", extern "C" fn(u32));
    let relink = gl!(c"glLinkProgram", extern "C" fn(u32));
    let detach = gl!(c"glDetachShader", extern "C" fn(u32, u32));
    let populate = |at: u32, tile_id: usize| {
        let [name] = names(gl!(c"glGenBuffers", Generate));
        bind(UBO, name);
        upload(UBO, &tile(tile_id));
        base(UBO, at, name);
    };
    // SAFETY: handles remain live through every bind and the shader
    // name remains attached until the explicit detach below.
    unsafe {
        let a = (gl.create)(0x30a0, null_mut());
        let b = (gl.create)(0x30a0, a);
        assert!(!a.is_null() && !b.is_null() && (gl.bind)(a));
        let p = compile(1);
        use_program(p);
        populate(0, 0);
        populate(POINT, 1);
        assign(p, 0, POINT);
        let first = recorded();
        records_tile(&first, 1);
        assert!((gl.bind)(b));
        use_program(p);
        populate(0, 2);
        populate(POINT, 3);
        records_tile(&recorded(), 3);
        assign(p, 0, 0);
        records_tile(&recorded(), 2);
        assert!((gl.bind)(a));
        records_tile(&recorded(), 0);
        assign(p, 0, POINT);
        relink(p);
        expect(0);
        let replacement = recorded();
        records_tile(&replacement, 0);
        assert!(!Arc::ptr_eq(&first.program, &replacement.program));
        assert!((gl.bind)(b));
        let previous = recorded();
        records_tile(&previous, 3);
        assert!(Arc::ptr_eq(&first.program, &previous.program));
        use_program(p);
        records_tile(&recorded(), 2);
        let shader = current(|c| Ok(lock(&c.objects).program(p)?.shaders()[0]));
        detach(p, shader);
        relink(p);
        expect(0);
        assert!(!current(|c| Ok(lock(&c.objects).program(p)?.linked())));
        records_tile(&recorded(), 2);
        use_program(p);
        expect(INVALID_OPERATION);
        records_tile(&recorded(), 2);
        records_tile(&first, 1);
        assert!((gl.unbind)(b));
        (gl.destroy)(a);
        (gl.destroy)(b);
    }
}

#[test]
fn two_blocks_can_overlap_one_store_and_diverge_on_the_next_draw() {
    session(1, || {
        let (_, _, _, [a, b]) = prepare(1);
        let sources=[
            "layout(location=0) in vec2 position;layout(std140,binding=3) uniform Transform {vec2 shift;} transform;void main(){gl_Position=vec4(position+transform.shift,0.,1.);}",
            "layout(std140,binding=3) uniform Theme {vec4 tint;} theme;layout(location=0) out vec4 result;void main(){result=theme.tint;}",
        ].map(|src|[CString::new("#version 320 es\nprecision highp float;\n").unwrap(),CString::new(src).unwrap()]);
        let p = link_program(sources);
        gl!(c"glUseProgram", extern "C" fn(u32))(p);
        let bind = gl!(c"glBindBuffer", Bind);
        let assign = gl!(c"glUniformBlockBinding", Assign);
        let range = gl!(
            c"glBindBufferRange",
            extern "C" fn(u32, u32, u32, isize, isize)
        );
        let base = gl!(c"glBindBufferBase", Assign);
        let draw = gl!(c"glDrawArrays", extern "C" fn(u32, i32, i32));
        let table = theme_index(p);
        let first = [0.25, 0.75, 0.5, 1.];
        let second = [1., 0., 1., 0.5];
        let third = [0., 1., 0.25, 1.];
        bind(UBO, a);
        upload(UBO, &[first, second].concat());
        range(UBO, 3, a, 0, 16);
        range(UBO, 7, a, 16, 16);
        draw(4, 0, 6);
        assign(p, table, 7);
        draw(4, 0, 6);
        expect(0);
        // The last component is not there any more.
        range(UBO, 7, a, 16, 12);
        draw(4, 0, 6);
        expect(0);
        let cut = [1., 0., 1., 0.];
        bind(UBO, b);
        upload(UBO, &third);
        base(UBO, 7, b);
        draw(4, 0, 6);
        expect(0);
        current(|c| {
            let tints = [first, second, cut, third];
            assert_eq!(c.inputs.pending.len(), tints.len());
            for (record, tint) in c.inputs.pending.iter().zip(tints) {
                let blocks = record.state.program.blocks();
                assert_eq!(blocks.blocks.len(), 2);
                assert_eq!(blocks.words.len(), 6);
                assert_eq!(record.state.values.len(), 6);
                for (word, &actual) in blocks.words.iter().zip(&record.state.values) {
                    let src = if word.block == table as usize {
                        tint
                    } else {
                        first
                    };
                    assert_eq!(actual, src[word.offset as usize / 4]);
                }
            }
            Ok(())
        });
        gl!(c"glLinkProgram", extern "C" fn(u32))(p);
        let binding = gl!(
            c"glGetActiveUniformBlockiv",
            unsafe extern "C" fn(u32, u32, u32, *mut i32)
        );
        let mut point = -1;
        // SAFETY: the block query writes one GLint.
        unsafe { binding(p, theme_index(p), 0x8a3f, &mut point) };
        assert_eq!(point, 3);
        expect(0);
    });
    fn theme_index(p: u32) -> u32 {
        let get = gl!(
            c"glGetUniformBlockIndex",
            unsafe extern "C" fn(u32, *const c_char) -> u32
        );
        // SAFETY: terminated name and a live program.
        let id = unsafe { get(p, c"Theme".as_ptr()) };
        assert_ne!(id, u32::MAX);
        id
    }
}

#[test]
fn decode_the_packaged_palette_after_the_last_index_is_overwritten() {
    for profile in 0..3 {
        session(profile, || {
            let (_, _, _, [palette, _]) = prepare(profile);
            let plain = usize::from(profile == 2);
            let mut header = text("version[] = {", profile);
            if profile == 1 {
                header.push_str("precision highp int;\n");
            }
            let vs = text("palette_vertex[] = {", plain);
            let fs = text("palette_block[] =", 0)
                + &text("palette_instance[] = {", plain)
                + &text("palette_fragment[] = {", plain);
            let p = link_program([vs, fs].map(|s| {
                [
                    CString::new(header.as_str()).unwrap(),
                    CString::new(s).unwrap(),
                ]
            }));
            gl!(c"glUseProgram", extern "C" fn(u32))(p);
            let bind = gl!(c"glBindBuffer", Bind);
            let mut vertices = Vec::new();
            for i in 0..4 {
                let x = i as f32 * 0.5 - 1.;
                vertices.extend_from_slice(&[
                    x,
                    -1.,
                    x + 0.5,
                    -1.,
                    x,
                    1.,
                    x,
                    1.,
                    x + 0.5,
                    -1.,
                    x + 0.5,
                    1.,
                ]);
            }
            upload(ARRAY, &vertices);
            let mut arena = [f32::from_bits(0xa7a7a7a7); 128];
            arena[64..72].copy_from_slice(&[1., 0., 1., 1., 0., 1., 1., 1.]);
            bind(UBO, palette);
            upload(UBO, &arena);
            gl!(
                c"glBindBufferRange",
                extern "C" fn(u32, u32, u32, isize, isize)
            )(UBO, OTHER, palette, 256, 48);
            gl!(c"glUniformBlockBinding", Assign)(p, 0, OTHER);
            let update = gl!(
                c"glBufferSubData",
                unsafe extern "C" fn(u32, isize, isize, *const c_void)
            );
            let draw = gl!(c"glDrawArrays", extern "C" fn(u32, i32, i32));
            for (i, pick) in [0i32, 1, 0, 1, 0].into_iter().enumerate() {
                // SAFETY: one signed selector at the aligned member offset.
                unsafe { update(UBO, 288, 4, std::ptr::from_ref(&pick).cast()) };
                if i < 4 {
                    draw(4, i as i32 * 6, 6);
                }
                expect(0);
            }
            current(|c| {
                assert_eq!(c.inputs.pending.len(), 4);
                verify_image(&c.inputs.pending, |x, _| {
                    [[255, 0, 255, 255], [0, 255, 255, 255]][(x / 4) % 2]
                });
                Ok(())
            });
        });
    }
}

#[test]
fn dynamic_palette_selects_from_the_captured_range_using_the_same_fragment_binary() {
    use g31_compiler::graphics::blocks::Scalar;
    for profile in 0..3 {
        session(profile, || {
            let (_, _, _, [palette, _]) = prepare(profile);
            let version = text("version[] = {", profile);
            let sources = [
                "in vec2 position;void main(){gl_Position=vec4(position,0.0,1.0);}",
                "layout(std140) uniform Palette {vec4 tint[2];int pick;};out vec4 color;void main(){color=tint[pick];}",
            ].map(|s|[CString::new(version.as_str()).unwrap(),CString::new(s).unwrap()]);
            let p = link_program(sources);
            gl!(c"glUseProgram", extern "C" fn(u32))(p);
            gl!(c"glBindBuffer", Bind)(UBO, palette);
            let colors = [
                [0x3f800000u32, 0x80000000, 0x3f400000, 0x3f800000],
                [0x3e800000, 0x3f800000, 0x7fc12345, 0],
            ];
            let mut arena = [-37f32; 76];
            for (i, rgba) in colors.iter().enumerate() {
                arena[64 + 4 * i..68 + 4 * i].copy_from_slice(&rgba.map(f32::from_bits));
            }
            upload(UBO, &arena);
            gl!(
                c"glBindBufferRange",
                extern "C" fn(u32, u32, u32, isize, isize)
            )(UBO, 0, palette, 256, 48);
            let update = gl!(
                c"glBufferSubData",
                unsafe extern "C" fn(u32, isize, isize, *const c_void)
            );
            let draw = gl!(c"glDrawArrays", extern "C" fn(u32, i32, i32));
            let selections = [1u32, 0, 1, 1, 0];
            for selector in selections {
                // SAFETY: exactly one raw integer for pick, after two vec4s.
                unsafe { update(UBO, 256 + 32, 4, std::ptr::from_ref(&selector).cast()) }
                draw(4, 0, 6);
                expect(0);
            }
            upload(UBO, &[0.; 4]);
            current(|c| {
                let packets = &c.inputs.pending;
                assert_eq!(packets.len(), selections.len());
                let compiled = &packets[0].state.program;
                let layout = compiled.blocks();
                assert_eq!(layout.blocks[0].size, 48);
                assert_eq!(layout.words.len(), 9);
                assert_eq!(layout.uniforms[1].offset, 32);
                let key = layout
                    .words
                    .iter()
                    .position(|w| w.scalar == Scalar::Int)
                    .unwrap();
                for (packet, selector) in packets.iter().zip(selections) {
                    let rec = &packet.state;
                    assert!(Arc::ptr_eq(compiled, &rec.program));
                    assert_eq!(rec.values[key].to_bits(), selector);
                    let push = rec
                        .program
                        .push(Stage::Fragment, [16, 16], &rec.values)
                        .unwrap();
                    let fs = &rec.program.code()[rec.program.fragment_entry()..];
                    let result = clauses::model(fs, &push, [0.; 4])[0].unwrap();
                    assert_eq!(result.map(f32::to_bits), colors[selector as usize]);
                }
                Ok(())
            });
            expect(0);
        });
    }
}

#[test]
fn program_rebinding_range_replacement_and_orphaning_pin_the_original_words() {
    for profile in 0..3 {
        session(profile, || {
            let (p, id, bias, [a, b]) = prepare(profile);
            let bind = gl!(c"glBindBuffer", Bind);
            let assign = gl!(c"glUniformBlockBinding", Assign);
            let range = gl!(
                c"glBindBufferRange",
                extern "C" fn(u32, u32, u32, isize, isize)
            );
            let base = gl!(c"glBindBufferBase", Assign);
            let uniform = gl!(c"glUniform4f", extern "C" fn(i32, f32, f32, f32, f32));
            let draw = gl!(c"glDrawArrays", extern "C" fn(u32, i32, i32));
            let bias_values = [
                [0.5, 0., 0., 0.],
                [0., 0.25, 0., 0.5],
                [0., 0., 0.5, 0.],
                [0.75, 0., 0., 0.25],
            ];
            bind(UBO, a);
            let mut arena = [-37.; 192];
            arena[64..84].copy_from_slice(&tile(0));
            arena[128..148].copy_from_slice(&tile(1));
            upload(UBO, &arena);
            arena.fill(f32::NAN);
            range(UBO, POINT, a, 256, 80);
            range(UBO, OTHER, a, 512, 80);
            for (i, &[r, g, blue, alpha]) in bias_values.iter().enumerate() {
                match i {
                    0 => assign(p, id, POINT),
                    1 => assign(p, id, OTHER),
                    2 => {
                        bind(UBO, b);
                        upload(UBO, &tile(2));
                        base(UBO, OTHER, b);
                    }
                    _ => upload(UBO, &tile(3)),
                }
                uniform(bias, r, g, blue, alpha);
                draw(4, 0, 6);
                expect(0);
            }
            uniform(bias, 1., 0., 1., 0.);
            let delete = gl!(c"glDeleteBuffers", unsafe extern "C" fn(i32, *const u32));
            // SAFETY: two active GLuint names.
            unsafe { delete(2, [a, b].as_ptr()) };
            expect(0);
            current(|c| {
                assert_eq!(c.inputs.pending.len(), 4);
                let palette = [
                    [255, 0, 0, 255],
                    [0, 255, 0, 255],
                    [0, 0, 255, 255],
                    [255, 255, 0, 255],
                ];
                verify_image(&c.inputs.pending, |x, y| palette[2 * (y / 8) + x / 8]);
                for (i, packet) in c.inputs.pending.iter().enumerate() {
                    let record = &packet.state;
                    assert_eq!(packet.primitives(), 2);
                    let layout = record.program.blocks();
                    assert_eq!((layout.blocks[0].size, layout.words.len()), (80, 11));
                    assert_eq!(&record.values[..4], &bias_values[i]);
                    assert_eq!(record.values.len(), 15);
                    let expected = tile(i);
                    for (value, word) in record.values[4..].iter().zip(&layout.words) {
                        assert_eq!(word.block, 0);
                        assert_eq!(*value, expected[word.offset as usize / 4]);
                        assert_ne!(*value, -37.);
                    }
                    for stage in [Stage::Vertex, Stage::Fragment] {
                        let push = record
                            .program
                            .push(stage, [16, 16], &record.values)
                            .unwrap();
                        assert!(!push.contains(&(-37f32).to_bits()));
                    }
                }
                Ok(())
            });
            // Without its buffer the block is zero.
            draw(4, 0, 6);
            expect(0);
            let last = current(|c| Ok(c.inputs.pending.last().map(|p| p.state.values.to_vec())));
            let values = last.unwrap();
            assert!(values[4..].iter().all(|&v| v == 0.));
        });
    }
}

#[path = "uniforms/instance.rs"]
mod instance;
#[path = "uniforms/numbers.rs"]
mod numbers;
#[path = "uniforms/texels.rs"]
mod texels;

#[path = "uniforms/flat.rs"]
mod flat;

#[path = "uniforms/extent.rs"]
mod extent;

#[path = "uniforms/integer_samplers.rs"]
mod integer_samplers;
