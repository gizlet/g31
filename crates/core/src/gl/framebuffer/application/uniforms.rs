//! Replay the application's actual shaders and calls without a GPU. Check
//! every word passed to the vertex and fragment programs after all four
//! draws have been recorded and the source binding has been deleted.
use super::*;

const CODE: &str = include_str!("../../../../../egl/tests/uniforms.c");
const UBO: u32 = 0x8a11;
const POINT: u32 = 2;
const OTHER: u32 = 5;
type Data = unsafe extern "C" fn(u32, isize, *const c_void, u32);
type Assign = extern "C" fn(u32, u32, u32);

fn text(key: &str, which: usize) -> String {
    let tail = CODE.split_once(key).unwrap().1;
    let body = if key == "block[] =" {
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
            draw(4, 0, 6);
            expect(INVALID_OPERATION);
            assert_eq!(current(|c| Ok(c.inputs.pending.len())), 4);
        });
    }
}
