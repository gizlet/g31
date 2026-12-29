use super::*;

const ES3: usize = 1;

fn program(vs: &str) -> u32 {
    let prefix = CString::new(text("version[] = {", ES3)).unwrap();
    let fs = "out vec4 c;void main(){c=vec4(1.0);}";
    let p = link_program([vs, fs].map(|s| [prefix.clone(), CString::new(s).unwrap()]));
    gl!(c"glUseProgram", extern "C" fn(u32))(p);
    p
}

fn location(p: u32, name: &std::ffi::CStr) -> i32 {
    let get = gl!(
        c"glGetAttribLocation",
        unsafe extern "C" fn(u32, *const c_char) -> i32
    );
    // SAFETY: a terminated name.
    unsafe { get(p, name.as_ptr()) }
}

fn attributes(p: u32) -> Vec<(String, u32)> {
    let mut count = 0;
    let query = gl!(c"glGetProgramiv", unsafe extern "C" fn(u32, u32, *mut i32));
    let active = gl!(
        c"glGetActiveAttrib",
        unsafe extern "C" fn(u32, u32, i32, *mut i32, *mut i32, *mut u32, *mut c_char)
    );
    // SAFETY: every output is large enough.
    unsafe {
        query(p, 0x8b89, &mut count);
        (0..count as u32)
            .map(|i| {
                let mut name = [0u8; 16];
                let (mut len, mut n, mut ty) = (0, 0, 0);
                active(
                    p,
                    i,
                    16,
                    &mut len,
                    &mut n,
                    &mut ty,
                    name.as_mut_ptr().cast(),
                );
                assert_eq!(n, 1);
                (
                    String::from_utf8(name[..len as usize].to_vec()).unwrap(),
                    ty,
                )
            })
            .collect()
    }
}

#[test]
fn gl_vertex_id_follows_the_indices_of_each_draw() {
    session(ES3, || {
        let _ = prepare(ES3);
        let p = program(
            "in vec2 position;void main(){gl_Position=vec4(position,float(gl_VertexID),1.0);}",
        );
        assert_ne!(location(p, c"position"), -1);
        assert_eq!(location(p, c"gl_VertexID"), -1);
        let names_of = attributes(p);
        assert_eq!(names_of.len(), 2);
        assert!(names_of.contains(&("gl_VertexID".into(), 0x1404)));

        gl!(c"glDrawArrays", extern "C" fn(u32, i32, i32))(4, 0, 6);
        gl!(c"glDrawArrays", extern "C" fn(u32, i32, i32))(5, 2, 4);
        let [ebo] = names(gl!(c"glGenBuffers", Generate));
        gl!(c"glBindBuffer", Bind)(ELEMENT, ebo);
        gl!(c"glEnable", extern "C" fn(u32))(0x8d69);
        let indices = [3u8, 1, 2, 5, 255, 4, 2, 1];
        let data = gl!(c"glBufferData", Data);
        let elements = gl!(
            c"glDrawElementsInstanced",
            unsafe extern "C" fn(u32, i32, u32, *const c_void, i32)
        );
        // SAFETY: the complete index array is live.
        unsafe {
            data(ELEMENT, 8, indices.as_ptr().cast(), 0x88e4);
            elements(5, 8, 0x1401, null(), 2);
        }
        expect(0);
        let strip = [[3., 1., 2.], [2., 1., 5.], [4., 2., 1.]];
        let expected: [&[[f32; 3]]; 3] = [
            &[[0., 1., 2.], [3., 4., 5.]],
            &[[2., 3., 4.], [4., 3., 5.]],
            &[strip[0], strip[1], strip[2], strip[0], strip[1], strip[2]],
        ];
        current(|c| {
            assert_eq!(c.inputs.pending.len(), 3);
            for (p, expected) in c.inputs.pending.iter().zip(expected) {
                let rows = p.extra.as_ref().unwrap();
                let numbers: Vec<_> = rows.iter().map(|[first, ..]| first.map(|v| v[0])).collect();
                assert_eq!(numbers, expected);
            }
            Ok(())
        });
    })
}

#[test]
fn a_draw_without_attributes_ignores_the_arrays() {
    session(ES3, || {
        // Array 0 stays enabled, and has fewer vertices than the draws use.
        let _ = prepare(ES3);
        let draw = gl!(c"glDrawArrays", extern "C" fn(u32, i32, i32));
        let still = program("void main(){gl_Position=vec4(0.0,0.0,0.0,1.0);}");
        assert!(attributes(still).is_empty());
        draw(4, 3000, 3);
        let p = program("void main(){gl_Position=vec4(float(gl_VertexID),0.0,0.0,1.0);}");
        assert_eq!(attributes(p), [("gl_VertexID".to_owned(), 0x1404)]);
        draw(4, 3000, 3);
        expect(0);
        current(|c| {
            assert_eq!(c.inputs.pending.len(), 2);
            for p in &c.inputs.pending {
                assert_eq!(p.vertices, [[[3000., 0.], [3001., 0.], [3002., 0.]]]);
            }
            Ok(())
        });
        // Nothing is rasterized, but the vertices are captured all the same.
        gl!(c"glEnable", extern "C" fn(u32))(0x8c89);
        for p in [still, p] {
            gl!(c"glUseProgram", extern "C" fn(u32))(p);
            draw(4, 3000, 3);
        }
        expect(0);
        assert_eq!(current(|c| Ok(c.inputs.pending.len())), 2);
    })
}
