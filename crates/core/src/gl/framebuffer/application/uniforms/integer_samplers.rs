//! Exercise GL reflection and packet capture through the resident ABI.
//! Signed and unsigned views with identical bytes must never alias a program.
use super::*;

const TBO: u32 = 0x8c2a;
const UNIT: u32 = 3;
const SIGNED: u32 = 0x8dd0;
const UNSIGNED: u32 = 0x8dd8;

fn install(profile: usize, kind: u32, size_only: bool) -> u32 {
    let prefix = if profile == 1 {
        "#version 320 es\nprecision highp float;precision highp int;\n".to_owned()
    } else {
        text("version[] = {", profile)
    };
    let precision = if profile == 1 { "highp" } else { "" };
    let ty = if kind == SIGNED {
        "isamplerBuffer"
    } else {
        "usamplerBuffer"
    };
    let body = if size_only {
        "vec4(float(textureSize(src)))"
    } else {
        "vec4(texelFetch(src,1))"
    };
    let vs = "in vec2 position;void main(){gl_Position=vec4(position,0.0,1.0);}".to_owned();
    let fs = format!("uniform {precision} {ty} src;out vec4 result;void main(){{result={body};}}");
    let p = link_program([vs, fs].map(|s| {
        [
            CString::new(prefix.as_str()).unwrap(),
            CString::new(s).unwrap(),
        ]
    }));
    gl!(c"glUseProgram", extern "C" fn(u32))(p);
    let location = gl!(
        c"glGetUniformLocation",
        unsafe extern "C" fn(u32, *const c_char) -> i32
    );
    let active = gl!(
        c"glGetActiveUniform",
        unsafe extern "C" fn(u32, u32, i32, *mut i32, *mut i32, *mut u32, *mut c_char)
    );
    let properties = gl!(
        c"glGetActiveUniformsiv",
        unsafe extern "C" fn(u32, i32, *const u32, u32, *mut i32)
    );
    let mut name = [0; 8];
    let (mut len, mut size, mut reflected, mut token) = (0, 0, 0, 0);
    // SAFETY: one static name, one valid index and complete output buffers.
    unsafe {
        assert_eq!(location(p, c"src".as_ptr()), 0);
        active(
            p,
            0,
            8,
            &mut len,
            &mut size,
            &mut reflected,
            name.as_mut_ptr(),
        );
        properties(p, 1, &0, 0x8a37, &mut token);
    }
    assert_eq!((len, size, reflected, token), (3, 1, kind, kind as i32));
    assert_eq!(&name[..4], &[115, 114, 99, 0]);
    if profile == 1 {
        let resource = gl!(
            c"glGetProgramResourceiv",
            unsafe extern "C" fn(u32, u32, u32, i32, *const u32, i32, *mut i32, *mut i32)
        );
        let mut props = [-1i32; 4];
        // SAFETY: three selectors and three results with a trailing guard.
        unsafe {
            resource(
                p,
                0x92e1,
                0,
                3,
                [0x92fa, 0x930e, 0x930a].as_ptr(),
                3,
                &mut len,
                props.as_mut_ptr(),
            );
        }
        assert_eq!((len, props), (3, [kind as i32, 0, 1, -1]));
    }
    gl!(c"glUniform1i", extern "C" fn(i32, i32))(0, UNIT as i32);
    let get = gl!(c"glGetUniformiv", unsafe extern "C" fn(u32, i32, *mut i32));
    let mut value = -1;
    // SAFETY: a sampler uniform has exactly one integer unit.
    unsafe { get(p, 0, &mut value) };
    assert_eq!(value, UNIT as i32);
    expect(0);
    p
}

#[test]
fn integer_sampler_type_is_checked_before_recording_a_fetch_or_an_extent() {
    let full =
        std::env::var_os("G31_GL_TEXEL_EXTENT").as_deref() == Some(std::ffi::OsStr::new("full"));
    for profile in 0..3 {
        session(profile, || {
            let (_, _, _, [a, _]) = prepare(profile);
            let [tex] = names(gl!(c"glGenTextures", Generate));
            let active = gl!(c"glActiveTexture", extern "C" fn(u32));
            let bind = gl!(c"glBindTexture", Bind);
            let attach = gl!(c"glTexBuffer", Assign);
            let draw = gl!(c"glDrawArrays", extern "C" fn(u32, i32, i32));
            gl!(c"glBindBuffer", Bind)(TBO, a);
            upload(TBO, &[f32::from_bits(0x8100_0001); 19]);
            active(0x84c0 + UNIT);
            bind(TBO, tex);
            for (kind, fmt, wrong) in [(SIGNED, 0x8d8e, 0x8d7c), (UNSIGNED, 0x8d7c, 0x8d8e)] {
                for size_only in [false, true] {
                    install(profile, kind, size_only);
                    let before = current(|c| Ok(c.inputs.pending.len()));
                    for invalid in [0x8058, wrong] {
                        attach(TBO, invalid, a);
                        expect(0);
                        draw(TRIANGLES, 0, 3);
                        expect(INVALID_OPERATION);
                        assert_eq!(current(|c| Ok(c.inputs.pending.len())), before);
                    }
                    attach(TBO, fmt, a);
                    active(0x84c0);
                    draw(TRIANGLES, 0, 3);
                    expect(0);
                    active(0x84c0 + UNIT);
                    current(|c| {
                        assert_eq!(c.inputs.pending.len(), before + 1);
                        let rec = &c.inputs.pending[before].state;
                        assert_eq!(rec.program.buffer_sampler_type(), Some(kind));
                        assert!(rec.program.buffer_sampler());
                        let metadata = size_only && !full;
                        assert_eq!(rec.texture.is_none(), metadata);
                        assert_eq!(rec.texel_extent, metadata.then_some(19));
                        Ok(())
                    });
                }
            }
            upload(TBO, &[]);
            draw(TRIANGLES, 0, 3);
            expect(INVALID_OPERATION);
            assert_eq!(current(|c| Ok(c.inputs.pending.len())), 4);
        })
    }
}
