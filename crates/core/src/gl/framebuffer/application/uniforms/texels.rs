use super::*;

#[test]
fn sampler_buffer_is_reflected_and_recorded_independently_of_2d_bindings() {
    const TBO: u32 = 0x8c2a;
    for profile in 0..3 {
        session(profile, || {
            let (_, _, _, [selector, data]) = prepare(profile);
            let prefix = text("version[] = {", profile);
            let precision = if profile == 1 { "highp" } else { "" };
            let vs =
                "in vec2 position;void main(){ gl_Position=vec4(position,0.0,1.0); }".to_owned();
            let fs = format!(
                "layout(std140) uniform Q {{int pick;}};uniform {precision} samplerBuffer tex;out vec4 color;void main(){{color=texelFetch(tex,pick);}}"
            );
            let p = link_program([vs, fs].map(|s| {
                [
                    CString::new(prefix.as_str()).unwrap(),
                    CString::new(s).unwrap(),
                ]
            }));
            gl!(c"glUseProgram", extern "C" fn(u32))(p);
            let find = gl!(
                c"glGetUniformLocation",
                unsafe extern "C" fn(u32, *const c_char) -> i32
            );
            let info = gl!(
                c"glGetActiveUniformsiv",
                unsafe extern "C" fn(u32, i32, *const u32, u32, *mut i32)
            );
            let mut kind = -1;
            // SAFETY: static C string and exactly one readable and writable slot.
            let loc = unsafe {
                let loc = find(p, c"tex".as_ptr());
                info(p, 1, &0, 0x8a37, &mut kind);
                loc
            };
            assert_eq!((loc, kind), (0, 0x8dc2));
            let bind = gl!(c"glBindBuffer", Bind);
            bind(UBO, selector);
            upload(UBO, &[f32::from_bits(1), 0., 0., 0.]);
            gl!(c"glBindBufferBase", Assign)(UBO, 0, selector);
            gl!(c"glUniform1i", extern "C" fn(i32, i32))(loc, 3);
            bind(TBO, data);
            upload(TBO, &[1., 2., 3., 4.]);
            gl!(c"glActiveTexture", extern "C" fn(u32))(0x84c3);
            let [tex, other] = names(gl!(c"glGenTextures", Generate));
            let select = gl!(c"glBindTexture", Bind);
            select(TEXTURE, other);
            let draw = gl!(c"glDrawArrays", extern "C" fn(u32, i32, i32));
            draw(4, 0, 6);
            expect(INVALID_OPERATION);
            select(TBO, tex);
            gl!(c"glTexBuffer", Assign)(TBO, 0x8058, data);
            gl!(c"glActiveTexture", extern "C" fn(u32))(0x84c0);
            draw(4, 0, 6);
            expect(0);
            upload(TBO, &[]);
            draw(4, 0, 6);
            expect(INVALID_OPERATION);
            current(|c| {
                assert_eq!(c.inputs.pending.len(), 1);
                let rec = &c.inputs.pending[0].state;
                assert!(rec.program.buffer_sampler() && rec.texture.is_some());
                assert_eq!(rec.values[0].to_bits(), 1);
                Ok(())
            });
        });
    }
}
