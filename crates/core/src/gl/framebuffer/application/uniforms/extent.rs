//! The sampler remains active even when it contributes only its logical
//! extent. The driver must not record an upload or resolve any texel data.
use super::*;
use crate::gl::vertex::polygon::state_for;

const TBO: u32 = 0x8c2a;
fn install(profile: usize, body: &str) -> u32 {
    let prefix = text("version[] = {", profile);
    let precision = if profile == 1 { "highp" } else { "" };
    let p = link_program(
        [
            "in vec2 position;void main(){gl_Position=vec4(position,0.0,1.0);}".to_owned(),
            format!("uniform {precision} samplerBuffer src;out vec4 color;void main(){{{body}}}"),
        ]
        .map(|s| {
            [
                CString::new(prefix.as_str()).unwrap(),
                CString::new(s).unwrap(),
            ]
        }),
    );
    gl!(c"glUseProgram", extern "C" fn(u32))(p);
    let location = gl!(
        c"glGetUniformLocation",
        unsafe extern "C" fn(u32, *const c_char) -> i32
    );
    let info = gl!(
        c"glGetActiveUniformsiv",
        unsafe extern "C" fn(u32, i32, *const u32, u32, *mut i32)
    );
    let mut kind = 0;
    // SAFETY: a static sampler name and one readable and writable scalar.
    unsafe {
        assert_eq!(location(p, c"src".as_ptr()), 0);
        info(p, 1, &0, 0x8a37, &mut kind);
    }
    assert_eq!(kind, 0x8dc2);
    gl!(c"glUniform1i", extern "C" fn(i32, i32))(0, 2);
    expect(0);
    p
}

fn attach(profile: usize) -> u32 {
    let (_, _, _, [data, _]) = prepare(profile);
    let [tex] = names(gl!(c"glGenTextures", Generate));
    gl!(c"glActiveTexture", extern "C" fn(u32))(0x84c2);
    gl!(c"glBindTexture", Bind)(TBO, tex);
    gl!(c"glBindBuffer", Bind)(TBO, data);
    gl!(c"glTexBuffer", Assign)(TBO, 0x8058, data);
    gl!(c"glActiveTexture", extern "C" fn(u32))(0x84c0);
    data
}

fn resize(size: isize) {
    let data = gl!(c"glBufferData", Data);
    // SAFETY: no client read when the upload pointer is null.
    unsafe { data(TBO, size, null(), 0x88e4) }
}

#[test]
fn draw_owns_the_count_without_an_image_even_after_delete_and_rebind() {
    for profile in 0..3 {
        session(profile, || {
            let data = attach(profile);
            install(profile, "int n=textureSize(src);color=vec4(float(n));");
            let draw = gl!(c"glDrawArrays", extern "C" fn(u32, i32, i32));
            for size in [31, 19, 4 * 65_537] {
                resize(size);
                draw(TRIANGLES, 0, 6);
                expect(0);
            }
            let del = gl!(c"glDeleteBuffers", unsafe extern "C" fn(i32, *const u32));
            // SAFETY: one live buffer name.
            unsafe { del(1, &data) }
            let [fresh] = names(gl!(c"glGenBuffers", Generate));
            assert_eq!(fresh, data);
            gl!(c"glBindBuffer", Bind)(TBO, fresh);
            resize(80);
            draw(TRIANGLES, 0, 6);
            gl!(c"glActiveTexture", extern "C" fn(u32))(0x84c2);
            gl!(c"glTexBuffer", Assign)(TBO, 0x8058, fresh);
            draw(TRIANGLES, 0, 6);
            gl!(c"glTexBuffer", Assign)(TBO, 0x8058, 0);
            draw(TRIANGLES, 0, 6);
            expect(INVALID_OPERATION);
            current(|c| {
                let packets = &c.inputs.pending;
                assert_eq!(packets.len(), 5);
                for (packet, count) in packets.iter().zip([7, 4, 65_536, 65_536, 20]) {
                    let state = &packet.state;
                    let p = &state.program;
                    assert!(p.size_only() && !p.needs_sampled_image() && p.buffer_sampler());
                    assert!(state.texture.is_none());
                    assert_eq!(state.texel_extent, Some(count));
                    assert_eq!(p.texel_count_slot(), None);
                    let base = packet.raster.resolve(16, false, false)?;
                    for primitive in 0..2 {
                        let (native, expanded) =
                            state_for(packet, base, primitive, 0, [16; 2], false)?;
                        assert!(!expanded);
                        assert_eq!(native.texel_extent, Some(count));
                        let push = p
                            .push_for_extent(
                                [16; 2],
                                &state.values,
                                native.primitive_id,
                                native.texel_extent.unwrap(),
                            )
                            .unwrap();
                        assert_eq!(push[p.extent_slot().unwrap() as usize], count);
                    }
                }
                Ok(())
            });
            expect(0);
        });
    }
}

#[test]
fn fetch_with_size_still_captures_a_real_sample_and_never_carries_a_second_count() {
    for profile in 0..3 {
        session(profile, || {
            attach(profile);
            resize(31);
            install(profile, "color=texelFetch(src,1)+float(textureSize(src));");
            let draw = gl!(c"glDrawArrays", extern "C" fn(u32, i32, i32));
            draw(TRIANGLES, 0, 3);
            expect(0);
            resize(0);
            draw(TRIANGLES, 0, 3);
            expect(INVALID_OPERATION);
            current(|c| {
                assert_eq!(c.inputs.pending.len(), 1);
                let state = &c.inputs.pending[0].state;
                assert!(state.texture.is_some());
                assert!(state.program.needs_sampled_image());
                assert!(!state.program.size_only());
                assert_eq!(state.texel_extent, None);
                assert_eq!(state.program.extent_slot(), None);
                assert!(state.program.texel_count_slot().is_some());
                Ok(())
            });
            expect(0);
        });
    }
}
