//! Exercise real linked flat integer names, raw integer VAO values and the
//! exact per-triangle state that reaches the Linux submission boundary.
use super::*;
use crate::gl::vertex::polygon::state_for;

const TBO: u32 = 0x8c2a;

fn program(profile: usize, formula: &str, bias: bool) -> u32 {
    let _ = prepare(profile);
    let prefix = if profile == 1 {
        "#version 320 es\nprecision highp float;precision highp int;\n".to_owned()
    } else {
        text("version[] = {", profile)
    };
    let attrs = if profile == 2 {
        "in vec2 position; in int first;"
    } else {
        "layout(location=0) in vec2 position;layout(location=1) in int first;"
    };
    let vs = format!(
        "{attrs}flat out int coord;void main(){{gl_Position=vec4(position.x+float(gl_InstanceID),position.y,0.0,1.0);coord={formula};}}"
    );
    let precision = if profile == 1 { "highp" } else { "" };
    let block = if bias {
        "layout(std140) uniform Tint {vec4 shift;};"
    } else {
        ""
    };
    let add = if bias { "+shift" } else { "" };
    let fs = format!(
        "{block}uniform {precision} samplerBuffer src;flat in int coord;out vec4 result;void main(){{result=texelFetch(src,coord){add};}}"
    );
    let p = link_with_bindings(
        [vs, fs].map(|src| {
            [
                CString::new(prefix.as_str()).unwrap(),
                CString::new(src).unwrap(),
            ]
        }),
        |p| {
            let set = gl!(
                c"glBindAttribLocation",
                unsafe extern "C" fn(u32, u32, *const c_char)
            );
            // SAFETY: static C strings. Explicit GLSL assignments take precedence.
            unsafe {
                set(p, 0, c"position".as_ptr());
                set(p, if profile == 2 { 1 } else { 7 }, c"first".as_ptr());
            }
        },
    );
    gl!(c"glUseProgram", extern "C" fn(u32))(p);
    let get = gl!(
        c"glGetAttribLocation",
        unsafe extern "C" fn(u32, *const c_char) -> i32
    );
    let uniform = gl!(
        c"glGetUniformLocation",
        unsafe extern "C" fn(u32, *const c_char) -> i32
    );
    let active = gl!(
        c"glGetActiveAttrib",
        unsafe extern "C" fn(u32, u32, i32, *mut i32, *mut i32, *mut u32, *mut c_char)
    );
    let mut name = [0; 16];
    let (mut len, mut n, mut kind) = (0, 0, 0);
    // SAFETY: all names are terminated and every output is sized above.
    let unit = unsafe {
        assert_eq!(get(p, c"position".as_ptr()), 0);
        assert_eq!(get(p, c"first".as_ptr()), 1);
        active(p, 1, 16, &mut len, &mut n, &mut kind, name.as_mut_ptr());
        uniform(p, c"src".as_ptr())
    };
    assert_eq!((len, n, kind), (5, 1, 0x1404));
    assert_eq!(&name[..6], &[102, 105, 114, 115, 116, 0]);
    assert!(unit >= 0);
    gl!(c"glUniform1i", extern "C" fn(i32, i32))(unit, 2);
    let [buffer, indices, table, tint] = names(gl!(c"glGenBuffers", Generate));
    let bind = gl!(c"glBindBuffer", Bind);
    let data = gl!(c"glBufferData", Data);
    bind(ARRAY, buffer);
    let records = [
        (-1., -1., 0),
        (0., -1., 0),
        (-1., 1., 1),
        (0., 1., 3),
        (-1., 1., 2),
    ]
    .map(|(x, y, i): (f32, f32, u32)| [x.to_bits(), y.to_bits(), 0x7f80_0001, i]);
    let positions = gl!(
        c"glVertexAttribPointer",
        unsafe extern "C" fn(u32, i32, u32, u8, i32, *const c_void)
    );
    let words = gl!(
        c"glVertexAttribIPointer",
        unsafe extern "C" fn(u32, i32, u32, i32, *const c_void)
    );
    // SAFETY: offsets select aligned fields in a live interleaved upload.
    unsafe {
        data(
            ARRAY,
            size_of_val(&records) as isize,
            records.as_ptr().cast(),
            0x88e4,
        );
        positions(0, 2, 0x1406, 0, 16, null());
        words(1, 1, 0x1404, 16, 12usize as *const c_void);
    }
    let enable = gl!(c"glEnableVertexAttribArray", extern "C" fn(u32));
    enable(0);
    enable(1);
    bind(ELEMENT, indices);
    // One leading byte, an incomplete primitive and a restart cut.
    let order = [255u8, 0, 1, 2, 1, 255, 4, 1, 3];
    // SAFETY: the complete index table is live.
    unsafe { data(ELEMENT, 9, order.as_ptr().cast(), 0x88e4) }
    if profile == 1 {
        gl!(c"glEnable", extern "C" fn(u32))(0x8d69);
    } else {
        gl!(c"glPrimitiveRestartIndex", extern "C" fn(u32))(255);
        gl!(c"glEnable", extern "C" fn(u32))(0x8f9d);
    }
    bind(TBO, table);
    upload(TBO, &[0.25; 6]);
    let [tex] = names(gl!(c"glGenTextures", Generate));
    gl!(c"glActiveTexture", extern "C" fn(u32))(0x84c2);
    gl!(c"glBindTexture", Bind)(TBO, tex);
    gl!(c"glTexBuffer", Assign)(TBO, 0x8058, table);
    if bias {
        bind(UBO, tint);
        upload(UBO, &[0.25, 0.125, -0.125, 0.5]);
        gl!(c"glBindBufferBase", Assign)(UBO, 0, tint);
    }
    expect(0);
    p
}

fn draw(instances: i32) {
    let f = gl!(
        c"glDrawElementsInstanced",
        unsafe extern "C" fn(u32, i32, u32, *const c_void, i32)
    );
    // SAFETY: skip byte zero of the complete 9-byte EBO.
    unsafe {
        f(
            TRIANGLES,
            8,
            0x1401,
            std::ptr::without_provenance(1),
            instances,
        );
    }
}

fn selected(packet: &Packet) -> Vec<(u32, u32)> {
    let base = packet.raster.resolve(16, false, false).unwrap();
    (0..packet.primitives())
        .map(|i| {
            let (state, expanded) = state_for(packet, base, i, 0, [16; 2], false).unwrap();
            assert!(!expanded);
            (state.instance_id, state.flat_integer.unwrap())
        })
        .collect()
}

#[test]
fn raw_provoking_words_follow_indices_restart_and_instance_ordinals() {
    for profile in 0..3 {
        for (formula, bias) in [("first", false), ("first+2*gl_InstanceID", true)] {
            session(profile, || {
                program(profile, formula, bias);
                draw(2);
                let provoking = gl!(c"glProvokingVertex", extern "C" fn(u32));
                if profile == 0 {
                    provoking(0x8e4d);
                }
                draw(2);
                if profile == 0 {
                    provoking(0x8e4e);
                }
                draw(1);
                expect(0);
                upload(ARRAY, &[]);
                upload(ELEMENT, &[]);
                upload(TBO, &[]);
                if bias {
                    upload(UBO, &[]);
                }
                current(|c| {
                    let packets = &c.inputs.pending;
                    assert_eq!(packets.len(), 3);
                    for (i, packet) in packets.iter().enumerate() {
                        assert_eq!(packet.per_instance, 2);
                        assert!(packet.state.texture.is_some());
                        assert_eq!(packet.state.locations[3], 1);
                        if bias {
                            assert_eq!(packet.state.values, [0.25, 0.125, -0.125, 0.5]);
                        }
                        let words = if profile == 0 && i == 1 {
                            [0, 2]
                        } else {
                            [1, 3]
                        };
                        let expect: Vec<_> = (0..if i == 2 { 1 } else { 2 })
                            .flat_map(|k| words.map(|w| (k, w)))
                            .collect();
                        assert_eq!(selected(packet), expect);
                    }
                    Ok(())
                });
                expect(0);
            });
        }
    }
}

#[test]
fn divisors_current_values_and_invalid_inputs_preserve_packet_order() {
    session(0, || {
        program(0, "first", false);
        let divisor = gl!(c"glVertexAttribDivisor", extern "C" fn(u32, u32));
        divisor(1, 1);
        draw(5);
        let disable = gl!(c"glDisableVertexAttribArray", extern "C" fn(u32));
        disable(1);
        let signed = gl!(c"glVertexAttribI1i", extern "C" fn(u32, i32));
        signed(1, -16_777_217);
        draw(1);
        signed(1, 0x7f80_0001);
        draw(1);
        gl!(c"glVertexAttribI1ui", extern "C" fn(u32, u32))(1, 17);
        draw(1);
        expect(INVALID_OPERATION);
        gl!(c"glEnableVertexAttribArray", extern "C" fn(u32))(1);
        let wrong = gl!(
            c"glVertexAttribIPointer",
            unsafe extern "C" fn(u32, i32, u32, i32, *const c_void)
        );
        // SAFETY: bound VBO contains this exact field.
        unsafe {
            wrong(1, 1, 0x1405, 16, 12usize as *const c_void);
        }
        draw(1);
        expect(INVALID_OPERATION);
        current(|c| {
            let packets = &c.inputs.pending;
            assert_eq!(packets.len(), 3);
            let want: Vec<_> = [0, 0, 1, 3, 2]
                .into_iter()
                .enumerate()
                .flat_map(|(i, v)| [(i as u32, v); 2])
                .collect();
            assert_eq!(selected(&packets[0]), want);
            assert_eq!(selected(&packets[1]), [(0, (-16_777_217i32) as u32); 2]);
            assert_eq!(selected(&packets[2]), [(0, 0x7f80_0001); 2]);
            Ok(())
        });
        expect(0);
    })
}

#[test]
fn first_convention_rotates_strips_and_fans_with_the_integer_source() {
    session(0, || {
        program(0, "first", false);
        let data = gl!(
            c"glBufferSubData",
            unsafe extern "C" fn(u32, isize, isize, *const c_void)
        );
        for i in 0..5i32 {
            // SAFETY: each field belongs to the corresponding bounding record.
            unsafe {
                data(
                    ARRAY,
                    (i * 16 + 12) as isize,
                    4,
                    std::ptr::from_ref(&i).cast(),
                );
            }
        }
        let arrays = gl!(c"glDrawArrays", extern "C" fn(u32, i32, i32));
        arrays(5, 0, 5);
        arrays(6, 0, 5);
        gl!(c"glProvokingVertex", extern "C" fn(u32))(0x8e4d);
        arrays(5, 0, 5);
        arrays(6, 0, 5);
        expect(0);
        current(|c| {
            let packets = &c.inputs.pending;
            assert_eq!(packets.len(), 4);
            for (p, want) in packets
                .iter()
                .zip([[2, 3, 4], [2, 3, 4], [0, 1, 2], [1, 2, 3]])
            {
                assert_eq!(selected(p), want.map(|i| (0, i)));
            }
            Ok(())
        });
        expect(0);
    })
}

#[test]
fn relink_preserves_older_captures_and_moves_only_the_live_integer_attribute() {
    session(2, || {
        let p = program(2, "first", false);
        draw(1);
        let bind = gl!(
            c"glBindAttribLocation",
            unsafe extern "C" fn(u32, u32, *const c_char)
        );
        let get = gl!(
            c"glGetAttribLocation",
            unsafe extern "C" fn(u32, *const c_char) -> i32
        );
        let relink = gl!(c"glLinkProgram", extern "C" fn(u32));
        let status = gl!(c"glGetProgramiv", unsafe extern "C" fn(u32, u32, *mut i32));
        let mut ok = -1;
        // SAFETY: both names are static C strings and status writes one integer.
        unsafe {
            bind(p, 0, c"first".as_ptr());
            assert_eq!(get(p, c"first".as_ptr()), 1);
            relink(p);
            status(p, 0x8b82, &mut ok);
            assert_eq!(ok, 0);
            draw(1);
            bind(p, 15, c"first".as_ptr());
            relink(p);
            status(p, 0x8b82, &mut ok);
            assert_eq!(ok, 1);
            assert_eq!(get(p, c"first".as_ptr()), 15);
        }
        // Successful relink resets the sampler unit.
        gl!(c"glUniform1i", extern "C" fn(i32, i32))(0, 2);
        let [other] = names(gl!(c"glGenBuffers", Generate));
        gl!(c"glBindBuffer", Bind)(ARRAY, other);
        let raw = [0u32, 1, 0x7f80_0001, (-16_777_217i32) as u32, 2];
        let data = gl!(c"glBufferData", Data);
        let words = gl!(
            c"glVertexAttribIPointer",
            unsafe extern "C" fn(u32, i32, u32, i32, *const c_void)
        );
        // SAFETY: use a separate integer VBO and a tightly packed stride.
        unsafe {
            data(ARRAY, 20, raw.as_ptr().cast(), 0x88e4);
            words(15, 1, 0x1404, 0, null());
        }
        gl!(c"glEnableVertexAttribArray", extern "C" fn(u32))(15);
        draw(1);
        expect(0);
        let map = gl!(
            c"glMapBufferRange",
            extern "C" fn(u32, isize, isize, u32) -> *mut c_void
        );
        assert!(!map(ARRAY, 0, 4, 1).is_null());
        draw(1);
        expect(INVALID_OPERATION);
        assert_eq!(gl!(c"glUnmapBuffer", extern "C" fn(u32) -> u8)(ARRAY), 1);
        upload(ARRAY, &[0.; 4]);
        draw(1);
        expect(INVALID_OPERATION);
        current(|c| {
            let packets = &c.inputs.pending;
            assert_eq!(packets.len(), 3);
            for packet in &packets[..2] {
                assert_eq!(packet.state.locations[3], 1);
                assert_eq!(selected(packet), [(0, 1), (0, 3)]);
            }
            assert_eq!(packets[2].state.locations[3], 15);
            assert_eq!(selected(&packets[2]), [(0, raw[2]), (0, raw[3])]);
            Ok(())
        });
        expect(0);
    });
}

#[path = "flat/lists.rs"]
mod lists;
