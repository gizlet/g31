use super::*;

fn signed_value(index: u32) -> [i32; 4] {
    let get = addr!(
        c"glGetVertexAttribIiv",
        unsafe extern "C" fn(u32, u32, *mut i32)
    );
    let mut out = [-5; 5];
    // SAFETY: CURRENT returns four components.
    unsafe { get(index, CURRENT, out.as_mut_ptr()) };
    assert_eq!(out[4], -5);
    out[..4].try_into().unwrap()
}
fn unsigned_value() -> [u32; 4] {
    let get = addr!(
        c"glGetVertexAttribIuiv",
        unsafe extern "C" fn(u32, u32, *mut u32)
    );
    let mut out = [5; 5];
    // SAFETY: CURRENT returns four components.
    unsafe { get(1, CURRENT, out.as_mut_ptr()) };
    assert_eq!(out[4], 5);
    out[..4].try_into().unwrap()
}

#[test]
fn disabled_integer_values_follow_the_context_and_preserve_all_bits() {
    for profile in PROFILES {
        context(profile, || {
            let first = order(7, 3, None, 2, 0).unwrap();
            for signed in [true, false] {
                assert_eq!(gather::<4>(signed, &first).unwrap(), [[[0, 0, 0, 1]; 3]; 2]);
            }
            let si = addr!(c"glVertexAttribI4iv", unsafe extern "C" fn(u32, *const i32));
            let ui = addr!(
                c"glVertexAttribI4uiv",
                unsafe extern "C" fn(u32, *const u32)
            );
            let signed = [16_777_217, -16_777_217, i32::MIN, i32::MAX];
            let unsigned = [0x7f80_0001, 0xffff_ffff, 0x8000_0000, 16_777_217];
            // SAFETY: one writable name and a complete source vector.
            unsafe {
                si(1, signed.as_ptr());
                let mut second = 0;
                generate_vao(1, &mut second);
                bind(second);
            }
            assert_eq!(signed_value(1), signed);
            assert_eq!(
                gather::<4>(true, &first).unwrap(),
                [[signed.map(|v| v as u32); 3]; 2]
            );
            assert_eq!(gather::<1>(false, &first), Err(INVALID_OPERATION));
            // SAFETY: one complete vector plus negative null and index tests.
            unsafe {
                ui(1, unsigned.as_ptr());
                ui(MAX as u32, unsigned.as_ptr())
            }
            check(INVALID_VALUE);
            unsafe { ui(1, null()) }
            check(INVALID_VALUE);
            assert_eq!(unsigned_value(), unsigned);
            assert_eq!(gather::<4>(false, &first).unwrap(), [[unsigned; 3]; 2]);
            assert_eq!(gather::<2>(true, &first), Err(INVALID_OPERATION));
            attrib4(1, 0., 0., 0., 1.);
            assert_eq!(gather::<1>(false, &first), Err(INVALID_OPERATION));
            if profile != COMPAT {
                attrib_i(0, -7, 1, 0, 1);
                assert_eq!(signed_value(0), [-7, 1, 0, 1]);
            }
        });
    }
}

#[test]
fn scalar_and_vector_setters_supply_missing_components() {
    for profile in [CORE, COMPAT] {
        context(profile, || {
            let a = -16_777_217;
            let b = 0xff80_0021;
            addr!(c"glVertexAttribI1i", extern "C" fn(u32, i32))(1, a);
            assert_eq!(signed_value(1), [a, 0, 0, 1]);
            addr!(c"glVertexAttribI2i", extern "C" fn(u32, i32, i32))(1, a, -4);
            assert_eq!(signed_value(1), [a, -4, 0, 1]);
            addr!(c"glVertexAttribI3i", extern "C" fn(u32, i32, i32, i32))(1, a, -4, 5);
            assert_eq!(signed_value(1), [a, -4, 5, 1]);
            addr!(c"glVertexAttribI4i", extern "C" fn(u32, i32, i32, i32, i32))(1, a, -4, 5, -8);
            assert_eq!(signed_value(1), [a, -4, 5, -8]);
            addr!(c"glVertexAttribI1ui", extern "C" fn(u32, u32))(1, b);
            assert_eq!(unsigned_value(), [b, 0, 0, 1]);
            addr!(c"glVertexAttribI2ui", extern "C" fn(u32, u32, u32))(1, b, 4);
            assert_eq!(unsigned_value(), [b, 4, 0, 1]);
            addr!(c"glVertexAttribI3ui", extern "C" fn(u32, u32, u32, u32))(1, b, 4, 5);
            assert_eq!(unsigned_value(), [b, 4, 5, 1]);
            addr!(
                c"glVertexAttribI4ui",
                extern "C" fn(u32, u32, u32, u32, u32)
            )(1, b, 4, 5, 8);
            assert_eq!(unsigned_value(), [b, 4, 5, 8]);
            let signed = [a, -2, 3, -8];
            let unsigned = [b, 2, 3, 8];
            for (i, (si, ui)) in [
                (c"glVertexAttribI1iv", c"glVertexAttribI1uiv"),
                (c"glVertexAttribI2iv", c"glVertexAttribI2uiv"),
                (c"glVertexAttribI3iv", c"glVertexAttribI3uiv"),
                (c"glVertexAttribI4iv", c"glVertexAttribI4uiv"),
            ]
            .into_iter()
            .enumerate()
            {
                let put_i = addr!(si, unsafe extern "C" fn(u32, *const i32));
                let put_u = addr!(ui, unsafe extern "C" fn(u32, *const u32));
                // SAFETY: both arrays cover the largest vector.
                unsafe {
                    put_i(1, signed.as_ptr());
                }
                let mut want = [0, 0, 0, 1];
                want[..=i].copy_from_slice(&signed[..=i]);
                assert_eq!(signed_value(1), want);
                unsafe {
                    put_u(1, unsigned.as_ptr());
                }
                let mut want = [0, 0, 0, 1];
                want[..=i].copy_from_slice(&unsigned[..=i]);
                assert_eq!(unsigned_value(), want);
            }
            let bv = addr!(c"glVertexAttribI4bv", unsafe extern "C" fn(u32, *const i8));
            let sv = addr!(c"glVertexAttribI4sv", unsafe extern "C" fn(u32, *const i16));
            let ubv = addr!(c"glVertexAttribI4ubv", unsafe extern "C" fn(u32, *const u8));
            let usv = addr!(
                c"glVertexAttribI4usv",
                unsafe extern "C" fn(u32, *const u16)
            );
            // SAFETY: each narrow source contains exactly four values.
            unsafe {
                bv(1, [-128, 0, -1, 127].as_ptr());
                assert_eq!(signed_value(1), [-128, 0, -1, 127]);
                sv(1, [-32768, 0, -1, 32767].as_ptr());
                assert_eq!(signed_value(1), [-32768, 0, -1, 32767]);
                ubv(1, [255, 0, 128, 1].as_ptr());
                assert_eq!(unsigned_value(), [255, 0, 128, 1]);
                usv(1, [65535, 0, 32768, 1].as_ptr());
                assert_eq!(unsigned_value(), [65535, 0, 32768, 1]);
            }
        });
    }
}

#[test]
fn pure_integer_queries_preserve_raw_words_and_respect_attribute_zero() {
    for profile in PROFILES {
        context(profile, || {
            if profile == COMPAT {
                assert_eq!(signed_value(0), [-5; 4]);
                check(INVALID_OPERATION);
            } else {
                assert_eq!(signed_value(0), [0, 0, 0, 1f32.to_bits() as i32]);
            }
            assert_eq!(unsigned_value(), [0, 0, 0, 1f32.to_bits()]);
            assert_eq!(signed_value(MAX as u32), [-5; 4]);
            check(INVALID_VALUE);
            let raw = [0x7f80_0001, (-0f32).to_bits(), u32::MAX, 1];
            let [x, y, z, w] = raw.map(f32::from_bits);
            attrib4(1, x, y, z, w);
            assert_eq!(signed_value(1), raw.map(|v| v as i32));
            assert_eq!(unsigned_value(), raw);
            let mut vbo = 0;
            // SAFETY: writable name and a buffer-backed offset.
            unsafe {
                generate(1, &mut vbo);
            }
            bind_buffer(ARRAY, vbo);
            integer_pointer(1, 1, 0x1404, 12, 8usize as *const c_void);
            enable(1, true);
            let i = addr!(
                c"glGetVertexAttribIiv",
                unsafe extern "C" fn(u32, u32, *mut i32)
            );
            let u = addr!(
                c"glGetVertexAttribIuiv",
                unsafe extern "C" fn(u32, u32, *mut u32)
            );
            let ptr = addr!(
                c"glGetVertexAttribPointerv",
                unsafe extern "C" fn(u32, u32, *mut *mut c_void)
            );
            for (key, expected) in [
                (0x889f, vbo),
                (0x8622, 1),
                (0x88fd, 1),
                (0x886a, 0),
                (0x8623, 1),
                (0x8625, 0x1404),
                (0x8624, 12),
            ] {
                let mut signed = [-71; 4];
                let mut unsigned = [71; 4];
                // SAFETY: each array is longer than the scalar result.
                unsafe {
                    i(1, key, signed.as_mut_ptr());
                    u(1, key, unsigned.as_mut_ptr());
                }
                assert_eq!(signed, [expected as i32, -71, -71, -71]);
                assert_eq!(unsigned, [expected, 71, 71, 71]);
            }
            let mut src = null_mut();
            // SAFETY: one writable pointer slot.
            unsafe { ptr(1, 0x8645, &mut src) }
            assert_eq!(src as usize, 8);
        })
    }
}
