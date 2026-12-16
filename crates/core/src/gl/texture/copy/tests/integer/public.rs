//! Full GLES read-FBO resolution, pixel transfer and publication through
//! the same ABI used by EGL. No default surface or render device is needed.
use super::*;
use std::ptr::null_mut;

const FBO: u32 = 0x8d40;
const COLOR: u32 = 0x8ce0;
const COMPLETE: u32 = 0x8cd5;

#[test]
fn integer_frame_copy_uses_exact_selected_mips_and_preserves_old_generations() {
    for (format, ty) in [(R32I, INT), (R32UI, UINT)] {
        // SAFETY: all calls target the resident table. The context and
        // caller-owned slices remain live until the corresponding calls end.
        unsafe {
            let gl = &*crate::gl::table();
            let api = crate::TABLE.frame_copy().unwrap();
            let token = (gl.create)(0x30a0, null_mut());
            assert!(!token.is_null() && (gl.bind)(token));
            macro_rules! get {
                ($name:literal,$ty:ty) => {{
                    let p = (gl.get_proc)($name.as_ptr());
                    assert!(!p.is_null());
                    std::mem::transmute::<*const c_void, $ty>(p)
                }};
            }
            let generate = get!(c"glGenFramebuffers", unsafe extern "C" fn(i32, *mut u32));
            let bind_frame = get!(c"glBindFramebuffer", extern "C" fn(u32, u32));
            let attach = get!(
                c"glFramebufferTexture2D",
                extern "C" fn(u32, u32, u32, u32, i32)
            );
            let status = get!(c"glCheckFramebufferStatus", extern "C" fn(u32) -> u32);
            let error = get!(c"glGetError", extern "C" fn() -> u32);
            let names = get!(c"glGenTextures", unsafe extern "C" fn(i32, *mut u32));
            let select = get!(c"glBindTexture", extern "C" fn(u32, u32));
            let allocate = get!(c"glTexStorage2D", extern "C" fn(u32, i32, u32, i32, i32));
            let upload = get!(
                c"glTexSubImage2D",
                unsafe extern "C" fn(u32, i32, i32, i32, i32, i32, u32, u32, *const c_void)
            );
            let parameter = get!(c"glTexParameteri", extern "C" fn(u32, u32, i32));
            let mut ids = [0; 3];
            names(3, ids.as_mut_ptr());
            let [src, defined, updated] = ids;
            let mut fbo = 0;
            generate(1, &mut fbo);
            bind_frame(FBO, fbo);
            let guard = 0x9876_5432u32;
            let sentinels = [guard; 12];
            for (t, pixels) in [(src, &VALUES), (updated, &sentinels)] {
                select(TARGET, t);
                allocate(TARGET, 2, format, 8, 6);
                upload(
                    TARGET,
                    1,
                    0,
                    0,
                    4,
                    3,
                    RED_INTEGER,
                    ty,
                    pixels.as_ptr().cast(),
                );
            }
            let check_as = |t: u32, want: [u32; 12], kind: u32| {
                attach(FBO, COLOR, TARGET, t, 1);
                assert_eq!(status(FBO), COMPLETE);
                let mut out = [guard; 14];
                (api.base.read)(
                    0,
                    0,
                    4,
                    3,
                    RED_INTEGER,
                    kind,
                    out.as_mut_ptr().add(1).cast(),
                );
                assert_eq!(error(), 0);
                assert_eq!(&out[1..13], &want);
                assert_eq!([out[0], out[13]], [guard; 2]);
            };
            let check = |t, want| check_as(t, want, ty);
            let copy = |req| (api.copy_tex)(req, null());
            check(src, VALUES);
            select(TARGET, defined);
            parameter(TARGET, BASE_LEVEL, 1);
            parameter(TARGET, MAX_LEVEL, 1);
            assert_eq!(
                copy(Request {
                    internal: format,
                    ..request()
                }),
                0
            );
            check(defined, VALUES);
            select(TARGET, updated);
            assert_eq!(
                copy(Request {
                    internal: format,
                    ..request()
                }),
                INVALID_OPERATION
            );
            assert_eq!(
                copy(Request {
                    sub: true,
                    internal: 0,
                    rect: [-1, 0, 4, 2],
                    dst: [0, 1],
                    ..request()
                }),
                0
            );
            let mut expected = sentinels;
            expected[5..8].copy_from_slice(&VALUES[..3]);
            expected[9..12].copy_from_slice(&VALUES[4..7]);
            check(updated, expected);
            // Disjoint regions of the same name and same mip.
            assert_eq!(
                copy(Request {
                    sub: true,
                    internal: 0,
                    rect: [1, 2, 2, 1],
                    dst: [0, 0],
                    ..request()
                }),
                0
            );
            expected.copy_within(9..11, 0);
            check(updated, expected);
            check(src, VALUES);
            // A cropped subimage clamps only the written words, even in
            // immutable storage. The first row contains both integer limits.
            let mut cross = 0;
            names(1, &mut cross);
            let (to, kind, bound) = if format == R32I {
                (R32UI, UINT, 0)
            } else {
                (R32I, INT, i32::MAX as u32)
            };
            select(TARGET, cross);
            allocate(TARGET, 2, to, 8, 6);
            upload(
                TARGET,
                1,
                0,
                0,
                4,
                3,
                RED_INTEGER,
                kind,
                sentinels.as_ptr().cast(),
            );
            assert_eq!(error(), 0);
            assert_eq!(
                copy(Request {
                    sub: true,
                    internal: 0,
                    rect: [-1, 0, 4, 2],
                    dst: [0, 1],
                    ..request()
                }),
                0
            );
            let mut converted = sentinels;
            converted[5..8].copy_from_slice(&[bound, bound, 0x7fff_ffff]);
            converted[9..12].copy_from_slice(&[1, 0x0100_0001, 0]);
            check_as(cross, converted, kind);
            check(src, VALUES);
            // A failed redefinition must preserve the prior image.
            select(TARGET, defined);
            assert_eq!(
                copy(Request {
                    internal: to,
                    ..request()
                }),
                INVALID_OPERATION
            );
            check(defined, VALUES);
            assert!((gl.unbind)(token));
            (gl.destroy)(token);
        }
    }
}
