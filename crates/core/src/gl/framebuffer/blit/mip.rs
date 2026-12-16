//! Exercise both sides of a same-name blit before any native allocation.
use super::*;

#[test]
fn blit_selects_distinct_mips_and_keeps_the_es_same_image_error() {
    // SAFETY: borrow the resident command table and release the only
    // context after all typed calls. No render file is associated.
    unsafe {
        let api = &*crate::gl::table();
        let token = (api.create)(0x30a0, std::ptr::null_mut());
        assert!(!token.is_null() && (api.bind)(token));
        macro_rules! get {
            ($name:literal,$ty:ty) => {{
                let raw = (api.get_proc)($name.as_ptr());
                assert!(!raw.is_null());
                std::mem::transmute::<*const c_void, $ty>(raw)
            }};
        }
        let gen_textures = get!(c"glGenTextures", unsafe extern "C" fn(i32, *mut u32));
        let bind_texture = get!(c"glBindTexture", extern "C" fn(u32, u32));
        let allocate = get!(c"glTexStorage2D", extern "C" fn(u32, i32, u32, i32, i32));
        let error = get!(c"glGetError", extern "C" fn() -> u32);
        let mut tex = 0;
        gen_textures(1, &mut tex);
        bind_texture(TEXTURE_2D, tex);
        allocate(TEXTURE_2D, 4, RGBA8, 8, 8);
        let mut frame = [0; 2];
        generate::<true>(2, frame.as_mut_ptr());
        bind(READ, frame[0]);
        bind(DRAW, frame[1]);
        attach_texture(READ, COLOR0 + 3, TEXTURE_2D, tex, 1);
        routing::read(COLOR0 + 3);
        for level in [2, 1, 3] {
            attach_texture(DRAW, COLOR0, TEXTURE_2D, tex, level);
            assert_eq!(error(), 0);
            current(|c| {
                let a = Side::select(&c.frames, READ, null())?;
                let b = Side::select(&c.frames, DRAW, null())?;
                assert_eq!(a.same_image(&b, Some(0)), level == 1);
                let side = 8 >> level;
                let request = Request {
                    src: [0, 0, 4, 4],
                    dst: [0, 0, side, side],
                    mask: COLOR,
                    filter: 0x2600,
                };
                let plan = select(c, request, &a, &b);
                if level == 1 {
                    assert!(matches!(plan, Err(INVALID_OPERATION)));
                } else {
                    let selected = plan?.unwrap();
                    assert_eq!(selected.src.size, [4, 4]);
                    assert_eq!(selected.dst.size, [side as u32; 2]);
                    assert_eq!(selected.slots, 1);
                    assert_eq!(selected.src.color, RGBA8);
                }
                Ok(())
            });
            assert_eq!(error(), 0);
        }
        assert!((api.unbind)(token));
        (api.destroy)(token);
    }
}
