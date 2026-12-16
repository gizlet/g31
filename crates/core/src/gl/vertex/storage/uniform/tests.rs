use super::*;
use std::ffi::c_void;
fn api() -> &'static g31_abi::GlApi {
    // SAFETY: the driver retains static function tables.
    unsafe { &*crate::gl::table() }
}
macro_rules! get {
    ($n:literal,$t:ty) => {{
        let p = (api().get_proc)($n.as_ptr());
        assert!(!p.is_null());
        std::mem::transmute::<*const c_void, $t>(p)
    }};
}

mod binding;

#[test]
fn indexed_ubo_names_ranges_profiles_and_delete_reuse() {
    // SAFETY: both live CPU contexts use their own TLS bindings.
    unsafe {
        let gl = api();
        let generate_buffers = get!(c"glGenBuffers", unsafe extern "C" fn(i32, *mut u32));
        let del = get!(c"glDeleteBuffers", unsafe extern "C" fn(i32, *const u32));
        let generic = get!(c"glBindBuffer", extern "C" fn(u32, u32));
        let base = get!(c"glBindBufferBase", extern "C" fn(u32, u32, u32));
        let range = get!(
            c"glBindBufferRange",
            extern "C" fn(u32, u32, u32, isize, isize)
        );
        let data = get!(
            c"glBufferData",
            unsafe extern "C" fn(u32, isize, *const c_void, u32)
        );
        let query = get!(
            c"glGetInteger64i_v",
            unsafe extern "C" fn(u32, u32, *mut i64)
        );
        let single = get!(c"glGetIntegerv", unsafe extern "C" fn(u32, *mut i32));
        let err = get!(c"glGetError", extern "C" fn() -> u32);
        let integer = |key| {
            let mut n = -2;
            single(key, &mut n);
            n
        };
        let at = |key, i| {
            let mut p = [123, -2, 72];
            query(key, i, p.as_mut_ptr().add(1));
            assert_eq!((p[0], p[2]), (123, 72));
            p[1]
        };
        for profile in [0x30a0, 0x30a2, g31_abi::DESKTOP_COMPAT] {
            let a = (gl.create)(profile, std::ptr::null_mut());
            let b = (gl.create)(profile, a);
            assert!(!a.is_null() && !b.is_null() && (gl.bind)(a));
            let es = profile == 0x30a0;
            let max = integer(0x8a2f) as u32;
            assert_eq!(max, if es { 72 } else { 36 });
            assert_eq!(integer(0x8a30), 16384);
            assert_eq!(integer(0x8a34), 16);
            let idx = max - 1;
            assert_eq!((integer(BINDING), at(BINDING, idx)), (0, 0));
            assert_eq!(
                (at(START, idx), at(SIZE, idx)),
                if es { (0, 0) } else { (-1, -1) }
            );
            let mut names = [0; 2];
            generate_buffers(2, names.as_mut_ptr());
            let [first, other] = names;
            if !es {
                let exists = get!(c"glIsBuffer", extern "C" fn(u32) -> u8);
                range(TARGET, idx, first, 0, 1);
                assert_eq!(err(), INVALID_VALUE);
                assert_eq!(exists(first), 0);
                assert_eq!(integer(BINDING), 0);
            }
            generic(TARGET, first);
            data(TARGET, 128, std::ptr::null(), 0x88e8);
            let first_bits = 0x7fc0_1234u32;
            let replace = get!(
                c"glBufferSubData",
                unsafe extern "C" fn(u32, isize, isize, *const c_void)
            );
            replace(TARGET, 0, 4, std::ptr::from_ref(&first_bits).cast());
            range(TARGET, idx, first, 16, 79);
            assert_eq!((at(START, idx), at(SIZE, idx)), (16, 79));
            assert_eq!(err(), 0);
            generic(TARGET, other);
            for (i, off, n) in [
                (max, 16, 4),
                (idx, 2, 4),
                (idx, -16, 4),
                (idx, 0, 0),
                (idx, 0, -1),
                (idx, 16, isize::MAX),
            ] {
                range(TARGET, i, first, off, n);
                assert_eq!(err(), INVALID_VALUE);
                assert_eq!(integer(BINDING), other as i32);
                assert_eq!((at(START, idx), at(SIZE, idx)), (16, 79));
            }
            range(TARGET, idx, other, 16, 16);
            if es {
                assert_eq!(err(), 0);
                range(TARGET, idx, first, 1isize << 33, 27);
                assert_eq!(at(START, idx), 1i64 << 33);
                range(TARGET, idx, first, 16, 79);
            } else {
                assert_eq!(err(), INVALID_VALUE);
            }
            assert_eq!(err(), 0);
            let original = current(|c| {
                Ok(c.inputs.uniform.slots[idx as usize]
                    .as_ref()
                    .map(|b| b.store.clone()))
            })
            .unwrap();
            assert!((gl.bind)(b));
            assert_eq!(at(BINDING, idx), 0);
            base(TARGET, idx, first);
            assert_eq!((at(START, idx), at(SIZE, idx)), (0, 0));
            assert!((gl.bind)(a));
            del(1, &first);
            assert_eq!(at(BINDING, idx), 0);
            let mut recycled = 0;
            generate_buffers(1, &mut recycled);
            assert_eq!(first, recycled);
            base(TARGET, idx, recycled);
            let next_bits = 0x8000_0000u32;
            data(TARGET, 4, std::ptr::from_ref(&next_bits).cast(), 0x88e8);
            let word = || current(|c| Ok(super::uniform_words(c, idx, 4, &[0])?[0]));
            assert_eq!(word(), next_bits);
            assert!(!current(|c| Ok(Arc::ptr_eq(
                &original,
                &c.inputs.uniform.slots[idx as usize].as_ref().unwrap().store
            ))));
            assert!((gl.bind)(b));
            assert_eq!(word(), first_bits);
            assert!(current(|c| Ok(Arc::ptr_eq(
                &original,
                &c.inputs.uniform.slots[idx as usize].as_ref().unwrap().store
            ))));
            range(TARGET, idx, 0, -1, 0);
            assert_eq!((integer(BINDING), at(BINDING, idx), err()), (0, 0, 0));
            assert!((gl.unbind)(b));
            (gl.destroy)(b);
            (gl.destroy)(a);
        }
    }
}
