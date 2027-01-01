//! Exercise every query width and target through the resident GL ABI.
use super::*;
use std::ptr::null_mut;

#[test]
fn mapped_ranges_reject_draws_and_only_flushed_bytes_reach_the_next_snapshot() {
    // SAFETY: both the GL session and all borrowed data live through the call.
    unsafe {
        let gl = api();
        let names = get!(c"glGenBuffers", unsafe extern "C" fn(i32, *mut u32));
        let attach = get!(c"glBindBufferBase", extern "C" fn(u32, u32, u32));
        let range = get!(
            c"glBindBufferRange",
            extern "C" fn(u32, u32, u32, isize, isize)
        );
        let data = get!(
            c"glBufferData",
            unsafe extern "C" fn(u32, isize, *const c_void, u32)
        );
        let map = get!(
            c"glMapBufferRange",
            unsafe extern "C" fn(u32, isize, isize, u32) -> *mut c_void
        );
        let flush = get!(
            c"glFlushMappedBufferRange",
            extern "C" fn(u32, isize, isize)
        );
        let unmap = get!(c"glUnmapBuffer", extern "C" fn(u32) -> u8);
        let error = get!(c"glGetError", extern "C" fn() -> u32);
        for profile in [0x30a2, g31_abi::DESKTOP_COMPAT, 0x30a0] {
            let c = (gl.create)(profile, null_mut());
            assert!(!c.is_null() && (gl.bind)(c));
            let mut id = 0;
            names(1, &mut id);
            attach(TARGET, 0, id);
            let start = [0x12345678u32; 16];
            data(TARGET, 64, start.as_ptr().cast(), 0x88e8);
            range(TARGET, 0, id, 16, 19);
            assert_eq!(error(), 0);
            let read = |block, offsets: &[u32]| {
                current(|c| Ok(Some(uniform_words(c, 0, block, offsets)))).unwrap()
            };
            // The last word of a block ends behind the range.
            assert_eq!(read(20, &[0, 16]).unwrap(), [start[0], 0]);
            let prior = read(16, &[12, 0]).unwrap();
            let p = map(TARGET, 16, 16, 2 | 16).cast::<u32>();
            assert!(!p.is_null());
            p.write_unaligned(0x7fc12345);
            p.add(3).write_unaligned(0xffff0001);
            flush(TARGET, 12, 4);
            assert_eq!(read(16, &[12, 0]), Err(INVALID_OPERATION));
            assert_eq!(unmap(TARGET), 1);
            assert_eq!(prior, [start[0]; 2]);
            assert_eq!(read(16, &[12, 0]).unwrap(), [0xffff0001, start[0]]);
            data(TARGET, 16, start.as_ptr().cast(), 0x88e8);
            assert_eq!(read(16, &[0]).unwrap(), [0]);
            attach(TARGET, 0, id);
            assert_eq!(read(16, &[12]).unwrap(), [start[0]]);
            assert_eq!(error(), 0);
            assert!((gl.unbind)(c));
            (gl.destroy)(c);
        }
    }
}

#[test]
fn high_names_wide_ranges_and_uniform_barriers_do_not_mutate_other_targets() {
    // SAFETY: the thread owns an ES core context and writable query slots.
    unsafe {
        let gl = api();
        let c = (gl.create)(0x30a0, null_mut());
        assert!(!c.is_null() && (gl.bind)(c));
        let attach = get!(c"glBindBufferBase", extern "C" fn(u32, u32, u32));
        let range = get!(
            c"glBindBufferRange",
            extern "C" fn(u32, u32, u32, isize, isize)
        );
        let query = get!(
            c"glGetInteger64i_v",
            unsafe extern "C" fn(u32, u32, *mut i64)
        );
        let small = get!(c"glGetIntegeri_v", unsafe extern "C" fn(u32, u32, *mut i32));
        let generic = get!(c"glGetInteger64v", unsafe extern "C" fn(u32, *mut i64));
        let del = get!(c"glDeleteBuffers", unsafe extern "C" fn(i32, *const u32));
        let error = get!(c"glGetError", extern "C" fn() -> u32);
        let barrier = get!(c"glMemoryBarrier", extern "C" fn(u32));
        let region = get!(c"glMemoryBarrierByRegion", extern "C" fn(u32));
        let at = |k| {
            let mut n = 0;
            query(k, 1, &mut n);
            n
        };
        let high = u32::MAX - 7;
        attach(0x90d2, 1, 7);
        attach(0x8c8e, 1, 9);
        range(TARGET, 1, high, 1isize << 34, (1isize << 33) + 3);
        assert_eq!(error(), 0);
        assert_eq!((at(START), at(SIZE)), (1i64 << 34, (1i64 << 33) + 3));
        assert_eq!(
            (at(BINDING), at(0x90d3), at(0x8c8f)),
            (i64::from(high), 7, 9)
        );
        let mut generic_name = 0;
        generic(BINDING, &mut generic_name);
        assert_eq!(generic_name, i64::from(high));
        let mut narrow = 0;
        small(BINDING, 1, &mut narrow);
        assert_eq!(narrow as u32, high);
        small(START, 1, &mut narrow);
        assert_eq!(narrow, i32::MAX);
        barrier(4);
        region(4);
        assert_eq!(error(), 0);
        region(4 | 1);
        assert_eq!(error(), INVALID_VALUE);
        del(1, &high);
        assert_eq!((at(BINDING), at(0x90d3), at(0x8c8f)), (0, 7, 9));
        let mut untouched = 17;
        query(BINDING, 72, &mut untouched);
        assert_eq!((error(), untouched), (INVALID_VALUE, 17));
        assert!((gl.unbind)(c));
        (gl.destroy)(c);
    }
}
