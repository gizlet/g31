//! Legacy uploads record pixels after unpacking. Names, current unit and
//! the definition of each destination image are looked up at replay.
use super::*;
use std::ffi::c_void;
use std::ptr::null_mut;

const TARGET: u32 = 0x0de1;
const RGBA: u32 = 0x1908;
const U8: u32 = 0x1401;
const UNPACK: u32 = 0x88ec;
const INITIAL: [u8; 16] = [0x53; 16];

macro_rules! commands {
    ($($field:ident: $ty:ty = $name:literal;)+) => {
        struct Gl {
            context: g31_abi::Handle,
            $($field: $ty,)+
        }
        impl Gl {
            fn open() -> Self {
                // SAFETY: a local compatibility context with no render file.
                // Each entry below has its named OpenGL C signature.
                unsafe {
                    let api = &*super::super::dispatch::table();
                    let context = (api.create)(g31_abi::DESKTOP_COMPAT, null_mut());
                    assert!(!context.is_null() && (api.bind)(context));
                    Self {
                        context,
                        $($field: {
                            let addr = (api.get_proc)($name.as_ptr());
                            assert!(!addr.is_null(), "missing {:?}", $name);
                            std::mem::transmute::<*const c_void, $ty>(addr)
                        },)+
                    }
                }
            }
        }
    }
}
commands! {
    create: extern "C" fn(u32, u32) = c"glNewList";
    finish: extern "C" fn() = c"glEndList";
    call: extern "C" fn(u32) = c"glCallList";
    delete: extern "C" fn(u32, i32) = c"glDeleteLists";
    begin: extern "C" fn(u32) = c"glBegin";
    end: extern "C" fn() = c"glEnd";
    active: extern "C" fn(u32) = c"glActiveTexture";
    bind: extern "C" fn(u32, u32) = c"glBindTexture";
    remove: unsafe extern "C" fn(i32, *const u32) = c"glDeleteTextures";
    image: unsafe extern "C" fn(u32, i32, i32, i32, i32, i32, u32, u32, *const c_void) = c"glTexImage2D";
    sub: unsafe extern "C" fn(u32, i32, i32, i32, i32, i32, u32, u32, *const c_void) = c"glTexSubImage2D";
    read: unsafe extern "C" fn(u32, i32, u32, u32, *mut c_void) = c"glGetTexImage";
    unpack: extern "C" fn(u32, i32) = c"glPixelStorei";
    buffer: extern "C" fn(u32, u32) = c"glBindBuffer";
    data: unsafe extern "C" fn(u32, isize, *const c_void, u32) = c"glBufferData";
    release: unsafe extern "C" fn(i32, *const u32) = c"glDeleteBuffers";
    gen_fb: unsafe extern "C" fn(i32, *mut u32) = c"glGenFramebuffers";
    bind_fb: extern "C" fn(u32, u32) = c"glBindFramebuffer";
    attach: extern "C" fn(u32, u32, u32, u32, i32) = c"glFramebufferTexture2D";
    integer: unsafe extern "C" fn(u32, *mut i32) = c"glGetIntegerv";
    error: extern "C" fn() -> u32 = c"glGetError";
}
impl Drop for Gl {
    fn drop(&mut self) {
        // SAFETY: release the unique test owner after unbinding.
        unsafe {
            let api = &*super::super::dispatch::table();
            (api.unbind)(self.context);
            (api.destroy)(self.context);
        }
    }
}
impl Gl {
    fn define(&self, rgba: &[u8; 16]) {
        // SAFETY: two complete 2x2 RGBA8 rows, default unpack state.
        unsafe { (self.image)(TARGET, 0, 0x8058, 2, 2, 0, RGBA, U8, rgba.as_ptr().cast()) }
    }
    #[track_caller]
    fn expect(&self, rgba: [u8; 16]) {
        assert_eq!((self.error)(), 0);
        let mut bytes = [0u8; 16];
        // SAFETY: every destination defined by these tests is 2x2 RGBA8
        // with default pack state and no pixel pack buffer.
        unsafe { (self.read)(TARGET, 0, RGBA, U8, bytes.as_mut_ptr().cast()) }
        assert_eq!((self.error)(), 0);
        assert_eq!(bytes, rgba);
    }
}

#[test]
fn compiled_pixels_follow_recorded_binding_and_survive_source_and_texture_deletion() {
    let gl = Gl::open();
    (gl.bind)(TARGET, 11);
    gl.define(&INITIAL);
    (gl.create)(1, COMPILE);
    (gl.active)(UNIT0 + 2);
    (gl.bind)(TARGET, 23);
    let mut pixels = [7u8; 16];
    gl.define(&pixels);
    pixels.fill(0);
    // SAFETY: one full RGBA8 pixel, consumed before the box is dropped.
    let patch = Box::new([1u8, 2, 3, 4]);
    unsafe { (gl.sub)(TARGET, 0, 1, 1, 1, 1, RGBA, U8, patch.as_ptr().cast()) }
    drop(patch);
    (gl.finish)();
    gl.expect(INITIAL);
    (gl.create)(2, COMPILE);
    (gl.call)(1);
    (gl.finish)();
    gl.expect(INITIAL);
    let mut expected = [7; 16];
    expected[12..].copy_from_slice(&[1, 2, 3, 4]);
    (gl.call)(2);
    gl.expect(expected);
    // SAFETY: the recorded name is rebound to a fresh object at replay.
    unsafe { (gl.remove)(1, &23) }
    (gl.active)(UNIT0);
    gl.expect(INITIAL);
    (gl.call)(1);
    gl.expect(expected);
}

#[test]
fn compile_and_execute_captures_pbo_rows_once_and_resolves_subimage_at_replay() {
    let gl = Gl::open();
    for name in [31, 32] {
        (gl.bind)(TARGET, name);
        gl.define(&INITIAL);
    }
    (gl.buffer)(UNPACK, 8);
    (gl.unpack)(0xcf2, 3);
    (gl.unpack)(0xcf3, 1);
    (gl.unpack)(0xcf4, 1);
    (gl.unpack)(0xcf5, 8);
    // Three pixels per row round up to 16 bytes. The skipped row and
    // pixel place the first texel 20 bytes after the supplied PBO offset.
    let mut bytes = [0xa5u8; 52];
    bytes[32..36].copy_from_slice(&[11, 12, 13, 14]);
    bytes[48..52].copy_from_slice(&[21, 22, 23, 24]);
    let mut updated = INITIAL;
    updated[4..8].copy_from_slice(&bytes[32..36]);
    updated[12..16].copy_from_slice(&bytes[48..52]);
    // SAFETY: address 12 is a byte offset into the bound 52-byte store.
    unsafe {
        (gl.data)(UNPACK, 52, bytes.as_ptr().cast(), 0x88e0);
        assert_eq!((gl.error)(), 0);
        (gl.create)(3, COMPILE_AND_EXECUTE);
        (gl.sub)(TARGET, 0, 1, 0, 1, 2, RGBA, U8, 12usize as *const c_void);
        (gl.finish)();
    }
    gl.expect(updated);
    bytes.fill(0);
    // SAFETY: replace the unpack store with one byte, too short for replay.
    unsafe { (gl.data)(UNPACK, 1, bytes.as_ptr().cast(), 0x88e0) }
    for (key, value) in [(0xcf2, 0), (0xcf3, 0), (0xcf4, 0), (0xcf5, 4)] {
        (gl.unpack)(key, value)
    }
    (gl.active)(UNIT0 + 1);
    (gl.bind)(TARGET, 31);
    gl.expect(INITIAL);
    (gl.call)(3);
    gl.expect(updated);
    // SAFETY: the list owns its bytes independently of this buffer.
    unsafe { (gl.release)(1, &8) }
    gl.define(&INITIAL);
    (gl.call)(3);
    gl.expect(updated);
}

#[test]
fn upload_budget_failure_preserves_old_body_and_replay_rejects_inside_begin() {
    let gl = Gl::open();
    (gl.bind)(TARGET, 17);
    gl.define(&INITIAL);
    (gl.create)(4, COMPILE);
    gl.define(&[76; 16]);
    (gl.finish)();
    gl.expect(INITIAL);
    (gl.begin)(4);
    (gl.call)(4);
    (gl.end)();
    assert_eq!((gl.error)(), INVALID_OPERATION);
    gl.expect(INITIAL);

    let budget = current(|c| Ok(Some(lock(&c.objects).lists.budget.clone()))).unwrap();
    let cost = budget.load(Ordering::Acquire);
    assert!(cost >= size_of::<Op>() + 16 && cost < LIST_BYTES);
    (gl.create)(4, COMPILE_AND_EXECUTE);
    // Leave precisely one byte less than a complete second image command.
    budget.store(LIST_BYTES - cost + 1, Ordering::Release);
    gl.define(&[99; 16]);
    assert_eq!((gl.error)(), OUT_OF_MEMORY);
    budget.store(cost, Ordering::Release);
    (gl.finish)();
    assert_eq!((gl.error)(), OUT_OF_MEMORY);
    assert_eq!(budget.load(Ordering::Acquire), cost);
    gl.expect(INITIAL);

    current(|c| {
        // A nested call has room for two opcodes but no payload bytes.
        let mut replay = Execution {
            draw: super::super::legacy_draw::submit,
            left: 2,
            error: None,
        };
        replay.visit(c, &Op::Call(4), 0);
        assert_eq!(replay.error, Some(OUT_OF_MEMORY));
        Ok(())
    });
    gl.expect(INITIAL);
    (gl.call)(4);
    gl.expect([76; 16]);
    (gl.delete)(4, 1);
    assert_eq!(budget.load(Ordering::Acquire), 0);
}

#[test]
fn subimage_requires_a_destination_only_during_replay() {
    let gl = Gl::open();
    (gl.bind)(TARGET, 38);
    (gl.create)(6, COMPILE);
    let pixel = [11u8, 22, 33, 44];
    // SAFETY: one tightly packed RGBA8 texel.
    unsafe { (gl.sub)(TARGET, 0, 0, 0, 1, 1, RGBA, U8, pixel.as_ptr().cast()) }
    (gl.finish)();
    assert_eq!((gl.error)(), 0);
    (gl.call)(6);
    assert_eq!((gl.error)(), INVALID_OPERATION);
    gl.define(&INITIAL);
    (gl.call)(6);
    let mut expected = INITIAL;
    expected[..4].copy_from_slice(&pixel);
    gl.expect(expected);
}

#[test]
fn replay_drains_only_the_attachment_being_overwritten() {
    let gl = Gl::open();
    // SAFETY: the context remains bound for the whole test. It deliberately
    // lacks a render file, so attempting to submit cannot succeed.
    let api = unsafe { &*super::super::dispatch::table() };
    (api.configure)(2, 2, false);
    (gl.bind)(TARGET, 19);
    gl.define(&INITIAL);
    (gl.create)(9, COMPILE);
    gl.define(&[97; 16]);
    (gl.finish)();
    let mut frame = 0;
    // SAFETY: one writable framebuffer name.
    unsafe { (gl.gen_fb)(1, &mut frame) };
    const FBO: u32 = 0x8d40;
    (gl.bind_fb)(FBO, frame);
    (gl.attach)(FBO, 0x8ce0, TARGET, 19, 0);
    assert_eq!((gl.error)(), 0);
    assert_eq!((api.clear_mask)(0x4000, 0), 0);
    assert!((api.pending)());

    (gl.bind)(TARGET, 20);
    (gl.call)(9);
    assert_eq!((gl.error)(), 0);
    assert!((api.pending)());
    (gl.bind)(TARGET, 19);
    (gl.call)(9);
    assert_eq!((gl.error)(), INVALID_OPERATION);
    assert!((api.pending)());
    let mut bound = 0;
    // SAFETY: GL_TEXTURE_BINDING_2D writes exactly one integer.
    unsafe { (gl.integer)(0x8069, &mut bound) };
    assert_eq!(bound, 19);
    // Discard the test pass, then inspect both generations in host memory.
    (api.begin)(0);
    (gl.bind_fb)(FBO, 0);
    gl.expect(INITIAL);
    (gl.bind)(TARGET, 20);
    gl.expect([97; 16]);
}

#[test]
fn capture_oom_before_opcode_allocation_cannot_publish_a_partial_redefinition() {
    let gl = Gl::open();
    (gl.bind)(TARGET, 17);
    gl.define(&INITIAL);
    (gl.create)(4, COMPILE);
    gl.define(&[67; 16]);
    (gl.finish)();
    gl.expect(INITIAL);

    (gl.create)(4, COMPILE);
    gl.define(&[98; 16]);
    // SAFETY: an uninitialized RGBA8 definition with no unpack buffer.
    // This legal extent requires 128 MiB, above the share-group limit.
    unsafe { (gl.image)(TARGET, 0, 0x8058, 8192, 4096, 0, RGBA, U8, std::ptr::null()) };
    assert_eq!((gl.error)(), OUT_OF_MEMORY);
    (gl.finish)();
    assert_eq!((gl.error)(), OUT_OF_MEMORY);
    gl.expect(INITIAL);
    (gl.call)(4);
    gl.expect([67; 16]);
}
