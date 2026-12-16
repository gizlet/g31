use super::*;
use std::ptr::null_mut;

mod current_values;
mod streams;

const CORE: u32 = 0x30a2;
const COMPAT: u32 = g31_abi::DESKTOP_COMPAT;
const ES: u32 = 0x30a0;
const PROFILES: [u32; 3] = [CORE, COMPAT, ES];

fn api() -> &'static g31_abi::GlApi {
    // SAFETY: resident GL function table.
    unsafe { &*crate::gl::table() }
}
fn check(err: u32) {
    let raw = unsafe { (api().get_proc)(c"glGetError".as_ptr()) };
    assert!(!raw.is_null());
    // SAFETY: glGetError takes no arguments and returns a GLenum.
    let f = unsafe { std::mem::transmute::<*const c_void, extern "C" fn() -> u32>(raw) };
    assert_eq!(f(), err);
}

macro_rules! addr {
    ($name:expr,$ty:ty) => {{
        // SAFETY: each call gives the signature for a resident GL function.
        unsafe {
            let f = (api().get_proc)($name.as_ptr());
            assert!(!f.is_null(), "{:?}", $name);
            std::mem::transmute::<*const c_void, $ty>(f)
        }
    }};
}
use addr;

fn context(profile: u32, f: impl FnOnce()) {
    // SAFETY: the test owns the context and writable name.
    unsafe {
        let ctx = (api().create)(profile, null_mut());
        assert!(!ctx.is_null() && (api().bind)(ctx));
        let mut id = 0;
        generate_vao(1, &mut id);
        bind(id);
        check(0);
        f();
        check(0);
        assert!((api().unbind)(ctx));
        (api().destroy)(ctx);
    }
}
fn inspect<T>(f: impl FnOnce(&Binding) -> T) -> T {
    current(|c| Ok(Some(f(c)))).unwrap()
}
fn gather<const N: usize>(signed: bool, order: &VertexOrder) -> Result<Vec<[[u32; N]; 3]>> {
    // SAFETY: all enabled pointers in these tests are valid for this call.
    inspect(|c| unsafe { c.inputs.vaos.gather_integer::<N>(1, order, signed) })
}
fn order(
    first: usize,
    count: usize,
    index: Option<(usize, usize)>,
    instances: usize,
    base: i32,
) -> Result<VertexOrder> {
    // SAFETY: indices come from the complete element buffer or DrawArrays.
    inspect(|c| unsafe {
        VertexOrder::primitives(c, TRIANGLES, first, count, index, instances, base)
    })
}
