//! Both window-system vendors borrow the provider's current query scope.
//! Never finish timers or TF writes merely because a query was polled.
use crate::Api;
use std::ffi::c_void;

type Proc = *const c_void;
type Pending = extern "C" fn(u32, bool, bool) -> bool;
type Prepare = fn(bool, bool) -> bool;
const RESULT: u32 = 0x8866;
const AVAILABLE: u32 = 0x8867;

/// Install only the four query getters, after negotiating the whole
/// prefix. Old providers and missing entry points keep their original
/// behavior. The vendor validates its current drawable before submitting.
///
/// # Safety
/// The provider and the matching symbol must be resident for this
/// vendor's lifetime. The name determines the exact GL signature.
pub unsafe fn wrap(
    name: &[u8],
    target: Proc,
    core: impl FnOnce() -> Option<&'static Api>,
    prepare: Prepare,
) -> Proc {
    if target.is_null() {
        return target;
    }
    macro_rules! route {
        ($t:ty,$desktop:literal) => {{
            type Call = unsafe extern "C" fn(u32, u32, *mut $t);
            static ENTRY: std::sync::OnceLock<(Call, Pending, Prepare)> =
                std::sync::OnceLock::new();
            // SAFETY: the vendor supplies a live provider and symbol.
            let Some(ext) = core().and_then(|api| unsafe { api.gl_occlusion() }) else {
                return target;
            };
            // SAFETY: this match arm selects the precise GL getter ABI.
            ENTRY.get_or_init(|| {
                (
                    unsafe { std::mem::transmute::<Proc, Call>(target) },
                    ext.pending,
                    prepare,
                )
            });
            unsafe extern "C" fn invoke(id: u32, key: u32, out: *mut $t) {
                let Some(&(call, pending, prepare)) = ENTRY.get() else {
                    return;
                };
                let needed = matches!(key, RESULT | AVAILABLE)
                    && !out.is_null()
                    && pending(id, $desktop, size_of::<$t>() == 8);
                if prepare(needed, key == RESULT) {
                    // SAFETY: GL lends the same scalar output to this call.
                    unsafe { call(id, key, out) }
                }
            }
            invoke as Proc
        }};
    }
    match name {
        b"glGetQueryObjectuiv" => route!(u32, false),
        b"glGetQueryObjectiv" => route!(i32, true),
        b"glGetQueryObjectui64v" => route!(u64, true),
        b"glGetQueryObjecti64v" => route!(i64, true),
        _ => target,
    }
}
