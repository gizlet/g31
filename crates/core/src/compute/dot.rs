//! Dot tokens carry the specialization-resolved grid and native input shape.
//! Packed words and true four-component byte vectors share machine code,
//! with different feature requirements enforced by the calling ICD.
use super::{Buffer, CStr, Device, Handle, allocate, c_char, null_mut, release};
use g31_abi::DotInfo;
use g31_compiler::dot::{self, Module};
use g31_linux::Dispatch1D;

pub(super) unsafe extern "C" fn compile(
    code: *const u32,
    words: usize,
    entry: *const c_char,
    specs: *const u32,
    count: usize,
    out: *mut DotInfo,
) -> Handle {
    if out.is_null() || !out.is_aligned() {
        return null_mut();
    }
    unsafe {
        out.write(DotInfo::default());
    }
    if code.is_null()
        || !code.is_aligned()
        || !(5..=32768).contains(&words)
        || entry.is_null()
        || count > 62
        || count != 0 && (specs.is_null() || !specs.is_aligned())
    {
        return null_mut();
    }
    // SAFETY: the caller owns the aligned input arrays and terminated
    // entry name. The resulting program retains no input pointers.
    let (code, name, values) = unsafe {
        (
            std::slice::from_raw_parts(code, words),
            CStr::from_ptr(entry).to_str(),
            if count == 0 {
                &[][..]
            } else {
                std::slice::from_raw_parts(specs.cast::<[u32; 2]>(), count)
            },
        )
    };
    let Ok(name) = name else { return null_mut() };
    let Ok(module) = dot::reflect(code, name, values) else {
        return null_mut();
    };
    let info = DotInfo {
        set: module.set,
        binding: module.binding,
        local_x: module.local_x,
        width: module.shape.width(),
        components: module.shape.components(),
        packed: module.packed.into(),
        maintenance4: module.maintenance4.into(),
    };
    if !(1..=64).contains(&info.local_x)
        || info.packed != 0 && (info.width, info.components) != (8, 4)
        || module.shape.push_words() > 9
    {
        return null_mut();
    }
    let token = allocate(module);
    if !token.is_null() {
        unsafe {
            out.write(info);
        }
    }
    token.cast()
}

pub(super) unsafe extern "C" fn destroy(token: Handle) {
    // SAFETY: a null token or the last reference to this compiler's result.
    unsafe { release(token.cast::<Module>()) }
}

pub(super) fn check(
    m: &Module,
    bytes: usize,
    offset: u64,
    groups: u32,
    range: u64,
    capacity: u64,
) -> Option<Dispatch1D> {
    let grid = Dispatch1D::new(groups, m.local_x).ok()?;
    let need = u64::from(groups) * u64::from(m.local_x) * g31_abi::DOT_STRIDE;
    if bytes != m.shape.push_words() * 4
        || !offset.is_multiple_of(4)
        || range < need
        || offset.checked_add(range)? > capacity
    {
        return None;
    }
    Some(grid)
}

pub(super) unsafe extern "C" fn submit(
    device: Handle,
    token: Handle,
    push: *const u8,
    bytes: usize,
    buffer: Handle,
    offset: u64,
    groups: u32,
    range: u64,
) -> Handle {
    if device.is_null()
        || !device.cast::<Device>().is_aligned()
        || token.is_null()
        || !token.cast::<Module>().is_aligned()
        || buffer.is_null()
        || !buffer.cast::<Buffer>().is_aligned()
        || push.is_null()
    {
        return null_mut();
    }
    // SAFETY: the owner pins the device, immutable compiler token and
    // buffer through dispatch. The job independently owns its BO leases.
    let (d, m, b) = unsafe {
        (
            &*device.cast::<Device>(),
            &*token.cast::<Module>(),
            &*buffer.cast::<Buffer>(),
        )
    };
    let Some(grid) = check(m, bytes, offset, groups, range, b.size()) else {
        return null_mut();
    };
    let mut params = [0; 9];
    let input = &mut params[..m.shape.push_words()];
    for (i, word) in input.iter_mut().enumerate() {
        // SAFETY: read only the checked input length, with no alignment requirement.
        *word = u32::from_le(unsafe { push.add(4 * i).cast::<u32>().read_unaligned() });
    }
    crate::fence::issue(|| d.dispatch_dot(m.shape, grid, b, offset, input, &[]))
}
