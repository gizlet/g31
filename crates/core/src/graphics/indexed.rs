//! One ABI call gathers a private RG32F stream. The callback retains no
//! caller pointers. The ordinary fence covers the gather and its validation.
use super::{Buffer, Device, Handle, null_mut};
use g31_abi::{GATHER_BYTES, VertexGather};

fn translate(v: VertexGather) -> Option<g31_linux::VertexGather> {
    if !matches!(v.width, 2 | 4)
        || !v.index_offset.is_multiple_of(u64::from(v.width))
        || !(3..=3066).contains(&v.count)
        || !v.count.is_multiple_of(3)
        || v.attribute > 2047
        || v.stride > 2048
        || !v.stride.is_multiple_of(4)
        || !v
            .vertex_offset
            .checked_add(u64::from(v.attribute))?
            .is_multiple_of(4)
        || v.robust > 1
    {
        return None;
    }
    Some(g31_linux::VertexGather {
        index_offset: v.index_offset,
        vertex_offset: v.vertex_offset,
        vertex_bytes: v.vertex_bytes,
        width: v.width,
        count: v.count,
        base: v.base,
        attribute: v.attribute,
        stride: v.stride,
        robust: v.robust != 0,
    })
}

fn spans(v: &g31_linux::VertexGather, indices: u64, vertices: u64, scratch: u64) -> bool {
    v.vertex_bytes != 0
        && scratch >= GATHER_BYTES
        && v.index_offset
            .checked_add(u64::from(v.width) * u64::from(v.count))
            .is_some_and(|end| end <= indices)
        && v.vertex_offset
            .checked_add(v.vertex_bytes)
            .is_some_and(|end| end <= vertices)
}

pub(super) unsafe extern "C" fn gather(
    device: Handle,
    indices: Handle,
    vertices: Handle,
    scratch: Handle,
    request: *const VertexGather,
) -> Handle {
    if device.is_null()
        || !device.cast::<Device>().is_aligned()
        || request.is_null()
        || !request.is_aligned()
        || [indices, vertices, scratch]
            .iter()
            .any(|p| p.is_null() || !p.cast::<Buffer>().is_aligned())
        || scratch == indices
        || scratch == vertices
    {
        return null_mut();
    }
    // SAFETY: the ICD holds all opaque handles and this immutable request
    // through the call. Read the request only once. Buffer leases transfer
    // to the Linux retirement service on successful submission.
    let Some(v) = translate(unsafe { request.read() }) else {
        return null_mut();
    };
    let (d, i, b, s) = unsafe {
        (
            &*device.cast::<Device>(),
            &*indices.cast::<Buffer>(),
            &*vertices.cast::<Buffer>(),
            &*scratch.cast::<Buffer>(),
        )
    };
    if [i, b, s].iter().any(|bo| bo.file_id() != d.id()) || !spans(&v, i.size(), b.size(), s.size())
    {
        return null_mut();
    }
    crate::fence::issue(|| d.gather_vertices(i, b, s, v))
}

#[cfg(test)]
mod tests;
