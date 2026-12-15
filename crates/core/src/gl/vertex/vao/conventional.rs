//! Compatibility client arrays belong to the VAO, just like generic inputs.
//! Texture coordinate pointers are selected by GL_CLIENT_ACTIVE_TEXTURE.
use super::*;
use crate::gl::{
    legacy,
    texture::{UNIT0, UNITS},
};

pub(super) const VERTEX: u32 = 0x8074;
const NORMAL: u32 = 0x8075;
const COLOR: u32 = 0x8076;
const TEX: u32 = 0x8078;

fn key(c: &Binding, name: u32) -> Result<u32> {
    if !c.compatibility {
        return Err(INVALID_OPERATION);
    }
    match name {
        VERTEX | COLOR | NORMAL => Ok(name),
        TEX => Ok(UNIT0 + c.inputs.client_unit),
        _ => Err(INVALID_ENUM),
    }
}

fn client_array(c: &mut Binding, name: u32) -> Result<&mut Attribute> {
    let slot = key(c, name)?;
    let arrays = &mut c.inputs.vaos.active_mut()?.conventional;
    if !arrays.contains_key(&slot) {
        arrays.try_reserve(1).map_err(|_| OUT_OF_MEMORY)?;
    }
    Ok(arrays.entry(slot).or_default())
}
extern "C" fn enable<const ON: bool>(name: u32) {
    command(|c| {
        client_array(c, name)?.enabled = ON;
        Ok(())
    })
}
extern "C" fn client_texture(unit: u32) {
    command(|c| {
        if !c.compatibility {
            return Err(INVALID_OPERATION);
        }
        let unit = unit.wrapping_sub(UNIT0);
        if unit as usize >= UNITS {
            return Err(INVALID_ENUM);
        }
        c.inputs.client_unit = unit;
        Ok(())
    })
}
extern "C" fn pointer<const KIND: u32>(size: i32, ty: u32, stride: i32, ptr: *const c_void) {
    command(|c| {
        key(c, KIND)?;
        let size_ok = match KIND {
            VERTEX => (2..=4).contains(&size),
            COLOR => matches!(size, 3 | 4 | BGRA),
            NORMAL => size == 3,
            _ => (1..=4).contains(&size),
        };
        if !size_ok || stride < 0 {
            return Err(INVALID_VALUE);
        }
        let format = Format {
            size,
            ty,
            normalized: matches!(KIND, NORMAL | COLOR),
            integer: false,
        };
        format.validate(c.client)?;
        if !matches!(
            ty,
            0x1402 | 0x1404 | FLOAT | DOUBLE | HALF | SIGNED_PACKED | UNSIGNED_PACKED
        ) && KIND != COLOR
            && !(KIND == NORMAL && ty == 0x1400)
        {
            return Err(INVALID_ENUM);
        }
        let buffer = c.inputs.array.clone();
        let client = buffer.is_none() && !ptr.is_null();
        if client && (c.inputs.vaos.bound != 0 || (ptr as usize) < CLIENT_MIN) {
            return Err(INVALID_OPERATION);
        }
        let attr = client_array(c, KIND)?;
        *attr = Attribute {
            buffer,
            client,
            enabled: attr.enabled,
            offset: ptr as usize,
            stride: stride as usize,
            size,
            ty,
            normalized: format.normalized,
            integer: false,
            divisor: 0,
        };
        Ok(())
    })
}
extern "C" fn normal(ty: u32, stride: i32, ptr: *const c_void) {
    pointer::<NORMAL>(3, ty, stride, ptr)
}
fn array(c: &Binding, name: u32) -> Result<Option<&Attribute>> {
    Ok(c.inputs.vaos.active()?.conventional.get(&key(c, name)?))
}
pub(in crate::gl::vertex) fn integer(c: &Binding, name: u32) -> Result<i32> {
    let (kind, field) = match name {
        0x84e1 => return Ok((UNIT0 + c.inputs.client_unit) as i32),
        VERTEX | NORMAL | COLOR | TEX => {
            return Ok(array(c, name)?.is_some_and(|a| a.enabled).into());
        }
        0x807a..=0x807c => (VERTEX, name - 0x807a),
        0x807e..=0x807f => (NORMAL, name - 0x807d),
        0x8081..=0x8083 => (COLOR, name - 0x8081),
        0x8088..=0x808a => (TEX, name - 0x8088),
        0x8896..=0x8898 | 0x889a => (VERTEX + name - 0x8896, 3),
        _ => return Err(INVALID_ENUM),
    };
    let default = Attribute::default();
    let attr = array(c, kind)?.unwrap_or(&default);
    Ok(match field {
        0 => attr.size,
        1 => attr.ty as i32,
        2 => attr.stride as i32,
        _ => number(&attr.buffer),
    })
}
unsafe extern "C" fn get_pointer(name: u32, out: *mut *const c_void) {
    command(|c| {
        if !c.compatibility {
            return Err(INVALID_OPERATION);
        }
        if out.is_null() {
            return Err(INVALID_VALUE);
        }
        let kind = match name {
            0x808e..=0x8090 | 0x8092 => VERTEX + name - 0x808e,
            _ => return Err(INVALID_ENUM),
        };
        let offset = array(c, kind)?.map_or(0, |a| a.offset);
        // SAFETY: one writable GLvoid* supplied by the caller.
        unsafe { out.write_unaligned(std::ptr::with_exposed_provenance(offset)) };
        Ok(())
    })
}

// Read one complete stream under its own lock. A VBO may contain several
// interleaved arrays and the element data, so never nest these locks.
unsafe fn capture(
    c: &mut Binding,
    mode: Option<u32>,
    indices: &[usize],
    instances: usize,
) -> Result<()> {
    let arrays = &c.inputs.vaos;
    let attributes = &arrays.active()?.conventional;
    let n = indices.len().checked_mul(instances).ok_or(OUT_OF_MEMORY)?;
    let enabled = attributes.values().filter(|a| a.enabled).count();
    if n > legacy::MAX_VERTICES || n.saturating_mul(enabled) > 1 << 20 {
        return Err(OUT_OF_MEMORY);
    }
    let mut streams = Vec::new();
    streams
        .try_reserve_exact(enabled)
        .map_err(|_| OUT_OF_MEMORY)?;
    for (&kind, attr) in attributes.iter().filter(|(_, a)| a.enabled) {
        let bytes = attr.buffer.as_ref().map(storage::readable).transpose()?;
        if bytes.as_ref().is_some_and(|b| b.mapping.is_some())
            || (bytes.is_none() && (arrays.bound != 0 || !attr.client))
        {
            return Err(INVALID_OPERATION);
        }
        let data = bytes.as_ref().map(|b| b.data.as_slice());
        let mut values = Vec::new();
        values.try_reserve_exact(n).map_err(|_| OUT_OF_MEMORY)?;
        for &index in indices {
            // SAFETY: client data stays live until draw/ArrayElement returns.
            // Buffer offsets are bounded against the locked byte store.
            values.push(unsafe { attr.read_source(data, index)? });
        }
        for _ in 1..instances {
            values.extend_from_within(..indices.len())
        }
        streams.push((kind, values));
    }
    // glArrayElement emits the vertex after every other enabled attribute.
    streams.sort_unstable_by_key(|(kind, _)| (*kind == VERTEX, *kind));
    legacy::array_elements(c, mode, n, &streams)
}

unsafe extern "C" fn element(index: i32) {
    current(|c| {
        if !c.compatibility {
            return Err(INVALID_OPERATION);
        }
        if index < 0 {
            return Err(INVALID_VALUE);
        }
        // SAFETY: one readable element per enabled client array.
        unsafe { capture(c, None, &[index as usize], 1) }
    })
}
pub(in crate::gl::vertex) unsafe fn draw(
    c: &mut Binding,
    mode: u32,
    first: usize,
    count: usize,
    index: Option<(usize, usize)>,
    instances: usize,
    base: i32,
) -> Result<()> {
    if mode > 9 {
        return Err(INVALID_ENUM);
    }
    if instances == 0 || count == 0 {
        return Ok(());
    }
    if count.saturating_mul(instances) > legacy::MAX_VERTICES {
        return Err(OUT_OF_MEMORY);
    }
    // SAFETY: first copy the complete element sequence, then the active
    // client arrays. Compilation of a display list retains no host pointers.
    unsafe {
        let restart = index.and_then(|(_, width)| c.inputs.feedback.restart(c.client, width));
        let order = VertexOrder::elements(
            &c.inputs.vaos,
            first,
            count,
            index,
            instances,
            base,
            restart,
        )?;
        if restart.is_some() || instances > 1 {
            // A new instance is also a primitive boundary. Assemble once,
            // before duplicating the conventional client-array streams.
            let expanded = order.assemble(mode, restart.is_some())?;
            if expanded.indices.is_empty() {
                return Ok(());
            }
            let class = match mode {
                0 => 0,
                1..=3 => 1,
                _ => 4,
            };
            capture(c, Some(class), &expanded.indices, instances)
        } else {
            capture(c, Some(mode), &order.indices, instances)
        }
    }
}
pub(in crate::gl::vertex) fn lookup(name: &[u8]) -> *const c_void {
    match name {
        b"glEnableClientState" => enable::<true> as _,
        b"glDisableClientState" => enable::<false> as _,
        b"glVertexPointer" => pointer::<VERTEX> as _,
        b"glNormalPointer" => normal as _,
        b"glColorPointer" => pointer::<COLOR> as _,
        b"glTexCoordPointer" => pointer::<TEX> as _,
        b"glArrayElement" => element as _,
        b"glGetPointerv" => get_pointer as _,
        b"glClientActiveTexture" | b"glClientActiveTextureARB" => client_texture as _,
        _ => std::ptr::null(),
    }
}
