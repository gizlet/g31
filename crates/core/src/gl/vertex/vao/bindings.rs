//! Attributes and buffers apart, as OpenGL ES 3.1 has them. An attribute has a
//! format and names one of the bindings, which has the buffer, the offset, the
//! stride and the divisor.
//!
//! Draws look at nothing but the attributes. These take over what their binding
//! has whenever one of both changes. An array object gets bindings with the
//! first command of this kind. Until then each attribute has a binding of its
//! own, the one with its number, and this is where the older commands put it
//! again later.
use super::*;

/// Between the vertices of a binding, `GL_MAX_VERTEX_ATTRIB_STRIDE`.
const MAX_STRIDE: i32 = 2048;
/// Of an attribute, `GL_MAX_VERTEX_ATTRIB_RELATIVE_OFFSET`.
const MAX_RELATIVE: u32 = 2047;
/// Instances for which an attribute stays the same if its binding has no
/// stride. All vertices of the draw then read the first one.
const ALWAYS: u32 = u32::MAX;

#[derive(Clone, Default)]
struct Slot {
    buffer: Option<Store>,
    client: bool,
    offset: usize,
    stride: usize,
    divisor: u32,
}

#[derive(Clone, Copy)]
struct Place {
    slot: usize,
    offset: usize,
}

pub(super) struct Bindings {
    slots: [Slot; MAX],
    /// Where each attribute gets its data.
    places: [Place; MAX],
}

impl Attribute {
    /// The stride that `glVertexAttribPointer` stands for with zero.
    fn packed(&self) -> usize {
        let packed = matches!(self.ty, SIGNED_PACKED | UNSIGNED_PACKED);
        let count = if packed {
            1
        } else {
            self.size.clamp(1, 4) as usize
        };
        let count = if self.size == BGRA && !packed {
            4
        } else {
            count
        };
        count * scalar_bytes(self.ty).unwrap_or(4)
    }
    fn follow(&mut self, slot: &Slot, offset: usize) {
        self.buffer = slot.buffer.clone();
        self.client = slot.client;
        self.offset = slot.offset + offset;
        self.stride = slot.stride;
        self.divisor = match (slot.stride, slot.divisor) {
            (0, _) => ALWAYS,
            (_, divisor) => divisor,
        };
    }
}

impl Array {
    fn bindings(&mut self) -> &mut Bindings {
        let attrs = &self.attrs;
        self.bindings.get_or_insert_with(|| {
            let slot = |i: usize| {
                let a: &Attribute = &attrs[i];
                Slot {
                    buffer: a.buffer.clone(),
                    client: a.client,
                    offset: a.offset,
                    stride: if a.stride == 0 { a.packed() } else { a.stride },
                    divisor: a.divisor,
                }
            };
            Box::new(Bindings {
                slots: std::array::from_fn(slot),
                places: std::array::from_fn(|slot| Place { slot, offset: 0 }),
            })
        })
    }
    /// Give the attributes of one binding what it has now.
    fn update(&mut self, changed: usize) {
        let Some(bindings) = &self.bindings else {
            return;
        };
        let slot = &bindings.slots[changed];
        for (attr, place) in self.attrs.iter_mut().zip(&bindings.places) {
            if place.slot == changed {
                attr.follow(slot, place.offset);
            }
        }
    }
    /// `glVertexAttribPointer` or `glVertexAttribDivisor` has set `index`,
    /// which stands for its own binding from now on.
    #[cold]
    pub(super) fn own_binding(&mut self, index: usize, pointer: bool) {
        let attr = &self.attrs[index];
        let stride = if attr.stride == 0 {
            attr.packed()
        } else {
            attr.stride
        };
        let (buffer, client, offset) = (attr.buffer.clone(), attr.client, attr.offset);
        let divisor = attr.divisor;
        let bindings = self.bindings();
        let slot = &mut bindings.slots[index];
        if pointer {
            *slot = Slot {
                buffer,
                client,
                offset,
                stride,
                divisor: slot.divisor,
            };
            bindings.places[index].offset = 0;
        } else {
            slot.divisor = divisor;
        }
        bindings.places[index].slot = index;
        self.update(index);
    }
    pub(in crate::gl::vertex) fn forget_bindings(
        &mut self,
        mut forget: impl FnMut(&mut Option<Store>),
    ) {
        for slot in self.bindings.iter_mut().flat_map(|b| &mut b.slots) {
            forget(&mut slot.buffer);
        }
    }
}

/// The array object that is bound. That of the context has no part in this.
fn array(c: &mut Binding) -> Result<&mut Array> {
    let default = c.inputs.vaos.bound == 0;
    if default && (c.client == Client::Es || !c.compatibility) {
        return Err(INVALID_OPERATION);
    }
    c.inputs.vaos.active_mut()
}

fn format(index: u32, mut format: Format, relative: u32) {
    vertices(|c| {
        format.ty = crate::gl::texture::asked::type_of(c.client, format.ty);
        let index = location(index)?;
        if relative > MAX_RELATIVE {
            return Err(INVALID_VALUE);
        }
        format.validate(c.client)?;
        let array = array(c)?;
        let bindings = array.bindings();
        bindings.places[index].offset = relative as usize;
        let slot = bindings.places[index].slot;
        let attr = &mut array.attrs[index];
        attr.size = format.size;
        attr.ty = format.ty;
        attr.normalized = format.normalized;
        attr.integer = format.integer;
        array.update(slot);
        Ok(())
    })
}
extern "C" fn attribute_format(index: u32, size: i32, ty: u32, normalized: u8, relative: u32) {
    let kind = Format {
        size,
        ty,
        normalized: normalized != 0,
        integer: false,
    };
    format(index, kind, relative)
}
extern "C" fn integer_format(index: u32, size: i32, ty: u32, relative: u32) {
    let kind = Format {
        size,
        ty,
        normalized: false,
        integer: true,
    };
    format(index, kind, relative)
}
extern "C" fn attribute_binding(index: u32, binding: u32) {
    vertices(|c| {
        let (index, slot) = (location(index)?, location(binding)?);
        let array = array(c)?;
        array.bindings().places[index].slot = slot;
        array.update(slot);
        Ok(())
    })
}
extern "C" fn bind_vertex_buffer(binding: u32, name: u32, offset: isize, stride: i32) {
    vertices(|c| {
        let slot = location(binding)?;
        let offset = usize::try_from(offset).map_err(|_| INVALID_VALUE)?;
        if !(0..=MAX_STRIDE).contains(&stride) {
            return Err(INVALID_VALUE);
        }
        array(c)?;
        let known = |store: &Store| store.name == name && !store.deleted.load(Ordering::Acquire);
        let present = c.inputs.vaos.active()?.bindings.as_ref();
        let present = present.and_then(|b| b.slots[slot].buffer.clone());
        let buffer = match present.filter(known) {
            _ if name == 0 => None,
            Some(store) => Some(store),
            None => lock(&c.objects).buffers.bind(name, false)?,
        };
        let array = array(c)?;
        let to = &mut array.bindings().slots[slot];
        *to = Slot {
            buffer,
            client: false,
            offset,
            stride: stride as usize,
            divisor: to.divisor,
        };
        array.update(slot);
        Ok(())
    })
}
extern "C" fn binding_divisor(binding: u32, divisor: u32) {
    vertices(|c| {
        let slot = location(binding)?;
        let array = array(c)?;
        array.bindings().slots[slot].divisor = divisor;
        array.update(slot);
        Ok(())
    })
}

/// What `glGetVertexAttrib` answers about the binding of an attribute.
pub(super) fn attribute(array: &Array, index: usize, key: u32) -> Option<i32> {
    let bindings = array.bindings.as_deref();
    Some(match key {
        0x82d4 => bindings.map_or(index, |b| b.places[index].slot) as i32,
        0x82d5 => bindings.map_or(0, |b| b.places[index].offset) as i32,
        // Draws may have another number for a binding without a stride.
        0x88fe => bindings.map(|b| b.slots[b.places[index].slot].divisor)? as i32,
        _ => return None,
    })
}

/// `GL_VERTEX_BINDING_*` of `glGetIntegeri_v`.
pub(in crate::gl::vertex) fn indexed(c: &Binding, name: u32, index: u32) -> Result<i64> {
    let slot = location(index)?;
    let array = c.inputs.vaos.active()?;
    let attr = &array.attrs[slot];
    let own = Slot {
        buffer: attr.buffer.clone(),
        client: attr.client,
        offset: attr.offset,
        stride: attr.stride,
        divisor: attr.divisor,
    };
    let slot = array.bindings.as_ref().map_or(&own, |b| &b.slots[slot]);
    Ok(match name {
        0x82d6 => i64::from(slot.divisor),
        0x82d7 => slot.offset as i64,
        // Sixteen bytes are the initial value, and packed floats have it too.
        0x82d8 if slot.stride == 0 && array.bindings.is_none() => attr.packed() as i64,
        0x82d8 => slot.stride as i64,
        _ => i64::from(number(&slot.buffer)),
    })
}

pub(super) fn lookup(name: &[u8]) -> *const c_void {
    match name {
        b"glVertexAttribFormat" => attribute_format as _,
        b"glVertexAttribIFormat" => integer_format as _,
        b"glVertexAttribBinding" => attribute_binding as _,
        b"glBindVertexBuffer" => bind_vertex_buffer as _,
        b"glVertexBindingDivisor" => binding_divisor as _,
        _ => std::ptr::null(),
    }
}

#[cfg(test)]
mod tests;
