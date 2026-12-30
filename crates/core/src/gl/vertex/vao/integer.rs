//! Pure integer attributes never enter the floating-point decoder.
//! Signed source components sign extend, unsigned ones zero extend.
use super::*;

fn words(ty: u32, src: &[u8]) -> Result<[u32; 4]> {
    let width = scalar_bytes(ty)?;
    let mut words = [0, 0, 0, 1];
    for (lane, bytes) in words.iter_mut().zip(src.chunks_exact(width)) {
        *lane = match ty {
            0x1400 => i32::from(bytes[0] as i8) as u32,
            0x1401 => u32::from(bytes[0]),
            0x1402 => i32::from(i16::from_le_bytes(bytes.try_into().unwrap())) as u32,
            0x1403 => u32::from(u16::from_le_bytes(bytes.try_into().unwrap())),
            0x1404 | 0x1405 => u32::from_le_bytes(bytes.try_into().unwrap()),
            _ => return Err(INVALID_ENUM),
        }
    }
    Ok(words)
}

type Positions = Vec<[[f32; 2]; 3]>;
impl Arrays {
    fn integer_input(&self, location: usize, signed: bool) -> Result<&Attribute> {
        let attr = self.active()?.attrs.get(location).ok_or(INVALID_VALUE)?;
        // A mismatched shader input has undefined values (GL 3.1 §2.7
        // and ES 3.2 §§10.2–10.3). Reject rather than silently converting.
        if attr.enabled
            && (!attr.integer
                || attr.normalized
                || !matches!(attr.ty, 0x1400..=0x1405)
                || attr.ty.is_multiple_of(2) != signed
                || !(1..=4).contains(&attr.size))
        {
            return Err(INVALID_OPERATION);
        }
        Ok(attr)
    }

    /// # Safety
    /// Both client attributes must remain readable through this draw.
    pub(in crate::gl::vertex) unsafe fn gather_flat(
        &self,
        position: usize,
        integer: usize,
        order: &VertexOrder,
    ) -> Result<(Positions, FlatWords)> {
        if order.width != 3 {
            return Err(INVALID_OPERATION);
        }
        let pos = self.active()?.attrs.get(position).ok_or(INVALID_VALUE)?;
        let attr = self.integer_input(integer, true)?;
        if pos.enabled && pos.integer {
            return Err(INVALID_OPERATION);
        }
        // Interleaved position and int inputs share one lock and visit
        // each assembled index once, with independent instance divisors.
        if pos.enabled
            && attr.enabled
            && let (Some(vbo), Some(ibo)) = (&pos.buffer, &attr.buffer)
            && Arc::ptr_eq(vbo, ibo)
        {
            let n = (order.indices.len() / 3)
                .checked_mul(order.instances)
                .ok_or(OUT_OF_MEMORY)?;
            let mut xy = Vec::new();
            let mut first = Vec::new();
            xy.try_reserve_exact(n).map_err(|_| OUT_OF_MEMORY)?;
            first.try_reserve_exact(n).map_err(|_| OUT_OF_MEMORY)?;
            let bytes = scalar_bytes(attr.ty)? * attr.size as usize;
            let pin = storage::readable(vbo)?;
            for (instance, indices) in order.rows() {
                let mut positions = [[0.; 2]; 3];
                let mut components = [[0]; 3];
                for (lane, &vertex) in indices.iter().enumerate() {
                    // SAFETY: the pinned VBO covers both checked source slices.
                    let [x, y, ..] =
                        unsafe { pos.read_source(Some(&pin.data), pos.element(vertex, instance))? };
                    positions[lane] = [x, y];
                    // SAFETY: the offset and stride are checked against that same pin.
                    let src = unsafe {
                        attr.row(Some(&pin.data), attr.element(vertex, instance), bytes)?
                    };
                    components[lane][0] = words(attr.ty, src)?[0];
                }
                xy.push(positions);
                first.push(components);
            }
            return Ok((xy, first));
        }
        // SAFETY: client storage is borrowed only during the respective
        // gathers. Disjoint stores are never locked simultaneously.
        unsafe {
            Ok((
                self.gather(position, order)?,
                self.gather_integer(integer, order, true)?,
            ))
        }
    }

    /// What a shader reads from an array, integers as the bits of floats. A
    /// sign that does not match is up to the application.
    ///
    /// # Safety
    /// The same as for `gather_with`.
    pub(in crate::gl::vertex) unsafe fn gather_lanes<T>(
        &self,
        location: usize,
        integers: bool,
        order: &VertexOrder,
        mut convert: impl FnMut([[f32; 4]; 3]) -> T,
    ) -> Result<Vec<T>> {
        if !integers {
            // SAFETY: the caller has made the same promise.
            return unsafe { self.gather_with(location, false, order, convert) };
        }
        let attr = self.active()?.attrs.get(location).ok_or(INVALID_VALUE)?;
        if attr.enabled && !attr.integer {
            return Err(INVALID_OPERATION);
        }
        let current = || Ok(self.values[location].words());
        let read = |a: &Attribute, data: Option<&[u8]>, index| {
            let bytes = scalar_bytes(a.ty)? * a.size as usize;
            // SAFETY: shared gather checks the source kind and holds its pin.
            words(a.ty, unsafe { a.row(data, index, bytes)? })
        };
        self.gather_rows_with_attr(attr, order, current, read, |rows| {
            convert(rows.map(|v| v.map(f32::from_bits)))
        })
    }

    /// # Safety
    /// Each enabled client attribute must remain live through the gather.
    pub(in crate::gl::vertex) unsafe fn gather_integer<const N: usize>(
        &self,
        location: usize,
        order: &VertexOrder,
        signed: bool,
    ) -> Result<Vec<[[u32; N]; 3]>> {
        const { assert!(N >= 1 && N <= 4) }
        let attr = self.integer_input(location, signed)?;
        self.gather_rows_with_attr(
            attr,
            order,
            || match self.values[location] {
                Value::Initial => Ok([0, 0, 0, 1]),
                Value::Signed(v) if signed => Ok(v.map(|x| x as u32)),
                Value::Unsigned(v) if !signed => Ok(v),
                _ => Err(INVALID_OPERATION),
            },
            |a, data, index| {
                let bytes = scalar_bytes(a.ty)? * a.size as usize;
                // SAFETY: shared gather checks the source kind and holds its pin.
                words(a.ty, unsafe { a.row(data, index, bytes)? })
            },
            |tri| tri.map(|v| std::array::from_fn(|i| v[i])),
        )
    }
}

fn desktop(index: u32, value: Value) {
    within(|c| {
        if c.client == Client::Es {
            return Err(INVALID_OPERATION);
        }
        set_current(c, location(index)?, value)
    })
}
extern "C" fn i1(i: u32, x: i32) {
    desktop(i, Value::Signed([x, 0, 0, 1]))
}
extern "C" fn i2(i: u32, x: i32, y: i32) {
    desktop(i, Value::Signed([x, y, 0, 1]))
}
extern "C" fn i3(i: u32, x: i32, y: i32, z: i32) {
    desktop(i, Value::Signed([x, y, z, 1]))
}
extern "C" fn u1(i: u32, x: u32) {
    desktop(i, Value::Unsigned([x, 0, 0, 1]))
}
extern "C" fn u2(i: u32, x: u32, y: u32) {
    desktop(i, Value::Unsigned([x, y, 0, 1]))
}
extern "C" fn u3(i: u32, x: u32, y: u32, z: u32) {
    desktop(i, Value::Unsigned([x, y, z, 1]))
}

unsafe extern "C" fn vector<const TY: u32, const N: usize>(index: u32, src: *const c_void) {
    within(|c| {
        if c.client == Client::Es && (N != 4 || !matches!(TY, 0x1404 | 0x1405)) {
            return Err(INVALID_OPERATION);
        }
        let i = location(index)?;
        if src.is_null() {
            return Err(INVALID_VALUE);
        }
        let n = N * scalar_bytes(TY)?;
        // SAFETY: caller supplies N components of the type named by the GL entry.
        let value = words(TY, unsafe { std::slice::from_raw_parts(src.cast(), n) })?;
        let value = if TY.is_multiple_of(2) {
            Value::Signed(value.map(|x| x as i32))
        } else {
            Value::Unsigned(value)
        };
        set_current(c, i, value)
    })
}

pub(super) fn lookup(name: &[u8]) -> *const c_void {
    match name {
        b"glVertexAttribI1i" => i1 as _,
        b"glVertexAttribI2i" => i2 as _,
        b"glVertexAttribI3i" => i3 as _,
        b"glVertexAttribI1ui" => u1 as _,
        b"glVertexAttribI2ui" => u2 as _,
        b"glVertexAttribI3ui" => u3 as _,
        b"glVertexAttribI1iv" => vector::<0x1404, 1> as _,
        b"glVertexAttribI2iv" => vector::<0x1404, 2> as _,
        b"glVertexAttribI3iv" => vector::<0x1404, 3> as _,
        b"glVertexAttribI4iv" => vector::<0x1404, 4> as _,
        b"glVertexAttribI1uiv" => vector::<0x1405, 1> as _,
        b"glVertexAttribI2uiv" => vector::<0x1405, 2> as _,
        b"glVertexAttribI3uiv" => vector::<0x1405, 3> as _,
        b"glVertexAttribI4uiv" => vector::<0x1405, 4> as _,
        b"glVertexAttribI4bv" => vector::<0x1400, 4> as _,
        b"glVertexAttribI4ubv" => vector::<0x1401, 4> as _,
        b"glVertexAttribI4sv" => vector::<0x1402, 4> as _,
        b"glVertexAttribI4usv" => vector::<0x1403, 4> as _,
        _ => null(),
    }
}
#[cfg(test)]
mod tests;
