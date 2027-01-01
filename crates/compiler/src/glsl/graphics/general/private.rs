//! Variables in the private memory of a thread.
//!
//! The variables of a shader are in registers as long as there are enough of them, and a
//! subscript that only the running shader knows is a choice between all elements. If that
//! is too much for a shader, it is compiled again with its large variables in memory, and
//! in the end with all of them.
use super::*;
use crate::glsl::graphics::blocks::{Part, Place};
use memory::Reference;

/// How many scalars a variable in memory has at least, from one attempt to the next.
pub(in crate::glsl::graphics) const ATTEMPTS: [usize; 4] = [usize::MAX, 24, 5, 1];
/// Bytes for all of them.
const MAX_PRIVATE: u32 = 16384;

#[derive(Clone, Debug)]
pub(in crate::glsl::graphics) struct Private<'a> {
    name: &'a str,
    place: Place,
    /// Numbers of plain variables and of arrays that were declared before it.
    after: (usize, usize),
}

impl<'a> Reader<'a> {
    /// The innermost variable of this name, if it is in memory.
    pub(super) fn private(&self, name: &str) -> Option<&Place> {
        let found = self.privates.iter().rfind(|p| p.name == name)?;
        let (names, arrays) = found.after;
        let newer = self.names[names..].iter().any(|(n, _)| *n == name)
            || self.local_arrays[arrays..].iter().any(|a| a.name == name);
        (!newer).then_some(&found.place)
    }

    /// Declare a variable in memory, which has `value` at first, or zero as all other
    /// variables. Returns false if it has to be in registers.
    pub(super) fn private_variable(
        &mut self,
        name: &'a str,
        ty: Ty,
        value: Option<&Value>,
        line: usize,
    ) -> Result<bool> {
        if ty.lanes() < self.private_from {
            return Ok(false);
        }
        let dimensions: Vec<u32> = ty.array.list().iter().map(|&n| n.into()).collect();
        let text = match ty.struct_id {
            Some(id) => self.structs[usize::from(id)].name,
            None => plain_name(ty),
        };
        let top = self.private_top;
        let place = self.blocks.workgroup_place(text, &dimensions, top, line)?;
        // A structure can have the name of another one, which is not visible here.
        let fits = |(place, end): &(Place, u32)| *end <= MAX_PRIVATE && self.is_of(place, ty);
        let Some((place, end)) = place.filter(fits) else {
            return Ok(false);
        };
        self.private_top = end;
        self.compute.private_bytes = self.compute.private_bytes.max(end);
        self.privates.push(Private {
            name,
            place: place.clone(),
            after: (self.names.len(), self.local_arrays.len()),
        });
        let nothing = self.undefined_value(ty);
        let first = match value {
            Some(value) => value.clone(),
            None => self.zero_value(ty, line)?,
        };
        self.store_changes(&Reference::private(place), &nothing, &first, line)?;
        Ok(true)
    }
}

impl Reader<'_> {
    /// Whether `place` has a variable of this type.
    fn is_of(&self, place: &Place, ty: Ty) -> bool {
        match place.part() {
            Part::Array(count, _) => {
                ty.is_array()
                    && ty.array.outer() == count as usize
                    && self.is_of(&place.element(), ty.element())
            }
            _ if ty.is_array() => false,
            Part::Record(_) => ty.struct_id.is_some_and(|id| {
                let fields = &self.structs[usize::from(id)].fields;
                let mut all = fields.iter();
                place.fields().len() == fields.len()
                    && all.all(|f| place.field(f.name).is_some_and(|p| self.is_of(&p, f.ty)))
            }),
            Part::Value(shape, _) => {
                let [columns, rows] = [shape.columns, shape.rows].map(usize::from);
                ty.struct_id.is_none()
                    && (ty.width, ty.columns) == (columns * rows, columns)
                    && ty.class == memory::class_of(shape.scalar)
            }
        }
    }
}

/// The name of a type that is no structure.
fn plain_name(ty: Ty) -> &'static str {
    let rows = ty.width / ty.columns;
    let vectors = match ty.class {
        Class::Float => ["float", "vec2", "vec3", "vec4"],
        Class::Sint => ["int", "ivec2", "ivec3", "ivec4"],
        Class::Uint => ["uint", "uvec2", "uvec3", "uvec4"],
        Class::Bool => ["bool", "bvec2", "bvec3", "bvec4"],
        _ => return "",
    };
    match (ty.columns, rows) {
        (1, rows) => vectors[rows - 1],
        (2, 2) => "mat2",
        (2, 3) => "mat2x3",
        (2, 4) => "mat2x4",
        (3, 2) => "mat3x2",
        (3, 3) => "mat3",
        (3, 4) => "mat3x4",
        (4, 2) => "mat4x2",
        (4, 3) => "mat4x3",
        _ => "mat4",
    }
}
