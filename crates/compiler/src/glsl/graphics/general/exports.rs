//! The outputs of a vertex shader under the names that an application has for
//! them when it asks for transform feedback.
use super::*;

/// A variable that a vertex shader writes for the next stage, or a block of
/// them that has a name for its instance.
#[derive(Clone, Debug)]
struct Export<'a> {
    name: &'a str,
    ty: Ty,
    /// Its first vector among those that the shader writes.
    first: usize,
}

#[derive(Clone, Debug, Default)]
pub(in crate::glsl::graphics) struct Exports<'a> {
    list: Vec<Export<'a>>,
    structs: Vec<StructDef<'a>>,
}

/// What a name stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::glsl::graphics) struct Exported {
    pub ty: Ty,
    pub vectors: (usize, usize),
}

impl<'a> Exports<'a> {
    pub(super) fn add(&mut self, name: &'a str, ty: Ty, first: usize) {
        self.list.push(Export { name, ty, first });
    }

    /// Keep the structures that a name can lead into.
    pub(super) fn finish(mut self, structs: Vec<StructDef<'a>>) -> Self {
        if self.list.iter().any(|e| e.ty.struct_id.is_some()) {
            self.structs = structs;
        }
        self
    }

    fn count(&self, ty: Ty) -> usize {
        let element = match ty.struct_id {
            Some(id) => {
                let fields = &self.structs[usize::from(id)].fields;
                fields.iter().map(|f| self.count(f.ty)).sum()
            }
            None => ty.columns,
        };
        element * ty.array.all()
    }

    /// The variable, element or member `path`. A structure as a whole has no
    /// place in a buffer.
    pub fn find(&self, path: &str) -> Option<Exported> {
        let split = |path: &'_ str| path.find(['.', '[']).unwrap_or(path.len());
        let (name, mut rest) = path.split_at(split(path));
        let export = self.list.iter().find(|e| e.name == name)?;
        let (mut ty, mut first) = (export.ty, export.first);
        while !rest.is_empty() {
            if let Some(member) = rest.strip_prefix('.') {
                let (name, behind) = member.split_at(split(member));
                let id = ty.struct_id.filter(|_| !ty.is_array())?;
                let fields = &self.structs[usize::from(id)].fields;
                let at = fields.iter().position(|f| f.name == name)?;
                first += fields[..at].iter().map(|f| self.count(f.ty)).sum::<usize>();
                (ty, rest) = (fields[at].ty, behind);
            } else {
                let (number, behind) = rest[1..].split_once(']')?;
                let digits = !number.is_empty() && number.bytes().all(|b| b.is_ascii_digit());
                let k: usize = number.parse().ok().filter(|_| digits)?;
                if k >= ty.array.outer() {
                    return None;
                }
                ty = ty.element();
                first += k * self.count(ty);
                rest = behind;
            }
        }
        ty.struct_id.is_none().then(|| Exported {
            ty,
            vectors: (first, self.count(ty)),
        })
    }
}
