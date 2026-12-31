//! What a vertex shader gives to the fragment shader, on the side of either of them,
//! under the names that an application has for it: when it asks for transform feedback,
//! and in the queries about a program with only one of the stages.
use super::*;

/// A variable, or a block of them that has a name for its instance.
#[derive(Clone, Debug)]
struct Exchanged<'a> {
    name: &'a str,
    ty: Ty,
    /// Its first vector among those of the shader.
    first: usize,
}

#[derive(Clone, Debug, Default)]
pub(in crate::glsl::graphics) struct Exchange<'a> {
    list: Vec<Exchanged<'a>>,
    structs: Vec<StructDef<'a>>,
}

/// What a name stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::glsl::graphics) struct Found {
    pub ty: Ty,
    pub vectors: (usize, usize),
}

impl<'a> Exchange<'a> {
    pub(super) fn add(&mut self, name: &'a str, ty: Ty, first: usize) {
        self.list.push(Exchanged { name, ty, first });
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
    pub fn find(&self, path: &str) -> Option<Found> {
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
        ty.struct_id.is_none().then(|| Found {
            ty,
            vectors: (first, self.count(ty)),
        })
    }

    /// All variables. The members of a structure are variables of their own, and so are
    /// the elements of an array with structures.
    pub fn variables(&self) -> Vec<(String, Found)> {
        let mut all = Vec::new();
        for Exchanged { name, ty, first } in &self.list {
            self.take_apart((*name).to_owned(), *ty, *first, &mut all);
        }
        all
    }

    fn take_apart(&self, name: String, ty: Ty, first: usize, all: &mut Vec<(String, Found)>) {
        let parts = ty.struct_id.is_some() || ty.element().is_array();
        if ty.is_array() && parts {
            let element = ty.element();
            for k in 0..ty.array.outer() {
                let first = first + k * self.count(element);
                self.take_apart(format!("{name}[{k}]"), element, first, all);
            }
        } else if let Some(id) = ty.struct_id {
            let mut first = first;
            for field in &self.structs[usize::from(id)].fields {
                self.take_apart(format!("{name}.{}", field.name), field.ty, first, all);
                first += self.count(field.ty);
            }
        } else {
            let vectors = (first, self.count(ty));
            all.push((name, Found { ty, vectors }));
        }
    }
}
