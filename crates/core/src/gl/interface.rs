//! GL attribute locations belong to an executable, independently of the
//! dense attribute indices used in the GPU descriptor table.
use super::{Locations, MAX_ATTRIBS, MAX_INPUTS, VERTEX_NUMBER, objects::*};
use g31_compiler::graphics::{
    NO_ATTRIBUTE, Program, VERTEX_ID,
    blocks::{Scalar, Shape},
};
use std::{borrow::Cow, collections::HashMap};

#[derive(Default)]
pub(super) struct Bindings(HashMap<Vec<u8>, u8>);

impl Bindings {
    pub fn bind(&mut self, slot: u32, name: &[u8]) -> Result<()> {
        if slot as usize >= MAX_ATTRIBS {
            return Err(INVALID_VALUE);
        }
        if name.starts_with(b"gl_") {
            return Err(INVALID_OPERATION);
        }
        if let Some(old) = self.0.get_mut(name) {
            *old = slot as u8;
        } else {
            self.0.try_reserve(1).map_err(|_| OUT_OF_MEMORY)?;
            let mut key = Vec::new();
            key.try_reserve_exact(name.len())
                .map_err(|_| OUT_OF_MEMORY)?;
            key.extend_from_slice(name);
            self.0.insert(key, slot as u8);
        }
        Ok(())
    }

    pub fn resolve(&self, program: &Program) -> std::result::Result<Locations, String> {
        let [position, uv, color] = program.attribute_locations();
        let flat = program
            .flat_integer_location()
            .map(u8::try_from)
            .transpose()
            .map_err(|_| "integer attribute location out of range")?;
        let mut assigned: [Option<u8>; MAX_INPUTS] = if program.is_general() {
            let attrs = program.general_attributes();
            std::array::from_fn(|i| attrs.get(i).and_then(|a| a.location))
        } else if let Some(attrs) = program.four_attributes() {
            std::array::from_fn(|i| attrs.get(i).and_then(|a| a.1))
        } else {
            let first = [position, uv, color, flat];
            std::array::from_fn(|i| *first.get(i)?)
        };
        let mut used = [false; MAX_ATTRIBS];
        let general = program.general_attributes();
        for (loc, input) in assigned.iter_mut().zip(general) {
            if matches!(input.name.as_str(), NO_ATTRIBUTE | VERTEX_ID) {
                *loc = Some(VERTEX_NUMBER as u8);
            }
        }
        // A matrix has as many locations in a row as it has columns. Some of
        // its columns may be unused, even the first.
        let columns = |index: usize| {
            general
                .get(index)
                .map_or((0, 1), |a| (a.column, usize::from(a.columns)))
        };
        // Ignore inactive names. Reserve all active explicit locations and
        // API bindings before choosing a slot for any automatic assignment.
        let mut first = [None; MAX_INPUTS];
        for input in attributes(program).filter(|a| a.name != VERTEX_ID) {
            let (column, count) = columns(input.index);
            let slot = assigned[input.index]
                .map(|slot| slot - column)
                .or_else(|| self.0.get(input.name.as_bytes()).copied());
            let Some(slot) = slot else {
                continue;
            };
            let slots = usize::from(slot)..usize::from(slot) + count;
            let Some(taken) = used.get_mut(slots) else {
                return Err(format!(
                    "attribute {} exceeds the attribute limit",
                    input.name
                ));
            };
            if taken.contains(&true) {
                return Err(format!("active attributes overlap at location {slot}"));
            }
            taken.fill(true);
            first[input.index] = Some(slot);
        }
        for input in attributes(program).filter(|a| a.name != VERTEX_ID) {
            let slot = &mut first[input.index];
            if slot.is_none() {
                let (_, count) = columns(input.index);
                let free = used
                    .windows(count)
                    .position(|slots| !slots.contains(&true))
                    .ok_or("too many active attributes")?;
                used[free..free + count].fill(true);
                *slot = Some(free as u8);
            }
        }
        for input in attributes(program).filter(|a| a.name != VERTEX_ID) {
            let slot = first[input.index].unwrap();
            assigned[input.index] = Some(slot + columns(input.index).0);
            for (i, a) in general.iter().enumerate() {
                if a.name == input.name {
                    assigned[i] = Some(slot + a.column);
                }
            }
        }
        Ok(assigned.map(|s| s.unwrap_or(0)))
    }
}

pub(super) struct Variable<'a> {
    pub name: Cow<'a, str>,
    pub ty: u32,
    pub index: usize,
}

/// The type of a variable with so many numbers in so many columns.
fn numeric_type(scalar: Scalar, components: u8, columns: u8) -> u32 {
    block_type(Shape {
        scalar,
        columns,
        rows: components / columns,
    })
}
fn float_type(components: u8) -> u32 {
    numeric_type(Scalar::Float, components, 1)
}

pub(super) fn attributes(p: &Program) -> impl Iterator<Item = Variable<'_>> {
    let attrs: [Option<Variable<'_>>; MAX_INPUTS] = if p.is_general() {
        let general = p.general_attributes();
        std::array::from_fn(|i| {
            let a = general.get(i)?;
            if a.name == NO_ATTRIBUTE || general[..i].iter().any(|b| b.name == a.name) {
                return None;
            }
            Some(Variable {
                name: Cow::from(&a.name),
                ty: numeric_type(a.scalar, a.components * a.columns, a.columns),
                index: i,
            })
        })
    } else if let Some(extra) = p.four_attributes() {
        std::array::from_fn(|i| {
            extra.get(i).map(|a| Variable {
                name: Cow::from(&a.0),
                ty: float_type([3, 3, 4, 4][i]),
                index: i,
            })
        })
    } else {
        fn floats(name: Option<&str>, width: u8, index: usize) -> Option<Variable<'_>> {
            name.map(|name| Variable {
                name: Cow::from(name),
                ty: float_type(width),
                index,
            })
        }
        let mut all = [const { None }; MAX_INPUTS];
        all[0] = floats(p.active_attribute(), p.position_components(), 0);
        all[1] = floats(p.uv_attribute(), 2, 1);
        all[2] = floats(p.color_attribute(), 4, 2);
        all[3] = p.flat_integer_attribute().map(|name| Variable {
            name: Cow::from(name),
            ty: 0x1404,
            index: 3,
        });
        all
    };
    attrs.into_iter().flatten()
}

pub(super) fn uniforms(p: &Program) -> impl Iterator<Item = Variable<'_>> {
    p.public_uniforms()
        .iter()
        .enumerate()
        .map(|(index, u)| Variable {
            // The name of an array is that of its first element.
            name: if u.array_len > 1 {
                Cow::from(format!("{}[0]", u.name))
            } else {
                Cow::from(&u.name)
            },
            ty: numeric_type(u.scalar, u.components, u.columns),
            index,
        })
        .chain((0..p.sampler_count()).filter_map(|i| {
            p.sampler_at(i).map(|name| Variable {
                name: Cow::from(name),
                ty: p.buffer_sampler_type().unwrap_or_else(|| {
                    use g31_compiler::graphics::SamplerKind;
                    // The types for textures of floats and of integers with and
                    // without a sign.
                    let types = match p.sampler_kind(i) {
                        SamplerKind::Tex2D => [0x8b5e, 0x8dca, 0x8dd2],
                        SamplerKind::Tex3D => [0x8b5f, 0x8dcb, 0x8dd3],
                        SamplerKind::Cube => [0x8b60, 0x8dcc, 0x8dd4],
                        SamplerKind::Tex2DShadow => [0x8b62; 3],
                        SamplerKind::Tex2DArray => [0x8dc1, 0x8dcf, 0x8dd7],
                        SamplerKind::Tex2DArrayShadow => [0x8dc4; 3],
                        SamplerKind::CubeShadow => [0x8dc5; 3],
                        SamplerKind::Tex2DMS => [0x9108, 0x9109, 0x910a],
                        SamplerKind::Buffer => [0x8dc2, 0x8dd0, 0x8dd8],
                    };
                    types[p.sampler_texels(i) as usize]
                }),
                index: p.public_uniforms().len() + i,
            })
        }))
}

/// The location of a uniform with exactly this name, or of the first element
/// of an array with this name.
pub(super) fn find_uniform(p: &Program, name: &[u8]) -> Option<i32> {
    let same = |v: &Variable<'_>| {
        let own = v.name.as_bytes();
        own == name || own.strip_suffix(b"[0]") == Some(name)
    };
    uniforms(p).find(same).map(|v| v.index as i32)
}

/// Number of elements of a variable outside of all blocks.
pub(super) fn array_size(link: &Link, var: &Variable<'_>) -> i32 {
    let program = link.binary().ok();
    let uniform = program.and_then(|p| p.public_uniforms().get(var.index));
    uniform.map_or(1, |u| i32::from(u.array_len))
}

pub(super) fn max_name<'a>(vars: impl Iterator<Item = Variable<'a>>) -> i32 {
    vars.map(|v| v.name.len() as i32 + 1).max().unwrap_or(0)
}
pub(super) fn block_type(shape: g31_compiler::graphics::blocks::Shape) -> u32 {
    use g31_compiler::graphics::blocks::Scalar;
    match (shape.columns, shape.rows) {
        (1, n @ 1..=4) => {
            let row = match shape.scalar {
                Scalar::Float => [0x1406, 0x8b50, 0x8b51, 0x8b52],
                Scalar::Int => [0x1404, 0x8b53, 0x8b54, 0x8b55],
                Scalar::Uint => [0x1405, 0x8dc6, 0x8dc7, 0x8dc8],
                Scalar::Bool => [0x8b56, 0x8b57, 0x8b58, 0x8b59],
            };
            row[usize::from(n - 1)]
        }
        (2, 2) => 0x8b5a,
        (3, 3) => 0x8b5b,
        (4, 4) => 0x8b5c,
        (2, 3) => 0x8b65,
        (2, 4) => 0x8b66,
        (3, 2) => 0x8b67,
        (3, 4) => 0x8b68,
        (4, 2) => 0x8b69,
        (4, 3) => 0x8b6a,
        _ => unreachable!("invalid linked block member shape"),
    }
}

/// The public active index space also contains named block members.
/// Default-block locations above and compute locations may be sparse.
pub(super) fn linked_uniforms(link: &Link) -> impl Iterator<Item = Variable<'_>> {
    let first = link.member_base();
    let members = link
        .binary()
        .into_iter()
        .flat_map(|p| &p.blocks().uniforms)
        .enumerate()
        .map(move |(i, u)| Variable {
            name: Cow::from(&u.name),
            ty: block_type(u.shape),
            index: first + i,
        });
    link.binary()
        .into_iter()
        .flat_map(uniforms)
        .chain(members)
        .chain(
            link.special()
                .into_iter()
                .flat_map(|p| p.uniforms.iter())
                .map(|u| Variable {
                    name: Cow::from(&u.name),
                    ty: u.ty,
                    index: usize::from(u.location),
                }),
        )
}

pub(super) fn uniform_at(link: &Link, index: u32) -> Result<Variable<'_>> {
    let index = index as usize;
    if let Some(member) = link.member(index) {
        return Ok(Variable {
            name: Cow::from(&member.name),
            ty: block_type(member.shape),
            index,
        });
    }
    if link.binary().is_ok() && index >= link.member_base() {
        return Err(INVALID_VALUE);
    }
    linked_uniforms(link).nth(index).ok_or(INVALID_VALUE)
}
