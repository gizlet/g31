//! GL attribute locations belong to an executable, independently of the
//! dense attribute indices used in the GPU descriptor table.
use super::{MAX_ATTRIBS, VERTEX_NUMBER, objects::*};
use g31_compiler::graphics::{NO_ATTRIBUTE, Program, VERTEX_ID};
use std::collections::HashMap;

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

    pub fn resolve(&self, program: &Program) -> std::result::Result<[u8; 8], String> {
        let [position, uv, color] = program.attribute_locations();
        let flat = program
            .flat_integer_location()
            .map(u8::try_from)
            .transpose()
            .map_err(|_| "integer attribute location out of range")?;
        let mut assigned: [Option<u8>; 8] = if program.is_general() {
            let attrs = program.general_attributes();
            std::array::from_fn(|i| attrs.get(i).and_then(|a| a.1))
        } else if let Some(attrs) = program.four_attributes() {
            std::array::from_fn(|i| attrs.get(i).and_then(|a| a.1))
        } else {
            [position, uv, color, flat, None, None, None, None]
        };
        let mut used = [false; MAX_ATTRIBS];
        if program.is_general() {
            for (loc, (name, _, _)) in assigned.iter_mut().zip(program.general_attributes()) {
                if matches!(name.as_str(), NO_ATTRIBUTE | VERTEX_ID) {
                    *loc = Some(VERTEX_NUMBER as u8);
                }
            }
        }
        // Ignore inactive names. Reserve all active explicit locations and
        // API bindings before choosing a slot for any automatic assignment.
        for input in attributes(program).filter(|a| a.name != VERTEX_ID) {
            let loc = &mut assigned[input.index];
            *loc = loc.or_else(|| self.0.get(input.name.as_bytes()).copied());
            if let Some(slot) = *loc {
                let Some(taken) = used.get_mut(slot as usize) else {
                    return Err(format!(
                        "attribute {} exceeds the attribute limit",
                        input.name
                    ));
                };
                if *taken {
                    return Err(format!("active attributes overlap at location {slot}"));
                }
                *taken = true;
            }
        }
        for input in attributes(program) {
            if assigned[input.index].is_none() {
                let slot = used
                    .iter()
                    .position(|v| !v)
                    .ok_or("too many active attributes")?;
                used[slot] = true;
                assigned[input.index] = Some(slot as u8);
            }
        }
        Ok(assigned.map(|s| s.unwrap_or(0)))
    }
}

pub(super) struct Variable<'a> {
    pub name: &'a str,
    pub ty: u32,
    pub index: usize,
}

fn float_type(components: u8) -> u32 {
    match components {
        1 => 0x1406,
        2 => 0x8b50,
        3 => 0x8b51,
        4 => 0x8b52,
        16 => 0x8b5c,
        _ => unreachable!("invalid linked float shape"),
    }
}

pub(super) fn attributes(p: &Program) -> impl Iterator<Item = Variable<'_>> {
    let attrs: [Option<Variable<'_>>; 8] = if p.is_general() {
        let general = p.general_attributes();
        std::array::from_fn(|i| {
            let (name, _, width) = general.get(i)?;
            let ty = match name.as_str() {
                NO_ATTRIBUTE => return None,
                VERTEX_ID => 0x1404,
                _ => float_type(*width),
            };
            Some(Variable { name, ty, index: i })
        })
    } else if let Some(extra) = p.four_attributes() {
        std::array::from_fn(|i| {
            extra.get(i).map(|a| Variable {
                name: &a.0,
                ty: float_type([3, 3, 4, 4][i]),
                index: i,
            })
        })
    } else {
        fn floats(name: Option<&str>, width: u8, index: usize) -> Option<Variable<'_>> {
            name.map(|name| Variable {
                name,
                ty: float_type(width),
                index,
            })
        }
        [
            floats(p.active_attribute(), p.position_components(), 0),
            floats(p.uv_attribute(), 2, 1),
            floats(p.color_attribute(), 4, 2),
            p.flat_integer_attribute().map(|name| Variable {
                name,
                ty: 0x1404,
                index: 3,
            }),
            None,
            None,
            None,
            None,
        ]
    };
    attrs.into_iter().flatten()
}

pub(super) fn uniforms(p: &Program) -> impl Iterator<Item = Variable<'_>> {
    p.uniforms()
        .iter()
        .enumerate()
        .map(|(index, u)| Variable {
            name: &u.name,
            ty: match u.scalar {
                g31_compiler::graphics::blocks::Scalar::Float => float_type(u.components),
                g31_compiler::graphics::blocks::Scalar::Int if (1..=4).contains(&u.components) => {
                    [0x1404, 0x8b53, 0x8b54, 0x8b55][usize::from(u.components - 1)]
                }
                g31_compiler::graphics::blocks::Scalar::Uint if (1..=4).contains(&u.components) => {
                    [0x1405, 0x8dc6, 0x8dc7, 0x8dc8][usize::from(u.components - 1)]
                }
                _ => float_type(u.components),
            },
            index,
        })
        .chain((0..p.sampler_count()).filter_map(|i| {
            p.sampler_at(i).map(|name| Variable {
                name,
                ty: p.buffer_sampler_type().unwrap_or_else(|| {
                    use g31_compiler::graphics::SamplerKind;
                    match p.sampler_kind(i) {
                        SamplerKind::Tex2D => 0x8b5e,
                        SamplerKind::Tex3D => 0x8b5f,
                        SamplerKind::Cube => 0x8b60,
                        SamplerKind::Tex2DShadow => 0x8b62,
                        SamplerKind::Tex2DArray => 0x8dc1,
                    }
                }),
                index: p.uniforms().len() + i,
            })
        }))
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
            name: &u.name,
            ty: block_type(u.shape),
            index: first + i,
        });
    link.binary()
        .into_iter()
        .flat_map(uniforms)
        .chain(members)
        .chain(
            link.compute()
                .into_iter()
                .flat_map(|p| p.uniforms.iter())
                .map(|u| Variable {
                    name: &u.name,
                    ty: u.ty,
                    index: usize::from(u.location),
                }),
        )
}

pub(super) fn uniform_at(link: &Link, index: u32) -> Result<Variable<'_>> {
    let index = index as usize;
    if let Some(member) = link.member(index) {
        return Ok(Variable {
            name: &member.name,
            ty: block_type(member.shape),
            index,
        });
    }
    if link.binary().is_ok() && index >= link.member_base() {
        return Err(INVALID_VALUE);
    }
    linked_uniforms(link).nth(index).ok_or(INVALID_VALUE)
}
