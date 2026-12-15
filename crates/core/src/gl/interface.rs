//! GL attribute locations belong to an executable, independently of the
//! dense attribute indices used in the GPU descriptor table.
use super::{MAX_ATTRIBS, objects::*};
use g31_compiler::graphics::Program;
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

    pub fn resolve(&self, program: &Program) -> std::result::Result<[u8; 3], String> {
        let mut assigned = program.attribute_locations();
        let mut used = [false; MAX_ATTRIBS];
        // Ignore inactive names. Reserve all active explicit locations and
        // API bindings before choosing a slot for any automatic assignment.
        for input in attributes(program) {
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
    [
        (p.active_attribute(), p.position_components()),
        (p.uv_attribute(), 2),
        (p.color_attribute(), 4),
    ]
    .into_iter()
    .enumerate()
    .filter_map(|(index, (name, width))| {
        name.map(|name| Variable {
            name,
            ty: float_type(width),
            index,
        })
    })
}

pub(super) fn uniforms(p: &Program) -> impl Iterator<Item = Variable<'_>> {
    p.uniforms()
        .iter()
        .enumerate()
        .map(|(index, u)| Variable {
            name: &u.name,
            ty: float_type(u.components),
            index,
        })
        .chain(p.sampler().map(|name| Variable {
            name,
            ty: 0x8b5e,
            index: p.uniforms().len(),
        }))
}

pub(super) fn max_name<'a>(vars: impl Iterator<Item = Variable<'a>>) -> i32 {
    vars.map(|v| v.name.len() as i32 + 1).max().unwrap_or(0)
}
pub(super) fn linked_uniforms(link: &super::objects::Link) -> impl Iterator<Item = Variable<'_>> {
    link.binary().into_iter().flat_map(uniforms).chain(
        link.compute()
            .into_iter()
            .flat_map(|p| p.uniforms.iter())
            .map(|u| Variable {
                name: &u.name,
                ty: super::compute::gl_type(u.ty),
                index: usize::from(u.location),
            }),
    )
}
