//! GL attribute locations belong to an executable, independently of the
//! dense attribute indices used in the GPU descriptor table.
use super::{Locations, MAX_ATTRIBS, MAX_INPUTS, VERTEX_NUMBER, objects::*};
use g31_compiler::graphics::{
    Counter, Image, ImageShape, NO_ATTRIBUTE, Program, SamplerKind, StageVariable, VERTEX_ID,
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

    /// With `shared`, several attributes can have the same location. A shader
    /// then uses no more than one of them in any path through it.
    pub fn resolve(
        &self,
        program: &Program,
        shared: bool,
    ) -> std::result::Result<Locations, String> {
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
            if taken.contains(&true) && !shared {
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

/// What a program gives to the framebuffer or, if it has only one stage, exchanges with
/// another program.
pub(super) fn exchanged(all: &[StageVariable]) -> impl Iterator<Item = Variable<'_>> {
    all.iter().enumerate().map(|(index, v)| Variable {
        name: Cow::from(&v.name),
        ty: block_type(v.shape),
        index,
    })
}

/// Location and index of a color that a program writes, or of an element of one.
pub(super) fn color(program: &Program, name: &[u8]) -> Option<(i32, i32)> {
    let name = std::str::from_utf8(name).ok()?;
    program.outputs().iter().find_map(|v| {
        let element = v.element(name)?;
        Some((i32::from(v.location?) + i32::from(element), v.index.into()))
    })
}

/// The type for textures of floats and of integers with and without a sign.
fn sampler_type(p: &Program, i: usize) -> u32 {
    if let Some(ty) = p.buffer_sampler_type() {
        return ty;
    }
    let types = match p.sampler_kind(i) {
        SamplerKind::Tex2D => [0x8b5e, 0x8dca, 0x8dd2],
        SamplerKind::Tex3D => [0x8b5f, 0x8dcb, 0x8dd3],
        SamplerKind::Cube => [0x8b60, 0x8dcc, 0x8dd4],
        SamplerKind::Tex2DShadow => [0x8b62; 3],
        SamplerKind::Tex2DArray => [0x8dc1, 0x8dcf, 0x8dd7],
        SamplerKind::Tex2DArrayShadow => [0x8dc4; 3],
        SamplerKind::CubeShadow => [0x8dc5; 3],
        SamplerKind::CubeArray => [0x900c, 0x900e, 0x900f],
        SamplerKind::CubeArrayShadow => [0x900d; 3],
        SamplerKind::Tex2DMS => [0x9108, 0x9109, 0x910a],
        SamplerKind::Tex2DMSArray => [0x910b, 0x910c, 0x910d],
        SamplerKind::Buffer => [0x8dc2, 0x8dd0, 0x8dd8],
    };
    types[p.sampler_texels(i) as usize]
}
fn image_type(image: &Image) -> u32 {
    let first = match image.shape {
        ImageShape::Flat => 0x904d,
        ImageShape::Volume => 0x904e,
        ImageShape::Cube => 0x9050,
        ImageShape::Line => 0x9051,
        ImageShape::Array => 0x9053,
    };
    // Those of floats, of integers with a sign and of others are 11 apart.
    first + 11 * image.format.class as u32
}

/// A sampler or an image. The driver has a number for each element of an array,
/// in one row with the other uniforms.
struct Opaque<'a> {
    name: &'a str,
    ty: u32,
    number: usize,
}
fn opaques(p: &Program) -> impl Iterator<Item = Opaque<'_>> {
    let first = p.public_uniforms().len();
    let samplers = (0..p.sampler_count()).filter_map(move |i| {
        Some(Opaque {
            name: p.sampler_at(i)?,
            ty: sampler_type(p, i),
            number: first + i,
        })
    });
    let first = first + p.sampler_count();
    let images = images(p).iter().enumerate();
    samplers.chain(
        images
            .filter(|(_, image)| image.used)
            .map(move |(i, image)| Opaque {
                name: &image.name,
                ty: image_type(image),
                number: first + i,
            }),
    )
}

/// The images of a compute shader.
pub(super) fn images(p: &Program) -> &[Image] {
    p.kernel().map_or(&[], |kernel| &kernel.images)
}

/// Name of an array, and the number of the element.
pub(super) fn element(name: &str) -> Option<(&str, usize)> {
    let (array, number) = name.strip_suffix(']')?.rsplit_once('[')?;
    let plain = number == "0" || !number.starts_with(['0', '+']);
    Some((array, number.parse().ok().filter(|_| plain)?))
}

/// All uniforms outside of blocks, as a program sees them. An array is one of
/// them, with the name and the number of its first element.
pub(super) fn uniforms(p: &Program) -> impl Iterator<Item = Variable<'_>> {
    let numbers = p.public_uniforms().iter().enumerate();
    let numbers = numbers.map(|(index, u)| Variable {
        name: if u.array {
            Cow::from(format!("{}[0]", u.name))
        } else {
            Cow::from(&u.name)
        },
        ty: numeric_type(u.scalar, u.components, u.columns),
        index,
    });
    let first = |o: &Opaque<'_>| element(o.name).is_none_or(|(_, number)| number == 0);
    numbers.chain(opaques(p).filter(first).map(|o| Variable {
        name: Cow::from(o.name),
        ty: o.ty,
        index: o.number,
    }))
}

/// The number of a uniform with exactly this name, or of the first element of an
/// array with this name.
pub(super) fn find_uniform(p: &Program, name: &[u8]) -> Option<i32> {
    let same = |v: &Variable<'_>| {
        let own = v.name.as_bytes();
        own == name || own.strip_suffix(b"[0]") == Some(name)
    };
    let element = || opaques(p).find(|o| o.name.as_bytes() == name);
    let found = uniforms(p).find(same).map(|v| v.index);
    let found = found.or_else(|| element().map(|o| o.number));
    found.map(|number| number as i32)
}

/// Number of elements of a variable outside of all blocks.
pub(super) fn array_size(link: &Link, var: &Variable<'_>) -> i32 {
    let Ok(program) = link.binary() else {
        return 1;
    };
    if let Some(uniform) = program.public_uniforms().get(var.index) {
        return uniform.array_len.into();
    }
    let Some((array, _)) = element(&var.name) else {
        return 1;
    };
    let own = |o: &Opaque<'_>| element(o.name).is_some_and(|(name, _)| name == array);
    opaques(program).filter(own).count() as i32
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

/// The atomic counters of a program with the numbers of their buffers.
pub(super) fn counters(link: &Link) -> impl Iterator<Item = (usize, &Counter)> {
    let buffers = link.kernel().map_or(&[][..], |kernel| &kernel.counters);
    let buffers = buffers.iter().enumerate();
    buffers.flat_map(|(k, buffer)| buffer.counters.iter().map(move |c| (k, c)))
}

/// The number of the first counter among the uniforms.
fn counter_base(link: &Link) -> usize {
    let members = link.binary().map_or(0, |p| p.blocks().uniforms.len());
    link.member_base() + members
}

/// The counter that a uniform is, with the number of its buffer.
pub(super) fn counter_at<'a>(link: &'a Link, var: &Variable<'_>) -> Option<(usize, &'a Counter)> {
    let index = var.index.checked_sub(counter_base(link));
    index.and_then(|index| counters(link).nth(index))
}

/// The public active index space also contains named block members, behind all
/// others, and atomic counters behind those. Default-block locations above and
/// compute locations may be sparse.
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
    let first = counter_base(link);
    let counters = counters(link).enumerate();
    let counters = counters.map(move |(i, (_, counter))| Variable {
        name: match counter.array {
            Some(_) => Cow::from(format!("{}[0]", counter.name)),
            None => Cow::from(&counter.name),
        },
        ty: 0x92db,
        index: first + i,
    });
    link.binary()
        .into_iter()
        .flat_map(uniforms)
        .chain(members)
        .chain(counters)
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

/// The active index of the first member of a block.
pub(super) fn first_member(link: &Link) -> usize {
    link.binary().map_or(0, |p| uniforms(p).count())
}

/// The active indices of the counters in a buffer.
pub(super) fn counters_of(link: &Link, buffer: usize) -> std::ops::Range<usize> {
    let members = link.binary().map_or(0, |p| p.blocks().uniforms.len());
    let before = counters(link).take_while(|(k, _)| *k < buffer).count();
    let own = counters(link).filter(|(k, _)| *k == buffer).count();
    let start = first_member(link) + members + before;
    start..start + own
}

pub(super) fn uniform_at(link: &Link, index: u32) -> Result<Variable<'_>> {
    linked_uniforms(link)
        .nth(index as usize)
        .ok_or(INVALID_VALUE)
}
