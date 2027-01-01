//! Uniforms that are integers, booleans, matrices or arrays of samplers, and
//! those that the driver sets itself. Vectors of floating-point numbers and
//! 4x4 matrices have shorter ways of their own.
use super::*;
use crate::gl::dispatch::{record_error, within};
use crate::gl::interface::element;
use g31_compiler::graphics::{TEXTURE_SIZE, blocks::Scalar};
use std::ffi::c_void;

#[cfg(test)]
mod tests;

/// The size of the texture of a sampler, for `textureSize`.
#[derive(Clone, Copy)]
pub(super) struct TextureSize {
    word: u16,
    sampler: u8,
}

pub(super) fn texture_sizes(program: &Program) -> Box<[TextureSize]> {
    let samplers = || (0..program.sampler_count()).filter_map(|i| program.sampler_at(i));
    let uniforms = program.uniforms().iter();
    uniforms
        .filter_map(|u| {
            let name = u.name.strip_prefix(TEXTURE_SIZE)?;
            Some(TextureSize {
                word: u.word,
                sampler: samplers().position(|s| s == name)? as u8,
            })
        })
        .collect()
}

/// The locations of the application, where the elements of an array follow each other.
/// The driver works with the number of a uniform and that of an element. None if both
/// are the same for all uniforms.
#[derive(Default)]
pub(super) struct Places(Option<Box<Table>>);
struct Table {
    /// What the shaders have named a location for.
    named: Vec<i32>,
    others: Vec<i32>,
    /// In the locations of these others, if the shaders name any. None that they name
    /// can have it.
    bit: i32,
}
const UNNAMED: i32 = 1 << 30;
/// Nothing that is in use has this location.
const UNUSED: i32 = -1;
/// No uniform has this number.
const UNKNOWN: i32 = i32::MAX;

impl Places {
    pub fn new(program: &Program) -> Self {
        let uniforms = program.public_uniforms().iter();
        let uniforms = uniforms.map(|u| (u.location, u.array_len));
        let samplers = (0..program.sampler_count()).map(|i| (program.sampler_place(i).location, 1));
        let images = crate::gl::interface::images(program).iter();
        let images = images.map(|image| (image.location.filter(|_| image.used), 1));
        let mut table = Table {
            named: Vec::new(),
            others: Vec::new(),
            bit: if program.uniform_locations() {
                UNNAMED
            } else {
                0
            },
        };
        for (index, (location, count)) in uniforms.chain(samplers).chain(images).enumerate() {
            let elements = (0..i32::from(count)).map(|element| index as i32 | element << 16);
            let Some(first) = location.map(usize::from) else {
                table.others.extend(elements);
                continue;
            };
            let end = first + usize::from(count);
            table.named.resize(table.named.len().max(end), UNUSED);
            for (place, own) in table.named[first..end].iter_mut().zip(elements) {
                *place = own;
            }
        }
        let same = (0..)
            .zip(&table.others)
            .all(|(location, &own)| own == location);
        Self((!same || table.bit != 0).then(|| Box::new(table)))
    }

    /// The number of the driver. None for a uniform that the shaders do not
    /// use, which programs may set all the same.
    #[inline]
    pub fn own(&self, location: i32) -> Option<i32> {
        match &self.0 {
            Some(table) if location >= 0 => table.own(location),
            _ => Some(location),
        }
    }

    /// The location of the element of a uniform with this number.
    pub fn public(&self, own: i32) -> i32 {
        let Some(table) = &self.0 else {
            return own;
        };
        let find = |all: &[i32]| all.iter().position(|&n| n == own).map(|n| n as i32);
        let others = || find(&table.others).map(|n| n | table.bit);
        find(&table.named).or_else(others).unwrap_or(UNUSED)
    }
}

impl Table {
    #[inline]
    fn own(&self, location: i32) -> Option<i32> {
        if location & self.bit != self.bit {
            let own = self.named.get(location as usize).copied();
            return own.filter(|&own| own != UNUSED);
        }
        let own = self.others.get((location ^ self.bit) as usize);
        Some(own.copied().unwrap_or(UNKNOWN))
    }
}

impl Link {
    /// What `glGetUniformLocation` answers for a uniform with this number.
    pub(in crate::gl) fn public_location(&self, own: i32) -> i32 {
        match &self.executable {
            Some(Installed::Linked(bin)) => bin.places.public(own),
            _ => own,
        }
    }
}

impl Executable {
    /// Samplers of the array that has `first` as an element, from there on.
    fn sampler_run(&self, first: usize) -> usize {
        let name = |i: usize| self.program.sampler_at(i).and_then(element);
        let Some((array, number)) = name(first) else {
            return 1;
        };
        let more = (1..self.sampler_count.saturating_sub(first))
            .take_while(|&k| name(first + k) == Some((array, number + k)));
        1 + more.count()
    }

    fn place(&self, location: i32) -> Result<(Option<FastUniform>, usize, usize)> {
        let location = u32::try_from(location).map_err(|_| INVALID_OPERATION)?;
        let (element, index) = ((location >> 16) as usize, (location & 0xffff) as usize);
        Ok((self.uniform_fast.get(index).copied(), element, index))
    }
}

impl Binding {
    /// `count` elements of `width` integers each.
    pub(in crate::gl) fn set_integers(
        &self,
        location: i32,
        width: usize,
        signed: bool,
        words: &[u32],
    ) -> Result<()> {
        if self.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        let bin = self.settable()?;
        if location == -1 {
            return Ok(());
        }
        let count = words.len() / width;
        if let Installed::Special(program) = bin {
            if words.len() != 1 {
                return Err(INVALID_OPERATION);
            }
            let ty = if signed {
                g31_compiler::Type::I32
            } else {
                g31_compiler::Type::U32
            };
            return program.set(location, ty, words[0]);
        }
        let bin = bin.linked()?;
        let Some(location) = bin.places.own(location) else {
            return Ok(());
        };
        let (uniform, element, index) = bin.place(location)?;
        let Some(u) = uniform else {
            let first = index - bin.uniform_fast.len();
            if first >= bin.sampler_count || element != 0 || width != 1 || !signed {
                return Err(INVALID_OPERATION);
            }
            let run = bin.sampler_run(first);
            if count > 1 && run == 1 {
                return Err(INVALID_OPERATION);
            }
            let mut values = lock(&bin.values);
            for (slot, &unit) in values.samplers[first..][..run].iter_mut().zip(words) {
                *slot = unit as i32;
            }
            values.changes = values.changes.wrapping_add(1);
            return Ok(());
        };
        let fits = match u.scalar {
            Scalar::Int => signed,
            Scalar::Uint => !signed,
            Scalar::Bool => true,
            Scalar::Float => false,
        };
        if !fits || u.columns != 1 {
            return Err(INVALID_OPERATION);
        }
        let boolean = u.scalar == Scalar::Bool;
        let words = words.iter().map(|&word| {
            if boolean {
                f32::from(word != 0)
            } else {
                f32::from_bits(word)
            }
        });
        bin.store(u, element, width, count, words)
    }

    /// Floating-point numbers for a boolean, which the shader reads as 0 or 1.
    #[cold]
    pub(super) fn set_booleans(
        &self,
        bin: &Executable,
        location: i32,
        width: usize,
        values: &[f32],
    ) -> Result<()> {
        let (uniform, element, _) = bin.place(location)?;
        let u = uniform.ok_or(INVALID_OPERATION)?;
        let count = values.len() / width;
        let values = values.iter().map(|&v| f32::from(v != 0.0));
        bin.store(u, element, width, count, values)
    }

    /// Matrices with `columns` columns of `rows` numbers.
    fn set_matrices(
        &self,
        location: i32,
        [columns, rows]: [usize; 2],
        transpose: bool,
        values: &[f32],
    ) -> Result<()> {
        if self.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        let bin = self.settable()?;
        if location == -1 {
            return Ok(());
        }
        let bin = bin.linked()?;
        let Some(location) = bin.places.own(location) else {
            return Ok(());
        };
        let (uniform, element, _) = bin.place(location)?;
        let u = uniform.ok_or(INVALID_OPERATION)?;
        if u.scalar != Scalar::Float || usize::from(u.columns) != columns {
            return Err(INVALID_OPERATION);
        }
        let size = columns * rows;
        let numbers = (0..values.len()).map(|i| {
            let (matrix, i) = (i / size * size, i % size);
            let i = if transpose {
                i % rows * columns + i / rows
            } else {
                i
            };
            values[matrix + i]
        });
        bin.store(u, element, size, values.len() / size, numbers)
    }

    /// Give the shader the sizes of the textures that are bound now.
    pub(super) fn update_texture_sizes(&self, bin: &Executable) -> Result<()> {
        for size in &bin.texture_sizes {
            let sampler = usize::from(size.sampler);
            let unit = lock(&bin.values).samplers[sampler];
            let words = self.capture_unit(unit, &bin.program, sampler)?.size();
            let words = words.map(f32::from_bits);
            let mut values = lock(&bin.values);
            let stored = &mut values.numeric[usize::from(size.word)..][..3];
            if !f32_slices_bits_eq(stored, &words) {
                stored.copy_from_slice(&words);
                values.mark_dirty();
            }
        }
        Ok(())
    }
}

impl Executable {
    /// Store `count` elements of `width` words from `element` on. Those behind
    /// the end of the array are ignored.
    fn store(
        &self,
        u: FastUniform,
        element: usize,
        width: usize,
        count: usize,
        words: impl Iterator<Item = f32>,
    ) -> Result<()> {
        let length = usize::from(u.array_len);
        if u.builtin
            || width != usize::from(u.components)
            || element >= length
            || (!u.array && count != 1)
        {
            return Err(INVALID_OPERATION);
        }
        let start = usize::from(u.word) + element * width;
        let end = usize::from(u.word) + length * width;
        let mut values = lock(&self.values);
        for (slot, word) in values.numeric[start..end].iter_mut().zip(words) {
            *slot = word;
        }
        values.mark_dirty();
        Ok(())
    }
}

/// Run `set` with the numbers behind `data`.
fn with_numbers<T>(
    location: i32,
    count: i32,
    width: usize,
    data: *const T,
    set: impl FnOnce(&Binding, &[T]) -> Result<()>,
) {
    if count < 0 {
        return record_error(INVALID_VALUE);
    }
    if count == 0 {
        return;
    }
    if location != -1 && data.is_null() {
        return record_error(INVALID_VALUE);
    }
    let numbers = if location == -1 {
        &[]
    } else {
        // SAFETY: the caller provides `count` elements of `width` numbers.
        unsafe { std::slice::from_raw_parts(data, count as usize * width) }
    };
    within(|c| set(c, numbers))
}

pub(in crate::gl) unsafe extern "C" fn integers<const N: usize>(
    location: i32,
    count: i32,
    data: *const u32,
) {
    with_numbers(location, count, N, data, |c, words| {
        c.set_integers(location, N, true, words)
    })
}
pub(in crate::gl) unsafe extern "C" fn unsigned<const N: usize>(
    location: i32,
    count: i32,
    data: *const u32,
) {
    with_numbers(location, count, N, data, |c, words| {
        c.set_integers(location, N, false, words)
    })
}
pub(in crate::gl) unsafe extern "C" fn matrices<const COLUMNS: usize, const ROWS: usize>(
    location: i32,
    count: i32,
    transpose: u8,
    data: *const f32,
) {
    with_numbers(location, count, COLUMNS * ROWS, data, |c, values| {
        c.set_matrices(location, [COLUMNS, ROWS], transpose != 0, values)
    })
}
/// One vector of integers.
pub(in crate::gl) fn set_integers<const SIGNED: bool>(location: i32, words: &[u32]) {
    within(|c| c.set_integers(location, words.len(), SIGNED, words))
}
extern "C" fn integer2(location: i32, x: u32, y: u32) {
    within(|c| c.set_integers(location, 2, true, &[x, y]))
}
extern "C" fn integer3(location: i32, x: u32, y: u32, z: u32) {
    within(|c| c.set_integers(location, 3, true, &[x, y, z]))
}
extern "C" fn integer4(location: i32, x: u32, y: u32, z: u32, w: u32) {
    within(|c| c.set_integers(location, 4, true, &[x, y, z, w]))
}
extern "C" fn unsigned1(location: i32, x: u32) {
    within(|c| c.set_integers(location, 1, false, &[x]))
}
extern "C" fn unsigned2(location: i32, x: u32, y: u32) {
    within(|c| c.set_integers(location, 2, false, &[x, y]))
}
extern "C" fn unsigned3(location: i32, x: u32, y: u32, z: u32) {
    within(|c| c.set_integers(location, 3, false, &[x, y, z]))
}
extern "C" fn unsigned4(location: i32, x: u32, y: u32, z: u32, w: u32) {
    within(|c| c.set_integers(location, 4, false, &[x, y, z, w]))
}

pub(in crate::gl) fn lookup(name: &[u8]) -> *const c_void {
    match name {
        b"glUniform1iv" => integers::<1> as _,
        b"glUniform2iv" => integers::<2> as _,
        b"glUniform3iv" => integers::<3> as _,
        b"glUniform4iv" => integers::<4> as _,
        b"glUniform1uiv" => unsigned::<1> as _,
        b"glUniform2uiv" => unsigned::<2> as _,
        b"glUniform3uiv" => unsigned::<3> as _,
        b"glUniform4uiv" => unsigned::<4> as _,
        b"glUniform2i" => integer2 as _,
        b"glUniform3i" => integer3 as _,
        b"glUniform4i" => integer4 as _,
        b"glUniform1ui" => unsigned1 as _,
        b"glUniform2ui" => unsigned2 as _,
        b"glUniform3ui" => unsigned3 as _,
        b"glUniform4ui" => unsigned4 as _,
        b"glUniformMatrix2fv" => matrices::<2, 2> as _,
        b"glUniformMatrix3fv" => matrices::<3, 3> as _,
        b"glUniformMatrix2x3fv" => matrices::<2, 3> as _,
        b"glUniformMatrix2x4fv" => matrices::<2, 4> as _,
        b"glUniformMatrix3x2fv" => matrices::<3, 2> as _,
        b"glUniformMatrix3x4fv" => matrices::<3, 4> as _,
        b"glUniformMatrix4x2fv" => matrices::<4, 2> as _,
        b"glUniformMatrix4x3fv" => matrices::<4, 3> as _,
        _ => std::ptr::null(),
    }
}
