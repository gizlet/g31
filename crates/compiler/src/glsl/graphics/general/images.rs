//! Images that a compute shader loads texels from and stores them to. The driver
//! says where the first texel of an image is and how far its rows and layers are
//! apart, so that an image is only another piece of memory for what follows.
use super::*;
use acts::Deed;
use g31_bifrost::{atomic::Operation, isa::Place as Memory};
use std::borrow::Cow;

/// In front of what the driver says about an image: its number, and the name of
/// an `ImageWord`.
pub const IMAGE: &str = "gl_Image.";
/// Images that a shader can declare.
pub const MAX_IMAGES: usize = 16;
/// The images follow the buffers where an access names its memory.
const FIRST: usize = 1 << 16;

/// What the driver says about an image. All of it is zero if there is none, but
/// the address has to be one that the shader can read 16 bytes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageWord {
    /// Of the first texel.
    Address,
    Width,
    Height,
    /// Layers, slices, or the sides of a cube.
    Layers,
    /// Bytes from one row to the next, and from one layer to the next.
    Row,
    Layer,
}

impl ImageWord {
    const ALL: [(Self, &'static str); 6] = [
        (Self::Address, "address"),
        (Self::Width, "width"),
        (Self::Height, "height"),
        (Self::Layers, "layers"),
        (Self::Row, "row"),
        (Self::Layer, "layer"),
    ];
    fn name(self) -> &'static str {
        Self::ALL[self as usize].1
    }
    /// The image and the word that a uniform of the driver stands for.
    pub(in crate::glsl::graphics) fn parse(name: &str) -> Option<(u8, Self)> {
        let (image, what) = name.strip_prefix(IMAGE)?.split_once('.')?;
        let word = Self::ALL.iter().find(|(_, name)| *name == what)?.0;
        Some((image.parse().ok()?, word))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageShape {
    /// The texels of a buffer.
    Line,
    Flat,
    Array,
    Volume,
    Cube,
}

/// How an image has its texels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageFormat {
    pub channels: u8,
    /// Of each channel.
    pub bits: u8,
    pub class: TexelClass,
    /// Floats that stand for the numbers from 0 or -1 to 1.
    pub normalized: Option<bool>,
}

impl ImageFormat {
    pub fn parse(name: &str) -> Option<Self> {
        let digits = name.find(|c: char| c.is_ascii_digit())?;
        let channels = match &name[..digits] {
            "r" => 1,
            "rg" => 2,
            "rgba" => 4,
            _ => return None,
        };
        let rest = &name[digits..];
        let end = rest.find(|c: char| !c.is_ascii_digit());
        let (bits, kind) = rest.split_at(end.unwrap_or(rest.len()));
        let bits = bits.parse().ok()?;
        let (class, normalized) = match kind {
            "f" => (TexelClass::Float, None),
            "i" => (TexelClass::Sint, None),
            "ui" => (TexelClass::Uint, None),
            "" => (TexelClass::Float, Some(false)),
            "_snorm" => (TexelClass::Float, Some(true)),
            _ => return None,
        };
        let known = match bits {
            32 => normalized.is_none(),
            16 => normalized.is_none() && channels == 4,
            8 => channels == 4 && kind != "f",
            _ => false,
        };
        known.then_some(Self {
            channels,
            bits,
            class,
            normalized,
        })
    }
    pub fn bytes(self) -> u32 {
        u32::from(self.channels) * u32::from(self.bits) / 8
    }
}

/// An image that a shader declares. The elements of an array are images of their
/// own.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    pub name: String,
    /// The unit, or the binding of a descriptor.
    pub binding: u32,
    pub shape: ImageShape,
    pub format: ImageFormat,
    pub location: Option<u16>,
    /// Whether the shader needs to know anything about it. The elements of an
    /// array are used together.
    pub used: bool,
    /// Whether the shader reads or changes texels.
    pub read: bool,
    pub changed: bool,
}

/// One declaration.
#[derive(Clone, Debug)]
pub(super) struct Images<'a> {
    name: &'a str,
    /// Its images in the list of all.
    first: usize,
    array: Lengths,
    reads: bool,
    writes: bool,
}

impl Images<'_> {
    fn elements(&self) -> std::ops::Range<usize> {
        self.first..self.first + self.array.all()
    }
}

/// What stands in front of the type of an image.
#[derive(Clone, Copy, Default)]
pub(super) struct ImageQualifiers {
    pub format: Option<ImageFormat>,
    /// `readonly` and `writeonly`.
    pub only: [bool; 2],
}

/// The class of the texels and the shape of an image type.
fn image_type(ty: &str) -> Option<(TexelClass, ImageShape)> {
    let (class, name) = match ty.as_bytes().first()? {
        b'i' if ty.starts_with("ii") => (TexelClass::Sint, &ty[1..]),
        b'u' => (TexelClass::Uint, &ty[1..]),
        _ => (TexelClass::Float, ty),
    };
    let shape = match name {
        "imageBuffer" => ImageShape::Line,
        "image2D" => ImageShape::Flat,
        "image2DArray" => ImageShape::Array,
        "image3D" => ImageShape::Volume,
        "imageCube" => ImageShape::Cube,
        _ => return None,
    };
    Some((class, shape))
}

enum Call {
    Size,
    Load,
    Store,
    Change(Operation),
}

impl Shader<'_> {
    /// All images, and what the shader does with them. It asks the driver for
    /// `words`.
    pub(in crate::glsl::graphics) fn images(
        &self,
        words: impl Iterator<Item = (u8, ImageWord)>,
    ) -> Vec<Image> {
        let mut images = self.compute.images.clone();
        for (k, _) in words {
            let mut declared = self.compute.declared_images.iter();
            let elements = |i: &&Images<'_>| i.elements().contains(&usize::from(k));
            if let Some(own) = declared.find(elements) {
                images[own.elements()]
                    .iter_mut()
                    .for_each(|i| i.used = true);
            }
        }
        for act in &self.compute.acts {
            let Some(image) = act.buffer.checked_sub(FIRST).map(|k| &mut images[k]) else {
                continue;
            };
            match act.deed {
                Deed::Load(_) => image.read = true,
                Deed::Store(_) => image.changed = true,
                _ => (image.read, image.changed) = (true, true),
            }
        }
        images
    }
}

impl<'a> Reader<'a> {
    pub(super) fn image_follows(&self) -> bool {
        self.stage == Stage::Compute && image_type(self.p.current().text).is_some()
    }

    /// `image2D a, b[2];` behind all qualifiers.
    pub(super) fn image_declaration(
        &mut self,
        q: ImageQualifiers,
        [location, binding]: [Option<u32>; 2],
    ) -> Result<()> {
        let ty = self.p.take()?;
        let line = ty.line;
        let (class, shape) = image_type(ty.text).ok_or(error(line, "expected an image"))?;
        if shape == ImageShape::Line && !self.has_texture_buffers() {
            return Err(error(line, "unsupported declaration type"));
        }
        let format = q.format.ok_or(error(line, "an image without a format"))?;
        if format.class != class {
            return Err(error(line, "the format of an image has other numbers"));
        }
        let [reads, writes] = [!q.only[1], !q.only[0]];
        let word = format.channels == 1 && format.bits == 32;
        if reads && writes && !word && !self.translated {
            return Err(error(line, "an image that is not readonly or writeonly"));
        }
        let common = self.lengths()?;
        loop {
            let name = self.language.identifier(&mut self.p)?;
            let ty = self.array_of(Ty::plain(class.into(), 1, 1), common, line)?;
            let array = ty.array;
            self.blocks.global(name, line)?;
            let first = self.compute.images.len();
            for k in 0..array.all() {
                if self.compute.images.len() >= MAX_IMAGES {
                    return Err(error(line, "too many images"));
                }
                let of = k as u32;
                self.compute.images.push(Image {
                    name: format!("{name}{}", array.subscripts(k)),
                    binding: binding.unwrap_or(0) + of,
                    shape,
                    format,
                    location: location.map(|l| (l + of) as u16),
                    used: false,
                    read: false,
                    changed: false,
                });
            }
            self.compute.declared_images.push(Images {
                name,
                first,
                array,
                reads,
                writes,
            });
            if !self.p.eat(",") {
                return self.p.expect(";");
            }
            if location.is_some() || binding.is_some() {
                return Err(error(line, "one binding for several images"));
            }
        }
    }

    /// The number of the image that a name with a subscript stands for, and
    /// whether the shader may read and write it.
    fn image_operand(&mut self) -> Result<(usize, bool, bool)> {
        let name = self.p.take()?;
        let wrong = error(name.line, "expected an image");
        let mut known = self.compute.declared_images.iter();
        let images = known.find(|i| i.name == name.text).ok_or(wrong)?.clone();
        let mut k = 0;
        for &length in images.array.list() {
            self.p.expect("[")?;
            let index = self.general_expr(0, 0)?;
            self.p.expect("]")?;
            let index = (index.len == 1 && index.class.is_integer())
                .then(|| self.eval_const_u32(index.idx[0], 0))
                .flatten()
                .filter(|&index| index < length.into())
                .ok_or(error(name.line, "subscript of an image must be constant"))?;
            k = k * usize::from(length) + index as usize;
        }
        Ok((images.first + k, images.reads, images.writes))
    }

    fn image_word(&mut self, image: usize, what: ImageWord, line: usize) -> Result<usize> {
        let name = Cow::Owned(format!("{IMAGE}{image}.{}", what.name()));
        let ty = Ty::plain(Class::Uint, 1, 1);
        Ok(self.driver_uniform(name, ty, line)?.idx[0])
    }

    /// Whether a texel exists, and its address. That of any other one is that of
    /// the first texel, so that a load does no harm.
    fn texel_place(&mut self, image: usize, at: Value, line: usize) -> Result<(usize, usize)> {
        let Image { shape, format, .. } = self.compute.images[image];
        let bytes = self.word(format.bytes(), line)?;
        let mut axes = vec![(ImageWord::Width, bytes)];
        if shape != ImageShape::Line {
            let row = self.image_word(image, ImageWord::Row, line)?;
            axes.push((ImageWord::Height, row));
        }
        if !matches!(shape, ImageShape::Line | ImageShape::Flat) {
            let layer = self.image_word(image, ImageWord::Layer, line)?;
            axes.push((ImageWord::Layers, layer));
        }
        let (mut inside, mut offset) = (None, None);
        for ((what, step), &place) in axes.into_iter().zip(&at.idx) {
            let size = self.image_word(image, what, line)?;
            // A negative one is a very large one.
            let place = self.p.push(Expr::ToUnsigned(place), line)?;
            let exists = self
                .p
                .push(Expr::FCompare(FloatCmp::UGt, size, place), line)?;
            inside = self.and_pred(inside, Some(exists), line)?;
            let step = self
                .p
                .push(Expr::IMul(place, step).fold(&self.p.nodes), line)?;
            offset = Some(match offset {
                Some(before) => self.p.push(Expr::IAdd(before, step), line)?,
                None => step,
            });
        }
        let missing = error(line, "an image without axes");
        let (cond, yes) = (inside.ok_or(missing)?, offset.ok_or(missing)?);
        let no = self.word(0, line)?;
        let offset = self.p.push(Expr::FSelect { cond, yes, no }, line)?;
        let start = self.image_word(image, ImageWord::Address, line)?;
        Ok((cond, self.p.push(Expr::IAdd(start, offset), line)?))
    }

    /// Functions for images. Returns None without having read anything if the
    /// next name is none of them.
    pub(super) fn image_call(&mut self, depth: usize) -> Result<Option<Value>> {
        if self.stage != Stage::Compute || self.compute.declared_images.is_empty() {
            return Ok(None);
        }
        let name = self.p.current();
        let line = name.line;
        let call = match name.text {
            "imageSize" => Call::Size,
            "imageLoad" => Call::Load,
            "imageStore" => Call::Store,
            other => {
                let operation = other.strip_prefix("imageAtomic");
                match operation.and_then(memory::operation) {
                    Some(operation) => Call::Change(operation),
                    None => return Ok(None),
                }
            }
        };
        self.p.take()?;
        self.p.expect("(")?;
        let (image, reads, writes) = self.image_operand()?;
        let Image { shape, format, .. } = self.compute.images[image];
        let class = Class::from(format.class);
        if let Call::Size = call {
            self.p.expect(")")?;
            let mut axes = vec![ImageWord::Width];
            if shape != ImageShape::Line {
                axes.push(ImageWord::Height);
            }
            if matches!(shape, ImageShape::Array | ImageShape::Volume) {
                axes.push(ImageWord::Layers);
            }
            let mut size = Value::of(Ty::plain(Class::Sint, axes.len(), 1));
            for (lane, what) in size.idx.iter_mut().zip(axes) {
                let word = self.image_word(image, what, line)?;
                *lane = self.p.push(Expr::ToSigned(word), line)?;
            }
            return Ok(Some(size));
        }
        self.p.expect(",")?;
        let at = self.general_expr(0, depth + 1)?;
        let axes = match shape {
            ImageShape::Line => 1,
            ImageShape::Flat => 2,
            _ => 3,
        };
        if at.class != Class::Sint || at.len != axes || at.columns != 1 || at.is_array() {
            return Err(error(line, "wrong coordinates of an image"));
        }
        let allowed = match call {
            Call::Load => reads,
            Call::Store => writes,
            _ => reads && writes,
        };
        if !allowed {
            return Err(error(line, "the shader may not do this with the image"));
        }
        let home = (Memory::Global, FIRST + image);
        let (inside, address) = self.texel_place(image, at, line)?;
        let result = match call {
            Call::Load => {
                self.p.expect(")")?;
                let words = format.bytes().div_ceil(4) as usize;
                let deed = Deed::Load(words as u8);
                let raw = (words, Type::U32);
                let mut texel = self.act(deed, home, address, &[], raw, line)?;
                let no = self.word(0, line)?;
                for word in &mut texel[..words] {
                    let choice = Expr::FSelect {
                        cond: inside,
                        yes: *word,
                        no,
                    };
                    *word = self.p.push(choice, line)?;
                }
                self.unpack_texel(format, &texel[..words], line)?
            }
            Call::Store => {
                self.p.expect(",")?;
                let value = self.general_expr(0, depth + 1)?;
                self.p.expect(")")?;
                if value.class != class || value.len != 4 || value.columns != 1 {
                    return Err(error(line, "wrong type of a texel"));
                }
                let words = self.pack_texel(format, value, line)?;
                self.path_conds.push((inside, true));
                let deed = Deed::Store(words.len() as u8);
                let done = self.act(deed, home, address, &words, (0, Type::U32), line);
                self.path_conds.pop();
                done?;
                Value::floats(0, 1)
            }
            Call::Change(mut operation) => {
                if self.language == Language::Es(310) && !self.extensions.has(Feature::ImageAtomics)
                {
                    return Err(error(line, "GL_OES_shader_image_atomic is not enabled"));
                }
                let exchange = operation == Operation::Exchange;
                if format.bits != 32 || format.channels != 1 || class == Class::Float && !exchange {
                    return Err(error(line, "no atomic functions for this image"));
                }
                let count = if operation == Operation::CompSwap {
                    2
                } else {
                    1
                };
                let mut operands = [0; 2];
                for operand in &mut operands[..count] {
                    self.p.expect(",")?;
                    let value = self.general_expr(0, depth + 1)?;
                    let ty = Ty::plain(class, 1, 1);
                    *operand = self.coerce_value(value, ty, line)?.idx[0];
                }
                self.p.expect(")")?;
                // The hardware wants the new word first.
                if count == 2 {
                    operands.swap(0, 1);
                }
                if class == Class::Sint {
                    operation = memory::with_sign(operation);
                }
                self.path_conds.push((inside, true));
                let deed = Deed::Change(operation);
                let data = &operands[..count];
                let old = self.act(deed, home, address, data, (1, Type::U32), line);
                self.path_conds.pop();
                let choice = Expr::FSelect {
                    cond: inside,
                    yes: old?[0],
                    no: self.word(0, line)?,
                };
                let mut old = Value::single(self.p.push(choice, line)?);
                old.class = class;
                old
            }
            Call::Size => unreachable!(),
        };
        Ok(Some(result))
    }

    /// The four numbers of a texel in so many words of memory.
    fn unpack_texel(&mut self, format: ImageFormat, words: &[usize], line: usize) -> Result<Value> {
        let class = Class::from(format.class);
        let mut texel = Value::of(Ty::plain(class, 4, 1));
        let bits = u32::from(format.bits);
        for (k, number) in texel.idx.iter_mut().enumerate().take(4) {
            *number = if k >= usize::from(format.channels) {
                // What an image does not have is zero, and alpha is one.
                let one = match class {
                    Class::Float => 1.0f32.to_bits(),
                    _ => 1,
                };
                let word = if k == 3 { one } else { 0 };
                self.p.push(Expr::Literal(class.node(), word), line)?
            } else {
                let at = k as u32 * bits;
                let (word, shift) = (words[at as usize / 32], at % 32);
                match (format.normalized, class) {
                    (Some(false), _) => self.unpack_unorm(word, shift, bits, line)?,
                    (Some(true), _) => self.unpack_snorm(word, shift, bits, line)?,
                    (None, Class::Float) if bits == 16 => self.unpack_half(word, shift, line)?,
                    _ if bits == 32 => word,
                    _ => self.bits_of_word(word, shift, bits, class == Class::Sint, line)?,
                }
            };
        }
        Ok(texel)
    }

    /// The words that a texel has in memory.
    fn pack_texel(&mut self, format: ImageFormat, texel: Value, line: usize) -> Result<Vec<usize>> {
        let bits = u32::from(format.bits);
        let mut words: Vec<usize> = Vec::new();
        for (k, &value) in texel.idx[..format.channels.into()].iter().enumerate() {
            let shift = k as u32 * bits % 32;
            let number = match (format.normalized, format.class) {
                _ if bits == 32 => value,
                (Some(false), _) => self.pack_unorm(value, bits, line)?,
                (Some(true), _) => self.pack_snorm(value, bits, line)?,
                (None, TexelClass::Float) => self.pack_half(value, line)?,
                (None, class) => {
                    self.nearest_number(value, bits, class == TexelClass::Sint, line)?
                }
            };
            if shift == 0 {
                words.push(number);
                continue;
            }
            let shift = self.word(shift, line)?;
            let number = self
                .p
                .push(Expr::Bitwise(Bitwise::Shl, number, shift), line)?;
            let word = words.last_mut().ok_or(error(line, "an empty texel"))?;
            *word = self
                .p
                .push(Expr::Bitwise(Bitwise::Or, *word, number), line)?;
        }
        Ok(words)
    }

    /// So many bits of a word from `shift` on, as an integer.
    fn bits_of_word(
        &mut self,
        word: usize,
        shift: u32,
        bits: u32,
        signed: bool,
        line: usize,
    ) -> Result<usize> {
        let (up, down) = (32 - bits - shift, 32 - bits);
        let (up, down) = (self.word(up, line)?, self.word(down, line)?);
        let top = self.p.push(Expr::Bitwise(Bitwise::Shl, word, up), line)?;
        let shift = if signed { Bitwise::AShr } else { Bitwise::Shr };
        self.p.push(Expr::Bitwise(shift, top, down), line)
    }

    /// The nearest integer that so many bits can hold, in the lowest bits.
    fn nearest_number(
        &mut self,
        value: usize,
        bits: u32,
        signed: bool,
        line: usize,
    ) -> Result<usize> {
        if !signed {
            let most = self.word((1 << bits) - 1, line)?;
            let cond = self
                .p
                .push(Expr::FCompare(FloatCmp::UGt, value, most), line)?;
            let choice = Expr::FSelect {
                cond,
                yes: most,
                no: value,
            };
            return self.p.push(choice, line);
        }
        let most = (1i32 << (bits - 1)) - 1;
        let mut value = value;
        for (limit, above) in [(most, true), (-most - 1, false)] {
            let limit = self.p.push(Expr::Literal(Type::I32, limit as u32), line)?;
            let (a, b) = if above {
                (value, limit)
            } else {
                (limit, value)
            };
            let cond = self.p.push(Expr::FCompare(FloatCmp::SGt, a, b), line)?;
            let choice = Expr::FSelect {
                cond,
                yes: limit,
                no: value,
            };
            value = self.p.push(choice, line)?;
        }
        let mask = self.word((1 << bits) - 1, line)?;
        self.p.push(Expr::Bitwise(Bitwise::And, value, mask), line)
    }
}
