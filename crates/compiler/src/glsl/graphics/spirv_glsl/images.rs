//! Images that a compute shader loads texels from and stores them to. The text
//! uses the functions of GLSL for them.
use super::*;

/// An image that a compute shader loads or stores. The binding of the image in
/// the program is its place in a list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpirvImage {
    pub set: u32,
    pub binding: u32,
    /// Its texels are those of a buffer.
    pub buffer: bool,
}

/// The type of such an image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Storage {
    dim: u32,
    arrayed: bool,
    /// The name of its format in GLSL.
    format: &'static str,
    texels: TexelClass,
}

/// A texel of an image, for atomic instructions.
#[derive(Clone, Debug)]
pub(super) struct Texel {
    /// The number of the image, and where the texel is.
    image: usize,
    place: String,
}

/// The numbers of `Dim`.
const LINE: u32 = 0;
const FLAT: u32 = 1;
const VOLUME: u32 = 2;
const CUBE: u32 = 3;
const TEXELS: u32 = 5;

/// The name of a number of `Image Format`.
fn format_name(format: u32) -> Option<&'static str> {
    Some(match format {
        1 => "rgba32f",
        2 => "rgba16f",
        3 => "r32f",
        4 => "rgba8",
        5 => "rgba8_snorm",
        6 => "rg32f",
        21 => "rgba32i",
        22 => "rgba16i",
        23 => "rgba8i",
        24 => "r32i",
        25 => "rg32i",
        30 => "rgba32ui",
        31 => "rgba16ui",
        32 => "rgba8ui",
        33 => "r32ui",
        35 => "rg32ui",
        _ => return None,
    })
}

impl Storage {
    /// The type of an image from the operands of OpTypeImage behind the type of
    /// its texels. None if it is sampled.
    pub(super) fn parse(texels: TexelClass, words: &[u32]) -> Result<Option<Self>> {
        let &[dim, _, arrayed, samples, sampled, format, ..] = words else {
            return Err(error(1, "missing operand of OpTypeImage"));
        };
        if sampled != 2 {
            return Ok(None);
        }
        let format = format_name(format);
        let format = format.ok_or_else(|| error(1, "unsupported format of an image"))?;
        if samples != 0 || !matches!(dim, LINE | FLAT | VOLUME | CUBE | TEXELS) {
            return Err(error(1, "unsupported SPIR-V storage image"));
        }
        Ok(Some(Self {
            dim,
            arrayed: arrayed != 0,
            format,
            texels,
        }))
    }

    /// The image in a variable of this type.
    pub(super) fn at(self, set: u32, binding: u32) -> SpirvImage {
        SpirvImage {
            set,
            binding,
            buffer: self.dim == TEXELS,
        }
    }

    fn sign(self) -> &'static str {
        match self.texels {
            TexelClass::Float => "",
            TexelClass::Sint => "i",
            TexelClass::Uint => "u",
        }
    }

    /// Several lines are layers with a height of one, and the sides of several cubes
    /// are layers, too.
    fn glsl_type(self) -> &'static str {
        match (self.dim, self.arrayed) {
            (LINE | TEXELS, false) => "imageBuffer",
            (FLAT, false) => "image2D",
            (VOLUME, _) => "image3D",
            (CUBE, false) => "imageCube",
            _ => "image2DArray",
        }
    }
}

/// The images that a shader uses.
#[derive(Default)]
pub(super) struct Images(Vec<(SpirvImage, Storage)>);

impl Images {
    /// The number of an image.
    pub(super) fn find(&mut self, image: SpirvImage, storage: Storage) -> usize {
        let known = self.0.iter().position(|i| *i == (image, storage));
        known.unwrap_or_else(|| {
            self.0.push((image, storage));
            self.0.len() - 1
        })
    }

    pub(super) fn declare(&self, out: &mut String) {
        for (k, (_, storage)) in self.0.iter().enumerate() {
            let _ = writeln!(
                out,
                "layout({}, binding = {k}) uniform highp {}{} _i{k};",
                storage.format,
                storage.sign(),
                storage.glsl_type()
            );
        }
    }

    pub(super) fn all(self) -> Vec<SpirvImage> {
        self.0.into_iter().map(|(image, _)| image).collect()
    }
}

impl<'a> Emitter<'a> {
    /// The coordinates of a texel as the functions of GLSL want them.
    fn texel_place(&mut self, image: usize, id: u32, env: &HashMap<u32, Val>) -> Result<String> {
        let Storage { dim, arrayed, .. } = self.images.0[image].1;
        let flat = matches!(dim, LINE | TEXELS);
        let need = match (flat, arrayed) {
            (true, false) => 1,
            (true, true) => 2,
            (false, _) => 2 + u32::from(arrayed || dim != FLAT),
        };
        let (_, ty) = self.val_expr(id, env)?;
        let have = self.m.vec_len(ty);
        let place = self.integers(id, true, env)?;
        if have < need {
            return Err(error(1, "wrong number of image coordinates"));
        }
        let first = match have {
            1 => format!("({place})"),
            _ => format!("({place}).x"),
        };
        Ok(match (flat, arrayed) {
            (true, false) => first,
            (true, true) => format!("ivec3({first}, 0, ({place}).y)"),
            _ if have == need => place,
            _ => format!("({place}).{}", &"xyz"[..need as usize]),
        })
    }

    /// OpImageRead (98) of an image that is no input attachment.
    pub(super) fn emit_image_read(
        &mut self,
        image: usize,
        ins: &Insn,
        ctx: &mut Ctx<'a>,
        indent: &str,
    ) -> Result<()> {
        let w = &ins.words;
        ImageOperands::new(&w[4..]).end("OpImageRead")?;
        let place = self.texel_place(image, w[3], &ctx.env)?;
        let count = self.m.vec_len(w[0]) as usize;
        let parts = if count == 4 {
            String::new()
        } else {
            format!(".{}", &"xyz"[..count])
        };
        let mut texel = format!("imageLoad(_i{image}, {place}){parts}");
        if self.images.0[image].1.texels != TexelClass::Float {
            let signed = self.images.0[image].1.texels == TexelClass::Sint;
            texel = self.to_integers(texel, signed, w[0]);
        }
        let ty = self.m.glsl_type(w[0], &mut self.structs)?;
        let t = self.fresh_tmp("tx");
        let _ = writeln!(self.body, "{indent}{ty} {t} = {texel};");
        ctx.env.insert(w[1], Val::Expr(t, w[0]));
        Ok(())
    }

    /// OpImageWrite (99).
    pub(super) fn emit_image_write(
        &mut self,
        ins: &Insn,
        ctx: &mut Ctx<'a>,
        indent: &str,
    ) -> Result<()> {
        let w = &ins.words;
        let Val::Storage(image) = self.resolve_val(w[0], &ctx.env)? else {
            return Err(error(1, "expected a storage image in OpImageWrite"));
        };
        ImageOperands::new(&w[3..]).end("OpImageWrite")?;
        let place = self.texel_place(image, w[1], &ctx.env)?;
        let texels = self.images.0[image].1.texels;
        let (value, ty) = self.val_expr(w[2], &ctx.env)?;
        if self.m.texels(ty) == TexelClass::Float && texels != TexelClass::Float {
            return Err(error(1, "wrong type of a texel"));
        }
        let value = match texels {
            TexelClass::Float => value,
            _ => self.integers(w[2], texels == TexelClass::Sint, &ctx.env)?,
        };
        // The format says how many numbers count, and the others may be missing.
        let sign = self.images.0[image].1.sign();
        let value = match self.m.vec_len(ty) {
            4 => value,
            n => format!("{sign}vec4({value}{})", ", 0".repeat(4 - n as usize)),
        };
        let _ = writeln!(
            self.body,
            "{indent}imageStore(_i{image}, {place}, {value});"
        );
        Ok(())
    }

    /// OpImageTexelPointer (60).
    pub(super) fn texel_pointer(&mut self, ins: &Insn, ctx: &mut Ctx<'a>) -> Result<()> {
        let w = &ins.words;
        let Val::Addr(Addr::Storage(image)) = self.resolve_val(w[2], &ctx.env)? else {
            return Err(error(1, "expected a storage image in OpImageTexelPointer"));
        };
        let place = self.texel_place(image, w[3], &ctx.env)?;
        let texel = Texel { image, place };
        ctx.env.insert(w[1], Val::Addr(Addr::Texel(texel)));
        Ok(())
    }

    /// The size of an image for OpImageQuerySize (104).
    pub(super) fn image_size(&mut self, image: usize, ty: u32) -> Result<String> {
        let Storage { dim, arrayed, .. } = self.images.0[image].1;
        let size = format!("imageSize(_i{image})");
        let (size, count) = match (dim, arrayed) {
            (LINE | TEXELS, false) => (size, 1),
            (LINE, true) => (format!("{size}.xz"), 2),
            (CUBE, true) => (format!("({size} / ivec3(1, 1, 6))"), 3),
            (FLAT | CUBE, false) => (size, 2),
            _ => (size, 3),
        };
        if self.m.vec_len(ty) != count {
            return Err(error(1, "wrong type for the size of an image"));
        }
        Ok(self.to_integers(size, true, ty))
    }
}

/// What an atomic instruction changes.
pub(super) enum Word {
    /// Its text.
    Memory(String),
    Image(Texel, TexelClass),
}

impl Word {
    pub(super) fn of(images: &Images, texel: Texel) -> Self {
        let texels = images.0[texel.image].1.texels;
        Self::Image(texel, texels)
    }

    pub(super) fn load(&self) -> String {
        match self {
            Self::Memory(word) => word.clone(),
            Self::Image(Texel { image, place }, _) => format!("imageLoad(_i{image}, {place}).x"),
        }
    }

    pub(super) fn store(&self, value: &str) -> String {
        match self {
            Self::Memory(word) => format!("{word} = {value}"),
            Self::Image(Texel { image, place }, texels) => {
                let sign = match texels {
                    TexelClass::Float => "",
                    TexelClass::Sint => "i",
                    TexelClass::Uint => "u",
                };
                format!("imageStore(_i{image}, {place}, {sign}vec4({value}, 0, 0, 0))")
            }
        }
    }

    /// A call of the atomic function with this name.
    pub(super) fn change(&self, name: &str, operands: &str) -> String {
        match self {
            Self::Memory(word) => format!("atomic{name}({word}, {operands})"),
            Self::Image(Texel { image, place }, _) => {
                format!("imageAtomic{name}(_i{image}, {place}, {operands})")
            }
        }
    }
}
