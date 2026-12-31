use super::{
    Arc, BLOCK_BYTES, DEPTH, Declarations, Definition, Language, Node, Packing, Parser, Precision,
    Qualifiers, Result, Rule, STAGE_BLOCKS, Scalar, Shape, Storage, Variants, error,
};

/// What a list of members belongs to.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Members {
    Structure,
    Uniforms,
    /// A buffer that a shader can change.
    Storage,
}

/// Qualifiers for memory that say nothing about where a member is.
fn is_access(token: &str) -> bool {
    matches!(
        token,
        "coherent" | "volatile" | "restrict" | "readonly" | "writeonly"
    )
}

fn precision(p: &mut Parser<'_>) -> Option<Precision> {
    if p.eat("highp") {
        Some(Precision::High)
    } else if p.eat("mediump") {
        Some(Precision::Medium)
    } else if p.eat("lowp") {
        Some(Precision::Low)
    } else {
        None
    }
}

/// Only claim layout input owned by uniform blocks. Reader handles location,
/// interpolation, default uniforms and the rest of the original declarations.
fn starts_block(p: &Parser<'_>) -> bool {
    let mut tokens = p.tokens[p.at..].iter().map(|t| t.text).peekable();
    while tokens.peek() == Some(&"layout") {
        if !tokens.by_ref().any(|t| t == ")") {
            return false;
        }
    }
    if tokens.next() != Some("uniform") {
        return false;
    }
    tokens.next() == Some(";") || tokens.next() == Some("{")
}

/// Whether a block with a buffer that the shader can change starts here.
fn starts_storage(p: &Parser<'_>) -> bool {
    let mut tokens = p.tokens[p.at..].iter().map(|t| t.text).peekable();
    while tokens.peek() == Some(&"layout") {
        if !tokens.by_ref().any(|t| t == ")") {
            return false;
        }
    }
    tokens.find(|t| !is_access(t)) == Some("buffer")
}

impl Declarations {
    fn qualifiers(&self, p: &mut Parser<'_>) -> Result<Qualifiers> {
        let mut q = Qualifiers::default();
        while p.eat("layout") {
            p.expect("(")?;
            loop {
                let token = p.take()?;
                match token.text {
                    "shared" => q.packing = Some(Packing::Shared),
                    "packed" => q.packing = Some(Packing::Packed),
                    "std140" => q.packing = Some(Packing::Std140),
                    "std430" => q.packing = Some(Packing::Std430),
                    "row_major" => q.row_major = Some(true),
                    "column_major" => q.row_major = Some(false),
                    "binding" if matches!(self.language, Language::Es(310..)) => {
                        p.expect("=")?;
                        q.binding = Some(p.decimal()?);
                    }
                    _ => return Err(error(token.line, "unsupported uniform block layout")),
                }
                if !p.eat(",") {
                    break;
                }
            }
            p.expect(")")?;
        }
        Ok(q)
    }

    fn dimensions(&self, p: &mut Parser<'_>, open: bool) -> Result<Vec<u32>> {
        let mut dimensions = Vec::new();
        while p.eat("[") {
            let line = p.current().line;
            if open && dimensions.is_empty() && p.eat("]") {
                dimensions.push(0);
                continue;
            }
            if dimensions.len() >= usize::from(DEPTH)
                || (!dimensions.is_empty() && !matches!(self.language, Language::Es(310..)))
            {
                return Err(error(line, "unsupported array dimensions"));
            }
            let name = p.current().text;
            let n = match self.constants.iter().find(|(c, _)| c == name) {
                Some(&(_, n)) => {
                    p.take()?;
                    n
                }
                None => p.decimal()?,
            };
            if n == 0 {
                return Err(error(line, "expected a positive array length"));
            }
            dimensions.push(n);
            p.expect("]")?;
        }
        Ok(dimensions)
    }

    fn field_type(&self, p: &mut Parser<'_>) -> Result<Variants> {
        let prec = precision(p);
        let t = p.take()?;
        if let Some(shape) = Shape::parse(t.text) {
            let effective = if shape.scalar == Scalar::Bool {
                if prec.is_some() {
                    return Err(error(t.line, "invalid boolean precision"));
                }
                None
            } else if matches!(self.language, Language::Es(_)) {
                let default = self.precision[usize::from(shape.scalar != Scalar::Float)];
                Some(
                    prec.or(default)
                        .ok_or(error(t.line, "missing default float precision"))?,
                )
            } else {
                None
            };
            // ESSL 3.00 §4.3.7 requires matching member precision. The
            // 3.10/3.20 table in §9.2.1 exempts uniform block members.
            let matched = if self.language == Language::Es(300) {
                effective
            } else {
                None
            };
            return Ok(shape.values(matched));
        }
        if prec.is_none()
            && let Some((_, nodes)) = self.structures.iter().find(|(s, _)| s == t.text)
        {
            return Ok(nodes.clone());
        }
        Err(error(
            t.line,
            "unsupported or incomplete uniform member type",
        ))
    }

    fn fields(&self, p: &mut Parser<'_>, of: Members) -> Result<Vec<(String, Variants)>> {
        p.expect("{")?;
        let mut fields = Vec::new();
        let mut open = false;
        while !p.eat("}") {
            let line = p.current().line;
            let mut q = self.qualifiers(p)?;
            while of == Members::Storage && is_access(p.current().text) {
                p.take()?;
                let more = self.qualifiers(p)?;
                q.row_major = more.row_major.or(q.row_major);
            }
            if q.binding.is_some()
                || q.packing.is_some()
                || (of == Members::Structure && q.row_major.is_some())
            {
                return Err(error(line, "invalid member layout"));
            }
            match of {
                Members::Structure => false,
                Members::Uniforms => p.eat("uniform"),
                Members::Storage => p.eat("buffer"),
            };
            let mut nodes = self.field_type(p)?;
            if let Some(order) = q.row_major {
                let [a, b, c, d] = nodes;
                nodes = match order {
                    false => [a.clone(), a, c.clone(), c],
                    true => [b.clone(), b, d.clone(), d],
                };
            }
            let may_open = of == Members::Storage;
            let dimensions = self.dimensions(p, may_open)?;
            loop {
                let field = self.language.identifier(p)?;
                if fields.iter().any(|(s, _)| s == field) {
                    return Err(error(line, "duplicate uniform member"));
                }
                // Only the last member can be as long as the buffer.
                if open {
                    return Err(error(line, "array without a length before another member"));
                }
                let mut dims = self.dimensions(p, may_open)?;
                dims.extend_from_slice(&dimensions);
                if dims.len() > 1 && !matches!(self.language, Language::Es(310..)) {
                    return Err(error(line, "unsupported array dimensions"));
                }
                open = dims.first() == Some(&0);
                if dims.iter().skip(1).any(|&n| n == 0) {
                    return Err(error(line, "expected a positive array length"));
                }
                let array = |node: &Arc<Node>, rule| Node::array(node.clone(), &dims, rule, line);
                let [a, b, c, d] = &nodes;
                fields.push((
                    field.to_owned(),
                    [
                        array(a, Rule::Std140)?,
                        array(b, Rule::Std140)?,
                        array(c, Rule::Std430)?,
                        array(d, Rule::Std430)?,
                    ],
                ));
                if !p.eat(",") {
                    break;
                }
            }
            p.expect(";")?;
        }
        if fields.is_empty() {
            return Err(error(p.current().line, "empty record"));
        }
        Ok(fields)
    }

    /// `struct Name { .. }`, up to the closing brace.
    pub(in super::super) fn structure(&mut self, p: &mut Parser<'_>) -> Result<()> {
        let line = p.current().line;
        p.expect("struct")?;
        let ty = self.language.identifier(p)?;
        self.global(ty, line)?;
        let fields = self.fields(p, Members::Structure)?;
        let records = Node::records(ty, &fields, line)?;
        self.structures.push((ty.to_owned(), records));
        Ok(())
    }

    /// A block with a buffer that the shader can change, if one is declared
    /// here: `layout(std430, binding = 1) readonly buffer Name { .. } name[2];`
    pub(in super::super) fn storage(&mut self, p: &mut Parser<'_>) -> Result<bool> {
        let line = p.current().line;
        if !starts_storage(p) {
            return Ok(false);
        }
        let q = self.qualifiers(p)?;
        let mut access = [true; 2];
        while p.current().text != "buffer" {
            match p.take()?.text {
                "readonly" => access[1] = false,
                "writeonly" => access[0] = false,
                _ => {}
            }
        }
        p.expect("buffer")?;
        let packing = q.packing.or(self.storage_defaults.packing);
        let row_major = q.row_major.or(self.storage_defaults.row_major);
        if p.eat(";") {
            self.storage_defaults = Qualifiers {
                packing,
                row_major,
                binding: None,
            };
            return Ok(true);
        }
        let ty = self.language.identifier(p)?;
        self.global(ty, line)?;
        let fields = self.fields(p, Members::Storage)?;
        // Nobody can know the layout of a shared or packed block but from here.
        let rule = match packing {
            Some(Packing::Std140) => Rule::Std140,
            _ => Rule::Std430,
        };
        let record = Node::record(ty, &fields, rule, row_major.unwrap_or(false), line)?;
        let (instance, dimensions) = if p.eat(";") {
            for (field, _) in &fields {
                self.global(field, line)?;
            }
            (None, Vec::new())
        } else {
            let instance = self.language.identifier(p)?;
            self.global(instance, line)?;
            let dims = self.dimensions(p, false)?;
            p.expect(";")?;
            (Some(instance.to_owned()), dims)
        };
        let count = dimensions.iter().fold(1u32, |n, d| n.saturating_mul(*d));
        let first = self.storage.last().map_or(0, |s| s.block.end());
        if count > self.most_storage.saturating_sub(first as u32) {
            return Err(error(line, "too many storage blocks"));
        }
        let [reads, writes] = access;
        self.storage.push(Storage {
            block: Definition {
                name: ty.to_owned(),
                instance,
                dimensions,
                binding: q.binding,
                packing: packing.unwrap_or_default(),
                record,
                first,
                count,
                line,
            },
            reads,
            writes,
        });
        Ok(true)
    }

    pub(in super::super) fn declaration(&mut self, p: &mut Parser<'_>) -> Result<bool> {
        let line = p.current().line;
        if p.eat("precision") {
            let prec = precision(p).ok_or(error(line, "expected precision"))?;
            let ty = p.take()?.text;
            let slot = match ty {
                "float" => Some(0),
                "int" => Some(1),
                "sampler2D"
                | "sampler3D"
                | "samplerCube"
                | "sampler2DShadow"
                | "samplerCubeShadow"
                | "sampler2DArray"
                | "sampler2DArrayShadow"
                | "samplerCubeArray"
                | "samplerCubeArrayShadow"
                | "samplerBuffer"
                | "sampler2DMS"
                | "sampler2DMSArray"
                | "isampler2D"
                | "isampler3D"
                | "isamplerCube"
                | "isampler2DArray"
                | "isamplerCubeArray"
                | "isamplerBuffer"
                | "isampler2DMS"
                | "isampler2DMSArray"
                | "usampler2D"
                | "usampler3D"
                | "usamplerCube"
                | "usampler2DArray"
                | "usamplerCubeArray"
                | "usamplerBuffer"
                | "usampler2DMS"
                | "usampler2DMSArray"
                | "image2D"
                | "image3D"
                | "imageCube"
                | "image2DArray"
                | "imageCubeArray"
                | "imageBuffer"
                | "iimage2D"
                | "iimage3D"
                | "iimageCube"
                | "iimage2DArray"
                | "iimageCubeArray"
                | "iimageBuffer"
                | "uimage2D"
                | "uimage3D"
                | "uimageCube"
                | "uimage2DArray"
                | "uimageCubeArray"
                | "uimageBuffer"
                | "atomic_uint" => None,
                _ => return Err(error(line, "unsupported default precision")),
            };
            p.expect(";")?;
            if let Some(slot) = slot {
                self.precision[slot] = Some(prec);
            }
            return Ok(true);
        }
        let structure = p.current().text == "struct";
        if !structure && !starts_block(p) {
            return Ok(false);
        }
        if !matches!(
            self.language,
            Language::Es(300..) | Language::Desktop(140..)
        ) {
            return Err(error(line, "uniform block language version"));
        }
        if structure {
            self.structure(p)?;
            p.expect(";")?;
            return Ok(true);
        }
        let layout = p.current().text == "layout";
        let q = self.qualifiers(p)?;
        p.expect("uniform")?;
        let packing = q.packing.or(self.defaults.packing);
        let row_major = q.row_major.or(self.defaults.row_major);
        if p.eat(";") {
            if !layout || q.binding.is_some() {
                return Err(error(line, "invalid global block layout"));
            }
            self.defaults = Qualifiers {
                packing,
                row_major,
                binding: None,
            };
            return Ok(true);
        }
        let ty = self.language.identifier(p)?;
        self.global(ty, line)?;
        let fields = self.fields(p, Members::Uniforms)?;
        if packing == Some(Packing::Std430) {
            return Err(error(line, "unsupported uniform block layout"));
        }
        let row_major = row_major.unwrap_or(false);
        let record = Node::record(ty, &fields, Rule::Std140, row_major, line)?;
        if record.bytes > BLOCK_BYTES {
            return Err(error(line, "uniform block size limit"));
        }
        let (instance, dimensions) = if p.eat(";") {
            for (field, _) in &fields {
                self.global(field, line)?;
            }
            (None, Vec::new())
        } else {
            if self.language == Language::Desktop(140) {
                return Err(error(line, "block instances require GLSL 1.50"));
            }
            let instance = self.language.identifier(p)?;
            self.global(instance, line)?;
            let dims = self.dimensions(p, false)?;
            p.expect(";")?;
            (Some(instance.to_owned()), dims)
        };
        let count = dimensions.iter().fold(1u32, |n, d| n.saturating_mul(*d));
        if count > STAGE_BLOCKS - self.blocks {
            return Err(error(line, "stage uniform block limit"));
        }
        if q.binding.is_some_and(|first| {
            first
                .checked_add(count)
                .is_none_or(|end| end > self.binding_points)
        }) {
            return Err(error(line, "binding range exceeds uniform buffer limit"));
        }
        self.definitions.push(Definition {
            name: ty.to_owned(),
            instance,
            dimensions,
            binding: q.binding,
            packing: packing.unwrap_or_default(),
            record,
            first: self.blocks as usize,
            count,
            line,
        });
        self.blocks += count;
        Ok(true)
    }
}
