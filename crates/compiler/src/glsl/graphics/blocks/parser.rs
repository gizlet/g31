use super::{
    BLOCK_BYTES, DEPTH, Declarations, Definition, Language, Node, Packing, Pair, Parser, Precision,
    Qualifiers, Result, STAGE_BLOCKS, Scalar, Shape, error,
};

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

impl Declarations {
    fn qualifiers(&self, p: &mut Parser<'_>) -> Result<Qualifiers> {
        let mut q = Qualifiers::default();
        while p.eat("layout") {
            p.expect("(")?;
            loop {
                let token = p.take()?;
                match token.text {
                    "shared" => q.packing = Some(Packing::Shared),
                    "std140" => q.packing = Some(Packing::Std140),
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

    fn dimensions(&self, p: &mut Parser<'_>) -> Result<Vec<u32>> {
        let mut dimensions = Vec::new();
        while p.eat("[") {
            let line = p.current().line;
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

    fn field_type(&self, p: &mut Parser<'_>) -> Result<Pair> {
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

    fn fields(&self, p: &mut Parser<'_>, block: bool) -> Result<Vec<(String, Pair)>> {
        p.expect("{")?;
        let mut fields = Vec::new();
        while !p.eat("}") {
            let line = p.current().line;
            let q = self.qualifiers(p)?;
            if q.binding.is_some() || q.packing.is_some() || (!block && q.row_major.is_some()) {
                return Err(error(line, "invalid member layout"));
            }
            if block {
                p.eat("uniform");
            }
            let mut pair = self.field_type(p)?;
            if let Some(order) = q.row_major {
                let chosen = &pair[usize::from(order)];
                pair = [chosen.clone(), chosen.clone()];
            }
            let dimensions = self.dimensions(p)?;
            loop {
                let field = self.language.identifier(p)?;
                if fields.iter().any(|(s, _)| s == field) {
                    return Err(error(line, "duplicate uniform member"));
                }
                let mut dims = self.dimensions(p)?;
                dims.extend_from_slice(&dimensions);
                if dims.len() > 1 && !matches!(self.language, Language::Es(310..)) {
                    return Err(error(line, "unsupported array dimensions"));
                }
                let [columns, rows] = &pair;
                fields.push((
                    field.to_owned(),
                    [
                        Node::array(columns.clone(), &dims, line)?,
                        Node::array(rows.clone(), &dims, line)?,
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
        let fields = self.fields(p, false)?;
        self.structures.push((
            ty.to_owned(),
            [
                Node::record(ty, &fields, 0, line)?,
                Node::record(ty, &fields, 1, line)?,
            ],
        ));
        Ok(())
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
        let fields = self.fields(p, true)?;
        let record = Node::record(ty, &fields, usize::from(row_major.unwrap_or(false)), line)?;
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
            let dims = self.dimensions(p)?;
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
