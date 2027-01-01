//! The outputs of a shader are variables that all its functions can change.
//! Their scalars start as nodes that stand for no value at all, so that a
//! choice between one of them and something that was written is no choice.
use super::*;
use places::Root;

#[derive(Clone, Copy, Debug)]
enum Kind {
    Position,
    PointSize,
    Depth,
    SampleMask,
    /// `gl_FragColor`, or `gl_FragData` with its elements.
    Color(Builtin),
    /// `gl_SecondaryFragColorEXT`
    Secondary,
    /// A color that the shader declares, or the first one of an array.
    Declared(usize),
    /// The first of the vertex outputs that a declaration consists of.
    Varying(usize),
}

#[derive(Clone, Copy, Debug)]
pub(in crate::glsl::graphics) struct OutputVariable {
    root: Root,
    kind: Kind,
}

/// Outputs that have a place of their own in a shader.
#[derive(Default)]
pub(super) struct Finished {
    pub position: Option<Value>,
    pub point_size: Option<usize>,
    pub frag_depth: Option<usize>,
    pub sample_mask: Option<usize>,
}

const COLOR: Ty = Ty {
    class: Class::Float,
    width: 4,
    columns: 1,
    struct_id: None,
    array: Lengths::NONE,
};

/// One bit for each sample of a pixel.
const SAMPLES: Ty = Ty {
    class: Class::Sint,
    width: 1,
    columns: 1,
    struct_id: None,
    array: Lengths::one(1),
};

impl<'a> Reader<'a> {
    pub(super) fn is_undefined(&self, node: usize) -> bool {
        self.undefined.contains(&node)
    }

    pub(super) fn undefined_value(&self, ty: Ty) -> Value {
        let mut classes = Vec::new();
        self.classes(ty, &mut classes);
        let mut value = Value::of(ty);
        for (dst, class) in value.idx.iter_mut().zip(classes) {
            *dst = self.undefined[usize::from(class.node() != Type::F32)];
        }
        value
    }

    fn output(&mut self, name: &'a str, ty: Ty, kind: Kind, line: usize) -> Result<()> {
        let value = self.undefined_value(ty.element());
        let root = if ty.is_array() {
            self.local_arrays.push(LocalArray {
                name,
                elems: vec![value; ty.array.outer()],
                after: self.names.len(),
                constant: false,
            });
            Root::Array(self.local_arrays.len() - 1)
        } else {
            self.define_variable(name, value, true, line)?;
            Root::Name(self.names.len() - 1)
        };
        self.general_outputs.push(OutputVariable { root, kind });
        Ok(())
    }

    /// Define the outputs that no shader declares.
    pub(super) fn builtin_outputs(&mut self) -> Result<()> {
        self.undefined = [
            self.p.push(Expr::Literal(Type::F32, 0), 1)?,
            self.p.push(Expr::Literal(Type::U32, 0), 1)?,
        ];
        let scalar = Ty { width: 1, ..COLOR };
        if self.stage == Stage::Vertex {
            self.output("gl_Position", COLOR, Kind::Position, 1)?;
            return self.output("gl_PointSize", scalar, Kind::PointSize, 1);
        }
        if self.stage == Stage::Compute {
            return Ok(());
        }
        self.output("gl_FragDepth", scalar, Kind::Depth, 1)?;
        if matches!(self.language, Language::Es(320..)) {
            self.output("gl_SampleMask", SAMPLES, Kind::SampleMask, 1)?;
            self.covered_samples()?;
        }
        if matches!(self.language, Language::Es(300..)) {
            return Ok(());
        }
        self.output("gl_FragColor", COLOR, Kind::Color(Builtin::Color), 1)?;
        let array = Lengths::one(8);
        let data = Ty { array, ..COLOR };
        self.output("gl_FragData", data, Kind::Color(Builtin::Data), 1)?;
        if matches!(self.language, Language::Es(_)) {
            self.output("gl_FragDepthEXT", scalar, Kind::Depth, 1)?;
            self.output("gl_SecondaryFragColorEXT", COLOR, Kind::Secondary, 1)?;
        }
        Ok(())
    }

    /// `gl_SampleMaskIn`, the samples that the primitive covers.
    fn covered_samples(&mut self) -> Result<()> {
        let all = self.p.push(Expr::Input(Type::U32, GENERAL_COVERAGE), 1)?;
        let low = self.p.push(Expr::Literal(Type::U32, 0xffff), 1)?;
        let mut samples = Value::of(SAMPLES.element());
        samples.idx[0] = self.p.push(Expr::Bitwise(Bitwise::And, all, low), 1)?;
        self.local_arrays.push(LocalArray {
            name: "gl_SampleMaskIn",
            elems: vec![samples],
            after: self.names.len(),
            constant: true,
        });
        Ok(())
    }

    /// Define the variable of a declared color. `start` is its value at first.
    pub(super) fn color_output(
        &mut self,
        decl: Decl<'a>,
        ty: Ty,
        start: Option<Value>,
    ) -> Result<()> {
        let kind = Kind::Declared(self.outputs.entries.len() - ty.array.all());
        self.output(decl.name, ty, kind, decl.line)?;
        if let Some(start) = start {
            self.names.last_mut().unwrap().1 = start;
        }
        Ok(())
    }

    /// Define the variable of vertex outputs, of which `first` is the first.
    pub(super) fn vertex_output(&mut self, decl: Decl<'a>, ty: Ty, first: usize) -> Result<()> {
        self.output(decl.name, ty, Kind::Varying(first), decl.line)
    }

    /// All components of a color. Those that the shader does not have, or never
    /// writes, are those of opaque black.
    fn full_color(&mut self, mut color: Value, line: usize) -> Result<Value> {
        let one = match color.class.node() {
            Type::F32 => 1.0f32.to_bits(),
            _ => 1,
        };
        for lane in 0..4 {
            if lane >= color.len || self.is_undefined(color.idx[lane]) {
                let missing = Expr::Literal(color.class.node(), if lane == 3 { one } else { 0 });
                color.idx[lane] = self.p.push(missing, line)?;
            }
        }
        color.len = 4;
        Ok(color)
    }

    /// Collect what the shader wrote, after the end of `main`.
    pub(super) fn finish_outputs(&mut self, line: usize) -> Result<Finished> {
        let mut finished = Finished::default();
        for OutputVariable { root, kind } in std::mem::take(&mut self.general_outputs) {
            let values = match root {
                Root::Name(i) => vec![self.names[i].1.clone()],
                Root::Array(k) => self.local_arrays[k].elems.clone(),
            };
            for (element, value) in values.into_iter().enumerate() {
                let mut scalars = value.idx[..value.len].iter();
                let written = scalars.any(|&n| !self.is_undefined(n));
                // The other stage may read a varying that has no value.
                if !written && !matches!(kind, Kind::Varying(_)) {
                    continue;
                }
                match kind {
                    Kind::Position => finished.position = Some(value),
                    Kind::PointSize => finished.point_size = Some(value.idx[0]),
                    Kind::Depth => finished.frag_depth = Some(value.idx[0]),
                    Kind::SampleMask => finished.sample_mask = Some(value.idx[0]),
                    Kind::Color(builtin) => {
                        let color = self.full_color(value, line)?;
                        self.outputs
                            .assign_builtin(builtin, element as u32, color, line)?;
                    }
                    Kind::Secondary => {
                        let color = self.full_color(value, line)?;
                        self.outputs.assign_secondary_builtin(color, line)?;
                    }
                    Kind::Declared(first) => {
                        let color = self.full_color(value, line)?;
                        self.outputs.entries[first + element].value = Some(color);
                    }
                    Kind::Varying(first) => {
                        self.finish_varying(first, element, &value);
                    }
                }
            }
        }
        Ok(finished)
    }

    /// Spread one element of a vertex output over the vectors it consists of.
    fn finish_varying(&mut self, first: usize, element: usize, value: &Value) {
        let mut parts = Vec::new();
        self.vectors(value.ty(), 0, &mut parts);
        let first = first + element * parts.len();
        for (k, part) in parts.iter().enumerate() {
            let value = value.part(part.first, part.ty);
            let mut scalars = value.idx[..value.len].iter();
            let written = scalars.any(|&n| !self.is_undefined(n));
            let slot = &mut self.general_varyings_out[first + k];
            slot.value = Some(value);
            slot.written = written;
        }
    }
}
