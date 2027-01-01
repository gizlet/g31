//! What a stage takes from the one before it, and what it gives to the next one or to the
//! framebuffer, as the queries about a program see it.
use super::*;

/// A variable, or a member of one that is a structure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageVariable {
    /// That of an array has `[0]` at the end.
    pub name: String,
    pub shape: blocks::Shape,
    /// The number of elements.
    pub count: u16,
    /// That of the first element. None for those that the program does not place.
    pub location: Option<u8>,
    /// Which color of a blend function an output is.
    pub index: u8,
}

impl StageVariable {
    pub(super) fn new(name: String, ty: general::Ty, location: Option<u8>) -> Result<Self> {
        let array = if ty.is_array() { "[0]" } else { "" };
        Ok(Self {
            name: name + array,
            shape: blocks::Shape {
                scalar: scalar_of(ty.class, 1)?,
                columns: ty.columns as u8,
                rows: (ty.width / ty.columns) as u8,
            },
            count: u16::try_from(ty.array.all()).map_err(|_| error(1, "a long array"))?,
            location,
            index: 0,
        })
    }

    /// One that the language has, which never has a location.
    fn builtin(name: &str, scalar: blocks::Scalar, rows: u8) -> Self {
        let columns = 1;
        Self {
            name: name.to_owned(),
            shape: blocks::Shape {
                scalar,
                columns,
                rows,
            },
            count: 1,
            location: None,
            index: 0,
        }
    }

    /// The number of the element that has this name. The first one of an array can do
    /// without its number.
    pub fn element(&self, name: &str) -> Option<u16> {
        if self.name == name {
            return Some(0);
        }
        let array = self.name.strip_suffix("[0]")?;
        let number = name.strip_prefix(array)?;
        if number.is_empty() {
            return Some(0);
        }
        let number = number.strip_prefix('[')?.strip_suffix(']')?;
        let plain = number == "0" || !number.starts_with('0');
        let digits = number.bytes().all(|b| b.is_ascii_digit());
        let number = number.parse().ok().filter(|_| plain && digits)?;
        (number < self.count).then_some(number)
    }
}

/// The class of numbers that an application sees.
pub(super) fn scalar_of(class: Class, line: usize) -> Result<blocks::Scalar> {
    Ok(match class {
        Class::Float => blocks::Scalar::Float,
        Class::Sint => blocks::Scalar::Int,
        Class::Uint => blocks::Scalar::Uint,
        Class::Bool => blocks::Scalar::Bool,
        _ => return Err(error(line, "sampler in place of a number")),
    })
}

impl Shader<'_> {
    /// What a lone fragment shader takes from the vertex shader of another program.
    pub(super) fn inputs(&self) -> Result<Vec<StageVariable>> {
        use blocks::Scalar::{Bool, Float};
        let used = emit::used_inputs(self);
        let builtins = [
            (used.place, "gl_FragCoord", Float, 4),
            (used.side, "gl_FrontFacing", Bool, 1),
            (used.point, "gl_PointCoord", Float, 2),
            (used.coverage, "gl_HelperInvocation", Bool, 1),
        ];
        let builtins = builtins.into_iter().filter(|(used, ..)| *used);
        let builtins =
            builtins.map(|(_, name, scalar, rows)| StageVariable::builtin(name, scalar, rows));
        let own = self.exchanged(&self.general_varyings_in, |k| used.lanes[k] != 0)?;
        Ok(own.into_iter().chain(builtins).collect())
    }

    /// What a compute shader takes, which are only variables of the language.
    pub(super) fn thread_inputs(&self) -> Vec<StageVariable> {
        let all = self.compute.inputs.iter();
        let rows = |name: &str| if name.ends_with("Index") { 1 } else { 3 };
        all.map(|name| StageVariable::builtin(name, blocks::Scalar::Uint, rows(name)))
            .collect()
    }

    /// What a lone vertex shader gives to the fragment shader of another program.
    pub(super) fn outputs(&self) -> Result<Vec<StageVariable>> {
        use blocks::Scalar::Float;
        let varyings = &self.general_varyings_out;
        let mut all = self.exchanged(varyings, |k| varyings[k].written)?;
        all.push(StageVariable::builtin("gl_Position", Float, 4));
        if self.point_size.is_some() {
            all.push(StageVariable::builtin("gl_PointSize", Float, 1));
        }
        Ok(all)
    }

    /// Those of `varyings` of which any vector is in use.
    fn exchanged(
        &self,
        varyings: &[general::Varying<'_>],
        used: impl Fn(usize) -> bool,
    ) -> Result<Vec<StageVariable>> {
        let all = self.exchange.variables().into_iter();
        let all = all.filter(|(_, found)| {
            let (first, count) = found.vectors;
            (first..first + count).any(&used)
        });
        all.map(|(name, found)| {
            StageVariable::new(name, found.ty, varyings[found.vectors.0].location)
        })
        .collect()
    }

    /// What a fragment shader gives to the framebuffer. `colors` says where.
    pub(super) fn colors(&self, colors: &targets::Slots) -> Result<Vec<StageVariable>> {
        let mut all = self.outputs.variables(colors)?;
        if self.frag_depth.is_some() {
            let scalar = blocks::Scalar::Float;
            all.push(StageVariable::builtin("gl_FragDepth", scalar, 1));
        }
        Ok(all)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Names, types as in GLSL, numbers of elements and locations.
    type Listed = (&'static str, &'static str, u16, Option<u8>);

    fn type_name(shape: blocks::Shape) -> String {
        let blocks::Shape {
            scalar,
            columns,
            rows,
        } = shape;
        let (one, more) = match scalar {
            blocks::Scalar::Float => ("float", "vec"),
            blocks::Scalar::Int => ("int", "ivec"),
            blocks::Scalar::Uint => ("uint", "uvec"),
            blocks::Scalar::Bool => ("bool", "bvec"),
        };
        match (columns, rows) {
            (1, 1) => one.to_owned(),
            (1, rows) => format!("{more}{rows}"),
            (columns, rows) => format!("mat{columns}x{rows}"),
        }
    }
    #[track_caller]
    fn check(found: &[StageVariable], expected: &[Listed]) {
        let found = found.iter();
        let found = found.map(|v| (v.name.clone(), type_name(v.shape), v.count, v.location));
        let expected = expected.iter();
        let expected = expected.map(|&(name, ty, n, at)| (name.to_owned(), ty.to_owned(), n, at));
        assert_eq!(found.collect::<Vec<_>>(), expected.collect::<Vec<_>>());
    }
    fn alone(stage: Stage, body: &str, names: &[&str]) -> Program {
        let source = format!(
            "#version 310 es
            #extension GL_EXT_shader_io_blocks : enable
            precision highp float;
            precision highp int;
            struct Inner {{ mat2x3 m; int n; }};
            struct Outer {{ float f[3]; Inner list[2]; }};
            {body}"
        );
        let shader = compile_general_shader(stage, &source).unwrap();
        link_alone(&shader, &[], names, true).unwrap()
    }

    #[test]
    fn a_lone_vertex_stage_lists_what_it_writes() {
        let program = alone(
            Stage::Vertex,
            "in vec4 at;
            out vec2 a; layout(location = 3) flat out uvec3 b[2]; out vec4 unused; out mat4x2 c;
            layout(location = 6) flat out Outer d;
            void main() {
                gl_Position = at; a = at.xy; b[1] = uvec3(1u); c = mat4x2(at.x);
                d.f[1] = 1.0; d.list[1].n = 3; d.list[0].m = mat2x3(1.0);
            }",
            &[],
        );
        let expected: &[Listed] = &[
            ("a", "vec2", 1, None),
            ("b[0]", "uvec3", 2, Some(3)),
            ("c", "mat4x2", 1, None),
            ("d.f[0]", "float", 3, Some(6)),
            ("d.list[0].m", "mat2x3", 1, Some(9)),
            ("d.list[1].n", "int", 1, Some(14)),
            ("gl_Position", "vec4", 1, None),
        ];
        check(program.outputs(), expected);
        assert!(program.inputs().is_empty());
        let program = alone(
            Stage::Vertex,
            "void main() { gl_PointSize = 2.0; gl_Position = vec4(0); }",
            &[],
        );
        let expected: &[Listed] = &[
            ("gl_Position", "vec4", 1, None),
            ("gl_PointSize", "float", 1, None),
        ];
        check(program.outputs(), expected);
    }

    #[test]
    fn a_lone_fragment_stage_lists_what_it_reads() {
        let program = alone(
            Stage::Fragment,
            "in vec3 a; in vec3 unused; flat in ivec2 b[3]; layout(location = 5) in float c;
            flat in Outer d;
            layout(location = 1) out ivec2 e; layout(location = 0) out vec4 f;
            void main() {
                f = vec4(a, c) + float(b[2].y) + d.list[1].m[1].z + gl_FragCoord + gl_PointCoord.x;
                e = ivec2(gl_FrontFacing, 1);
                gl_FragDepth = d.f[0];
            }",
            &[],
        );
        let expected: &[Listed] = &[
            ("a", "vec3", 1, None),
            ("b[0]", "ivec2", 3, None),
            ("c", "float", 1, Some(5)),
            ("d.f[0]", "float", 3, None),
            ("d.list[1].m", "mat2x3", 1, None),
            ("gl_FragCoord", "vec4", 1, None),
            ("gl_FrontFacing", "bool", 1, None),
            ("gl_PointCoord", "vec2", 1, None),
        ];
        check(program.inputs(), expected);
        let expected: &[Listed] = &[
            ("f", "vec4", 1, Some(0)),
            ("e", "ivec2", 1, Some(1)),
            ("gl_FragDepth", "float", 1, None),
        ];
        check(program.outputs(), expected);
    }

    #[test]
    fn a_compute_shader_reads_only_what_the_language_has() {
        let source = "#version 310 es
            layout(local_size_x = 2) in; buffer Out { uint n[]; };
            void main() { n[gl_LocalInvocationIndex] = gl_NumWorkGroups.x; }";
        let shader = compile_general_shader(Stage::Compute, source).unwrap();
        let program = link_compute(&shader).unwrap();
        let expected: &[Listed] = &[
            ("gl_NumWorkGroups", "uvec3", 1, None),
            ("gl_LocalInvocationIndex", "uint", 1, None),
        ];
        check(program.inputs(), expected);
        assert!(program.outputs().is_empty());
    }

    #[test]
    fn an_array_can_be_the_only_output() {
        let link = |body: &str, bindings: &[(&str, u32, u32)]| {
            let source = format!("#version 310 es\nprecision highp float; {body}");
            let shader = compile_general_shader(Stage::Fragment, &source)?;
            link_alone(&shader, bindings, &[], true)
        };
        let all =
            "out highp uvec2 list[3]; void main() { list[0] = uvec2(1); list[2] = uvec2(2); }";
        let program = link(all, &[]).unwrap();
        check(program.outputs(), &[("list[0]", "uvec2", 3, Some(0))]);
        let targets: Vec<_> = program.targets().collect();
        assert_eq!(targets, [(0, "list[0]"), (2, "list[2]")]);
        assert_eq!(program.output_mask(), 5);
        // The places of the elements count from that of the array.
        for (name, first) in [("list", 4), ("list[0]", 4), ("list[2]", 0)] {
            let at = if name == "list[2]" { 6 } else { first };
            let program = link(all, &[(name, at, 0)]).unwrap();
            let slots: Vec<_> = program.targets().map(|(slot, _)| slot).collect();
            assert_eq!(slots, [first as u8, 6], "{name}");
        }
        // Another output has to have a location, and then all of them.
        let two =
            "out vec4 one; out vec4 list[2]; void main() { one = vec4(1); list[1] = vec4(1); }";
        assert!(link(two, &[]).is_err());
        let far = "layout(location = 6) out vec4 list[3]; void main() { list[0] = vec4(1); }";
        assert!(link(far, &[]).is_err());
    }

    #[test]
    fn elements_have_names_of_their_own() {
        let ty = general::Ty {
            class: Class::Float,
            width: 2,
            columns: 1,
            struct_id: None,
            array: general::Lengths::NONE,
        };
        let one = StageVariable::new("a.b".into(), ty, None).unwrap();
        let mut list = one.clone();
        (list.name, list.count) = ("a.b[0]".into(), 12);
        for (name, single, element) in [
            ("a.b", Some(0), Some(0)),
            ("a.b[0]", None, Some(0)),
            ("a.b[11]", None, Some(11)),
            ("a.b[12]", None, None),
            ("a.b[01]", None, None),
            ("a.b[+1]", None, None),
            ("a.b[]", None, None),
            ("a.b[1].c", None, None),
            ("a", None, None),
        ] {
            assert_eq!(one.element(name), single, "{name}");
            assert_eq!(list.element(name), element, "{name}");
        }
    }

    #[test]
    fn a_lone_vertex_stage_can_be_captured() {
        let program = alone(
            Stage::Vertex,
            "in vec4 at; flat out Outer d; out mat2 m[2];
            void main() {
                gl_Position = at; m[0] = m[1] = mat2(at.x);
                d.f = float[3](1.0, 2.0, at.y); d.list[1].m = mat2x3(at.x);
            }",
            &["d.f", "m[1]", "d.list[1].m", "gl_Position"],
        );
        let captured = program.feedback().unwrap().varyings().iter();
        let captured: Vec<_> = captured.map(|v| (v.name.as_str(), v.size)).collect();
        let expected = [
            ("d.f", 3),
            ("m[1]", 1),
            ("d.list[1].m", 1),
            ("gl_Position", 1),
        ];
        assert_eq!(captured, expected);
    }
}
