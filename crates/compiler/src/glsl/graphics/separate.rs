//! Programs with one stage, and what the vertex stage of one and the fragment
//! stage of another become when a pipeline uses both.
use super::general::{GENERAL_VARYING_BASE, Varying};
use super::*;
use std::borrow::Cow;

/// Marks a uniform, a sampler or a block of the fragment stage in a program for
/// a pipeline. No name in a shader can have it.
const FRAGMENT: &str = "\u{1}";

/// The stage and the name there of a uniform, a sampler or a block in a program
/// for a pipeline.
pub fn stage_and_name(name: &str) -> (Stage, Cow<'_, str>) {
    match name.split_once(FRAGMENT) {
        Some((before, name)) => (Stage::Fragment, format!("{before}{name}").into()),
        None => (Stage::Vertex, name.into()),
    }
}

impl Shader<'_> {
    /// Link this fragment stage with one of another program from now on. What
    /// has the same name in both is not the same then.
    pub fn keep_apart(&mut self, vertex: &Shader<'_>) {
        for uniform in &mut self.general_uniforms {
            // The size of a texture has the name of its sampler at the end.
            let at = match uniform.name.starts_with(TEXTURE_SIZE) {
                true => TEXTURE_SIZE.len(),
                false => 0,
            };
            uniform.name.to_mut().insert_str(at, FRAGMENT);
            uniform.location = None;
        }
        for sampler in &mut self.general_samplers {
            sampler.name.to_mut().insert_str(0, FRAGMENT);
            sampler.location = None;
        }
        // The versions can differ, but nothing in them that matters for both.
        self.language = vertex.language;
        self.blocks.keep_apart(FRAGMENT, vertex.language);
    }
}

/// A program with nothing but this stage. It tells what the stage needs, and is
/// not for draws: the other stage reads everything, or writes zeros. But transform
/// feedback can capture `names` from a vertex stage, `interleaved` or not.
pub fn link_alone(
    shader: &Shader<'_>,
    bindings: &[(&str, u32, u32)],
    names: &[&str],
    interleaved: bool,
) -> Result<Program> {
    if !shader.general || shader.language == Language::Spirv {
        return Err(error(1, "a separate stage must use the general profile"));
    }
    let mut other = match shader.stage {
        Stage::Compute => return Err(error(1, "a compute shader has no other stage")),
        Stage::Vertex => compile_general_shader(
            Stage::Fragment,
            "#version 300 es\nout highp vec4 o;void main(){o=vec4(0);}",
        )?,
        Stage::Fragment => compile_general_shader(
            Stage::Vertex,
            "#version 300 es\nvoid main(){gl_Position=vec4(0);}",
        )?,
    };
    other.language = shader.language;
    other.blocks.keep_apart("", shader.language);
    let link = |vertex, fragment| {
        link_with_feedback(vertex, Some(fragment), 0, bindings, 1, names, interleaved)
    };
    match shader.stage {
        Stage::Vertex => {
            other.read_all(&shader.general_varyings_out);
            let mut program = link(shader, &other)?;
            program.exchange_with_others(Vec::new(), shader.outputs()?);
            Ok(program)
        }
        Stage::Fragment | Stage::Compute => {
            other.write_all(&shader.general_varyings_in);
            let mut program = link(&other, shader)?;
            let outputs = program.outputs().to_vec();
            program.exchange_with_others(shader.inputs()?, outputs);
            Ok(program)
        }
    }
}

impl<'a> Shader<'a> {
    fn node(&mut self, e: Expr) -> usize {
        self.nodes.push(e);
        self.lines.push(1);
        self.nodes.len() - 1
    }

    /// Add all of these to the color.
    fn read_all(&mut self, varyings: &[Varying<'a>]) {
        let Some(color) = self.outputs.entries.first_mut() else {
            return;
        };
        // It is not an output of the program.
        color.name = None;
        let Some(mut sum) = color.value.take() else {
            return;
        };
        for varying in varyings.iter().filter(|v| v.value.is_some()) {
            let first = GENERAL_VARYING_BASE + 4 * self.general_varyings_in.len() as u16;
            self.general_varyings_in.push(Varying {
                value: None,
                ..*varying
            });
            for lane in 0..varying.decl.width {
                let input = Expr::Input(varying.class.node(), first + lane as u16);
                let mut value = self.node(input);
                if varying.class.is_integer() {
                    value = self.node(Expr::IntegerToFloat {
                        input: value,
                        signed: false,
                    });
                }
                let total = &mut sum.idx[lane % 4];
                *total = self.node(Expr::FAdd(*total, value));
            }
        }
        self.outputs.entries[0].value = Some(sum);
    }

    fn write_all(&mut self, varyings: &[Varying<'a>]) {
        for varying in varyings {
            let zero = self.node(Expr::Literal(varying.class.node(), 0));
            let mut value = Value::floats(varying.decl.width, 1);
            value.class = varying.class;
            value.idx[..varying.decl.width].fill(zero);
            self.general_varyings_out.push(Varying {
                value: Some(value),
                ..*varying
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VERTEX: &str = "#version 310 es
        in vec4 at; in vec3 normal; uniform mat4 view; uniform float size; uniform Light { vec4 dir; };
        uniform highp sampler2D map; uniform float unused;
        layout(location = 0) out vec3 a; layout(location = 1) flat out ivec2 b; out vec2 c[2];
        void main() {
            gl_Position = view * at; gl_PointSize = size; a = normal * dir.xyz;
            b = ivec2(3, gl_VertexID); c[0] = texelFetch(map, ivec2(0), 0).xy; c[1] = at.xy;
        }";
    const FRAGMENT_STAGE: &str = "#version 320 es
        precision highp float; precision highp int;
        layout(location = 0) in vec3 other; layout(location = 1) flat in ivec2 b; in vec2 c[2];
        uniform float size; uniform mat4 view; uniform Light { vec4 dir; vec4 more; };
        uniform sampler2D map; uniform sampler2D second;
        layout(location = 1) out vec4 bright; layout(location = 0) out vec4 color;
        void main() {
            color = texture(map, c[1]) * size + dir + more;
            bright = view[0] * float(b.x) + other.xyzz + float(textureSize(second, 0).x);
        }";

    fn general(stage: Stage, source: &str) -> Shader<'_> {
        compile_general_shader(stage, source).unwrap()
    }
    fn names(program: &Program) -> Vec<String> {
        let mut names: Vec<_> = program.uniforms().iter().map(|u| u.name.clone()).collect();
        names.extend((0..program.sampler_count()).map(|i| program.sampler_at(i).unwrap().into()));
        names.extend(program.blocks().blocks.iter().map(|b| b.name.clone()));
        names.sort();
        names
    }

    #[test]
    fn one_stage_alone_has_all_that_it_needs() {
        let program = link_alone(&general(Stage::Vertex, VERTEX), &[], &[], true).unwrap();
        assert_eq!(names(&program), ["Light", "map", "size", "view"]);
        let attributes = program.general_attributes().iter();
        let attributes: Vec<_> = attributes.map(|a| a.name.as_str()).collect();
        assert_eq!(attributes, ["at", "normal", VERTEX_ID]);
        assert_eq!(program.targets().len(), 0);

        let stage = general(Stage::Fragment, FRAGMENT_STAGE);
        let program = link_alone(&stage, &[], &[], true).unwrap();
        let size = format!("{TEXTURE_SIZE}second");
        assert_eq!(
            names(&program),
            ["Light", &size, "map", "second", "size", "view"]
        );
        assert_eq!(program.general_attributes()[0].name, NO_ATTRIBUTE);
        let targets: Vec<_> = program.targets().collect();
        assert_eq!(targets, [(0, "color"), (1, "bright")]);
    }

    #[test]
    fn stages_of_two_programs_have_uniforms_of_their_own() {
        let vertex = general(Stage::Vertex, VERTEX);
        let mut fragment = general(Stage::Fragment, FRAGMENT_STAGE);
        // The versions and the blocks do not go together in one program.
        assert!(link_with_indexed_targets(&vertex, &fragment, 0, &[], 1).is_err());
        fragment.keep_apart(&vertex);
        let program = link_with_indexed_targets(&vertex, &fragment, 0, &[], 1).unwrap();
        let mut both: Vec<_> = names(&program)
            .iter()
            .map(|name| {
                let (stage, name) = stage_and_name(name);
                (stage == Stage::Fragment, name.into_owned())
            })
            .collect();
        both.sort();
        let size = format!("{TEXTURE_SIZE}second");
        // Nothing reads the output that needs the texture of the vertex stage.
        let expected = [
            (false, "Light"),
            (false, "size"),
            (false, "view"),
            (true, "Light"),
            (true, &size),
            (true, "map"),
            (true, "second"),
            (true, "size"),
            (true, "view"),
        ];
        assert_eq!(both, expected.map(|(f, n)| (f, n.to_owned())));
    }

    #[test]
    fn an_input_needs_an_output_of_the_other_program() {
        let vertex = general(Stage::Vertex, VERTEX);
        for (declaration, value) in [
            ("in vec2 missing;", "missing.x"),
            ("layout(location = 0) in vec4 a;", "a.x"),
            ("layout(location = 5) in vec3 far;", "far.x"),
        ] {
            let source = format!(
                "#version 310 es\nprecision highp float; {declaration} out vec4 o; void main() {{ o = vec4({value}); }}"
            );
            let mut fragment = general(Stage::Fragment, &source);
            fragment.keep_apart(&vertex);
            let linked = link_with_indexed_targets(&vertex, &fragment, 0, &[], 1);
            assert!(linked.is_err(), "{declaration}");
            assert!(link_alone(&fragment, &[], &[], true).is_ok());
        }
    }
}
