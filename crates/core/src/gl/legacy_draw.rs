//! Legacy vertices are captured at call time. A native vertex program uses
//! the three basis coordinates to select unmodified homogeneous positions,
//! applies the current column-major transform and interpolates the color.
//! Replay changes the push words without rebuilding the machine code.
use super::{legacy::Vertex, objects::*, vertex};
use g31_compiler::graphics::{self, AlphaTest, Program, Stage};
use std::sync::{Arc, OnceLock};

const SOLID_VS: &str = r#"#version 330 core
layout(location=0) in vec2 basis;
uniform mat4 mvp;
uniform vec4 a; uniform vec4 b; uniform vec4 c;
uniform vec4 ca; uniform vec4 cb; uniform vec4 cc;
out vec4 tint;
void main(){
    float third=1.0-basis.x-basis.y;
    vec4 point=a*basis.x+b*basis.y+c*third;
    gl_Position=mvp*point;
    tint=ca*basis.x+cb*basis.y+cc*third;
}"#;
const TEXTURE_VS: &str = r#"#version 330 core
layout(location=0) in vec3 basis;
layout(location=1) in vec2 coords;
layout(location=2) in vec4 primary;
uniform mat4 mvp;
uniform vec4 a; uniform vec4 b; uniform vec4 c;
out vec2 uv;
out vec4 smoothColor;
void main(){
    float third=1.0-basis.x-basis.y;
    vec4 point=a*basis.x+b*basis.y+c*third;
    gl_Position=mvp*point;
    uv=coords;
    smoothColor=primary;
}"#;
const BASIS: [[f32; 2]; 3] = [[1., 0.], [0., 1.], [0., 0.]];

// A unit-W position can use the existing three-attribute layout. Only
// the matrix is common data. UV and color remain per vertex.
const STREAM_VS: &str = r#"#version 330 core
layout(location=0) in vec3 position;
layout(location=1) in vec2 coords;
layout(location=2) in vec4 primary;
uniform mat4 mvp;
out vec2 uv;
out vec4 smoothColor;
void main(){
    uv=coords;
    smoothColor=primary;
    gl_Position=mvp*vec4(position,1.0);
}"#;

fn fragment_source(textured: bool, multi: bool) -> String {
    // Generate the fixed-function primary color once. A second cached
    // variant fans it out to every enabled buffer, including sparse slots.
    let (inputs, expr) = if textured {
        (
            "in vec2 uv; in vec4 smoothColor; uniform sampler2D image;",
            "texture(image,uv)*smoothColor",
        )
    } else {
        ("in vec4 tint;", "tint")
    };
    let mut fs = format!("#version 330 core\n{inputs}\n");
    let count = if multi { 8 } else { 1 };
    for i in 0..count {
        fs.push_str(&format!("layout(location={i}) out vec4 rgba{i};\n"))
    }
    fs.push_str(&format!("void main(){{vec4 result={expr};"));
    for i in 0..count {
        fs.push_str(&format!("rgba{i}=result;"))
    }
    fs.push('}');
    fs
}

fn compile(
    textured: bool,
    multi: bool,
    alpha: Option<AlphaTest>,
) -> std::result::Result<Program, g31_compiler::glsl::Diagnostic> {
    let source = fragment_source(textured, multi);
    let (vs, mut fs) = if textured {
        (
            graphics::compile_uv_vertex(TEXTURE_VS)?,
            graphics::compile_sampled_fragment(&source)?,
        )
    } else {
        (
            graphics::compile_shader(Stage::Vertex, SOLID_VS)?,
            graphics::compile_shader(Stage::Fragment, &source)?,
        )
    };
    fs.set_alpha_test(alpha);
    graphics::link(&vs, &fs)
}

const TESTS: usize = AlphaTest::NotAtLeast as usize + 2;
fn variant(alpha: Option<AlphaTest>) -> usize {
    alpha.map_or(0, |test| 1 + test as usize)
}
fn stream_program(alpha: Option<AlphaTest>) -> Result<Arc<Program>> {
    static PROGRAM: [OnceLock<Arc<Program>>; TESTS] = [const { OnceLock::new() }; TESTS];
    let slot = &PROGRAM[variant(alpha)];
    if let Some(program) = slot.get() {
        return Ok(program.clone());
    }
    let fs = fragment_source(true, false);
    let vertex = graphics::compile_uv_vertex(STREAM_VS).map_err(|_| INVALID_OPERATION)?;
    let mut fragment = graphics::compile_sampled_fragment(&fs).map_err(|_| INVALID_OPERATION)?;
    fragment.set_alpha_test(alpha);
    let program = graphics::link(&vertex, &fragment).map_err(|_| INVALID_OPERATION)?;
    Ok(slot.get_or_init(|| Arc::new(program)).clone())
}

fn program(textured: bool, multi: bool, alpha: Option<AlphaTest>) -> Result<Arc<Program>> {
    static FIXED: [OnceLock<Arc<Program>>; 4 * TESTS] = [const { OnceLock::new() }; 4 * TESTS];
    let slot = &FIXED[textured as usize + 2 * multi as usize + 4 * variant(alpha)];
    if let Some(p) = slot.get() {
        return Ok(p.clone());
    }
    let p = Arc::new(compile(textured, multi, alpha).map_err(|_| INVALID_OPERATION)?);
    Ok(slot.get_or_init(|| p).clone())
}

fn arguments(
    binary: &Program,
    vertices: &[Vertex; 3],
    mvp: &[f32; 16],
    reference: Option<f32>,
) -> Result<Vec<f32>> {
    let mut words = Vec::new();
    words
        .try_reserve_exact(binary.uniform_words())
        .map_err(|_| OUT_OF_MEMORY)?;
    words.resize(binary.uniform_words(), 0.);
    for uniform in binary.uniforms() {
        let values: &[f32] = match uniform.name.as_str() {
            "mvp" => mvp,
            "a" => &vertices[0].position,
            "b" => &vertices[1].position,
            "c" => &vertices[2].position,
            "ca" => &vertices[0].color,
            "cb" => &vertices[1].color,
            "cc" => &vertices[2].color,
            _ => return Err(INVALID_OPERATION),
        };
        if values.len() != usize::from(uniform.components) {
            return Err(INVALID_OPERATION);
        }
        let from = usize::from(uniform.word);
        words
            .get_mut(from..from + values.len())
            .ok_or(INVALID_OPERATION)?
            .copy_from_slice(values);
    }
    if let Some(value) = reference {
        *words.last_mut().ok_or(INVALID_OPERATION)? = value;
    }
    Ok(words)
}

pub(super) fn submit(
    c: &mut Binding,
    mode: u32,
    vertices: &[Vertex],
    mvp: [f32; 16],
) -> Result<()> {
    if !c.compatibility || c.client != Client::Desktop || c.current() != 0 {
        return Err(INVALID_OPERATION);
    }
    // Legacy assembly has already removed incomplete groups and expanded
    // loops, strips, fans and polygons into independent primitives.
    let width = match mode {
        0 => 1,
        1 => 2,
        4 => 3,
        _ => return Err(INVALID_OPERATION),
    };
    if !vertices.len().is_multiple_of(width) {
        return Err(INVALID_OPERATION);
    }
    let count = vertices.len() / width;
    // PRIMITIVES_GENERATED observes the stream before discard and clip.
    // No shader is installed here, so transform feedback cannot be active.
    if c.inputs.discard() {
        c.inputs.record_generated(count);
        return Ok(());
    }
    if c.clip_mask != 0 {
        return Err(INVALID_OPERATION);
    }
    if count == 0 {
        return Ok(());
    }
    if count > vertex::MAX_TRIANGLES {
        return Err(OUT_OF_MEMORY);
    }
    let stage = c.legacy.texture_stage()?;
    let alpha = c.legacy.alpha.select();
    let reference = alpha.map(|_| c.legacy.alpha.reference);
    let sample = stage
        .map(|unit| {
            super::vertex::handoff::before_sample(
                c,
                unit as i32,
                g31_compiler::graphics::SamplerKind::Tex2D,
            )?;
            c.textures.selected(unit as i32)
        })
        .transpose()?
        .flatten();
    if let Some(sample) = &sample {
        super::vertex::handoff::before_depth_sample(c, sample)?;
    }
    if mode == 4
        // Keep the established small path for an isolated quad.
        && count > 2
        && c.packed_triangles
        && !c.raster.polygon_mode()
        && c.frames.draw_slots() == 1
        && let Some(image) = sample.as_ref()
        && vertices.iter().all(|v| {
            v.position[3] == 1. && v.texcoord[3] == 1. && v.position.iter().all(|x| x.is_finite())
        })
    {
        let program = stream_program(alpha)?;
        let values = arguments(
            &program,
            vertices.first_chunk().ok_or(INVALID_OPERATION)?,
            &mvp,
            reference,
        )?;
        let source = Source {
            program,
            locations: [0, 1, 2, 0],
            all_locations: super::locations([0, 1, 2]),
            texture: Some(image.clone()),
            second_texture: None,
            extra_textures: Vec::new(),
            texel_extent: None,
        };
        let state = Recorded::new(source, values.into());
        vertex::append_legacy_texture(c, state, vertices)?;
        c.inputs.record_generated(count);
        return Ok(());
    }
    let binary = program(sample.is_some(), c.frames.draw_slots() & !1 != 0, alpha)?;
    let mut packets = Vec::new();
    packets
        .try_reserve_exact(count)
        .map_err(|_| OUT_OF_MEMORY)?;
    for primitive in vertices.chunks_exact(width) {
        // The fixed-function shader uses one set of three basis vectors.
        // Unused positions are never invoked or counted by the tiler.
        let triangle = std::array::from_fn(|i| primitive[i.min(width - 1)]);
        let values = arguments(&binary, &triangle, &mvp, reference)?;
        let (texture, uv) = if let Some(sample) = &sample {
            if triangle.iter().any(|v| v.texcoord[3] != 1.) {
                return Err(INVALID_OPERATION);
            }
            (
                Some(sample.clone()),
                Some(triangle.map(|v| [v.texcoord[0], v.texcoord[1]])),
            )
        } else {
            (None, None)
        };
        let edges = triangle
            .iter()
            .enumerate()
            .fold(0, |bits, (i, v)| bits | (u8::from(v.edge) << i));
        packets.push((
            edges,
            Recorded::new(
                Source {
                    program: binary.clone(),
                    locations: [0, 1, 2, 0],
                    all_locations: super::locations([0, 1, 2]),
                    texture,
                    second_texture: None,
                    extra_textures: Vec::new(),
                    texel_extent: None,
                },
                values.into(),
            ),
            BASIS,
            uv,
            sample.as_ref().map(|_| triangle.map(|v| v.color)),
        ));
    }
    vertex::append_legacy(c, mode, packets)?;
    c.inputs.record_generated(count);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    const VERTEX: Vertex = Vertex {
        position: [1., 2., 3., 1.],
        color: [0.2, 0.3, 0.4, 1.],
        normal: [0., 0., 1.],
        edge: true,
        texcoord: [0., 0., 0., 1.],
    };
    #[test]
    fn generated_pairs_have_real_programs_and_push_records() {
        for (textured, multi) in [(false, false), (false, true), (true, false), (true, true)] {
            let generated = compile(textured, multi, None).unwrap();
            let p = program(textured, multi, None).unwrap();
            assert_eq!(generated.code(), p.code());
            assert_eq!(p.output_mask(), if multi { 255 } else { 1 });
            assert!(Arc::ptr_eq(&p, &program(textured, multi, None).unwrap()));
            assert_eq!(p.uv_attribute().is_some(), textured);
            assert_eq!(p.sampler().is_some(), textured);
            assert_eq!(p.color_attribute().is_some(), textured);
            assert_eq!(p.interpolator_count(), if textured { 2 } else { 1 });
            let mut triangle = [VERTEX; 3];
            triangle[2].position[2] = 9.;
            let mut mvp = [0.; 16];
            mvp[0] = 1.;
            mvp[5] = 1.;
            mvp[10] = 1.;
            mvp[15] = 1.;
            let first = arguments(&p, &triangle, &mvp, None).unwrap();
            mvp[12] = 32.;
            let second = arguments(&p, &triangle, &mvp, None).unwrap();
            assert_ne!(first, second);
            assert!(first.contains(&9.));
            assert!(!first.contains(&32.));
            assert_ne!(
                p.push(Stage::Vertex, [640, 480], &first).unwrap(),
                p.push(Stage::Vertex, [640, 480], &second).unwrap()
            );
            assert!(p.push(Stage::Fragment, [640, 480], &second).is_ok());
        }
    }
    #[test]
    fn core_profile_cannot_submit_compatibility_geometry() {
        let mut ctx = Binding::new(Client::Desktop, Group::default());
        assert_eq!(
            submit(&mut ctx, 4, &[VERTEX; 3], [0.; 16]),
            Err(INVALID_OPERATION)
        );
        ctx.compatibility = true;
        assert!(submit(&mut ctx, 4, &[VERTEX; 3], [0.; 16]).is_ok());
        assert_eq!(
            submit(&mut ctx, 4, &[VERTEX; 2], [0.; 16]),
            Err(INVALID_OPERATION)
        );
    }
}
