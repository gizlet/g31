//! Legacy vertices are captured at call time. A native vertex program uses
//! the three basis coordinates to select unmodified homogeneous positions,
//! applies the current column-major transform and interpolates the color.
//! Replay changes the push words without rebuilding the machine code.
use super::{legacy::Vertex, objects::*, vertex};
use g31_compiler::graphics::{self, Program, Stage};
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
const SOLID_FS: &str = r#"#version 330 core
in vec4 tint;
layout(location=0) out vec4 rgba;
void main(){rgba=tint;}"#;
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
const TEXTURE_FS: &str = r#"#version 330 core
in vec2 uv;
in vec4 smoothColor;
uniform sampler2D image;
layout(location=0) out vec4 rgba;
void main(){rgba=texture(image,uv)*smoothColor;}"#;
const BASIS: [[f32; 2]; 3] = [[1., 0.], [0., 1.], [0., 0.]];

fn compile(textured: bool) -> std::result::Result<Program, g31_compiler::glsl::Diagnostic> {
    if textured {
        graphics::link(
            &graphics::compile_uv_vertex(TEXTURE_VS)?,
            &graphics::compile_sampled_fragment(TEXTURE_FS)?,
        )
    } else {
        graphics::link(
            &graphics::compile_shader(Stage::Vertex, SOLID_VS)?,
            &graphics::compile_shader(Stage::Fragment, SOLID_FS)?,
        )
    }
}

fn program(textured: bool) -> Result<Arc<Program>> {
    static FIXED: [OnceLock<Arc<Program>>; 2] = [OnceLock::new(), OnceLock::new()];
    let slot = &FIXED[textured as usize];
    if let Some(p) = slot.get() {
        return Ok(p.clone());
    }
    let p = Arc::new(compile(textured).map_err(|_| INVALID_OPERATION)?);
    Ok(slot.get_or_init(|| p).clone())
}

fn arguments(binary: &Program, vertices: &[Vertex; 3], mvp: &[f32; 16]) -> Result<Vec<f32>> {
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
    Ok(words)
}

pub(super) fn submit(
    c: &mut Binding,
    mode: u32,
    vertices: &[Vertex],
    mvp: [f32; 16],
) -> Result<()> {
    if !c.compatibility
        || c.client != Client::Desktop
        || c.current() != 0
        || mode != 4
        || !vertices.len().is_multiple_of(3)
        || c.clip_mask != 0
    {
        return Err(INVALID_OPERATION);
    }
    if vertices.is_empty() {
        return Ok(());
    }
    if vertices.len() / 3 > vertex::MAX_TRIANGLES {
        return Err(OUT_OF_MEMORY);
    }
    let stage = c.legacy.texture_stage()?;
    let sample = stage
        .map(|unit| c.textures.selected(unit as i32))
        .transpose()?
        .flatten();
    let binary = program(sample.is_some())?;
    let mut packets = Vec::new();
    packets
        .try_reserve_exact(vertices.len() / 3)
        .map_err(|_| OUT_OF_MEMORY)?;
    for triangle in vertices.as_chunks::<3>().0 {
        let values = arguments(&binary, triangle, &mvp)?;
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
        packets.push((
            Recorded {
                program: binary.clone(),
                locations: [0, 1, 2],
                values,
                texture,
            },
            BASIS,
            uv,
            sample.as_ref().map(|_| triangle.map(|v| v.color)),
        ));
    }
    vertex::append_legacy(c, packets)
}

#[cfg(test)]
mod tests {
    use super::*;
    const VERTEX: Vertex = Vertex {
        position: [1., 2., 3., 1.],
        color: [0.2, 0.3, 0.4, 1.],
        normal: [0., 0., 1.],
        texcoord: [0., 0., 0., 1.],
    };
    #[test]
    fn generated_pairs_have_real_programs_and_push_records() {
        for textured in [false, true] {
            let generated = compile(textured).unwrap();
            let p = program(textured).unwrap();
            assert_eq!(generated.code(), p.code());
            assert!(Arc::ptr_eq(&p, &program(textured).unwrap()));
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
            let first = arguments(&p, &triangle, &mvp).unwrap();
            mvp[12] = 32.;
            let second = arguments(&p, &triangle, &mvp).unwrap();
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
