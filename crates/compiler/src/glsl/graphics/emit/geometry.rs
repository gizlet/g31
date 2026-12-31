//! The first binary runs the application's actual vertex code once. The
//! second describes its API interface but rasterizes a GPU-generated list.
use super::*;
use crate::glsl::geometry;

pub fn link_geometry(
    vertex: &Shader<'_>,
    gs: &geometry::Shader,
    fragment: &Shader<'_>,
    bindings: &[(&str, u32, u32)],
    names: &[&str],
    interleaved: bool,
) -> Result<(Program, Program)> {
    link(
        vertex,
        Output {
            version: gs.version,
            name: &gs.varying,
            flat: gs.flat,
            point_size: gs.writes_point_size,
        },
        fragment,
        bindings,
        names,
        interleaved,
    )
}

pub fn link_evaluation(
    vertex: &Shader<'_>,
    evaluation: &crate::glsl::tessellation::Evaluation,
    fragment: &Shader<'_>,
    bindings: &[(&str, u32, u32)],
    names: &[&str],
    interleaved: bool,
) -> Result<(Program, Program)> {
    let name = evaluation
        .varying
        .as_deref()
        .ok_or(error(1, "missing evaluation output"))?;
    link(
        vertex,
        Output {
            version: 320,
            name,
            flat: evaluation.flat,
            point_size: evaluation.writes_point_size,
        },
        fragment,
        bindings,
        names,
        interleaved,
    )
}

struct Output<'a> {
    version: u16,
    name: &'a str,
    flat: bool,
    point_size: bool,
}
fn link(
    vertex: &Shader<'_>,
    output: Output<'_>,
    fragment: &Shader<'_>,
    bindings: &[(&str, u32, u32)],
    names: &[&str],
    interleaved: bool,
) -> Result<(Program, Program)> {
    let (language, header) = match output.version {
        330 => (Language::Desktop(330), "#version 330 core\n"),
        320 => (
            Language::Es(320),
            "#version 320 es\nprecision highp float;\n",
        ),
        _ => return Err(error(1, "unsupported geometry language")),
    };
    if vertex.language() != language || fragment.language() != language {
        return Err(error(1, "geometry stage language mismatch"));
    }
    // Only clip positions cross into expansion. A VS distance is not
    // implicitly forwarded to the GS or evaluation shader's output.
    check_uniforms(vertex, fragment)?;
    let mut raw = feedback::unbound(vertex, None, 0, &[], 1, &["gl_Position"], true)?;
    if raw.uv.is_some() || raw.color.is_some() || raw.position_width != 4 || !raw.attribute_active {
        return Err(error(1, "geometry requires a vec4 position stream"));
    }
    if !output.point_size && names.contains(&"gl_PointSize") {
        return Err(error(
            1,
            "gl_PointSize was not assigned by the geometry stage",
        ));
    }
    // Use the ordinary linker for output bindings, FS validation, blend
    // return PCs and feedback layout. Only the post-clip passthrough from
    // this recipe is executable. All three attribute slots come from the
    // packed GPU output, including point size even when it defaults to 1.
    let name = output.name;
    let qualifier = if output.flat { "flat " } else { "" };
    let attr = if name == "g31Vertex" {
        "g31Point"
    } else {
        "g31Vertex"
    };
    let text = format!(
        "{header}layout(location=0) in vec4 {attr};{qualifier}out vec4 {name};void main(){{gl_Position={attr};{name}={attr};gl_PointSize=1.0;}}"
    );
    let bridge = super::super::compile_shader(Stage::Vertex, &text)?;
    let mut api = feedback::unbound(&bridge, Some(fragment), 0, bindings, 1, names, interleaved)?;
    if api.reads_primitive_id() || api.sampler.is_some() || api.interpolator_count() != 1 {
        return Err(error(1, "geometry fragment input must be the linked vec4"));
    }
    combine_defaults(&mut raw, &mut api)?;
    let capture = raw
        .capture
        .as_mut()
        .ok_or(error(1, "missing position capture"))?;
    api = api.bind_with_capture(vertex, Some(fragment), &mut capture.push)?;
    capture.words = api.words;
    raw.words = api.words;
    raw.blocks = api.blocks.clone();
    api.attribute = owned(&raw.attribute)?;
    api.locations = raw.locations;
    let layout = api
        .polygon()
        .ok_or(error(1, "missing generated vertex reader"))?;
    if layout.raster_stride() != 48 || layout.varyings() != 1 || !layout.point_size() {
        return Err(error(
            1,
            "geometry vertex record does not match raster input",
        ));
    }
    Ok((raw, api))
}

/// The private capture already addresses VS words from zero. Link FS
/// names after those words and redirect each FAU source, including shared
/// names with a different declaration order. The bridge has no uniforms.
fn combine_defaults(raw: &mut Program, api: &mut Program) -> Result<()> {
    api.captured_inputs = raw.words;
    raw.uniforms
        .try_reserve(api.uniforms.len())
        .map_err(|_| error(1, "out of memory"))?;
    let mut map = [None; 56];
    let bad = error(1, "invalid generated fragment uniform");
    for u in api.uniforms.drain(..) {
        let start = u.word as usize;
        let first = if let Some(old) = raw.uniforms.iter().find(|v| v.name == u.name) {
            old.word
        } else {
            let first = raw.words as u16;
            raw.uniforms.push(Uniform { word: first, ..u });
            raw.words += u.components as usize;
            first
        };
        let slots = map
            .get_mut(start..start + usize::from(u.components))
            .ok_or(bad)?;
        for (dst, word) in slots.iter_mut().zip(first..) {
            *dst = Some(word);
        }
    }
    for slot in &mut api.fragment_push {
        if let Push::Uniform(word) = slot {
            *word = map.get(*word as usize).copied().flatten().ok_or(bad)?;
        }
    }
    api.refresh_push_flags();
    api.words = raw.words;
    for u in &raw.uniforms {
        api.uniforms.push(Uniform {
            name: owned(&u.name)?,
            components: u.components,
            columns: u.columns,
            array_len: u.array_len,
            array: u.array,
            around: u.around,
            word: u.word,
            scalar: u.scalar,
            initial: u.initial.clone(),
            location: u.location,
        });
    }
    Ok(())
}
