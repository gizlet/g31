//! Geometry-stage recording. Device output counts never control the
//! number of CPU-side raster slots. Only a query or feedback cursor needs
//! to observe counts, and neither path re-executes user code.
use super::*;
use g31_compiler::geometry::Pipeline;
use g31_linux::{GeometryOutput, Vertex};

pub(super) struct Generated {
    pub capacity: usize,
    pub bytes: usize,
    pub output: Option<GeometryOutput>,
}

pub(super) struct Prepared<'a> {
    pub(super) pipeline: Pipeline<'a>,
    pub(super) capture: feedback::Capture,
    pub(super) packet: Packet,
    pub(super) per_instance: u32,
}
pub(super) fn prepare<'a>(
    c: &Binding,
    geometry: &'a Geometry,
    state: Recorded,
    total: usize,
    instances: usize,
    page: usize,
    discard: bool,
) -> Result<Prepared<'a>> {
    let shader = &geometry.shader;
    let input = shader.input_vertices as usize;
    if total == 0
        || instances == 0
        || !total.is_multiple_of(input)
        || !(total / input).is_multiple_of(instances)
    {
        return Err(INVALID_OPERATION);
    }
    let groups = u32::try_from(total / input).map_err(|_| OUT_OF_MEMORY)?;
    let pipeline = Pipeline::new(shader, groups).map_err(|_| OUT_OF_MEMORY)?;
    let per_instance = (total / input / instances) as u32;
    let capacity = pipeline.segments() as usize * shader.max_primitives as usize;
    let class = geometry.output_class();
    let raster = c
        .raster
        .for_primitive(c.client, class, shader.writes_point_size)?
        .with_secondary(state.program.dual_source())
        .routed(c.frames.draw_slots() & state.program.output_mask());
    if !discard {
        admit(c, capacity)?;
        if raster.expands() {
            return Err(INVALID_OPERATION);
        }
    }
    let capture = c.inputs.feedback.plan(
        class,
        capacity * shader.output_vertices as usize,
        &state.program,
    )?;
    // Bound the whole generation before launching the user's GS, including
    // both scan temporaries, input capture and any padded final lanes.
    let bytes = pipeline
        .arenas()
        .map(|(_, size)| (size as usize).next_multiple_of(page))
        .sum::<usize>()
        + if shader.kernel.uses_counter() {
            page
        } else {
            0
        };
    if bytes > polygon::OUTPUT_LIMIT {
        return Err(OUT_OF_MEMORY);
    }
    let packet = Packet {
        generated: Some(Box::new(Generated {
            capacity,
            bytes,
            output: None,
        })),
        per_instance: per_instance as usize,
        edges: polygon::Edges::Uniform(7),
        blends: raster.blends(),
        raster,
        state,
        vertices: Vec::new(),
        uv: None,
        position_z: None,
        position_w: None,
        colors: None,
    };
    Ok(Prepared {
        pipeline,
        capture,
        packet,
        per_instance,
    })
}

pub(super) fn draw(
    c: &mut Binding,
    geometry: Arc<Geometry>,
    state: Recorded,
    vertices: &[Vertex],
    instances: usize,
    discard: bool,
) -> Result<()> {
    let device = c.frames.device.as_ref().ok_or(INVALID_OPERATION)?;
    let page = device.info().page_size as usize;
    let Prepared {
        pipeline,
        capture,
        packet,
        per_instance,
    } = prepare(
        c,
        &geometry,
        state,
        vertices.len(),
        instances,
        page,
        discard,
    )?;
    let inputs = &mut c.inputs;
    let previous = inputs.budget;
    let state = if discard {
        &packet.state
    } else {
        inputs.push_packet(packet, page)?;
        &inputs.pending.last().unwrap().state
    };
    let job = storage::GeometryJob {
        pipeline: &pipeline,
        shader: &geometry,
        state,
        vertices,
        per_instance,
        capture,
        query: inputs.queries.needs_generated(),
    };
    let publication = storage::publish_geometry(&mut inputs.storage, device, job);
    let (output, generated, written) = match publication {
        Ok(value) => value,
        Err(error) => {
            if !discard {
                inputs.pending.pop();
                inputs.budget = previous;
            }
            return Err(error);
        }
    };
    if !discard {
        inputs
            .pending
            .last_mut()
            .unwrap()
            .generated
            .as_mut()
            .unwrap()
            .output = Some(output);
    }
    inputs
        .feedback
        .advance_geometry(written * geometry.shader.output_vertices as usize)?;
    inputs.queries.record(generated, written);
    Ok(())
}
