//! Geometry-stage recording. Device output counts never control the
//! number of CPU-side raster slots. Only a query or feedback cursor needs
//! to observe counts, and neither path re-executes user code.
use super::*;
use g31_compiler::{
    geometry::{Arena, Pipeline},
    tessellation::Pipeline as Patches,
};
use g31_linux::{GeometryOutput, Vertex};
use std::ops::Range;

pub(super) struct Generated {
    pub capacity: usize,
    pub bytes: usize,
    pub batches: usize,
    pub outputs: Vec<GeometryOutput>,
}

pub(super) enum PipelineKind<'a> {
    GS(Pipeline<'a>),
    Patch(Arc<Patches>),
}

pub(super) struct Batch<'a> {
    pub kind: PipelineKind<'a>,
    pub vertices: Range<usize>,
    pub first: u32,
    pub capacity: usize,
    pub segments: u32,
    pub vertex_bytes: usize,
    pub counter: bool,
    bytes: usize,
}

impl<'a> Batch<'a> {
    fn new(kind: PipelineKind<'a>, first: u32, page: usize) -> Result<Self> {
        let mut bytes = 0;
        let mut vertex_bytes = 0;
        let mut add = |(arena, size): (Arena, u32)| {
            bytes += (size as usize).next_multiple_of(page);
            if arena == Arena::Vertices {
                vertex_bytes = size as usize;
            }
        };
        let (n, input, segments, capacity, counter) = match &kind {
            PipelineKind::GS(p) => {
                p.arenas().for_each(&mut add);
                (
                    p.primitives(),
                    p.input_vertices(),
                    p.segments(),
                    p.capacity() / p.output_vertices(),
                    p.uses_counter(),
                )
            }
            PipelineKind::Patch(p) => {
                p.arenas().for_each(&mut add);
                (
                    p.patches(),
                    p.input_vertices(),
                    p.segments(),
                    p.capacity() / p.output_vertices(),
                    p.uses_counter(),
                )
            }
        };
        if counter {
            bytes += page;
        }
        Ok(Self {
            kind,
            vertices: (first * input) as usize..((first + n) * input) as usize,
            first,
            capacity: segments as usize * capacity as usize,
            segments,
            counter,
            vertex_bytes,
            bytes,
        })
    }
}

fn split<'a>(
    g: &'a Geometry,
    input: u32,
    groups: u32,
    per_instance: u32,
    page: usize,
) -> Result<Vec<Batch<'a>>> {
    let mut out = Vec::new();
    if let Some(tess) = &g.patches {
        let base = tess.specialize(g.shader.as_deref(), input)?;
        // Even before allocating the batch table, every reserved vertex
        // needs storage both in a segment and in the compact list.
        let minimum = u64::from(groups)
            * u64::from(base.segments())
            * u64::from(base.capacity())
            * 2
            * u64::from(g31_compiler::geometry::VERTEX);
        if minimum > polygon::OUTPUT_LIMIT as u64 {
            return Err(OUT_OF_MEMORY);
        }
        // Bound transient work without splitting a patch. A GS sees
        // dense, per-instance IDs so its rank pass owns complete instances.
        let units = if base.has_geometry() { per_instance } else { 1 };
        let slots = base
            .segments()
            .checked_mul(units)
            .filter(|n| *n <= 65535)
            .ok_or(OUT_OF_MEMORY)?;
        let size = (4096 / slots).max(1) * units;
        let mut first = 0;
        let mut cached: Option<Arc<Patches>> = None;
        while first < groups {
            let n = size.min(groups - first);
            let p = if n == 1 {
                base.clone()
            } else if let Some(p) = cached.as_ref().filter(|p| p.patches() == n) {
                (*p).clone()
            } else {
                let p = Arc::new(base.resized(n).map_err(|_| OUT_OF_MEMORY)?);
                cached = Some(p.clone());
                p
            };
            out.try_reserve(1).map_err(|_| OUT_OF_MEMORY)?;
            out.push(Batch::new(PipelineKind::Patch(p), first, page)?);
            first += n;
        }
    } else {
        let gs = g.shader.as_ref().ok_or(INVALID_OPERATION)?;
        let p = Pipeline::new(gs, groups).map_err(|_| OUT_OF_MEMORY)?;
        out.push(Batch::new(PipelineKind::GS(p), 0, page)?);
    }
    Ok(out)
}

pub(super) struct Prepared<'a> {
    pub(super) batches: Vec<Batch<'a>>,
    pub(super) capture: feedback::Capture,
    pub(super) packet: Packet,
    pub(super) per_instance: u32,
}
pub(super) fn prepare<'a>(
    c: &mut Binding,
    geometry: &'a Geometry,
    state: Recorded,
    total: usize,
    instances: usize,
    page: usize,
    discard: bool,
) -> Result<Prepared<'a>> {
    let input = if geometry.patches.is_some() {
        c.patch_vertices as usize
    } else {
        geometry
            .shader
            .as_ref()
            .ok_or(INVALID_OPERATION)?
            .input_vertices as usize
    };
    if total == 0
        || instances == 0
        || !total.is_multiple_of(input)
        || !(total / input).is_multiple_of(instances)
    {
        return Err(INVALID_OPERATION);
    }
    let groups = u32::try_from(total / input).map_err(|_| OUT_OF_MEMORY)?;
    let per_instance = (total / input / instances) as u32;
    let batches = split(geometry, input as u32, groups, per_instance, page)?;
    let capacity = batches.iter().map(|b| b.capacity).sum::<usize>();
    let class = geometry.output_class();
    let raster = c
        .raster
        .for_primitive(c.client, class, geometry.writes_point_size())?
        .with_secondary(state.program.dual_source())
        .routed(c.frames.draw_slots() & state.program.written_colors());
    if !discard {
        admit(c, capacity)?;
        if raster.expands() {
            return Err(INVALID_OPERATION);
        }
    }
    let capture = c.inputs.feedback.plan(
        class,
        capacity * geometry.output_vertices() as usize,
        &state.program,
    )?;
    // Bound the whole generation before launching the user's GS, including
    // both scan temporaries, input capture and any padded final lanes.
    let bytes = batches.iter().map(|b| b.bytes).sum::<usize>();
    if bytes > polygon::OUTPUT_LIMIT {
        return Err(OUT_OF_MEMORY);
    }
    let mut outputs = Vec::new();
    outputs
        .try_reserve_exact(batches.len())
        .map_err(|_| OUT_OF_MEMORY)?;
    let packet = Packet {
        copy_rect: None,
        indexed: None,
        general_mesh: None,
        extra: None,
        occlusion: c.inputs.queries.occlusion(),
        generated: Some(Box::new(Generated {
            capacity,
            bytes,
            batches: batches.len(),
            outputs,
        })),
        per_instance: per_instance as usize,
        edges: polygon::Edges::Uniform(7),
        mrt_blends: std::sync::OnceLock::new(),
        raster,
        state,
        vertices: Vec::new(),
        uv: None,
        position_z: None,
        position_w: None,
        colors: None,
        flat_integer: None,
    };
    Ok(Prepared {
        batches,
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
    let device = c.frames.device.as_ref().ok_or(INVALID_OPERATION)?.clone();
    let page = device.info().page_size as usize;
    let Prepared {
        batches,
        capture,
        mut packet,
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
    if batches.len() > 1 {
        storage::preflight_geometry(&inputs.storage, &capture, &packet.state, batches[0].counter)?;
    }
    let previous = inputs.budget;
    // Retain the reserved vector in the packet during admission. The host
    // budget charges its actual capacity, including the empty prefix.
    let current = if discard {
        &mut packet
    } else {
        inputs.push_packet(packet, page)?;
        inputs.pending.last_mut().ok_or(INVALID_OPERATION)?
    };
    let outputs = &mut current.generated.as_mut().ok_or(INVALID_OPERATION)?.outputs;
    let state = &current.state;
    let mut issued = false;
    let generated = || -> Result<()> {
        let mut previous_fence: Option<g31_linux::Fence> = None;
        let mut whole = Some(capture);
        for batch in &batches {
            let inputs_list = previous_fence.as_ref();
            let capture = if batches.len() == 1 {
                whole.take().unwrap()
            } else {
                inputs.feedback.plan(
                    geometry.output_class(),
                    batch.capacity * geometry.output_vertices() as usize,
                    &state.program,
                )?
            };
            let job = storage::GeometryJob {
                batch,
                inputs: inputs_list.as_slice(),
                shader: &geometry,
                state,
                vertices: &vertices[batch.vertices.clone()],
                per_instance,
                capture,
                query: inputs.queries.needs_generated(),
            };
            let (output, produced, written) =
                storage::publish_geometry(&mut inputs.storage, &device, job)?;
            issued = true;
            inputs
                .feedback
                .advance_geometry(written * geometry.output_vertices() as usize)?;
            inputs.queries.record(produced, written);
            previous_fence = Some(output.indirect_fence().clone());
            outputs.push(output);
        }
        Ok(())
    };
    if let Err(error) = generated() {
        if !discard {
            inputs.pending.pop();
            inputs.budget = previous;
            inputs.recompute_pending_flags();
        }
        // Side effects from an accepted prefix cannot be replayed.
        if issued || error == 0x507 {
            inputs.storage.fail_generated();
            return Err(0x507);
        }
        return Err(error);
    }
    Ok(())
}
