//! GPU-only polygon expansion. JS1 captures the unprojected outputs of
//! the user's VS once, then runs the clip kernel into a private VBO.
//! Only the layout, original program and completion fence are visible
//! to CPU-side render planning; no vertex or edge count is mapped back.
mod launch;
mod stream;
pub(in crate::triangle) use stream::{Fetch, Streams};

use super::{Buffer, Device, Fence, Program, invalid};
use crate::{MemoryKind, Primitive, Vertex};
use g31_bifrost::polygon::Kernel;
use g31_compiler::polygon::{Layout, Params, compile};
use std::{
    collections::HashMap,
    io,
    sync::{Arc, LazyLock, Mutex},
    time::Duration,
};

#[derive(Debug)]
pub struct Expanded<'a> {
    program: &'a Program,
    layout: Layout,
    groups: u32,
    buffer: Buffer,
    ready: Fence,
}

impl Expanded<'_> {
    #[cfg(test)]
    pub(in crate::triangle) fn fixture<'a>(
        device: &Device,
        program: &'a Program,
        primitive: Primitive,
        status: crate::Status,
    ) -> Expanded<'a> {
        Expanded {
            program,
            layout: layout(program, primitive).unwrap(),
            groups: 1,
            buffer: Buffer::retirement_fixture(device),
            ready: crate::submit::faults::test_fence(device, status),
        }
    }
    /// Throttle a producer of many independent packets. Draws add the
    /// exact fence dependency themselves, including after a stream split.
    pub fn wait(&self, timeout: Duration) -> io::Result<()> {
        self.ready.wait(timeout)
    }
}

fn layout(program: &Program, primitive: Primitive) -> io::Result<Layout> {
    if !matches!(primitive, Primitive::Lines | Primitive::Points) {
        return Err(invalid("polygon expansion requires points or lines"));
    }
    let polygon = program
        .polygon()
        .ok_or(invalid("missing polygon shaders"))?;
    let capture = polygon.capture();
    let raster = polygon.raster();
    let layout = Layout {
        varyings: polygon.varyings(),
        flat_mask: program.flat_mask(),
        clip_mask: polygon.clip_mask(),
        point_size: polygon.point_size(),
        points: primitive == Primitive::Points,
    };
    if layout.varyings > 2
        || layout.flat_mask >> layout.varyings != 0
        || layout.clip_mask != program.clip_distance_mask()
        || layout.point_size != program.writes_point_size()
        || !raster.polygon_input()
        || raster.clip_distance_mask() != 0
        || raster.interpolator_count() != usize::from(layout.varyings)
        || raster.writes_point_size() != layout.point_size
        || raster.flat_mask() != layout.flat_mask
        || raster.output_mask() != program.output_mask()
        || raster.sampler() != program.sampler()
        || raster.uniform_words() != program.uniform_words()
        || capture.uniform_words() != program.uniform_words()
        || capture
            .feedback()
            .is_none_or(|f| f.strides() != [layout.raw_stride()])
        || polygon.raw_stride() != layout.raw_stride()
        || polygon.raster_stride() != layout.raster_stride()
    {
        return Err(invalid("incompatible polygon capture and raster layouts"));
    }
    super::interface::validate(raster)?;
    Ok(layout)
}

fn kernel(layout: Layout) -> io::Result<Arc<Kernel>> {
    // The generated binary depends only on layout. Addresses, edge flags
    // and view state belong to one launch, never to this shared cache.
    static CACHE: LazyLock<Mutex<HashMap<Layout, Arc<Kernel>>>> =
        LazyLock::new(|| Mutex::new(HashMap::new()));
    let lock = || {
        CACHE
            .lock()
            .map_err(|_| io::Error::other("polygon cache poisoned"))
    };
    if let Some(k) = lock()?.get(&layout) {
        return Ok(k.clone());
    }
    let k = Arc::new(compile(layout).map_err(io::Error::other)?);
    let mut cache = lock()?;
    if cache.len() >= 16
        && let Some(old) = cache.keys().next().copied()
    {
        cache.remove(&old);
    }
    cache.try_reserve(1).map_err(io::Error::other)?;
    Ok(cache.entry(layout).or_insert(k).clone())
}

impl Device {
    /// Expand already assembled, ordered triangle vertices. One workgroup
    /// consumes one triangle. Each potential boundary produces one directed
    /// segment or point, with clipped-out slots rejected by hardware.
    pub fn expand_polygons<'a>(
        &self,
        program: &'a Program,
        values: &[f32],
        vertices: &[Vertex],
        params: Params,
        primitive: Primitive,
        inputs: &[&Fence],
    ) -> io::Result<Expanded<'a>> {
        if vertices.is_empty()
            || !vertices.len().is_multiple_of(3)
            || vertices.len() / 3 > 65535
            || values.len() != program.uniform_words()
        {
            return Err(invalid("invalid polygon expansion input count"));
        }
        let layout = layout(program, primitive)?;
        let kernel = kernel(layout)?;
        let uniforms = params.uniforms().map_err(io::Error::other)?;
        let groups = (vertices.len() / 3) as u32;
        let plan = launch::Plan::new(&kernel, layout, groups, &uniforms, self.info())?;
        // Prepare the complete compute graph before publishing the first
        // capture. No submitted job depends on command-buffer CPU storage.
        let raw = self.allocate(plan.input_bytes, MemoryKind::Data)?;
        let buffer = self.allocate(plan.output_bytes, MemoryKind::Data)?;
        let command = plan.prepare(self, &raw, &buffer)?;
        let capture = program
            .polygon()
            .ok_or(invalid("missing capture shader"))?
            .capture();
        let ready = self.transform_feedback(capture, values, vertices, &[&raw], inputs)?;
        let ready = command.submit(self, &raw, &buffer, &ready)?;
        Ok(Expanded {
            program,
            layout,
            groups,
            buffer,
            ready,
        })
    }
}
