//! GPU-only polygon expansion. JS1 captures the unprojected outputs of
//! the user's VS once, then runs the clip kernel into a private VBO.
//! Only the layout, original program and completion fence are visible
//! to CPU-side render planning; no vertex or edge count is mapped back.
pub(super) mod launch;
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
    program: Shader<'a>,
    source: Source,
    groups: u32,
    buffer: Buffer,
    ready: Fence,
}
#[derive(Debug)]
enum Shader<'a> {
    Borrowed(&'a Program),
    Retained(Arc<Program>),
}
impl Shader<'_> {
    fn get(&self) -> &Program {
        match self {
            Self::Borrowed(p) => p,
            Self::Retained(p) => p,
        }
    }
}

#[derive(Debug)]
enum Source {
    Polygon(Layout),
    Geometry { width: u32, indirect: Buffer },
}

impl Expanded<'_> {
    /// A deferred stream owns its linked shader. Require object identity,
    /// not a compatible replacement from a later link of the same name.
    pub fn retain(self, owner: &Arc<Program>) -> io::Result<Expanded<'static>> {
        if !std::ptr::eq(self.program.get(), owner.as_ref()) {
            return Err(invalid("polygon shader generation changed"));
        }
        Ok(Expanded {
            program: Shader::Retained(owner.clone()),
            source: self.source,
            buffer: self.buffer,
            groups: self.groups,
            ready: self.ready,
        })
    }
    pub fn completion(&self) -> &Fence {
        &self.ready
    }

    #[cfg(test)]
    pub(in crate::triangle) fn fixture<'a>(
        device: &Device,
        program: &'a Program,
        primitive: Primitive,
        status: crate::Status,
    ) -> Expanded<'a> {
        Expanded {
            program: Shader::Borrowed(program),
            source: Source::Polygon(layout(program, primitive).unwrap()),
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
    /// A GPU-generated draw command is available only for compacted GS
    /// lists. Ordinary polygon slots always keep their original schedule.
    pub fn indirect(&self) -> Option<&Buffer> {
        match &self.source {
            Source::Geometry { indirect, .. } => Some(indirect),
            Source::Polygon(_) => None,
        }
    }
    pub(super) fn geometry<'a>(
        program: &'a Program,
        buffer: &Buffer,
        indirect: &Buffer,
        width: u32,
        groups: u32,
        ready: &Fence,
    ) -> io::Result<Expanded<'a>> {
        let p = program
            .polygon()
            .ok_or_else(|| invalid("missing geometry raster program"))?;
        let raster = p.raster();
        if !(1..=3).contains(&width)
            || groups == 0
            || p.clip_mask() != 0
            || p.varyings() != 1
            || !p.point_size()
            || p.raster_stride() != 48
            || p.raw_stride() != 48
            || !raster.polygon_input()
            || raster.position_components() != 4
            || raster.reads_primitive_id()
            || raster.clip_distance_mask() != 0
            || raster.output_mask() != program.output_mask()
            || raster.sampler() != program.sampler()
            || raster.uniform_words() != program.uniform_words()
            || buffer.file_id() != indirect.file_id()
            || buffer.shares_image(indirect)
            || !buffer.transfer_data()
            || !indirect.transfer_data()
            || indirect.size() < 32
            || u64::from(groups) * u64::from(width) * 48 > buffer.size()
        {
            return Err(invalid(
                "incompatible geometry shader stream or proxy program",
            ));
        }
        super::interface::validate(raster)?;
        Ok(Expanded {
            program: Shader::Borrowed(program),
            source: Source::Geometry {
                width,
                indirect: indirect.clone(),
            },
            groups,
            buffer: buffer.clone(),
            ready: ready.clone(),
        })
    }
}

fn layout(program: &Program, primitive: Primitive) -> io::Result<Layout> {
    if !matches!(primitive, Primitive::Lines | Primitive::Points) {
        return Err(invalid("polygon expansion requires points or lines"));
    }
    let polygon = program
        .polygon()
        .ok_or_else(|| invalid("missing polygon shaders"))?;
    let capture = polygon.capture();
    let raster = polygon.raster();
    let layout = Layout {
        varyings: polygon.varyings(),
        flat_mask: program.flat_mask() as u8,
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
        || raster.flat_mask() != u16::from(layout.flat_mask)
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
        let command = plan.prepare(self, &raw, &buffer, None)?;
        let capture = program
            .polygon()
            .ok_or_else(|| invalid("missing capture shader"))?
            .capture();
        let ready = self.transform_feedback(capture, values, vertices, &[&raw], inputs)?;
        let ready = command.submit(
            self,
            &ready,
            crate::submit::ImageUse::Transfer(&buffer, None),
        )?;
        Ok(Expanded {
            program: Shader::Borrowed(program),
            source: Source::Polygon(layout),
            groups,
            buffer,
            ready,
        })
    }
}
