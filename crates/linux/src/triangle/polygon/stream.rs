//! Only an opaque Expanded value can introduce one of these fetches into
//! a render batch. A clipped polygon and a compacted GS list have
//! distinct indexing and depth conventions.
use super::*;
use crate::{RasterDraw, Status};
use g31_bifrost::triangle::{EXTENDED_INPUT, EXTENDED_VERTICES, GEOMETRY_BYTES};
use g31_execution::Mapping;

const _: () = assert!(EXTENDED_INPUT + 4 * 8 <= GEOMETRY_BYTES);

#[derive(Clone, Copy)]
pub(in crate::triangle) struct Fetch {
    pub mapping: Mapping,
    pub first: u32,
    pub vertices: u32,
    pub attributes: u32,
    pub geometry: bool,
}

impl Fetch {
    pub(in crate::triangle) fn new(
        mapping: Mapping,
        layout: Layout,
        groups: u32,
        triangle: u32,
        edge: u32,
    ) -> io::Result<Self> {
        if !(1..=65535).contains(&groups)
            || triangle >= groups
            || edge >= layout.slots()
            || !mapping.gpu_va.is_multiple_of(64)
            || layout.varyings > 2
            || u64::from(groups * layout.slots() * layout.vertex_count())
                * u64::from(layout.raster_stride())
                > mapping.size
        {
            return Err(invalid("polygon primitive exceeds expanded VBO"));
        }
        Ok(Self {
            mapping,
            first: (triangle * layout.slots() + edge) * layout.vertex_count(),
            vertices: layout.vertex_count(),
            attributes: layout.raster_stride() / 16,
            geometry: false,
        })
    }
    fn geometry(mapping: Mapping, width: u32, groups: u32, primitive: u32) -> io::Result<Self> {
        if !(1..=3).contains(&width)
            || primitive >= groups
            || !mapping.gpu_va.is_multiple_of(64)
            || u64::from(groups) * u64::from(width) * 48 > mapping.size
        {
            return Err(invalid("compacted primitive exceeds geometry VBO"));
        }
        Ok(Self {
            mapping,
            first: primitive
                .checked_mul(width)
                .ok_or_else(|| invalid("invalid geometry vertex index"))?,
            vertices: width,
            attributes: 3,
            geometry: true,
        })
    }
    pub(in crate::triangle) fn check(self, program: &Program, vertices: usize) -> io::Result<()> {
        if !program.polygon_input()
            || program.clip_distance_mask() != 0
            || !(1..=3).contains(&vertices)
            || !self.geometry && vertices == 3
            || self.geometry
                && (self.attributes != 3
                    || !program.writes_point_size()
                    || program.reads_primitive_id())
            || self.vertices as usize != vertices
            || self.attributes as usize
                != 1 + program.interpolator_count() + usize::from(program.writes_point_size())
            || !(1..=4).contains(&self.attributes)
        {
            return Err(invalid(
                "polygon program or primitive does not match expanded stream",
            ));
        }
        Ok(())
    }
    pub(in crate::triangle) fn encode(
        self,
        base: u64,
        g: &mut [u8; GEOMETRY_BYTES],
    ) -> io::Result<()> {
        let stride = 16 * self.attributes;
        let at = u64::from(self.first) * u64::from(stride);
        let skip = at & 63;
        let gpu = self
            .mapping
            .gpu_va
            .checked_add(at - skip)
            .ok_or_else(|| invalid("invalid polygon vertex VA"))?;
        let table = base
            .checked_add(EXTENDED_INPUT as u64)
            .ok_or_else(|| invalid("invalid polygon table VA"))?;
        g[136..144].copy_from_slice(&table.to_le_bytes());
        g[460..462].copy_from_slice(&(self.attributes as u16).to_le_bytes());
        g[768..776].copy_from_slice(&(gpu | 1).to_le_bytes());
        g[776..780].copy_from_slice(&stride.to_le_bytes());
        g[780..784].copy_from_slice(&(skip as u32 + self.vertices * stride).to_le_bytes());
        // Keep the varying table at 840 intact (including any point-size
        // destination). No inline substitute vertices remain in the image.
        g[832..840].fill(0);
        g[960..1008].fill(0);
        g[EXTENDED_VERTICES..EXTENDED_INPUT].fill(0);
        for i in 0..self.attributes as usize {
            let off = EXTENDED_INPUT + 8 * i;
            let descriptor = (191u64 << 22) | (1 << 9) | ((skip + i as u64 * 16) << 32);
            g[off..off + 8].copy_from_slice(&descriptor.to_le_bytes());
        }
        Ok(())
    }
}

impl<'a> Expanded<'a> {
    pub(in crate::triangle) fn slots(&self) -> usize {
        match &self.source {
            Source::Polygon(layout) => layout.slots() as usize,
            Source::Geometry { .. } => 1,
        }
    }
    pub(in crate::triangle) fn check_device(&self, device: &Device) -> io::Result<()> {
        if self.buffer.file_id() != device.id()
            || !self.buffer.transfer_data()
            || self
                .indirect()
                .is_some_and(|b| b.file_id() != device.id() || !b.transfer_data())
            || !matches!(self.ready.status(), Status::Active | Status::Success)
        {
            return Err(invalid("foreign or failed polygon expansion"));
        }
        Ok(())
    }
    pub(in crate::triangle) fn raster(
        &self,
        mut draw: RasterDraw<'a>,
        triangle: u32,
    ) -> io::Result<RasterDraw<'a>> {
        let width = match &self.source {
            Source::Polygon(layout) => {
                if draw.state.depth_range != [0., 1.] || draw.state.depth_bias.is_some() {
                    return Err(invalid("polygon clip shader already transformed depth"));
                }
                layout.vertex_count()
            }
            Source::Geometry { width, .. } => *width,
        };
        if !std::ptr::eq(self.program.get(), draw.draw.program)
            || triangle >= self.groups
            || draw.state.primitive.vertices() != width as usize
        {
            return Err(invalid("mismatched expanded polygon draw"));
        }
        let stages = draw
            .draw
            .program
            .polygon()
            .ok_or_else(|| invalid("missing polygon raster shader"))?;
        draw.draw.program = stages.raster();
        draw.draw.triangle.points = [[0.; 2]; 3];
        draw.state.position_z = None;
        draw.state.position_w = None;
        draw.state.uv = None;
        draw.state.colors = None;
        Ok(draw)
    }
}

#[derive(Default)]
pub(in crate::triangle) struct Streams<'a> {
    pub sources: Vec<&'a Expanded<'a>>,
    pub fetches: Vec<Option<Fetch>>,
}
impl<'a> Streams<'a> {
    pub(in crate::triangle) fn indirect_source(
        &self,
        fetch: Fetch,
    ) -> io::Result<(&'a Buffer, &'a Fence, u32)> {
        let source = self
            .sources
            .iter()
            .copied()
            .find(|s| s.buffer.mapping() == fetch.mapping)
            .ok_or_else(|| invalid("missing geometry expansion"))?;
        let Source::Geometry { width, indirect } = &source.source else {
            return Err(invalid("untrusted indirect draw source"));
        };
        let capacity = source
            .groups
            .checked_mul(*width)
            .filter(|&capacity| capacity <= 1 << 24)
            .ok_or_else(|| invalid("invalid indirect vertex capacity"))?;
        if !fetch.geometry
            || fetch.vertices != *width
            || !fetch.first.is_multiple_of(*width)
            || fetch.first >= capacity
            || !indirect.transfer_data()
            || indirect.size() < 32
            || indirect.file_id() != fetch.mapping.file
            || indirect.shares_image(&source.buffer)
        {
            return Err(invalid("stale or mismatched geometry draw command"));
        }
        Ok((indirect, &source.ready, capacity))
    }
    pub(in crate::triangle) fn add(
        &mut self,
        at: usize,
        source: &'a Expanded<'a>,
        triangle: u32,
    ) -> io::Result<()> {
        if !self
            .sources
            .iter()
            .any(|old| old.buffer.shares_image(&source.buffer))
        {
            self.sources.try_reserve(1).map_err(io::Error::other)?;
            self.sources.push(source);
        }
        let extra = at
            .checked_sub(self.fetches.len())
            .ok_or_else(|| invalid("overlapping polygon fetches"))?;
        self.fetches
            .try_reserve(extra + source.slots())
            .map_err(io::Error::other)?;
        self.fetches.resize(at, None);
        let mapping = source.buffer.mapping();
        match &source.source {
            Source::Polygon(layout) => {
                for edge in 0..layout.slots() {
                    self.fetches.push(Some(Fetch::new(
                        mapping,
                        *layout,
                        source.groups,
                        triangle,
                        edge,
                    )?));
                }
            }
            Source::Geometry { width, .. } => {
                self.fetches.push(Some(Fetch::geometry(
                    mapping,
                    *width,
                    source.groups,
                    triangle,
                )?));
            }
        }
        Ok(())
    }

    pub(in crate::triangle) fn buffers(&self) -> impl Iterator<Item = &'a Buffer> + '_ {
        self.sources.iter().map(|s| &s.buffer)
    }
    pub(in crate::triangle) fn fences(&self) -> impl Iterator<Item = &'a Fence> + '_ {
        self.sources.iter().map(|s| &s.ready)
    }
}
