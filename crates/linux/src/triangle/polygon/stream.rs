//! The expansion buffer never leaves this module. Only an opaque
//! Expanded value can introduce one of these fetches into a render batch.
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
        })
    }
    pub(in crate::triangle) fn check(self, program: &Program, vertices: usize) -> io::Result<()> {
        if !program.polygon_input()
            || program.clip_distance_mask() != 0
            || !(1..=2).contains(&vertices)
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
            .ok_or(invalid("invalid polygon vertex VA"))?;
        let table = base
            .checked_add(EXTENDED_INPUT as u64)
            .ok_or(invalid("invalid polygon table VA"))?;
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
        self.layout.slots() as usize
    }
    pub(in crate::triangle) fn check_device(&self, device: &Device) -> io::Result<()> {
        if self.buffer.file_id() != device.id()
            || !self.buffer.transfer_data()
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
        if !std::ptr::eq(self.program, draw.draw.program)
            || triangle >= self.groups
            || draw.state.primitive.vertices() != self.layout.vertex_count() as usize
            || draw.state.depth_range != [0., 1.]
            || draw.state.depth_bias.is_some()
        {
            return Err(invalid("mismatched expanded polygon draw"));
        }
        let stages = self
            .program
            .polygon()
            .ok_or(invalid("missing polygon raster shader"))?;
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
    pub(in crate::triangle) fn add(
        &mut self,
        at: usize,
        source: &'a Expanded<'a>,
        triangle: u32,
    ) -> io::Result<()> {
        if !self.sources.iter().any(|old| std::ptr::eq(*old, source)) {
            self.sources.try_reserve(1).map_err(io::Error::other)?;
            self.sources.push(source);
        }
        let extra = at
            .checked_sub(self.fetches.len())
            .ok_or(invalid("overlapping polygon fetches"))?;
        self.fetches
            .try_reserve(extra + source.slots())
            .map_err(io::Error::other)?;
        self.fetches.resize(at, None);
        for edge in 0..source.layout.slots() {
            self.fetches.push(Some(Fetch::new(
                source.buffer.mapping(),
                source.layout,
                source.groups,
                triangle,
                edge,
            )?));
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
