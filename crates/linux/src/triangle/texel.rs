//! A samplerBuffer uses the fragment attribute table, independent of
//! normalized 2D textures. The private table and its exact source range
//! must remain reachable after the tiler has generated polygon lists.
use super::{
    Address, AddressSpace, Chain, Mapping, Program, Record, TILER_JOB, invalid, io, mrt, ptr,
    raster,
};
use g31_bifrost::texel::{DESCRIPTOR_BYTES, Format, Prepared, View};
use std::collections::{BTreeMap, BTreeSet};

#[cfg(test)]
mod tests;

#[derive(Debug, Clone, Copy)]
pub(super) struct Binding {
    pub table: Mapping,
    pub source: Mapping,
    pub size: u64,
    pub format: Format,
    pub descriptor: [u8; DESCRIPTOR_BYTES],
}

impl Binding {
    pub(super) fn prepare(self) -> io::Result<Prepared> {
        if self.table.file != self.source.file
            || self.table.handle == self.source.handle
            || self.table.reservation == self.source.reservation
            || self.table.size < DESCRIPTOR_BYTES as u64
        {
            return Err(invalid("invalid texel buffer ownership"));
        }
        let expected = View {
            gpu: self.source.gpu_va,
            bytes: self.source.size,
            offset: 0,
            size: self.size,
            format: self.format,
        }
        .prepare(self.table.gpu_va)
        .map_err(io::Error::other)?;
        if expected.descriptor() != &self.descriptor || u64::from(expected.data().1) != self.size {
            return Err(invalid("texel descriptor does not match the bound view"));
        }
        Ok(expected)
    }

    pub(super) fn reference(
        self,
        record: &Record<'_>,
        space: &mut AddressSpace,
        tiler: Address,
        heap: Address,
        first: &mut Chain,
        second: &mut Chain,
    ) -> io::Result<()> {
        let g = record.geometry;
        let expected = self.prepare()?;
        let program = record
            .program
            .ok_or_else(|| invalid("missing texel shader"))?;
        if program.buffer_sampler_class() != Some(expected.class()) {
            return Err(invalid("texel data and shader sampler types differ"));
        }
        if ((ptr(g, 560) >> 15) & 127) != u64::from(program.fragment_push_pairs()) {
            return Err(invalid("unexpected texel preload count"));
        }
        let slot = record
            .program
            .and_then(Program::texel_count_slot)
            .ok_or_else(|| invalid("missing texel count slot"))?;
        let gpu = space
            .resolve(tiler)
            .map_err(io::Error::other)?
            .checked_sub(TILER_JOB as u64)
            .ok_or_else(|| invalid("invalid texel draw address"))?;
        expected
            .validate(g, gpu, slot, &self.descriptor)
            .map_err(io::Error::other)?;
        let table = space.insert(self.table).map_err(io::Error::other)?;
        let texels = space.insert(self.source).map_err(io::Error::other)?;
        let buffers = Address::new(table, 0, 32);
        let attributes = Address::new(table, 32, 8);
        let data = Address::new(texels, 0, u64::from(expected.data().1));
        first.reference(tiler, buffers, ptr(g, 384));
        first.reference(tiler, attributes, ptr(g, 392));
        second.indirect(heap, buffers);
        second.indirect(heap, attributes);
        for chain in [first, second] {
            chain.reference(buffers, data, ptr(&self.descriptor, 0) & !63);
        }
        Ok(())
    }
}

/// The address graph catches handles, generations and VA overlaps. Also
/// reject aliases through another handle sharing a reservation. Repeated
/// use of one table requires identical bytes and the same live source.
pub(super) fn validate_roles(
    records: &[Record<'_>],
    private: [Mapping; 5],
    mrt: Option<&mrt::Frame>,
    depth: Option<raster::DepthInfo>,
) -> io::Result<()> {
    if !records
        .iter()
        .any(|r| r.texture.and_then(|t| t.texels()).is_some())
    {
        return Ok(());
    }
    let mut reserved = BTreeSet::from(private.map(|m| m.reservation));
    if let Some(z) = depth {
        reserved.insert(z.mapping.reservation);
    }
    if let Some(frame) = mrt {
        reserved.extend(frame.slots.iter().flatten().map(|p| p.mapping.reservation));
    }
    let mut descriptors = BTreeMap::new();
    let mut pixels = BTreeSet::new();
    for r in records {
        reserved.extend(r.fetch.map(|f| f.mapping.reservation));
        reserved.extend(r.indirect.map(|(m, _)| m.reservation));
        reserved.extend(r.polygon.map(|f| f.mapping.reservation));
        for info in r.textures() {
            if let Some(binding) = info.texels() {
                let id = binding.table.reservation;
                let image = (binding.table, binding.source, binding.descriptor);
                if descriptors
                    .insert(id, image)
                    .is_some_and(|old| old != image)
                {
                    return Err(invalid("conflicting texel descriptor views"));
                }
                pixels.insert(binding.source.reservation);
            } else {
                reserved.insert(info.mapping.reservation);
                reserved.extend(info.separate_storage().map(|m| m.reservation));
            }
        }
    }
    if pixels.iter().any(|k| reserved.contains(k))
        || descriptors
            .keys()
            .any(|k| reserved.contains(k) || pixels.contains(k))
    {
        return Err(invalid("aliased texel buffer resource"));
    }
    Ok(())
}

/// Size-only shaders retain the active sampler name at link time but
/// consume a captured scalar. No table or pixel reference is admissible.
pub(super) fn valid_extent(program: &Program, extent: Option<u32>) -> bool {
    program.size_only() == extent.is_some()
        && extent.is_none_or(|v| (1..=g31_bifrost::texel::MAX_TEXELS).contains(&v))
}

pub(super) fn check_extent(record: &Record<'_>) -> io::Result<()> {
    let slot = record.program.and_then(Program::extent_slot);
    match (slot, record.texel_extent, record.program) {
        (None, None, _) => Ok(()),
        (Some(at), Some(value), Some(program))
            if valid_extent(program, Some(value)) && record.texture.is_none() =>
        {
            let g = record.geometry;
            let pairs = (ptr(g, 560) >> 15) & 127;
            let expected = g31_bifrost::triangle::FS_PUSH + 4 * usize::from(at);
            if pairs != u64::from(program.fragment_push_pairs())
                || u64::from(at) >= 2 * pairs
                || g[expected..expected + 4] != value.to_le_bytes()
            {
                return Err(invalid("stale texture size or invalid preload count"));
            }
            Ok(())
        }
        _ => Err(invalid("missing or unexpected texture size")),
    }
}

/// Reject a late mismatch before an earlier batch can reach the GPU.
/// Both sampling paths can keep their descriptors in a SampledImage.
pub(super) fn matches_image(program: &Program, image: Option<raster::TextureInfo>) -> bool {
    if !program.needs_sampled_image() {
        return image.is_none();
    }
    let Some(image) = image else {
        return false;
    };
    program.buffer_sampler_class() == image.texels().map(|view| view.format.class())
}
