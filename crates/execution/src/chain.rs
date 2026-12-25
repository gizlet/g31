//! Freeze the final address graph for **one** hardware chain. The encoder must
//! register every address it emits, including private scratch and code. The
//! backend matches these identities to live BO leases before issuing the ioctl.

use crate::Error;
use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;
use std::sync::Arc;

/// A handle is scoped to one open DRM file and may be recycled after close.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Bo {
    pub file: u64,
    pub handle: u32,
    pub generation: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mapping {
    pub file: u64,
    pub handle: u32,
    pub generation: u64,
    pub gpu_va: u64,
    pub size: u64,
    /// Identity of the dma-resv, shared by aliases, independent of GEM identity.
    pub reservation: u64,
    /// May be dereferenced through a device address on this logical device.
    pub bda: bool,
}

impl Mapping {
    pub fn bo(self) -> Bo {
        Bo {
            file: self.file,
            handle: self.handle,
            generation: self.generation,
        }
    }

    /// Validate a suballocated code range against the Bifrost 24-bit PC.
    pub fn executable(self, offset: u64, bytes: u64) -> Result<u64, Error> {
        const SEGMENT: u64 = 1 << 24;
        if !self.size.is_power_of_two()
            || self.size >= SEGMENT
            || !self.gpu_va.is_multiple_of(self.size)
            || self.gpu_va < 32 << 20
            || self
                .gpu_va
                .checked_add(self.size)
                .is_none_or(|end| end > 1 << 32)
        {
            return Err(Error::InvalidRange);
        }
        let va = self.resolve(offset, bytes)?;
        if va / SEGMENT != (va + (bytes - 1)) / SEGMENT {
            return Err(Error::InvalidRange);
        }
        Ok(va)
    }

    fn resolve(self, offset: u64, bytes: u64) -> Result<u64, Error> {
        if bytes == 0 || offset.checked_add(bytes).is_none_or(|end| end > self.size) {
            return Err(Error::InvalidRange);
        }
        self.gpu_va.checked_add(offset).ok_or(Error::InvalidRange)
    }
}

/// An exact byte range referenced by a descriptor or an indirect candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Address {
    pub bo: Bo,
    pub offset: u64,
    pub bytes: u64,
}

impl Address {
    pub const fn new(bo: Bo, offset: u64, bytes: u64) -> Self {
        Self { bo, offset, bytes }
    }
}

/// Per logical device. Make all device-address-capable allocations visible
/// here, even those absent from descriptor bindings.
#[derive(Debug)]
pub struct AddressSpace {
    file: u64,
    objects: BTreeMap<u32, Mapping>,
    ranges: BTreeMap<u64, u64>,
}

impl AddressSpace {
    pub fn new(file: u64) -> Self {
        Self {
            file,
            objects: BTreeMap::new(),
            ranges: BTreeMap::new(),
        }
    }

    pub fn insert(&mut self, mapping: Mapping) -> Result<Bo, Error> {
        let Mapping {
            file,
            gpu_va,
            size,
            handle,
            ..
        } = mapping;
        if file != self.file {
            return Err(Error::ForeignFile);
        }
        let end = gpu_va.checked_add(size).ok_or(Error::InvalidRange)?;
        if gpu_va < 32 << 20 || end > 1 << 32 || size == 0 || handle == 0 {
            return Err(Error::InvalidRange);
        }
        if self.objects.get(&handle) == Some(&mapping) {
            return Ok(mapping.bo());
        }
        if self.objects.contains_key(&handle)
            || self
                .ranges
                .range(..end)
                .next_back()
                .is_some_and(|(_, &last)| last > gpu_va)
        {
            return Err(Error::MappingConflict);
        }
        self.ranges.insert(gpu_va, end);
        self.objects.insert(handle, mapping);
        Ok(mapping.bo())
    }

    pub fn remove(&mut self, key: Bo) -> Result<(), Error> {
        let va = self.lookup(key)?.gpu_va;
        self.ranges.remove(&va);
        self.objects.remove(&key.handle);
        Ok(())
    }

    fn lookup(&self, key: Bo) -> Result<&Mapping, Error> {
        if key.file != self.file {
            return Err(Error::ForeignFile);
        }
        self.objects
            .get(&key.handle)
            .filter(|m| m.generation == key.generation)
            .ok_or(Error::StaleObject)
    }

    pub fn resolve(&self, address: Address) -> Result<u64, Error> {
        self.lookup(address.bo)?
            .resolve(address.offset, address.bytes)
    }

    /// Retain the exact verified mapping set across deferred submission.
    /// Each proof keeps an immutable owner, so no object or device-address
    /// candidate can be inserted or removed after graph traversal. The
    /// backend must still compare its actual buffer leases at submit time.
    pub fn check_shared(self: &Arc<Self>, chain: &Chain) -> Result<CheckedChain<'static>, Error> {
        let checked = self.check(chain)?;
        Ok(CheckedChain {
            space: Space::Shared(Arc::clone(self)),
            ..checked
        })
    }

    /// Traverse all reachable descriptor addresses, rejecting stale patches.
    /// A checked chain borrows this address space until submitted so the BDA
    /// candidate set cannot change under the submission.
    pub fn check(&self, chain: &Chain) -> Result<CheckedChain<'_>, Error> {
        let jc = self.resolve(chain.root)?;
        if !jc.is_multiple_of(64) {
            return Err(Error::InvalidAlignment);
        }
        if chain.root.bytes < 32 {
            return Err(Error::InvalidRange);
        }
        if chain.writes_timestamp && !chain.cycle_count {
            return Err(Error::MissingCycleCounter);
        }
        let mut objects = BTreeSet::new();
        // Each exact source range has one immutable slot. Leaf addresses
        // need no visited state: their ranges and VAs are still checked
        // on every incoming edge and their objects must still be pinned.
        let mut reached = Vec::new();
        reached
            .try_reserve_exact(chain.edges.len())
            .map_err(|_| Error::OutOfMemory)?;
        reached.resize(chain.edges.len(), false);
        // Queue only descriptors with outgoing edges. Resolving the final
        // bytes and recording the handle happen at the incoming edge, even
        // if its target is a leaf or a previously visited descriptor.
        objects.insert(chain.root.bo.handle);
        let mut todo = Vec::new();
        if let Some(root) = chain.edges.get(&chain.root) {
            todo.push((root, None));
        }
        if chain.uses_bda {
            // Also follow the references of descriptors that may themselves
            // be reached through a dynamically produced address. Preserve
            // the address order and error priority of the sparse index.
            chain.edges.for_each_ordered(|src, node| {
                if self.lookup(src.bo)?.bda {
                    todo.push((node, Some(src)));
                }
                Ok(())
            })?;
        }
        while let Some((node, implicit)) = todo.pop() {
            let visited = reached.get_mut(node.index).ok_or(Error::InvalidRange)?;
            if *visited {
                continue;
            }
            *visited = true;
            if let Some(src) = implicit {
                self.resolve(*src)?;
            }
            let mut cursor = node.head;
            while let Some(index) = cursor {
                let edge = chain
                    .edges
                    .links
                    .get(index.get() - 1)
                    .ok_or(Error::InvalidRange)?;
                cursor = edge.next;
                let (target, encoded) = (edge.target, edge.encoded);
                let mapping = self.lookup(target.bo)?;
                let va = mapping.resolve(target.offset, target.bytes)?;
                if encoded.is_some_and(|observed| observed != va) {
                    return Err(Error::UncoveredAddress);
                }
                if chain.uses_bda && mapping.bda {
                    // BDA objects are retained below, and all their
                    // outgoing descriptors were queued as roots.
                    continue;
                }
                objects.insert(target.bo.handle);
                if let Some(next) = chain.edges.get(&target) {
                    todo.push((next, None));
                }
            }
        }
        if reached.contains(&false) {
            return Err(Error::UnreachableAddress);
        }
        let capacity = if chain.uses_bda {
            self.objects.len()
        } else {
            objects.len()
        };
        let mut checked = CheckedChain {
            space: Space::Borrowed(self),
            jc,
            cycle_count: chain.cycle_count,
            handles: Vec::with_capacity(capacity),
            generations: Vec::with_capacity(capacity),
            gpu_vas: Vec::with_capacity(capacity),
            sizes: Vec::with_capacity(capacity),
        };
        let mut append = |mapping: &Mapping| {
            checked.handles.push(mapping.handle);
            checked.generations.push(mapping.generation);
            checked.gpu_vas.push(mapping.gpu_va);
            checked.sizes.push(mapping.size);
        };
        if chain.uses_bda {
            // The address space is already ordered by handle. Include
            // unbound candidates as well as explicitly reached private BOs.
            for mapping in self.objects.values() {
                if mapping.bda || objects.contains(&mapping.handle) {
                    append(mapping);
                }
            }
        } else {
            for handle in objects {
                append(&self.objects[&handle]);
            }
        }
        Ok(checked)
    }
}

#[derive(Debug)]
struct Source {
    index: usize,
    head: Option<NonZeroUsize>,
    tail: Option<NonZeroUsize>,
}

#[derive(Debug)]
struct Edge {
    target: Address,
    encoded: Option<u64>,
    next: Option<NonZeroUsize>,
}

mod sources;
use sources::Sources;

#[derive(Debug)]
pub struct Chain {
    root: Address,
    edges: Box<Sources>,
    pub uses_bda: bool,
    pub writes_timestamp: bool,
    pub cycle_count: bool,
}

impl Chain {
    pub fn new(root: Address) -> Self {
        Self {
            root,
            edges: Box::default(),
            uses_bda: false,
            writes_timestamp: false,
            cycle_count: false,
        }
    }

    /// Size a new graph for a contiguous run of descriptors in one BO.
    /// Neither the region nor the size hints restrict legal addresses.
    pub fn with_descriptors(
        root: Address,
        region: Address,
        sources: usize,
        links: usize,
    ) -> Result<Self, Error> {
        let mut chain = Self::new(root);
        *chain.edges = Sources::with_region(region, sources)?;
        chain
            .edges
            .links
            .try_reserve_exact(links)
            .map_err(|_| Error::OutOfMemory)?;
        Ok(chain)
    }

    fn add(&mut self, source: Address, target: Address, encoded: Option<u64>) {
        // Source addresses are never removed or coalesced. Assign once,
        // including when a range first appears as an indirect source.
        // One-based arena offsets preserve edge order without a separate
        // allocation per source. Earlier edges never move logically.
        let index = NonZeroUsize::new(self.edges.links.len() + 1).unwrap();
        let node = self.edges.source(source);
        if let Some(prev) = node.tail.replace(index) {
            self.edges.links[prev.get() - 1].next = Some(index);
        } else {
            node.head = Some(index);
        }
        self.edges.links.push(Edge {
            target,
            encoded,
            next: None,
        });
    }

    /// Pass the untagged address read back from the final encoded bytes.
    pub fn reference(&mut self, source: Address, target: Address, encoded_va: u64) {
        self.add(source, target, Some(encoded_va));
    }

    /// Verify a v7 1D attribute or varying buffer descriptor for an ordered
    /// vertex range. Each stream starts at byte zero of its own BO. The
    /// hardware base is rounded down to a cache line, so the advertised
    /// byte count must include any prefix before the first selected vertex.
    pub fn vertex_stream(
        &mut self,
        table: Address,
        buffer: Mapping,
        first: u32,
        count: u32,
        stride: u32,
        words: [u64; 2],
    ) -> Result<(), Error> {
        if buffer.file != table.bo.file {
            return Err(Error::ForeignFile);
        }
        if buffer.handle == table.bo.handle
            || table.bytes < 16
            || !(1..=65535).contains(&count)
            || stride == 0
        {
            return Err(Error::InvalidRange);
        }
        if !buffer.gpu_va.is_multiple_of(64)
            || !stride.is_multiple_of(4)
            || !table.offset.is_multiple_of(16)
            || !table.bytes.is_multiple_of(16)
        {
            return Err(Error::InvalidAlignment);
        }
        let start = u64::from(first) * u64::from(stride);
        let base = start & !63;
        let span = count
            .checked_mul(stride)
            .and_then(|n| n.checked_add((start - base) as u32))
            .ok_or(Error::InvalidRange)?;
        let gpu = buffer.resolve(base, u64::from(span))?;
        if words != [gpu | 1, u64::from(stride) | (u64::from(span) << 32)] {
            return Err(Error::UncoveredAddress);
        }
        self.reference(
            table,
            Address::new(buffer.bo(), base, u64::from(span)),
            words[0] & !63,
        );
        Ok(())
    }

    /// A clip workgroup emits independent point or line slots. Check
    /// both tables, including each byte offset into the aligned prefix.
    /// In particular, two point slots can share a cache line and have
    /// identical base pointers without denoting the same vertex.
    pub fn polygon_stream(
        &mut self,
        table: Address,
        buffer: Mapping,
        first: u32,
        count: u32,
        words: [u64; 2],
        attributes: &[u64],
    ) -> Result<(), Error> {
        if !(1..=2).contains(&count) || !(1..=4).contains(&attributes.len()) {
            return Err(Error::InvalidRange);
        }
        self.expanded_stream(table, buffer, first, count, words, attributes)
    }

    /// A compact GS list has one additional topology but always exactly
    /// three float4 attributes (position, varying and system values).
    pub fn geometry_stream(
        &mut self,
        table: Address,
        buffer: Mapping,
        first: u32,
        count: u32,
        words: [u64; 2],
        attributes: &[u64],
    ) -> Result<(), Error> {
        if !(1..=3).contains(&count) || attributes.len() != 3 {
            return Err(Error::InvalidRange);
        }
        self.expanded_stream(table, buffer, first, count, words, attributes)
    }

    fn expanded_stream(
        &mut self,
        table: Address,
        buffer: Mapping,
        first: u32,
        count: u32,
        words: [u64; 2],
        attributes: &[u64],
    ) -> Result<(), Error> {
        if !first.is_multiple_of(count) || table.bytes != 32 {
            return Err(Error::InvalidRange);
        }
        let stride = attributes.len() as u32 * 16;
        let skip = (u64::from(first) * u64::from(stride)) & 63;
        for (index, &word) in attributes.iter().enumerate() {
            // RGBA32F, buffer zero, byte offset enabled.
            if word != (191 << 22) | (1 << 9) | ((skip + 16 * index as u64) << 32) {
                return Err(Error::UncoveredAddress);
            }
        }
        self.vertex_stream(table, buffer, first, count, stride, words)
    }

    /// Per-primitive records keep inputs, SNAP positions, interpolants and
    /// optional half-float point sizes in the same geometry BO. Unlike a
    /// strided VBO, these streams are tightly packed with no prefix. Expose
    /// exactly the active vertices to the GPU, including the last instance.
    pub fn primitive_stream(
        &mut self,
        table: Address,
        data: Address,
        vertices: usize,
        stride: u32,
        words: [u64; 2],
    ) -> Result<(), Error> {
        if data.bo != table.bo {
            return Err(Error::StaleObject);
        }
        if !(1..=3).contains(&vertices)
            || !(matches!(stride, 2 | 16 | 32 | 48) || stride == 64 && vertices == 3)
            || table.bytes < 32
            || data.bytes != vertices as u64 * u64::from(stride)
        {
            return Err(Error::InvalidRange);
        }
        if !table.offset.is_multiple_of(16)
            || !table.bytes.is_multiple_of(16)
            || !data.offset.is_multiple_of(64)
        {
            return Err(Error::InvalidAlignment);
        }
        let table_end = table
            .offset
            .checked_add(table.bytes)
            .ok_or(Error::InvalidRange)?;
        let data_end = data
            .offset
            .checked_add(data.bytes)
            .ok_or(Error::InvalidRange)?;
        if table.offset < data_end && data.offset < table_end {
            return Err(Error::InvalidRange);
        }
        if words[0] & 63 != 1 || words[1] != (data.bytes << 32) | u64::from(stride) {
            return Err(Error::UncoveredAddress);
        }
        self.reference(table, data, words[0] & !63);
        Ok(())
    }

    /// v7 BLEND shader descriptors carry two truncated pointers (Return
    /// Value in word 2, PC in word 3). Both inherit the high 32 bits of
    /// the fragment PC. The return offset, if present, points into that
    /// fragment's executable body, never its trailing prefetch padding.
    ///
    /// This backend appends blend programs to the same executable BO as
    /// the linked shaders. All ranges include the full prefetch window.
    pub fn blend_shader(
        &mut self,
        renderer: Address,
        code: Mapping,
        fragment: Address,
        blend: Address,
        return_offset: Option<u64>,
        descriptor: u64,
    ) -> Result<(), Error> {
        const CLAUSE: u64 = 16;
        const PREFETCH: u64 = 112;
        if fragment.bo != code.bo() || blend.bo != code.bo() {
            return Err(Error::StaleObject);
        }
        if renderer.bo.file != code.file {
            return Err(Error::ForeignFile);
        }
        if !(80..=192).contains(&renderer.bytes)
            || !renderer.bytes.is_multiple_of(16)
            || renderer.bo == code.bo()
        {
            return Err(Error::InvalidRange);
        }
        for span in [fragment, blend] {
            if !span.offset.is_multiple_of(CLAUSE) || !span.bytes.is_multiple_of(CLAUSE) {
                return Err(Error::InvalidAlignment);
            }
            if span.bytes < CLAUSE + PREFETCH {
                return Err(Error::InvalidRange);
            }
        }
        let fs = code.executable(fragment.offset, fragment.bytes)?;
        let shader = code.executable(blend.offset, blend.bytes)?;
        let end = fragment.offset + fragment.bytes;
        if blend.offset < end || fs >> 32 != shader >> 32 {
            return Err(Error::InvalidRange);
        }
        // Reject all reserved bits, including a different blend mode. No
        // masking of an invalid pointer into a valid suballocation.
        if descriptor & 0xf_0000_0007 != 0 {
            return Err(Error::InvalidAlignment);
        }
        let high = fs & !u64::from(u32::MAX);
        let pc = high | (descriptor >> 32);
        let ret = descriptor & u64::from(u32::MAX);
        if pc != shader {
            return Err(Error::UncoveredAddress);
        }
        let continuation = if let Some(off) = return_offset {
            if !off.is_multiple_of(CLAUSE) {
                return Err(Error::InvalidAlignment);
            }
            if off <= fragment.offset || off > end - PREFETCH - CLAUSE {
                return Err(Error::InvalidRange);
            }
            let va = code.executable(off, end - off)?;
            if ret == 0 || high | ret != va {
                return Err(Error::UncoveredAddress);
            }
            Some((Address::new(code.bo(), off, end - off), va))
        } else {
            if ret != 0 {
                return Err(Error::UncoveredAddress);
            }
            None
        };
        self.reference(renderer, blend, pc);
        if let Some((target, va)) = continuation {
            self.reference(renderer, target, va);
        }
        Ok(())
    }

    /// Register one of the legal targets of a GPU-generated address.
    pub fn indirect(&mut self, source: Address, target: Address) {
        self.add(source, target, None);
    }
}

#[derive(Debug)]
enum Space<'a> {
    Borrowed(&'a AddressSpace),
    Shared(Arc<AddressSpace>),
    Direct { file: u64, reservations: Vec<u64> },
}

pub enum Reservations<'a> {
    Space {
        space: &'a AddressSpace,
        handles: std::slice::Iter<'a, u32>,
    },
    Direct(std::slice::Iter<'a, u64>),
}

impl Iterator for Reservations<'_> {
    type Item = u64;
    fn next(&mut self) -> Option<u64> {
        match self {
            Self::Space { space, handles } => handles.next().map(|h| space.objects[h].reservation),
            Self::Direct(iter) => iter.next().copied(),
        }
    }
}

/// Immutable and nonempty. Separate objects sharing a reservation stay in the
/// list because their GPU mappings require separate kernel job references.
#[derive(Debug)]
pub struct CheckedChain<'a> {
    space: Space<'a>,
    jc: u64,
    cycle_count: bool,
    handles: Vec<u32>,
    generations: Vec<u64>,
    gpu_vas: Vec<u64>,
    sizes: Vec<u64>,
}

impl CheckedChain<'static> {
    /// Construct a validated chain directly from trusted stage BO mappings.
    /// Deduplicates and sorts by handle, verifying alignment, file ownership
    /// and valid Panfrost GPU VA ranges without traversing a full edge graph.
    pub fn from_mappings(
        file: u64,
        jc: u64,
        cycle_count: bool,
        mappings: &[Mapping],
    ) -> Result<Self, Error> {
        if !jc.is_multiple_of(64) {
            return Err(Error::InvalidAlignment);
        }
        if mappings.is_empty() {
            return Err(Error::UncoveredAddress);
        }
        let mut sorted: Vec<Mapping> = Vec::with_capacity(mappings.len());
        for &m in mappings {
            if m.file != file {
                return Err(Error::ForeignFile);
            }
            let end = m.gpu_va.checked_add(m.size).ok_or(Error::InvalidRange)?;
            if m.gpu_va < 32 << 20 || end > 1 << 32 || m.size == 0 || m.handle == 0 {
                return Err(Error::InvalidRange);
            }
            sorted.push(m);
        }
        sorted.sort_unstable_by_key(|m| m.handle);
        let mut write = 0usize;
        for read in 0..sorted.len() {
            if write > 0 && sorted[write - 1].handle == sorted[read].handle {
                if sorted[write - 1] != sorted[read] {
                    return Err(Error::MappingConflict);
                }
                continue;
            }
            sorted[write] = sorted[read];
            write += 1;
        }
        sorted.truncate(write);
        let n = sorted.len();
        let mut handles = Vec::with_capacity(n);
        let mut generations = Vec::with_capacity(n);
        let mut gpu_vas = Vec::with_capacity(n);
        let mut sizes = Vec::with_capacity(n);
        let mut reservations = Vec::with_capacity(n);
        for m in sorted {
            handles.push(m.handle);
            generations.push(m.generation);
            gpu_vas.push(m.gpu_va);
            sizes.push(m.size);
            reservations.push(m.reservation);
        }
        Ok(Self {
            space: Space::Direct { file, reservations },
            jc,
            cycle_count,
            handles,
            generations,
            gpu_vas,
            sizes,
        })
    }
}

impl CheckedChain<'_> {
    pub fn file(&self) -> u64 {
        match &self.space {
            Space::Borrowed(space) => space.file,
            Space::Shared(space) => space.file,
            Space::Direct { file, .. } => *file,
        }
    }
    pub fn jc(&self) -> u64 {
        self.jc
    }
    pub fn cycle_count(&self) -> bool {
        self.cycle_count
    }
    pub fn handles(&self) -> &[u32] {
        &self.handles
    }
    pub fn generations(&self) -> &[u64] {
        &self.generations
    }
    pub fn gpu_vas(&self) -> &[u64] {
        &self.gpu_vas
    }
    pub fn sizes(&self) -> &[u64] {
        &self.sizes
    }

    /// Compare an externally supplied handle list for an offline submission.
    pub fn verify_handles(&self, file: u64, handles: &[u32]) -> Result<(), Error> {
        if file != self.file() {
            return Err(Error::ForeignFile);
        }
        if handles.len() != self.handles.len() {
            return Err(Error::UncoveredAddress);
        }
        let mut order = handles.to_vec();
        order.sort_unstable();
        if order != self.handles {
            return Err(Error::UncoveredAddress);
        }
        Ok(())
    }

    pub fn reservations(&self) -> Reservations<'_> {
        match &self.space {
            Space::Borrowed(space) => Reservations::Space {
                space,
                handles: self.handles.iter(),
            },
            Space::Shared(space) => Reservations::Space {
                space,
                handles: self.handles.iter(),
            },
            Space::Direct { reservations, .. } => Reservations::Direct(reservations.iter()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn damaged_source_slots_cannot_widen_or_bypass_the_graph() {
        let m = Mapping {
            file: 4,
            handle: u32::MAX,
            generation: u64::MAX,
            gpu_va: 0xffff_f000,
            size: 4096,
            reservation: 1,
            bda: false,
        };
        let mut space = AddressSpace::new(4);
        let bo = space.insert(m).unwrap();
        let root = Address::new(bo, 0, 64);
        let last = Address::new(bo, 4092, 4);
        let mut chain = Chain::new(root);
        chain.reference(root, last, 0xffff_fffc);
        chain.indirect(last, root);
        assert_eq!(space.check(&chain).unwrap().handles(), [u32::MAX]);
        // Private slots, unlike hardware handles and byte offsets, must
        // be dense. Neither a duplicate nor a hole may cause a false hit.
        for (slot, error) in [
            (0, Error::UnreachableAddress),
            (2, Error::InvalidRange),
            (usize::MAX, Error::InvalidRange),
        ] {
            chain.edges.source(last).index = slot;
            assert_eq!(space.check(&chain).unwrap_err(), error);
        }
    }
}
