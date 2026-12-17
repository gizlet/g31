//! Direct index for descriptor runs. A slot is only a hint. It names
//! exactly one full Address, never all descriptors in a cache line.
use super::{Address, BTreeMap, Edge, Error, Source};

#[derive(Debug, Default)]
pub(super) struct Sources {
    pub(super) links: Vec<Edge>,
    sparse: BTreeMap<Address, Source>,
    region: Option<Box<Region>>,
}

#[derive(Debug)]
struct Region {
    span: Address,
    slots: Vec<u32>,
    nodes: Vec<(Address, Source)>,
}

impl Region {
    fn slot(&self, addr: &Address) -> Option<usize> {
        if addr.bo != self.span.bo {
            return None;
        }
        let relative = addr.offset.checked_sub(self.span.offset)?;
        (relative < self.span.bytes).then_some((relative / 64) as usize)
    }
}

impl Sources {
    pub(super) fn with_region(span: Address, count: usize) -> Result<Self, Error> {
        // One source per 64-byte slot at most. The one-based node
        // indices fit in u32 for the entire 32-bit G31 address space.
        if span.bytes > 1 << 32 {
            return Err(Error::InvalidRange);
        }
        let n = span.bytes.div_ceil(64) as usize;
        let mut slots = Vec::new();
        slots.try_reserve_exact(n).map_err(|_| Error::OutOfMemory)?;
        slots.resize(n, 0);
        let mut nodes = Vec::new();
        nodes
            .try_reserve_exact(count.min(n))
            .map_err(|_| Error::OutOfMemory)?;
        Ok(Self {
            links: Vec::new(),
            sparse: BTreeMap::new(),
            region: Some(Box::new(Region { span, slots, nodes })),
        })
    }

    pub(super) fn len(&self) -> usize {
        self.sparse.len() + self.region.as_ref().map_or(0, |r| r.nodes.len())
    }

    pub(super) fn for_each_ordered<'a>(
        &'a self,
        mut visit: impl FnMut(&'a Address, &'a Source) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let Some(region) = &self.region else {
            return self
                .sparse
                .iter()
                .try_for_each(|(addr, node)| visit(addr, node));
        };
        let mut ordered = Vec::new();
        ordered
            .try_reserve_exact(self.len())
            .map_err(|_| Error::OutOfMemory)?;
        ordered.extend(self.sparse.iter());
        ordered.extend(region.nodes.iter().map(|(addr, node)| (addr, node)));
        ordered.sort_unstable_by_key(|&(addr, _)| addr);
        ordered
            .into_iter()
            .try_for_each(|(addr, node)| visit(addr, node))
    }

    pub(super) fn get(&self, addr: &Address) -> Option<&Source> {
        if let Some(r) = &self.region
            && let Some(slot) = r.slot(addr)
        {
            let index = r.slots[slot].checked_sub(1)?;
            let (key, node) = &r.nodes[index as usize];
            if key == addr {
                return Some(node);
            }
        }
        self.sparse.get(addr)
    }

    pub(super) fn source(&mut self, addr: Address) -> &mut Source {
        let fresh = Source {
            index: self.len(),
            head: None,
            tail: None,
        };
        if let Some(r) = &mut self.region
            && let Some(slot) = r.slot(&addr)
        {
            let id = &mut r.slots[slot];
            if *id == 0 {
                r.nodes.push((addr, fresh));
                *id = r.nodes.len() as u32;
                return &mut r.nodes[*id as usize - 1].1;
            }
            let (key, node) = &mut r.nodes[*id as usize - 1];
            if *key == addr {
                return node;
            }
        }
        // Collisions, including equal starts with different byte lengths,
        // are ordinary exact keys. No shadowing or address aliasing.
        self.sparse.entry(addr).or_insert(fresh)
    }
}
