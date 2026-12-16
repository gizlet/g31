//! The job's push block supplies the only statically provable roots.
//! No host code follows the pointers stored by a preceding GPU job.
use super::*;
use g31_abi::{
    ADDRESS_DIRECT as DIRECT, ADDRESS_INDIRECT as INDIRECT, ADDRESS_PUBLISH as PUBLISH, AddressInfo,
};

pub(in crate::device) struct Kernel {
    space: Arc<Space>,
    pub(in crate::device) layout: Arc<pipeline::PipelineLayout>,
    program: Arc<cache::Executable>,
    info: AddressInfo,
}
#[derive(Clone)]
struct Root {
    memory: Weak<Allocation>,
    address: u64,
    len: u64,
}
impl Registry {
    fn covering(
        &self,
        va: u64,
        len: u64,
        owner: Option<&Weak<Allocation>>,
    ) -> Option<(Arc<Backing>, u64)> {
        let index = self.allocations.partition_point(|r| r.end <= va);
        let region = self.allocations.get(index)?;
        if va < region.va
            || len > region.end - va
            || owner.is_some_and(|m| !m.ptr_eq(&region.memory))
        {
            return None;
        }
        region
            .bindings
            .iter()
            .filter_map(|(weak, size)| {
                let b = weak.upgrade()?;
                let relative = va.checked_sub(b.memory.address + b.offset)?;
                let available = size.checked_sub(relative)?;
                (b.memory.live() && available >= len).then_some((b, available))
            })
            .max_by_key(|(_, available)| *available)
    }
}
pub(crate) struct Recorded {
    kernel: Arc<Kernel>,
    push: [u8; 24],
    groups: u32,
    roots: Vec<Root>,
    counts: Option<(Weak<Backing>, u64)>,
}

pub(crate) struct Snapshot {
    space: Arc<Space>,
    pinned: Vec<Arc<Allocation>>,
}
pub(crate) struct Invocation {
    kernel: Arc<Kernel>,
    push: [u8; 24],
    groups: u32,
    counts: Option<(Arc<Allocation>, u64)>,
    roots: Vec<(Arc<Allocation>, u64)>,
    admission: Option<Arc<Snapshot>>,
    // Keep any later allocations until the specific submission retires.
    late: Vec<Arc<Allocation>>,
}

impl Kernel {
    pub(in crate::device) fn new(
        space: &Arc<Space>,
        program: Arc<cache::Executable>,
        info: AddressInfo,
        layout: Arc<pipeline::PipelineLayout>,
    ) -> Result<Arc<Self>> {
        let bytes = match info.operation {
            DIRECT => 24,
            PUBLISH if info.local_x == 1 => 24,
            INDIRECT => 16,
            _ => return Err(INVALID),
        };
        if info.push_bytes != bytes
            || !layout.covers_prefix(bytes as usize)
            || !(1..=64).contains(&info.local_x)
        {
            return Err(INVALID);
        }
        Ok(Arc::new(Self {
            space: space.clone(),
            layout,
            program,
            info,
        }))
    }
    fn bytes(&self, groups: u32) -> Result<u64> {
        if !(1..=65535).contains(&groups) || self.info.operation == PUBLISH && groups != 1 {
            return Err(INVALID);
        }
        Ok(4 * u64::from(self.info.local_x) * u64::from(groups))
    }
    fn spans(&self, push: &[u8; 24], groups: u32) -> Result<([u64; 3], [u64; 3])> {
        let at = |i: usize| u64::from_le_bytes(push[i..i + 8].try_into().unwrap());
        let len = self.bytes(groups)?;
        let va = [at(0), at(8), at(16)];
        let spans = match self.info.operation {
            DIRECT => {
                if va[0] != va[1] && va[0].abs_diff(va[1]) < len {
                    return Err(INVALID);
                }
                [len, len, 0]
            }
            PUBLISH => [16, 4, 4],
            INDIRECT => [16, 0, 0],
            _ => return Err(INVALID),
        };
        for (i, (&a, n)) in va.iter().zip(spans).enumerate() {
            if n == 0 {
                continue;
            }
            let alignment = if i == 0 && self.info.operation != DIRECT {
                8
            } else {
                4
            };
            if a == 0
                || !a.is_multiple_of(alignment)
                || a.checked_add(n).is_none_or(|end| end > LAST)
            {
                return Err(INVALID);
            }
        }
        Ok((va, spans))
    }
    pub(in crate::device) fn push_mask(&self) -> u64 {
        (1u64 << (self.info.push_bytes / 4)) - 1
    }
    pub(in crate::device) fn record(
        self: &Arc<Self>,
        groups: u32,
        counts: Option<(Weak<Backing>, u64)>,
        values: &[u8],
        written: u64,
        maintenance: bool,
    ) -> Result<Recorded> {
        let n = self.info.push_bytes as usize;
        let needed = self.push_mask();
        // Even when numeric push values may be undefined, the entire
        // address root must be available before a native job can use it.
        let mask = match self.info.operation {
            PUBLISH => 0x3f,
            DIRECT => 0xf,
            _ => 3,
        };
        let required = if maintenance { mask } else { needed };
        if written & required != required {
            return Err(INVALID);
        }
        let mut push = [0; 24];
        push[..n].copy_from_slice(&values[..n]);
        // vkCmdDispatchIndirect may be a no-op. Its actual geometry and
        // any overlap of indexed accesses are checked after producer retirement.
        let (addresses, spans) = if counts.is_some() {
            let mut a = [0; 3];
            for (slot, word) in a.iter_mut().zip(push.as_chunks::<8>().0) {
                *slot = u64::from_le_bytes(*word);
            }
            let sizes = match self.info.operation {
                DIRECT => [4, 4, 0],
                PUBLISH => [16, 4, 4],
                _ => [16, 0, 0],
            };
            (a, sizes)
        } else {
            self.spans(&push, groups)?
        };
        let mut roots = Vec::new();
        roots.try_reserve_exact(3).map_err(|_| OOM)?;
        let entries = self.space.entries.lock().unwrap();
        for (va, len) in addresses.into_iter().zip(spans) {
            if len == 0 {
                break;
            }
            // Record the allocation generation, never an arbitrary alias.
            // A different buffer over the same bytes may outlive that alias.
            let Some((b, _)) = entries.covering(va, len, None) else {
                if counts.is_none() {
                    return Err(INVALID);
                }
                roots.clear();
                break;
            };
            roots.push(Root {
                memory: Arc::downgrade(&b.memory),
                address: va,
                len,
            });
        }
        Ok(Recorded {
            kernel: self.clone(),
            push,
            groups,
            roots,
            counts,
        })
    }
}

impl Recorded {
    pub(crate) fn live(&self) -> bool {
        // An indirect zero grid has no address reads. Invalid roots are
        // reduced to an empty admissible domain at admission, never rebound.
        if let Some((args, _)) = &self.counts {
            return args.upgrade().is_some_and(|b| b.memory.live());
        }
        let entries = self.kernel.space.entries.lock().unwrap();
        self.roots.iter().all(|r| {
            entries
                .covering(r.address, r.len, Some(&r.memory))
                .is_some()
        })
    }
    pub(crate) fn resolve(
        &self,
        snapshot: &mut Option<Arc<Snapshot>>,
    ) -> std::result::Result<Invocation, Error> {
        let space = &self.kernel.space;
        let mut roots = Vec::new();
        roots
            .try_reserve_exact(self.roots.len())
            .map_err(|_| Error::OutOfMemory)?;
        let pin = |b: &Weak<Backing>| {
            b.upgrade()
                .filter(|b| b.memory.live())
                .ok_or(Error::StaleObject)
        };
        let entries = space.entries.lock().unwrap();
        for r in &self.roots {
            let Some((b, n)) = entries.covering(r.address, r.len, Some(&r.memory)) else {
                if self.counts.is_none() {
                    return Err(Error::StaleObject);
                }
                roots.clear();
                break;
            };
            roots.push((b.memory.clone(), n));
        }
        let counts = match &self.counts {
            Some((b, o)) => Some((pin(b)?.memory.clone(), *o)),
            None => None,
        };
        let admission = if self.kernel.info.operation == INDIRECT {
            if snapshot.is_none() {
                let mut pinned = Vec::new();
                pinned
                    .try_reserve_exact(entries.allocations.len())
                    .map_err(|_| Error::OutOfMemory)?;
                pinned.extend(
                    entries
                        .allocations
                        .iter()
                        .filter_map(|r| r.memory.upgrade())
                        .filter(|m| m.live()),
                );
                *snapshot = Some(Arc::new(Snapshot {
                    space: space.clone(),
                    pinned,
                }));
            }
            let admission = snapshot.as_ref().unwrap().clone();
            if !Arc::ptr_eq(space, &admission.space) {
                return Err(Error::ForeignFile);
            }
            Some(admission)
        } else {
            None
        };
        Ok(Invocation {
            kernel: self.kernel.clone(),
            push: self.push,
            groups: self.groups,
            roots,
            counts,
            admission,
            late: Vec::new(),
        })
    }
}

impl Invocation {
    pub(crate) fn belongs_to(&self, render: &Arc<Render>) -> bool {
        Arc::ptr_eq(&self.kernel.space.render, render)
            && self
                .counts
                .as_ref()
                .is_none_or(|(c, _)| c.render.as_ref().is_some_and(|r| Arc::ptr_eq(r, render)))
    }
    // Bound a possible dispatch by the actual bound buffer ranges. An
    // empty valid address domain still permits a GPU-validated no-op.
    fn limit(&self) -> u32 {
        let Ok((va, spans)) = self.kernel.spans(&self.push, 1) else {
            return 0;
        };
        if self.roots.len() != spans.iter().filter(|n| **n != 0).count()
            || self
                .roots
                .iter()
                .zip(spans)
                .any(|((_, bytes), need)| *bytes < need)
        {
            return 0;
        }
        match self.kernel.info.operation {
            PUBLISH => 1,
            DIRECT => {
                let mut bytes = self.roots[0].1.min(self.roots[1].1);
                if va[0] != va[1] {
                    bytes = bytes.min(va[0].abs_diff(va[1]));
                }
                (bytes / (4 * u64::from(self.kernel.info.local_x))).min(65535) as u32
            }
            INDIRECT => 65535,
            _ => 0,
        }
    }
    pub(crate) fn start(
        &mut self,
    ) -> std::result::Result<Option<(&'static g31_abi::Api, Token)>, Error> {
        let space = &self.kernel.space;
        let groups = if self.counts.is_some() {
            self.limit()
        } else {
            self.groups
        };
        if groups == 0 && self.counts.is_some() {
            return self.submit(0, &[]);
        }
        let (_, span) = self
            .kernel
            .spans(&self.push, groups)
            .map_err(|_| Error::InvalidRange)?;
        if self.roots.len() != span.iter().filter(|n| **n != 0).count()
            || self
                .roots
                .iter()
                .zip(span)
                .any(|((_, available), n)| *available < n)
        {
            return Err(Error::InvalidRange);
        }
        // The verified direct and publication programs have no dynamic
        // pointer dereference. The complete list is their distinct roots.
        let Some(admission) = &self.admission else {
            let mut fixed = [ptr::null_mut(); 3];
            let mut n = 0;
            for (m, _) in &self.roots {
                if !fixed[..n].contains(&m.bo) {
                    fixed[n] = m.bo;
                    n += 1;
                }
            }
            return self.submit(groups, &fixed[..n]);
        };
        let entries = space.entries.lock().unwrap();
        // After timeline waits, the device can have acquired new address
        // allocations. Keep the catalogue locked through kernel acceptance.
        let mut list = Vec::new();
        list.try_reserve_exact(entries.allocations.len())
            .map_err(|_| Error::OutOfMemory)?;
        // Admission pins a sorted subset of this same registry. Pinned
        // entries cannot disappear or be replaced. A single merge walk
        // checks those identities and needs extra references only for
        // allocations introduced while this command was waiting.
        let mut pending = admission.pinned.iter().peekable();
        for region in &entries.allocations {
            if let Some(m) = pending.peek()
                && Arc::as_ptr(m) == region.memory.as_ptr()
            {
                list.push(m.bo);
                pending.next();
                continue;
            }
            if let Some(m) = region.memory.upgrade().filter(|m| m.live()) {
                self.late.try_reserve(1).map_err(|_| Error::OutOfMemory)?;
                list.push(m.bo);
                self.late.push(m);
            }
        }
        if pending.next().is_some() {
            return Err(Error::StaleObject);
        }
        // Residency includes every pinned address allocation, while a
        // shader can only legally access bytes in a live buffer binding.
        let largest = entries
            .allocations
            .iter()
            .flat_map(|region| &region.bindings)
            .filter_map(|(weak, size)| weak.upgrade().filter(|b| b.memory.live()).map(|_| *size))
            .max()
            .unwrap_or(0);
        // A GPU-resident pointer table can name any live BDA allocation.
        // This is a conservative upper bound. The shader still requires
        // each actual pointer to designate a sufficiently large range.
        let capacity = (largest / (4 * u64::from(self.kernel.info.local_x))).min(65535) as u32;
        if self.counts.is_some() {
            return self.submit(capacity, &list);
        }
        if capacity < groups {
            return Err(Error::InvalidRange);
        }
        self.submit(groups, &list)
    }
    fn submit(
        &self,
        groups: u32,
        list: &[Token],
    ) -> std::result::Result<Option<(&'static g31_abi::Api, Token)>, Error> {
        let space = &self.kernel.space;
        let render = &space.render;
        if (list.is_empty() && (self.counts.is_none() || groups != 0))
            || list.len() > LIMIT as usize
        {
            return Err(Error::InvalidRange);
        }
        // SAFETY: the program, push bytes and all listed handles are pinned.
        // The core acquires independent job references before returning.
        let fence = unsafe {
            if let Some((arg, offset)) = &self.counts {
                let ops = render.api.compute_indirect().ok_or(Error::DeviceLost)?;
                let command = g31_abi::IndirectDispatch {
                    arguments: arg.bo,
                    offset: *offset,
                    robust: 0,
                    reserved: 0,
                };
                (ops.address)(
                    render.device,
                    self.kernel.program.raw,
                    self.push.as_ptr(),
                    self.kernel.info.push_bytes as usize,
                    groups,
                    list.as_ptr(),
                    list.len(),
                    &command,
                )
            } else {
                (space.ops.submit_address)(
                    render.device,
                    self.kernel.program.raw,
                    self.push.as_ptr(),
                    self.kernel.info.push_bytes as usize,
                    groups,
                    list.as_ptr(),
                    list.len(),
                )
            }
        };
        if fence.is_null() {
            Err(Error::DeviceLost)
        } else {
            Ok(Some((render.api, fence)))
        }
    }
}
