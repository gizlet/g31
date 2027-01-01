//! Primitive counters are per context, outside the transform feedback object.
//! Counts advance only on application primitive assembly. Driver clears,
//! restores, blits and other internal draws never go through this API.
use super::*;
mod clock;
mod occlusion;
pub(in crate::gl) use clock::{TIMESTAMP, server_time};
pub(in crate::gl) use occlusion::{Occlusion, occlusion_pending};

const GENERATED: u32 = 0x8c87;
const WRITTEN: u32 = 0x8c88;
const BITS: u32 = 0x8864;
const CURRENT: u32 = 0x8865;
const RESULT: u32 = 0x8866;
const AVAILABLE: u32 = 0x8867;

fn target(value: u32) -> Result<usize> {
    match value {
        GENERATED => Ok(0),
        WRITTEN => Ok(1),
        _ => Err(INVALID_ENUM),
    }
}
#[derive(Default)]
pub(super) struct Queries {
    objects: HashMap<u32, Option<Query>>,
    last: u32,
    active: [u32; 4],
    visibility: occlusion::Visibility,
    timers: clock::Timers,
}
#[derive(Clone, Copy)]
struct Query {
    mode: u32,
    index: usize,
    count: u64,
    until: u64,
}

impl Queries {
    /// Whether nothing has to count primitives. Passes count samples by
    /// themselves.
    pub(super) fn only_samples(&self) -> bool {
        self.active[..occlusion::SLOT] == [0; occlusion::SLOT]
    }
    pub(super) fn can_detach(&self) -> bool {
        self.active == [0; 4] && self.occlusion().is_none()
    }
    pub fn needs_generated(&self) -> bool {
        self.active[0] != 0
    }
    pub fn record(&mut self, generated: usize, written: usize) {
        debug_assert!(generated >= written);
        for (id, amount) in self.active.into_iter().zip([generated, written]) {
            if let Some(Some(query)) = self.objects.get_mut(&id) {
                query.count = query
                    .count
                    .saturating_add(amount as u64)
                    .min(u64::from(u32::MAX));
            }
        }
    }
    fn validate(&self, index: usize, id: u32) -> Result<()> {
        if id == 0 || self.active.get(index).is_some_and(|&v| v != 0) || self.active.contains(&id) {
            return Err(INVALID_OPERATION);
        }
        let object = self.objects.get(&id).ok_or(INVALID_OPERATION)?;
        if object.is_some_and(|q| q.index != index) {
            return Err(INVALID_OPERATION);
        }
        Ok(())
    }
    fn start(&mut self, index: usize, id: u32) -> Result<()> {
        self.validate(index, id)?;
        let object = self.objects.get_mut(&id).ok_or(INVALID_OPERATION)?;
        *object = Some(Query {
            mode: 0,
            index,
            count: 0,
            until: 0,
        });
        if let Some(active) = self.active.get_mut(index) {
            *active = id;
        }
        Ok(())
    }
    fn stop(&mut self, index: usize, through: u64) -> Result<()> {
        let id = std::mem::take(&mut self.active[index]);
        if id == 0 {
            return Err(INVALID_OPERATION);
        }
        // Deleted active objects are retained logically until EndQuery.
        // The allocator never recycles their names while they are active.
        if let Some(Some(query)) = self.objects.get_mut(&id) {
            query.until = if index == 1 { through } else { 0 }
        }
        Ok(())
    }
    fn completed(&self, id: u32) -> Result<Query> {
        if self.active.contains(&id) {
            return Err(INVALID_OPERATION);
        }
        self.objects
            .get(&id)
            .copied()
            .flatten()
            .ok_or(INVALID_OPERATION)
    }
}

unsafe extern "C" fn generate(n: i32, out: *mut u32) {
    command(|c| {
        let q = &mut c.inputs.queries;
        // SAFETY: same output span as GenQueries.
        unsafe { generate_local(&mut q.objects, &mut q.last, n, out) }
    })
}
unsafe extern "C" fn delete(n: i32, ids: *const u32) {
    command(|c| {
        if n < 0 || n > 0 && ids.is_null() {
            return Err(INVALID_VALUE);
        }
        for i in 0..n as usize {
            // SAFETY: each input is one of the n requested query names.
            let id = unsafe { ids.add(i).read_unaligned() };
            c.inputs.queries.forget_occlusion(id);
            c.inputs.queries.objects.remove(&id);
            c.inputs.queries.timers.forget(id);
        }
        Ok(())
    })
}
extern "C" fn exists(id: u32) -> u8 {
    command(|c| {
        Ok(c.inputs
            .queries
            .objects
            .get(&id)
            .is_some_and(Option::is_some)
            .into())
    })
}
impl Inputs {
    pub(in crate::gl) fn query(&mut self, mode: u32, id: Option<u32>) -> Result<()> {
        if occlusion::target(mode) {
            return self.queries.visibility(mode, id);
        }
        let index = target(mode)?;
        match id {
            Some(id) => self.queries.start(index, id),
            None => self.queries.stop(index, self.storage.feedback_sequence()),
        }
    }
}
fn issue(mode: u32, id: Option<u32>) {
    if occlusion::target(mode) {
        // The next draw is like the last one but for its counter.
        return vertices(|c| {
            occlusion::check(c, mode)?;
            if c.compatibility {
                c.repeat.forget();
                super::super::legacy::query(c, mode, id)
            } else {
                c.inputs.query(mode, id)
            }
        });
    }
    command(|c| {
        if mode == clock::TIME_ELAPSED {
            clock::elapsed(c, id)
        } else if c.compatibility {
            super::super::legacy::query(c, mode, id)
        } else {
            c.inputs.query(mode, id)
        }
    })
}
extern "C" fn begin(mode: u32, id: u32) {
    issue(mode, Some(id))
}
extern "C" fn end(mode: u32) {
    issue(mode, None)
}
unsafe extern "C" fn query(mode: u32, key: u32, out: *mut i32) {
    command(|c| {
        let value = if matches!(mode, TIMESTAMP | clock::TIME_ELAPSED) {
            clock::state(c, mode, key)?
        } else if occlusion::target(mode) {
            occlusion::state(c, mode, key)?
        } else {
            let index = target(mode)?;
            match key {
                BITS if c.client == Client::Desktop => 32,
                CURRENT => c.inputs.queries.active[index] as i32,
                _ => return Err(INVALID_ENUM),
            }
        };
        if out.is_null() {
            return Err(INVALID_VALUE);
        }
        // SAFETY: GetQueryiv writes a single GLint.
        unsafe { out.write_unaligned(value) }
        Ok(())
    })
}
trait Scalar: Copy {
    const DESKTOP: bool;
    const LONG: bool;
    fn convert(n: u64) -> Self;
}
impl Scalar for u32 {
    const DESKTOP: bool = false;
    const LONG: bool = false;
    fn convert(n: u64) -> Self {
        n.min(u64::from(u32::MAX)) as u32
    }
}
impl Scalar for i32 {
    const DESKTOP: bool = true;
    const LONG: bool = false;
    fn convert(n: u64) -> Self {
        n.min(i32::MAX as u64) as i32
    }
}
impl Scalar for u64 {
    const DESKTOP: bool = true;
    const LONG: bool = true;
    fn convert(n: u64) -> Self {
        n
    }
}
impl Scalar for i64 {
    const DESKTOP: bool = true;
    const LONG: bool = true;
    fn convert(n: u64) -> Self {
        n.min(i64::MAX as u64) as i64
    }
}
unsafe extern "C" fn result<T: Scalar>(id: u32, key: u32, out: *mut T) {
    command(|c| {
        if T::DESKTOP && c.client != Client::Desktop || T::LONG && c.compatibility {
            return Err(INVALID_OPERATION);
        }
        if out.is_null() {
            return Err(INVALID_VALUE);
        }
        if !matches!(key, RESULT | AVAILABLE) {
            return Err(INVALID_ENUM);
        }
        let query = c.inputs.queries.completed(id)?;
        let ready = if query.index == occlusion::SLOT {
            if lost(c) {
                return Err(0x0507);
            }
            c.inputs
                .queries
                .occlusion_ready(id, query.mode, key == RESULT)?
        } else if query.index >= clock::ELAPSED {
            clock::ready(c, id, key == RESULT)?
        } else {
            c.inputs.storage.query_ready(query.until, key == RESULT)?
        };
        let n = if key == RESULT {
            c.inputs.queries.completed(id)?.count
        } else {
            u64::from(ready)
        };
        // SAFETY: callers supply one integer of the entry point's width.
        unsafe { out.write_unaligned(T::convert(n)) }
        Ok(())
    })
}
pub(super) fn lookup(name: &[u8]) -> *const c_void {
    match name {
        b"glGenQueries" => generate as _,
        b"glIsQuery" => exists as _,
        b"glDeleteQueries" => delete as _,
        b"glBeginQuery" => begin as _,
        b"glEndQuery" => end as _,
        b"glQueryCounter" => clock::counter as _,
        b"glGetQueryiv" => query as _,
        b"glGetQueryObjectiv" => result::<i32> as _,
        b"glGetQueryObjectuiv" => result::<u32> as _,
        b"glGetQueryObjecti64v" => result::<i64> as _,
        b"glGetQueryObjectui64v" => result::<u64> as _,
        _ => null(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn saturated_counts_keep_distinct_targets_and_a_single_submission_cutoff() {
        let mut q = Queries::default();
        q.objects.insert(1, None);
        q.objects.insert(2, None);
        q.start(0, 1).unwrap();
        q.start(1, 2).unwrap();
        q.record(u32::MAX as usize, 2);
        q.record(9, 0);
        q.stop(0, 4).unwrap();
        q.stop(1, 7).unwrap();
        assert_eq!(
            (q.completed(1).unwrap().count, q.completed(1).unwrap().until),
            (u64::from(u32::MAX), 0)
        );
        assert_eq!(
            (q.completed(2).unwrap().count, q.completed(2).unwrap().until),
            (2, 7)
        );
        assert_eq!(q.start(0, 2), Err(INVALID_OPERATION));
        assert_eq!(i32::convert(u64::from(u32::MAX)), i32::MAX);
        q.start(1, 2).unwrap();
        q.stop(1, 8).unwrap();
        assert_eq!(q.completed(2).unwrap().count, 0);
    }
}
