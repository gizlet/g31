//! Primitive counters are per context, outside the transform feedback object.
//! Counts advance only on application primitive assembly. Driver clears,
//! restores, blits and other internal draws never go through this API.
use super::*;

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
    active: [u32; 2],
}
#[derive(Clone, Copy)]
struct Query {
    index: usize,
    count: u32,
    until: u64,
}

impl Queries {
    pub fn needs_generated(&self) -> bool {
        self.active[0] != 0
    }
    pub fn record(&mut self, generated: usize, written: usize) {
        debug_assert!(generated >= written);
        for (id, amount) in self.active.into_iter().zip([generated, written]) {
            if let Some(Some(query)) = self.objects.get_mut(&id) {
                query.count = query
                    .count
                    .saturating_add(u32::try_from(amount).unwrap_or(u32::MAX))
            }
        }
    }
    fn start(&mut self, index: usize, id: u32) -> Result<()> {
        if self.active[index] != 0 || self.active.contains(&id) {
            return Err(INVALID_OPERATION);
        }
        let object = self.objects.get_mut(&id).ok_or(INVALID_OPERATION)?;
        if object.is_some_and(|q| q.index != index) {
            return Err(INVALID_OPERATION);
        }
        *object = Some(Query {
            index,
            count: 0,
            until: 0,
        });
        self.active[index] = id;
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
            c.inputs.queries.objects.remove(&id);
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
        let index = target(mode)?;
        match id {
            Some(id) => self.queries.start(index, id),
            None => self.queries.stop(index, self.storage.feedback_sequence()),
        }
    }
}
fn issue(mode: u32, id: Option<u32>) {
    command(|c| {
        if c.compatibility {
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
        let index = target(mode)?;
        let value = match key {
            BITS if c.client == Client::Desktop => 32,
            CURRENT => c.inputs.queries.active[index] as i32,
            _ => return Err(INVALID_ENUM),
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
    fn convert(n: u32) -> Self;
}
impl Scalar for u32 {
    const DESKTOP: bool = false;
    const LONG: bool = false;
    fn convert(n: u32) -> Self {
        n
    }
}
impl Scalar for i32 {
    const DESKTOP: bool = true;
    const LONG: bool = false;
    fn convert(n: u32) -> Self {
        n.min(i32::MAX as u32) as i32
    }
}
impl Scalar for u64 {
    const DESKTOP: bool = true;
    const LONG: bool = true;
    fn convert(n: u32) -> Self {
        n.into()
    }
}
impl Scalar for i64 {
    const DESKTOP: bool = true;
    const LONG: bool = true;
    fn convert(n: u32) -> Self {
        n.into()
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
        let ready = c.inputs.storage.query_ready(query.until, key == RESULT)?;
        let n = if key == RESULT {
            query.count
        } else {
            u32::from(ready)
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
            (u32::MAX, 0)
        );
        assert_eq!(
            (q.completed(2).unwrap().count, q.completed(2).unwrap().until),
            (2, 7)
        );
        assert_eq!(q.start(0, 2), Err(INVALID_OPERATION));
        assert_eq!(i32::convert(u32::MAX), i32::MAX);
        q.start(1, 2).unwrap();
        q.stop(1, 8).unwrap();
        assert_eq!(q.completed(2).unwrap().count, 0);
    }
}
