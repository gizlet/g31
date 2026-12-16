//! Per-context indexed UBO bindings. The shader linker owns block
//! indices; buffer offsets and name lifetimes are resolved at draw time.
use super::*;
pub(in crate::gl::vertex) const TARGET: u32 = 0x8a11;
pub(super) const BINDING: u32 = 0x8a28;
const START: u32 = 0x8a29;
const SIZE: u32 = 0x8a2a;
const ALIGNMENT: isize = 16;
const BLOCK_SIZE: usize = 16384;
pub(in crate::gl) fn points(client: Client) -> u32 {
    match client {
        Client::Es => 72,
        Client::Desktop => 36,
    }
}

#[derive(Default)]
pub(in crate::gl::vertex) struct Bindings {
    pub(in crate::gl::vertex) generic: Option<Store>,
    slots: Vec<Option<Indexed>>,
}
impl Bindings {
    pub(in crate::gl::vertex) fn forget(&mut self, store: &Store) {
        if self.generic.as_ref().is_some_and(|s| Arc::ptr_eq(s, store)) {
            self.generic = None;
        }
        for slot in self.slots.iter_mut() {
            if slot.as_ref().is_some_and(|s| Arc::ptr_eq(&s.store, store)) {
                *slot = None;
            }
        }
    }
    pub(super) fn indexed(&self, client: Client, key: u32, index: u32) -> Result<i64> {
        if index >= points(client) {
            return Err(INVALID_VALUE);
        }
        let binding = self.slots.get(index as usize).and_then(Option::as_ref);
        if key == BINDING {
            return Ok(binding.map_or(0, |v| i64::from(lock(&v.store).name)));
        }
        if !matches!(key, START | SIZE) {
            return Err(INVALID_ENUM);
        }
        let Some(binding) = binding else {
            return Ok(if client == Client::Desktop { -1 } else { 0 });
        };
        Ok(binding.span.as_ref().map_or(0, |r| {
            if key == START {
                r.start as i64
            } else {
                r.len() as i64
            }
        }))
    }
}
pub(in crate::gl::vertex) fn integer(c: &Binding, key: u32) -> Result<i32> {
    match key {
        BINDING => Ok(number(&c.inputs.uniform.generic)),
        0x8a2f => Ok(points(c.client) as i32),
        0x8a30 => Ok(BLOCK_SIZE as i32),
        0x8a34 => Ok(ALIGNMENT as i32),
        _ => Err(INVALID_ENUM),
    }
}
pub(super) fn bind(
    c: &mut Binding,
    index: u32,
    name: u32,
    range: Option<(isize, isize)>,
) -> Result<()> {
    if index >= points(c.client) {
        return Err(INVALID_VALUE);
    }
    let span = match range {
        Some((at, n)) if name != 0 => {
            if at < 0 || n <= 0 || at % ALIGNMENT != 0 {
                return Err(INVALID_VALUE);
            }
            Some(at as usize..at.checked_add(n).ok_or(INVALID_VALUE)? as usize)
        }
        _ => None,
    };
    let idx = index as usize;
    let bindings = &mut c.inputs.uniform;
    if name != 0 && idx >= bindings.slots.len() {
        bindings
            .slots
            .try_reserve_exact(idx + 1 - bindings.slots.len())
            .map_err(|_| OUT_OF_MEMORY)?;
    }
    let buffer = if let (Client::Desktop, Some(r)) = (c.client, &span) {
        // GL 3.3 §2.9.1 checks the current extent. A failed bind must
        // not materialize a generated name or a compatibility object.
        let store = {
            let group = lock(&c.objects);
            match group.buffers.buffers.get(&name) {
                Some(Some(store)) => store.clone(),
                None if !c.compatibility => return Err(INVALID_OPERATION),
                _ => return Err(INVALID_VALUE),
            }
        };
        if r.end > lock(&store).data.len() {
            return Err(INVALID_VALUE);
        }
        Some(store)
    } else {
        lock(&c.objects)
            .buffers
            .bind(name, c.client == Client::Es || c.compatibility)?
    };
    if buffer.is_some() && idx >= bindings.slots.len() {
        bindings.slots.resize_with(idx + 1, || None);
    }
    bindings.generic = buffer.clone();
    if let Some(slot) = bindings.slots.get_mut(idx) {
        *slot = buffer.map(|store| Indexed { store, span })
    }
    Ok(())
}
mod fetch;
#[cfg(test)]
use fetch::uniform_words;
pub(in crate::gl) use fetch::{UniformRead, gather_uniforms};
#[cfg(test)]
mod tests;
