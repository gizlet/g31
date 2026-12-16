//! Enabled by the explicit xtask feature only. Count a separate replay
//! on this thread; do not attribute harness allocations to the driver.
use super::*;
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};

#[global_allocator]
static ALLOC: Counting = Counting;
struct Counting;
thread_local! {
    static COUNTER:Cell<Option<[u64;2]>>=const { Cell::new(None) };
}

fn note(ptr: *mut u8, bytes: usize) -> *mut u8 {
    if !ptr.is_null() {
        let _ = COUNTER.try_with(|cell| {
            if let Some([n, size]) = cell.get() {
                cell.set(Some([
                    n.saturating_add(1),
                    size.saturating_add(bytes as u64),
                ]));
            }
        });
    }
    ptr
}

// SAFETY: delegate every operation with its original pointer, size and
// alignment. Accounting uses constant-initialized TLS and never allocates.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller satisfies GlobalAlloc::alloc.
        note(unsafe { System.alloc(layout) }, layout.size())
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller satisfies GlobalAlloc::alloc_zeroed.
        note(unsafe { System.alloc_zeroed(layout) }, layout.size())
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, bytes: usize) -> *mut u8 {
        // SAFETY: the original allocation came from System.
        note(unsafe { System.realloc(ptr, layout, bytes) }, bytes)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the original allocation came from System.
        unsafe { System.dealloc(ptr, layout) }
    }
}
pub(super) fn measure(scene: &Scene, frames: usize) -> Result<Value> {
    let mut samples = Vec::with_capacity(PHASES.len() + 1);
    COUNTER.set(Some([0, 0]));
    let result = scene.batch(frames, || {
        samples.push(COUNTER.get().context("allocation counter disabled")?);
        Ok(())
    });
    COUNTER.set(None);
    result?;
    ensure!(
        samples.len() == PHASES.len() + 1,
        "incomplete allocation samples"
    );
    let diff = |a: [u64; 2], b: [u64; 2]| {
        let count = b[0] - a[0];
        json!({"successes":count,"requested_bytes":b[1]-a[1],"per_1000_draws":count as f64*1000./(scene.draws*frames) as f64})
    };
    let mut phases = serde_json::Map::new();
    for (name, pair) in PHASES.iter().zip(samples.windows(2)) {
        phases.insert((*name).to_owned(), diff(pair[0], pair[1]));
    }
    Ok(json!({
        "scope":"separate replay of one batch, successful Rust alloc, alloc_zeroed and realloc calls on this thread",
        "stages":phases,"total":diff(samples[0],samples[PHASES.len()]),
    }))
}
