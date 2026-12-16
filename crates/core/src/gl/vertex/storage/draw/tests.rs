//! Use real ES names, shared contexts and VAOs. The backend-free probe
//! records only source intervals. It never decodes a simulated command.
use super::*;
use crate::gl::dispatch::table;
use std::ptr::{null_mut, without_provenance};

macro_rules! entry {
    ($name:literal,$sig:ty) => {{
        let p = ((*table()).get_proc)($name.as_ptr());
        assert!(!p.is_null());
        std::mem::transmute::<*const c_void, $sig>(p)
    }};
}

mod stages;

fn inspect(at: usize, width: u32) -> Result<DrawInputs<usize>> {
    current(|c| Ok(Some(storage::inspect_draw(c, at, width)))).unwrap()
}

unsafe fn position(offset: usize, stride: i32) {
    unsafe {
        attribute(0, 2, 0x1406, 0, stride, without_provenance(offset));
        enabled(0);
    }
}

unsafe fn array() {
    unsafe {
        let mut vao = 0;
        entry!(c"glGenVertexArrays", unsafe extern "C" fn(i32, *mut u32))(1, &mut vao);
        entry!(c"glBindVertexArray", extern "C" fn(u32))(vao);
    }
}

unsafe fn store(target: u32, key: u32, size: isize) {
    bind_buffer(target, key);
    // Deliberately unusable counts. Recording must ignore these bytes.
    unsafe { data(target, size, [0xffu8; 128].as_ptr().cast(), 0x88e8) }
}

fn context(run: impl FnOnce(Handle)) {
    // SAFETY: the CPU-only context is retained until the last unbind.
    unsafe {
        let api = &*table();
        let ctx = (api.create)(0x30a0, null_mut());
        assert!(!ctx.is_null() && (api.bind)(ctx));
        run(ctx);
        assert_eq!(entry!(c"glGetError", extern "C" fn() -> u32)(), 0);
        assert!((api.unbind)(ctx));
        (api.destroy)(ctx);
    }
}

#[test]
fn draw_and_dispatch_bindings_mapping_and_barrier_domains_are_independent() {
    context(|_| unsafe {
        let query = entry!(c"glGetIntegerv", unsafe extern "C" fn(u32, *mut i32));
        let get = |key| {
            let mut value = -1;
            query(key, &mut value);
            value as u32
        };
        let map = entry!(
            c"glMapBufferRange",
            extern "C" fn(u32, isize, isize, u32) -> Handle
        );
        let unmap = entry!(c"glUnmapBuffer", extern "C" fn(u32) -> u8);
        let mut names = [0; 4];
        generate(4, names.as_mut_ptr());
        store(DRAW, names[0], 64);
        store(INDIRECT, names[1], 12);
        store(ARRAY, names[2], 96);
        assert_eq!((get(0x8f43), get(0x90ef)), (names[0], names[1]));
        position(4, 12);
        assert_eq!(inspect(0, 0).unwrap_err(), INVALID_OPERATION);
        array();
        position(4, 12);
        assert_eq!(inspect(0, 2).unwrap_err(), INVALID_OPERATION);
        store(ELEMENT, names[3], 127);
        assert_eq!(inspect(48, 0).unwrap().command.bytes, 16);
        assert_eq!(inspect(52, 0).unwrap_err(), INVALID_OPERATION);
        for width in [1, 2, 4] {
            let p = inspect(44, width).unwrap();
            assert_eq!((p.command.offset, p.command.bytes), (44, 20));
            assert_eq!((p.vertices.offset, p.vertices.bytes, p.stride), (4, 92, 12));
            let (idx, w) = p.indices.unwrap();
            assert_eq!((idx.offset, idx.bytes, w), (0, 127, width));
            assert_eq!(inspect(48, width).unwrap_err(), INVALID_OPERATION);
            assert_eq!(inspect(3, width).unwrap_err(), INVALID_VALUE);
            assert_eq!(
                inspect(usize::MAX - 3, width).unwrap_err(),
                INVALID_OPERATION
            );
        }
        assert_eq!(inspect(4, 3).unwrap_err(), INVALID_ENUM);
        enabled(1);
        assert_eq!(inspect(0, 0).unwrap_err(), INVALID_OPERATION);
        vao::enable(1, false);
        for target in [DRAW, ELEMENT, ARRAY, INDIRECT] {
            assert!(!map(target, 0, 4, 2).is_null());
            if target == INDIRECT {
                assert!(inspect(0, 2).is_ok());
            } else {
                assert_eq!(inspect(0, 2).unwrap_err(), INVALID_OPERATION);
            }
            if target == ELEMENT {
                assert!(inspect(0, 0).is_ok());
            }
            assert_eq!(unmap(target), 1);
        }
        // The general barrier accepts command, SSBO, index and vertex
        // fetches. ByRegion cannot establish indirect command visibility.
        let error = entry!(c"glGetError", extern "C" fn() -> u32);
        entry!(c"glMemoryBarrier", extern "C" fn(u32))(0x40 | 0x2000 | 1 | 2);
        assert_eq!(error(), 0);
        entry!(c"glMemoryBarrierByRegion", extern "C" fn(u32))(0x40);
        assert_eq!(error(), INVALID_VALUE);
        delete(1, names.as_ptr());
        assert_eq!((get(0x8f43), get(0x90ef)), (0, names[1]));
        assert_eq!(inspect(0, 0).unwrap_err(), INVALID_OPERATION);
    });
}

#[test]
fn another_context_deleting_reusing_or_rebinding_a_name_cannot_redirect_a_vao() {
    context(|owner| unsafe {
        let api = &*table();
        let peer = (api.create)(0x30a0, owner);
        let mut name = 0;
        generate(1, &mut name);
        store(DRAW, name, 96);
        assert!((api.bind)(peer));
        array();
        for target in [DRAW, ARRAY, ELEMENT] {
            bind_buffer(target, name);
        }
        position(8, 0);
        let original = inspect(12, 2).unwrap();
        let id = original.command.buffer;
        assert_eq!((original.vertices.buffer, original.stride), (id, 8));
        assert_eq!(original.indices.unwrap().0.buffer, id);
        assert!((api.bind)(owner));
        delete(1, &name);
        let mut fresh = 0;
        generate(1, &mut fresh);
        assert_eq!(fresh, name);
        store(DRAW, fresh, 64);
        assert!((api.bind)(peer));
        assert_eq!(inspect(12, 2).unwrap().command.buffer, id);
        bind_buffer(DRAW, fresh);
        let next = inspect(12, 2).unwrap();
        assert_ne!(next.command.buffer, id);
        assert_eq!(next.vertices.buffer, id);
        // Changing the VAO leaves the draw binding alone and removes
        // access to the preceding VAO's EBO.
        array();
        position(4, 12);
        assert_eq!(inspect(12, 0).unwrap().command.buffer, next.command.buffer);
        assert_eq!(inspect(12, 2).unwrap_err(), INVALID_OPERATION);
        assert!((api.bind)(owner));
        (api.destroy)(peer);
    });
}

#[test]
fn indexed_restart_divisors_and_unsupported_position_formats_do_not_fall_back() {
    context(|_| unsafe {
        let mut name = 0;
        generate(1, &mut name);
        array();
        store(DRAW, name, 64);
        bind_buffer(ARRAY, name);
        bind_buffer(ELEMENT, name);
        position(4, 12);
        entry!(c"glEnable", extern "C" fn(u32))(0x8d69);
        assert_eq!(inspect(0, 1).unwrap_err(), INVALID_OPERATION);
        assert!(inspect(0, 0).is_ok());
        entry!(c"glDisable", extern "C" fn(u32))(0x8d69);
        let divisor = entry!(c"glVertexAttribDivisor", extern "C" fn(u32, u32));
        divisor(0, 1);
        assert_eq!(inspect(0, 0).unwrap_err(), INVALID_OPERATION);
        divisor(0, 0);
        for stride in [9, 2052] {
            position(4, stride);
            assert_eq!(inspect(0, 0).unwrap_err(), INVALID_OPERATION);
        }
        attribute(0, 3, 0x1406, 0, 12, null());
        assert_eq!(inspect(0, 0).unwrap_err(), INVALID_OPERATION);
        position(4, 2048);
        assert!(inspect(0, 0).is_ok());
        // Even an otherwise valid draw cannot use a CPU-decoded fallback.
        let result = current(|c| Ok(Some(draw_inputs(c, 0, 0).err()))).unwrap();
        assert_eq!(result, Some(INVALID_OPERATION));
    });
}

// Metadata-only private BO allocator. No application bytes are read or
// written. Preserve a nonzero producer offset and charge a whole page.
fn allocate(w: &Window<'_>, serial: &mut usize) -> Result<Frozen<usize>> {
    let charge = Charge::reserve(&w.store.gpu_budget, 4096)?;
    *serial += 1;
    Ok(Frozen {
        buffer: *serial,
        offset: 512,
        bytes: w.span.len() as u64,
        _charge: Arc::new(charge),
    })
}

fn freeze(at: usize, width: u32) -> Result<DrawInputs<usize>> {
    current(|c| {
        Ok(Some(capture(c, at, width, |p| {
            let mut serial = 0;
            p.freeze(|w| allocate(w, &mut serial))
        })))
    })
    .unwrap()
}

fn budget() -> Arc<AtomicUsize> {
    current(|c| {
        Ok(lock(c.inputs.storage.draw.as_ref().unwrap())
            .gpu_budget
            .clone())
    })
}

#[test]
fn aliases_keep_one_charged_snapshot_and_exact_rebased_offsets_after_orphan() {
    context(|_| unsafe {
        array();
        let mut name = 0;
        generate(1, &mut name);
        store(DRAW, name, 96);
        bind_buffer(ARRAY, name);
        bind_buffer(ELEMENT, name);
        position(4, 12);
        let charged = budget();
        let inputs = freeze(76, 1).unwrap();
        let index = inputs.indices.as_ref().unwrap();
        assert_eq!((index.0.offset, index.0.bytes, index.1), (512, 96, 1));
        assert_eq!((inputs.command.offset, inputs.command.bytes), (588, 20));
        assert_eq!((inputs.vertices.offset, inputs.vertices.bytes), (516, 92));
        assert_eq!(index.0.buffer, inputs.command.buffer);
        assert_eq!(index.0.buffer, inputs.vertices.buffer);
        assert_eq!(charged.load(Ordering::Acquire), 4096);
        data(DRAW, 16, null(), 0x88e8);
        assert_eq!(freeze(76, 1).unwrap_err(), INVALID_OPERATION);
        delete(1, &name);
        let pinned = inputs.command.clone();
        drop(inputs);
        assert_eq!(charged.load(Ordering::Acquire), 4096);
        drop(pinned);
        assert_eq!(charged.load(Ordering::Acquire), 0);
    });
}

#[test]
fn empty_bindings_and_misaligned_sources_never_widen_the_gpu_window() {
    context(|_| unsafe {
        array();
        let mut names = [0; 2];
        generate(2, names.as_mut_ptr());
        store(DRAW, names[0], 64);
        store(ELEMENT, names[1], 0);
        bind_buffer(ARRAY, names[0]);
        for offset in [64, 65, usize::MAX] {
            position(offset, 0);
            let p = inspect(4, 1).unwrap();
            assert_eq!((p.vertices.offset, p.vertices.bytes), (64, 0));
            let q = freeze(4, 1).unwrap();
            let i = q.indices.unwrap().0;
            assert_eq!((q.vertices.bytes, i.bytes), (0, 0));
            assert_eq!(q.vertices.buffer, q.command.buffer);
            assert_eq!(i.buffer, q.command.buffer);
            assert_eq!(budget().load(Ordering::Acquire), 4096);
        }
        bind_buffer(ELEMENT, names[0]);
        position(3, 12);
        let p = freeze(0, 1).unwrap();
        assert_eq!((p.vertices.offset, p.vertices.bytes), (512, 61));
        assert_ne!(p.vertices.buffer, p.command.buffer);
        assert_eq!(p.indices.unwrap().0.buffer, p.command.buffer);
    });
}

#[test]
fn partial_allocations_and_failed_reservations_do_not_consume_the_share_group_budget() {
    context(|_| unsafe {
        array();
        let mut names = [0; 3];
        generate(3, names.as_mut_ptr());
        store(DRAW, names[0], 24);
        store(ELEMENT, names[1], 15);
        store(ARRAY, names[2], 64);
        position(0, 8);
        let charged = budget();
        for free_pages in 0..3 {
            let used = LIMIT - free_pages * 4096;
            let existing = Charge::reserve(&charged, used).unwrap();
            assert_eq!(freeze(4, 1).unwrap_err(), OUT_OF_MEMORY);
            assert_eq!(charged.load(Ordering::Acquire), used);
            drop(existing);
        }
        let p = freeze(4, 1).unwrap();
        assert_eq!(charged.load(Ordering::Acquire), 3 * 4096);
        assert_eq!(p.indices.unwrap().0.bytes, 15);
        drop(p.command);
        drop(p.vertices);
        assert_eq!(charged.load(Ordering::Acquire), 0);
    });
}

#[test]
fn only_a_complete_latest_linear_write_can_supply_command_or_index_addresses() {
    let mut cases = 0;
    for len in [1, 3, 16, 20] {
        for at in (0..=128 - len).step_by(4) {
            let wanted = at..at + len;
            for last in (0..128).step_by(3) {
                let writes = [0..128, last..(last + 7).min(128)];
                let mut owner = vec![None; len];
                for (i, span) in writes.iter().enumerate() {
                    indirect::pieces(&wanted, span, None, |src, dst, n| {
                        for j in 0..n {
                            owner[dst + j] = Some((i, src + j));
                        }
                        Ok(())
                    })
                    .unwrap();
                }
                for (j, src) in owner.into_iter().enumerate() {
                    let n = usize::from(writes[1].contains(&(at + j)));
                    assert_eq!(src, Some((n, at + j - writes[n].start)));
                }
                let direct = indirect::existing(&wanted, writes.iter().map(|r| (r, false)));
                let overlaps = writes[1].start < wanted.end && wanted.start < writes[1].end;
                let expected = if !overlaps {
                    Some((0, at as u64))
                } else if last <= at && wanted.end <= writes[1].end && (at - last).is_multiple_of(4)
                {
                    Some((1, (at - last) as u64))
                } else {
                    None
                };
                assert_eq!(direct, expected);
                cases += 1;
            }
            assert_eq!(
                indirect::existing(&wanted, std::iter::once((&wanted, true))),
                None
            );
        }
    }
    assert_eq!(cases, 5203);
}
