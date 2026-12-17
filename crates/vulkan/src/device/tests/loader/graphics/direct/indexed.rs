//! Test doubles for copy and gather at the final ABI boundary. The ICD
//! sees opaque BOs. Decode the bytes here to expose stale replay data.
use super::*;
use g31_abi::{GATHER_BYTES, GATHER_OFFSET, VertexGather};

#[derive(Default)]
struct Trace {
    sampled: bool,
    gathers: Vec<(usize, usize, usize, usize, VertexGather)>,
    copies: Vec<(usize, usize, u64)>,
}
static TRACE: Mutex<Option<Trace>> = Mutex::new(None);

pub(super) unsafe fn copy(
    src: Token,
    start: u64,
    dst: Token,
    offset: u64,
    bytes: u64,
    data: *const u8,
) -> Option<Token> {
    let mut active = TRACE.lock().unwrap();
    let t = active.as_mut()?;
    if t.sampled {
        return None;
    }
    if src.is_null()
        || dst.is_null()
        || src == dst
        || !data.is_null()
        || start != 284
        || offset != 268
    {
        return Some(ptr::null_mut());
    }
    // SAFETY: separate loader BO tokens, pins cover this callback.
    let (from, to) = unsafe { (&*src.cast::<Vec<u8>>(), &mut *dst.cast::<Vec<u8>>()) };
    if bytes == 0
        || bytes > from.len().saturating_sub(start as usize) as u64
        || bytes > to.len().saturating_sub(offset as usize) as u64
    {
        return Some(ptr::null_mut());
    }
    to[offset as usize..][..bytes as usize]
        .copy_from_slice(&from[start as usize..][..bytes as usize]);
    t.copies.push((t.gathers.len(), dst.addr(), bytes));
    Some(fence())
}

pub(in crate::device::tests::loader::graphics) unsafe extern "C" fn gather(
    _: Token,
    indices: Token,
    positions: Token,
    scratch: Token,
    request: *const VertexGather,
) -> Token {
    let mut active = TRACE.lock().unwrap();
    let (Some(t), Some(&r)) = (active.as_mut(), unsafe { request.as_ref() }) else {
        return ptr::null_mut();
    };
    if [indices, positions, scratch].iter().any(|t| t.is_null())
        || indices == scratch
        || positions == scratch
        || !matches!(r.width, 2 | 4)
        || r.count > 3066
    {
        return ptr::null_mut();
    }
    // SAFETY: only the fixture owns these tokens. The two inputs can
    // share a backing, and scratch is a different live allocation.
    let (index, vertex, out) = unsafe {
        (
            &*indices.cast::<Vec<u8>>(),
            &*positions.cast::<Vec<u8>>(),
            &mut *scratch.cast::<Vec<u8>>(),
        )
    };
    if out.len() != GATHER_BYTES as usize
        || r.index_offset > index.len() as u64
        || r.vertex_offset > vertex.len() as u64
        || r.vertex_bytes > vertex.len() as u64 - r.vertex_offset
    {
        return ptr::null_mut();
    }
    let source = &vertex[r.vertex_offset as usize..][..r.vertex_bytes as usize];
    let raw = &index[r.index_offset as usize..];
    if raw.len() < (r.count * r.width) as usize {
        return ptr::null_mut();
    }
    for (i, element) in raw
        .chunks_exact(r.width as usize)
        .take(r.count as usize)
        .enumerate()
    {
        let mut bytes = [0; 4];
        bytes[..element.len()].copy_from_slice(element);
        let id = i128::from(u32::from_le_bytes(bytes)) + i128::from(r.base);
        let at = id * i128::from(r.stride) + i128::from(r.attribute);
        let Some(xy) = usize::try_from(at)
            .ok()
            .and_then(|at| source.get(at..))
            .and_then(|s| s.first_chunk::<8>())
        else {
            return ptr::null_mut();
        };
        out[GATHER_OFFSET as usize + i * 8..][..8].copy_from_slice(xy);
    }
    if t.sampled {
        if indices != positions {
            return ptr::null_mut();
        }
        LOGGED
            .lock()
            .unwrap()
            .push(Event::Gather(indices.addr(), scratch.addr(), r));
        return fence();
    }
    t.gathers.push((
        BATCHES.lock().unwrap().len(),
        indices.addr(),
        positions.addr(),
        scratch.addr(),
        r,
    ));
    fence()
}

pub(in crate::device::tests::loader::graphics) fn sampled_pass(run: impl FnOnce()) {
    let mut trace = TRACE.lock().unwrap();
    assert!(trace.is_none());
    *trace = Some(Trace {
        sampled: true,
        ..Default::default()
    });
    drop(trace);
    run();
    assert!(TRACE.lock().unwrap().take().unwrap().sampled);
}

pub(super) fn exercise(d: &ash::Device, format: vk::Format, dynamic: bool, promoted: bool) {
    for wide in [false, true] {
        for copy in [false, true] {
            *TRACE.lock().unwrap() = Some(Trace::default());
            scene::indexed::capture(d, format, dynamic, wide, copy);
            let trace = TRACE.lock().unwrap().take().unwrap();
            let batches = std::mem::take(&mut *BATCHES.lock().unwrap());
            let width = if wide { 4u32 } else { 2 };
            verify(
                trace,
                batches,
                format == vk::Format::B8G8R8A8_UNORM,
                width,
                promoted,
                copy,
            );
            assert_eq!(LIVE.load(Ordering::SeqCst), 0);
            eprintln!(
                "loader indexed draw promoted={promoted} dynamic={dynamic} format={} index={} copy={copy} modules=8 submissions=24 gathers=192 signed offsets, input replay and fences verified",
                format.as_raw(),
                width * 8
            );
        }
    }
}
fn verify(trace: Trace, batches: Vec<Batch>, bgra: bool, width: u32, robust: bool, copy: bool) {
    let high = if width == 4 { -98304 } else { -32768 };
    let expected_draws = [
        (3, -15, 17, 6, 0usize),
        (14, 11, 65, 6, 1),
        (14, 11, 65, 6, 1),
        (14, 11, 65, 6, 1),
        (51, 0, 0xffff_fed7, 6, 4),
        (67, high, 77, 6, 5),
        (83, 23, 0x0100_0003, 3066, 6),
        (83 + 3066, 23, 0x0100_0003, 6, 7),
    ];
    assert_eq!(trace.gathers.len(), 192);
    assert_eq!(batches.len(), 192);
    assert_eq!(trace.copies.len(), if copy { 24 } else { 0 });
    let image = expected(bgra, batches[0].image.token, 64);
    let programs = *PROGRAMS.lock().unwrap();
    for (i, (b, &(at, ib, vb, dst, r))) in batches.iter().zip(&trace.gathers).enumerate() {
        let frame = i / 8;
        let batch = i % 8;
        let (first, base, instance, count, tile) = expected_draws[batch];
        assert_eq!(at, i);
        assert_eq!((ib, vb), (trace.gathers[0].1, trace.gathers[0].2));
        assert_eq!(dst, trace.gathers[8 * frame].3);
        assert_ne!(ib, vb);
        if copy && batch == 0 {
            assert_eq!(
                trace.copies[frame],
                (i, ib, (3156 * u64::from(width)).next_multiple_of(16))
            );
        }
        assert_eq!(
            r,
            VertexGather {
                index_offset: 268 + (first + 1) * u64::from(width),
                vertex_offset: 264,
                vertex_bytes: 768 + 64,
                width,
                count,
                base,
                attribute: 4,
                stride: 12,
                robust: robust.into()
            }
        );
        assert_eq!(
            (b.vertex, b.offset, b.stride, b.image, b.program),
            (dst, 64, 8, image, programs[frame / 3].unwrap())
        );
        assert_eq!(
            b.params,
            DrawValues {
                base_vertex: base as u32,
                base_instance: instance,
                draw_index: 0,
                samples: 1,
                sample_mask: 1,
                alpha_to_coverage: 0
            }
        );
        assert_eq!(b.clear, (batch == 0).then_some([0, 255, 0, 255]));
        assert_eq!(b.coords.len(), count as usize);
        for (lane, &xy) in b.coords.iter().enumerate() {
            let quad = match (batch, lane) {
                (6, 3063..) => Some((7, lane - 3063)),
                (7, 0..3) => Some((7, lane + 3)),
                (7, _) | (_, 6..) => None,
                _ => Some((tile, lane)),
            };
            let expected = quad.map_or([-2., -2.], |(cell, p)| {
                let cell = if frame % 3 == 1 { 7 - cell } else { cell };
                let vertex = [2, 0, 1, 2, 1, 3][p];
                [
                    (cell % 4 + vertex % 2) as f32 / 2. - 1.,
                    (cell / 4 + vertex / 2) as f32 - 1.,
                ]
            });
            assert_eq!(
                xy,
                expected.map(f32::to_bits),
                "frame {frame} batch {batch} lane {lane}"
            );
        }
    }
}
