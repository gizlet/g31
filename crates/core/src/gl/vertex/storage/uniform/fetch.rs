//! Prototype for sparse, statically selected block members.
//! Hold shared store locks only to capture the original bytes and write identities.
use super::*;

struct Snapshot {
    data: Vec<[u8; 4]>,
    offsets: Vec<usize>,
    writes: Vec<Arc<Write>>,
}

impl Bindings {
    fn capture(&self, point: u32, block: usize, words: &[u32]) -> Result<Snapshot> {
        if block == 0 || block > BLOCK_SIZE || words.len() > BLOCK_SIZE / 4 {
            return Err(INVALID_OPERATION);
        }
        let binding = self
            .slots
            .get(point as usize)
            .and_then(Option::as_ref)
            .ok_or(INVALID_OPERATION)?;
        let mut out = Snapshot {
            data: Vec::new(),
            offsets: Vec::new(),
            writes: Vec::new(),
        };
        out.data
            .try_reserve_exact(words.len())
            .map_err(|_| OUT_OF_MEMORY)?;
        out.offsets
            .try_reserve_exact(words.len())
            .map_err(|_| OUT_OF_MEMORY)?;
        let store = lock(&binding.store);
        if store.mapping.is_some() {
            return Err(INVALID_OPERATION);
        }
        let range = binding.output(store.data.len(), block)?;
        for &offset in words {
            let offset = offset as usize;
            if !offset.is_multiple_of(4) || offset > block.saturating_sub(4) || block < 4 {
                return Err(INVALID_OPERATION);
            }
            let first = range.start + offset;
            out.offsets.push(first);
            out.data
                .push(store.data[first..first + 4].try_into().unwrap());
        }
        out.writes
            .try_reserve_exact(store.writes.len())
            .map_err(|_| OUT_OF_MEMORY)?;
        for writer in &store.writes {
            if out
                .offsets
                .iter()
                .any(|&i| i < writer.target.end && i + 4 > writer.target.start)
            {
                out.writes.push(writer.clone());
            }
        }
        Ok(out)
    }
}

fn overlay(
    data: &mut [[u8; 4]],
    offsets: &[usize],
    target: &Range<usize>,
    mut fetch: impl FnMut(usize, &mut [u8]) -> Result<()>,
) -> Result<()> {
    for (dst, &first) in data.iter_mut().zip(offsets) {
        let low = first.max(target.start);
        let high = (first + 4).min(target.end);
        if low < high {
            fetch(low - target.start, &mut dst[low - first..high - first])?
        }
    }
    Ok(())
}

impl Snapshot {
    fn resolve(mut self) -> Result<Vec<u32>> {
        let start = Instant::now();
        for w in self.writes {
            w.wait(TIMEOUT.saturating_sub(start.elapsed()))?;
            overlay(
                &mut self.data,
                &self.offsets,
                &w.target,
                |mut src, mut dst| {
                    while !dst.is_empty() {
                        let (at, span) = match &w.projection {
                            None => (src, dst.len()),
                            Some(p) => p.segment(src).ok_or(INVALID_OPERATION)?,
                        };
                        if span == 0 {
                            return Err(INVALID_OPERATION);
                        }
                        let n = span.min(dst.len());
                        if let Err(e) = w.buffer.read(at as u64, &mut dst[..n]) {
                            if e.kind() == std::io::ErrorKind::OutOfMemory {
                                return Err(OUT_OF_MEMORY);
                            }
                            w.failed.store(true, Ordering::Release);
                            return Err(CONTEXT_LOST);
                        }
                        src += n;
                        dst = &mut dst[n..];
                    }
                    Ok(())
                },
            )?;
        }
        let mut values = Vec::new();
        values
            .try_reserve_exact(self.data.len())
            .map_err(|_| OUT_OF_MEMORY)?;
        values.extend(self.data.into_iter().map(u32::from_ne_bytes));
        Ok(values)
    }
}

#[test]
fn cross_stage_reflection_and_range_capture_reach_the_last_legal_word() {
    use g31_compiler::graphics::{
        Stage,
        blocks::{Declarations, Interface},
    };
    let src = "#version 320 es\nprecision highp float; precision highp int; layout(std140,binding=7) uniform Scene { vec3 head; float scale; layout(row_major) mat2x3 basis; vec4 tail[1020]; } scene;";
    let mut vs = Declarations::parse(Stage::Vertex, src).unwrap();
    let mut fs = Declarations::parse(Stage::Fragment, src).unwrap();
    let matrix = vs.select("scene.basis[1][2]").unwrap();
    let color = fs.select("scene.tail[1019].w").unwrap();
    let shared = vs.select("scene.tail[1019].w").unwrap();
    let scalar = fs.select("scene.scale").unwrap();
    let interface = Interface::link(&vs, &fs).unwrap();
    assert_eq!(interface.uniforms.len(), 4);
    assert_eq!(interface.words.len(), 3);
    let block = &interface.blocks[0];
    assert_eq!((block.size, block.binding), (16384, 7));
    assert!(block.vertex && block.fragment);
    let mut c = Binding::new(Client::Es, Group::default());
    bind(&mut c, block.binding, 88, Some((256, 16384))).unwrap();
    let original = c.inputs.uniform.generic.clone().unwrap();
    {
        let mut store = lock(&original);
        store.resize(16384 + 256).unwrap();
        store.data.fill(0x7a);
        for (at, val) in [(12, 1.25f32), (52, -2.75), (16380, 4.5)] {
            store.data[256 + at..260 + at].copy_from_slice(&val.to_ne_bytes());
        }
    }
    let offsets = interface
        .words
        .iter()
        .map(|word| word.offset)
        .collect::<Vec<_>>();
    let packet = c
        .inputs
        .uniform
        .capture(block.binding, block.size as usize, &offsets)
        .unwrap();
    bind(&mut c, block.binding, 18, None).unwrap();
    lock(&original).data.fill(0x33);
    let packed = packet.resolve().unwrap();
    let read = |stage, slot| f32::from_bits(packed[interface.slots(stage)[slot]]);
    assert_eq!(read(Stage::Vertex, matrix.slots[0]), -2.75);
    assert_eq!(read(Stage::Vertex, shared.slots[0]), 4.5);
    assert_eq!(read(Stage::Fragment, color.slots[0]), 4.5);
    assert_eq!(read(Stage::Fragment, scalar.slots[0]), 1.25);
}

#[test]
fn sparse_tail_is_captured_before_orphaning_and_range_resize() {
    let mut c = Binding::new(Client::Es, Group::default());
    bind(&mut c, 1, 11, Some((32, BLOCK_SIZE as isize))).unwrap();
    let memory = c.inputs.uniform.generic.clone().unwrap();
    let words = [16380, 0, 256, 0];
    assert!(matches!(
        c.inputs.uniform.capture(1, BLOCK_SIZE, &words),
        Err(INVALID_OPERATION)
    ));
    lock(&memory).resize(BLOCK_SIZE + 32).unwrap();
    for (index, value) in [(0, 0x7fc12345u32), (16380, 0xffff0000), (256, 0x80000000)] {
        lock(&memory).data[32 + index..36 + index].copy_from_slice(&value.to_ne_bytes());
    }
    let delayed = c.inputs.uniform.capture(1, BLOCK_SIZE, &words).unwrap();
    lock(&memory).data.fill(0xa9);
    lock(&memory).resize(64).unwrap();
    assert!(c.inputs.uniform.capture(1, BLOCK_SIZE, &[0]).is_err());
    assert!(c.inputs.uniform.capture(1, 32, &[32]).is_err());
    assert!(c.inputs.uniform.capture(1, 32, &[3]).is_err());
    assert_eq!(
        delayed.resolve().unwrap(),
        [0xffff0000, 0x7fc12345, 0x80000000, 0x7fc12345]
    );
    assert_eq!(
        c.inputs
            .uniform
            .capture(1, 32, &[0])
            .unwrap()
            .resolve()
            .unwrap(),
        [0xa9a9a9a9]
    );
}

#[test]
fn overlapping_producers_preserve_unselected_bytes_and_read_order() {
    let offsets = [8, 0, 16, 8, 32];
    let mut data = [[0x55u8; 4]; 5];
    let mut expected = [0x55u8; 36];
    for range in [5..10, 32..33, 3..21, 10..16, 9..11, 20..25] {
        let patch = (0..range.len())
            .map(|n| (n + range.start * 5) as u8)
            .collect::<Vec<_>>();
        expected[range.clone()].copy_from_slice(&patch);
        overlay(&mut data, &offsets, &range, |at, row| {
            row.copy_from_slice(&patch[at..at + row.len()]);
            Ok(())
        })
        .unwrap();
    }
    for (at, bytes) in offsets.into_iter().zip(data) {
        assert_eq!(bytes[..], expected[at..at + 4]);
    }
}
