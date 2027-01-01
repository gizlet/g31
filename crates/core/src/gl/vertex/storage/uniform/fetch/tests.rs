use super::*;
mod multi;

// Keep capture separate from resolution in tests that replace a store
// between those two operations.
struct Single(Snapshot);
impl Single {
    fn resolve(mut self) -> Result<Vec<u32>> {
        let mut dst = vec![0.; self.0.routes.len()];
        self.0.resolve(Instant::now())?;
        self.0.publish(&mut dst);
        Ok(dst.into_iter().map(f32::to_bits).collect())
    }
}
impl Bindings {
    fn capture(&self, binding: u32, size: usize, offsets: &[u32]) -> Result<Single> {
        let lanes = (0..offsets.len()).collect::<Vec<_>>();
        let req = UniformRead {
            binding,
            size,
            offsets,
            lanes: &lanes,
        };
        let [snapshot] = self
            .snapshots(&[req], lanes.len())?
            .try_into()
            .ok()
            .unwrap();
        Ok(Single(snapshot))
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
    let empty = c.inputs.uniform.capture(1, BLOCK_SIZE, &words).unwrap();
    assert_eq!(empty.resolve().unwrap(), [0; 4]);
    lock(&memory).resize(BLOCK_SIZE + 32).unwrap();
    for (index, value) in [(0, 0x7fc12345u32), (16380, 0xffff0000), (256, 0x80000000)] {
        lock(&memory).data[32 + index..36 + index].copy_from_slice(&value.to_ne_bytes());
    }
    let delayed = c.inputs.uniform.capture(1, BLOCK_SIZE, &words).unwrap();
    lock(&memory).data.fill(0xa9);
    lock(&memory).resize(64).unwrap();
    let cut = c.inputs.uniform.capture(1, BLOCK_SIZE, &[32, 0]).unwrap();
    assert_eq!(cut.resolve().unwrap(), [0, 0xa9a9a9a9]);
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
    let offsets = [0, 8, 16, 32];
    let mut data = [0x55555555; 4];
    let mut expected = [0x55u8; 36];
    let writes = [5..10, 32..33, 3..21, 10..16, 9..11, 20..25];
    for range in &writes {
        let patch = (0..range.len())
            .map(|n| (n + range.start * 5) as u8)
            .collect::<Vec<_>>();
        expected[range.clone()].copy_from_slice(&patch);
    }
    overlay(
        Instant::now(),
        &mut data,
        &offsets,
        &writes,
        |r| r,
        |_, _| Ok(()),
        |producer, span, dst| {
            for (i, byte) in span.zip(dst) {
                *byte = (i - producer.start + producer.start * 5) as u8;
            }
            Ok(())
        },
    )
    .unwrap();
    for (at, value) in offsets.into_iter().zip(data) {
        assert_eq!(value.to_ne_bytes(), expected[at..at + 4]);
    }
}

#[test]
fn only_live_gpu_bytes_are_requested_and_a_producer_is_waited_once() {
    let words = [0, 4, 8, 12, 16, 20, 36, 44];
    let mut data = [0x55555555; 8];
    let writes = [0..48, 0..24, 36..48, 60..84];
    let mut waited = Vec::new();
    let mut reads = Vec::new();
    overlay(
        Instant::now() - Duration::from_secs(3),
        &mut data,
        &words,
        &writes,
        |w| w,
        |w, budget| {
            assert!(budget <= Duration::from_secs(2));
            waited.push(w.clone());
            Ok(())
        },
        |w, span, dst| {
            assert!(w.start <= span.start && span.end <= w.end);
            reads.push(span.clone());
            for (at, byte) in span.zip(dst) {
                *byte = at as u8;
            }
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(waited, [0..24, 36..48]);
    // Bytes 24..36 and 40..44 are never read.
    assert_eq!(reads, [0..24, 36..40, 44..48]);
    for (word, offset) in data.into_iter().zip(words) {
        assert_eq!(
            word.to_ne_bytes(),
            std::array::from_fn(|j| (offset + j) as u8)
        );
    }
}

#[test]
fn a_failed_wait_or_read_does_not_scatter_an_earlier_success() {
    for (fail_wait, error) in [
        (true, CONTEXT_LOST),
        (false, OUT_OF_MEMORY),
        (false, CONTEXT_LOST),
    ] {
        let mut data = [17, 18, 19];
        let mut read_count = 0;
        let outcome = overlay(
            Instant::now(),
            &mut data,
            &[0, 4, 8],
            &[0..4, 4..8, 8..12],
            |w| w,
            |w, _| {
                assert!(w.start < 8);
                if fail_wait && w.start == 4 {
                    Err(error)
                } else {
                    Ok(())
                }
            },
            |w, _, dst| {
                read_count += 1;
                dst.fill(0x7a);
                if w.start == 4 { Err(error) } else { Ok(()) }
            },
        );
        assert_eq!(outcome, Err(error));
        assert_eq!(read_count, if fail_wait { 1 } else { 2 });
        assert_eq!(data, [17, 18, 19]);
    }
}

#[test]
fn a_snapshot_holds_no_store_or_namespace_lock_and_survives_rebinding() {
    let mut c = Binding::new(Client::Es, Group::default());
    bind(&mut c, 0, 17, None).unwrap();
    let original = c.inputs.uniform.generic.clone().unwrap();
    lock(&original).resize(32).unwrap();
    let captured = c.inputs.uniform.capture(0, 32, &[12, 4]).unwrap();
    let writer = original.clone();
    std::thread::spawn(move || {
        writer.try_lock().unwrap().data.fill(0x8f);
    })
    .join()
    .unwrap();
    assert!(c.objects.try_lock().is_ok());
    assert_eq!(uniform_words(&c, 0, 32, &[12, 4]).unwrap(), [0x8f8f8f8f; 2]);
    bind(&mut c, 0, 0, None).unwrap();
    assert_eq!(captured.resolve().unwrap(), [0, 0]);
    assert_eq!(uniform_words(&c, 0, 32, &[4]).unwrap(), [0]);
    assert_eq!(uniform_words(&c, 72, 32, &[4]), Err(INVALID_VALUE));
    c.inputs.storage.failed.store(true, Ordering::Release);
    assert_eq!(uniform_words(&c, 0, 32, &[4]), Err(CONTEXT_LOST));
}

#[test]
fn a_sweep_of_arbitrary_overlays_only_reads_the_last_writer_of_each_live_byte() {
    let mut seed = 0x5bd155f1u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 16) as usize
    };
    for n in 1..=MAX_PENDING {
        for _ in 0..8 {
            let mut expected = [0u8; 128];
            let mut producers = Vec::new();
            for id in 1..=n {
                let start = next() % expected.len();
                let end = (start + next() % 33).min(expected.len());
                expected[start..end].fill(id as u8);
                producers.push((id, start..end));
            }
            let mut words: Vec<_> = (0..17).map(|_| 4 * (next() % 32)).collect();
            words.sort_unstable();
            words.dedup();
            let mut values = vec![0u32; words.len()];
            let mut waited = [false; MAX_PENDING];
            let mut fetched = [false; 128];
            let used = overlay(
                Instant::now(),
                &mut values,
                &words,
                &producers,
                |p| &p.1,
                |(id, _), _| {
                    assert!(!std::mem::replace(&mut waited[id - 1], true));
                    Ok(())
                },
                |(id, range), span, output| {
                    assert!(span.start >= range.start && span.end <= range.end);
                    for (i, byte) in span.zip(output) {
                        assert!(words.contains(&(i & !3)));
                        assert!(!std::mem::replace(&mut fetched[i], true));
                        assert_eq!(expected[i], *id as u8);
                        *byte = *id as u8;
                    }
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(waited, used);
            for (offset, word) in words.into_iter().zip(values) {
                assert_eq!(word.to_ne_bytes(), expected[offset..offset + 4]);
                for i in offset..offset + 4 {
                    assert_eq!(fetched[i], expected[i] != 0);
                }
            }
        }
    }
}

#[test]
fn small_host_snapshot_keeps_order_boundaries_and_atomic_publication() {
    let mut c = Binding::new(Client::Es, Group::default());
    bind(&mut c, 1, 11, Some((16, BLOCK_SIZE as isize))).unwrap();
    let store = c.inputs.uniform.generic.clone().unwrap();
    {
        let mut bytes = lock(&store);
        bytes.resize(16 + BLOCK_SIZE).unwrap();
        bytes.data[16..20].copy_from_slice(&(-0f32).to_ne_bytes());
        bytes.data[16396..16400].copy_from_slice(&0x7fc12345u32.to_ne_bytes());
    }
    let req = UniformRead {
        binding: 1,
        size: BLOCK_SIZE,
        offsets: &[16380, 0],
        lanes: &[0, 1],
    };
    let mut dst = [0.; 2];
    gather_with(&c, &[req], &mut dst, |_, _| panic!("expected inline path")).unwrap();
    assert_eq!(dst.map(f32::to_bits), [0x7fc12345, 0x80000000]);
    c.general_ubo_gather = true;
    let mut general = [0.; 2];
    let mut called = false;
    gather_with(&c, &[req], &mut general, |s, t| {
        called = true;
        s.resolve(t)
    })
    .unwrap();
    assert!(called);
    assert_eq!(general.map(f32::to_bits), dst.map(f32::to_bits));
    c.general_ubo_gather = false;
    let swapped = UniformRead {
        lanes: &[1, 0],
        ..req
    };
    let mut fallback = false;
    gather_with(&c, &[swapped], &mut dst, |s, t| {
        fallback = true;
        s.resolve(t)
    })
    .unwrap();
    assert!(fallback);
    let expected = dst.map(f32::to_bits);
    assert_eq!(expected, [0x80000000, 0x7fc12345]);
    for offsets in [[16380, 1], [16380, 16384]] {
        let bad = UniformRead {
            offsets: &offsets,
            ..req
        };
        assert_eq!(
            gather_uniforms(&c, &[bad], &mut dst),
            Err(INVALID_OPERATION)
        );
        assert_eq!(dst.map(f32::to_bits), expected);
    }
    c.inputs.storage.failed.store(true, Ordering::Release);
    assert_eq!(gather_uniforms(&c, &[req], &mut dst), Err(CONTEXT_LOST));
    assert_eq!(dst.map(f32::to_bits), expected);
}
