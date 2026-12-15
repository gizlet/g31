use g31_execution::{Buffers, Error, Update, atom_range};

#[test]
fn buf_01_busy_early_and_pressure_preserve_unwritten_bytes() {
    for (limit, keep, expected) in [
        (4, true, Update::Renamed),
        (2, false, Update::InPlace),
        (2, true, Update::InPlace),
    ] {
        let mut buffers = Buffers::new(limit);
        let binding = buffers.create(1, b"AK", false).unwrap();
        let first = binding.snapshot();
        let mut input = *b"B";
        let mut pinned = Some(first);
        let mut left = Vec::new();
        if !keep {
            left.extend(pinned.take().unwrap().bytes());
        }
        let mode = match buffers.update(1, 0, &input) {
            Err(Error::BudgetExceeded) => {
                assert_eq!(binding.snapshot().version(), 1);
                assert_eq!(buffers.stats().blocked, 1);
                left.extend(pinned.take().unwrap().bytes());
                buffers.update(1, 0, &input).unwrap()
            }
            result => result.unwrap(),
        };
        input[0] = 0;
        assert_eq!(input, [0]);
        assert_eq!(mode, expected);
        let second = binding.snapshot();
        if let Some(first) = pinned {
            assert!(!first.same_storage(&second));
            assert_eq!(first.version(), 1);
            left.extend_from_slice(first.bytes());
        }
        assert_eq!(left, b"AK");
        assert_eq!(second.bytes(), b"BK");
        assert_eq!(second.version(), 2);
        assert_eq!(buffers.stats().live, 2);
        assert!(buffers.stats().peak <= limit);
        assert_eq!(
            buffers.stats().preserved_bytes,
            u64::from(mode == Update::Renamed)
        );
    }
}

#[test]
fn obj_02_binding_after_name_reuse_and_display_after_gpu() {
    let mut buffers = Buffers::new(8);
    let vao = buffers.create(1, b"old!", false).unwrap();
    buffers.update(1, 3, b"?").unwrap();
    let gpu = vao.snapshot();
    let display = gpu.clone();
    buffers.delete(1).unwrap();
    let new = buffers.create(1, b"new!", false).unwrap();
    assert_ne!(new.snapshot().id(), vao.snapshot().id());
    assert_eq!(vao.snapshot().bytes(), b"old?");
    drop(vao);
    buffers.delete(1).unwrap();
    drop(new);
    assert_eq!(buffers.stats().live, 4);
    drop(gpu);
    assert_eq!(buffers.stats().live, 4);
    assert_eq!(display.bytes(), b"old?");
    drop(display);
    assert_eq!(buffers.stats().live, 0);
}

#[test]
fn persistent_storage_is_never_renamed() {
    let mut buffers = Buffers::new(16);
    let binding = buffers.create(42, b"prefix", true).unwrap();
    let scanout = binding.snapshot();
    assert_eq!(buffers.update(42, 0, b"other!"), Err(Error::Busy));
    assert_eq!(
        buffers.update(42, usize::MAX, b"x"),
        Err(Error::InvalidRange)
    );
    assert_eq!(buffers.update(42, 6, b"").unwrap(), Update::InPlace);
    assert_eq!(binding.snapshot().version(), 1);
    drop(scanout);
    assert_eq!(buffers.update(42, 3, b"fab").unwrap(), Update::InPlace);
    assert_eq!(binding.snapshot().bytes(), b"prefab");
}

#[test]
fn mem_16_rounded_ranges_are_minimal_without_overflow() {
    assert_eq!(atom_range(60..66, 64, 100), Ok(0..100));
    assert_eq!(atom_range(64..128, 64, 128), Ok(64..128));
    assert_eq!(atom_range(65..66, 64, 4096), Ok(64..128));
    assert_eq!(
        atom_range(usize::MAX - 7..usize::MAX, 8, usize::MAX),
        Ok(usize::MAX - 7..usize::MAX)
    );
    assert_eq!(atom_range(1..1, 64, 4096), Err(Error::InvalidRange));
    assert_eq!(atom_range(0..1, 3, 4096), Err(Error::InvalidAlignment));
}

#[test]
fn bounded_rotation_survives_long_lived_versions() {
    let mut buffers = Buffers::new(16 * 3);
    let binding = buffers.create(5, &[0; 16], false).unwrap();
    let mut expected = [0; 16];
    let mut readers = std::collections::VecDeque::new();
    for i in 0..2048usize {
        let start = (i * 7) % expected.len();
        readers.push_back((binding.snapshot(), expected));
        if readers.len() == 3 {
            assert_eq!(
                buffers.update(5, start, &[i as u8]),
                Err(Error::BudgetExceeded)
            );
            let (retired, expected) = readers.pop_front().unwrap();
            assert_eq!(retired.bytes(), expected);
        }
        buffers.update(5, start, &[i as u8]).unwrap();
        expected[start] = i as u8;
        assert_eq!(binding.snapshot().bytes(), expected);
    }
    assert_eq!(buffers.stats().peak, 48);
}
