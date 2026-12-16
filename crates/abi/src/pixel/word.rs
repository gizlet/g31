//! R32UI color attachments retain all four bytes of the red word.
use super::*;

const SOURCE: Source = Source {
    size: [3, 2],
    offset: 16,
    stride: 20,
    top_down: false,
    bgra: false,
    opaque: false,
};
const DATA: [[u32; 3]; 2] = [[0x7fc1_2239, 0x0100_0001, 0xffff_ffff], [7, 0x8000_0001, 0]];
fn fetch(off: u64, dst: &mut [u8]) -> Result<()> {
    let relative = (off - 16) as usize;
    let row = &DATA[relative / 20];
    let x = (relative % 20) / 4;
    for (i, p) in dst.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        *p = row[x + i].to_ne_bytes();
    }
    Ok(())
}
fn request(rect: [i32; 4], format: u32) -> Request {
    Request {
        rect,
        format,
        ty: 0x1405,
        data: std::ptr::without_provenance_mut(12),
    }
}

#[test]
fn integer_output_clips_after_reserving_the_full_packed_span() {
    for (mode, components) in [(0x8d94, 1usize), (0x8d99, 4)] {
        for alignment in [1, 2, 4, 8] {
            let p = Pack {
                row_length: 7,
                skip_rows: 1,
                skip_pixels: 2,
                alignment,
            };
            let step = components * 4;
            let stride = (7 * step).next_multiple_of(alignment as usize);
            let span = 12 + stride * 3 + 7 * step;
            for y in -3..=3 {
                for x in -5..=4 {
                    let q = request([x, y, 5, 3], mode);
                    assert_eq!(Layout::word(p, q).unwrap().required + 12, span);
                    let mut actual = [0x97; 512];
                    // SAFETY: both requests supply initialized PBO storage.
                    unsafe {
                        assert_eq!(
                            read_word_locked(
                                p,
                                q,
                                SOURCE,
                                Some(&mut actual[..span - 1]),
                                |_, _| panic!("short span")
                            ),
                            Err(OP)
                        );
                        assert_eq!(actual, [0x97; 512]);
                        read_word_locked(p, q, SOURCE, Some(&mut actual[..span]), fetch).unwrap();
                    }
                    let mut want = [0x97; 512];
                    for i in 0..3 {
                        for j in 0..5 {
                            if !(0..2).contains(&(i + y)) || !(0..3).contains(&(j + x)) {
                                continue;
                            }
                            let start = 12 + (i + 1) as usize * stride + (j + 2) as usize * step;
                            for (k, n) in [DATA[(i + y) as usize][(j + x) as usize], 0, 0, 1]
                                .iter()
                                .take(components)
                                .enumerate()
                            {
                                let at = start + 4 * k;
                                want[at..at + 4].copy_from_slice(&n.to_ne_bytes());
                            }
                        }
                    }
                    assert_eq!(actual, want, "{mode:#x} alignment {alignment} x={x} y={y}");
                }
            }
        }
    }
}

#[test]
fn a_failed_word_read_leaves_every_destination_byte_untouched() {
    let p = Pack::default();
    let q = request([0, 0, 3, 2], 0x8d99);
    let mut data = [0x6d; 120];
    // SAFETY: all transfers are bounded by the supplied PBO.
    unsafe {
        for r in [
            Request {
                format: 0x1908,
                ..q
            },
            Request { ty: 0x1401, ..q },
            Request {
                data: std::ptr::without_provenance_mut(1),
                ..q
            },
        ] {
            assert_eq!(
                read_word_locked(p, r, SOURCE, Some(&mut data), |_, _| panic!()),
                Err(OP)
            );
        }
        for s in [
            Source {
                opaque: true,
                ..SOURCE
            },
            Source {
                bgra: true,
                ..SOURCE
            },
            Source {
                stride: 11,
                ..SOURCE
            },
        ] {
            assert_eq!(
                read_word_locked(p, q, s, Some(&mut data), |_, _| panic!()),
                Err(OP)
            );
        }
        assert_eq!(
            read_word_locked(p, q, SOURCE, Some(&mut data), |off, dst| {
                if off == 36 {
                    return Err(0x507);
                }
                fetch(off, dst)
            }),
            Err(0x507)
        );
        assert_eq!(
            read_locked(p, q, true, SOURCE, Some(&mut data), fetch),
            Err(OP)
        );
    }
    assert_eq!(data, [0x6d; 120]);
}
#[test]
fn word_read_reports_unknown_enums_before_accessing_memory() {
    let q = request([0, 0, 1, 1], 0x8d99);
    for invalid in [
        Request { ty: 0xdead, ..q },
        Request {
            format: 0xdead,
            ..q
        },
    ] {
        assert_eq!(Layout::word(Pack::default(), invalid).err(), Some(ENUM));
        assert_eq!(
            Layout::new(Pack::default(), invalid, true).err(),
            Some(ENUM)
        );
        let mut dst = [0x97; 32];
        // SAFETY: the checked PBO destination covers all requested bytes.
        unsafe {
            assert_eq!(
                read_word_locked(
                    Pack::default(),
                    invalid,
                    SOURCE,
                    Some(&mut dst),
                    |_, _| panic!()
                ),
                Err(ENUM)
            );
        }
        assert_eq!(dst, [0x97; 32]);
    }
}
