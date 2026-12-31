//! Texels that are no colors of eight bits. These are single numbers of 32 bits
//! that a program can also ask for with all four channels.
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
/// One number for each texel, or four, of which the last one is one.
fn convert(from: &[u8], to: &mut [u8]) {
    let step = to.len() / (from.len() / 4);
    for (red, texel) in from.chunks(4).zip(to.chunks_mut(step)) {
        texel[..4].copy_from_slice(red);
        if let Some(alpha) = texel.get_mut(12..) {
            alpha.copy_from_slice(&1u32.to_ne_bytes());
        }
    }
}
/// # Safety
/// The same as for `read_raw_locked`.
unsafe fn read(
    pack: Pack,
    request: Request,
    src: Source,
    destination: &mut [u8],
    fetch: impl FnMut(u64, &mut [u8]) -> Result<()>,
) -> Result<()> {
    // SAFETY: the caller keeps the contract.
    unsafe { read_raw_locked(pack, request, src, 4, Some(destination), fetch, convert) }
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
                    assert_eq!(Layout::raw(p, q).unwrap().required + 12, span);
                    let mut actual = [0x97; 512];
                    // SAFETY: both requests supply initialized PBO storage.
                    unsafe {
                        assert_eq!(
                            read(p, q, SOURCE, &mut actual[..span - 1], |_, _| panic!(
                                "short span"
                            )),
                            Err(OP)
                        );
                        assert_eq!(actual, [0x97; 512]);
                        read(p, q, SOURCE, &mut actual[..span], fetch).unwrap();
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
fn a_failed_raw_read_leaves_every_destination_byte_untouched() {
    let p = Pack::default();
    let q = request([0, 0, 3, 2], 0x8d99);
    let mut data = [0x6d; 120];
    // SAFETY: all transfers are bounded by the supplied PBO.
    unsafe {
        for r in [
            // A type that packs four channels, and one that packs three.
            Request {
                format: 0x8d94,
                ty: 0x8368,
                ..q
            },
            Request { ty: 0x8c3b, ..q },
            Request {
                data: std::ptr::without_provenance_mut(1),
                ..q
            },
        ] {
            assert_eq!(read(p, r, SOURCE, &mut data, |_, _| panic!()), Err(OP));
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
            assert_eq!(read(p, q, s, &mut data, |_, _| panic!()), Err(OP));
        }
        assert_eq!(
            read(p, q, SOURCE, &mut data, |off, dst| {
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
fn a_raw_read_reports_unknown_enums_before_accessing_memory() {
    let q = request([0, 0, 1, 1], 0x8d99);
    for invalid in [
        Request { ty: 0xdead, ..q },
        Request {
            format: 0xdead,
            ..q
        },
    ] {
        assert_eq!(Layout::raw(Pack::default(), invalid).err(), Some(ENUM));
        assert_eq!(
            Layout::new(Pack::default(), invalid, true).err(),
            Some(ENUM)
        );
        let mut dst = [0x97; 32];
        // SAFETY: the checked PBO destination covers all requested bytes.
        unsafe {
            assert_eq!(
                read(Pack::default(), invalid, SOURCE, &mut dst, |_, _| panic!()),
                Err(ENUM)
            );
        }
        assert_eq!(dst, [0x97; 32]);
    }
}

#[test]
fn texels_of_every_size_go_to_their_own_places() {
    // Two rows of three texels with six bytes each, in rows of eight texels.
    let src = Source {
        size: [3, 2],
        offset: 0,
        stride: 48,
        top_down: false,
        bgra: false,
        opaque: false,
    };
    let fetch = |at: u64, row: &mut [u8]| {
        for (i, byte) in row.iter_mut().enumerate() {
            *byte = at as u8 + i as u8;
        }
        Ok(())
    };
    let pack = Pack {
        alignment: 8,
        ..Default::default()
    };
    // Three numbers of sixteen bits, of which the program sees two bytes more
    // at the end of a row, or the first byte of each texel.
    let mut data = [0xee; 64];
    let wide = Request {
        rect: [0, 0, 3, 2],
        format: 0x8d98,
        ty: 0x1403,
        data: std::ptr::null_mut(),
    };
    let copy = |from: &[u8], to: &mut [u8]| to.copy_from_slice(from);
    // SAFETY: the destination is a buffer whose end is checked.
    unsafe { read_raw_locked(pack, wide, src, 6, Some(&mut data), fetch, copy) }.unwrap();
    let mut want = [0xee; 64];
    for i in 0..18 {
        (want[i], want[24 + i]) = (i as u8, 48 + i as u8);
    }
    assert_eq!(data, want);
    let narrow = Request {
        rect: [1, 1, 2, 1],
        format: 0x8d94,
        ty: 0x1401,
        ..wide
    };
    let first = |from: &[u8], to: &mut [u8]| {
        for (texel, byte) in from.chunks(6).zip(to) {
            *byte = texel[0];
        }
    };
    let mut data = [0xee; 4];
    // SAFETY: as above.
    unsafe { read_raw_locked(pack, narrow, src, 6, Some(&mut data), fetch, first) }.unwrap();
    assert_eq!(data, [54, 60, 0xee, 0xee]);
}
