use super::*;
use std::mem::MaybeUninit;

#[repr(C, align(8))]
struct Output([u8; 192]);

fn flags(wide: bool, availability: bool, wait: bool) -> Flags {
    let mut options = Flags::empty();
    if wide {
        options |= Flags::TYPE_64;
    }
    if availability {
        options |= Flags::WITH_AVAILABILITY;
    }
    if wait {
        options |= Flags::WAIT;
    }
    options
}

fn word(dst: &mut [u8], width: usize, value: u64) {
    match width {
        8 => dst[..8].copy_from_slice(&value.to_ne_bytes()),
        4 => dst[..4].copy_from_slice(&(value as u32).to_ne_bytes()),
        _ => unreachable!(),
    }
}

#[test]
fn host_and_copy_rows_match_for_every_readiness_mask_and_leave_padding_untouched() {
    let ticks = [0, u64::MAX, 0x0123_4567_89ab_cdef, 1 << 32];
    for width in [4usize, 8] {
        for availability in [false, true] {
            for padding in [0, 1, 3] {
                let record = width * (1 + usize::from(availability));
                let stride = record + padding * width;
                let bytes = stride * 3 + record;
                for mask in 0..16 {
                    let layout =
                        Layout::new(4, stride as u64, flags(width == 8, availability, false))
                            .unwrap();
                    assert!(!layout.wait());
                    assert_eq!(layout.bytes(), bytes as u64);
                    let mut expected = [0xa7; 192];
                    let mut copied = expected;
                    let mut host = Output(expected);
                    let slots = std::array::from_fn::<_, 4, _>(|i| {
                        (mask & (1 << i) != 0).then_some(ticks[i])
                    });
                    let start = width;
                    let data = host.0[start..].as_mut_ptr().cast();
                    assert!(
                        layout
                            .check_copy(start as u64, (start + bytes) as u64)
                            .is_ok()
                    );
                    assert!(
                        layout
                            .check_copy(start as u64, (start + bytes - 1) as u64)
                            .is_err()
                    );
                    for (index, &value) in slots.iter().enumerate() {
                        let offset = start + index * stride;
                        if let Some(tick) = value {
                            word(&mut expected[offset..], width, tick);
                        }
                        if availability {
                            word(
                                &mut expected[offset + width..],
                                width,
                                u64::from(value.is_some()),
                            );
                        }
                        if let Some(row) = layout.row(index as u32, value).unwrap() {
                            let pos = start + row.offset as usize;
                            let len = row.bytes().len();
                            assert_eq!(pos, offset + usize::from(value.is_none()) * width);
                            assert_eq!(len, if value.is_some() { record } else { width });
                            copied[pos..pos + len].copy_from_slice(row.bytes());
                        } else {
                            assert!(!availability && value.is_none());
                        }
                    }
                    let result = unsafe { layout.write_host(data, bytes, &slots) };
                    assert_eq!(
                        result,
                        if mask == 15 {
                            Ok(())
                        } else {
                            Err(vk::Result::NOT_READY)
                        }
                    );
                    assert_eq!(host.0, expected);
                    assert_eq!(copied, expected);
                }
            }
        }
    }
}

#[test]
fn ready_and_missing_zero_are_distinct_even_with_an_uninitialized_destination() {
    let layout = Layout::new(3, 24, Flags::TYPE_64 | Flags::WITH_AVAILABILITY).unwrap();
    let mut dst = [MaybeUninit::<u64>::uninit(); 8];
    let status = unsafe {
        layout.write_host(
            dst.as_mut_ptr().cast(),
            size_of_val(&dst),
            &[Some(0), None, Some(7)],
        )
    };
    assert_eq!(status, Err(vk::Result::NOT_READY));
    // Read only the result/availability words written for the ready slots
    // and availability for the missing slot. Every other word stays uninit.
    for (i, value) in [(0, 0), (1, 1), (4, 0), (6, 7), (7, 1)] {
        assert_eq!(unsafe { dst[i].assume_init() }, value);
    }
}

#[test]
fn singleton_ignores_stride_and_wait_does_not_change_the_shape() {
    for options in [Flags::WAIT, Flags::WAIT | Flags::WITH_AVAILABILITY] {
        for stride in [0, 1, 4, 7, u64::MAX] {
            let l = Layout::new(1, stride, options | Flags::TYPE_64).unwrap();
            let paired = options.contains(Flags::WITH_AVAILABILITY);
            assert!(l.wait());
            assert_eq!(l.bytes(), if paired { 16 } else { 8 });
            let mut bytes = [0u64; 2];
            unsafe { l.write_host(bytes.as_mut_ptr().cast(), l.bytes() as usize, &[Some(456)]) }
                .unwrap();
            assert_eq!(bytes, [456, u64::from(paired)]);
            assert!(l.row(1, Some(1)).is_err());
        }
    }
}

#[test]
fn no_queries_need_no_record_but_output_arguments_are_still_checked() {
    let l = Layout::new(0, u64::MAX, Flags::WITH_AVAILABILITY).unwrap();
    let mut dst = [0x1111u32; 2];
    let p = dst.as_mut_ptr().cast();
    assert_eq!(l.bytes(), 0);
    assert_eq!(unsafe { l.write_host(p, 1, &[]) }, Ok(()));
    assert_eq!(dst, [0x1111; 2]);
    assert!(l.row(0, None).is_err());
    assert!(l.check_host(p, 0).is_err());
    assert!(l.check_host(ptr::null_mut(), 1).is_err());
    assert!(l.check_copy(4, 4).is_err());
    assert_eq!(l.check_copy(4, 5), Ok(()));
}

#[test]
fn validate_entire_output_before_the_first_write() {
    for width in [4usize, 8] {
        let l = Layout::new(2, 24, flags(width == 8, true, false)).unwrap();
        let mut bytes = Output([0x46; 192]);
        let ptr = bytes.0.as_mut_ptr().cast::<c_void>();
        let size = l.bytes() as usize;
        let slots = [Some(0), Some(1)];
        assert_eq!(unsafe { l.write_host(ptr, size - 1, &slots) }, Err(INVALID));
        assert_eq!(
            unsafe { l.write_host(ptr, size, &slots[..1]) },
            Err(INVALID)
        );
        assert_eq!(unsafe { l.write_host(ptr, size, &[None; 3]) }, Err(INVALID));
        assert_eq!(bytes.0, [0x46; 192]);
        assert!(l.check_host(ptr::null_mut(), size).is_err());
        assert!(l.check_host(ptr, usize::MAX).is_err());
        let near_end = ptr::without_provenance_mut(usize::MAX - (width - 1));
        assert!(l.check_host(near_end, size).is_err());
        for delta in 1..width {
            assert!(l.check_host(ptr.wrapping_byte_add(delta), size).is_err());
            assert!(l.check_copy(delta as u64, 192).is_err());
        }
        assert!(l.check_copy(u64::MAX - 7, u64::MAX).is_err());
    }
}

#[test]
fn reject_partial_status_unknown_flags_short_rows_and_arithmetic_overflow() {
    for bit in 3..32 {
        let invalid = Flags::from_raw(1 << bit);
        assert!(Layout::new(0, 0, invalid).is_err());
        assert!(Layout::new(2, 32, invalid | Flags::WAIT).is_err());
    }
    for width in [4, 8] {
        for paired in [false, true] {
            let f = flags(width == 8, paired, false);
            let minimum = width * (1 + u64::from(paired));
            for stride in 0..=25 {
                assert_eq!(
                    Layout::new(2, stride, f).is_ok(),
                    stride >= minimum && stride.is_multiple_of(width)
                );
            }
        }
    }
    assert!(Layout::new(2, u64::MAX - 7, Flags::TYPE_64).is_err());
    assert!(Layout::new(3, 1 << 63, Flags::TYPE_64).is_err());
    assert!(Layout::new(u32::MAX, 1 << 40, Flags::empty()).is_err());
    let large = Layout::new(u32::MAX, 16, Flags::TYPE_64 | Flags::WITH_AVAILABILITY).unwrap();
    assert_eq!(large.bytes(), 16 * u64::from(u32::MAX));
    let last = large.row(u32::MAX - 1, None).unwrap().unwrap();
    assert_eq!(last.offset, large.bytes() - 8);
    assert_eq!(last.bytes(), [0; 8]);
}
