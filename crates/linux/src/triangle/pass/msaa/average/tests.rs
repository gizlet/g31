//! Compare the shader and native resolve with independent source and output
//! guards. The board-only test uploads its inputs and reads the result only
//! after each fence. Neither resolve path maps the image data.
use super::*;
use std::time::Duration;

const WIDTH: usize = 61;
const HEIGHT: usize = 17;
const SOURCE_STRIDE: usize = 320;
const DST_STRIDE: usize = 256;
const START: usize = 128;
const OUT: usize = 64;
const GUARD: u8 = 0x9d;

// Cycle through all 1,021 possible sums for every channel independently.
// Rotate the contributing lanes to expose repeated or missing samples.
fn channels(pixel: usize, channel: usize) -> [u8; 4] {
    let sum = (pixel + channel * 251) % 1021;
    std::array::from_fn(|sample| {
        let slot = (sample + pixel + channel) % 4;
        sum.saturating_sub(slot * 255).min(255) as u8
    })
}

#[test]
fn four_plane_unorm_rounding_controls_cover_every_sum_and_alpha() {
    for channel in 0..4 {
        let mut sums = [false; 1021];
        let mut ties = 0;
        for pixel in 0..1021 {
            let values = channels(pixel, channel);
            let sum = values.into_iter().map(usize::from).sum::<usize>();
            sums[sum] = true;
            let [a, b, c, d] = values.map(|v| f32::from(v) / 255.);
            let average = ((a + b) + (c + d)) * 0.25;
            let byte = (average * 255.).round_ties_even() as usize;
            if sum % 4 == 2 {
                ties += 1;
                assert!(byte == sum / 4 || byte == sum / 4 + 1);
            } else {
                assert_eq!(byte, (sum + 2) / 4);
            }
        }
        assert!(sums.into_iter().all(|seen| seen));
        assert_eq!(ties, 255);
    }
}

#[test]
fn full_color_resolve_rejects_aliases_and_short_planes_before_submission() {
    use crate::{Buffer, submit::faults::fixture};
    let device = fixture();
    let a = Buffer::retirement_fixture_at(&device, 11);
    let b = Buffer::retirement_fixture_at(&device, 12);
    let src = ColorAttachment {
        buffer: &a,
        size: [16; 2],
        stride: 64,
        bgra: false,
    };
    let dst = ColorAttachment { buffer: &b, ..src };
    let (shader, layers) = device.color_resolve_inputs(src, 0).unwrap();
    assert_eq!(layers, [0, 1024, 2048, 3072]);
    assert_eq!(shader.sampler_count(), 4);
    assert!(device.color_resolve_inputs(src, 64).is_err());
    assert!(device.color_resolve_inputs(src, 1).is_err());
    assert!(
        device
            .color_resolve_inputs(ColorAttachment { bgra: true, ..src }, 0)
            .is_err()
    );
    for (offset, target, to) in [
        (0, src, 0),
        (64, dst, 0),
        (1, dst, 0),
        (0, dst, 4096),
        (0, dst, u64::MAX),
    ] {
        let result = device.resolve_color_planes4(src, offset, target, to, &[]);
        assert!(matches!(result, Err(e) if e.kind() == io::ErrorKind::InvalidInput));
    }
    assert!(!a.image_failed() && !b.image_failed());
    a.begin_image_write(None).unwrap().complete();
    b.begin_image_write(None).unwrap().complete();
}

#[test]
#[ignore = "requires an explicit G31_RENDER_NODE on a Mali-G31 board"]
fn compare_native_and_four_fetch_resolve_on_board() -> io::Result<()> {
    let node = std::env::var_os("G31_RENDER_NODE").ok_or_else(|| invalid("missing render node"))?;
    let device = Device::open(node)?;
    let mut saved = vec![GUARD; START + 4 * SOURCE_STRIDE * HEIGHT + 64];
    for pixel in 0..WIDTH * HEIGHT {
        for channel in 0..4 {
            for (plane, byte) in channels(pixel, channel).into_iter().enumerate() {
                let row = plane * HEIGHT + pixel / WIDTH;
                saved[START + row * SOURCE_STRIDE + 4 * (pixel % WIDTH) + channel] = byte;
            }
        }
    }
    let source = device.allocate(saved.len() as u32, MemoryKind::Data)?;
    source.write(0, &saved)?;
    let input = ColorAttachment {
        buffer: &source,
        size: [WIDTH as u32, HEIGHT as u32],
        stride: SOURCE_STRIDE as u32,
        bgra: false,
    };
    let source_lease = source.image_read()?;
    let compare = |program: Option<&Program>| -> io::Result<Vec<u8>> {
        let mut bytes = vec![GUARD; OUT + DST_STRIDE * HEIGHT + 64];
        let target = device.allocate(bytes.len() as u32, MemoryKind::Data)?;
        target.write(0, &bytes)?;
        let dst = ColorAttachment {
            buffer: &target,
            stride: DST_STRIDE as u32,
            ..input
        };
        let writer = target.begin_image_write(None)?;
        let fence = match program {
            None => device.resolve_msaa4(input, START as u64, dst, OUT as u64, &[]),
            Some(p) => device.average_planes4(input, START as u64, dst, OUT as u64, &[], p),
        }?;
        fence.wait(Duration::from_secs(5))?;
        writer.complete();
        target.read(0, &mut bytes)?;
        let mut actual = vec![0; saved.len()];
        source.read(0, &mut actual)?;
        assert_eq!(actual, saved, "four-sample source changed");
        assert!(bytes[..OUT].iter().all(|&b| b == GUARD));
        assert!(
            bytes[OUT + DST_STRIDE * HEIGHT..]
                .iter()
                .all(|&b| b == GUARD)
        );
        let mut result = Vec::with_capacity(WIDTH * HEIGHT * 4);
        for row in bytes[OUT..].as_chunks::<DST_STRIDE>().0 {
            assert!(row[WIDTH * 4..].iter().all(|&b| b == GUARD));
            result.extend_from_slice(&row[..WIDTH * 4]);
        }
        Ok(result)
    };
    let control = compare(None)?;
    for fast in [false, true] {
        let bytes = compare(Some(&compile(fast)?))?;
        let mut tie_diffs = 0;
        let mut off_tie_diffs = 0;
        let mut max_delta = 0;
        for (i, (&native, &actual)) in control.iter().zip(&bytes).enumerate() {
            let sum = channels(i / 4, i % 4)
                .into_iter()
                .map(usize::from)
                .sum::<usize>();
            let delta = actual.abs_diff(native);
            max_delta = max_delta.max(delta);
            if delta != 0 {
                if sum % 4 == 2 {
                    tie_diffs += 1;
                } else {
                    off_tie_diffs += 1;
                }
            }
            assert!(
                delta <= 1,
                "pixel {} channel {} sum {sum} native {native} four-fetch {actual}",
                i / 4,
                i % 4
            );
            assert!(
                (usize::from(actual) * 4).abs_diff(sum) <= 2,
                "wrong rounded mean at {i}, sum {sum}, got {actual}"
            );
        }
        eprintln!(
            "four-fetch fast={fast} max_delta={max_delta} tie_diffs={tie_diffs} off_tie_diffs={off_tie_diffs}"
        );
        assert_eq!(
            off_tie_diffs, 0,
            "non-tie channel differed from native Resolve4 (fast={fast})"
        );
    }
    drop(source_lease);
    Ok(())
}
