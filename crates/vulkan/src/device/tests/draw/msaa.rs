//! Two independent color resolves from one four-sample image. Coverage is
//! evaluated at the standard 4x positions. Without sample shading the vertex
//! varying is evaluated at the center for all surviving samples of a pixel.
use super::*;

pub(in crate::device::tests) const PASSES: [(u32, bool); 2] = [(0x5, false), (0xf, true)];
const CLEAR: [u8; 4] = [0, 255, 0, 255];

pub(super) fn coverage(x: usize, y: usize, mask: u32) -> u32 {
    // In sixteenths of a pixel the corners are (32,16), (224,16),
    // (128,104). None of these four sample locations lies on an edge.
    let mut count = 0;
    for (i, (dx, dy)) in [(6, 2), (14, 6), (2, 10), (10, 14)].into_iter().enumerate() {
        let u = 16 * x as i32 + dx;
        let v = 16 * y as i32 + dy;
        if (mask & (1 << i)) != 0
            && v > 16
            && (u - 32) * 11 > (v - 16) * 12
            && (224 - u) * 11 > (v - 16) * 12
        {
            count += 1;
        }
    }
    count
}

fn resolved(x: usize, y: usize, bgra: bool, mask: u32) -> [u8; 4] {
    let color = tint(2 * x as i32 + 1, 2 * y as i32 + 1, bgra);
    let n = coverage(x, y, mask);
    std::array::from_fn(|lane| {
        ((u32::from(color[lane]) * n + u32::from(CLEAR[lane]) * (4 - n) + 2) / 4) as u8
    })
}

#[test]
fn four_sample_reference_distinguishes_selected_samples_and_clear_pixels() {
    let mut histogram = [0; 5];
    for y in 0..8 {
        for x in 0..16 {
            histogram[coverage(x, y, PASSES[1].0) as usize] += 1;
            assert_eq!(coverage(x, y, 5) + coverage(x, y, 10), coverage(x, y, 15));
            assert_eq!(resolved(x, y, false, 0), CLEAR);
        }
    }
    assert_eq!(histogram, [86, 6, 6, 0, 30]);
    assert_eq!(resolved(8, 4, false, 15), [135, 143, 64, 255]);
    assert_eq!(resolved(8, 4, false, 5), [68, 199, 32, 255]);
    assert_eq!(resolved(8, 4, true, 5), [32, 199, 68, 255]);
    assert_ne!(resolved(5, 4, false, 5), resolved(5, 4, false, 10));
}

// Independent of the Vulkan structs and the driver's final ABI. Use
// disjoint source and destination rectangles of different dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::device::tests) struct Region {
    pub src: [u32; 2],
    pub dst: [u32; 2],
    pub extent: [u32; 2],
}
pub(in crate::device::tests) const REGIONS: [Region; 2] = [
    Region {
        src: [1, 1],
        dst: [2, 3],
        extent: [6, 3],
    },
    Region {
        src: [8, 3],
        dst: [12, 6],
        extent: [7, 4],
    },
];
const DEST: [usize; 2] = [23, 13];

fn source_at(x: usize, y: usize) -> Option<(usize, usize)> {
    REGIONS.iter().find_map(|r| {
        let u = x.checked_sub(r.dst[0] as usize)?;
        let v = y.checked_sub(r.dst[1] as usize)?;
        (u < r.extent[0] as usize && v < r.extent[1] as usize)
            .then_some((r.src[0] as usize + u, r.src[1] as usize + v))
    })
}

#[test]
fn resolve_rectangles_preserve_the_gap_and_exterior() {
    let mut count = 0;
    for y in 0..DEST[1] {
        for x in 0..DEST[0] {
            if let Some((sx, sy)) = source_at(x, y) {
                assert!(sx < 16 && sy < 8);
                count += 1;
            }
        }
    }
    assert_eq!(count, 46);
    assert_eq!(source_at(2, 3), Some((1, 1)));
    assert_eq!(source_at(7, 5), Some((6, 3)));
    assert_eq!(source_at(12, 6), Some((8, 3)));
    assert_eq!(source_at(18, 9), Some((14, 6)));
    for (x, y) in [
        (1, 3),
        (2, 2),
        (8, 4),
        (7, 6),
        (11, 6),
        (12, 5),
        (19, 9),
        (18, 10),
    ] {
        assert_eq!(source_at(x, y), None);
    }
}

#[cfg(target_os = "linux")]
mod workload;
#[cfg(target_os = "linux")]
pub(in crate::device::tests) use workload::{ClipCase, Mode, exercise, exercise_attachments};

#[cfg(target_os = "linux")]
pub(super) use workload::{Image, Pixels};
