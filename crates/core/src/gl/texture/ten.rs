//! Texels with ten bits for red, green and blue, from the lowest one on, and two
//! for alpha.

/// The largest number of each component.
pub(super) const MOST: [u32; 4] = [1023, 1023, 1023, 3];

pub(super) const fn split(texel: u32) -> [u32; 4] {
    [
        texel & 1023,
        texel >> 10 & 1023,
        texel >> 20 & 1023,
        texel >> 30,
    ]
}

/// None of the components may be larger than it can be.
pub(super) const fn join([r, g, b, a]: [u32; 4]) -> u32 {
    r | g << 10 | b << 20 | a << 30
}

/// The average of texels with weights, whose sum is `all`.
pub(super) fn average(texels: impl Iterator<Item = (u32, u64)>, all: u64) -> u32 {
    let mut sums = [0u64; 4];
    for (texel, weight) in texels {
        for (sum, part) in sums.iter_mut().zip(split(texel)) {
            *sum += u64::from(part) * weight;
        }
    }
    join(sums.map(|sum| ((sum + all / 2) / all) as u32))
}

#[test]
fn averages_keep_the_components_apart() {
    let texels = [
        [1023, 0, 512, 3],
        [1023, 1, 513, 0],
        [0, 1, 514, 3],
        [1, 0, 515, 3],
    ];
    assert_eq!(texels.map(join).map(split), texels);
    let equal = texels.map(|v| (join(v), 1));
    // 2047 / 4, 2 / 4, 2054 / 4 and 9 / 4, halves go up.
    assert_eq!(split(average(equal.into_iter(), 4)), [512, 1, 514, 2]);
    let one = [(join([7, 1023, 0, 3]), 5), (0, 0)];
    assert_eq!(split(average(one.into_iter(), 5)), [7, 1023, 0, 3]);
}
