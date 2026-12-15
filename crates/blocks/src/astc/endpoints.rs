//! LDR endpoint modes from the Khronos Data Format specification.
type Color = [i32; 4];

fn pair(base: i32, offset: i32) -> (i32, i32) {
    let base = (base >> 1) | (offset & 128);
    let delta = ((offset >> 1) & 63) ^ 32;
    (base, base + delta - 32)
}

fn contract([r, g, b, a]: Color) -> Color {
    [(r + b) >> 1, (g + b) >> 1, b, a]
}
pub(super) fn endpoints(mode: u32, raw: &[u8]) -> Option<[[u8; 4]; 2]> {
    let v = |i: usize| i32::from(raw[i]);
    let pair = match mode {
        0 | 1 | 4 | 5 => {
            let (l, h, a, b) = match mode {
                0 => (v(0), v(1), 255, 255),
                1 => {
                    let l = (v(0) >> 2) | (v(1) & 192);
                    (l, l + (v(1) & 63), 255, 255)
                }
                4 => (v(0), v(1), v(2), v(3)),
                _ => {
                    let (l, h) = pair(v(0), v(1));
                    let (a, b) = pair(v(2), v(3));
                    (l, h, a, b)
                }
            };
            [[l, l, l, a], [h, h, h, b]]
        }
        6 | 10 => {
            let mut end = [v(0), v(1), v(2), 255];
            let mut start = end.map(|x| (x * v(3)) >> 8);
            (start[3], end[3]) = if mode == 6 { (255, 255) } else { (v(4), v(5)) };
            [start, end]
        }
        8 | 9 | 12 | 13 => {
            let mut a = [255; 4];
            let mut b = a;
            for i in 0..if mode >= 12 { 4 } else { 3 } {
                let x = v(2 * i);
                let y = v(2 * i + 1);
                (a[i], b[i]) = if mode & 1 == 0 { (x, y) } else { pair(x, y) };
            }
            if a[..3].iter().sum::<i32>() > b[..3].iter().sum::<i32>() {
                [contract(b), contract(a)]
            } else {
                [a, b]
            }
        }
        _ => return None, // An HDR partition returns the LDR error color.
    };
    Some(pair.map(|c| c.map(|x| x.clamp(0, 255) as u8)))
}
