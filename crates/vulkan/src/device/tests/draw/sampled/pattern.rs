//! Known block endpoints and an independent normalized color oracle.
//! Sampling expectations always come from the original block endpoints.
//! For the separate decoded path the CPU output also becomes the exact
//! byte reference for an uncompressed Vulkan transfer round trip.
use super::*;

pub(super) const GUARD: u8 = 0xa5;
pub(super) const BASE: [u32; 2] = [9, 5];
pub(super) const VERTEX: u64 = 1024;
pub(super) const INDEX: u64 = 1200;
pub(super) const SIZE: usize = 2048;
const OUT: usize = 512;
const STRIDE: usize = 768;
const SENTINEL: u8 = 0x37;

const FOOTPRINTS: [(usize, usize); 14] = [
    (4, 4),
    (5, 4),
    (5, 5),
    (6, 5),
    (6, 6),
    (8, 5),
    (8, 6),
    (8, 8),
    (10, 5),
    (10, 6),
    (10, 8),
    (10, 10),
    (12, 10),
    (12, 12),
];

pub(super) fn formats() -> Vec<F> {
    let mut list = vec![
        F::R8G8B8A8_UNORM,
        F::R8G8B8A8_SRGB,
        F::B8G8R8A8_UNORM,
        F::B8G8R8A8_SRGB,
    ];
    list.extend((F::BC1_RGB_UNORM_BLOCK.as_raw()..=F::BC5_SNORM_BLOCK.as_raw()).map(F::from_raw));
    list.extend(
        (F::ETC2_R8G8B8_UNORM_BLOCK.as_raw()..=F::ASTC_12X12_SRGB_BLOCK.as_raw()).map(F::from_raw),
    );
    list
}
pub(super) fn label(f: F) -> String {
    match f {
        F::R8G8B8A8_UNORM => "RGBA8".into(),
        F::R8G8B8A8_SRGB => "SRGBA8".into(),
        F::B8G8R8A8_UNORM => "BGRA8".into(),
        F::B8G8R8A8_SRGB => "SBGRA8".into(),
        _ => format!("VkFormat({})", f.as_raw()),
    }
}
pub(super) fn signed(f: F) -> bool {
    matches!(
        f,
        F::BC4_SNORM_BLOCK
            | F::BC5_SNORM_BLOCK
            | F::EAC_R11_SNORM_BLOCK
            | F::EAC_R11G11_SNORM_BLOCK
            | F::R16_SNORM
            | F::R16G16_SNORM
    )
}
fn srgb(f: F) -> bool {
    matches!(
        f,
        F::R8G8B8A8_SRGB
            | F::B8G8R8A8_SRGB
            | F::BC1_RGB_SRGB_BLOCK
            | F::BC1_RGBA_SRGB_BLOCK
            | F::BC2_SRGB_BLOCK
            | F::BC3_SRGB_BLOCK
            | F::ETC2_R8G8B8_SRGB_BLOCK
            | F::ETC2_R8G8B8A1_SRGB_BLOCK
            | F::ETC2_R8G8B8A8_SRGB_BLOCK
    ) || f.as_raw() >= F::ASTC_4X4_UNORM_BLOCK.as_raw() && f.as_raw() % 2 == 0
}
fn block(f: F) -> (usize, usize, usize) {
    match f {
        F::R8G8B8A8_UNORM | F::R8G8B8A8_SRGB | F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB => (1, 1, 4),
        F::BC1_RGB_UNORM_BLOCK
        | F::BC1_RGB_SRGB_BLOCK
        | F::BC1_RGBA_UNORM_BLOCK
        | F::BC1_RGBA_SRGB_BLOCK
        | F::BC4_UNORM_BLOCK
        | F::BC4_SNORM_BLOCK
        | F::ETC2_R8G8B8_UNORM_BLOCK
        | F::ETC2_R8G8B8_SRGB_BLOCK
        | F::ETC2_R8G8B8A1_UNORM_BLOCK
        | F::ETC2_R8G8B8A1_SRGB_BLOCK
        | F::EAC_R11_UNORM_BLOCK
        | F::EAC_R11_SNORM_BLOCK => (4, 4, 8),
        _ if f.as_raw() >= F::ASTC_4X4_UNORM_BLOCK.as_raw() => {
            let (x, y) = FOOTPRINTS[(f.as_raw() - F::ASTC_4X4_UNORM_BLOCK.as_raw()) as usize / 2];
            (x, y, 16)
        }
        _ => (4, 4, 16),
    }
}

fn color(f: F, mip: usize, x: usize, y: usize) -> ([u8; 16], [f32; 4]) {
    let mut bytes = [0; 16];
    let mut rgba = [0., 0., 0., 1.];
    let seed = (19 * x + 41 * y + 91 * mip) as u8;
    let base = [17, 53, 93, 131].map(|v| seed.wrapping_add(v));
    match f {
        F::R8G8B8A8_UNORM | F::R8G8B8A8_SRGB | F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB => {
            bytes[..4].copy_from_slice(&base);
            if matches!(f, F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB) {
                bytes.swap(0, 2);
            }
            rgba = base.map(|n| n as f32 / 255.);
        }
        F::BC1_RGB_UNORM_BLOCK
        | F::BC1_RGB_SRGB_BLOCK
        | F::BC1_RGBA_UNORM_BLOCK
        | F::BC1_RGBA_SRGB_BLOCK
        | F::BC2_UNORM_BLOCK
        | F::BC2_SRGB_BLOCK
        | F::BC3_UNORM_BLOCK
        | F::BC3_SRGB_BLOCK => {
            // All color selectors are zero, so only endpoint zero matters.
            let [r, g, b, _] = base.map(u16::from);
            let bits = (r >> 3) << 11 | (g >> 2) << 5 | (b >> 3);
            let offset = if block(f).2 == 16 { 8 } else { 0 };
            bytes[offset..offset + 2].copy_from_slice(&bits.to_le_bytes());
            rgba = [
                (r >> 3) as f32 / 31.,
                (g >> 2) as f32 / 63.,
                (b >> 3) as f32 / 31.,
                1.,
            ];
            if matches!(f, F::BC2_UNORM_BLOCK | F::BC2_SRGB_BLOCK) {
                bytes[..8].fill(0x99);
                rgba[3] = 9. / 15.;
            } else if offset == 8 {
                bytes[0] = 137;
                rgba[3] = 137. / 255.;
            }
        }
        F::BC4_UNORM_BLOCK
        | F::BC4_SNORM_BLOCK
        | F::BC5_UNORM_BLOCK
        | F::BC5_SNORM_BLOCK
        | F::EAC_R11_UNORM_BLOCK
        | F::EAC_R11_SNORM_BLOCK
        | F::EAC_R11G11_UNORM_BLOCK
        | F::EAC_R11G11_SNORM_BLOCK => {
            let eac = f.as_raw() >= F::EAC_R11_UNORM_BLOCK.as_raw();
            for i in 0..block(f).2 / 8 {
                let a = i32::from(base[i]) - if signed(f) { 111 } else { 0 };
                bytes[i * 8] = a as u8;
                // EAC table 0, selector 0, unit scale -> -3.
                rgba[i] = match (signed(f), eac) {
                    (true, true) => (8 * a - 3) as f32 / 1023.,
                    (false, true) => (8 * a + 1) as f32 / 2047.,
                    (true, false) => a as f32 / 127.,
                    (false, false) => a as f32 / 255.,
                };
            }
        }
        F::ETC2_R8G8B8_UNORM_BLOCK
        | F::ETC2_R8G8B8_SRGB_BLOCK
        | F::ETC2_R8G8B8A1_UNORM_BLOCK
        | F::ETC2_R8G8B8A1_SRGB_BLOCK
        | F::ETC2_R8G8B8A8_UNORM_BLOCK
        | F::ETC2_R8G8B8A8_SRGB_BLOCK => {
            let alpha1 = matches!(
                f,
                F::ETC2_R8G8B8A1_UNORM_BLOCK | F::ETC2_R8G8B8A1_SRGB_BLOCK
            );
            let offset = if block(f).2 == 16 { 8 } else { 0 };
            if offset != 0 {
                bytes[0] = 137;
                rgba[3] = 137. / 255.;
            }
            // Both subblocks use the same base and modifier +2. For A1
            // encode opaque differential mode with zero color deltas.
            if alpha1 {
                bytes[offset + 3] = 2;
            }
            for i in 0..3 {
                let v = base[i];
                bytes[offset + i] = if alpha1 { v & 0xf8 } else { (v >> 4) * 17 };
                let expanded = if alpha1 {
                    v & 0xf8 | v >> 5
                } else {
                    (v >> 4) * 17
                };
                rgba[i] = expanded.saturating_add(2) as f32 / 255.;
            }
        }
        _ => {
            bytes[..8].copy_from_slice(&0xffff_ffff_ffff_fdfcu64.to_le_bytes());
            for i in 0..4 {
                bytes[8 + 2 * i..10 + 2 * i]
                    .copy_from_slice(&(u16::from(base[i]) * 257).to_le_bytes());
            }
            rgba = base.map(|v| v as f32 / 255.);
        }
    }
    if srgb(f) {
        for v in &mut rgba[..3] {
            *v = if *v <= 0.04045 {
                *v / 12.92
            } else {
                ((*v + 0.055) / 1.055).powf(2.4)
            };
        }
    }
    (bytes, rgba)
}

fn regions(f: F) -> [vk::BufferImageCopy; 2] {
    let (w, _, _) = block(f);
    [0, 1].map(|i| {
        let [x, y] = BASE.map(|n| n >> i);
        vk::BufferImageCopy::default()
            .image_subresource(layer(i))
            .image_extent(vk::Extent3D {
                width: x,
                height: y,
                depth: 1,
            })
            .buffer_offset(if i == 0 { 64 } else { 384 })
            .buffer_row_length((x.div_ceil(w as u32) + 1) * w as u32)
    })
}
pub(super) fn dst_region(i: usize) -> vk::BufferImageCopy {
    vk::BufferImageCopy::default()
        .image_subresource(layer(0))
        .image_extent(vk::Extent3D {
            width: 16,
            height: 8,
            depth: 1,
        })
        .buffer_offset((OUT + i * STRIDE) as u64)
        .buffer_row_length(20)
}
fn raw(f: F, dst: &mut [u8]) {
    let (bw, bh, b) = block(f);
    for (m, r) in regions(f).into_iter().enumerate() {
        let row = (r.buffer_row_length as usize / bw) * b;
        for y in 0..(r.image_extent.height as usize).div_ceil(bh) {
            for x in 0..(r.image_extent.width as usize).div_ceil(bw) {
                let at = r.buffer_offset as usize + y * row + x * b;
                dst[at..at + b].copy_from_slice(&color(f, m, x, y).0[..b]);
            }
        }
    }
}
pub(super) struct Source {
    original: F,
    pub format: F,
    pub levels: [vk::BufferImageCopy; 2],
    upload: [u8; SIZE],
    readback: [u8; SIZE],
}

impl Source {
    pub fn direct(f: F) -> Self {
        let mut upload = [SENTINEL; SIZE];
        let mut readback = [GUARD; SIZE];
        raw(f, &mut upload);
        raw(f, &mut readback);
        Self {
            original: f,
            format: f,
            levels: regions(f),
            upload,
            readback,
        }
    }

    pub fn decoded(f: F) -> Self {
        use g31_bifrost::texture::Format;
        let Some((Format::Block(compression), gamma)) =
            g31_blocks::vulkan_format(f.as_raw() as u32)
        else {
            panic!("missing block format {}", label(f))
        };
        let (bw, bh, b) = block(f);
        assert_eq!(compression.dimensions(), [bw as u32, bh as u32]);
        assert_eq!(compression.block_bytes(), b as u32);
        assert_eq!(gamma, srgb(f));
        let target = g31_blocks::decoded_format(compression, gamma).unwrap();
        let format = match (target, gamma) {
            (Format::Rgba8, false) => F::R8G8B8A8_UNORM,
            (Format::Rgba8, true) => F::R8G8B8A8_SRGB,
            (Format::R16Unorm, false) => F::R16_UNORM,
            (Format::R16Snorm, false) => F::R16_SNORM,
            (Format::Rg16Unorm, false) => F::R16G16_UNORM,
            (Format::Rg16Snorm, false) => F::R16G16_SNORM,
            (Format::Rgba16Float, false) => F::R16G16B16A16_SFLOAT,
            _ => panic!("unexpected {target:?}, srgb={gamma}"),
        };
        assert_eq!(signed(f), signed(format));
        let source = Self::direct(f);
        let mut upload = [SENTINEL; SIZE];
        let mut readback = [GUARD; SIZE];
        let mut levels = source.levels;
        for (m, level) in levels.iter_mut().enumerate() {
            let size = [level.image_extent.width, level.image_extent.height];
            let [w, h] = size.map(|v| v as usize);
            let active = w.div_ceil(bw) * b;
            let pitch = level.buffer_row_length as usize / bw * b;
            let packed: Vec<_> = (0..h.div_ceil(bh))
                .flat_map(|y| {
                    let at = level.buffer_offset as usize + y * pitch;
                    source.upload[at..at + active].iter().copied()
                })
                .collect();
            let mut pixels = vec![0; target.level_bytes(size).unwrap()];
            assert_eq!(
                g31_blocks::decode(compression, gamma, size, &packed, &mut pixels),
                Ok(target)
            );
            // Reserve 400 bytes for five padded RGBA16F rows, then 80 for
            // the two mip rows. Both spans end before the first target.
            level.buffer_offset = if m == 0 { 16 } else { 416 };
            level.buffer_row_length = size[0] + 1;
            let cpp = target.block_bytes() as usize;
            for (y, row) in pixels.chunks_exact(w * cpp).enumerate() {
                let at = level.buffer_offset as usize + y * (w + 1) * cpp;
                let end = at + row.len();
                assert!(end <= if m == 0 { 416 } else { OUT });
                upload[at..end].copy_from_slice(row);
                readback[at..end].copy_from_slice(row);
            }
        }
        Self {
            original: f,
            format,
            levels,
            upload,
            readback,
        }
    }
    pub fn upload(&self, blit: bool) -> [u8; SIZE] {
        let mut data = self.upload;
        if !blit {
            for (i, x) in [-1.0f32, -1., 3., -1., -1., 3.].into_iter().enumerate() {
                let at = VERTEX as usize + i * 4;
                data[at..at + 4].copy_from_slice(&x.to_le_bytes());
            }
        }
        data
    }
}
// Vertex zero and index zero are deliberately skipped. Replaying this
// command selects either a fullscreen triangle or one covering x >= 8.
// Both bound views fetch the same vertices through different base values.
pub(super) fn triangles(data: &mut [u8; SIZE]) {
    for (i, x) in [-1.0f32, -1., 3., -1., -1., 3., 0., -1., 4., -1., 0., 3.]
        .into_iter()
        .enumerate()
    {
        let at = VERTEX as usize + 8 + i * 4;
        data[at..at + 4].copy_from_slice(&x.to_le_bytes());
    }
    data[INDEX as usize..INDEX as usize + 14].fill(0xff);
}
pub(super) fn change_indices(data: &mut [u8; SIZE], narrow: bool) -> std::ops::Range<usize> {
    let start = INDEX as usize + 2;
    for (i, v) in [3u16, 4, 5, 0, 1, 2].into_iter().enumerate() {
        let at = start + i * 2;
        data[at..at + 2].copy_from_slice(&(v + if narrow { 3 } else { 0 }).to_le_bytes());
    }
    start..start + 12
}

fn expect(f: F, blit: bool, mip: usize, x: usize, y: usize) -> [u8; 4] {
    let (bw, bh, _) = block(f);
    let get = |a: usize, b: usize| color(f, mip, a / bw, b / bh).1;
    let mut rgba = if blit {
        if !(1..15).contains(&x) || !(1..7).contains(&y) {
            return [SENTINEL; 4];
        }
        get((29 - 2 * x) * 9 / 28, (13 - 2 * y) * 5 / 12)
    } else if mip == 0 {
        get((2 * x + 1) * 9 / 32, (2 * y + 1) * 5 / 16)
    } else {
        // A 4x2 image through the single-level view. Interpolate in
        // linear light at exact fragment centers with edge clamping.
        let u = ((x as f32 + 0.5) * 0.25 - 0.5).clamp(0., 3.);
        let v = ((y as f32 + 0.5) * 0.25 - 0.5).clamp(0., 1.);
        let a = u.floor() as usize;
        let b = (a + 1).min(3);
        std::array::from_fn(|c| {
            let sample = |row| get(a, row)[c] * (1. - u.fract()) + get(b, row)[c] * u.fract();
            sample(0) * (1. - v) + sample(1) * v
        })
    };
    if !blit && signed(f) {
        rgba = rgba.map(|v| 0.5 * v + 0.5);
    }
    rgba.map(|v| (v.clamp(0., 1.) * 255.).round() as u8)
}

fn partial_pixel(
    f: F,
    mip: usize,
    x: usize,
    y: usize,
    dynamic: bool,
    narrow: bool,
) -> ([u8; 4], u8) {
    if !(2..14).contains(&x) || !(1..7).contains(&y) {
        return ([SENTINEL; 4], 0);
    }
    let interval = if dynamic { 3..13 } else { 4..12 };
    if !interval.contains(&x) || !(2..6).contains(&y) || narrow && x < 8 {
        return ([0, 255, 0, 255], 0);
    }
    // The original normalized pixel center moves by BaseVertex / 16 and
    // BaseInstance / 8. DrawID is zero for both direct indexed draws.
    let (u, v) = if mip == 0 {
        (x - 2, y + 1)
    } else {
        (x + 1, y + 2)
    };
    (expect(f, false, mip, u, v), if mip == 0 { 0 } else { 2 })
}

pub(super) fn verify(source: &Source, blit: bool, read: &[u8], partial: Option<(bool, bool)>) {
    let f = source.original;
    let mut bytes = source.readback;
    for m in 0..if blit { 1 } else { 2 } {
        for y in 0..8 {
            for x in 0..16 {
                let offset = OUT + m * STRIDE + 80 * y + 4 * x;
                let observed = &read[offset..offset + 4];
                // Nearest sampling from an uncompressed UNORM source
                // preserves its components. Block interpolation and sRGB
                // conversion permit small implementation-specific rounding.
                let exact = (m == 0 && matches!(f, F::R8G8B8A8_UNORM | F::B8G8R8A8_UNORM))
                    || blit && (!(1..15).contains(&x) || !(1..7).contains(&y));
                let default_tolerance = if exact {
                    0
                } else if srgb(f) {
                    3
                } else {
                    2
                };
                let (expected, tolerance) = match partial {
                    Some((dynamic, narrow)) => partial_pixel(f, m, x, y, dynamic, narrow),
                    None => (expect(f, blit, m, x, y), default_tolerance),
                };
                assert!(
                    observed
                        .iter()
                        .zip(expected)
                        .all(|(&a, b)| a.abs_diff(b) <= tolerance),
                    "{} blit={blit} partial={partial:?} mip={m} ({x},{y}): observed {observed:?}, expected {expected:?}",
                    label(f)
                );
                bytes[offset..offset + 4].copy_from_slice(observed);
            }
        }
    }
    assert!(
        bytes == read,
        "{} raw levels, padding or readback guards changed at {:?}",
        label(f),
        bytes.iter().zip(read).position(|(a, b)| a != b)
    );
}

#[test]
fn decoded_views_preserve_the_required_precision_and_mip_padding() {
    let mut total = 0;
    for f in formats() {
        let (target, bytes) = match f.as_raw() {
            131 | 133 | 135 | 137 | 147 | 149 | 151 => (F::R8G8B8A8_UNORM, 4),
            132 | 134 | 136 | 138 | 148 | 150 | 152 => (F::R8G8B8A8_SRGB, 4),
            139 | 153 => (F::R16_UNORM, 2),
            140 | 154 => (F::R16_SNORM, 2),
            141 | 155 => (F::R16G16_UNORM, 4),
            142 | 156 => (F::R16G16_SNORM, 4),
            157..=184 if srgb(f) => (F::R8G8B8A8_SRGB, 4),
            157..=184 => (F::R16G16B16A16_SFLOAT, 8),
            _ => continue,
        };
        let source = Source::decoded(f);
        assert_eq!(source.format.as_raw(), target.as_raw(), "{}", label(f));
        for (mip, area) in source.levels.iter().enumerate() {
            let (w, h) = (9 >> mip, 5 >> mip);
            let pitch = (w + 1) * bytes;
            for y in 0..h {
                let start = area.buffer_offset as usize + y * pitch;
                let end = start + w * bytes;
                assert_eq!(source.upload[start..end], source.readback[start..end]);
                assert!(
                    source.upload[end..end + bytes]
                        .iter()
                        .all(|&b| b == SENTINEL)
                );
                assert!(
                    source.readback[end..end + bytes]
                        .iter()
                        .all(|&b| b == GUARD)
                );
            }
        }
        total += 1;
    }
    assert_eq!(total, 50);
}

#[test]
fn reference_covers_block_edges_signed_data_and_color_spaces() {
    let list = formats();
    assert_eq!(list.len(), 54);
    for f in list {
        let source = Source::direct(f).upload(false);
        let [first, second] = regions(f);
        assert_eq!(first.buffer_offset, 64);
        assert_eq!(second.buffer_offset, 384);
        let (bw, bh, b) = block(f);
        for (m, area) in [first, second].into_iter().enumerate() {
            let columns = (area.image_extent.width as usize).div_ceil(bw);
            let rows = (area.image_extent.height as usize).div_ceil(bh);
            assert_eq!(area.buffer_row_length as usize, (columns + 1) * bw);
            for y in 0..rows {
                let start = area.buffer_offset as usize + y * (columns + 1) * b;
                let end = start + columns * b;
                assert!(source[end..end + b].iter().all(|&x| x == SENTINEL));
                assert!(end + b <= if m == 0 { 384 } else { OUT });
            }
        }
        assert_ne!(expect(f, false, 0, 0, 0), expect(f, false, 1, 0, 0));
        assert_eq!(expect(f, true, 0, 0, 0), [SENTINEL; 4]);
    }
    let rgba = F::R8G8B8A8_UNORM;
    assert_eq!(expect(rgba, false, 0, 0, 0), [17, 53, 93, 131]);
    assert_eq!(expect(F::R8G8B8A8_SRGB, false, 0, 0, 0), [1, 9, 28, 131]);
    assert_eq!(
        expect(F::BC5_SNORM_BLOCK, false, 0, 0, 0),
        [33, 69, 128, 255]
    );
    assert_eq!(expect(rgba, false, 1, 4, 1), [120, 156, 196, 234]);
    assert_eq!(expect(rgba, true, 0, 1, 1), [77, 113, 153, 191]);
    assert_eq!(expect(rgba, true, 0, 14, 6), [17, 53, 93, 131]);
}

#[test]
fn partial_replay_changes_only_the_indices_and_half_the_visible_pixels() {
    for format in [F::R8G8B8A8_UNORM, F::B8G8R8A8_UNORM] {
        let mut data = Source::direct(format).upload(false);
        triangles(&mut data);
        let mut first = None;
        for narrow in [false, true, false] {
            let updated = change_indices(&mut data, narrow);
            assert_eq!(updated, 1202..1214);
            assert_eq!(&data[1200..1202], &[255, 255]);
            assert!(data[1280..].iter().all(|&b| b == SENTINEL));
            if let Some(ref initial) = first {
                assert_eq!(data == *initial, !narrow);
            } else {
                first = Some(data);
            }
        }
        for (dynamic, n) in [(false, 16), (true, 20)] {
            for mip in [0, 1] {
                let mut changed = 0;
                let mut displaced = 0;
                for y in 0..8 {
                    for x in 0..16 {
                        let (a, tol) = partial_pixel(format, mip, x, y, dynamic, false);
                        let (b, _) = partial_pixel(format, mip, x, y, dynamic, true);
                        if a != b {
                            assert_eq!(b, [0, 255, 0, 255]);
                            changed += 1;
                            let unshifted = expect(format, false, mip, x, y);
                            if a.into_iter()
                                .zip(unshifted)
                                .any(|(a, b)| a.abs_diff(b) > tol)
                            {
                                displaced += 1;
                            }
                        }
                    }
                }
                assert_eq!(changed, n);
                assert!(displaced > 0);
            }
        }
    }
}
