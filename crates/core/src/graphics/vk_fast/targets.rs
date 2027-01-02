//! What passes and blits write for each format of Vulkan. The formats with eight bits for
//! a channel have many ways to the GPU. All others have one, which several targets take as
//! well.
use super::*;
use g31_compiler::graphics::{Stage, compile_general_shader};
use g31_linux::{RawFormat as Raw, TargetFormat as Target, TexelClass};

/// None if no pass draws to such images.
pub(super) fn format(fmt: u32) -> Option<Target> {
    Some(match fmt {
        VK_FMT_R8G8B8A8_UNORM | VK_FMT_B8G8R8A8_UNORM | VK_FMT_A8B8G8R8_UNORM_PACK32 => {
            Target::Rgba8
        }
        VK_FMT_R8G8B8A8_SRGB | VK_FMT_B8G8R8A8_SRGB | VK_FMT_A8B8G8R8_SRGB_PACK32 => {
            Target::Srgb8Alpha8
        }
        VK_FMT_R8_UNORM => Target::R8,
        VK_FMT_R8G8_UNORM => Target::Rg8,
        VK_FMT_R5G6B5_UNORM_PACK16 => Target::Rgb565,
        VK_FMT_A1R5G5B5_UNORM_PACK16 => Target::Bgr5A1,
        VK_FMT_A2B10G10R10_UNORM_PACK32 => Target::Rgb10A2,
        VK_FMT_R16G16_SFLOAT => Target::Rg16Float,
        VK_FMT_R16G16B16A16_SFLOAT => Target::Rgba16Float,
        _ => Target::Raw(raw(fmt)?),
    })
}

/// Formats that a tile holds as they are in memory.
fn raw(fmt: u32) -> Option<Raw> {
    Some(match fmt {
        VK_FMT_R8_SNORM => Raw::R8Snorm,
        VK_FMT_R8_UINT => Raw::R8Uint,
        VK_FMT_R8_SINT => Raw::R8Sint,
        VK_FMT_R8G8_SNORM => Raw::Rg8Snorm,
        VK_FMT_R8G8_UINT => Raw::Rg8Uint,
        VK_FMT_R8G8_SINT => Raw::Rg8Sint,
        VK_FMT_R8G8B8A8_SNORM | VK_FMT_A8B8G8R8_SNORM_PACK32 => Raw::Rgba8Snorm,
        VK_FMT_R8G8B8A8_UINT | VK_FMT_A8B8G8R8_UINT_PACK32 => Raw::Rgba8Uint,
        VK_FMT_R8G8B8A8_SINT | VK_FMT_A8B8G8R8_SINT_PACK32 => Raw::Rgba8Sint,
        VK_FMT_A2B10G10R10_UINT_PACK32 => Raw::Rgb10A2Uint,
        VK_FMT_R16_UNORM => Raw::R16Unorm,
        VK_FMT_R16_SNORM => Raw::R16Snorm,
        VK_FMT_R16_UINT => Raw::R16Uint,
        VK_FMT_R16_SINT => Raw::R16Sint,
        VK_FMT_R16_SFLOAT => Raw::R16Float,
        VK_FMT_R16G16_UNORM => Raw::Rg16Unorm,
        VK_FMT_R16G16_SNORM => Raw::Rg16Snorm,
        VK_FMT_R16G16_UINT => Raw::Rg16Uint,
        VK_FMT_R16G16_SINT => Raw::Rg16Sint,
        VK_FMT_R16G16B16A16_UNORM => Raw::Rgba16Unorm,
        VK_FMT_R16G16B16A16_SNORM => Raw::Rgba16Snorm,
        VK_FMT_R16G16B16A16_UINT => Raw::Rgba16Uint,
        VK_FMT_R16G16B16A16_SINT => Raw::Rgba16Sint,
        VK_FMT_R32_UINT => Raw::R32Uint,
        VK_FMT_R32_SINT => Raw::R32Sint,
        VK_FMT_R32_SFLOAT => Raw::R32Float,
        VK_FMT_R32G32_UINT => Raw::Rg32Uint,
        VK_FMT_R32G32_SINT => Raw::Rg32Sint,
        VK_FMT_R32G32_SFLOAT => Raw::Rg32Float,
        VK_FMT_R32G32B32A32_UINT => Raw::Rgba32Uint,
        VK_FMT_R32G32B32A32_SINT => Raw::Rgba32Sint,
        VK_FMT_R32G32B32A32_SFLOAT => Raw::Rgba32Float,
        VK_FMT_B10G11R11_UFLOAT_PACK32 => Raw::R11fG11fB10f,
        _ => return None,
    })
}

/// Whether blue is in the first byte of each pixel.
pub(super) fn blue_first(fmt: u32) -> bool {
    matches!(fmt, VK_FMT_B8G8R8A8_UNORM | VK_FMT_B8G8R8A8_SRGB)
}

/// Whether the ways that only a single target can go know the format. Copies of depths
/// write words in four channels.
pub(super) fn is_simple(fmt: u32) -> bool {
    use Target::{R8, Rg8, Rgb565, Rgba8, Srgb8Alpha8};
    match format(fmt) {
        Some(Srgb8Alpha8) => !blue_first(fmt),
        Some(target) => matches!(target, Rgba8 | R8 | Rg8 | Rgb565),
        None => true,
    }
}

/// Blending sees an alpha of one in the pixels of such an image.
pub(super) fn lacks_alpha(fmt: u32) -> bool {
    matches!(
        format(fmt),
        Some(Target::R8 | Target::Rg8 | Target::Rgb565 | Target::Rg16Float)
    )
}

/// A program that copies texels with whole numbers. The first half of `map` leads from a
/// pixel to a texel, the second one has the last texel.
fn copy_integers(signed: bool) -> io::Result<&'static Program> {
    static PROGRAMS: [OnceLock<Program>; 2] = [const { OnceLock::new() }; 2];
    let cell = &PROGRAMS[usize::from(signed)];
    if let Some(program) = cell.get() {
        return Ok(program);
    }
    let letter = if signed { "i" } else { "u" };
    let source = format!(
        "#version 300 es
        precision highp float;
        precision highp int;
        uniform highp {letter}sampler2D source;
        uniform vec4 map[2];
        out highp {letter}vec4 color;
        void main() {{
            vec2 texel = floor(gl_FragCoord.xy * map[0].xy + map[0].zw);
            color = texelFetch(source, ivec2(clamp(texel, vec2(0.0), map[1].xy)), 0);
        }}"
    );
    const VERTEX: &str = "#version 300 es
        layout(location = 0) in vec2 position;
        void main() { gl_Position = vec4(position, 0.0, 1.0); }";
    let compile = |stage, source| compile_general_shader(stage, source).map_err(io::Error::other);
    let mut vertex = compile(Stage::Vertex, VERTEX)?;
    let mut fragment = compile(Stage::Fragment, &source)?;
    fragment.require_fp32_blend();
    if !cfg!(any(test, debug_assertions)) {
        vertex.enable_fast_opt();
        fragment.enable_fast_opt();
    }
    let program = link(&vertex, &fragment).map_err(io::Error::other)?;
    Ok(cell.get_or_init(|| program))
}

const REPLACE: [BlendMode; 8] = [BlendMode::Replace; 8];

/// A blit to an image in one of the other formats.
pub(super) struct Blit<'a> {
    pub device: &'a Device,
    pub view: &'a SampledImage,
    pub color: MrtColor<'a>,
    pub waits: &'a [&'a Fence],
    pub writes: &'a [ImageWrite],
}

impl Blit<'_> {
    /// `points` and `places` have the same triangles, in the target and in the source.
    /// Integers never mix, and each rectangle finds its texels one by one.
    pub fn run(
        &self,
        points: &[[[f32; 2]; 3]],
        places: &[[[f32; 2]; 3]],
        rects: &[abi::BlitRect],
        source: [u32; 2],
    ) -> io::Result<Fence> {
        let class = self.color.format.class();
        if class == TexelClass::Float {
            let program = copy_uv_shader()?;
            let draw = ListDraw::arrays(TriangleArrays {
                program,
                uniforms: &[],
                texture: Some(self.view),
                state: RasterState::default().into(),
                per_instance: points.len(),
                points,
                z: None,
                uv: Some(places),
                colors: None,
                extra: None,
            });
            let single = points.iter().zip(places).map(|(&points, &uv)| {
                let state = RasterState {
                    uv: Some(uv),
                    ..RasterState::default()
                };
                (program, &[][..], points, state)
            });
            return self.submit([draw].into_iter(), single);
        }
        let program = copy_integers(class == TexelClass::Sint)?;
        let parts: Vec<_> = rects.iter().map(|rect| part(rect, source)).collect();
        self.cover(program, &parts)
    }

    /// Draw over the whole target several times. The states say where that counts.
    pub fn cover<const N: usize>(
        &self,
        program: &Program,
        parts: &[([f32; N], RasterState)],
    ) -> io::Result<Fence> {
        const COVER: [[f32; 2]; 3] = [[-1., -1.], [3., -1.], [-1., 3.]];
        let draws = parts
            .iter()
            .map(|(map, state)| whole::cover(program, map, Some(self.view), state));
        let single = parts
            .iter()
            .map(|(map, state)| (program, &map[..], COVER, *state));
        self.submit(draws, single)
    }

    /// Submit the draws, or the triangles one by one where the encoder for whole passes is
    /// off.
    fn submit<'b>(
        &self,
        draws: impl Iterator<Item = ListDraw<'b>>,
        single: impl Iterator<Item = (&'b Program, &'b [f32], [[f32; 2]; 3], RasterState)>,
    ) -> io::Result<Fence> {
        let colors = [Some(self.color)];
        let whole = Whole {
            device: self.device,
            waits: self.waits,
            writes: self.writes,
            queries: &[],
            buffers: &[],
        };
        let targets = DrawTargets {
            colors: &colors,
            depth: None,
            restore: false,
            samples: 0,
        };
        let masks = [15; 8];
        let blend = &REPLACE;
        let draws: Vec<_> = draws
            .map(|draw| RoutedDraw { draw, blend, masks })
            .collect();
        if let Some(result) = whole.ops(&targets, &draws[..], &[]) {
            return result;
        }
        let triangle = |points| Triangle {
            size: self.color.target.size,
            stride: self.color.target.stride,
            clear: ClearColor::default(),
            points,
            color: [0; 4],
        };
        let ops: Vec<_> = single
            .map(|(program, uniforms, points, state)| MrtOp::Draw {
                draw: RasterDraw {
                    extra: None,
                    occlusion: None,
                    draw: BatchDraw {
                        program,
                        uniforms,
                        triangle: triangle(points),
                    },
                    state,
                    texture: Some(self.view),
                },
                blend,
                masks,
            })
            .collect();
        self.device.render_pass_streamed_mrt_ordered_chained(
            &colors,
            &ops,
            None,
            false,
            0,
            &[],
            &[],
            self.waits,
            self.writes,
        )
    }
}

/// The numbers for `copy_integers`, and a state that leaves the rest of the target alone.
fn part(rect: &abi::BlitRect, source: [u32; 2]) -> ([f32; 8], RasterState) {
    let (from, to) = (rect.src_rect, rect.dst_rect);
    let scale = |i: usize| (from[i + 2] - from[i]) as f32 / (to[i + 2] - to[i]) as f32;
    let start = |i: usize| from[i] as f32 - to[i] as f32 * scale(i);
    let most = source.map(|n| (n - 1) as f32);
    let map = [
        scale(0),
        scale(1),
        start(0),
        start(1),
        most[0],
        most[1],
        0.,
        0.,
    ];
    let corner = |i: usize| to[i].min(to[i + 2]).max(0);
    let end = |i: usize| to[i].max(to[i + 2]);
    let state = RasterState {
        scissor: Some([corner(0), corner(1), end(0) - corner(0), end(1) - corner(1)]),
        ..RasterState::default()
    };
    (map, state)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_know_their_channels_and_ways() {
        for (format, alpha, simple) in [
            (VK_FMT_R8_UNORM, false, true),
            (VK_FMT_R5G6B5_UNORM_PACK16, false, true),
            (VK_FMT_R8G8B8A8_UNORM, true, true),
            (VK_FMT_B8G8R8A8_UNORM, true, true),
            (VK_FMT_R8G8B8A8_SRGB, true, true),
            (VK_FMT_B8G8R8A8_SRGB, true, false),
            (VK_FMT_A1R5G5B5_UNORM_PACK16, true, false),
            (VK_FMT_A2B10G10R10_UNORM_PACK32, true, false),
            (VK_FMT_R16G16_SFLOAT, false, false),
            (VK_FMT_R16G16B16A16_SFLOAT, true, false),
            (VK_FMT_R32G32_UINT, true, false),
            // Copies write its words with four channels.
            (VK_FMT_D24_UNORM_S8_UINT, true, true),
        ] {
            assert_eq!(lacks_alpha(format), !alpha, "{format}");
            assert_eq!(is_simple(format), simple, "{format}");
        }
    }

    #[test]
    fn targets_and_textures_agree() {
        for fmt in 0..=VK_FMT_E5B9G9R9_UFLOAT_PACK32 {
            let Some(target) = format(fmt) else {
                continue;
            };
            let (texture, srgb) = target.texture();
            let (read, decoded) = textures::texture_format(fmt).unwrap();
            assert_eq!(read.block_bytes(), target.bytes_per_pixel(), "{fmt}");
            assert_eq!(decoded, srgb, "{fmt}");
            // Except for the order of the channels.
            let bytes = [TextureFormat::Rgba8, TextureFormat::Bgra8];
            assert!(read == texture || bytes.contains(&read) && bytes.contains(&texture));
        }
    }

    #[test]
    fn parts_of_a_blit_find_their_texels() {
        // Two texels for each pixel, and the other way round.
        let rect = |from, to| abi::BlitRect {
            src_rect: from,
            dst_rect: to,
        };
        let texel = |map: &[f32; 8], at: [f32; 2]| {
            [0, 1].map(|i| (at[i] * map[i] + map[i + 2]).floor().clamp(0., map[i + 4]) as u32)
        };
        let (map, state) = part(&rect([4, 2, 12, 10], [1, 3, 5, 7]), [16, 16]);
        assert_eq!(state.scissor, Some([1, 3, 4, 4]));
        assert_eq!(texel(&map, [1.5, 3.5]), [5, 3]);
        assert_eq!(texel(&map, [4.5, 6.5]), [11, 9]);
        let (map, state) = part(&rect([0, 0, 4, 4], [8, 0, 0, 8]), [4, 4]);
        assert_eq!(state.scissor, Some([0, 0, 8, 8]));
        assert_eq!(texel(&map, [0.5, 0.5]), [3, 0]);
        assert_eq!(texel(&map, [7.5, 7.5]), [0, 3]);
    }
}
