//! All copies use GPU jobs. For a clipped 4 -> 1 color resolve, reduce the
//! four layers to a private surface first. Only the clipped quad then touches
//! the caller's draw image. A depth/stencil reduction chooses sample zero.
use super::super::{RGBA4_FOURCC, copy_view, gl_for_fourcc};
use super::{Depths, Device, INVALID_OPERATION, OUT_OF_MEMORY, Plane, Region, Result};
use crate::gl::vertex::handoff::others;
use g31_compiler::graphics::{self, Program};
use g31_linux::ClearColor;
use g31_linux::{
    BatchDraw, BlendMode, ColorAttachment, ColorLoad, ColorState, Fence, Filter, MrtColor, MrtOp,
    RasterDraw, RasterState, RawFormat, SampledImage, Sampler, SamplerParams, TargetFormat,
    TexelClass, TextureFormat, Triangle, raw_fourcc, raw_of_fourcc,
};
use std::{fmt::Write, io, sync::OnceLock, time::Duration};

pub(super) const LOST: u32 = 0x507;
const NEAREST: Sampler = Sampler::NEAREST;
const LINEAR: Sampler = Sampler {
    min: Filter::Linear,
    mag: Filter::Linear,
    ..NEAREST
};
fn error(e: io::Error) -> u32 {
    match e.kind() {
        io::ErrorKind::OutOfMemory => OUT_OF_MEMORY,
        io::ErrorKind::TimedOut => LOST,
        _ => INVALID_OPERATION,
    }
}
fn wait(result: io::Result<Fence>) -> Result<()> {
    // An error after admission cannot be replayed safely. No partial
    // transfer may become a later source through a successful write lease.
    result
        .and_then(|f| f.wait(Duration::from_secs(5)))
        .map_err(|_| LOST)
}
fn attachment(p: &Plane) -> ColorAttachment<'_> {
    ColorAttachment {
        buffer: &p.buffer,
        size: p.size,
        stride: p.stride,
        bgra: p.bgra(),
    }
}
/// What a copy keeps of each texel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Keep {
    /// The stored values, converted to the format of the destination. Bytes
    /// that encode sRGB stay as they are.
    Values,
    /// The color. An sRGB source is decoded and an sRGB target encodes.
    Colors,
    /// The stored bits, for a single target whose color format has texels of the
    /// same size.
    Bits,
    /// The depths, the stencil or both. Passes move packed ones as four plain
    /// bytes, and floats with the stencil beside them as words.
    Depth,
}
/// Fill a plane with the texels of another one of the same format and size, as
/// they are. Both have them in rows, one sample behind the other.
pub(in crate::gl) fn copy_bits(device: &Device, from: &Plane, to: &Plane) -> Result<()> {
    const MOST: u32 = 16384;
    let [width, height] = to.size;
    let height = height * to.samples.max(1);
    let words = (width * to.bpp() as u32).div_ceil(4);
    for first in (0..words).step_by(MOST as usize) {
        let part = |plane: &Plane| u64::from(plane.offset + 4 * first);
        let size = [(words - first).min(MOST), height];
        let source = g31_linux::ImageStoreSource {
            buffer: &from.buffer,
            offset: part(from),
            size,
            stride: from.stride,
        };
        let target = g31_linux::ImageStoreSource {
            buffer: &to.buffer,
            offset: part(to),
            size,
            stride: to.stride,
        };
        wait(device.copy_image_words(source, target, &[]))?;
    }
    Ok(())
}
/// The format that moves texels of this size without a look at them.
fn bits_of(bytes: usize) -> Option<RawFormat> {
    Some(match bytes {
        1 => RawFormat::R8Uint,
        2 => RawFormat::R16Uint,
        4 => RawFormat::R32Uint,
        8 => RawFormat::Rg32Uint,
        16 => RawFormat::Rgba32Uint,
        _ => return None,
    })
}
/// The format to sample plane `from` in while drawing into plane `to`. An
/// opaque plane keeps its RGB1/BGR1 component order, even when it shares a
/// blit with destinations that have a real alpha channel.
fn view_format(keep: Keep, from: u32, to: u32) -> u32 {
    match keep {
        Keep::Values | Keep::Depth => copy_view(from, to),
        Keep::Colors if from == RGBA4_FOURCC => copy_view(from, to),
        Keep::Colors => from,
        Keep::Bits => to,
    }
}
/// Draws a texture to so many targets, with all bits of each number: integers,
/// or floats of 32 bits. The targets can have another kind of integers. Those
/// that they do not have become the nearest ones. A texture with `samples` gives
/// the average of its floats, and of integers those of the first sample. The
/// places in it are pixels.
fn exact_program(
    count: usize,
    from: TexelClass,
    to: TexelClass,
    samples: bool,
) -> Result<&'static Program> {
    static PROGRAMS: [[OnceLock<Program>; 8]; 10] = [const { [const { OnceLock::new() }; 8] }; 10];
    use TexelClass::{Float, Sint, Uint};
    let (kind, sampler, out, value) = match (from, to) {
        (Float, Float) => (0, "sampler2D", "vec4", "texel"),
        (Sint, Sint) => (1, "isampler2D", "ivec4", "texel"),
        (Sint, Uint) => (2, "isampler2D", "uvec4", "uvec4(max(texel, 0))"),
        (Uint, Uint) => (3, "usampler2D", "uvec4", "texel"),
        (Uint, Sint) => (4, "usampler2D", "ivec4", "ivec4(min(texel, 0x7fffffffu))"),
        (Float, _) | (_, Float) => return Err(INVALID_OPERATION),
    };
    let entry = PROGRAMS[kind + if samples { 5 } else { 0 }].get(count.wrapping_sub(1));
    let entry = entry.ok_or(INVALID_OPERATION)?;
    if let Some(p) = entry.get() {
        return Ok(p);
    }
    let vertex = "#version 310 es
        layout(location = 0) in vec2 position;
        layout(location = 1) in vec2 coords;
        out vec2 uv;
        void main() { uv = coords; gl_Position = vec4(position, 0.0, 1.0); }";
    let mut fragment = format!(
        "#version 310 es
        precision highp float;
        precision highp int;
        in vec2 uv;
        uniform highp {sampler}{} source;
        ",
        if samples { "MS" } else { "" }
    );
    let vector = match from {
        Float => "vec4",
        Sint => "ivec4",
        Uint => "uvec4",
    };
    let lookup = match (samples, from) {
        (false, _) => "texture(source, uv)",
        (true, Float) => {
            "0.25 * texelFetch(source, at, 0) + 0.25 * texelFetch(source, at, 1)
            + 0.25 * texelFetch(source, at, 2) + 0.25 * texelFetch(source, at, 3)"
        }
        (true, _) => "texelFetch(source, at, 0)",
    };
    let place = if samples { "ivec2 at = ivec2(uv);" } else { "" };
    let mut body = format!("void main() {{ {place} {vector} texel = {lookup};");
    for index in 0..count {
        fragment += &format!("layout(location = {index}) out highp {out} dst{index};");
        body += &format!("dst{index} = {value};");
    }
    fragment += &format!("{body} }}");
    let link = || {
        let mut vertex = graphics::compile_general_shader(graphics::Stage::Vertex, vertex)?;
        let mut fragment = graphics::compile_general_shader(graphics::Stage::Fragment, &fragment)?;
        fragment.require_fp32_blend();
        vertex.enable_fast_opt();
        fragment.enable_fast_opt();
        graphics::link(&vertex, &fragment)
    };
    let program = link().map_err(|_| INVALID_OPERATION)?;
    Ok(entry.get_or_init(|| program))
}
fn program(count: usize) -> Result<&'static Program> {
    static PROGRAMS: [OnceLock<Program>; 8] = [const { OnceLock::new() }; 8];
    if !(1..=8).contains(&count) {
        return Err(INVALID_OPERATION);
    }
    let entry = &PROGRAMS[count - 1];
    if let Some(p) = entry.get() {
        return Ok(p);
    }
    let mut vertex=graphics::compile_uv_vertex(
        "#version 300 es\nlayout(location=0) in vec2 position; layout(location=1) in vec2 coords; out vec2 uv; void main(){uv=coords;gl_Position=vec4(position,0.0,1.0);}"
    ).map_err(|_|INVALID_OPERATION)?;
    // The blit has no user shader. Pack the selected draw images in
    // routing order and export one sampled texel to all of them.
    let mut src = String::new();
    src.try_reserve_exact(768).map_err(|_| OUT_OF_MEMORY)?;
    src.push_str(
        "#version 300 es\nprecision highp float; in vec2 uv; uniform highp sampler2D source;",
    );
    for index in 0..count {
        write!(src, "layout(location={index}) out vec4 dst{index};").map_err(|_| OUT_OF_MEMORY)?;
    }
    src.push_str("void main(){vec4 pixel=texture(source,uv);");
    for index in 0..count {
        write!(src, "dst{index}=pixel;").map_err(|_| OUT_OF_MEMORY)?;
    }
    src.push('}');
    let mut fragment = graphics::compile_sampled_fragment(&src).map_err(|_| INVALID_OPERATION)?;
    if !cfg!(any(test, debug_assertions)) {
        vertex.enable_fast_opt();
        fragment.enable_fast_opt();
    }
    let p = graphics::link(&vertex, &fragment).map_err(|_| INVALID_OPERATION)?;
    Ok(entry.get_or_init(|| p))
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Route {
    Resolve,
    Copy,
    Draw,
}
impl Route {
    fn for_views(self, src_opaque: bool, dst_opaque: bool, count: usize) -> Self {
        // The direct four-plane jobs describe channel order only. A
        // shader supplies source alpha one and honors each destination's
        // alpha presence independently, including a single XRGB output.
        if src_opaque || dst_opaque || count > 1 {
            Self::Draw
        } else {
            self
        }
    }
}
fn route(
    region: Region,
    src: [u32; 2],
    dst: [u32; 2],
    from: u32,
    to: u32,
    depth: bool,
    mask: u8,
) -> Route {
    if src == dst
        && from == 4
        && mask == 15
        && region.area == [0, 0, dst[0] as i32, dst[1] as i32]
        && region.uv == [[0., 0.], [1., 0.], [0., 1.], [1., 1.]]
    {
        if to == 4 {
            return Route::Copy;
        }
        if !depth {
            return Route::Resolve;
        }
    }
    Route::Draw
}

pub(super) struct Copy {
    src: Plane,
    targets: Vec<Plane>,
    keep: Keep,
    linear: bool,
    region: Region,
    route: Route,
    channels: u8,
    /// Where each written channel comes from.
    swizzle: [u8; 4],
    initialize: Option<[u8; 4]>,
    textures: Vec<SampledImage>,
}

fn layer_offset(base: u32, stride: u32, height: u32, i: u32) -> Result<u32> {
    i.checked_mul(height)
        .and_then(|n| n.checked_mul(stride))
        .and_then(|n| base.checked_add(n))
        .ok_or(INVALID_OPERATION)
}

/// The places in the source for one of the two triangles.
fn corners(region: Region, triangle: usize) -> [[f32; 2]; 3] {
    let uv = region.uv;
    if triangle == 0 {
        [uv[0], uv[1], uv[2]]
    } else {
        [uv[1], uv[3], uv[2]]
    }
}

fn draw_state(
    region: Region,
    channels: u8,
    planes: usize,
    layer: usize,
    triangle: usize,
) -> RasterState {
    RasterState {
        viewport: Some(region.area),
        scissor: Some(region.area),
        color_mask: channels,
        uv: Some(corners(region, triangle)),
        sample_mask: if planes == 4 { 1 << layer } else { u16::MAX },
        ..Default::default()
    }
}
/// How a draw writes `channels` of a target. Those of depths are the ones of
/// packed texels, three bytes and the stencil. Floats are one channel, and the
/// stencil is another.
fn writes(depths: Option<Depths>, channels: u8) -> ColorState {
    let numbers = match depths {
        Some(Depths::Float) => RawFormat::R32Uint,
        Some(Depths::FloatStencil) => RawFormat::Rg32Uint,
        Some(Depths::Packed) | None => {
            return ColorState {
                blend: BlendMode::Replace,
                mask: channels,
            };
        }
    };
    let mask = u8::from(channels & 7 != 0) | u8::from(channels & 8 != 0) << 1;
    let target = TargetFormat::Raw(numbers).raw();
    target.map_or_else(ColorState::default, |target| {
        ColorState::for_raw(target, None, mask)
    })
}
impl Copy {
    pub(super) fn new(
        src: Plane,
        targets: Vec<Plane>,
        region: Region,
        keep: Keep,
        channels: u8,
        linear: bool,
    ) -> Result<Self> {
        let depth = keep == Keep::Depth;
        let bits = keep == Keep::Bits;
        let dst = targets.first().ok_or(INVALID_OPERATION)?;
        if (depth || bits) && targets.len() != 1
            || bits && src.bpp() != dst.bpp()
            || depth && Depths::of_plane(src.format) != Depths::of_plane(dst.format)
            || targets.len() > 8
            || targets
                .iter()
                .any(|p| p.size != dst.size || p.samples != dst.samples)
        {
            return Err(INVALID_OPERATION);
        }
        let route = route(
            region,
            src.size,
            dst.size,
            src.samples,
            dst.samples,
            depth,
            channels,
        )
        .for_views(src.opaque(), dst.opaque(), targets.len());
        // The direct jobs read each plane in its own format, and resolve colors.
        let raw = src.target_format().raw().is_some() && dst.samples == 0;
        let direct = depth || !bits && !raw && copy_view(src.format, dst.format) == src.format;
        let route = if direct { route } else { Route::Draw };
        let copy = Self {
            src,
            targets,
            keep,
            linear,
            region,
            route,
            channels,
            swizzle: SamplerParams::default().swizzle,
            initialize: None,
            textures: Vec::new(),
        };
        if route == Route::Draw {
            copy.program()?;
        }
        Ok(copy)
    }

    /// The format to sample the source in.
    fn view(&self) -> u32 {
        let dst = &self.targets[0];
        let bits = self.bits().map(raw_fourcc);
        bits.unwrap_or_else(|| view_format(self.keep, self.src.format, dst.format))
    }

    /// Whether each number of a texel is a channel that a pass writes as it is.
    fn has_float_depths(&self) -> bool {
        self.keep == Keep::Depth && self.targets[0].has_float_depths()
    }

    /// The format that both images have for a copy of bits. A compressed one has
    /// no other than its own.
    fn bits(&self) -> Option<RawFormat> {
        let dst = &self.targets[0];
        let free = self.keep == Keep::Bits && !dst.buffer.is_afbc();
        let free = free || self.has_float_depths();
        free.then(|| bits_of(dst.bpp())).flatten()
    }

    fn target_format(&self, target: &Plane) -> TargetFormat {
        let bits = self.bits().map(TargetFormat::Raw);
        bits.unwrap_or_else(|| target.target_format())
    }

    fn program(&self) -> Result<&'static Program> {
        let from = raw_of_fourcc(self.view()).map_or(TexelClass::Float, RawFormat::class);
        let formats = || self.targets.iter().map(|target| self.target_format(target));
        let to = formats().next().ok_or(INVALID_OPERATION)?.class();
        match (from, to) {
            (TexelClass::Float, TexelClass::Float)
                if !self.reads_samples() && !formats().any(TargetFormat::has_wide_floats) =>
            {
                program(self.targets.len())
            }
            _ => exact_program(self.targets.len(), from, to, self.reads_samples()),
        }
    }

    /// Whether a draw finds the color among the samples of the source. That is
    /// for numbers that the GPU stores as they are.
    fn reads_samples(&self) -> bool {
        self.src.samples == 4
            && self.targets[0].samples == 0
            && self.keep != Keep::Depth
            && self.src.target_format().raw().is_some()
    }

    /// A newly allocated texture has no previous pixels to load. Missing
    /// channels must retain zero RGB and one alpha after a masked draw.
    pub(super) fn initialize_texture(mut self) -> Self {
        self.initialize = Some([0, 0, 0, if self.channels == 15 { 0 } else { 255 }]);
        self
    }

    /// Write other channels of the source, or constants.
    pub(super) fn swizzled(mut self, swizzle: [u8; 4]) -> Result<Self> {
        if swizzle != self.swizzle {
            self.program()?;
            self.swizzle = swizzle;
            self.route = Route::Draw;
        }
        Ok(self)
    }

    fn aliases(&self) -> bool {
        self.targets
            .iter()
            .any(|p| p.buffer.handle() == self.src.buffer.handle())
    }

    fn prepare(&mut self, device: &Device) -> Result<()> {
        let mut src = self.src.clone();
        let dst = &self.targets[0];
        let route = self.route;
        let depth = self.keep == Keep::Depth;
        let linear = self.linear;
        let samples = self.reads_samples();
        let reduce =
            !depth && !samples && src.samples == 4 && dst.samples == 0 && route != Route::Resolve;
        if reduce || self.aliases() {
            // Desktop GL allows non-overlapping rectangles of one image.
            // An aliased source is already reserved for exclusive access.
            // Preserve its original bytes before any destination is modified.
            // Passes load and store every color plane in its own format, so
            // a plane of the same format receives the same values.
            let samples = if reduce { 0 } else { src.samples };
            let temp = if depth {
                let depths = Depths::of_plane(src.format);
                Plane::depths(device, src.size, samples, depths, false)?
            } else {
                let format = gl_for_fourcc(src.format);
                Plane::storage_for_gl_format(device, src.size, samples, format)?
            };
            let a = attachment(&src);
            let b = attachment(&temp);
            let offset = u64::from(src.offset);
            if raw_of_fourcc(src.format).is_some() || self.has_float_depths() {
                copy_bits(device, &src, &temp)?;
            } else {
                wait(if reduce {
                    device.resolve_msaa4(a, offset, b, 0, &[])
                } else if src.samples == 4 {
                    device.copy_msaa4(a, offset, b, 0, &[])
                } else {
                    device.render_pass_at(b, 0, ColorLoad::FromAt(a, src.offset), &[], None, &[])
                })?;
            }
            src = temp;
        }
        if self.keep == Keep::Bits {
            // A compressed plane can be decoded only in its own format.
            src = src.linear_view()?;
        }
        let format = self.view();
        let mut textures = Vec::new();
        if route == Route::Draw {
            let sampler = if linear { LINEAR } else { NEAREST };
            let count = if src.samples == 4 && dst.samples == 4 {
                4
            } else {
                1
            };
            textures
                .try_reserve_exact(count)
                .map_err(|_| OUT_OF_MEMORY)?;
            let params = SamplerParams {
                swizzle: self.swizzle,
                ..SamplerParams::default()
            };
            if samples {
                let raw = raw_of_fourcc(format).map(RawFormat::texture);
                let format = raw.unwrap_or(match src.target_format() {
                    TargetFormat::Rg16Float => TextureFormat::Rg16Float,
                    _ => TextureFormat::Rgba16Float,
                });
                let (offset, stride) = (src.offset, src.stride);
                let view = device
                    .sample_samples(
                        &src.buffer,
                        offset,
                        src.size,
                        stride,
                        (format, false),
                        params,
                    )
                    .map_err(error)?;
                textures.push(view);
            }
            for i in (0..count).skip(textures.len()) {
                let offset = layer_offset(src.offset, src.stride, src.size[1], i as u32)?;
                let view = device
                    .sample_linear_with_sampler(
                        &src.buffer,
                        offset,
                        src.size,
                        src.stride,
                        format,
                        sampler,
                    )
                    .map_err(error)?;
                textures.push(if params == SamplerParams::default() {
                    view
                } else {
                    device.resample(&view, sampler, params).map_err(error)?
                });
            }
        }
        self.src = src;
        self.textures = textures;
        Ok(())
    }
    fn issue(&self, d: &Device) -> Result<()> {
        let target = &self.targets[0];
        let src = attachment(&self.src);
        let dst = attachment(target);
        let offset = u64::from(target.offset);
        let depths = (self.keep == Keep::Depth).then(|| Depths::of_plane(target.format));
        let ColorState { blend, mask } = writes(depths, self.channels);
        match self.route {
            Route::Copy if self.has_float_depths() || target.target_format().raw().is_some() => {
                return copy_bits(d, &self.src, target);
            }
            Route::Copy => {
                return wait(d.copy_msaa4(src, u64::from(self.src.offset), dst, offset, &[]));
            }
            Route::Resolve => {
                return wait(d.resolve_color_planes4(
                    src,
                    u64::from(self.src.offset),
                    dst,
                    offset,
                    &[],
                ));
            }
            Route::Draw => {}
        }
        let shader = self.program()?;
        let mut ops = Vec::new();
        ops.try_reserve_exact(self.textures.len() * 2)
            .map_err(|_| OUT_OF_MEMORY)?;
        let points = [
            [[-1., -1.], [1., -1.], [-1., 1.]],
            [[1., -1.], [1., 1.], [-1., 1.]],
        ];
        // Programs for integers have their attributes in another place.
        let scale = match self.reads_samples() {
            true => self.src.size.map(|n| n as f32),
            false => [1.; 2],
        };
        let extra = [0, 1].map(|triangle| {
            let places = corners(self.region, triangle);
            let places = places.map(|[u, v]| [u * scale[0], v * scale[1], 0., 1.]);
            [places, [[0.; 4]; 3], [[0.; 4]; 3]]
        });
        let blends = [blend; 8];
        for (i, texture) in self.textures.iter().enumerate() {
            for (index, points) in points.iter().copied().enumerate() {
                let state = draw_state(self.region, mask, self.textures.len(), i, index);
                ops.push(MrtOp::Draw {
                    draw: RasterDraw {
                        extra: shader.is_general().then_some(&extra[index]),
                        occlusion: None,
                        state,
                        texture: Some(texture),
                        draw: BatchDraw {
                            program: shader,
                            uniforms: &[],
                            triangle: Triangle {
                                size: dst.size,
                                stride: dst.stride,
                                points,
                                clear: ClearColor::default(),
                                color: [0; 4],
                            },
                        },
                    },
                    blend: &blends,
                    masks: [mask; 8],
                });
            }
        }
        let full = mask == 15 && self.region.area == [0, 0, dst.size[0] as i32, dst.size[1] as i32];
        let load = if let Some(value) = self.initialize {
            ColorLoad::Clear(value.into())
        } else if full {
            ColorLoad::Clear(ClearColor::default())
        } else {
            ColorLoad::Keep
        };
        let mut colors = [None; 8];
        for (slot, image) in colors.iter_mut().zip(&self.targets) {
            *slot = Some(MrtColor {
                target: attachment(image),
                offset: image.offset.into(),
                opaque: image.opaque(),
                format: self.target_format(image),
                load,
            });
        }
        wait(d.render_pass_streamed_mrt(
            &colors[..self.targets.len()],
            &ops,
            None,
            false,
            target.samples,
            &[],
        ))
    }
}

fn materialize_uniform_depth(device: &Device, plane: &Plane) -> Result<()> {
    let Some((d, s)) = plane.initialized.uniform_clear() else {
        return Ok(());
    };
    // Every pass has a color.
    let unused = Plane::storage(device, plane.size, plane.samples)?;
    let color = MrtColor {
        target: attachment(&unused),
        offset: 0,
        opaque: false,
        format: unused.target_format(),
        load: ColorLoad::Clear(ClearColor::default()),
    };
    let depth = Some(plane.as_depth((d, s)));
    wait(device.render_pass_streamed_mrt(&[Some(color)], &[], depth, false, plane.samples, &[]))?;
    plane.initialized.set_materialized();
    Ok(())
}

/// Write the value of a clear to memory that passes only remembered.
pub(in crate::gl) fn store_cleared_depth(device: &Device, plane: &Plane) -> Result<()> {
    if plane.initialized.uniform_clear().is_none() {
        return Ok(());
    }
    // This context has no pass on the plane, but another one may have.
    let lease = plane.buffer.image_write_waiting().map_err(error)?;
    materialize_uniform_depth(device, plane)?;
    lease.complete();
    Ok(())
}

pub(super) fn execute(device: &Device, color: Option<Copy>, depth: Option<Copy>) -> Result<()> {
    for copy in color.iter().chain(&depth) {
        let id = |plane: &Plane| plane.buffer.mapping().reservation;
        let written: Vec<u64> = copy.targets.iter().map(id).collect();
        others::settle(None, &[id(&copy.src)], &written);
    }
    // The exclusive write lease ends before the shared read lease below.
    if let Some(copy) = &depth
        && !copy.aliases()
    {
        store_cleared_depth(device, &copy.src)?;
    }
    let mut groups = [color, depth];
    let mut reads = [None, None];
    for (group, read) in groups.iter().zip(&mut reads) {
        if let Some(copy) = group
            && !copy.aliases()
        {
            *read = Some(copy.src.buffer.image_read_shared().map_err(error)?);
        }
    }
    // Reserve every destination before submitting even a private snapshot.
    // acquire_writes rolls back its accepted prefix on a busy alias.
    let writes = super::acquire_writes_waiting(
        groups
            .iter()
            .flatten()
            .flat_map(|copy| copy.targets.iter().map(|p| &p.buffer)),
    )
    .map_err(error)?;
    // Materialize an aliased depth source or a partially overwritten depth
    // destination while holding its exclusive write lease.
    if let Some(copy) = &groups[1] {
        let dst = &copy.targets[0];
        let full = copy.channels == 15
            && copy.region.area == [0, 0, dst.size[0] as i32, dst.size[1] as i32];
        let needs_dst = dst.initialized.uniform_clear().is_some() && !full;
        let needs_src = copy.aliases() && copy.src.initialized.uniform_clear().is_some();
        if needs_src && let Err(e) = materialize_uniform_depth(device, &copy.src) {
            for write in writes {
                write.complete();
            }
            return Err(e);
        }
        if needs_dst
            && !copy.aliases()
            && let Err(e) = materialize_uniform_depth(device, dst)
        {
            for write in writes {
                write.complete();
            }
            return Err(e);
        }
    }
    for copy in groups.iter_mut().flatten() {
        if let Err(e) = copy.prepare(device) {
            // None of the destinations has been written yet.
            for write in writes {
                write.complete();
            }
            return Err(e);
        }
    }
    let mut issued = 0;
    for copy in groups.iter().flatten() {
        if let Err(e) = copy.issue(device) {
            // Do not publish a partially completed broadcast. Leave
            // targets which have never entered the GPU queue intact.
            let affected = issued + if e == LOST { copy.targets.len() } else { 0 };
            for write in writes.into_iter().skip(affected) {
                write.complete();
            }
            return Err(if affected == 0 { e } else { LOST });
        }
        issued += copy.targets.len();
    }
    if let Some(depth) = &groups[1] {
        let state = &depth.targets[0].initialized;
        if depth.channels & 8 != 0 {
            // CopyImage can update a renderbuffer with no current draw FBO.
            state.set_stencil_dirty(true);
        }
        state.set_materialized();
    }
    for write in writes {
        write.complete();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gl::framebuffer::{Z24X8_FOURCC, fourcc_for_gl};
    fn full() -> Region {
        Region {
            area: [0, 0, 32, 24],
            uv: [[0., 0.], [1., 0.], [0., 1.], [1., 1.]],
        }
    }
    #[test]
    fn native_resolve_requires_identical_full_color_coordinates() {
        let select =
            |region, from, to, zs, mask| route(region, [32, 24], [32, 24], from, to, zs, mask);
        assert_eq!(select(full(), 4, 0, false, 15), Route::Resolve);
        assert_eq!(select(full(), 4, 4, false, 15), Route::Copy);
        assert_eq!(select(full(), 4, 4, true, 15), Route::Copy);
        for (from, to, zs, mask) in [
            (4, 0, true, 15),
            (4, 4, true, 8),
            (4, 4, true, 7),
            (0, 4, false, 15),
            (0, 0, false, 15),
        ] {
            assert_eq!(select(full(), from, to, zs, mask), Route::Draw);
        }
        let mut clipped = full();
        clipped.area[2] -= 1;
        let mut reversed = full();
        reversed.uv.reverse();
        for r in [clipped, reversed] {
            assert_eq!(select(r, 4, 0, false, 15), Route::Draw);
            assert_eq!(select(r, 4, 4, false, 15), Route::Draw);
        }
        assert_eq!(
            route(full(), [64, 48], [32, 24], 4, 0, false, 15),
            Route::Draw
        );
    }
    #[test]
    fn xrgb_views_and_broadcasts_require_typed_color_conversions() {
        for (opaque, direct, snapshot) in [
            (true, b"XR24", b"XB24"),
            (true, b"XB24", b"XB24"),
            (false, b"AR24", b"AB24"),
            (false, b"AB24", b"AB24"),
        ] {
            // The destination's channels cannot change the source sampler.
            // A snapshot lives in canonical RGBA channel order.
            let from = u32::from_le_bytes(*direct);
            for to in [b"XR24", b"XB24", b"AR24", b"AB24"] {
                let to = u32::from_le_bytes(*to);
                assert_eq!(view_format(Keep::Values, from, to), from);
            }
            assert_eq!(&fourcc_for_gl(gl_for_fourcc(from)).to_le_bytes(), snapshot);
            for to in [0, 4] {
                let simple = route(full(), [32, 24], [32, 24], 0, to, false, 15);
                let ms = route(full(), [32, 24], [32, 24], 4, to, false, 15);
                for dst_opaque in [false, true] {
                    assert_eq!(simple.for_views(opaque, dst_opaque, 1), Route::Draw);
                    assert_eq!(
                        ms.for_views(opaque, dst_opaque, 1),
                        if opaque || dst_opaque {
                            Route::Draw
                        } else if to == 0 {
                            Route::Resolve
                        } else {
                            Route::Copy
                        }
                    );
                    for count in [2, 8] {
                        assert_eq!(ms.for_views(opaque, dst_opaque, count), Route::Draw);
                    }
                }
            }
        }
    }
    #[test]
    fn copies_read_each_plane_format_without_changing_what_they_keep() {
        let view = |keep, from: &[u8; 4], to: &[u8; 4]| {
            view_format(keep, u32::from_le_bytes(*from), u32::from_le_bytes(*to)).to_le_bytes()
        };
        for same in [b"R8  ", b"GR88", b"RG16", b"SB24", b"RF16", b"AB4H"] {
            assert_eq!(&view(Keep::Values, same, same), same);
            assert_eq!(&view(Keep::Bits, same, same), same);
        }
        // A color copy converts half floats, a bit copy reinterprets them.
        assert_eq!(&view(Keep::Values, b"RF16", b"AB24"), b"RF16");
        assert_eq!(&view(Keep::Bits, b"RF16", b"AB24"), b"AB24");
        assert_eq!(&view(Keep::Values, b"AB24", b"RF16"), b"AB24");
        assert_eq!(&view(Keep::Bits, b"AB24", b"RF16"), b"RF16");
        // Depth textures and renderbuffers mark their planes differently.
        for depth in [&Z24X8_FOURCC.to_le_bytes(), b"AB24"] {
            assert_eq!(&view(Keep::Depth, depth, depth), b"AB24");
        }
    }
    #[test]
    fn programs_for_exact_copies_take_nothing_but_a_texture() {
        use TexelClass::{Float, Sint, Uint};
        for (from, to) in [
            (Float, Float),
            (Sint, Sint),
            (Sint, Uint),
            (Uint, Uint),
            (Uint, Sint),
        ] {
            for samples in [false, true] {
                let copy = exact_program(1, from, to, samples).unwrap();
                assert!(copy.is_general());
                // The caller has no uniforms to give, not even a size.
                assert_eq!(copy.uniform_words(), 0, "{from:?}, {to:?}, {samples}");
                assert_eq!(copy.sampler_count(), 1);
                assert_eq!(copy.output_mask(), 1);
            }
        }
        assert!(exact_program(1, Float, Uint, false).is_err());
    }
    #[test]
    fn a_part_of_a_texel_with_a_float_takes_a_shader() {
        let of = |depths, channels| {
            let state = writes(depths, channels);
            (state.mask, state.needs_shader())
        };
        for channels in [7, 8, 15] {
            assert_eq!(of(None, channels), (channels, false));
            assert_eq!(of(Some(Depths::Packed), channels), (channels, false));
        }
        assert_eq!(of(Some(Depths::Float), 7), (15, false));
        assert_eq!(of(Some(Depths::FloatStencil), 15), (15, false));
        // The two channels that such a target does not have count as written.
        assert_eq!(of(Some(Depths::FloatStencil), 7), (0b1101, true));
        assert_eq!(of(Some(Depths::FloatStencil), 8), (0b1110, true));
    }
    #[test]
    fn broadcast_shader_exports_the_one_sample_to_every_compacted_slot() {
        assert!(program(0).is_err());
        assert!(program(9).is_err());
        for n in 1..=8 {
            let shader = program(n).unwrap();
            assert_eq!(shader.output_mask(), ((1u16 << n) - 1) as u8);
            assert_eq!(shader.interpolator_count(), 1);
            assert_eq!(shader.sampler(), Some("source"));
            assert_eq!(shader.uv_attribute(), Some("coords"));
            assert_eq!(shader.uniform_words(), 0);
            assert!(std::ptr::eq(program(n).unwrap(), shader));
        }
    }

    #[test]
    fn clipped_copy_program_ignores_caller_shader_depth_blend_and_sample_state() {
        let p = program(1).unwrap();
        assert_eq!(p.position_components(), 2);
        assert_eq!(p.uv_attribute(), Some("coords"));
        assert_eq!(p.sampler(), Some("source"));
        assert_eq!(p.uniform_words(), 0);
        let mut r = full();
        r.area = [3, 5, 11, 13];
        for sample in 0..4 {
            let a = draw_state(r, 8, 4, sample, 0);
            let b = draw_state(r, 8, 4, sample, 1);
            for state in [a, b] {
                assert_eq!(state.viewport, Some(r.area));
                assert_eq!(state.scissor, Some(r.area));
                assert_eq!(state.color_mask, 8);
                assert_eq!(state.blend, g31_linux::BlendMode::Replace);
                assert!(
                    state.depth.is_none() && state.stencil.is_none() && !state.alpha_to_coverage
                );
                assert_eq!(state.sample_mask, 1 << sample);
                state.validate_vertex_inputs().unwrap();
            }
            assert_eq!(a.uv.unwrap()[1], b.uv.unwrap()[0]);
            assert_eq!(a.uv.unwrap()[2], b.uv.unwrap()[2]);
            assert_eq!(
                layer_offset(64, 128, 24, sample as u32).unwrap(),
                64 + 3072 * sample as u32
            );
        }
        assert_eq!(draw_state(r, 7, 1, 0, 0).sample_mask, u16::MAX);
        assert!(layer_offset(u32::MAX - 31, 64, 1, 1).is_err());
        assert!(layer_offset(0, 1 << 24, 2048, 3).is_err());
    }
}
