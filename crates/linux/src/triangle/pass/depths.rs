//! Loads of depths besides the packed ones with 24 bits. A plain texture read of
//! the plane becomes the depth of the fragment. The stencil beside a float comes
//! back bit by bit, because no shader can write it as a whole: the first draw
//! leaves zero, and each of eight more sets its bit where the plane has it.
use super::*;
use crate::DepthFormat;
use g31_compiler::graphics::{Stage, compile_general_shader, link};

const VS: &str = "#version 300 es
layout(location=0) in vec2 position;
void main() { gl_Position = vec4(position, 0.0, 1.0); }";
const DEPTH: &str = "#version 300 es
precision highp float;
precision highp int;
uniform highp sampler2D previous;
layout(location=0) out highp vec4 unused;
void main() {
    gl_FragDepth = texelFetch(previous, ivec2(gl_FragCoord.xy), 0).r;
    unused = vec4(0.0);
}";
const BITS: u32 = 8;

fn stencil_bit(bit: u32) -> String {
    format!(
        "#version 300 es
precision highp float;
precision highp int;
uniform highp usampler2D previous;
layout(location=0) out highp vec4 unused;
void main() {{
    if ((texelFetch(previous, ivec2(gl_FragCoord.xy), 0).g & {}u) == 0u) discard;
    unused = vec4(0.0);
}}",
        1 << bit
    )
}

/// Loads that a format needs for each plane, and the most of them.
pub(in crate::triangle) const MOST: usize = loads(DepthFormat::D32FS8);
pub(in crate::triangle) const fn loads(format: DepthFormat) -> usize {
    match format {
        DepthFormat::D32FS8 => 1 + BITS as usize,
        _ => 1,
    }
}

/// The program for the depth, or for a bit of the stencil.
pub(in crate::triangle) fn compile(bit: Option<u32>, fast: bool) -> io::Result<Program> {
    let mut vs = compile_general_shader(Stage::Vertex, VS).map_err(io::Error::other)?;
    let source = bit.map_or_else(|| DEPTH.to_owned(), stencil_bit);
    let mut fs = compile_general_shader(Stage::Fragment, &source).map_err(io::Error::other)?;
    if fast {
        vs.enable_fast_opt();
        fs.enable_fast_opt();
    }
    let p = link(&vs, &fs).map_err(io::Error::other)?;
    if !p.is_general()
        || p.writes_depth() == bit.is_some()
        || p.restores_depth()
        || p.may_discard() != bit.is_some()
        || p.uniform_words() != 0
        || p.sampler_count() != 1
        || p.output_mask() != 1
        || p.general_attributes().len() != 1
        || p.interpolator_count() != 0
    {
        return Err(invalid("unexpected depth load shader interface"));
    }
    super::super::interface::validate(&p)?;
    Ok(p)
}

fn program(bit: Option<u32>) -> io::Result<&'static Program> {
    static PROGRAMS: [OnceLock<Program>; 1 + BITS as usize] =
        [const { OnceLock::new() }; 1 + BITS as usize];
    let cell = &PROGRAMS[bit.map_or(0, |bit| 1 + bit as usize)];
    if let Some(p) = cell.get() {
        return Ok(p);
    }
    let p = compile(bit, !super::super::batch::strict_audit())?;
    Ok(cell.get_or_init(|| p))
}

pub(in crate::triangle) fn validate(
    device: &Device,
    depth: DepthStencil<'_>,
    size: [u32; 2],
    mode: SampleMode,
) -> io::Result<()> {
    if depth.format == DepthFormat::D24S8
        || depth.format == DepthFormat::D16 && mode != SampleMode::Single
        || depth.buffer.file_id() != device.id()
        || !depth.buffer.transfer_data()
        || !(0.0..=1.0).contains(&depth.clear_depth)
        || !depth.fits(size)?
    {
        return Err(invalid("invalid depth attachment"));
    }
    Ok(())
}

pub(in crate::triangle) fn valid_draw(format: DepthFormat, draw: &RasterDraw<'_>) -> bool {
    let stencil = draw.state.stencil.is_some() || draw.state.stencil_back.is_some();
    (format.has_stencil() || !stencil) && !draw.draw.program.restores_depth()
}

/// The plane as a texture for one of the programs.
fn view(
    device: &Device,
    buffer: &Buffer,
    offset: u32,
    size: [u32; 2],
    stride: u32,
    format: u32,
) -> io::Result<SampledImage> {
    let nearest = Sampler::NEAREST;
    let mut image =
        device.sample_linear_with_sampler(buffer, offset, size, stride, format, nearest)?;
    // Whoever writes the plane has a fence that the pass waits for.
    image.attachment_load = true;
    Ok(image)
}

/// What a full-size draw needs to bring a part of a plane back.
pub struct DepthLoad {
    pub program: &'static Program,
    pub image: SampledImage,
    pub state: RasterState,
}

/// The draws for one plane, in order.
pub(in crate::triangle) fn plane(
    device: &Device,
    depth: &DepthStencil<'_>,
    size: [u32; 2],
) -> io::Result<Vec<DepthLoad>> {
    let view = |format| {
        view(
            device,
            depth.buffer,
            depth.offset,
            size,
            depth.stride,
            format,
        )
    };
    let mut all = vec![DepthLoad {
        program: program(None)?,
        image: view(depth.format.fourcc())?,
        state: match depth.format.has_stencil() {
            true => RasterState::depth_restore(),
            false => RasterState::depth_only_restore(),
        },
    }];
    if depth.format == DepthFormat::D32FS8 {
        for bit in 0..BITS {
            all.push(DepthLoad {
                program: program(Some(bit))?,
                image: view(super::super::raster::STENCIL_BESIDE_FLOAT)?,
                state: RasterState::stencil_restore(1 << bit),
            });
        }
    }
    Ok(all)
}

/// The same from a copy. The JS1 copy finishes before the render pass starts.
pub(in crate::triangle) fn restore(
    device: &Device,
    depth: DepthStencil<'_>,
    size: [u32; 2],
    waits: &[&Fence],
) -> io::Result<(Vec<DepthLoad>, Fence)> {
    validate(device, depth, size, SampleMode::Single)?;
    let bytes = plane_bytes(size, depth.stride, depth.format.bytes())?;
    let (copy, ready) =
        device.snapshot_writeback(depth.buffer, depth.offset, bytes, waits, None)?;
    // The private snapshot is retained by the seed. Its only writer is the
    // copy fence, passed directly to the consuming job (including MRT).
    let copy = DepthStencil {
        buffer: &copy,
        offset: 0,
        ..depth
    };
    Ok((plane(device, &copy, size)?, ready))
}

#[cfg(test)]
#[test]
fn a_load_has_one_high_precision_read_and_a_late_write() {
    for fast in [false, true] {
        compile(None, fast).unwrap();
        for bit in 0..BITS {
            compile(Some(bit), fast).unwrap();
        }
    }
}
