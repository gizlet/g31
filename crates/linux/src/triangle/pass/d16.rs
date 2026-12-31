//! An ordinary Z16 texture read restores single-sample depth. The JS1 copy
//! finishes before the render pass starts, so neither sampler feedback nor
//! the two differently typed views of a packed D24S8 pair are needed.
use super::*;
use g31_compiler::graphics::{Stage, compile_general_shader, link};

const VS: &str = "#version 300 es
layout(location=0) in vec2 position;
void main() { gl_Position = vec4(position, 0.0, 1.0); }";
const FS: &str = "#version 300 es
precision highp float;
precision highp int;
uniform highp sampler2D previous;
layout(location=0) out highp vec4 unused;
void main() {
    gl_FragDepth = texelFetch(previous, ivec2(gl_FragCoord.xy), 0).r;
    unused = vec4(0.0);
}";

pub(in crate::triangle) fn compile(fast: bool) -> io::Result<Program> {
    let mut vs = compile_general_shader(Stage::Vertex, VS).map_err(io::Error::other)?;
    let mut fs = compile_general_shader(Stage::Fragment, FS).map_err(io::Error::other)?;
    if fast {
        vs.enable_fast_opt();
        fs.enable_fast_opt();
    }
    let p = link(&vs, &fs).map_err(io::Error::other)?;
    if !p.is_general()
        || !p.writes_depth()
        || p.restores_depth()
        || p.may_discard()
        || p.uniform_words() != 0
        || p.sampler_count() != 1
        || p.output_mask() != 1
        || p.general_attributes().len() != 1
        || p.interpolator_count() != 0
    {
        return Err(invalid("unexpected D16 load shader interface"));
    }
    super::super::interface::validate(&p)?;
    Ok(p)
}

pub(in crate::triangle) fn program() -> io::Result<&'static Program> {
    static PROGRAM: OnceLock<Program> = OnceLock::new();
    if let Some(p) = PROGRAM.get() {
        return Ok(p);
    }
    let p = compile(!super::super::batch::strict_audit())?;
    Ok(PROGRAM.get_or_init(|| p))
}

pub(in crate::triangle) fn validate(
    device: &Device,
    depth: DepthStencil<'_>,
    size: [u32; 2],
    mode: SampleMode,
) -> io::Result<()> {
    if depth.format != crate::DepthFormat::D16
        || mode != SampleMode::Single
        || depth.buffer.file_id() != device.id()
        || !depth.buffer.transfer_data()
        || !(0.0..=1.0).contains(&depth.clear_depth)
        || !depth.fits(size)?
    {
        return Err(invalid("invalid D16 attachment"));
    }
    Ok(())
}

pub(in crate::triangle) fn valid_draw(draw: &RasterDraw<'_>) -> bool {
    draw.state.stencil.is_none()
        && draw.state.stencil_back.is_none()
        && !draw.draw.program.restores_depth()
}

/// The plane as a texture for `program`.
pub(in crate::triangle) fn view(
    device: &Device,
    buffer: &Buffer,
    offset: u32,
    size: [u32; 2],
    stride: u32,
) -> io::Result<SampledImage> {
    let format = u32::from_le_bytes(*b"Z16 ");
    let nearest = Sampler::NEAREST;
    let mut image =
        device.sample_linear_with_sampler(buffer, offset, size, stride, format, nearest)?;
    // Whoever writes the plane has a fence that the pass waits for.
    image.attachment_load = true;
    Ok(image)
}

pub(in crate::triangle) fn restore(
    device: &Device,
    depth: DepthStencil<'_>,
    size: [u32; 2],
    waits: &[&Fence],
) -> io::Result<(&'static Program, SampledImage, Fence)> {
    validate(device, depth, size, SampleMode::Single)?;
    let shader = program()?;
    let bytes = plane_bytes(size, depth.stride, 2)?;
    let (copy, ready) =
        device.snapshot_writeback(depth.buffer, depth.offset, bytes, waits, None)?;
    // The private snapshot is retained by the seed. Its only writer is the
    // copy fence, passed directly to the consuming job (including MRT).
    let image = view(device, &copy, 0, size, depth.stride)?;
    Ok((shader, image, ready))
}

#[cfg(test)]
#[test]
fn d16_load_has_one_high_precision_read_and_a_late_depth_write() {
    for fast in [false, true] {
        compile(fast).unwrap();
    }
}
