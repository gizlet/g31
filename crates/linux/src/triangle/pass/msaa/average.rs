//! Resolve a materialized four-plane color image without changing any
//! source samples. All four lookups use the same integer framebuffer texel.
use super::*;
use crate::ClearColor;
use crate::{BatchDraw, RasterDraw, Sampler, StorageLayout, TargetFormat, Triangle};
use g31_compiler::graphics::{Program, Stage, compile_general_shader, link};
use std::sync::OnceLock;

#[cfg(test)]
mod tests;

const VS: &str = "#version 300 es
layout(location=0) in vec2 position;
void main() { gl_Position = vec4(position, 0.0, 1.0); }";
const FS: &str = "#version 300 es
precision highp float;
precision highp int;
uniform highp sampler2D plane0;
uniform highp sampler2D plane1;
uniform highp sampler2D plane2;
uniform highp sampler2D plane3;
layout(location=0) out highp vec4 color;
void main() {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    highp vec4 a = texelFetch(plane0, pixel, 0) + texelFetch(plane1, pixel, 0);
    highp vec4 b = texelFetch(plane2, pixel, 0) + texelFetch(plane3, pixel, 0);
    color = (a + b) * 0.25;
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
        || p.uniform_words() != 0
        || p.sampler_count() != 4
        || p.output_mask() != 1
        || p.general_attributes().len() != 1
    {
        return Err(invalid("unexpected four-plane shader interface"));
    }
    Ok(p)
}

fn program() -> Option<&'static Arc<Program>> {
    static PROGRAM: OnceLock<Option<Arc<Program>>> = OnceLock::new();
    PROGRAM
        .get_or_init(|| {
            compile(!crate::triangle::batch::strict_audit())
                .ok()
                .map(Arc::new)
        })
        .as_ref()
}

pub(in crate::triangle) fn triangle(size: [u32; 2], stride: u32) -> Triangle {
    Triangle {
        size,
        stride,
        points: [[-1., -1.], [3., -1.], [-1., 3.]],
        color: [0; 4],
        clear: ClearColor::default(),
    }
}

impl Device {
    /// Retain the exact program and checked linear view offsets for an
    /// ordinary destination pass. The caller pins the source storage.
    pub fn color_resolve_inputs(
        &self,
        src: ColorAttachment<'_>,
        offset: u32,
    ) -> io::Result<(Arc<Program>, [u32; 4])> {
        if src.bgra
            || !src.buffer.private_image()
            || src.buffer.storage_layout() != StorageLayout::Linear
        {
            return Err(invalid("expected a private four-plane RGBA image"));
        }
        let layers = checked(self, src, offset)?;
        let shader = program().ok_or_else(|| invalid("no four-plane resolve program"))?;
        Ok((shader.clone(), layers))
    }

    /// A full color blit from four GPU sample planes to a separate image.
    /// The caller owns a stable source and exclusive destination until the
    /// returned fence completes. The source can be observed again afterwards.
    pub fn resolve_color_planes4(
        &self,
        src: ColorAttachment<'_>,
        src_offset: u64,
        dst: ColorAttachment<'_>,
        dst_offset: u64,
        inputs: &[&Fence],
    ) -> io::Result<Fence> {
        if src.buffer.shares_image(dst.buffer) || src.buffer.handle() == dst.buffer.handle() {
            return Err(invalid("aliased color resolve"));
        }
        if let Some(program) = program()
            && src.buffer.storage_layout() == StorageLayout::Linear
            && matches!(
                dst.buffer.storage_layout(),
                StorageLayout::Linear | StorageLayout::UTiled | StorageLayout::AfbcColor
            )
        {
            return self.average_planes4(src, src_offset, dst, dst_offset, inputs, program);
        }
        self.resolve_msaa4(src, src_offset, dst, dst_offset, inputs)
    }

    fn average_planes4(
        &self,
        src: ColorAttachment<'_>,
        src_offset: u64,
        dst: ColorAttachment<'_>,
        dst_offset: u64,
        inputs: &[&Fence],
        program: &Program,
    ) -> io::Result<Fence> {
        let to = attachment_offset(dst_offset)?;
        if src.size != dst.size || !dst.buffer.transfer_data() {
            return Err(invalid("invalid color resolve destination"));
        }
        dst.validate(self, to)?;
        let [a, b, c, d] = checked(self, src, attachment_offset(src_offset)?)?;
        // A pass encodes the average for an sRGB image, so it needs colors.
        let format = match src.buffer.target_format() {
            TargetFormat::Srgb8Alpha8 => *b"SB24",
            TargetFormat::Rgb10A2 => *b"AB30",
            _ if src.bgra => *b"AR24",
            _ => *b"AB24",
        };
        let view = |offset| src.sample_at_format(self, offset, format, Sampler::NEAREST);
        // Ordinary sampled views participate in the normal read reservations.
        // Each table points at one checked plane of the original storage.
        let texture = self.sample_multi(&[&view(a)?, &view(b)?, &view(c)?, &view(d)?])?;
        let op = RenderOp::Draw(RasterDraw {
            draw: BatchDraw {
                triangle: triangle(dst.size, dst.stride),
                program,
                uniforms: &[],
            },
            state: RasterState::default(),
            texture: Some(&texture),
            occlusion: None,
            extra: None,
        });
        // Preparation is complete. Never replay a submitted job on error.
        self.render_pass_at(
            dst,
            to,
            ColorLoad::Clear(ClearColor::default()),
            &[op],
            None,
            inputs,
        )
    }
}
