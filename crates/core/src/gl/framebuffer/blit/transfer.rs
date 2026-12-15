//! All copies use GPU jobs. For a clipped 4 -> 1 color resolve, reduce the
//! four layers to a private surface first. Only the clipped quad then touches
//! the caller's draw image. A depth/stencil reduction chooses sample zero.
use super::{Device, INVALID_OPERATION, OUT_OF_MEMORY, Plane, Region, Result};
use g31_compiler::graphics::{self, Program};
use g31_linux::{
    BatchDraw, ColorAttachment, ColorLoad, Fence, Filter, ImageRead, RasterDraw, RasterState,
    RenderOp, SampledImage, Sampler, Triangle,
};
use std::{
    io,
    sync::{OnceLock, atomic::Ordering},
    time::Duration,
};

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
fn view_format(p: &Plane) -> u32 {
    if matches!(p.format, 0x88f0 | 0x81a6) {
        u32::from_le_bytes(*b"AB24")
    } else {
        p.format
    }
}
fn program() -> Result<&'static Program> {
    static PROGRAM: OnceLock<Program> = OnceLock::new();
    if let Some(p) = PROGRAM.get() {
        return Ok(p);
    }
    let vertex=graphics::compile_uv_vertex(
        "#version 300 es\nlayout(location=0) in vec2 position; layout(location=1) in vec2 coords; out vec2 uv; void main(){uv=coords;gl_Position=vec4(position,0.0,1.0);}"
    ).map_err(|_|INVALID_OPERATION)?;
    let fragment=graphics::compile_sampled_fragment(
        "#version 300 es\nprecision highp float; in vec2 uv; uniform highp sampler2D source; layout(location=0) out vec4 color; void main(){color=texture(source,uv);}"
    ).map_err(|_|INVALID_OPERATION)?;
    let p = graphics::link(&vertex, &fragment).map_err(|_| INVALID_OPERATION)?;
    Ok(PROGRAM.get_or_init(|| p))
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Route {
    Resolve,
    Copy,
    Draw,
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
    dst: Plane,
    _read: ImageRead,
    region: Region,
    route: Route,
    channels: u8,
    textures: Vec<SampledImage>,
}

fn layer_offset(base: u32, stride: u32, height: u32, i: u32) -> Result<u32> {
    i.checked_mul(height)
        .and_then(|n| n.checked_mul(stride))
        .and_then(|n| base.checked_add(n))
        .ok_or(INVALID_OPERATION)
}

fn draw_state(
    region: Region,
    channels: u8,
    planes: usize,
    layer: usize,
    triangle: usize,
) -> RasterState {
    let uv = region.uv;
    RasterState {
        viewport: Some(region.area),
        scissor: Some(region.area),
        color_mask: channels,
        uv: Some(if triangle == 0 {
            [uv[0], uv[1], uv[2]]
        } else {
            [uv[1], uv[3], uv[2]]
        }),
        sample_mask: if planes == 4 { 1 << layer } else { u16::MAX },
        ..Default::default()
    }
}
impl Copy {
    pub(super) fn prepare(
        device: &Device,
        mut src: Plane,
        dst: Plane,
        region: Region,
        depth: bool,
        channels: u8,
        linear: bool,
    ) -> Result<Self> {
        let mut pin = src.buffer.image_read().map_err(error)?;
        let route = route(
            region,
            src.size,
            dst.size,
            src.samples,
            dst.samples,
            depth,
            channels,
        );
        let reduce = !depth && src.samples == 4 && dst.samples == 0 && route != Route::Resolve;
        if reduce || src.buffer.handle() == dst.buffer.handle() {
            // Desktop GL allows non-overlapping rectangles of one image.
            // Preserve the entire source before requesting exclusive access.
            let mut temp = Plane::storage(device, src.size, if reduce { 0 } else { src.samples })?;
            let a = attachment(&src);
            let b = attachment(&temp);
            let offset = u64::from(src.offset);
            wait(if reduce {
                device.resolve_msaa4(a, offset, b, 0, &[])
            } else if src.samples == 4 {
                device.copy_msaa4(a, offset, b, 0, &[])
            } else {
                device.render_pass_at(b, 0, ColorLoad::FromAt(a, src.offset), &[], None, &[])
            })?;
            // ColorLoad transfers bytes in canonical RGBA order. Preserve
            // the original X channel rule when sampling an alias snapshot.
            if src.format.to_le_bytes()[0] == b'X' {
                temp.format = u32::from_le_bytes(*b"XB24");
            }
            pin = temp.buffer.image_read().map_err(error)?;
            src = temp;
        }
        let mut textures = Vec::new();
        if route == Route::Draw {
            program()?;
            let sampler = if linear { LINEAR } else { NEAREST };
            let count = if src.samples == 4 && dst.samples == 4 {
                4
            } else {
                1
            };
            textures
                .try_reserve_exact(count)
                .map_err(|_| OUT_OF_MEMORY)?;
            for i in 0..count {
                let offset = layer_offset(src.offset, src.stride, src.size[1], i as u32)?;
                let view = device
                    .sample_linear_with_sampler(
                        &src.buffer,
                        offset,
                        src.size,
                        src.stride,
                        view_format(&src),
                        sampler,
                    )
                    .map_err(error)?;
                textures.push(view);
            }
        }
        Ok(Self {
            src,
            dst,
            _read: pin,
            region,
            route,
            channels,
            textures,
        })
    }
    fn issue(&self, d: &Device) -> Result<()> {
        let src = attachment(&self.src);
        let dst = attachment(&self.dst);
        let offset = u64::from(self.dst.offset);
        match self.route {
            Route::Copy => {
                return wait(d.copy_msaa4(src, u64::from(self.src.offset), dst, offset, &[]));
            }
            Route::Resolve => {
                return wait(d.resolve_msaa4(src, u64::from(self.src.offset), dst, offset, &[]));
            }
            Route::Draw => {}
        }
        let shader = program()?;
        let mut ops = Vec::new();
        ops.try_reserve_exact(self.textures.len() * 2)
            .map_err(|_| OUT_OF_MEMORY)?;
        let points = [
            [[-1., -1.], [1., -1.], [-1., 1.]],
            [[1., -1.], [1., 1.], [-1., 1.]],
        ];
        for (i, texture) in self.textures.iter().enumerate() {
            for (index, points) in points.iter().copied().enumerate() {
                let state = draw_state(self.region, self.channels, self.textures.len(), i, index);
                ops.push(RenderOp::Draw(RasterDraw {
                    state,
                    texture: Some(texture),
                    draw: BatchDraw {
                        program: shader,
                        uniforms: &[],
                        triangle: Triangle {
                            size: dst.size,
                            stride: dst.stride,
                            points,
                            clear: [0; 4],
                            color: [0; 4],
                        },
                    },
                }));
            }
        }
        let full = self.channels == 15
            && self.region.area == [0, 0, dst.size[0] as i32, dst.size[1] as i32];
        let load = if full {
            ColorLoad::Clear([0; 4])
        } else {
            ColorLoad::Keep
        };
        wait(if self.dst.samples == 4 {
            d.render_pass_streamed_msaa4(dst, offset, load, &ops, None, false, &[])
        } else {
            d.render_pass_at(dst, self.dst.offset, load, &ops, None, &[])
        })
    }
}

pub(super) fn execute(device: &Device, color: Option<&Copy>, depth: Option<&Copy>) -> Result<()> {
    let Some(first) = color.or(depth) else {
        return Ok(());
    };
    let other = if color.is_some() {
        depth.map(|ds| &ds.dst.buffer)
    } else {
        None
    };
    let write = first.dst.buffer.begin_image_write(other).map_err(error)?;
    first.issue(device)?;
    if let Some(zs) = depth {
        if color.is_some() {
            zs.issue(device)?;
        }
        zs.dst.initialized.store(true, Ordering::Release);
    }
    write.complete();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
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
    fn clipped_copy_program_ignores_caller_shader_depth_blend_and_sample_state() {
        let p = program().unwrap();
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
