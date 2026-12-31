//! Texture-unit format conversion for single-layer Vulkan blits. Preserve
//! color outside a partial rectangle through the same ordered Keep pass.
use super::*;
use crate::ClearColor;
use g31_compiler::graphics;
use std::sync::OnceLock;

fn shader() -> io::Result<&'static Program> {
    static COPY: OnceLock<Program> = OnceLock::new();
    if let Some(p) = COPY.get() {
        return Ok(p);
    }
    let mut vs=graphics::compile_uv_vertex(
        "#version 300 es\nlayout(location=0) in vec2 position; layout(location=1) in vec2 coords; out vec2 uv; void main(){uv=coords;gl_Position=vec4(position,0.0,1.0);}"
    ).map_err(io::Error::other)?;
    let mut fs=graphics::compile_sampled_fragment(
        "#version 300 es\nprecision highp float; in vec2 uv; uniform highp sampler2D image; layout(location=0) out vec4 result;void main(){result=texture(image,uv);}"
    ).map_err(io::Error::other)?;
    if !crate::triangle::batch::strict_audit() {
        vs.enable_fast_opt();
        fs.enable_fast_opt();
    }
    let p = graphics::link(&vs, &fs).map_err(io::Error::other)?;
    Ok(COPY.get_or_init(|| p))
}

fn state(
    src: [i32; 4],
    dst: [i32; 4],
    size: [u32; 2],
    extent: [u32; 2],
) -> io::Result<[RasterState; 2]> {
    let mut rect = [0; 4];
    let mut uv = [0.; 4];
    for axis in 0..2 {
        let (a, b) = (src[axis], src[axis + 2]);
        let (u, v) = (dst[axis], dst[axis + 2]);
        if u == v
            || a.min(b) < 0
            || u.min(v) < 0
            || a.max(b) as u32 > size[axis]
            || u.max(v) as u32 > extent[axis]
        {
            return Err(invalid("invalid texture blit rectangle"));
        }
        rect[axis] = u.min(v);
        rect[axis + 2] = (u - v).abs();
        let (a, b) = if u < v { (a, b) } else { (b, a) };
        uv[axis] = a as f32 / size[axis] as f32;
        uv[axis + 2] = b as f32 / size[axis] as f32;
    }
    let [x, y, r, t] = uv;
    Ok(
        [[[x, y], [r, y], [x, t]], [[r, y], [r, t], [x, t]]].map(|coords| RasterState {
            viewport: Some(rect),
            scissor: Some(rect),
            uv: Some(coords),
            ..Default::default()
        }),
    )
}
impl Device {
    /// Blit endpoint coordinates are in texels. Source and destination
    /// axes may independently run backwards. Equal source coordinates
    /// broadcast one sample column or row, including a clamped endpoint.
    pub fn blit_sampled_at(
        &self,
        target: ColorAttachment<'_>,
        offset: u32,
        image: &SampledImage,
        src: [i32; 4],
        dst: [i32; 4],
    ) -> io::Result<Fence> {
        target.validate(self, offset)?;
        if !target.buffer.transfer_data()
            || image.info.levels != 1
            || image.info.sampler.wrap != [crate::Wrap::Clamp; 2]
            || image.info.sampler.min != image.info.sampler.mag
        {
            return Err(invalid("expected a single sampled level"));
        }
        self.validate_source(target, offset, image, SampleMode::Single)?;
        let states = state(src, dst, image.info.size, target.size)?;
        let program = shader()?;
        let full = states[0].viewport == Some([0, 0, target.size[0] as i32, target.size[1] as i32]);
        let load = if full {
            ColorLoad::Clear(ClearColor::default())
        } else {
            ColorLoad::Keep
        };
        let mut draws = super::super::pass::quad(
            target,
            ClearColor::default(),
            program,
            &[],
            Some(image),
            states[0],
        );
        draws[1].state = states[1];
        self.owned_pass(
            target,
            offset,
            load,
            &draws.map(RenderOp::Draw),
            SampleMode::Single,
            None,
            &[],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn blit_interpolation_covers_both_reversals_and_constant_clamp_endpoints() {
        let p = shader().unwrap();
        assert!(p.sampler().is_some() && p.uv_attribute().is_some());
        let map = |src, dst| state(src, dst, [8, 4], [32, 12]);
        let [a, b] = map([2, 3, 8, 1], [30, 2, 2, 10]).unwrap();
        assert_eq!(a.viewport, Some([2, 2, 28, 8]));
        assert_eq!(b.scissor, a.viewport);
        assert_eq!(a.uv, Some([[1., 0.75], [0.25, 0.75], [1., 0.25]]));
        assert_eq!(b.uv, Some([[0.25, 0.75], [0.25, 0.25], [1., 0.25]]));
        for src in [[8, 4, 8, 4], [0, 0, 0, 0], [6, 3, 6, 3]] {
            let uv = [src[0] as f32 / 8., src[1] as f32 / 4.];
            for t in map(src, [32, 12, 0, 0]).unwrap() {
                assert_eq!(t.uv, Some([uv; 3]));
                assert_eq!(t.viewport, Some([0, 0, 32, 12]));
            }
        }
        let a = map([0, 0, 8, 0], [0, 0, 32, 12]).unwrap()[0];
        assert_eq!(a.uv, Some([[0., 0.], [1., 0.], [0., 0.]]));
        for bad in [[1, 2, 1, 3], [0, 3, 1, 3], [1, 2, 33, 3], [4, 9, 1, -1]] {
            assert!(map([0; 4], bad).is_err());
        }
        assert!(map([0, 0, 9, 1], [0, 0, 5, 5]).is_err());
        assert!(map([0, 0, 0, -1], [0, 0, 5, 5]).is_err());
    }
}
