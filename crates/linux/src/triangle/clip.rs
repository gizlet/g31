//! Opt-in v7 coverage checks with independently derived half-pixel bounds.
use super::{Device, MemoryKind, Program, ShaderStage, compile_shader, invalid, probe, sampled};
use g31_bifrost::{
    JobHeader,
    triangle::{GEOMETRY_BYTES, StoreOrder, TILER_JOB},
};
use g31_compiler::graphics::link_with_clip_distances;
use std::{
    io,
    time::{Duration, Instant},
};

const USER: u8 = 0;
const NEAR_FAR: u8 = 1;
const NEGATIVE: u8 = 2;
const CROSSING: u8 = 3;
const CASES: [(u8, u32); 4] = [
    (USER, 1024),
    (NEAR_FAR, 2048),
    (NEGATIVE, 0),
    (CROSSING, 3342),
];

fn program(case: u8) -> io::Result<Program> {
    let pos = match case {
        USER => "vec4(position, 0.0, 1.0)",
        NEAR_FAR => "vec4(position, position.x * 2.0, 1.0)",
        NEGATIVE => "vec4(position, 0.0, -1.0)",
        CROSSING => "vec4(position, 0.0, 0.5 - position.x)",
        _ => return Err(invalid("unknown clipping probe")),
    };
    let source = include_str!("../../../compiler/tests/shaders/clip.vert")
        .replace("vec4(position, 0.0, 1.0)", pos);
    let vs = compile_shader(ShaderStage::Vertex, &source).map_err(io::Error::other)?;
    let fs = compile_shader(
        ShaderStage::Fragment,
        include_str!("../../../compiler/tests/shaders/clip.frag"),
    )
    .map_err(io::Error::other)?;
    link_with_clip_distances(&vs, &fs, if case == USER { 255 } else { 0 }).map_err(io::Error::other)
}

fn visible(case: u8, x: i32, y: i32) -> bool {
    // X,Y are pixel-center NDC multiplied by 64. No tested boundary
    // passes through a center. For W=0.5-x, project the left boundary
    // to -2/3 and the horizontal edges to Y=±2(1+X).
    let (x, y) = (2 * x - 63, 2 * y - 63);
    match case {
        USER => x > 0 && y < 0,
        NEAR_FAR => x.abs() < 32,
        NEGATIVE => false,
        CROSSING => 3 * x >= -128 && y.abs() <= 2 * (64 + x),
        _ => false,
    }
}

impl Device {
    /// Counts for user planes, near/far, all negative W and mixed-sign W.
    /// The negative-W case still needs the clear, completed JM headers and
    /// signed reciprocal W readback before zero coverage is acceptable.
    pub fn probe_clipping(&self, timeout: Duration) -> io::Result<[u32; 4]> {
        let mut result = [0u32; 4];
        let dst = self.allocate(64 * 64 * 4, MemoryKind::Data)?;
        let start = Instant::now();
        for (case, expected_count) in CASES {
            let program = program(case)?;
            let mut draws = sampled::quad(&program);
            for draw in &mut draws {
                draw.uniforms = &[0., 0.];
            }
            let mut pixels = [0x55; 64 * 64 * 4];
            dst.write(0, &pixels)?;
            let batch = self.submit_batch(&draws, &dst, &[], StoreOrder::Rgba, None)?;
            batch.finish.wait(timeout.saturating_sub(start.elapsed()))?;
            probe::completed(&batch.fragment)?;
            for (i, draw) in draws.iter().enumerate() {
                let base = i * GEOMETRY_BYTES;
                for offset in [0, TILER_JOB] {
                    let mut h = [0; 32];
                    batch.geometry.read((base + offset) as u64, &mut h)?;
                    if JobHeader::decode(&h)
                        .map_err(io::Error::other)?
                        .exception_status
                        != 1
                    {
                        return Err(invalid("bad clipping geometry status"));
                    }
                }
                for (vertex, [x, _]) in draw.triangle.points.iter().enumerate() {
                    let mut buf = [0; 4];
                    batch.geometry.read(
                        (base + super::POSITIONS + vertex * 16 + 12) as u64,
                        &mut buf,
                    )?;
                    let w = match case {
                        NEGATIVE => -1.,
                        CROSSING => 0.5 - x,
                        _ => 1.,
                    };
                    let observed = f32::from_le_bytes(buf);
                    if !observed.is_finite() || (observed - w.recip()).abs() > 0.00001 {
                        return Err(invalid("incorrect reciprocal W in snapped position"));
                    }
                }
            }
            dst.read(0, &mut pixels)?;
            for (index, actual) in pixels.as_chunks::<4>().0.iter().enumerate() {
                let x = index as i32 % 64;
                let y = index as i32 / 64;
                let expected = if visible(case, x, y) {
                    result[case as usize] += 1;
                    [255, 0, 0, 255]
                } else {
                    super::INPUT.clear.to_unorm()
                };
                if *actual != expected {
                    return Err(io::Error::other(format!(
                        "clip case {case} mismatch at ({x},{y}): {actual:?}, expected {expected:?}"
                    )));
                }
            }
            if result[case as usize] != expected_count {
                return Err(invalid("invalid coverage oracle"));
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn direct_inverse_projection_matches_edge_inequalities() {
        for (case, count) in CASES {
            let p = program(case).unwrap();
            assert_eq!(p.uniform_words(), 2);
            assert_eq!(p.interpolator_count(), if case == USER { 3 } else { 1 });
            let mut actual = 0;
            for y in 0..64 {
                for x in 0..64 {
                    let ndc = |i| (f64::from(i) + 0.5) / 32. - 1.;
                    let (u, v) = (ndc(x), ndc(y));
                    let w = match case {
                        NEGATIVE => -1.,
                        CROSSING => 0.5 / (1. + u),
                        _ => 1.,
                    };
                    let (input_x, input_y) = (u * w, v * w);
                    let z = if case == NEAR_FAR { input_x * 2. } else { 0. };
                    let inside = w > 0.
                        && input_x.abs() <= 1.
                        && input_y.abs() <= 1.
                        && z.abs() <= w
                        && (case != USER || (input_x >= 0. && input_y <= 0.));
                    assert_eq!(visible(case, x, y), inside);
                    actual += u32::from(inside);
                }
            }
            assert_eq!(count, actual);
        }
    }
}
