//! Immutable vertex buffer and typed command stream. One visible triangle
//! per grid cell. Both scissors contain all vertices, including the last cell.
use anyhow::{Context, Result, ensure};
use g31_bifrost::triangle::{FS_PUSH, GEOMETRY_BYTES, VS_PUSH};
use g31_compiler::graphics::{Program, Stage as ShaderStage, compile_shader, link};
use g31_execution::{Access, Buffers, Instance, Mode, Recorder, Snapshot, Stage, ViewId};
use g31_linux::{BatchDraw, HostBatch, RasterState, Triangle};
use std::hint::black_box;

pub(super) const SIZE: [u32; 2] = [640, 480];
const STRIDE: u32 = SIZE[0] * 4;
pub(super) const VERTEX_BYTES: usize = 3 * 2 * 4;
const COLOR: [f32; 4] = [0.25, 0.5, 0.75, 1.];
const SCISSORS: [[i32; 4]; 2] = [[0, 0, 640, 480], [1, 1, 638, 478]];
const VERTEX: &str =
    "#version 300 es\nlayout(location=0) in vec2 pos;void main(){gl_Position=vec4(pos,0.0,1.0);}";
const FRAGMENT: &str = "#version 300 es\nprecision highp float;uniform vec4 ink;out vec4 color;void main(){color=ink;}";

enum Op {
    Scissor([i32; 4]),
    Draw(ViewId),
}

pub(super) struct Scene {
    pub draws: usize,
    pub percent: usize,
    pub program: Program,
    vertices: Snapshot,
}

struct Draws<'a> {
    draws: Vec<BatchDraw<'a>>,
    states: Vec<RasterState>,
}

fn cell(index: usize) -> [f32; 2] {
    [(index % 32) as f32 * 20., (index / 32) as f32 * 15.]
}

fn points(i: usize) -> [[f32; 2]; 3] {
    let [x, y] = cell(i);
    [[x + 2., y + 2.], [x + 16., y + 2.], [x + 2., y + 12.]]
        .map(|[a, b]| [a / 320. - 1., b / 240. - 1.])
}

impl Scene {
    pub fn new(draws: usize, percent: usize) -> Result<Self> {
        ensure!(
            matches!(draws, 1 | 64 | 1024) && matches!(percent, 0 | 25 | 100),
            "invalid command workload"
        );
        let program = link(
            &compile_shader(ShaderStage::Vertex, VERTEX)?,
            &compile_shader(ShaderStage::Fragment, FRAGMENT)?,
        )?;
        let mut data = Vec::with_capacity(draws * VERTEX_BYTES);
        for i in 0..draws {
            for x in points(i).into_iter().flatten() {
                data.extend(x.to_le_bytes());
            }
        }
        let vertices = Buffers::new(data.len()).create(1, &data, false)?.snapshot();
        Ok(Self {
            draws,
            percent,
            program,
            vertices,
        })
    }

    pub fn vertex_bytes(&self) -> &[u8] {
        self.vertices.bytes()
    }

    // The state before the first draw of a frame is inherited from the
    // previous frame. A cycle of eight draws closes even the 25% pattern.
    fn state(&self, completed: usize) -> [i32; 4] {
        SCISSORS[completed * self.percent / 100 % 2]
    }

    fn record(&self, frame: usize) -> Result<Recorder<Op>> {
        let mut stream = Recorder::new(0);
        let first = frame * self.draws;
        let mut old = self.state(first);
        for i in 0..self.draws {
            let next = self.state(first + i + 1);
            if next != old {
                stream.record(Op::Scissor(next), &[])?;
                old = next;
            }
            let range = i * VERTEX_BYTES..(i + 1) * VERTEX_BYTES;
            let view = stream.capture(self.vertices.clone(), range.clone())?;
            stream.record(
                Op::Draw(view),
                &[
                    Access {
                        allocation: 1,
                        reservation: 1,
                        bytes: range.start as u64..range.end as u64,
                        image: None,
                        stage: Stage::Vertex,
                        mode: Mode::Read,
                        owner: None,
                    },
                    Access {
                        allocation: 2,
                        reservation: 2,
                        bytes: 0..u64::from(STRIDE * SIZE[1]),
                        image: None,
                        stage: Stage::ColorOutput,
                        mode: Mode::Write,
                        owner: None,
                    },
                ],
            )?;
        }
        Ok(stream)
    }

    fn expand(&self, frame: usize, instance: &Instance<Op>) -> Result<Draws<'_>> {
        let mut draws = Vec::with_capacity(self.draws);
        let mut states = Vec::with_capacity(self.draws);
        let mut scissor = self.state(frame * self.draws);
        for (op, _) in instance.commands().iter() {
            match *op {
                Op::Scissor(next) => scissor = next,
                Op::Draw(id) => {
                    let data = instance.view(id)?;
                    let raw = data
                        .first_chunk::<VERTEX_BYTES>()
                        .context("short vertex view")?;
                    let words = raw.as_chunks::<4>().0;
                    let points = std::array::from_fn(|i| {
                        std::array::from_fn(|axis| f32::from_le_bytes(words[2 * i + axis]))
                    });
                    draws.push(BatchDraw {
                        program: &self.program,
                        uniforms: &COLOR,
                        triangle: Triangle {
                            size: SIZE,
                            stride: STRIDE,
                            points,
                            clear: [0; 4].into(),
                            color: [0; 4],
                        },
                    });
                    states.push(RasterState {
                        scissor: Some(scissor),
                        ..Default::default()
                    });
                }
            }
        }
        Ok(Draws { draws, states })
    }

    /// Phase boundaries exclude construction of the harness containers
    /// and the decoded-image oracle. Keep every referenced generation live.
    pub fn batch(&self, frames: usize, mut mark: impl FnMut() -> Result<()>) -> Result<()> {
        ensure!(
            frames > 0 && (frames * self.draws).is_multiple_of(8),
            "incomplete state cycle"
        );
        let mut streams = Vec::with_capacity(frames);
        let mut instances = Vec::with_capacity(frames);
        let mut staged = Vec::with_capacity(frames);
        let mut encoded = Vec::with_capacity(frames);
        mark()?;
        for frame in 0..frames {
            streams.push(black_box(self.record(black_box(frame))?));
        }
        mark()?;
        for stream in streams.drain(..) {
            let resolved = stream
                .seal()
                .resolve(|_| Err(g31_execution::Error::StaleObject))?;
            instances.push(black_box(resolved.instantiate()?));
        }
        mark()?;
        for (frame, instance) in instances.iter().enumerate() {
            staged.push(black_box(self.expand(frame, instance)?));
        }
        mark()?;
        for s in &staged {
            encoded.push(black_box(HostBatch::encode(&s.draws, &s.states)?));
        }
        mark()?;
        for image in &encoded {
            black_box(image).check()?;
        }
        mark()?;
        let mut switches = 0;
        for (frame, (instance, image)) in instances.iter().zip(&encoded).enumerate() {
            let mut current = self.state(frame * self.draws);
            let mut draws = 0;
            for (op, access) in instance.commands().iter() {
                match *op {
                    Op::Scissor(next) => {
                        ensure!(
                            next != current && access.is_empty(),
                            "redundant state change"
                        );
                        current = next;
                        switches += 1;
                    }
                    Op::Draw(_) => {
                        ensure!(
                            access.len() == 2
                                && current == self.state(frame * self.draws + draws + 1),
                            "wrong draw state"
                        );
                        draws += 1;
                    }
                }
            }
            ensure!(
                draws == self.draws && image.geometry().len() == draws,
                "missing draw"
            );
            for (i, g) in image.geometry().iter().enumerate() {
                verify(g, i, self.state(frame * self.draws + i + 1))?;
            }
        }
        ensure!(
            switches * 100 == self.percent * frames * self.draws,
            "wrong switch count"
        );
        Ok(())
    }
}

fn verify(g: &[u8; GEOMETRY_BYTES], i: usize, scissor: [i32; 4]) -> Result<()> {
    let word = |offset: usize| u32::from_le_bytes(g[offset..offset + 4].try_into().unwrap());
    let float = |offset| f32::from_bits(word(offset));
    let [x, y, w, h] = scissor.map(|n| n as u32);
    ensure!(
        word(728) == x | (y << 16) && word(732) == (x + w - 1) | ((y + h - 1) << 16),
        "scissor mismatch"
    );
    ensure!(
        (0..4).all(|j| float(FS_PUSH + 4 * j) == COLOR[j]),
        "color payload mismatch"
    );
    let [cx, cy] = cell(i);
    let mut window = [[0.; 2]; 3];
    for (v, p) in points(i).into_iter().enumerate() {
        for axis in 0..2 {
            let encoded = float(960 + v * 16 + axis * 4);
            ensure!(encoded == p[axis], "vertex payload mismatch");
            let scale = VS_PUSH + axis * 8;
            window[v][axis] = encoded * float(scale) + float(scale + 4);
        }
    }
    // A distinct pixel center must be inside every encoded triangle.
    let (px, py) = (cx + 4.5, cy + 4.5);
    for k in 0..3 {
        let [a, b] = window[k];
        let [u, v] = window[(k + 1) % 3];
        ensure!(
            (u - a) * (py - b) > (v - b) * (px - a),
            "empty triangle coverage"
        );
    }
    ensure!(
        px >= x as f32 && px < (x + w) as f32 && py >= y as f32 && py < (y + h) as f32,
        "clipped validation pixel"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_work_and_corrupted_draw_images_cannot_be_measured() {
        let s = Scene::new(1, 25).unwrap();
        assert!(s.batch(1, || Ok(())).is_err());
        let instance = s
            .record(0)
            .unwrap()
            .seal()
            .resolve(|_| unreachable!())
            .unwrap()
            .instantiate()
            .unwrap();
        let frame = s.expand(0, &instance).unwrap();
        assert!(HostBatch::encode(&frame.draws, &[]).is_err());
        let encoded = HostBatch::encode(&frame.draws, &frame.states).unwrap();
        let good = &encoded.geometry()[0];
        verify(good, 0, SCISSORS[0]).unwrap();
        assert!(verify(good, 0, SCISSORS[1]).is_err());
        for offset in [728, 732, 960, FS_PUSH] {
            let mut bad = *good;
            bad[offset] ^= 1;
            assert!(verify(&bad, 0, SCISSORS[0]).is_err());
        }
        let mut clipped = *good;
        clipped[VS_PUSH..VS_PUSH + 4].fill(0);
        assert!(verify(&clipped, 0, SCISSORS[0]).is_err());
    }
}
