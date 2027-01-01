//! Passes that go to the GPU in one piece, whatever the number of their draws.
//! The encoder for that writes each draw once, and leaves vertices, indices
//! and textures where the application has them.
use super::*;
use g31_linux::{PassWaits, ReadBuffer};

/// Draws of one pass. More of them go to the GPU in several pieces.
pub(super) const MAX_DRAWS: usize = 4096;

/// Hands passes to that encoder.
#[derive(Clone, Copy)]
pub(super) struct Whole<'a> {
    pub device: &'a Device,
    /// These have to be done before a fragment shader runs.
    pub waits: &'a [&'a Fence],
    /// The images that the session has to itself.
    pub writes: &'a [ImageWrite],
    /// The counters that states of the draws refer to.
    pub queries: &'a [&'a Occlusion],
    /// The buffers that the shaders read.
    pub buffers: &'a [ReadBuffer<'a>],
}

impl Whole<'_> {
    /// Whether this process uses the encoder at all.
    pub fn enabled(device: &Device) -> bool {
        device.accepts_draws(&[])
    }

    fn waits(&self) -> PassWaits<'_> {
        PassWaits {
            fragment: self.waits,
            writes: self.writes,
            queries: self.queries,
            buffers: self.buffers,
            ..PassWaits::default()
        }
    }

    /// Draw into a single image. None if the draws need another path.
    pub fn draws(
        &self,
        target: &DrawTarget<'_>,
        draws: &[ListDraw<'_>],
    ) -> Option<io::Result<Fence>> {
        let accepted = self.device.accepts_draws(draws);
        accepted.then(|| self.device.submit_draws(target, draws, self.waits()))
    }

    /// The same for several images, or for one with four samples.
    pub fn ops(&self, targets: &DrawTargets<'_>, ops: &[PassOp<'_>]) -> Option<io::Result<Fence>> {
        let accepted = self.device.accepts_ops(targets, ops);
        accepted.then(|| self.device.submit_ops(targets, ops, self.waits()))
    }
}

/// One triangle over the whole target, which reads `view` at each pixel or
/// fills it with a color.
pub(super) fn cover<'a>(
    program: &'a Program,
    uniforms: &'a [f32],
    view: Option<&'a SampledImage>,
    state: impl Into<DrawState<'a>>,
) -> ListDraw<'a> {
    const POINTS: [[[f32; 2]; 3]; 1] = [[[-1., -1.], [3., -1.], [-1., 3.]]];
    const COORDINATES: [[[f32; 2]; 3]; 1] = [[[0., 0.], [2., 0.], [0., 2.]]];
    ListDraw::arrays(TriangleArrays {
        program,
        uniforms,
        texture: view,
        state: state.into(),
        per_instance: 1,
        points: &POINTS,
        z: None,
        uv: view.map(|_| &COORDINATES[..]),
        colors: None,
        extra: None,
    })
}

/// The draws of a pass, all of which have a mesh. A state that is the same
/// as the one before is the one before: the encoder looks at it once then.
pub(super) fn meshes<'a>(
    prepared: &'a [PreparedDraw<'_>],
) -> impl Iterator<Item = Option<ListDraw<'a>>> {
    let mut last: Option<&RasterState> = None;
    prepared.iter().map(move |p| {
        let same = |&old: &&RasterState| std::ptr::eq(old, p.state) || old == p.state;
        let state = last.filter(same).unwrap_or(p.state);
        last = Some(state);
        Some(ListDraw::GeneralMesh {
            mesh: p.mesh?,
            program: p.shader,
            uniforms: p.uniforms,
            texture: p.texture,
            state: state.into(),
        })
    })
}
