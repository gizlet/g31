//! What is drawn between two flushes can be more than one pass of the GPU can
//! do. Such a recording is submitted in parts.
use super::*;

/// Bytes of vertex outputs in one pass. The driver keeps such a buffer for
/// the next one, which is much faster than new memory.
const MAX_OUTPUTS: usize = 48 << 20;
/// Space for what brings back the earlier contents of the target.
const LOADS: usize = 4;

/// What a pass has to do.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Work {
    commands: usize,
    triangles: usize,
    outputs: usize,
    /// Some draws come apart into single primitives.
    apart: bool,
    /// Some draws cannot.
    whole: bool,
}

impl Work {
    fn with(self, packet: &Packet) -> Self {
        Self {
            commands: self.commands + 1,
            triangles: self.triangles + packet.primitives() * packet.raster.passes(),
            outputs: self.outputs + packet.output_bytes(),
            apart: self.apart || packet.comes_apart(),
            whole: self.whole || packet.is_wide(),
        }
    }

    fn with_clear(self) -> Self {
        Self {
            commands: self.commands + 1,
            triangles: self.triangles + 2,
            ..self
        }
    }

    fn fits(self) -> bool {
        let triangles = if self.apart {
            MAX_TRIANGLES
        } else {
            g31_linux::MAX_MESH_PASS_TRIANGLES
        };
        self.commands + LOADS <= g31_linux::MAX_PACKED_DRAWS
            && self.triangles + LOADS <= triangles
            && self.outputs <= MAX_OUTPUTS
            && !(self.apart && self.whole)
    }
}

impl Packet {
    pub(super) fn output_bytes(&self) -> usize {
        let vertices = self
            .general_mesh
            .as_ref()
            .map_or(3 * self.primitives(), |capture| {
                capture.mesh.vertices() * capture.mesh.instances()
            });
        vertices * self.vertex_bytes()
    }

    /// What the vertex shader writes for each vertex.
    pub(super) fn vertex_bytes(&self) -> usize {
        (1 + self.state.program.interpolator_count()) * 16
    }

    /// Whether the draw needs more than one command.
    fn comes_apart(&self) -> bool {
        self.generated.is_some()
            || self.flat_integer.is_some()
            || self.position_w.is_some()
            || self.raster.expands()
            || self.raster.passes() != 1
            || !g31_linux::is_packable_program(&self.state.program)
    }

    /// Only a command of its own can read so many attributes.
    pub(super) fn is_wide(&self) -> bool {
        let program = &self.state.program;
        program.is_general() && program.general_attributes().len() > 4
    }
}

impl Inputs {
    /// Whether one pass cannot do all that is recorded.
    pub(super) fn is_oversized(&self) -> bool {
        let commands = self.pending.len() + self.clears.len();
        let small = commands + LOADS <= g31_linux::MAX_PACKED_DRAWS
            && self.budget.small()
            && !self.any(Fact::Wide);
        if small
            || commands < 2
            || audited()
            || !self.barriers.is_empty()
            || self.copy_target.is_some()
        {
            return false;
        }
        let draws = self.pending.iter();
        let clears = self.clears.iter();
        !clears
            .fold(draws.fold(Work::default(), Work::with), |work, _| {
                work.with_clear()
            })
            .fits()
    }
}

impl budget::Usage {
    /// Whether one pass can do this in any case.
    fn small(&self) -> bool {
        self.triangles() + LOADS <= MAX_TRIANGLES && self.outputs <= MAX_OUTPUTS
    }
}

impl Recording {
    /// Record as much of this as one pass can do. Returns whether that was
    /// the rest of it. Nothing else may be recorded.
    pub(super) fn next_part(&mut self, i: &mut Inputs) -> bool {
        debug_assert!(i.pending.is_empty() && i.clears.is_empty());
        let mut work = Work::default();
        let (mut draws, mut clears) = (0, 0);
        loop {
            let clear = self.clears.get(clears).is_some_and(|c| c.0 <= draws);
            let next = match self.pending.get(draws) {
                _ if clear => work.with_clear(),
                Some(packet) => work.with(packet),
                None => break,
            };
            if work.commands > 0 && !next.fits() {
                break;
            }
            work = next;
            clears += usize::from(clear);
            draws += usize::from(!clear);
        }
        i.pending.extend(self.pending.drain(..draws));
        i.clears.extend(self.clears.drain(..clears));
        for clear in &mut self.clears {
            clear.0 -= draws;
        }
        let last = self.pending.is_empty() && self.clears.is_empty();
        // Later parts go on with what the first one leaves.
        i.clear = self.clear.take();
        i.load_dirty = std::mem::take(&mut self.load_dirty);
        i.reset_zs = std::mem::take(&mut self.reset_zs);
        i.discard_zs = last && self.discard_zs;
        i.depth = self.depth;
        i.stencil = self.stencil;
        i.find_facts();
        i.recount();
        last
    }

    /// Record the rest behind a part that could not be submitted.
    pub(super) fn put_back(mut self, i: &mut Inputs) {
        let draws = i.pending.len();
        i.pending.append(&mut self.pending);
        let clears = self.clears.drain(..);
        i.clears
            .extend(clears.map(|(at, state, mask, color)| (at + draws, state, mask, color)));
        i.discard_zs |= self.discard_zs;
        i.find_facts();
        i.recount();
    }
}

/// Submit what one pass cannot do. Each part waits for the one before, so
/// that their vertices and tile lists do not need memory at the same time.
#[allow(clippy::too_many_arguments)]
pub(super) fn submit(
    c: &mut Binding,
    device: &g31_linux::Device,
    colors: &crate::gl::framebuffer::Colors,
    depth: Option<&crate::gl::framebuffer::Plane>,
    leave_out_zs: Option<bool>,
    flip_y: bool,
    chained: &mut Option<ChainedWrite>,
) -> Result<Flush> {
    let mut rest = Recording::default();
    c.inputs.swap_recording(&mut rest);
    loop {
        let last = rest.next_part(&mut c.inputs);
        let job = submit_part(
            c,
            device,
            colors,
            depth,
            leave_out_zs,
            flip_y,
            false,
            chained,
        )?;
        if last {
            return Ok(job);
        }
        match job.wait(|| lose(c)) {
            0 => (),
            code => {
                rest.put_back(&mut c.inputs);
                return Ok(Flush::Rejected(code));
            }
        }
    }
}

#[test]
fn parts_keep_the_order_and_only_the_first_one_clears() {
    let (_ctx, error) = super::capture::open([0, 1, 3]);
    let limit = g31_linux::MAX_PACKED_DRAWS - LOADS;
    current(|c| {
        c.inputs.clear = Some([7; 4].into());
        c.inputs.reset_zs = true;
        c.inputs.stencil = 5;
        Ok(())
    });
    let draws = limit + limit / 2;
    for n in 0..draws {
        if n % 1000 == 0 {
            // Two clears in front of every thousandth draw.
            for color in [n / 1000, n / 1000 + 100] {
                current(|c| {
                    let state = c.raster.clone();
                    c.inputs.push_clear(state, 0x4000, [color as u8; 4].into())
                });
            }
        }
        // SAFETY: the inputs have generic values only.
        unsafe { arrays(TRIANGLES, 0, 3) };
    }
    assert_eq!(error(), 0);
    current(|c| {
        c.inputs.discard_zs = true;
        let before = (c.inputs.budget, c.inputs.operation_count());
        let order = |i: &Inputs| -> Vec<(usize, u8)> {
            i.clears.iter().map(|c| (c.0, c.3.to_unorm()[0])).collect()
        };
        let all = order(&c.inputs);
        assert_eq!(all[..4], [(0, 0), (0, 100), (1000, 1), (1000, 101)]);
        let mut rest = Recording::default();
        c.inputs.swap_recording(&mut rest);

        assert!(!rest.next_part(&mut c.inputs));
        let i = &c.inputs;
        assert_eq!(i.pending.len() + i.clears.len(), limit);
        assert_eq!(i.pending.len() + rest.pending.len(), draws);
        let (first, cleared) = (i.pending.len(), i.clears.len());
        assert_eq!(order(i), all[..cleared]);
        assert_eq!(i.operation_count(), first + cleared);
        assert!(i.clear == Some([7; 4].into()) && i.reset_zs && !i.discard_zs && i.stencil == 5);

        // One that has to be tried again is what was recorded.
        rest.put_back(&mut c.inputs);
        assert_eq!(order(&c.inputs), all);
        assert_eq!((c.inputs.budget, c.inputs.operation_count()), before);
        assert!(c.inputs.discard_zs);

        let mut rest = Recording::default();
        c.inputs.swap_recording(&mut rest);
        assert!(!rest.next_part(&mut c.inputs));
        c.inputs.submitted(true);
        assert!(rest.next_part(&mut c.inputs));
        let i = &c.inputs;
        assert_eq!(i.pending.len(), draws - first);
        let later: Vec<_> = all[cleared..].iter().map(|c| (c.0 - first, c.1)).collect();
        assert_eq!(order(i), later);
        assert!(i.clear.is_none() && !i.reset_zs && i.discard_zs && i.stencil == 5);
        Ok(())
    });
}
