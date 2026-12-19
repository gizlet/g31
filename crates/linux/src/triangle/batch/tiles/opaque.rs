//! A stricter admission proof for one opaque single-sample ordered pass.
//! The upper bound is on covered fragment tiles, not measured GPU ticks.
//! Charge every triangle including both jobs in every explicit clear.
use super::*;
mod bands;
mod corners;
use crate::triangle::{pass, sampled};
pub use bands::OpaqueBands;
use g31_bifrost::{ClearPass, Color, Depth, Surface, Target, raster::ForwardPixels};

/// Let T be the window-space triangle, in units of 16x16 tiles. If all
/// three vertices are inside a W by H rectangle, T has area <= WH/2
/// (maximize the determinant in each coordinate at an endpoint). Each
/// intersected unit tile lies in T expanded by one tile on each side.
/// Allow a further whole tile for sample placement, snapping and helper
/// quads. Expanding a convex polygon by two horizontally then vertically
/// adds <= 4H + 4(W+4) to its area. The union of disjoint unit tile
/// interiors has exactly their count as its area.
fn tile_bound(size: [u32; 2]) -> Option<u64> {
    if !size.into_iter().all(|n| (1..=16384).contains(&n)) {
        return None;
    }
    let [w, h] = size.map(|n| u64::from(n.div_ceil(16)));
    let all = w * h;
    Some(all.min(all.div_ceil(2) + 4 * (w + h) + 16))
}

// In normalized window coordinates each of the four reflected triangles
// satisfies u+v <= 1 + max(±x ±y)/2, using the original clip coordinates.
// The whole twice-expanded triangle is therefore below the same diagonal
// translated by 2/W+2/H. Its intersection with the framebuffer cannot
// touch the opposite triangular corner. Only subtract the largest single
// such corner: the four exclusions are not necessarily disjoint.
fn clipped_tiles(size: [u32; 2], points: &[[f32; 2]; 3], original: u64) -> u64 {
    let [w, h] = size.map(|n| u64::from(n / 16));
    if w == 0 || h == 0 || size.iter().any(|n| !n.is_multiple_of(16)) {
        return original;
    }
    let mut support = [-2f32; 4];
    for &[x, y] in points {
        if !(-1.0..=1.0).contains(&x) || !(-1.0..=1.0).contains(&y) {
            return original;
        }
        for (max, value) in support.iter_mut().zip([x + y, x - y, y - x, -x - y]) {
            *max = max.max(value);
        }
    }
    let m = support.into_iter().fold(2f32, f32::min);
    // Work in 1/4096 units. Allow one unit for truncation and a second
    // for binary32 projection and addition (combined normalized error
    // below 2^-20 for the exact integer and half-integer viewport).
    // Round the two-tile margin out and the excluded area down. The
    // corner's legs cannot exceed one even for a degenerate point.
    const SCALE: u64 = 4096;
    let all = w * h;
    let margin = (2 * SCALE * (w + h)).div_ceil(all);
    let leg = (SCALE as i64 - 2 - (m * 2048.) as i64 - margin as i64).clamp(0, SCALE as i64) as u64;
    // W,H <= 1024 and leg <= 4096, so the numerator fits in 45 bits.
    original.min(all - all * leg * leg / (2 * SCALE * SCALE))
}

/// The GL recorder uses this only after its unchanged full-target test
/// declines a further pass. The device recomputes it on the actual jobs.
pub struct OpaqueBudget {
    size: [u32; 2],
    tiles: u64,
    work: u64,
    clipped: bool,
    boundary: u64,
    corners: Option<corners::Corners>,
}

fn shader(p: &Program) -> bool {
    p.direct_clip_xy()
        && p.feedback().is_none()
        && !p.reads_instance_id()
        && p.draw_slots() == [None; 3]
        && !p.vertex_only()
        && !p.dual_source()
        && p.output_mask() == 1
        && !p.broadcast_color()
        && !p.may_discard()
        && !p.restores_depth()
        && !p.writes_depth()
        && !p.reads_tile()
        && !p.polygon_input()
        && !p.reads_point_coord()
        && !p.writes_point_size()
        && !p.buffer_sampler()
        && p.flat_integer_attribute().is_none()
        && p.clip_distance_mask() == 0
}

impl OpaqueBudget {
    pub fn new(size: [u32; 2], clears: usize) -> Option<Self> {
        if !(1..=63).contains(&clears) {
            return None;
        }
        let mut budget = Self {
            size,
            tiles: tile_bound(size)?,
            work: 0,
            clipped: false,
            boundary: 0,
            corners: None,
        };
        let clear = pass::clear_shader().ok()?;
        if !shader(clear) || !budget.charge(clear, budget.tiles * clears as u64 * 2) {
            return None;
        }
        if clears == 1 {
            budget.boundary = budget.work;
        }
        Some(budget)
    }

    /// Like the clipped policy, with an additional discrete bound for
    /// batches made entirely of exact viewport-corner triangles.
    pub fn with_corner_tiles(size: [u32; 2], clears: usize) -> Option<Self> {
        let mut value = Self::new(size, clears)?;
        value.clip_to_framebuffer();
        value.corners = corners::Corners::new(size, pass::clear_shader().ok()?, clears);
        Some(value)
    }

    fn totals(&self) -> (u64, u64) {
        self.corners
            .as_ref()
            .map_or((self.work, self.boundary), corners::Corners::totals)
    }

    /// Cost and work-limited capacity for repetitions of a single
    /// complete pass. Only valid for a budget initialized with one
    /// separating clear. The first repetition uses the initial load.
    /// Prediction cannot authorize a draw. The actual sequence is
    /// checked both during recording and on its final hardware packets.
    pub fn repeat_estimate(&self) -> Option<(u64, usize)> {
        Self::estimate(self.totals())
    }

    /// Keep the clipped alternative even when an exact corner proof
    /// succeeds. A larger capacity may just move a split earlier or later.
    pub fn without_corner_estimate(&self) -> Option<(u64, usize)> {
        Self::estimate((self.work, self.boundary))
    }

    fn estimate((work, boundary): (u64, u64)) -> Option<(u64, usize)> {
        let budget = clear_batch_budget();
        if boundary == 0 || work <= boundary || work > budget {
            return None;
        }
        Some((work, ((budget + boundary) / work) as usize))
    }

    /// The clipped estimate retains the original clear price. Only the
    /// separate all-corner proof may also refine those triangles.
    pub fn clip_to_framebuffer(&mut self) {
        self.clipped = true;
    }

    fn charge(&mut self, p: &Program, tiles: u64) -> bool {
        let cost = clear_fragment_cost(p) + g31_bifrost::isa::PREFETCH_PADDING / 16;
        if tiles == 0 || cost >= 1024 {
            return false;
        }
        self.work = self
            .work
            .saturating_add((cost as u64).saturating_mul(tiles));
        self.totals().0 <= clear_batch_budget()
    }

    pub fn include(&mut self, p: &Program, s: &RasterState, points: &[[[f32; 2]; 3]]) -> bool {
        // Integer viewport endpoints <= 16384 and their half scales are
        // exactly representable. With w=1 and |x,y|<=1 even separately
        // rounded multiply/add cannot exceed these endpoints. Reflection
        // preserves the bound. Scissor and culling can only remove work.
        let [x, y, w, h] = s
            .viewport
            .unwrap_or([0, 0, self.size[0] as i32, self.size[1] as i32]);
        let valid = shader(p)
            && s.position_z.is_none()
            && s.position_w.is_none()
            && ForwardPixels::for_state(s, false) == ForwardPixels::Replace
            && x >= 0
            && y >= 0
            && w > 0
            && h > 0
            && i64::from(x) + i64::from(w) <= i64::from(self.size[0])
            && i64::from(y) + i64::from(h) <= i64::from(self.size[1])
            && points
                .iter()
                .flatten()
                .flatten()
                .all(|v| (-1.0..=1.0).contains(v));
        if !valid {
            return false;
        }
        let full = x == 0 && y == 0 && [w as u32, h as u32] == self.size;
        if let Some(corners) = self.corners.as_mut()
            && (!full
                || !corners.add(
                    points,
                    (clear_fragment_cost(p) + g31_bifrost::isa::PREFETCH_PADDING / 16) as u64,
                ))
        {
            // A single unsupported primitive cancels *all* discounts,
            // including those on earlier draws and intermediate clears.
            self.corners = None;
        }
        let tiles = if self.clipped && full {
            points.iter().fold(0u64, |sum, triangle| {
                sum.saturating_add(clipped_tiles(self.size, triangle, self.tiles))
            })
        } else {
            self.tiles.saturating_mul(points.len() as u64)
        };
        self.charge(p, tiles)
    }
}

// Closed single-target draw interface. No second stage, UBO,
// additional resource pointer, explicit job barrier or programmable
// storage can change the invocation contract used for admission.
fn fixed_fields(g: &[u8; GEOMETRY_BYTES]) -> bool {
    let word = |at: usize| u32::from_le_bytes(g[at..at + 4].try_into().unwrap());
    (g[17] | g[triangle::TILER_JOB + 17]) & 1 == 0
        && g[44..64] == [0; 20]
        && g[76..112] == [0; 36]
        && g[160..168] == [0; 8]
        && g[184..192] == [0; 8]
        && g[272..320] == [0; 48]
        && g[332..336] == [0; 4]
        && g[344..352] == [0; 8]
        && g[440..448] == [0; 8]
        && word(456) == 0
        && word(464) == 2 << 12
        && g[468..496] == [0; 28]
        && g[500..512] == [0; 12]
        && g[564..576] == [0; 12]
        && g[592..644] == [0; 52]
        && word(644) == 31
        && g[648..704] == [0; 56]
        && [704, 708]
            .into_iter()
            .all(|at| word(at) == f32::NEG_INFINITY.to_bits())
        && [712, 716]
            .into_iter()
            .all(|at| word(at) == f32::INFINITY.to_bits())
        && g[736..768] == [0; 32]
}

impl Plan<'_> {
    // Pin the complete single-sample FBD and JS0 extent to the target
    // used for admission. No pre/post shaders, reduced tile, or enable map.
    fn frame_at(&self, maps: [Mapping; 5], gpu: u64) -> io::Result<[u8; CLEAR_BYTES + 64]> {
        let draw = self.draws[0].triangle;
        let mut expected = [0; CLEAR_BYTES + 64];
        let color = Target {
            surface: Surface {
                gpu: maps[4]
                    .gpu_va
                    .checked_add(self.output_offset.into())
                    .ok_or(invalid("opaque target offset overflow"))?,
                bytes: self.output_bytes,
                layout: self.color_layout.to_bifrost(draw.stride),
            },
            clear: Color::Rgba8(draw.clear),
            resolve: SampleMode::Single.resolve(),
        };
        let depth = self.depth.map(|z| {
            (
                Surface {
                    gpu: z.mapping.gpu_va,
                    bytes: z.mapping.size,
                    layout: z.layout.to_bifrost(z.stride),
                },
                Depth::D24S8(z.depth, z.stencil),
            )
        });
        let n = ClearPass {
            extent: draw.size,
            samples: SampleMode::Single.samples(),
            colors: &[color],
            depth,
        }
        .encode_for_tiler(
            gpu,
            maps[0]
                .gpu_va
                .checked_add(triangle::CONTEXT as u64)
                .ok_or(invalid("opaque tiler address overflow"))?,
            &mut expected,
        )
        .map_err(io::Error::other)?;
        if n != self.fragment_bytes() {
            return Err(invalid("unexpected opaque framebuffer or fragment grid"));
        }
        Ok(expected)
    }

    pub(in crate::triangle::batch) fn verify_opaque(
        &self,
        image: &Packet,
        maps: [Mapping; 5],
        offset: u32,
        fragment: &[u8],
    ) -> io::Result<()> {
        let error = || invalid("unproven opaque pass coverage");
        if !self.forward.bound_work {
            return if self.forward.bands.is_none() {
                Ok(())
            } else {
                Err(error())
            };
        }
        if self.draws.is_empty()
            || self.draws.len() > 128
            || self.states.len() != self.draws.len()
            || self.draws.len() != image.draws.len()
            || self.packed.is_some()
            || self.order != StoreOrder::Rgba
            || self.mode != SampleMode::Single
            || self.mrt.is_some()
            || !self.extra.is_empty()
            || image.indirect.is_some()
            || self.forward.clear(0)
            || self.forward.clear(self.draws.len() - 1)
        {
            return Err(error());
        }
        let expected = self.frame_at(maps, maps[1].gpu_va)?;
        let full = &expected[..self.fragment_bytes()];
        if image.fragment[..full.len()] != *full
            || self.forward.bands.is_none() && (offset != 0 || fragment != full)
        {
            return Err(error());
        }
        let size = self.draws[0].triangle.size;
        let clears = (0..self.draws.len())
            .filter(|&i| self.forward.clear(i))
            .count();
        // Clear expansion normally supplies the default full viewport.
        // Decline the additional proof for any other clear viewport.
        let corners = self.forward.clip_budget
            && self.forward.corner_budget
            && self
                .states
                .iter()
                .enumerate()
                .all(|(i, s)| !self.forward.clear(i) || s.viewport.is_none());
        // A banded pass can exceed the original whole-job budget even
        // for clears alone. Recompute its complete proof independently.
        enum Budget {
            Single(OpaqueBudget),
            Banded(OpaqueBands),
        }
        let mut budget = if self.forward.bands.is_some() {
            if !corners || !clears.is_multiple_of(2) {
                return Err(error());
            }
            Budget::Banded(OpaqueBands::new(size, clears / 2).ok_or_else(error)?)
        } else {
            let mut one = if corners {
                OpaqueBudget::with_corner_tiles(size, clears / 2)
            } else {
                OpaqueBudget::new(size, clears / 2)
            }
            .ok_or_else(error)?;
            if self.forward.clip_budget {
                one.clip_to_framebuffer();
            }
            Budget::Single(one)
        };
        let clear = pass::clear_shader()?;
        let corners = sampled::quad(clear);
        let mut second = false;
        for (i, (draw, g)) in self.draws.iter().zip(&image.draws).enumerate() {
            let s = &self.states[i];
            let points = &draw.triangle.points;
            let valid = if self.forward.clear(i) {
                let n = usize::from(second);
                second = !second;
                self.forward_pixels(i) == ForwardPixels::Clear
                    && std::ptr::eq(draw.program, clear)
                    && points == &corners[n].triangle.points
                    && s.position_z.is_none()
                    && s.position_w.is_none()
                    && (self.forward.bands.is_none() || !s.flip_y)
            } else {
                !second
                    && self.forward_pixels(i) == ForwardPixels::Replace
                    && match &mut budget {
                        Budget::Single(b) => {
                            b.include(draw.program, s, std::slice::from_ref(points))
                        }
                        Budget::Banded(b) => {
                            b.include(draw.program, s, std::slice::from_ref(points))
                        }
                    }
            };
            // Even an unmodified clip position can load the Z/W literals
            // from the push bank. Recheck the full preload and all such
            // words against this immutable program and uniform snapshot.
            let push = draw
                .program
                .push_for_primitive(ShaderStage::Vertex, size, draw.uniforms, s.primitive_id)
                .map_err(io::Error::other)?;
            let word = |at: usize| u32::from_le_bytes(g[at..at + 4].try_into().unwrap());
            let vs = draw.program.vertex_push_pairs();
            let fs = draw.program.fragment_push_pairs();
            // validate_primitive checks the six final VS viewport words;
            // batch_graph proves the XYUV attribute table and BO identity.
            // Also check the actual two position words in each vertex.
            if !valid
                || draw.triangle.size != size
                || !(3..=32).contains(&vs)
                || fs > 32
                || !fixed_fields(g)
                || word(496) != (3 << 13) | (vs << 15)
                || word(560) != (1 << 7) | (fs << 15)
                || push.len() != vs as usize * 2
                || push
                    .iter()
                    .enumerate()
                    .skip(6)
                    .any(|(j, bits)| word(triangle::VS_PUSH + j * 4) != *bits)
                || points.iter().enumerate().any(|(j, [x, y])| {
                    let off = 960 + j * 16;
                    g[off..off + 4] != x.to_le_bytes() || g[off + 4..off + 8] != y.to_le_bytes()
                })
            {
                return Err(error());
            }
            if self.forward.bands.is_some() {
                bands::inputs(draw, s, g)?;
            }
        }
        if let Budget::Banded(proof) = budget {
            self.verify_band(proof, maps, offset, fragment)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
