//! Independent row accounting for one complete opaque pass. One JS1 and
//! at most five dependent JS0s share a six-ticket single-target permit.
use super::*;

const MAX_BANDS: usize = crate::submit::SINGLE - 1;

/// The two weights distinguish vertical reflections of the diagonal.
/// A packet may contain triangles with different orientations or costs.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub struct OpaqueBands {
    size: [u32; 2],
    weights: [u32; 2],
    clears: u8,
    records: u8,
}

impl OpaqueBands {
    /// The initial load is free. Charge both triangles of every subsequent
    /// clear, even if the clears alone would exceed one full-screen job.
    pub fn new(size: [u32; 2], clears: usize) -> Option<Self> {
        corners::count(size)?;
        if !(1..=63).contains(&clears) {
            return None;
        }
        let p = pass::clear_shader().ok()?;
        let cost = fragment_cost(p) + g31_bifrost::isa::PREFETCH_PADDING / 16;
        if !shader(p) || cost >= 1024 {
            return None;
        }
        let mut weights = [0; 2];
        for draw in sampled::quad(p) {
            weights[corners::side(&draw.triangle.points)?] += (cost * clears) as u32;
        }
        Some(Self {
            size,
            weights,
            clears: clears as u8,
            records: (2 * clears) as u8,
        })
    }

    /// Include an ordinary draw. A failed proof invalidates the entire pass.
    pub fn include(&mut self, p: &Program, s: &RasterState, points: &[[[f32; 2]; 3]]) -> bool {
        let [w, h] = self.size;
        let cost = fragment_cost(p) + g31_bifrost::isa::PREFETCH_PADDING / 16;
        if self.records == 0
            || points.is_empty()
            || points.len() > 128 - self.records as usize
            || cost >= 1024
            || !shader(p)
            || s.position_z.is_some()
            || s.position_w.is_some()
            || s.viewport.is_some_and(|v| v != [0, 0, w as i32, h as i32])
            || ForwardPixels::for_state(s, false) != ForwardPixels::Replace
        {
            self.records = 0;
            return false;
        }
        for t in points {
            let Some(side) = corners::side(t) else {
                self.records = 0;
                return false;
            };
            self.weights[side ^ usize::from(s.flip_y)] += cost as u32;
        }
        self.records += points.len() as u8;
        true
    }

    // For a row j, count integer i in [0,W) with
    // (i-1)H + (j-1)W <= WH. This includes every diagonal touch and
    // the same extra full tile as the whole-frame corner proof.
    fn row(&self, j: u32) -> u32 {
        let [w, h] = self.size.map(|e| e / 16);
        let count = |y| w.min(2 + w * (h + 1 - y) / h);
        count(j) * self.weights[0] + count(h - 1 - j) * self.weights[1]
    }

    // At most 128 records, each <1024 words and <=1024 tiles wide.
    // Stop before accumulating a row over budget. The surviving prefix
    // sums fit in 1024 * ROW_BUDGET. No dynamic allocation is required.
    fn span(&self) -> Option<u32> {
        if self.records <= 2 * self.clears {
            return None;
        }
        let h = (self.size[1] / 16) as usize;
        let mut prefix = [0u32; 1025];
        for j in 0..h {
            let cost = self.row(j as u32);
            if u64::from(cost) > ROW_BUDGET {
                return None;
            }
            prefix[j + 1] = prefix[j] + cost;
        }
        let total = u64::from(prefix[h]);
        if total <= ROW_BUDGET || total > MAX_BANDS as u64 * ROW_BUDGET {
            return None;
        }
        // Check every interval, including the shorter tail. Prefer fewer
        // jobs, then the smallest peak. Equal averages are insufficient.
        (h.div_ceil(MAX_BANDS)..h)
            .filter_map(|n| {
                let peak = (0..h)
                    .step_by(n)
                    .map(|i| prefix[(i + n).min(h)] - prefix[i])
                    .max()?;
                (u64::from(peak) <= ROW_BUDGET).then_some((h.div_ceil(n), peak, n))
            })
            .min()
            .map(|(_, _, n)| n as u32)
    }

    /// One full-screen job stays on the existing path. Only two through
    /// five independently bounded fragment records are eligible here.
    pub fn rows(&self) -> Option<Rows> {
        Rows::new(self.size, self.span()?).ok()
    }
}

pub(super) fn inputs(
    draw: &BatchDraw<'_>,
    s: &RasterState,
    g: &[u8; GEOMETRY_BYTES],
) -> io::Result<()> {
    let words = draw
        .program
        .push_for_primitive(
            ShaderStage::Fragment,
            draw.triangle.size,
            draw.uniforms,
            s.primitive_id,
        )
        .map_err(io::Error::other)?;
    let uv = s.uv.unwrap_or([[0.5f32, 1.0f32]; 3]);
    let word = |at: usize| u32::from_le_bytes(g[at..at + 4].try_into().unwrap());
    if words.len() != draw.program.fragment_push_pairs() as usize * 2
        || words
            .iter()
            .enumerate()
            .any(|(j, v)| word(triangle::FS_PUSH + 4 * j) != *v)
        || uv.iter().enumerate().any(|(j, [u, v])| {
            word(968 + 16 * j) != u.to_bits() || word(972 + 16 * j) != v.to_bits()
        })
    {
        return Err(invalid("opaque band push or texture coordinate mismatch"));
    }
    Ok(())
}

impl Plan<'_> {
    pub(super) fn verify_band(
        &self,
        proof: OpaqueBands,
        maps: [Mapping; 5],
        offset: u32,
        fragment: &[u8],
    ) -> io::Result<()> {
        let error = || invalid("unproven opaque band");
        if self.forward.bands != Some(proof) {
            return Err(error());
        }
        let span = proof.span().ok_or_else(error)?;
        let rows = Rows::new(proof.size, span).map_err(io::Error::other)?;
        let stride = self.fragment_bytes();
        let start = offset as usize;
        if fragment.len() != stride
            || !start.is_multiple_of(stride)
            || start / stride >= rows.jobs() as usize
            || stride as u64 * u64::from(rows.jobs()) > maps[1].size
        {
            return Err(error());
        }
        let index = (start / stride) as u32;
        let gpu = maps[1]
            .gpu_va
            .checked_add(offset.into())
            .ok_or_else(error)?;
        rows.validate(index, gpu, fragment)
            .map_err(io::Error::other)?;
        // Rebuild at the final address independently of Rows::bind_at.
        let mut expected = self.frame_at(maps, gpu)?;
        let [w, h] = proof.size.map(|n| n / 16);
        let lo = index * span;
        let hi = (lo + span).min(h) - 1;
        expected[32..36].copy_from_slice(&(lo << 16).to_le_bytes());
        expected[36..40].copy_from_slice(&((hi << 16) | (w - 1)).to_le_bytes());
        if &expected[..stride] != fragment {
            return Err(error());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_bounds_include_diagonal_touches_in_both_directions() {
        for w in 3..=40u32 {
            for h in 3..=32u32 {
                let size = [w * 16, h * 16];
                let mut a = OpaqueBands {
                    size,
                    weights: [1, 0],
                    records: 1,
                    clears: 0,
                };
                let mut total = 0u64;
                for y in 0..h {
                    let expected = (0..w)
                        .filter(|&x| x.saturating_sub(1) * h + y.saturating_sub(1) * w <= w * h)
                        .count() as u32;
                    a.weights = [1, 0];
                    assert_eq!(a.row(y), expected);
                    a.weights = [0, 1];
                    assert_eq!(a.row(h - 1 - y), expected);
                    total += u64::from(expected);
                }
                assert_eq!(corners::count(size), Some(total));
            }
        }
    }
}
