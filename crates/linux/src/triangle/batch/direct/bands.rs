//! Passes whose fragment shaders take so long that the kernel would end their job.
//!
//! A job has half a second. The tiles of a longer pass are divided into bands, each of which has
//! a job of its own. All of them go through the same lists of the tiler.
use super::*;

/// Shorter shaders need many layers to take that long.
const LONG: usize = 1024;
/// What a job can do at most, in tuples for all pixels of a tile. That takes about a quarter of
/// a second.
const MOST: u64 = 1 << 22;
/// The kernel has room for so many, whatever they take.
const BANDS: u64 = 32;
/// How often a draw covers a tile at most, as far as anyone knows. The triangles of a mesh lie
/// beside each other, and only a few behind each other.
const LAYERS: usize = 4;

/// What the fragment shader of this program costs, or zero if it is not long.
pub(super) fn cost(program: &Program) -> u32 {
    let cost = tiles::fragment_cost(program);
    if cost < LONG { 0 } else { cost as u32 }
}

/// What the long shaders of some draws do in each row of tiles.
#[derive(Default)]
pub(super) struct Rows(Vec<u64>);

impl Rows {
    /// Add a draw with a long shader.
    pub fn add(&mut self, size: [u32; 2], scissor: Option<[i32; 4]>, primitives: usize, cost: u32) {
        let [width, height] = size;
        // The tiles that some pixels of the scissor belong to.
        let tiles = |start: i32, length: i32, all: u32| {
            let side = |at: i64| at.clamp(0, all.into()) as u32;
            let (from, to) = (i64::from(start), i64::from(start) + i64::from(length));
            (side(from) / 16) as usize..side(to).div_ceil(16) as usize
        };
        let [x, y, w, h] = scissor.unwrap_or([0, 0, width as i32, height as i32]);
        let (columns, rows) = (tiles(x, w, width), tiles(y, h, height));
        self.0.resize(height.div_ceil(16) as usize, 0);
        let layers = primitives.min(LAYERS) as u64;
        let more = u64::from(cost) * layers * columns.len() as u64;
        for row in self.0.get_mut(rows).into_iter().flatten() {
            *row = row.saturating_add(more);
        }
    }

    /// Rows of tiles for each job, out of those from `top` to `bottom`. None if one can do all.
    pub fn cut<'a>(
        all: impl Iterator<Item = &'a Self> + Clone,
        [top, bottom]: [u32; 2],
    ) -> Option<Vec<[u32; 2]>> {
        let of = |row: u32| {
            let parts = all.clone();
            let parts = parts.filter_map(|part| part.0.get(row as usize));
            parts.fold(0u64, |sum, &part| sum.saturating_add(part))
        };
        if all.clone().all(|part| part.0.is_empty()) {
            return None;
        }
        let total = (top..=bottom).fold(0u64, |sum, row| sum.saturating_add(of(row)));
        if total <= MOST {
            return None;
        }
        // A row cannot be divided, so that most of them get a bit less than this.
        let most = (MOST / 2).max(total.div_ceil(BANDS - 1));
        let mut bands = Vec::new();
        let (mut start, mut sum) = (top, 0u64);
        for row in top..=bottom {
            let own = of(row);
            // Rows without anything to do go with others.
            let full = sum != 0 && own != 0 && sum.saturating_add(own) > most;
            if full && bands.len() < BANDS as usize - 1 {
                bands.push([start, row - 1]);
                (start, sum) = (row, 0);
            }
            sum = sum.saturating_add(own);
        }
        bands.push([start, bottom]);
        (bands.len() > 1).then_some(bands)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cut(rows: &Rows, tiles: [u32; 2]) -> Option<Vec<[u32; 2]>> {
        Rows::cut(std::iter::once(rows), tiles)
    }

    #[test]
    fn bands_cover_every_row_once_and_none_does_much_more_than_it_should() {
        let size = [1024, 768];
        let mut rows = Rows::default();
        assert_eq!(cut(&rows, [0, 47]), None);
        // One layer of this shader takes a fifth of a second.
        rows.add(size, None, 1, 1100);
        assert_eq!(cut(&rows, [0, 47]), None);
        for draws in [1, 5, 50, 5000] {
            for _ in 0..draws {
                rows.add(size, None, 1, 1100);
            }
            let bands = cut(&rows, [0, 47]).unwrap();
            assert!((2..=BANDS as usize).contains(&bands.len()), "{bands:?}");
            let all: Vec<u32> = bands.iter().flat_map(|&[a, b]| a..=b).collect();
            assert_eq!(all, (0..48).collect::<Vec<_>>());
            if draws < 10 {
                let sum = |[a, b]: [u32; 2]| rows.0[a as usize..=b as usize].iter().sum::<u64>();
                assert!(bands.iter().all(|&band| sum(band) <= MOST), "{bands:?}");
            }
        }
    }

    #[test]
    fn only_the_rows_that_long_draws_reach_are_divided() {
        let size = [1024, 768];
        let mut rows = Rows::default();
        for _ in 0..40 {
            rows.add(size, Some([0, 320, 1024, 64]), 4, 5000);
            // Nothing of these is in the target.
            rows.add(size, Some([0, 900, 1024, 64]), 4, 5000);
            rows.add(size, Some([-50, 0, 40, 768]), 4, 5000);
            rows.add(size, Some([0, 0, 1024, -5]), 4, 5000);
        }
        let used: Vec<usize> = (0..48).filter(|&row| rows.0[row] != 0).collect();
        assert_eq!(used, [20, 21, 22, 23]);
        let bands = cut(&rows, [0, 47]).unwrap();
        assert_eq!(bands.first().map(|b| b[0]), Some(0));
        assert_eq!(bands.last().map(|b| b[1]), Some(47));
        assert_eq!(bands.len(), 4);
        // The pass does not go through them.
        assert_eq!(cut(&rows, [24, 47]), None);
    }

    #[test]
    fn several_writers_count_together() {
        let size = [1024, 768];
        let mut parts = [Rows::default(), Rows::default(), Rows::default()];
        parts[0].add(size, None, 1, 5000);
        parts[2].add(size, None, 1, 5000);
        let one = cut(&parts[0], [0, 47]).unwrap().len();
        let both = Rows::cut(parts.iter(), [0, 47]).unwrap().len();
        assert!(both > one, "{one} {both}");
    }
}
