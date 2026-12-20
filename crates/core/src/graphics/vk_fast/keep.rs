//! Restrict single-sample color LOAD writeback to complete tiles. A full
//! viewport is independent of the draw scissors. The preload must cover every
//! selected tile, including partial edges and gaps between draws.
use super::{ColorLoad, ListSubmitOpts, preload};

pub(super) fn eligible(load: ColorLoad<'_>, msaa: bool, depth: bool) -> bool {
    matches!(load, ColorLoad::Keep) && !msaa && !depth
}

pub(super) fn options(
    size: [u32; 2],
    scissors: impl Iterator<Item = Option<[i32; 4]>>,
) -> ListSubmitOpts {
    let mut bounds = [i32::MAX, i32::MAX, 0, 0];
    let mut opts = ListSubmitOpts {
        store_zs: false,
        allow_crc: false,
        tile_bounds: None,
    };
    for scissor in scissors {
        let Some([x, y, width, height]) = scissor else {
            return opts;
        };
        if x < 0 || y < 0 || width <= 0 || height <= 0 {
            return opts;
        }
        bounds[0] = bounds[0].min(x);
        bounds[1] = bounds[1].min(y);
        bounds[2] = bounds[2].max(x.saturating_add(width));
        bounds[3] = bounds[3].max(y.saturating_add(height));
    }
    opts.tile_bounds = preload::tile_bounds(size, bounds);
    opts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clearing_or_restoring_another_plane_never_uses_partial_color_writeback() {
        assert!(eligible(ColorLoad::Keep, false, false));
        assert!(!eligible(ColorLoad::Keep, true, false));
        assert!(!eligible(ColorLoad::Keep, false, true));
        assert!(!eligible(ColorLoad::Clear([0; 4]), false, false));
        assert!(!eligible(ColorLoad::Clear([8, 9, 1, 2]), false, false));
    }

    #[test]
    fn load_keeps_edge_tiles_and_every_gap_between_draws() {
        let size = [141, 101];
        let a = Some([33, 47, 2, 3]);
        let b = Some([138, 99, 3, 2]);
        let opts = options(size, [a, b].into_iter());
        assert!(!opts.allow_crc && !opts.store_zs);
        assert_eq!(opts.tile_bounds, Some([2, 2, 8, 6]));
        assert_eq!(
            options(size, [b, a].into_iter()).tile_bounds,
            opts.tile_bounds
        );
        assert_eq!(
            options(size, [a].into_iter()).tile_bounds,
            Some([2, 2, 3, 3])
        );
        for other in [None, Some([0, 0, 141, 101]), Some([-1, 4, 40, 40])] {
            assert_eq!(options(size, [a, other].into_iter()).tile_bounds, None);
        }
    }
}
