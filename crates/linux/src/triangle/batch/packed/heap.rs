//! How much address space a pass reserves for its polygon list. The kernel
//! backs a tiler heap in steps of 2 MiB, when the GPU first writes to them, so
//! room that a pass does not use costs no memory. A pass that needs more than
//! it reserved faults, and its picture stays incomplete.
use super::{HEAP_BYTES, input, invalid, io, triangle};

/// Width and height in pixels of the bins that a triangle is listed in.
const BIN: u32 = 32;
/// Every bin of the target starts with about 160 bytes on a G31.
const BIN_BYTES: u64 = 192;
/// A triangle that covers the target adds 13 bytes to every bin on a G31, and
/// one that covers half of it adds up to 20 to the bins it touches.
const TRIANGLE_BYTES: u64 = 16;
/// The list of triangles that cover a billion pixels. A G31 is not done with
/// so many before the kernel gives up on the job.
const AREA_LIMIT: u64 = 8 * HEAP_BYTES as u64;

/// What the tiler of a G31 wants to have left at any time, for each shader core. It gives up
/// with 2 KiB less, however little it writes.
const SPARE_BYTES: u64 = 148 << 10;
/// Its lists start so far behind the start of the heap.
const START_BYTES: u64 = 16 << 10;
/// It counts four pieces of 128 bytes for each bin with a triangle, and another four as soon
/// as the first piece is full.
const PART_BIN_BYTES: u64 = 640;

/// What a few draws take of a heap. Parts cost memory even if a pass leaves most of them empty,
/// because other passes use the rest of the heap.
#[derive(Clone, Copy, Debug)]
pub(in crate::triangle::batch) struct HeapLoad {
    size: [u32; 2],
    /// Bins that draws reach, each draw for itself, and triangles times these.
    bins: u64,
    triangles: u64,
}

impl HeapLoad {
    pub fn new(size: [u32; 2]) -> Self {
        Self {
            size,
            bins: 0,
            triangles: 0,
        }
    }

    fn all(&self) -> u64 {
        self.size
            .map(|n| u64::from(n.div_ceil(BIN)))
            .iter()
            .product()
    }

    /// Add a draw with so many triangles.
    pub fn add(&mut self, scissor: Option<[i32; 4]>, triangles: usize) {
        let own = match scissor {
            None => self.all(),
            Some([x, y, w, h]) => {
                let side = |from: i32, len: i32, most: u32| {
                    let to = from.saturating_add(len).clamp(0, most as i32) as u64;
                    let from = from.clamp(0, most as i32) as u64;
                    let bins = to
                        .div_ceil(BIN.into())
                        .saturating_sub(from / u64::from(BIN));
                    // One more in case that the place counts from the other end.
                    (bins + 1).min(u64::from(most.div_ceil(BIN)))
                };
                side(x, w, self.size[0]) * side(y, h, self.size[1])
            }
        };
        self.bins += own;
        self.triangles += own * triangles as u64;
    }

    pub fn add_all(&mut self, other: &Self) {
        self.bins += other.bins;
        self.triangles += other.triangles;
    }

    /// A part of a heap that is large enough for them.
    pub fn bytes(&self, cores: u32) -> u32 {
        let all = self.all();
        let bytes = START_BYTES
            + 8 * all
            + PART_BIN_BYTES * self.bins.min(all)
            + 20 * self.triangles
            + SPARE_BYTES * u64::from(cores.max(1));
        u32::try_from(bytes.next_multiple_of(4096)).unwrap_or(!4095)
    }
}

/// Room for triangles that may each cover the whole target. Few sizes, so
/// that passes can use each other's heaps.
fn area_bytes(size: [u32; 2], triangles: usize) -> u32 {
    let bins: u64 = size
        .into_iter()
        .map(|n| u64::from(n.div_ceil(BIN)))
        .product();
    let bytes = bins.saturating_mul(BIN_BYTES + TRIANGLE_BYTES * triangles as u64);
    let steps = bytes.min(AREA_LIMIT).div_ceil(u64::from(HEAP_BYTES));
    steps.next_power_of_two() as u32 * HEAP_BYTES
}

impl super::Lists<'_> {
    pub(in crate::triangle::batch) fn has_indexed(&self) -> bool {
        self.blocks.iter().any(|block| block.native.is_some())
    }
}

impl super::Block {
    pub(in crate::triangle) fn heap_load(&self, mesh: bool) -> (bool, usize) {
        // A malformed count must never round down into a smaller heap.
        if let Some(layout) = self.general_mesh {
            let count = layout.primitives();
            return (mesh, if mesh { count } else { 0 });
        }
        if let Some(layout) = self.native {
            let count = layout.indices() * layout.instances();
            return (
                mesh,
                if mesh && count == self.vertices {
                    count / 3
                } else {
                    0
                },
            );
        }
        let n = self
            .primitive_count()
            .ok()
            .filter(|&n| n <= input::MAX_BATCH_DRAWS)
            .unwrap_or(0);
        (mesh, n)
    }
}

/// The size of the target and the triangles of each draw decide. Many small
/// triangles get 2 MiB per 1,024 of them.
pub(in crate::triangle) fn heap_bytes(
    size: [u32; 2],
    draws: impl Iterator<Item = (bool, usize)>,
) -> io::Result<u32> {
    let mut any_mesh = false;
    let mut total = 0usize;
    for (mesh, triangles) in draws {
        let limit = if mesh {
            super::MAX_MESH_PASS_TRIANGLES
        } else {
            input::MAX_BATCH_DRAWS
        };
        if !(1..=limit).contains(&triangles) {
            return Err(invalid("invalid list length for tiler heap"));
        }
        any_mesh |= mesh;
        total = total
            .checked_add(triangles)
            .ok_or_else(|| invalid("tiler triangle count overflow"))?;
    }
    if total == 0 {
        return Err(invalid("empty tiler batch"));
    }
    let area = area_bytes(size, total);
    if !any_mesh && (super::super::strict_audit() || total <= input::MAX_BATCH_DRAWS) {
        return Ok(area);
    }
    if total > super::MAX_MESH_PASS_TRIANGLES {
        return Err(invalid("tiler heap budget exceeded"));
    }
    // More of them share what is there. They are too small to need as much.
    let groups = total.div_ceil(input::MAX_BATCH_DRAWS);
    let groups = groups.min((triangle::MAX_HEAP_BYTES / HEAP_BYTES) as usize) as u32;
    Ok((groups * HEAP_BYTES).max(area))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn large_triangles_reserve_room_in_every_bin() {
        const MAX: usize = crate::MAX_MESH_PASS_TRIANGLES;
        for (size, mesh, triangles, mib) in [
            // Triangles of 900 pixels took 0.99, 1.68, 3.17 and 7.54 MB on a G31.
            ([1024, 768], false, 100, 2),
            ([1024, 768], false, 200, 4),
            ([1024, 768], false, 400, 8),
            ([1024, 768], false, 1000, 16),
            // The last pass of one size and the first of the next.
            ([1024, 768], false, 158, 2),
            ([1024, 768], false, 159, 4),
            ([1024, 769], false, 158, 4),
            ([640, 480], false, 424, 2),
            ([640, 480], false, 425, 4),
            ([640, 480], false, 1024, 8),
            // The bins alone, and never more than the limit for the area.
            ([4096, 4096], false, 1, 4),
            ([16384, 16384], false, 1024, 16),
            // The number of triangles decides when it asks for more.
            ([64, 64], true, 1024, 2),
            ([64, 64], true, 1025, 4),
            ([1024, 768], true, 8192, 16),
            ([1024, 768], true, 8193, 18),
            ([1024, 768], true, MAX, 64),
        ] {
            let bytes = heap_bytes(size, std::iter::once((mesh, triangles))).unwrap();
            assert_eq!(bytes, mib << 20, "{triangles} triangles on {size:?}");
        }
    }

    fn part_bytes(size: [u32; 2], cores: u32, draws: &[(Option<[i32; 4]>, usize)]) -> u32 {
        let mut load = HeapLoad::new(size);
        for &(scissor, triangles) in draws {
            load.add(scissor, triangles);
        }
        load.bytes(cores)
    }

    #[test]
    fn passes_that_share_a_heap_have_enough_of_it() {
        let some = Some([300, 200, 16, 16]);
        for (size, scissor, triangles, needs) in [
            // The smallest parts in KiB with which a G31 with one core draws everything.
            ([64, 64], None, 2, 164),
            ([128, 128], None, 2, 172),
            ([256, 256], None, 2, 196),
            ([320, 240], None, 2, 204),
            ([512, 512], None, 2, 292),
            ([640, 480], None, 2, 316),
            ([1024, 768], None, 2, 552),
            ([1280, 720], None, 2, 628),
            ([640, 480], some, 2, 164),
            ([640, 480], None, 2 * 16, 352),
            ([640, 480], None, 2 * 32, 500),
            ([640, 480], None, 2 * 64, 652),
        ] {
            let part = part_bytes(size, 1, &[(scissor, triangles)]);
            let used = part as usize / 1024;
            assert!((needs..2 * needs).contains(&used), "{used} KiB, {size:?}");
            assert!(part.is_multiple_of(4096));
        }
        // No part is larger than all.
        let most = part_bytes([1 << 16; 2], 8, &[(None, 1 << 30); 3]);
        assert!(most.is_multiple_of(4096));
        // Each core takes its own, and draws that reach the same bins share them.
        let of = |cores, draws: &[_]| part_bytes([640, 480], cores, draws);
        assert_eq!(of(3, &[(None, 2)]) - of(1, &[(None, 2)]), (2 * 148) << 10);
        assert!(of(1, &[(some, 2), (None, 2)]) < of(1, &[(None, 4)]) + 4096);
        assert!(of(1, &[(Some([-50, 700, 9, 9]), 2)]) < of(1, &[(some, 2)]) + 4096);
    }

    #[test]
    fn packed_mesh_admission_counts_every_actual_primitive() {
        let load = |sizes: &[(bool, usize)]| heap_bytes([64, 64], sizes.iter().copied());
        let bytes = |sizes: &[(bool, usize)]| load(sizes).unwrap();
        assert_eq!(bytes(&[(true, 1024)]), HEAP_BYTES);
        assert_eq!(bytes(&[(false, 1024), (true, 1)]), 2 * HEAP_BYTES);
        assert_eq!(bytes(&[(true, 1023), (false, 2)]), 2 * HEAP_BYTES);
        assert_eq!(bytes(&[(false, 64); 32]), HEAP_BYTES);
        assert_eq!(bytes(&[(true, 352); 68]), 48 << 20);
        assert_eq!(bytes(&[(true, 252); 64]), 32 << 20);
        assert_eq!(bytes(&[(true, 1024); 32]), 64 << 20);
        // From there on, more triangles share the same room.
        assert_eq!(bytes(&[(true, 1024); 33]), 64 << 20);
        assert_eq!(bytes(&[(true, crate::MAX_MESH_PASS_TRIANGLES)]), 64 << 20);
        assert!(load(&[]).is_err());
        assert_eq!(bytes(&[(true, 23936)]), 48 << 20);
        assert!(load(&[(false, 1025)]).is_err());
        for n in [0, crate::MAX_MESH_PASS_TRIANGLES + 1, usize::MAX] {
            assert!(load(&[(true, n)]).is_err());
        }
    }
}
