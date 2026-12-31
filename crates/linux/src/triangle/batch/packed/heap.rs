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
