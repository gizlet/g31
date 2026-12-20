//! A multi-attribute list may aggregate several ordinary JM batches.
//! Preserve at least the previous VA reservation per 1024 triangles.
//! This is a budget policy, not a claim about bytes emitted per primitive.
use super::{HEAP_BYTES, input, invalid, io, triangle};

impl super::Lists {
    pub(in crate::triangle::batch) fn has_indexed(&self) -> bool {
        self.blocks.iter().any(|block| block.native.is_some())
    }
}

impl super::Block {
    pub(in crate::triangle) fn heap_load(&self, mesh: bool) -> (bool, usize) {
        // A malformed count must never round down into a smaller heap.
        if let Some(layout) = self.general_mesh {
            let count = layout.triangles();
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
        let n = if self.vertices.is_multiple_of(3) && self.vertices / 3 <= input::MAX_BATCH_DRAWS {
            self.vertices / 3
        } else {
            0
        };
        (mesh, n)
    }
}

pub(in crate::triangle) fn heap_bytes(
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
    if !any_mesh && (super::super::strict_audit() || total <= input::MAX_BATCH_DRAWS) {
        return Ok(HEAP_BYTES);
    }
    u32::try_from(total.div_ceil(input::MAX_BATCH_DRAWS))
        .ok()
        .and_then(|groups| groups.checked_mul(HEAP_BYTES))
        .filter(|&n| n <= triangle::MAX_HEAP_BYTES)
        .ok_or_else(|| invalid("tiler heap budget exceeded"))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packed_mesh_admission_counts_every_actual_primitive() {
        let bytes = |sizes: &[(bool, usize)]| heap_bytes(sizes.iter().copied()).unwrap();
        assert_eq!(bytes(&[(true, 1024)]), HEAP_BYTES);
        assert_eq!(bytes(&[(false, 1024), (true, 1)]), 2 * HEAP_BYTES);
        assert_eq!(bytes(&[(true, 1023), (false, 2)]), 2 * HEAP_BYTES);
        assert_eq!(bytes(&[(false, 64); 32]), HEAP_BYTES);
        assert_eq!(bytes(&[(true, 352); 68]), 48 << 20);
        assert_eq!(bytes(&[(true, 252); 64]), 32 << 20);
        assert_eq!(bytes(&[(true, 1024); 32]), 64 << 20);
        assert!(heap_bytes([(true, 1024); 33].into_iter()).is_err());
        assert!(heap_bytes(std::iter::empty()).is_err());
        assert_eq!(bytes(&[(true, 23936)]), 48 << 20);
        assert!(heap_bytes([(false, 1025)].into_iter()).is_err());
        for n in [0, 32769, usize::MAX] {
            assert!(heap_bytes([(true, n)].into_iter()).is_err());
        }
    }
}
