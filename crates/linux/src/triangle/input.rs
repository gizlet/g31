//! Checked capture of application vec2 positions. Read exactly the fetched
//! bytes, including for unaligned attributes and tightly packed tails.
use crate::invalid;
use std::io;

pub const MAX_BATCH_DRAWS: usize = 1024;

fn gather(
    bytes: &[u8],
    offset: usize,
    stride: usize,
    count: usize,
    mut index: impl FnMut(usize) -> Option<usize>,
) -> io::Result<Vec<[[f32; 2]; 3]>> {
    if !count.is_multiple_of(3) || count > 3 * MAX_BATCH_DRAWS {
        return Err(invalid("expected complete triangles within batch limit"));
    }
    let pitch = if stride == 0 { 8 } else { stride };
    let mut result = Vec::new();
    result
        .try_reserve_exact(count / 3)
        .map_err(io::Error::other)?;
    for i in 0..count / 3 {
        let mut points = [[0.; 2]; 3];
        for (lane, p) in points.iter_mut().enumerate() {
            let at = index(3 * i + lane)
                .and_then(|v| v.checked_mul(pitch))
                .and_then(|n| offset.checked_add(n))
                .ok_or_else(|| invalid("vertex index or byte offset overflow"))?;
            let pair = bytes
                .get(at..)
                .and_then(<[u8]>::first_chunk::<8>)
                .ok_or_else(|| invalid("vertex input overrun"))?;
            for (component, src) in p.iter_mut().zip(pair.as_chunks::<4>().0) {
                *component = f32::from_le_bytes(*src);
                if !component.is_finite() {
                    return Err(invalid("nonfinite attribute"));
                }
            }
        }
        result.push(points);
    }
    Ok(result)
}

/// Capture exactly count vec2 vertices starting at first. The stride
/// argument is measured in bytes and zero selects tight packing.
pub fn vertex_positions(
    bytes: &[u8],
    offset: usize,
    stride: usize,
    first: usize,
    count: usize,
) -> io::Result<Vec<[[f32; 2]; 3]>> {
    normalized(vertex_pairs(bytes, offset, stride, first, count)?)
}

fn normalized(points: Vec<[[f32; 2]; 3]>) -> io::Result<Vec<[[f32; 2]; 3]>> {
    if points
        .iter()
        .flatten()
        .flatten()
        .any(|n| !(-1.0..=1.0).contains(n))
    {
        return Err(invalid("position outside normalized draw range"));
    }
    Ok(points)
}

/// Raw, finite vec2 attributes, before viewport projection or UV wrapping.
pub fn vertex_pairs(
    bytes: &[u8],
    offset: usize,
    stride: usize,
    first: usize,
    count: usize,
) -> io::Result<Vec<[[f32; 2]; 3]>> {
    gather(bytes, offset, stride, count, |n| first.checked_add(n))
}

/// The index slice is exactly the range referenced by this draw. Elements
/// are unsigned little-endian with width 1, 2 or 4. Apply signed base
/// vertex in wide arithmetic before multiplying by the byte stride.
pub fn indexed_positions(
    bytes: &[u8],
    offset: usize,
    stride: usize,
    indices: &[u8],
    element_bytes: usize,
    base_vertex: i32,
) -> io::Result<Vec<[[f32; 2]; 3]>> {
    normalized(indexed_pairs(
        bytes,
        offset,
        stride,
        indices,
        element_bytes,
        base_vertex,
    )?)
}

/// Same indexing and bounds checks as indexed_positions. Retain all
/// finite object-space or texture coordinates for the linked shader.
pub fn indexed_pairs(
    bytes: &[u8],
    offset: usize,
    stride: usize,
    indices: &[u8],
    element_bytes: usize,
    base_vertex: i32,
) -> io::Result<Vec<[[f32; 2]; 3]>> {
    if !matches!(element_bytes, 1 | 2 | 4) || !indices.len().is_multiple_of(element_bytes) {
        return Err(invalid("invalid index type or incomplete last index"));
    }
    gather(bytes, offset, stride, indices.len() / element_bytes, |n| {
        let at = n * element_bytes;
        let mut word = [0; 4];
        word[..element_bytes].copy_from_slice(&indices[at..at + element_bytes]);
        let value = i64::from(u32::from_le_bytes(word)) + i64::from(base_vertex);
        usize::try_from(value).ok()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    const V: [[f32; 2]; 3] = [[-0.5, -0.25], [0.5, 0.75], [1.0, 0.0]];
    fn data() -> Vec<u8> {
        let mut b = vec![0xa5];
        for p in V {
            for x in p {
                b.extend(x.to_le_bytes());
            }
        }
        b
    }
    #[test]
    fn retain_window_coordinates_and_repeating_uvs() {
        let mut b = data();
        b[1..5].copy_from_slice(&640f32.to_le_bytes());
        b[5..9].copy_from_slice(&(-2.25f32).to_le_bytes());
        assert_eq!(vertex_pairs(&b, 1, 8, 0, 3).unwrap()[0][0], [640., -2.25]);
        assert_eq!(
            indexed_pairs(&b, 1, 8, &[2, 1, 0], 1, 0).unwrap()[0][2],
            [640., -2.25]
        );
        assert!(vertex_positions(&b, 1, 8, 0, 3).is_err());
        assert!(indexed_positions(&b, 1, 8, &[2, 1, 0], 1, 0).is_err());
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            b[1..5].copy_from_slice(&value.to_le_bytes());
            assert!(vertex_pairs(&b, 1, 8, 0, 3).is_err());
            assert!(indexed_pairs(&b, 1, 8, &[2, 1, 0], 1, 0).is_err());
        }
    }

    #[test]
    fn indexed_first_unaligned_and_strided_tails() {
        let b = data();
        assert_eq!(vertex_positions(&b, 1, 0, 0, 3).unwrap(), [V]);
        assert!(vertex_positions(&b[..24], 1, 0, 0, 3).is_err());
        let mut interleaved = vec![3; 14];
        for i in 0..3 {
            interleaved.extend(&b[1 + 8 * i..9 + 8 * i]);
            if i != 2 {
                interleaved.extend([0xff; 5]);
            }
        }
        assert_eq!(vertex_positions(&interleaved, 1, 13, 1, 3).unwrap(), [V]);
        for width in [1, 2, 4] {
            let mut indices = Vec::new();
            for i in [3u32, 1, 2] {
                indices.extend(&i.to_le_bytes()[..width]);
            }
            assert_eq!(
                indexed_positions(&b, 1, 8, &indices, width, -1).unwrap(),
                [[V[2], V[0], V[1]]]
            );
            assert!(indexed_positions(&b, 1, 8, &indices, width, -2).is_err());
            assert!(indexed_positions(&b, 1, 8, &indices[1..], width, 0).is_err());
        }
    }
    #[test]
    fn no_partial_capture_or_wrap() {
        let mut b = data();
        for (offset, stride, first, count) in [
            (0, usize::MAX, 1, 3),
            (0, 8, usize::MAX, 3),
            (usize::MAX, 0, 1, 3),
            (1, 0, 0, 2),
            (1, 0, 0, 6),
            (1, 0, 0, 3075),
        ] {
            assert!(vertex_positions(&b, offset, stride, first, count).is_err());
        }
        assert!(
            vertex_positions(&[], usize::MAX, usize::MAX, usize::MAX, 0)
                .unwrap()
                .is_empty()
        );
        assert!(indexed_positions(&b, 1, 0, &[0; 6], 0, 0).is_err());
        assert!(indexed_positions(&b, 1, 0, &[255; 12], 4, 0).is_err());
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.01, -1.01] {
            b[21..25].copy_from_slice(&bad.to_le_bytes());
            assert!(vertex_positions(&b, 1, 0, 0, 3).is_err());
        }
    }
}
