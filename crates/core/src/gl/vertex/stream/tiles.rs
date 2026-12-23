//! Additional coverage bounds for small, single-instance triangle draws.
use super::Packet;

/// A direct XY export has no cross-axis terms. For a static indexed draw,
/// two cached opposite corners suffice even when the viewport flips Y.
/// Clamp only these outer bounds to the clip volume before pixel conversion.
pub(super) fn direct_xy(
    packet: &Packet,
    max_tris: usize,
    mut push: impl FnMut(f32, f32) -> bool,
) -> bool {
    if let Some(capture) = &packet.general_mesh {
        return capture.mesh.xyuv_bounds().is_some_and(|bounds| {
            bounds
                .into_iter()
                .all(|[x, y]| push(x.clamp(-1., 1.), y.clamp(-1., 1.)))
        });
    }
    !packet.vertices.is_empty()
        && packet.vertices.len() <= max_tris
        && packet.position_w.is_none()
        && packet
            .vertices
            .iter()
            .all(|t| t.iter().all(|&[x, y]| push(x, y)))
}

pub(super) fn narrow(
    packet: &Packet,
    viewport: [i32; 4],
    flip_y: bool,
    clip: [i32; 4],
) -> Option<[i32; 4]> {
    let proof = packet.state.program.tile_position()?;
    let slot = usize::from(proof.attr);
    let values = &packet.state.values;
    let bounds = if let Some(capture) = &packet.general_mesh {
        let mesh = &capture.mesh;
        if mesh.vertices() > 384 || !(1..=128).contains(&mesh.triangles()) {
            return None;
        }
        proof.ndc_bounds(values, mesh.float_vertices(slot)?)?
    } else {
        let n = packet.vertices.len();
        if !(1..=128).contains(&n) || packet.per_instance != n {
            return None;
        }
        if slot == 0 {
            let z = packet.position_z.as_deref();
            let w = packet.position_w.as_deref();
            let width = packet.state.program.position_components();
            if z.map(<[_]>::len) != (width >= 3).then_some(n)
                || w.map(<[_]>::len) != (width == 4).then_some(n)
            {
                return None;
            }
            proof.ndc_bounds(
                values,
                packet.vertices.iter().enumerate().flat_map(|(t, tri)| {
                    std::array::from_fn::<_, 3, _>(|k| {
                        let [x, y] = tri[k];
                        [x, y, z.map_or(0., |c| c[t][k]), w.map_or(1., |c| c[t][k])]
                    })
                }),
            )?
        } else {
            let extra = packet.extra.as_deref()?;
            if slot > 3 || extra.len() != n {
                return None;
            }
            proof.ndc_bounds(values, extra.iter().flat_map(|row| row[slot - 1]))?
        }
    };
    // Restrict the domain before converting to pixel coordinates. Here the
    // viewport center and scales are exactly representable and one outward
    // pixel comfortably covers viewport rounding and subpixel quantization.
    if viewport.iter().any(|v| v.unsigned_abs() > 32768) {
        return None;
    }
    let mut rect = clip;
    for axis in 0..2 {
        let half = f64::from(viewport[axis + 2]) * 0.5;
        let center = f64::from(viewport[axis]) + half;
        let scale = if axis == 1 && flip_y { -half } else { half };
        let a = center + scale * bounds[axis];
        let b = center + scale * bounds[axis + 2];
        if !(a.abs() <= 32768. && b.abs() <= 32768.) {
            return None;
        }
        rect[axis] = rect[axis].max(a.min(b).floor() as i32 - 1);
        rect[axis + 2] = rect[axis + 2].min(a.max(b).ceil() as i32 + 1);
        if rect[axis] >= rect[axis + 2] {
            return None;
        }
    }
    Some(rect)
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use g31_linux::{GeneralMesh, RasterState};

    const VS: &str = "#version 300 es
        in vec4 position;
        void main() {
            float h = uintBitsToFloat(floatBitsToUint(position.w) & 4294967292u);
            gl_Position = vec4(position.xy * h, position.z * position.z, h);
        }";
    const FS: &str = "#version 300 es\nprecision highp float;
        out vec4 c; void main(){ c = vec4(1.0); }";
    const TRI: [[f32; 4]; 3] = [
        [0.75, 0.75, 0.5, 1.],
        [1., 0.75, 0., 0.5],
        [1., 1., -0.5, 2.],
    ];
    const LAYOUT: Layout = Layout {
        multi: false,
        opaque: false,
        flip_y: false,
        attached: true,
        has_depth: false,
        has_stencil: false,
        operations: 1,
    };

    fn mesh(count: usize, last_w: f32) -> indexed::GeneralCapture {
        let (_, offset, len) = GeneralMesh::staged_layout(4, count * 3, 1).unwrap();
        let mut staged = vec![0u8; len];
        let mut last = TRI[0];
        last[3] = last_w;
        for (i, x) in TRI.into_iter().chain([last]).flatten().enumerate() {
            staged[i * 4..][..4].copy_from_slice(&x.to_le_bytes());
        }
        for (dst, id) in staged[offset..]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip([0u16, 1, 2, 3, 1, 2].into_iter().cycle().take(count * 3))
        {
            *dst = id.to_le_bytes();
        }
        let mut first = [[[0.; 4]; 3]; 8];
        first[0] = TRI;
        let mesh = GeneralMesh::new(4, 1, count * 3, staged, first, true).unwrap();
        indexed::GeneralCapture::new(Arc::new(mesh))
    }

    #[test]
    fn odd_edge_and_flip_include_all_tiles_and_bad_w_keeps_the_scissor() {
        let (_session, error) = capture::open_program(0x30a0, [0; 3], VS, FS, false);
        // SAFETY: the client array and index slice stay live through capture.
        unsafe {
            attribute(0, 4, 0x1406, 0, 0, TRI.as_ptr().cast());
            enabled(0);
            elements(TRIANGLES, 3, 0x1401, [0u8, 1, 2].as_ptr().cast());
        }
        assert_eq!(error(), 0);
        assert!(current(|c| {
            let packet = &mut c.inputs.pending[0];
            assert!(packet.state.program.tile_position().is_some());
            let bounds = |p: &Packet, rs| {
                pass_tile_bounds([129, 97], &LAYOUT, std::slice::from_ref(p), Some(&[rs]))
            };
            let expected = Some(([96, 64, 33, 33], [6, 4, 8, 6]));
            assert_eq!(bounds(packet, RasterState::default()), expected);
            // An empty intersection leaves the draw's original scissor intact.
            assert_eq!(
                bounds(
                    packet,
                    RasterState {
                        scissor: Some([0, 0, 64, 32]),
                        ..Default::default()
                    }
                ),
                Some(([0, 0, 64, 32], [0, 0, 3, 1]))
            );
            assert_eq!(
                bounds(
                    packet,
                    RasterState {
                        flip_y: true,
                        ..Default::default()
                    }
                ),
                Some(([96, 0, 33, 32], [6, 0, 8, 1]))
            );
            assert_eq!(
                bounds(
                    packet,
                    RasterState {
                        viewport: Some([7, 4, 60, 60]),
                        ..Default::default()
                    }
                ),
                Some(([32, 32, 64, 32], [2, 2, 5, 3]))
            );
            let rs = RasterState {
                scissor: Some([32, 32, 97, 65]),
                ..Default::default()
            };
            let scissor = Some(([32, 32, 97, 65], [2, 2, 8, 6]));
            packet.position_w.as_mut().unwrap()[0][1] = -1.;
            assert_eq!(bounds(packet, rs), scissor);
            assert_eq!(bounds(packet, RasterState::default()), None);
            packet.vertices.clear();
            packet.position_w = None;
            packet.position_z = None;
            for (count, w, want) in [(80, 0.75, expected), (80, 0., scissor), (129, 2., scissor)] {
                packet.general_mesh = Some(mesh(count, w));
                packet.per_instance = count;
                assert_eq!(bounds(packet, rs), want);
            }
            Ok(true)
        }));
    }
}
