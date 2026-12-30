use super::*;
use std::sync::Arc;
use triangle::list::AttrFormat;

const ROWS: [[f32; 4]; 4] = [
    [-0.5, -1., 0.125, 0.25],
    [-0.5, 0.75, 0.25, 0.875],
    [0.75, 0.75, 0.875, 0.875],
    [1., -1., 0.875, 0.125],
];

fn snapshot(last: [f32; 4], tail: u16, swapped: bool, inline: bool) -> GeneralMesh {
    let mut vertices = ROWS;
    vertices[3] = last;
    let mut attrs = [RawAttrSpec {
        fmt: RawAttrFmt::F32_2,
        buf_idx: 0,
        offset: 0,
        stride: 16,
    }; triangle::list::MAX_ATTRIBUTES];
    attrs[1].offset = 8;
    if swapped {
        attrs.swap(0, 1);
    }
    let mut raw = RawMesh {
        bufs: vec![RawBuf::Owned(
            vertices
                .into_iter()
                .flatten()
                .flat_map(f32::to_le_bytes)
                .collect(),
        )],
        raw_indices: RawBuf::Owned(
            [12, 13, 14, 12, 14, tail]
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect(),
        ),
        min_id: 12,
        unique: vec![],
        attrs,
        n_attrs: 2,
        n_verts: 4,
        indices_len: 6,
        index_offset: 0,
        input_bytes: 0,
        compact: None,
    };
    assert!(raw.enable_compact());
    let mut first = [[[0.; 4]; 3]; 4];
    for (k, &[x, y, u, v]) in vertices[..3].iter().enumerate() {
        first[0][k] = [x, y, 0., 1.];
        first[1][k] = [u, v, 0., 1.];
    }
    GeneralMesh::new_raw_with_mode(raw, first, inline).unwrap()
}

#[test]
fn xyuv_uses_one_rgba_fetch_and_preserves_general_slots_and_shading() {
    let mesh = Arc::new(snapshot(ROWS[3], 15, false, false));
    let p = shader(false);
    assert!(GeneralMesh::supports_xyuv(&p));
    assert!(!GeneralMesh::supports_xyuv(&shader(true)));
    assert_eq!(mesh.xyuv_bounds(), Some([[-0.5, -1.], [1., 0.75]]));
    let logical = mesh.layout(1).unwrap();
    let physical = mesh.draw_layout(Inputs::Quad).unwrap();
    assert_eq!(
        logical.compact.unwrap().formats[..2],
        [AttrFormat::Rg32F; 2]
    );
    assert_eq!(
        (physical.attrs, physical.streams, physical.stride()),
        (1, 1, 16)
    );
    assert_eq!(physical.input_bytes(), logical.input_bytes());
    assert_eq!(physical.index_offset(), logical.index_offset());
    assert_eq!(mesh.layout(1).unwrap(), logical);
    let mut record = [0; GEOMETRY_BYTES];
    physical.bind_split_fast(&mut record, VA.geometry, VA.code, VA.heap);
    let ptr = |at| u64::from_le_bytes(record[at..at + 8].try_into().unwrap());
    let word = |at| u32::from_le_bytes(record[at..at + 4].try_into().unwrap());
    let desc = (ptr(136) - VA.geometry) as usize;
    assert_eq!(word(desc), AttrFormat::Rgba32F.word0(0));
    assert_eq!(word(desc + 4), 0);
    assert_eq!(record[233] & 3, 2);
    assert_eq!(word(244), 5);
    assert_eq!(ptr(248), VA.code + physical.index_offset() as u64);
    for (&idx, expected) in mesh.staged()[physical.index_offset()..]
        .as_chunks::<2>()
        .0
        .iter()
        .zip([0, 1, 2, 0, 2, 3])
    {
        let i = usize::from(u16::from_le_bytes(idx));
        assert_eq!(i, expected);
        let start = i * physical.stride();
        let actual = std::array::from_fn(|k| {
            f32::from_le_bytes(mesh.staged()[start + k * 4..][..4].try_into().unwrap())
        });
        assert_eq!(actual, ROWS[expected]);
    }
    let texture = image(6);
    let uniforms = vec![0.25; p.uniform_words()];
    let state = RasterState {
        blend: BlendMode::SrcAlpha,
        color_mask: 7,
        scissor: Some([7, 9, 80, 31]),
        ..Default::default()
    };
    let d = general::GeneralDraw {
        mesh: &mesh,
        program: &p,
        uniforms: &uniforms,
        texture: Some(&texture),
        state: &state,
    };
    let head = d.head(INPUT.size, INPUT.stride);
    assert!(std::ptr::eq(head.draw.program, &p));
    assert_eq!(head.draw.uniforms, uniforms);
    assert!(std::ptr::eq(head.texture.unwrap(), &texture));
    assert_eq!(
        head.state.uv,
        Some([[0.125, 0.25], [0.25, 0.875], [0.875, 0.875]])
    );
    assert_eq!(fixed(head.state), state);
    assert!(head.state.position_z.is_none() && head.state.position_w.is_none());
    assert!(
        Group::GeneralMesh(d)
            .check(&head, INPUT.size, INPUT.stride, Inputs::Quad)
            .unwrap()
    );
    // Unit builds force strict auditing and must retain the ordered route.
    let list = ListDraw::GeneralMesh {
        mesh: &mesh,
        program: &p,
        uniforms: &uniforms,
        texture: Some(&texture),
        state: state.into(),
    };
    assert!(
        PreparedLists::prepare_draws(INPUT.size, INPUT.stride, INPUT.clear, &[list], false)
            .unwrap()
            .is_none()
    );
}

#[test]
fn xyuv_rejects_late_bad_vertices_indices_and_incompatible_slots() {
    for lane in 0..4 {
        let mut last = ROWS[3];
        last[lane] = f32::NAN;
        assert!(snapshot(last, 15, false, false).xyuv_bounds().is_none());
    }
    for m in [
        snapshot(ROWS[3], 16, false, false),
        snapshot(ROWS[3], 15, true, false),
        snapshot(ROWS[3], 15, false, true),
    ] {
        assert!(m.xyuv_bounds().is_none());
        assert!(m.draw_layout(Inputs::Quad).is_err());
    }
}
