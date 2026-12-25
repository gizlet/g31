//! Decode only the final descriptor image. No block, CPU offset, or
//! padded-count calculation from the upload path is used as an oracle.
use super::*;

pub(super) fn check_live_outputs(image: &mut [u8], packet: &Packet, base: u64) {
    for record in &packet.draws {
        let fields = ptr(record, 32);
        let split = (fields >> 54) & 63;
        let work = fields & 0xffff_ffff;
        let rows = ((work >> split) + 1) as usize;
        let vertices = ((work & ((1 << split) - 1)) + 1) as usize;
        let encoded = record[66];
        let stride = if rows == 1 {
            vertices
        } else {
            (2 * usize::from(encoded >> 5) + 1) << (encoded & 31)
        };
        assert!(stride >= vertices);
        for i in 0..3 {
            let desc = triangle::VARYING_BUFFERS + 16 * i;
            let address = ptr(record, desc);
            if address == 0 {
                assert_eq!(i, 2);
                break;
            }
            assert_eq!(address & 63, 1);
            let at = ((address & !63) - base) as usize;
            let bounds = ptr(record, desc + 8);
            assert_eq!(bounds as u32, 16);
            assert_eq!((bounds >> 32) as usize, rows * stride * 16);
            for row in 0..rows {
                let start = at + row * stride * 16;
                let output = &mut image[start..start + vertices * 16];
                assert!(output.iter().all(|&v| v == 0xad));
                // Compare the two CPU uploads modulo these VS destinations.
                output.fill(0);
            }
        }
    }
}

#[test]
fn small_lists_and_tightly_spaced_instance_holes_keep_the_bulk_clear() {
    let p = shader(false);
    let texture = image(6);
    let ops = group(&p, &texture, &[0.25; 16], 2);
    let (_, small) = capture(INPUT.size, INPUT.stride, INPUT.clear, &ops, &[2], true)
        .unwrap()
        .unwrap();
    assert!(!small.prefer_sparse_upload(small.data.len()));
    for (vertices, sparse) in [(8, true), (11, false), (31, false), (39, true)] {
        let layout = triangle::native::Layout::new(vertices, 6, 4).unwrap();
        let lists = Lists {
            trace: false,
            scissored: false,
            blocks: vec![Block {
                start: GEOMETRY_BYTES,
                source: 0,
                vertices: 24,
                verts_per_prim: 3,
                inputs: Inputs::Four,
                native: Some(layout),
                general_mesh: None,
                general_inline: false,
            }],
            data: vec![0; layout.input_bytes()],
            shared: None,
            external_meshes: Vec::new(),
            inline_meshes: Vec::new(),
        };
        let bytes = lists.validate(1).unwrap();
        assert_eq!(lists.prefer_sparse_upload(bytes - GEOMETRY_BYTES), sparse);
    }
}
