use super::*;
mod outputs;
mod xyuv;
use crate::{
    BlendMode, Primitive, SampledImage,
    submit::faults,
    triangle::{INPUT, ptr, raster::ImageView},
};
use g31_compiler::graphics::{compile_sampled_fragment, compile_uv_vertex, link};
use outputs::check_live_outputs;

const VA: Addresses = Addresses {
    geometry: 0x02000000,
    fragment: 0x03000000,
    code: 0x04000000,
    heap: 0x05000000,
    target: 0x06000000,
};

fn mapping(handle: u32, size: u64) -> Mapping {
    Mapping {
        file: 1,
        handle,
        generation: u64::from(handle),
        gpu_va: u64::from(handle + 1) << 24,
        size,
        reservation: u64::from(handle),
        bda: false,
    }
}

fn image(handle: u32) -> SampledImage {
    let device = faults::fixture();
    SampledImage::new(ImageView {
        second: None,
        buffer: Buffer::retirement_fixture_at(&device, handle),
        source: None,
        attachment_load: false,
        info: TextureInfo::probe(mapping(handle, 4096)),
    })
}

fn shader(colored: bool) -> Program {
    let (vs, fs) = if colored {
        (
            include_str!("../../../../../compiler/tests/shaders/colored.vert"),
            include_str!("../../../../../compiler/tests/shaders/colored.frag"),
        )
    } else {
        (
            "#version 300 es\nprecision highp float;in vec2 pos;in vec2 uv;uniform vec4 shift;out vec2 coord;void main(){coord=uv*shift.zw+shift.xy;gl_Position=vec4(pos,0.0,1.0);}",
            "#version 300 es\nprecision highp float;in vec2 coord;uniform sampler2D src;uniform vec4 tint;out vec4 color;void main(){vec4 t=texture(src,coord);color=vec4(t.rgb*tint.rgb,t.a*tint.a);}",
        )
    };
    link(
        &compile_uv_vertex(vs).unwrap(),
        &compile_sampled_fragment(fs).unwrap(),
    )
    .unwrap()
}

fn group<'a>(
    program: &'a Program,
    tex: &'a SampledImage,
    uniforms: &'a [f32],
    n: usize,
) -> Vec<RenderOp<'a>> {
    let color = program.color_attribute().is_some();
    (0..n)
        .map(|i| {
            RenderOp::Draw(RasterDraw {
                extra: None,
                texture: Some(tex),
                occlusion: None,
                draw: BatchDraw {
                    program,
                    uniforms: &uniforms[..program.uniform_words()],
                    triangle: INPUT,
                },
                state: RasterState {
                    uv: Some([[0., 0.], [1., 0.], [i as f32, 1.]]),
                    position_z: color.then_some([0., 0.5, 0.75]),
                    colors: color.then_some([[i as f32 / 64., 0., 1., 1.]; 3]),
                    blend: BlendMode::SrcAlpha,
                    primitive_id: i as u32,
                    ..Default::default()
                },
            })
        })
        .collect()
}
fn check(p: &Plan<'_>, packet: &Packet, maps: [Mapping; 5]) -> io::Result<[Vec<u32>; 2]> {
    let (space, a, b) = p.graph(packet, maps)?;
    let js1 = space.check(&a).map_err(io::Error::other)?;
    let js0 = space.check(&b).map_err(io::Error::other)?;
    Ok([js1.handles().to_vec(), js0.handles().to_vec()])
}

#[test]
fn both_layouts_cover_exact_ranges_and_both_job_slots() {
    let a = shader(false);
    let b = shader(true);
    let first = image(6);
    let second = image(7);
    let values = [1.; 20];
    let mut ops = group(&a, &first, &values, 3);
    ops.extend(group(&b, &second, &values, 64));
    let (draws, lists) = capture(INPUT.size, INPUT.stride, INPUT.clear, &ops, &[3, 64], true)
        .unwrap()
        .unwrap();
    assert_eq!(draws.len(), 2);
    let heads = 2 * GEOMETRY_BYTES;
    let first_size = 3 * 192;
    assert_eq!(lists.blocks[0].start, heads);
    assert_eq!(lists.blocks[1].start, heads + first_size);
    let total = heads + first_size + 192 * 96;
    assert_eq!(lists.data.len() + heads, total);
    let float = |at: usize| f32::from_le_bytes(lists.data[at..at + 4].try_into().unwrap());
    assert_eq!(float(8 * 16 + 8), 2.);
    assert_eq!(float(first_size + 191 * 48 + 8), 0.75);
    assert_eq!(float(first_size + 191 * 48 + 16), 63.);
    assert_eq!(float(first_size + 191 * 48 + 32), 63. / 64.);
    let commands: Vec<_> = draws.iter().map(|d| d.draw).collect();
    let mut plan = Plan::new(&commands).unwrap();
    plan.packed = Some(&lists);
    for (i, item) in draws.iter().enumerate() {
        plan.states[i] = item.state;
        plan.bind_texture(i, item.texture.unwrap()).unwrap();
    }
    plan.depth = Some(DepthInfo {
        format: crate::DepthFormat::D24S8,
        offset: 0,
        layout: crate::StorageLayout::Linear,
        mapping: mapping(8, 16384),
        stride: 256,
        depth: 1.,
        stencil: 7,
    });
    plan.link_blends().unwrap();
    let mut packet = plan.encode(VA, 0x809).unwrap();
    let maps = [
        mapping(1, total as u64),
        mapping(2, 4096),
        mapping(3, 65536),
        mapping(4, 2 << 20),
        mapping(5, 16384),
    ];
    let pins = [vec![1, 3, 4, 6, 7], vec![1, 2, 3, 4, 5, 6, 7, 8]];
    assert_eq!(check(&plan, &packet, maps).unwrap(), pins);
    assert_eq!(
        ptr(&packet.draws[1], 768),
        (VA.geometry + (heads + first_size) as u64) | 1
    );
    let spans = lists.upload_ranges().unwrap();
    let headers = packet.draws.as_flattened();
    let mut clean = vec![0; total];
    spans.copy(&mut clean, headers, &lists.data);
    let mut reused = vec![0xad; total];
    assert!(lists.prefer_sparse_upload(total - heads));
    spans.reset_padding(&mut reused, &lists);
    spans.copy(&mut reused, headers, &lists.data);
    check_live_outputs(&mut reused, &packet, VA.geometry);
    assert!(reused == clean, "a stale input or padding byte survived");
    let mut truncated = maps;
    truncated[0].size -= 1;
    assert!(check(&plan, &packet, truncated).is_err());
    for (index, offset) in [
        (0, 32),
        (0, 224),
        (0, 244),
        (0, 336),
        (0, 768),
        (0, 776),
        (0, 780),
        (0, 1856),
        (1, 1872),
        (1, 1900),
        (1, 352),
        (1, 264),
        (1, 212),
    ] {
        packet.draws[index][offset] ^= 64;
        assert!(check(&plan, &packet, maps).is_err(), "{index} {offset}");
        packet.draws[index][offset] ^= 64;
    }
    let saved = packet.draws[1];
    for at in [336, 768, 1856, 1872] {
        let old = ptr(&packet.draws[0], at).to_le_bytes();
        packet.draws[1][at..at + 8].copy_from_slice(&old);
        assert!(check(&plan, &packet, maps).is_err(), "{at}");
        packet.draws[1] = saved;
    }
    assert_eq!(check(&plan, &packet, maps).unwrap(), pins);
}

fn item<'b, 'a>(op: &'b mut RenderOp<'a>) -> &'b mut RasterDraw<'a> {
    let RenderOp::Draw(item) = op else {
        panic!("expected draw")
    };
    item
}

fn collect<'a>(
    ops: &[RenderOp<'a>],
    sizes: &[usize],
) -> io::Result<Option<(Vec<RasterDraw<'a>>, Lists<'a>)>> {
    capture(
        INPUT.size,
        INPUT.stride,
        [1, 2, 3, 4].into(),
        ops,
        sizes,
        false,
    )
}

#[test]
fn fallback_is_decided_for_the_whole_pass_before_any_submit() {
    let p = shader(true);
    let other = shader(true);
    let texture = image(6);
    let alias = texture.clone();
    let values = [1.; 20];
    let shifted = [2.; 20];
    let mut ops = group(&p, &texture, &values, 2);
    ops.extend(group(&p, &texture, &values, 2));
    let base = ops[3];
    let sizes = [2, 2];
    let (reps, _) = collect(&ops, &sizes).unwrap().unwrap();
    assert!(
        reps.iter()
            .all(|r| r.draw.triangle.clear == [1, 2, 3, 4].into())
    );
    for change in 0..14 {
        let draw = item(&mut ops[3]);
        match change {
            0 => draw.draw.program = &other,
            1 => draw.draw.uniforms = &shifted,
            2 => draw.texture = Some(&alias),
            3 => draw.texture = None,
            4 => draw.state.scissor = Some([0, 0, 1, 1]),
            5 => draw.state.color_mask = 5,
            6 => draw.state.blend = BlendMode::Replace,
            7 => draw.state.instance_id = 1,
            8 => draw.state.primitive_id = 0,
            9 => draw.state.flip_y = true,
            10 => draw.state.primitive = crate::Primitive::Lines,
            11 => draw.state.position_w = Some([1.; 3]),
            12 => draw.state.flat_integer = Some(42),
            _ => ops[3] = RenderOp::Clear(Default::default()),
        }
        assert!(collect(&ops, &sizes).unwrap().is_none(), "change {change}");
        ops[3] = base;
    }
    for change in 0..5 {
        let draw = item(&mut ops[3]);
        match change {
            0 => draw.draw.triangle.points[2][1] = f32::INFINITY,
            1 => draw.draw.triangle.stride += 64,
            2 => draw.state.position_z = None,
            3 => draw.state.colors.as_mut().unwrap()[2][3] = f32::NAN,
            _ => draw.state.uv = None,
        }
        assert!(collect(&ops, &sizes).is_err(), "change {change}");
        ops[3] = base;
    }
    for bad in [
        &[][..],
        &[4],
        &[3],
        &[usize::MAX, 1],
        &[1, 3],
        &[2, 2, 2],
        &[0, 2, 2],
    ] {
        assert!(collect(&ops, bad).unwrap().is_none());
    }
    let device = faults::fixture();
    let dst = Buffer::retirement_fixture(&device);
    let attachment = ColorAttachment {
        buffer: &dst,
        size: INPUT.size,
        stride: INPUT.stride,
        bgra: false,
    };
    let clear = ColorLoad::Clear(INPUT.clear);
    for (load, restore, bgra) in [
        (ColorLoad::Keep, false, false),
        (clear, true, false),
        (clear, false, true),
    ] {
        let target = ColorAttachment { bgra, ..attachment };
        assert!(
            device
                .try_render_packed(target, 0, load, &ops, &sizes, None, restore, &[])
                .unwrap()
                .is_none()
        );
    }
    assert!(
        device
            .try_render_packed(attachment, 1, clear, &ops, &sizes, None, false, &[])
            .is_err()
    );
}

#[test]
fn tile_budget_rounds_outward_and_counts_only_clipped_tiles() {
    assert_eq!(tiles([65, 33], None), 15);
    assert_eq!(tiles([65, 33], Some([15, 15, 2, 2])), 4);
    assert_eq!(tiles([65, 33], Some([-1, -3, 17, 19])), 1);
    assert_eq!(tiles([65, 33], Some([64, 32, i32::MAX, i32::MAX])), 1);
    assert_eq!(tiles([65, 33], Some([i32::MAX, 1, i32::MAX, 1])), 0);
    assert_eq!(tiles([65, 33], Some([15, 1, 0, 16])), 0);
    assert_eq!(tiles([65, 33], Some([1, 1, -1, 2])), 15);

    let p = shader(true);
    let texture = image(6);
    let values = [1.; 20];
    let mut ops = group(&p, &texture, &values, 64).repeat(32);
    assert!(collect(&ops[..1024], &[64; 16]).unwrap().is_some());
    assert!(collect(&ops[..1088], &[64; 17]).unwrap().is_none());
    for op in &mut ops {
        item(op).state.scissor = Some([0, 0, 32, 64]);
    }
    let (records, mut lists) = collect(&ops, &[64; 32]).unwrap().unwrap();
    assert_eq!(records.len(), 32);
    assert_eq!(lists.data.len(), 2048 * 3 * 96);
    assert!(lists.data.len() + records.len() * GEOMETRY_BYTES <= LIMIT);
    assert!(lists.validate(records.len()).is_ok());
    lists.data.pop();
    assert!(lists.validate(records.len()).is_err());
    let sizes = [&[64; 32][..], &[2]].concat();
    ops.extend(group(&p, &texture, &values, 2));
    assert!(collect(&ops, &sizes).unwrap().is_none());
    assert!(
        collect(&group(&p, &texture, &values, 65), &[65])
            .unwrap()
            .is_none()
    );
    let small = group(&p, &texture, &values, 2).repeat(65);
    assert!(collect(&small[..128], &[2; 64]).unwrap().is_some());
    assert!(collect(&small, &[2; 65]).unwrap().is_none());
}
mod mesh;

#[test]
fn packed_forward_replacements_pin_both_textures_and_protect_the_blended_tail() {
    let vs=compile_uv_vertex("#version 300 es\nin vec2 pos;in vec2 uv;out vec2 v;void main(){v=uv;gl_Position=vec4(pos,0.0,1.0);}").unwrap();
    let fs=compile_sampled_fragment("#version 300 es\nprecision highp float;in vec2 v;uniform sampler2D a;uniform sampler2D b;out vec4 color;void main(){color=texture(a,v)+texture(b,v);}").unwrap();
    let program = link(&vs, &fs).unwrap();
    let mut src = image(6);
    src.second = Some(image(7));
    let mut ops = group(&program, &src, &[], 2);
    for op in &mut ops {
        let RenderOp::Draw(r) = op else {
            unreachable!()
        };
        r.state.blend = BlendMode::Replace;
    }
    ops.extend(group(&program, &src, &[], 2));
    let (draws, lists) = capture(INPUT.size, INPUT.stride, INPUT.clear, &ops, &[2, 2], false)
        .unwrap()
        .unwrap();
    let commands: Vec<_> = draws.iter().map(|s| s.draw).collect();
    let mut plan = Plan::new(&commands).unwrap();
    plan.packed = Some(&lists);
    for (i, item) in draws.iter().enumerate() {
        plan.states[i] = item.state;
        plan.bind_texture(i, item.texture.unwrap()).unwrap();
    }
    plan.link_blends().unwrap();
    let maps = [
        mapping(1, 2 * GEOMETRY_BYTES as u64 + lists.data.len() as u64),
        mapping(2, 4096),
        mapping(3, 65536),
        mapping(4, 2 << 20),
        mapping(5, 16384),
    ];
    let cold = plan.encode(VA, 0x209).unwrap();
    let pins = check(&plan, &cold, maps).unwrap();
    assert_eq!(pins, [vec![1, 3, 4, 6, 7], vec![1, 2, 3, 4, 5, 6, 7]]);
    plan.forward = forward::Policy::new(true);
    let mut active = plan.encode(VA, 0x209).unwrap();
    assert_eq!(pins, check(&plan, &active, maps).unwrap());
    assert_eq!(cold.fragment, active.fragment);
    assert_eq!(ptr(&active.draws[0], 528) as u32, 0x182a00);
    // Blended tail gets BeKilled (bit 20) only, never Kill (bit 19).
    assert_eq!(ptr(&active.draws[1], 528) as u32, 0x102a00);
    for (i, byte) in [
        (0, 529),
        (1, 529),
        (0, 530),
        (1, 530),
        (0, 352),
        (1, 360),
        (0, 244),
    ] {
        active.draws[i][byte] ^= 8;
        assert!(check(&plan, &active, maps).is_err());
        active.draws[i][byte] ^= 8;
    }
}

#[test]
fn frozen_textured_arrays_match_row_jobs_in_both_layouts_and_reject_bad_tails() {
    let texture = image(6);
    let banks = [[1f32; 20], [0.25; 20]];
    for color in [false, true] {
        let p = shader(color);
        let mut rows = Vec::new();
        for (n, bank) in banks.iter().enumerate() {
            let mut group = group(&p, &texture, bank, 32);
            for row in &mut group {
                // Match the GL recorder's unused fixed-shader color.
                item(row).draw.triangle.color = [0; 4];
                item(row).state.scissor = Some([32 * n as i32, 0, 32, 64]);
            }
            rows.extend(group);
        }
        let point = [INPUT.points; 32];
        let z = [[0., 0.5, 0.75]; 32];
        let uv = std::array::from_fn::<_, 32, _>(|i| [[0., 0.], [1., 0.], [i as f32, 1.]]);
        let colors = std::array::from_fn::<_, 32, _>(|i| [[i as f32 / 64., 0., 1., 1.]; 3]);
        let (heads, lists) = capture(
            INPUT.size,
            INPUT.stride,
            INPUT.clear,
            &rows,
            &[32, 32],
            false,
        )
        .unwrap()
        .unwrap();
        let encode = |heads: &[RasterDraw<'_>], lists: &Lists| {
            let cmds: Vec<_> = heads.iter().map(|h| h.draw).collect();
            let mut plan = Plan::new(&cmds).unwrap();
            plan.packed = Some(lists);
            for (i, h) in heads.iter().enumerate() {
                plan.states[i] = h.state;
                plan.bind_texture(i, h.texture.unwrap()).unwrap();
            }
            plan.link_blends().unwrap();
            let image = plan.encode(VA, 0x209).unwrap();
            let n = lists.validate(2).unwrap();
            let maps = [
                mapping(1, n as u64),
                mapping(2, 4096),
                mapping(3, 65536),
                mapping(4, 2 << 20),
                mapping(5, 16384),
            ];
            assert_eq!(
                check(&plan, &image, maps).unwrap(),
                [vec![1, 3, 4, 6], vec![1, 2, 3, 4, 5, 6]]
            );
            let mut out = vec![0; n];
            lists
                .upload_ranges()
                .unwrap()
                .copy(&mut out, image.draws.as_flattened(), &lists.data);
            (out, image.fragment, plan.code)
        };
        let prepare = |xy: &[[[f32; 2]; 3]], uv: &[[[f32; 2]; 3]], colors: &[[[f32; 4]; 3]]| {
            let arrays = [0, 1].map(|n| {
                ListDraw::arrays(TriangleArrays {
                    program: &p,
                    uniforms: &banks[n][..p.uniform_words()],
                    texture: Some(&texture),
                    state: (RasterState {
                        scissor: Some([32 * n as i32, 0, 32, 64]),
                        blend: BlendMode::SrcAlpha,
                        ..Default::default()
                    })
                    .into(),
                    per_instance: 32,
                    points: xy,
                    z: color.then_some(&z),
                    uv: Some(uv),
                    colors: color.then_some(colors),
                    extra: None,
                })
            });
            PreparedLists::prepare_draws(INPUT.size, INPUT.stride, INPUT.clear, &arrays, false)
                .map(|v| v.map(|a| encode(&a.draws, &a.lists)))
        };
        let arrays = prepare(&point, &uv, &colors).unwrap().unwrap();
        assert!(encode(&heads, &lists) == arrays);
        assert!(prepare(&point, &uv[..31], &colors).is_err());
        let mut bad = point;
        bad[31][2][1] = f32::NAN;
        assert!(prepare(&bad, &uv, &colors).is_err());
        let mut bad = uv;
        bad[31][2][1] = f32::INFINITY;
        assert!(prepare(&point, &bad, &colors).is_err());
        if color {
            let mut bad = colors;
            bad[31][2][3] = f32::NEG_INFINITY;
            assert!(prepare(&point, &uv, &bad).is_err());
        }
    }
}

#[test]
fn preload_programs_match_packed_quad_inputs() {
    let color = color_preload_program().unwrap();
    assert_eq!(Inputs::for_program(color), Some(Inputs::Quad));
    assert_eq!(color.output_mask(), 1);
    assert!(color.needs_sampled_image());
    assert!(!color.restores_depth());
    assert!(compatible(color));

    let depth = depth_only_restore_program().unwrap();
    assert_eq!(Inputs::for_program(depth), Some(Inputs::Quad));
    assert_eq!(depth.output_mask(), 0);
    assert!(depth.needs_sampled_image());
    assert!(depth.restores_depth());
    assert!(
        RasterState::depth_only_restore()
            .validate_raster([64, 64], true)
            .is_ok()
    );

    let clear = clear_quad_program().unwrap();
    assert_eq!(
        Inputs::for_program(clear),
        Some(Inputs::General {
            attrs: 1,
            streams: 0,
            integers: Integers::default(),
        })
    );
    assert_eq!(clear.uniform_words(), 4);
    assert_eq!(clear.output_mask(), 1);
    assert!(!clear.needs_sampled_image());
    assert!(!clear.restores_depth());
    assert!(compatible(clear));
    let pts = [
        [[-1.0f32, -1.0], [1.0, -1.0], [-1.0, 1.0]],
        [[1.0f32, -1.0], [1.0, 1.0], [-1.0, 1.0]],
    ];
    let fill = [0.25f32, 0.5, 0.75, 1.0];
    let draw = ListDraw::arrays(TriangleArrays {
        program: clear,
        uniforms: &fill,
        texture: None,
        state: (RasterState {
            scissor: Some([4, 4, 16, 16]),
            ..Default::default()
        })
        .into(),
        per_instance: 2,
        points: &pts,
        z: None,
        uv: None,
        colors: None,
        extra: None,
    });
    assert!(
        PreparedLists::prepare_draws([64, 64], 256, [0; 4].into(), &[draw], false)
            .unwrap()
            .is_some()
    );
}

#[test]
fn non_general_fast_clone_preserves_compact_and_non_compact_attr_tables() {
    use std::sync::Arc;
    let prog = shader(true);
    assert!(!prog.is_general());
    let tex = image(8);
    let values = [1.0f32; 20];
    let first = [[[0.0f32; 4]; 3]; 4];

    let make_compact = || {
        let mut vbo = vec![0u8; 4 * 24];
        for v in 0..4 {
            let b = v * 24;
            vbo[b..b + 4].copy_from_slice(&(v as f32 * 0.25).to_le_bytes());
            vbo[b + 20..b + 24].copy_from_slice(&[255, 128, 64, 255]);
        }
        let idx: Vec<u8> = [0u16, 1, 2, 2, 1, 3]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        let (_s, index_offset, input_bytes) = GeneralMesh::staged_layout(4, 6, 3).unwrap();
        let mut attrs = [RawAttrSpec {
            fmt: RawAttrFmt::Const([0; 4]),
            buf_idx: 0,
            offset: 0,
            stride: 0,
        }; triangle::list::MAX_ATTRIBUTES];
        attrs[0] = RawAttrSpec {
            fmt: RawAttrFmt::F32_3,
            buf_idx: 0,
            offset: 0,
            stride: 24,
        };
        attrs[1] = RawAttrSpec {
            fmt: RawAttrFmt::F32_2,
            buf_idx: 0,
            offset: 12,
            stride: 24,
        };
        attrs[2] = RawAttrSpec {
            fmt: RawAttrFmt::U8N4,
            buf_idx: 0,
            offset: 20,
            stride: 24,
        };
        let mut raw = RawMesh {
            bufs: vec![RawBuf::Owned(vbo)],
            raw_indices: RawBuf::Owned(idx),
            min_id: 0,
            unique: Vec::new(),
            attrs,
            n_attrs: 3,
            n_verts: 4,
            indices_len: 6,
            index_offset,
            input_bytes,
            compact: None,
        };
        assert!(raw.enable_compact());
        Arc::new(GeneralMesh::new_raw(raw, first).unwrap())
    };
    let make_expanded = || {
        let (_s, index_offset, input_bytes) = GeneralMesh::staged_layout(4, 6, 3).unwrap();
        let mut staged = vec![0u8; input_bytes];
        for (k, id) in [0u16, 1, 2, 2, 1, 3].into_iter().enumerate() {
            staged[index_offset + k * 2..index_offset + k * 2 + 2]
                .copy_from_slice(&id.to_le_bytes());
        }
        Arc::new(GeneralMesh::new(4, 3, 6, staged, first, true).unwrap())
    };

    let m0 = make_compact();
    let m1 = make_expanded();
    let m2 = make_compact();
    let state = RasterState {
        blend: BlendMode::SrcAlpha,
        ..Default::default()
    };
    let inputs = Inputs::for_program(&prog).unwrap();
    let meshes = [m0, m1, m2];
    let mut blocks = Vec::new();
    let mut draws = Vec::new();
    let mut end = meshes.len() * GEOMETRY_BYTES;
    for m in &meshes {
        let gm_layout = m.layout(inputs.streams() as u8).unwrap();
        let block = Block {
            start: end,
            source: 0,
            inputs,
            vertices: m.primitives() * 3,
            verts_per_prim: 3,
            native: None,
            general_mesh: Some(gm_layout),
            general_inline: true,
        };
        assert_eq!(block.primitive_count().unwrap(), m.primitives());
        for width in [1, 2] {
            let malformed = Block {
                verts_per_prim: width,
                ..block
            };
            assert!(malformed.primitive_count().is_err());
        }
        end += block.bytes().unwrap();
        blocks.push(block);
        draws.push(
            general::GeneralDraw {
                mesh: m,
                program: &prog,
                uniforms: &values[..prog.uniform_words()],
                texture: Some(&tex),
                state: &state,
            }
            .head(INPUT.size, INPUT.stride),
        );
    }
    let lists = Lists {
        trace: false,
        scissored: false,
        blocks,
        data: Vec::new(),
        shared: None,
        external_meshes: Vec::new(),
        inline_meshes: meshes.iter().map(|m| Some(&**m)).collect(),
    };
    let commands: Vec<_> = draws.iter().map(|d| d.draw).collect();
    let mut plan = Plan::new(&commands).unwrap();
    plan.packed = Some(&lists);
    for (i, d) in draws.iter().enumerate() {
        plan.states[i] = d.state;
        plan.bind_texture(i, d.texture.unwrap()).unwrap();
    }
    plan.link_blends().unwrap();
    plan.materialize_code().unwrap();

    let base_bytes = end;
    let aux_bytes = plan.aux_bytes(base_bytes);
    let mut dst_slice = vec![0u8; base_bytes + aux_bytes];
    let mut frag_buf = [0u8; g31_bifrost::MAX_CLEAR_BYTES];
    let mesh_slices = vec![None; draws.len()];
    plan.encode_packed_into_slice(
        &mut dst_slice,
        &mut frag_buf,
        VA,
        0x809,
        &mesh_slices,
        &lists,
        base_bytes,
        aux_bytes > 0,
    )
    .unwrap();

    let word =
        |slice: &[u8], off: usize| u32::from_le_bytes(slice[off..off + 4].try_into().unwrap());
    let u64_at =
        |slice: &[u8], off: usize| u64::from_le_bytes(slice[off..off + 8].try_into().unwrap());
    let expected_compact = [
        g31_bifrost::triangle::list::AttrFormat::Rgb32F.word0(0),
        g31_bifrost::triangle::list::AttrFormat::Rg32F.word0(0),
        g31_bifrost::triangle::list::AttrFormat::Rgba8Unorm.word0(0),
    ];
    let expected_offsets = [0u32, 12, 20];

    // Draw 0 (cold compact) and Draw 2 (fast-cloned compact) must both point to their own
    // populated EXTENDED_INPUT compact attribute table (never all zeros).
    for di in [0usize, 2] {
        let base = di * GEOMETRY_BYTES;
        let rec = &dst_slice[base..base + GEOMETRY_BYTES];
        assert_eq!(
            u64_at(rec, 136),
            VA.geometry + (base + g31_bifrost::triangle::EXTENDED_INPUT) as u64,
            "draw {di} attr table pointer mismatch"
        );
        for s in 0..3 {
            assert_eq!(
                word(rec, g31_bifrost::triangle::EXTENDED_INPUT + s * 8),
                expected_compact[s],
                "draw {di} compact attr {s} format missing/zero"
            );
            assert_eq!(
                word(rec, g31_bifrost::triangle::EXTENDED_INPUT + s * 8 + 4),
                expected_offsets[s],
                "draw {di} compact attr {s} offset mismatch"
            );
        }
    }

    // Draw 1 (non-compact after compact Draw 0) must NOT reuse Draw 0's compact table;
    // its attribute table must decode 3x RGBA32F at offsets 0, 16, 32.
    let base1 = GEOMETRY_BYTES;
    let rec1 = &dst_slice[base1..base1 + GEOMETRY_BYTES];
    let tbl1_va = u64_at(rec1, 136);
    assert_ne!(
        tbl1_va,
        VA.geometry + g31_bifrost::triangle::EXTENDED_INPUT as u64,
        "non-compact draw 1 must not reuse compact draw 0 attr table"
    );
    let tbl1_off = (tbl1_va - VA.geometry) as usize;
    for s in 0..3 {
        assert_eq!(
            word(&dst_slice, tbl1_off + s * 8),
            (191 << 22) | (1 << 9),
            "draw 1 attr {s} must be RGBA32F"
        );
        assert_eq!(
            word(&dst_slice, tbl1_off + s * 8 + 4),
            (s * 16) as u32,
            "draw 1 attr {s} offset mismatch"
        );
    }
}

#[test]
fn four_sample_lists_preserve_masks_and_require_the_last_color_and_depth_planes() {
    let program = shader(true);
    let tex = image(6);
    let values = [1.; 20];
    let mut ops = group(&program, &tex, &values, 4);
    for (i, op) in ops.iter_mut().enumerate() {
        let state = &mut item(op).state;
        state.primitive_id = (i % 2) as u32;
        state.sample_mask = if i < 2 { 0b1010 } else { 0b0101 };
        state.depth = Some(crate::DepthTest {
            compare: crate::Compare::Less,
            write: i < 2,
        });
    }
    let (draws, lists) = capture(INPUT.size, INPUT.stride, INPUT.clear, &ops, &[2, 2], true)
        .unwrap()
        .unwrap();
    let heads: Vec<_> = draws.iter().map(|d| d.draw).collect();
    let mut plan = Plan::new(&heads).unwrap();
    plan.mode = SampleMode::Layered4;
    plan.packed = Some(&lists);
    plan.depth = Some(DepthInfo {
        format: crate::DepthFormat::D24S8,
        mapping: mapping(7, 4 * 16384),
        offset: 0,
        stride: 256,
        depth: 1.,
        stencil: 0,
        layout: crate::StorageLayout::Linear,
    });
    for (i, d) in draws.iter().enumerate() {
        plan.states[i] = d.state;
        plan.bind_texture(i, d.texture.unwrap()).unwrap();
    }
    plan.link_blends().unwrap();
    let image = plan.encode(VA, 0x809).unwrap();
    let mut maps = [
        mapping(1, 65536),
        mapping(2, 4096),
        mapping(3, 65536),
        mapping(4, 2 << 20),
        mapping(5, 4 * 16384),
    ];
    let pins = check(&plan, &image, maps).unwrap();
    assert!(pins[1].contains(&5) && pins[1].contains(&7));
    let bytes = lists.validate(draws.len()).unwrap();
    let mut buf = vec![0u8; bytes];
    let mut fs = [0; g31_bifrost::MAX_CLEAR_BYTES];
    plan.encode_packed_into_slice(
        &mut buf,
        &mut fs,
        VA,
        0x809,
        &[None, None],
        &lists,
        bytes,
        false,
    )
    .unwrap();
    for (i, state) in plan.states.iter().enumerate() {
        let start = i * GEOMETRY_BYTES;
        let d = &buf[start..start + GEOMETRY_BYTES];
        state
            .validate_samples(d.try_into().unwrap(), SampleMode::Layered4)
            .unwrap();
        assert_eq!(&d[544..552], &image.draws[i][544..552]);
    }
    assert_eq!(
        &fs[..plan.fragment_bytes()],
        &image.fragment[..plan.fragment_bytes()]
    );
    maps[4].size -= 1;
    assert!(check(&plan, &image, maps).is_err());
    maps[4].size += 1;
    plan.depth.as_mut().unwrap().mapping.size -= 1;
    assert!(check(&plan, &image, maps).is_err());

    plan.depth.as_mut().unwrap().mapping.size += 1;
    maps[4].size = 16384;
    plan.mode = SampleMode::Resolve4;
    let with_store = plan.encode(VA, 0x809).unwrap();
    assert!(check(&plan, &with_store, maps).is_err());
    plan.store_zs = false;
    let tile = plan.encode(VA, 0x809).unwrap();
    let pins = check(&plan, &tile, maps).unwrap();
    assert!(pins[1].contains(&5) && pins[1].contains(&6));
    assert!(!pins[1].contains(&7));
    plan.encode_packed_into_slice(
        &mut buf,
        &mut fs,
        VA,
        0x809,
        &[None, None],
        &lists,
        bytes,
        false,
    )
    .unwrap();
    assert_eq!(
        &fs[..plan.fragment_bytes()],
        &tile.fragment[..plan.fragment_bytes()]
    );
    assert_eq!(ptr(&fs, 40) & 63, 1);
    assert_eq!(ptr(&fs, 224), VA.target);
    for (i, state) in plan.states.iter().enumerate() {
        let at = i * GEOMETRY_BYTES;
        state
            .validate_samples(
                buf[at..at + GEOMETRY_BYTES].try_into().unwrap(),
                SampleMode::Resolve4,
            )
            .unwrap();
    }
}

#[test]
fn packed_d16_depth_tests_write_one_plane_in_both_encoders() {
    let first = shader(true);
    let second = shader(false);
    let texture = image(6);
    let mut ops = group(&first, &texture, &[1.; 20], 2);
    ops.extend(group(&second, &texture, &[1.; 20], 2));
    for (i, op) in ops.iter_mut().enumerate() {
        let state = &mut item(op).state;
        state.primitive_id = (i % 2) as u32;
        state.depth = Some(crate::DepthTest {
            compare: crate::Compare::Less,
            write: i < 2,
        });
        state.color_mask = 0;
    }
    let (draws, lists) = capture(INPUT.size, INPUT.stride, INPUT.clear, &ops, &[2, 2], true)
        .unwrap()
        .unwrap();
    let commands: Vec<_> = draws.iter().map(|d| d.draw).collect();
    let mut plan = Plan::new(&commands).unwrap();
    plan.packed = Some(&lists);
    plan.depth = Some(DepthInfo {
        format: crate::DepthFormat::D16,
        mapping: mapping(7, 128 + 8192),
        offset: 128,
        stride: 128,
        depth: 0.75,
        stencil: 0,
        layout: crate::StorageLayout::Linear,
    });
    for (i, d) in draws.iter().enumerate() {
        plan.states[i] = d.state;
        plan.bind_texture(i, d.texture.unwrap()).unwrap();
    }
    plan.link_blends().unwrap();
    let packet = plan.encode(VA, 0x809).unwrap();
    let maps = [
        mapping(1, 65536),
        mapping(2, 4096),
        mapping(3, 65536),
        mapping(4, 2 << 20),
        mapping(5, 16384),
    ];
    let pins = check(&plan, &packet, maps).unwrap();
    assert!(pins[1].contains(&7));
    let bytes = lists.validate(draws.len()).unwrap();
    let mut buf = vec![0u8; bytes];
    let mut fs = [0; g31_bifrost::MAX_CLEAR_BYTES];
    plan.encode_packed_into_slice(
        &mut buf,
        &mut fs,
        VA,
        0x809,
        &[None, None],
        &lists,
        bytes,
        false,
    )
    .unwrap();
    assert_eq!(
        &fs[..plan.fragment_bytes()],
        &packet.fragment[..plan.fragment_bytes()]
    );
    assert_eq!(ptr(&fs, 208), mapping(7, 0).gpu_va + 128);
    assert_eq!(ptr(&fs, 216), (8192 << 32) | 128);
    plan.store_zs = false;
    assert!(plan.encode(VA, 0x809).is_err());
    plan.store_zs = true;
    plan.depth.as_mut().unwrap().mapping.size -= 1;
    assert!(check(&plan, &packet, maps).is_err());
}

// Draws after the first clone a template and copy only selected record
// ranges. Direct client meshes need their attribute buffer table at
// VARYING_DATA in every encoded record, not only in the cold one.
#[test]
fn direct_client_meshes_keep_buffer_tables_in_cloned_records() {
    let words = |b: &[u8]| {
        b.as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect::<Vec<_>>()
    };
    let vs = words(include_bytes!(
        "../../../../../compiler/tests/shaders/vulkan.vert.spv"
    ));
    let fs = words(include_bytes!(
        "../../../../../compiler/tests/shaders/vulkan.frag.spv"
    ));
    let shader = g31_compiler::graphics::link_spirv_general(&vs, "main", &fs, "main")
        .unwrap()
        .program;
    let inputs = Inputs::for_program(&shader).unwrap();
    let n = shader.general_attributes().len();
    assert!((1..=8).contains(&n));
    let device = faults::fixture();
    let bo = Buffer::batch_fixture(&device, 9, crate::MemoryKind::Data, 1 << 16);
    let mut first = [[[0.0f32; 4]; 3]; 4];
    first[0] = INPUT.points.map(|[x, y]| [x, y, 0., 1.]);
    // Two client streams: odd attributes come from a second buffer at an
    // offset that is not 64-byte aligned.
    let buffers = [
        DirectBuf {
            offset: 0x104,
            stride: 32,
            bytes: 99 * 32 + 16,
        },
        DirectBuf {
            offset: 0x2008,
            stride: 16,
            bytes: 99 * 16 + 16,
        },
    ];
    let attrs: Vec<_> = (0..n)
        .map(|s| RawAttrSpec {
            fmt: RawAttrFmt::F32_4,
            buf_idx: (s % 2) as u8,
            offset: 0,
            stride: 0,
        })
        .collect();
    let used = if n > 1 { 2 } else { 1 };
    let mesh = |indices| {
        std::sync::Arc::new(
            GeneralMesh::new_direct(
                &device,
                &bo,
                &buffers[..used],
                &attrs,
                100,
                0x8002,
                indices,
                first,
            )
            .unwrap(),
        )
    };
    let meshes = [mesh(6), mesh(9), mesh(12)];
    assert!(meshes.iter().all(|m| m.is_direct() && !m.is_inline()));
    let uniforms = vec![0.; shader.uniform_words()];
    let state = RasterState::default();
    let mut end = GEOMETRY_BYTES * meshes.len();
    let mut blocks = Vec::new();
    let mut draws = Vec::new();
    for m in &meshes {
        let block = Block {
            start: end,
            source: 0,
            inputs,
            vertices: m.primitives() * 3,
            verts_per_prim: 3,
            native: None,
            general_mesh: Some(m.draw_layout(inputs).unwrap()),
            general_inline: false,
        };
        end += block.bytes().unwrap();
        blocks.push(block);
        draws.push(
            general::GeneralDraw {
                mesh: m,
                program: &shader,
                uniforms: &uniforms,
                texture: None,
                state: &state,
            }
            .head(INPUT.size, INPUT.stride),
        );
    }
    let lists = Lists {
        trace: false,
        scissored: false,
        blocks,
        data: vec![],
        shared: None,
        external_meshes: meshes.iter().map(|m| Some(&**m)).collect(),
        inline_meshes: vec![],
    };
    let commands: Vec<_> = draws.iter().map(|d| d.draw).collect();
    let mut plan = Plan::new(&commands).unwrap();
    plan.states = draws.iter().map(|d| d.state).collect();
    plan.packed = Some(&lists);
    plan.link_blends().unwrap();
    plan.materialize_code().unwrap();
    let aux = plan.aux_bytes(end);
    let mut buf = vec![0; end + aux];
    let mut frame = [0; g31_bifrost::MAX_CLEAR_BYTES];
    let slices: Vec<_> = meshes
        .iter()
        .map(|m| Some(m.gpu_slice(&device).unwrap()))
        .collect();
    plan.encode_packed_into_slice(
        &mut buf,
        &mut frame,
        VA,
        0x809,
        &slices,
        &lists,
        end,
        aux > 0,
    )
    .unwrap();
    let word = |at: usize| u32::from_le_bytes(buf[at..at + 4].try_into().unwrap());
    let base = bo.gpu_va();
    for (i, m) in meshes.iter().enumerate() {
        let at = i * GEOMETRY_BYTES;
        // IDVS moves the vertex draw descriptor from 64 to 256.
        let table = [at + 128, at + 320]
            .into_iter()
            .map(|p| ptr(&buf, p))
            .find(|&p| p == VA.geometry + (at + g31_bifrost::triangle::VARYING_DATA) as u64)
            .unwrap_or_else(|| panic!("draw {i} attribute buffer pointer"));
        let table = (table - VA.geometry) as usize;
        assert_eq!(ptr(&buf, table), (base + 0x100) | 1, "draw {i} buffer 0");
        assert_eq!((word(table + 8), word(table + 12)), (32, 99 * 32 + 16 + 4));
        if used == 2 {
            assert_eq!(
                ptr(&buf, table + 16),
                (base + 0x2000) | 1,
                "draw {i} buffer 1"
            );
            assert_eq!((word(table + 24), word(table + 28)), (16, 99 * 16 + 16 + 8));
        }
        assert_eq!(buf[table + 16 * used..table + 16 * used + 16], [0; 16]);
        let indices = m.indices_len();
        assert!(
            [at + 248, at + 56]
                .into_iter()
                .any(|p| ptr(&buf, p) == base + 0x8002 && word(p - 4) == indices as u32 - 1),
            "draw {i} client index pointer"
        );
    }
}

#[test]
fn d16_vulkan_general_mesh_reuses_the_shader_with_independent_depth_state() {
    let words = |b: &[u8]| {
        b.as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect::<Vec<_>>()
    };
    let vs = words(include_bytes!(
        "../../../../../compiler/tests/shaders/vulkan.vert.spv"
    ));
    let fs = words(include_bytes!(
        "../../../../../compiler/tests/shaders/vulkan.frag.spv"
    ));
    let shader = g31_compiler::graphics::link_spirv_general(&vs, "main", &fs, "main")
        .unwrap()
        .program;
    assert!(shader.is_general());
    let inputs = Inputs::for_program(&shader).unwrap();
    let mut first = [[[0.0f32; 4]; 3]; 4];
    first[0] = INPUT.points.map(|[x, y]| [x, y, 0., 1.]);
    let (_, _, bytes) = GeneralMesh::staged_layout(3, 0, 1).unwrap();
    let mut payload = vec![0; bytes];
    for (dst, val) in payload
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(first[0].into_iter().flatten())
    {
        dst.copy_from_slice(&val.to_le_bytes());
    }
    let mesh = std::sync::Arc::new(GeneralMesh::new(3, 1, 0, payload, first, true).unwrap());
    let uniforms = vec![0.; shader.uniform_words()];
    let states = [true, false, false].map(|write| RasterState {
        depth: Some(crate::DepthTest {
            compare: crate::Compare::Less,
            write,
        }),
        color_mask: 0,
        ..Default::default()
    });
    // Build the inline GeneralMesh blocks that the fast Vulkan packer emits.
    // Unit builds otherwise select the strict streamed path at admission.
    let mut end = GEOMETRY_BYTES * states.len();
    let mut blocks = Vec::new();
    let mut draws = Vec::new();
    for state in &states {
        let block = Block {
            start: end,
            source: 0,
            inputs,
            vertices: 3,
            verts_per_prim: 3,
            native: None,
            general_mesh: Some(mesh.draw_layout(inputs).unwrap()),
            general_inline: true,
        };
        end += block.bytes().unwrap();
        blocks.push(block);
        draws.push(
            general::GeneralDraw {
                mesh: &mesh,
                program: &shader,
                uniforms: &uniforms,
                texture: None,
                state,
            }
            .head(INPUT.size, INPUT.stride),
        );
    }
    let lists = Lists {
        trace: false,
        scissored: false,
        blocks,
        data: vec![],
        shared: None,
        external_meshes: vec![],
        inline_meshes: vec![Some(&*mesh); states.len()],
    };
    let commands: Vec<_> = draws.iter().map(|d| d.draw).collect();
    let mut plan = Plan::new(&commands).unwrap();
    plan.states = draws.iter().map(|d| d.state).collect();
    plan.packed = Some(&lists);
    plan.depth = Some(DepthInfo {
        format: crate::DepthFormat::D16,
        mapping: mapping(7, 8192),
        offset: 0,
        stride: 128,
        depth: 1.,
        stencil: 0,
        layout: crate::StorageLayout::Linear,
    });
    plan.link_blends().unwrap();
    plan.materialize_code().unwrap();
    let aux = plan.aux_bytes(end);
    let mut buf = vec![0; end + aux];
    let mut frame = [0; g31_bifrost::MAX_CLEAR_BYTES];
    plan.encode_packed_into_slice(
        &mut buf,
        &mut frame,
        VA,
        0x809,
        &[None, None, None],
        &lists,
        end,
        aux > 0,
    )
    .unwrap();
    assert_eq!(ptr(&frame, 208), mapping(7, 0).gpu_va);
    assert_eq!(ptr(&frame, 216), (8192 << 32) | 128);
    for (i, state) in states.iter().enumerate() {
        let at = i * GEOMETRY_BYTES;
        let rsd = (ptr(&buf, at + 376) - VA.geometry) as usize;
        let word = u32::from_le_bytes(buf[rsd + 32..rsd + 36].try_into().unwrap());
        assert_eq!(word >> 27 & 1, u32::from(state.depth.unwrap().write));
        assert_eq!(word >> 24 & 7, crate::Compare::Less as u32);
    }
}

#[test]
fn primitive_budget_counts_point_line_and_triangle_vertices_by_width() {
    let block = |vertices, verts_per_prim| Block {
        start: GEOMETRY_BYTES,
        source: 0,
        inputs: Inputs::Position,
        vertices,
        verts_per_prim,
        native: None,
        general_mesh: None,
        general_inline: false,
    };
    for width in [1u8, 2, 3] {
        for n in [1, 2, 3, 6, 7, 8, 9, 29, 1024] {
            let b = block(n * usize::from(width), width);
            assert_eq!(b.primitive_count().unwrap(), n);
            assert_eq!(b.heap_load(false), (false, n));
            let load = [(true, 1025 - n), b.heap_load(false)];
            let heap = |load: [_; 2]| heap_bytes([64, 64], load.into_iter());
            assert_eq!(heap(load).unwrap(), 2 * HEAP_BYTES);
            assert!(heap([(true, MAX_MESH_PASS_TRIANGLES + 1 - n), b.heap_load(false)]).is_err());
        }
        assert_eq!(
            block(1025 * usize::from(width), width).heap_load(false),
            (false, 0)
        );
    }
    for (vertices, width) in [(0, 1), (4, 0), (4, 3), (7, 2), (16, 4)] {
        let b = block(vertices, width);
        assert!(b.primitive_count().is_err());
        assert_eq!(b.heap_load(false), (false, 0));
    }
}

#[test]
fn gl_instance_id_r62_and_mixed_terrain_pack_in_one_pass() {
    use g31_compiler::graphics::{compile_general_shader, compile_shader, link};
    use std::sync::Arc;
    let terrain_vs = compile_general_shader(
        ShaderStage::Vertex,
        "#version 300 es
        layout(location=0) in vec3 pos;
        layout(location=1) in vec2 uv;
        out vec2 v_uv;
        void main() { gl_Position = vec4(pos, 1.0); v_uv = uv; }",
    )
    .unwrap();
    let terrain_fs = compile_general_shader(
        ShaderStage::Fragment,
        "#version 300 es
        precision highp float;
        in vec2 v_uv;
        out vec4 frag;
        void main() { frag = vec4(v_uv, 0.0, 1.0); }",
    )
    .unwrap();
    let terrain_prog = link(&terrain_vs, &terrain_fs).unwrap();

    // Instanced shader reading gl_InstanceID (general VS lowers gl_InstanceID to hardware r62).
    let box_vs = compile_general_shader(
        ShaderStage::Vertex,
        "#version 300 es
        layout(location=0) in vec3 pos;
        uniform vec4 u_offset;
        void main() {
            float iid = float(gl_InstanceID);
            gl_Position = vec4(pos + u_offset.xyz * iid, 1.0);
        }",
    )
    .unwrap();
    let box_fs = compile_general_shader(
        ShaderStage::Fragment,
        "#version 300 es
        precision highp float;
        out vec4 frag;
        void main() { frag = vec4(1.0, 0.5, 0.25, 1.0); }",
    )
    .unwrap();
    let box_prog = link(&box_vs, &box_fs).unwrap();
    assert!(box_prog.hw_instance_id());
    assert!(!box_prog.fragment_reads_instance_id());
    // The first instance of a draw comes on top of the hardware's number.
    let later = RasterState {
        instance_id: 5,
        ..Default::default()
    };
    assert!(is_fixed_mesh(&later, &box_prog) && !is_fixed(&later));
    let other = RasterState {
        primitive_id: 5,
        ..Default::default()
    };
    assert!(!is_fixed_mesh(&other, &box_prog));
    assert!(compatible(&terrain_prog));
    assert!(compatible(&box_prog));

    // Also verify a legacy fast_opt VS reading gl_InstanceID lowers to r62 + push and packs.
    let mut legacy_vs = compile_shader(
        ShaderStage::Vertex,
        "#version 300 es
        in vec3 position;
        out vec2 v_uv;
        void main() { gl_Position = vec4(position.x + float(gl_InstanceID), position.y, position.z, 1.0); v_uv = position.xy; }",
    )
    .unwrap();
    legacy_vs.enable_fast_opt();
    let legacy_fs = compile_shader(
        ShaderStage::Fragment,
        "#version 300 es
        precision highp float;
        in vec2 v_uv;
        out vec4 frag;
        void main() { frag = vec4(v_uv, 0.25, 1.0); }",
    )
    .unwrap();
    let legacy_prog = link(&legacy_vs, &legacy_fs).unwrap();
    assert!(legacy_prog.hw_instance_id());
    assert!(!legacy_prog.fragment_reads_instance_id());
    assert!(!is_fixed_mesh(&later, &legacy_prog));
    assert!(compatible(&legacy_prog));

    // Build 20,000-triangle terrain GeneralMesh + 24-instance * 12-tri BOX_VS GeneralMesh.
    let terrain_tris = 20_000usize;
    let terrain_verts = terrain_tris * 3;
    let (t_stride, _, t_bytes) = GeneralMesh::staged_layout(terrain_verts, 0, 2).unwrap();
    assert_eq!(t_stride, 32);
    let terrain_mesh = Arc::new(
        GeneralMesh::new(
            terrain_verts,
            2,
            0,
            vec![0u8; t_bytes],
            [[[0.0; 4]; 3]; 4],
            true,
        )
        .unwrap(),
    );
    let box_tris_per_inst = 12usize;
    let box_verts = box_tris_per_inst * 3;
    let box_instances = 24usize;
    let (_, _, _, _, b_bytes) = GeneralMesh::staged_layout_instanced(
        Primitive::Triangles,
        box_verts,
        0,
        box_instances,
        1,
        0,
    )
    .unwrap();
    let box_mesh = Arc::new(
        GeneralMesh::new_instanced(
            Primitive::Triangles,
            box_verts,
            box_instances,
            1,
            0,
            0,
            vec![0u8; b_bytes],
            [[[0.0; 4]; 3]; 4],
            true,
        )
        .unwrap(),
    );

    let terrain_u = vec![0.0f32; terrain_prog.uniform_words()];
    let box_u = vec![0.0f32; box_prog.uniform_words()];
    let t_state = RasterState::default();
    let b_state = RasterState::default();
    let t_inputs = Inputs::for_program(&terrain_prog).unwrap();
    let b_inputs = Inputs::for_program(&box_prog).unwrap();
    let t_layout = terrain_mesh.draw_layout(t_inputs).unwrap();
    let b_layout = box_mesh.draw_layout(b_inputs).unwrap();
    let mut end = GEOMETRY_BYTES * 2;
    let t_block = Block {
        start: end,
        source: 0,
        inputs: t_inputs,
        vertices: 20_000 * 3,
        verts_per_prim: 3,
        native: None,
        general_mesh: Some(t_layout),
        general_inline: true,
    };
    end += t_block.bytes().unwrap();
    let b_block = Block {
        start: end,
        source: 0,
        inputs: b_inputs,
        vertices: box_tris_per_inst * box_instances * 3,
        verts_per_prim: 3,
        native: None,
        general_mesh: Some(b_layout),
        general_inline: true,
    };
    end += b_block.bytes().unwrap();
    assert!(20_000 + box_tris_per_inst * box_instances <= MAX_MESH_PASS_TRIANGLES);
    assert!(end <= LIMIT);
    let r_draws = [
        general::GeneralDraw {
            mesh: &terrain_mesh,
            program: &terrain_prog,
            uniforms: &terrain_u,
            texture: None,
            state: &t_state,
        }
        .head([64, 64], 256),
        general::GeneralDraw {
            mesh: &box_mesh,
            program: &box_prog,
            uniforms: &box_u,
            texture: None,
            state: &b_state,
        }
        .head([64, 64], 256),
    ];
    let lists = Lists {
        trace: false,
        scissored: false,
        blocks: vec![t_block, b_block],
        data: Vec::new(),
        shared: None,
        external_meshes: Vec::new(),
        inline_meshes: vec![Some(&*terrain_mesh), Some(&*box_mesh)],
    };
    let commands: Vec<_> = r_draws.iter().map(|d| d.draw).collect();
    let mut plan = Plan::new(&commands).unwrap();
    plan.states = r_draws.iter().map(|d| d.state).collect();
    plan.packed = Some(&lists);
    plan.link_blends().unwrap();
    plan.materialize_code().unwrap();
    let aux = plan.aux_bytes(end);
    let mut geom = vec![0u8; end + aux];
    let mut frame = [0u8; g31_bifrost::MAX_CLEAR_BYTES];
    plan.encode_packed_into_slice(&mut geom, &mut frame, VA, 0x809, &[], &lists, end, aux > 0)
        .expect("terrain + gl_InstanceID instanced draw must encode in 1 single packed pass");
    assert_eq!(lists.blocks.len(), 2);
    assert_eq!(lists.blocks[0].general_mesh.unwrap().primitives(), 20_000);
    assert_eq!(lists.blocks[1].general_mesh.unwrap().primitives(), 24 * 12);
    assert_eq!(lists.blocks[1].general_mesh.unwrap().instances, 24);
    // Verify box draw encodes instanced invocation (35 | (23 << 6)) in the same pass.
    let inv = u32::from_le_bytes(
        geom[GEOMETRY_BYTES + 32..GEOMETRY_BYTES + 36]
            .try_into()
            .unwrap(),
    );
    assert_eq!(inv, (36 - 1) | ((24 - 1) << 6));
}

#[test]
fn u32_index_4vbo_soa_instanced_and_vulkan_direct_mesh() {
    let device = crate::submit::faults::fixture();
    let mut bos: [Option<Buffer>; 8] = Default::default();
    for (i, slot) in bos.iter_mut().enumerate().take(5) {
        *slot = Some(Buffer::batch_fixture(
            &device,
            20 + i as u32,
            crate::MemoryKind::Data,
            4096,
        ));
    }
    // Write 4 distinct SoA attribute streams + U32 index buffer (5 separate BOs).
    let pos_bytes: Vec<u8> = [
        [0.0f32, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ]
    .into_iter()
    .flatten()
    .flat_map(f32::to_le_bytes)
    .collect();
    let half_bytes: Vec<u8> = std::iter::repeat_n([0x3c00u16, 0x4000, 0x4200, 0x3c00], 4) // 1, 2, 3, 1
        .flatten()
        .flat_map(u16::to_le_bytes)
        .collect();
    let sscaled_bytes: Vec<u8> = std::iter::repeat_n([-10i16, 20, -30, 40], 4)
        .flatten()
        .flat_map(i16::to_le_bytes)
        .collect();
    let inst_bytes: Vec<u8> = [
        [10.0f32, 0.0, 0.0, 1.0],
        [20.0, 0.0, 0.0, 1.0],
        [30.0, 0.0, 0.0, 1.0],
        [40.0, 0.0, 0.0, 1.0],
    ]
    .into_iter()
    .flatten()
    .flat_map(f32::to_le_bytes)
    .collect();
    let idx_bytes: Vec<u8> = [0u32, 1, 2, 2, 1, 3]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    // Verify decode_raw_attr_bits on all 4 SoA formats (F32_3, F16_4, I16S4, F32_4).
    assert_eq!(
        decode_raw_attr_bits(RawAttrFmt::F32_3, &pos_bytes[12..24]).map(f32::from_bits),
        [1.0, 0.0, 0.0, 1.0]
    );
    assert_eq!(
        decode_raw_attr_bits(RawAttrFmt::F16_4, &half_bytes[0..8]).map(f32::from_bits),
        [1.0, 2.0, 3.0, 1.0]
    );
    assert_eq!(
        decode_raw_attr_bits(RawAttrFmt::I16S4, &sscaled_bytes[0..8]).map(f32::from_bits),
        [-10.0, 20.0, -30.0, 40.0]
    );
    assert_eq!(
        decode_raw_attr_bits(RawAttrFmt::F32_4, &inst_bytes[32..48]).map(f32::from_bits),
        [30.0, 0.0, 0.0, 1.0]
    );
    let _ = &idx_bytes;

    let attrs = [
        RawAttrSpec {
            fmt: RawAttrFmt::F32_3,
            buf_idx: 0,
            offset: 0,
            stride: 12,
        },
        RawAttrSpec {
            fmt: RawAttrFmt::F16_4,
            buf_idx: 1,
            offset: 0,
            stride: 8,
        },
        RawAttrSpec {
            fmt: RawAttrFmt::I16S4,
            buf_idx: 2,
            offset: 0,
            stride: 8,
        },
        RawAttrSpec {
            fmt: RawAttrFmt::F32_4,
            buf_idx: 3,
            offset: 0,
            stride: 16,
        },
    ];
    let buf_slots = [
        (
            1,
            DirectBuf {
                offset: 0,
                stride: 12,
                bytes: 4 * 12,
            },
        ),
        (
            2,
            DirectBuf {
                offset: 0,
                stride: 8,
                bytes: 4 * 8,
            },
        ),
        (
            3,
            DirectBuf {
                offset: 0,
                stride: 8,
                bytes: 4 * 8,
            },
        ),
        (
            4,
            DirectBuf {
                offset: 0,
                stride: 16,
                bytes: 4 * 16,
            },
        ),
        (
            0,
            DirectBuf {
                offset: 0,
                stride: 0,
                bytes: 0,
            },
        ),
        (
            0,
            DirectBuf {
                offset: 0,
                stride: 0,
                bytes: 0,
            },
        ),
    ];
    let mesh = GeneralMesh::new_direct_dedup_ext(
        &device,
        Primitive::Triangles,
        bos,
        5,
        Some((0, 0, 6, IndexType::U32)),
        buf_slots,
        [0, 0, 0, 1, 0, 0],
        4,
        &attrs,
        4,
        4,
        None,
    )
    .unwrap();
    assert!(mesh.is_direct());
    assert_eq!(mesh.index_type(), IndexType::U32);
    assert_eq!(mesh.instances(), 4);
    assert_eq!(mesh.primitives(), 2 * 4);
    assert_eq!(
        mesh.extra_gpu_bos().iter().filter(|b| b.is_some()).count(),
        4
    );
    let layout = mesh.layout(0).unwrap();
    let mut rec = [0u8; GEOMETRY_BYTES];
    layout.bind_split_fast(&mut rec, 0x1000_0000, 0x2000_0000, 0x3000_0000);
    assert_eq!(rec[233] & 3, IndexType::U32.hw_code());
    let table = g31_bifrost::triangle::VARYING_DATA;
    // Buffers 0..3 are per-vertex (1D Modulus = 3); buffer 3 is instanced div=1 (POT eff=4 -> mode 2).
    for i in 0..3 {
        assert_eq!(
            u64::from_le_bytes(rec[table + 32 * i..table + 32 * i + 8].try_into().unwrap()) & 0x3f,
            3
        );
    }
    assert_eq!(
        u64::from_le_bytes(rec[table + 32 * 3..table + 32 * 3 + 8].try_into().unwrap()) & 0x3f,
        2
    );
    // Hardware indexes 32-byte Attribute Buffer slots in 16-byte units (0, 2, 4, 6).
    for s in 0..4 {
        let w0 = u32::from_le_bytes(
            rec[g31_bifrost::triangle::EXTENDED_INPUT + 8 * s
                ..g31_bifrost::triangle::EXTENDED_INPUT + 8 * s + 4]
                .try_into()
                .unwrap(),
        );
        assert_eq!(w0 & 0x1ff, (s as u32) * 2);
    }
}

#[test]
fn a_part_of_a_mesh_reads_what_a_mesh_of_its_own_would() {
    let device = crate::submit::faults::fixture();
    let buffers: [Buffer; 3] = std::array::from_fn(|i| {
        Buffer::batch_fixture(&device, 10 + i as u32, crate::MemoryKind::Data, 8192)
    });
    // Places alone, two other attributes together, and room behind them.
    let attr = |fmt, buf_idx, offset, stride| RawAttrSpec {
        fmt,
        buf_idx,
        offset,
        stride,
    };
    let attrs = [
        attr(RawAttrFmt::F32_3, 0, 0, 12),
        attr(RawAttrFmt::U8N4, 1, 0, 16),
        attr(RawAttrFmt::F32_2, 1, 4, 16),
    ];
    const VERTICES: usize = 400;
    // Vertices from `start` on with the number `first` in their indices.
    let mesh = |start: usize, count: usize, first: u32, at: u64, indices: usize| {
        let slot = |offset, stride: usize, size: usize| DirectBuf {
            offset: offset + (start * stride) as u64,
            stride: stride as u32,
            bytes: ((count - 1) * stride + size) as u32,
        };
        let none = (0, slot(0, 0, 0));
        let slots = [
            (1, slot(48, 12, 12)),
            (2, slot(192, 16, 12)),
            none,
            none,
            none,
            none,
        ];
        let mut bos: [Option<Buffer>; 8] = Default::default();
        for (to, from) in bos.iter_mut().zip(&buffers) {
            *to = Some(from.clone());
        }
        GeneralMesh::new_direct_dedup_ext(
            &device,
            Primitive::Triangles,
            bos,
            3,
            (indices > 0).then_some((0, at, indices, IndexType::U16)),
            slots,
            [0; MAX_DIRECT_BUFFERS],
            2,
            &attrs,
            count,
            1,
            None,
        )
        .and_then(|mesh| mesh.starting_at(first))
        .map(std::sync::Arc::new)
    };
    let shifted = |of: &std::sync::Arc<GeneralMesh>, by, vertices, first, offset, count| {
        let indices = PartIndices {
            offset,
            count,
            first,
        };
        let part = MeshPart {
            primitive: Primitive::Triangles,
            by,
            vertices,
            indices: (count != 0).then_some(indices),
        };
        GeneralMesh::shifted(of, part)
    };
    let whole = mesh(100, 40, 100, 600, 60).unwrap();
    for (start, count, first, at, indices) in [
        (100, 40, 100, 600, 60),
        (140, 4, 140, 840, 6),
        (0, 4, 0, 0, 6),
        (30, 370, 12, 2, 600),
        (99, 3, 99, 6000, 3),
    ] {
        let own = mesh(start, count, first, at, indices).unwrap();
        let by = start as i32 - 100;
        let part = shifted(&whole, by, count, first, at, indices).unwrap();
        for streams in [0, 2] {
            assert_eq!(part.layout(streams).unwrap(), own.layout(streams).unwrap());
        }
        assert!(part.is_direct() && !part.is_inline());
        let numbers = |m: &GeneralMesh| (m.vertices(), m.indices_len(), m.primitives(), m.attrs());
        assert_eq!(numbers(&part), numbers(&own));
        assert_eq!(part.index_type(), own.index_type());
        let handles = |m: &GeneralMesh| -> Vec<u32> {
            m.extra_gpu_bos()
                .iter()
                .flatten()
                .map(|b| b.handle())
                .collect()
        };
        assert_eq!(handles(&part), handles(&own));
        // A part is no whole for others.
        assert!(shifted(&std::sync::Arc::new(part), 0, 3, 0, 0, 3).is_none());
    }
    let part =
        |by, count, first, at, indices| shifted(&whole, by, count, first, at, indices).is_some();
    assert!(part(0, 3, 0, 0, 3));
    assert!(!part(-105, 3, 0, 0, 3), "in front of the buffer");
    assert!(part(VERTICES as i32 - 3, 3, 0, 0, 3));
    assert!(!part(600, 3, 0, 0, 3), "behind the buffer");
    assert!(!part(0, 700, 0, 0, 3), "more than the buffer has");
    assert!(part(0, 3, 0, 8186, 3) && !part(0, 3, 0, 8188, 3));
    assert!(!part(0, 3, 0, 1, 3), "half an index");
    assert!(!part(0, 3, 0, 0, 4) && !part(0, 2, 0, 0, 3));
    // Vertices without indices.
    let bare = mesh(100, 30, 0, 0, 0).unwrap();
    assert_eq!((whole.first_index(), bare.first_index()), (100, 0));
    for (start, count) in [(100, 30), (0, 3), (130, 270), (397, 3)] {
        let own = mesh(start, count, 0, 0, 0).unwrap();
        // The mesh that has the buffers can have indices or not.
        for of in [&bare, &whole] {
            let part = shifted(of, start as i32 - 100, count, 0, 0, 0).unwrap();
            for streams in [0, 2] {
                assert_eq!(part.layout(streams).unwrap(), own.layout(streams).unwrap());
            }
            assert!(part.is_direct() && part.index_type() == IndexType::None);
            assert_eq!((part.vertices(), part.primitives()), (count, count / 3));
            assert_eq!(part.first_index(), 0);
        }
    }
    let part =
        |by, count, first, at, indices| shifted(&bare, by, count, first, at, indices).is_some();
    assert!(part(0, 3, 0, 0, 0));
    assert!(!part(0, 3, 0, 0, 3), "no buffer has indices");
    assert!(!part(-105, 3, 0, 0, 0) && !part(600, 3, 0, 0, 0));
    // Other primitives from the same vertices.
    let lines = MeshPart {
        primitive: Primitive::Lines,
        by: 20,
        vertices: 8,
        indices: None,
    };
    let part = GeneralMesh::shifted(&whole, lines).unwrap();
    assert_eq!((part.primitive(), part.primitives()), (Primitive::Lines, 4));
    assert_eq!(part.layout(0).unwrap().primitive, Primitive::Lines);
    let odd = MeshPart {
        vertices: 7,
        ..lines
    };
    assert!(GeneralMesh::shifted(&whole, odd).is_none());
}

#[test]
fn rustcraft_12byte_raw_mesh_zero_unpack_compact() {
    // Rustcraft vertex layout: GL_SHORT×3 @ 0, GL_UNSIGNED_BYTE×2 @ 6, GL_UNSIGNED_BYTE×4 @ 8, stride 12.
    let mut vbo = Vec::new();
    for i in 0..4i16 {
        vbo.extend_from_slice(&(i * 10 - 5).to_le_bytes());
        vbo.extend_from_slice(&(i * 3).to_le_bytes());
        vbo.extend_from_slice(&(-i * 2).to_le_bytes());
        vbo.extend_from_slice(&[(i as u8) * 10, (i as u8) * 20]);
        vbo.extend_from_slice(&[255, (i as u8) * 40, 128, 200]);
    }
    let mut attrs = [RawAttrSpec::NONE; triangle::list::MAX_ATTRIBUTES];
    attrs[..3].copy_from_slice(&[
        RawAttrSpec {
            fmt: RawAttrFmt::I16S3,
            buf_idx: 0,
            offset: 0,
            stride: 12,
        },
        RawAttrSpec {
            fmt: RawAttrFmt::U8S2,
            buf_idx: 0,
            offset: 6,
            stride: 12,
        },
        RawAttrSpec {
            fmt: RawAttrFmt::U8S4,
            buf_idx: 0,
            offset: 8,
            stride: 12,
        },
    ]);
    let mut raw = RawMesh {
        bufs: vec![RawBuf::Owned(vbo.clone())],
        raw_indices: RawBuf::Owned(
            [0u16, 1, 2, 2, 1, 3]
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect(),
        ),
        min_id: 0,
        unique: Vec::new(),
        attrs,
        n_attrs: 3,
        n_verts: 4,
        indices_len: 6,
        index_offset: 0,
        input_bytes: 0,
        compact: None,
    };
    assert!(raw.enable_compact());
    let compact = raw.compact.unwrap();
    assert_eq!(compact.stride, 12);
    assert_eq!(
        compact.formats[..3],
        [
            triangle::list::AttrFormat::Rgb16Sint,
            triangle::list::AttrFormat::Rg8Uint,
            triangle::list::AttrFormat::Rgba8Uint,
        ]
    );
    assert_eq!(compact.offsets[..3], [0, 6, 8]);
    assert_eq!(compact.class_masks(3), (0b001, 0b110));
    let mesh = GeneralMesh::new_raw_with_mode(raw, [[[0.0; 4]; 3]; 4], false).unwrap();
    assert_eq!(&mesh.staged()[..vbo.len()], vbo.as_slice());
    assert_eq!(mesh.read_vec4(1, 0, 0), [5.0, 3.0, -2.0, 1.0]);
    assert_eq!(mesh.read_vec4(1, 0, 1), [10.0, 20.0, 0.0, 1.0]);
    assert_eq!(mesh.read_vec4(1, 0, 2), [255.0, 40.0, 128.0, 200.0]);
}
