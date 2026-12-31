//! Offline G31 v7 graphics draw parameters. Decode real shader words and
//! executable job records without requiring access to any render device.
use super::model;
use g31_bifrost::{
    Error,
    isa::GraphicsOp,
    triangle::{
        Addresses, FS_PUSH, GEOMETRY_BYTES, SampleMode, Stages, StoreOrder, Triangle, VS_PUSH,
        chain_draws,
    },
};
use g31_compiler::graphics::{
    DrawParameters, Program, Stage, link_spirv, link_spirv_with_draw_parameters,
};

const PASS: Triangle = Triangle {
    size: [64, 4],
    stride: 256,
    points: [[-1., -1.], [1., -1.], [-1., 1.]],
    clear: g31_bifrost::ClearColor::unorm([0; 4]),
    color: [0; 4],
};
const GPU: Addresses = Addresses {
    geometry: 0x0200_0000,
    fragment: 0x0300_0000,
    code: 0x0400_0000,
    heap: 0x0500_0000,
    target: 0x0600_0000,
};
fn words(bytes: &[u8]) -> Vec<u32> {
    let (w, end) = bytes.as_chunks::<4>();
    assert!(end.is_empty());
    w.iter().copied().map(u32::from_le_bytes).collect()
}
fn vertex(stem: &str) -> Vec<u32> {
    words(
        &std::fs::read(format!(
            "{}/tests/shaders/draw/{stem}.spv",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap(),
    )
}
fn fragment() -> Vec<u32> {
    words(include_bytes!("../shaders/vulkan.frag.spv"))
}
fn link(name: &str) -> Program {
    link_spirv_with_draw_parameters(&vertex(name), "main", &fragment(), "main").unwrap()
}
fn params(base: i32, instance: u32, draw: u32) -> DrawParameters {
    DrawParameters {
        base_vertex: base as u32,
        base_instance: instance,
        draw_index: draw,
    }
}
fn tint(p: DrawParameters) -> [f32; 4] {
    let word = |x: u32| (x as i32) as f32;
    let scale = 1.0 / 255.0;
    [
        (word(p.base_vertex) + 16.) * scale,
        word(p.base_instance) * scale,
        word(p.draw_index) * scale,
        1.,
    ]
}
fn run(program: &Program, push: &[u32], input: [f32; 4], p: DrawParameters) {
    let (vs, fs) = program.code().split_at(program.fragment_entry());
    let [position, color] = model(vs, push, input);
    assert_eq!(
        position,
        Some([input[0] * 32. + 32., input[1] * 2. + 2., 0., 1.])
    );
    assert_eq!(color, Some(tint(p)));
    let out = model(
        fs,
        &program.push(Stage::Fragment, PASS.size, &[]).unwrap(),
        color.unwrap(),
    );
    assert_eq!(out, [color, None]);
}
fn entry(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}
fn word(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
fn draw(
    program: &Program,
    p: DrawParameters,
    a: Addresses,
    mode: SampleMode,
) -> Result<[u8; GEOMETRY_BYTES], Error> {
    let v = program.push_for_draw(PASS.size, p).unwrap();
    let f = program.push(Stage::Fragment, PASS.size, &[]).unwrap();
    let stages = Stages {
        code: program.code(),
        fragment_entry: program.fragment_entry(),
        vertex_push: &v,
        fragment_push: &f,
        varying: true,
    };
    Ok(PASS
        .encode_linked_with_samples(a, 0x809, stages, StoreOrder::Rgba, mode)?
        .geometry)
}
fn verify(program: &Program, b: &[u8], a: Addresses, p: DrawParameters) {
    let addr = entry(b, 112);
    assert_eq!(addr, a.geometry + VS_PUSH as u64);
    assert_eq!(entry(b, 448), a.code);
    let n = (word(b, 496) >> 15 & 0xff) * 2;
    assert!((6..=64).contains(&n));
    let at = (addr - a.geometry) as usize;
    let end = at + n as usize * 4;
    assert!(end <= FS_PUSH);
    let push = words(&b[at..end]);
    assert_eq!(push, program.push_for_draw(PASS.size, p).unwrap());
    for (i, raw) in [p.base_vertex, p.base_instance, p.draw_index]
        .into_iter()
        .enumerate()
    {
        let slot = program.draw_slots()[i].unwrap();
        assert_eq!(push[slot as usize], raw);
    }
    for point in PASS.points {
        run(program, &push, [point[0], point[1], 0., 1.], p);
    }
}

#[test]
fn all_versions_and_optimization_levels_emit_the_same_sysval_code() {
    let reference = link("params-vulkan1.1-opt");
    assert_eq!(reference.draw_slots(), [Some(6), Some(7), Some(8)]);
    assert!(reference.push(Stage::Vertex, PASS.size, &[]).is_err());
    assert_eq!(reference.uniform_words(), 0);
    for v in 0..=3 {
        for flavor in ["raw", "opt"] {
            let program = link(&format!("params-vulkan1.{v}-{flavor}"));
            assert_eq!(program.code(), reference.code());
            for base in [i32::MIN, -16, -1, 0, 11, 16_777_217, i32::MAX] {
                for instance in [
                    0,
                    1,
                    0x40000,
                    0xfffc0009,
                    0x7fff_ffff,
                    0x8000_0000,
                    0xffff_ffff,
                ] {
                    for index in [0, 1, 3, 4, 0xfffe, 0x7fff_ffff, 0xffff_fffe] {
                        let p = params(base, instance, index);
                        let job = draw(&program, p, GPU, SampleMode::Single).unwrap();
                        verify(&program, &job, GPU, p);
                    }
                }
            }
        }
    }
}

#[test]
fn individual_inputs_allocate_only_live_words_and_duplicate_reads_do_not_alias_literals() {
    for (i, name) in ["gl_BaseVertex", "gl_BaseInstance", "gl_DrawID"]
        .into_iter()
        .enumerate()
    {
        let program = link(name);
        let mut slots = [None; 3];
        slots[i] = Some(6);
        assert_eq!(program.draw_slots(), slots);
        for bits in [u32::MAX, 0, 1, 1.0f32.to_bits(), 0xfffc0009] {
            let mut values = [1, 2, 3];
            values[i] = bits;
            let p = params(values[0] as i32, values[1], values[2]);
            let words = program.push_for_draw(PASS.size, p).unwrap();
            assert_eq!(words[6], bits);
            let actual = model(
                &program.code()[..program.fragment_entry()],
                &words,
                [0., 0., 0., 1.],
            );
            let x = bits as i32 as f32;
            assert_eq!(actual[1], Some([x, x, 1., 1.]));
        }
    }
    let flat = words(include_bytes!("../shaders/vulkan-flat.frag.spv"));
    let dead =
        link_spirv_with_draw_parameters(&vertex("params-vulkan1.3-opt"), "main", &flat, "main")
            .unwrap();
    assert_eq!(dead.draw_slots(), [None; 3]);
    assert!(dead.push(Stage::Vertex, PASS.size, &[]).is_ok());
}

fn op_positions(w: &[u32], op: u16) -> Vec<usize> {
    let mut pc = 5;
    let mut out = Vec::new();
    while pc < w.len() {
        if w[pc] as u16 == op {
            out.push(pc)
        }
        pc += (w[pc] >> 16) as usize;
    }
    out
}

#[test]
fn draw_declarations_require_the_feature_and_exact_typed_operands() {
    let f = fragment();
    let reject =
        |bad: &[u32]| assert!(link_spirv_with_draw_parameters(bad, "main", &f, "main").is_err());
    for v in 0..=3 {
        for flavor in ["raw", "opt"] {
            let vs = vertex(&format!("params-vulkan1.{v}-{flavor}"));
            assert!(link_spirv(&vs, "main", &f, "main").is_err());
            let capability = op_positions(&vs, 17)[1];
            let mut nope = vs.clone();
            nope.drain(capability..capability + 2);
            reject(&nope);
            if v == 0 {
                let i = op_positions(&vs, 10)[0];
                let mut nope = vs.clone();
                nope.drain(i..i + (vs[i] >> 16) as usize);
                reject(&nope);
            }
            let mut duplicate = vs.clone();
            duplicate.splice(
                capability..capability,
                vs[capability..capability + 2].iter().copied(),
            );
            reject(&duplicate);
            let sys: Vec<_> = op_positions(&vs, 71)
                .into_iter()
                .filter(|&i| vs[i + 2] == 11 && (4424..=4426).contains(&vs[i + 3]))
                .collect();
            assert_eq!(sys.len(), 3);
            for i in &sys {
                let mut bad = vs.clone();
                bad[i + 3] = 42;
                reject(&bad);
            }
            let mut same = vs.clone();
            same[sys[0] + 3] = vs[sys[1] + 3];
            reject(&same);
            let mut bad_entry = vs.clone();
            let e = op_positions(&vs, 15)[0];
            let end = e + (vs[e] >> 16) as usize;
            bad_entry[end - 1] = bad_entry[end - 2];
            reject(&bad_entry);
            for i in op_positions(&vs, 111) {
                let mut wrong = vs.clone();
                wrong[i] += 1; // ConvertUToF must not silently lower as a signed cast.
                reject(&wrong);
                wrong[i] = vs[i];
                wrong[i + 3] = vs[sys[0] + 1]; // pointer instead of the loaded value
                reject(&wrong);
            }
        }
    }
    assert_eq!(
        GraphicsOp::SignedPush { dst: 16, word: 0 }.encode(Some(GraphicsOp::Attribute)),
        Err(Error::InvalidRegister)
    );
    assert_eq!(
        GraphicsOp::SignedPush { dst: 0, word: 64 }.encode(Some(GraphicsOp::Attribute)),
        Err(Error::InvalidUniform)
    );
}

#[test]
fn retained_geometry_chain_shares_code_without_sharing_per_draw_inputs() {
    let program = link("params-vulkan1.3-opt");
    let cases = [
        params(4, 9, 0),
        params(-11, 40, 0),
        params(-15, 147, 3),
        params(8, 0xfffc0009, 4),
        params(7, 12, 0),
    ];
    let code = program.code().to_vec();
    let address = |n: usize| Addresses {
        geometry: GPU.geometry + (n * GEOMETRY_BYTES) as u64,
        ..GPU
    };
    for mode in [
        SampleMode::Single,
        SampleMode::Layered4,
        SampleMode::Resolve4,
    ] {
        let mut jobs = Vec::new();
        for (i, p) in cases.into_iter().enumerate() {
            // Two triangles per application draw. DrawIndex stays constant.
            for t in 0..2 {
                jobs.push(draw(&program, p, address(i * 2 + t), mode).unwrap())
            }
        }
        let template = jobs.clone();
        chain_draws(GPU.geometry, &mut jobs).unwrap();
        for (i, b) in jobs.iter().enumerate() {
            let at = address(i);
            verify(&program, b, at, cases[i / 2]);
            assert_eq!(&b[VS_PUSH..FS_PUSH], &template[i][VS_PUSH..FS_PUSH]);
            assert_eq!(entry(b, 112), at.geometry + VS_PUSH as u64);
            if i > 0 {
                assert!(entry(&jobs[i - 1], 112) + 256 <= entry(b, 112));
            }
        }
        let mut stale = template.clone();
        stale[1] = stale[0];
        assert_eq!(
            chain_draws(GPU.geometry, &mut stale),
            Err(Error::InvalidAddress)
        );
        assert_eq!(program.code(), code);
    }
    for base in [
        GPU.code,
        GPU.fragment,
        GPU.heap,
        GPU.target,
        GPU.geometry + 4,
        0xffff_ffc0,
    ] {
        assert!(
            draw(
                &program,
                cases[0],
                Addresses {
                    geometry: base,
                    ..GPU
                },
                SampleMode::Single
            )
            .is_err()
        );
    }
}

#[test]
fn sampled_interpolants_use_signed_draw_values_with_the_original_position() {
    let vs = vertex("sampled.vert");
    let fs = words(include_bytes!("../shaders/vulkan-sampled.frag.spv"));
    assert!(link_spirv(&vs, "main", &fs, "main").is_err());
    let p = link_spirv_with_draw_parameters(&vs, "main", &fs, "main").unwrap();
    assert_eq!(p.sampled_binding(), Some((0, 0)));
    assert!(p.draw_slots().iter().all(Option::is_some));
    let code = &p.code()[..p.fragment_entry()];
    for (base, instance, id) in [(-2, 1, 0), (1, 2, 0), (-5, 3, 6)] {
        let push = p
            .push_for_draw([16, 8], params(base, instance, id))
            .unwrap();
        for [x, y] in [[-1., -1.], [3., -1.], [-1., 3.], [0., -1.]] {
            let [position, uv] = model(code, &push, [x, y, 0., 1.]);
            assert_eq!(position, Some([x * 8. + 8., y * 4. + 4., 0., 1.]));
            assert_eq!(
                &uv.unwrap()[..2],
                &[
                    x * 0.5 + 0.5 + (base + id as i32) as f32 / 16.,
                    y * 0.5 + 0.5 + instance as f32 / 8.
                ]
            );
        }
    }
}
