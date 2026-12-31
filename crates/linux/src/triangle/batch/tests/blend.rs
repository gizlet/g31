//! Check actual RSD pointers and code bytes against the linked programs,
//! including the complete blend kernels, continuations and prefetch tail.
use super::*;
use crate::{
    Arithmetic, BlendMode, Channel, Equation, Factor, LogicOp,
    triangle::mrt::{Batch, Frame, frame::Plane},
};
use g31_bifrost::{isa::PREFETCH_PADDING, raster::ColorState};
use g31_compiler::graphics::{Stage as Shader, compile_shader, link};

fn program(body: &str) -> Program {
    let vertex=compile_shader(Shader::Vertex,"#version 330 core\nlayout(location=0) in vec2 position;void main(){gl_Position=vec4(position,0.0,1.0);}").unwrap();
    let fragment = compile_shader(Shader::Fragment, body).unwrap();
    link(&vertex, &fragment).unwrap()
}
fn plain() -> Program {
    program("#version 330 core\nlayout(location=0) out vec4 a;void main(){a=vec4(0.5);}")
}
fn draw(p: &Program) -> BatchDraw<'_> {
    BatchDraw {
        triangle: INPUT,
        program: p,
        uniforms: &[],
    }
}
fn maps(mode: SampleMode) -> [Mapping; 5] {
    let mut maps = map();
    maps[0].size = 1 << 16;
    maps[2].size = 1 << 16;
    maps[4].size *= u64::from(mode.color_planes());
    maps
}
fn valid(plan: &Plan<'_>, packet: &Packet, maps: [Mapping; 5]) -> bool {
    plan.graph(packet, maps)
        .is_ok_and(|(space, a, b)| space.check(&a).is_ok() && space.check(&b).is_ok())
}
fn word(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}
fn arithmetic(src: Factor, k: f32) -> BlendMode {
    BlendMode::Arithmetic(Arithmetic {
        rgb: Channel {
            src,
            dst: Factor::ConstantColor,
            equation: Equation::ReverseSubtract,
        },
        alpha: Channel::default(),
        constant: [k.to_bits(); 4],
    })
}

#[test]
fn single_slot_links_real_logic_commands_and_checks_every_executable_byte() {
    let p = plain();
    let draws = [draw(&p); 2];
    for mode in [SampleMode::Single, SampleMode::Layered4] {
        let mut plan = Plan::new(&draws).unwrap();
        plan.mode = mode;
        let state = RasterState {
            blend: BlendMode::Logic(LogicOp::Xor),
            color_mask: 10,
            alpha_to_one: true,
            alpha_to_coverage: true,
            sample_mask: 5,
            ..Default::default()
        };
        plan.states.fill(state);
        // No unpatched shader descriptor can enter the command stream.
        assert!(plan.encode(BASE, 0x809).is_err());
        plan.link_blends().unwrap();
        let multisample = mode == SampleMode::Layered4;
        let bytes = g31_bifrost::isa::blend::compile(
            0,
            ColorState {
                blend: state.blend,
                mask: 10,
            },
            crate::TargetFormat::Rgba8,
            multisample,
            multisample,
        )
        .unwrap();
        assert_eq!(plan.code[p.code().len()..], bytes);
        assert!(bytes[PREFETCH_PADDING..].len() >= 16);
        let mut image = plan.encode(BASE, 0x809).unwrap();
        let mappings = maps(mode);
        assert!(valid(&plan, &image, mappings));
        for g in &image.draws {
            assert_eq!(word(g, 584), 0);
            assert_eq!(u64::from(word(g, 588)), BASE.code + p.code().len() as u64);
            assert_eq!(word(g, 544) & (1 << 18) != 0, multisample);
            assert_eq!(word(g, 560) & (1 << 13) != 0, multisample);
            assert_eq!(word(g, 576) & (1 << 8) != 0, multisample);
            assert_eq!(word(g, 576) & 1, 1);
        }
        for at in [
            0,
            p.fragment_entry(),
            p.code().len(),
            p.code().len() + bytes.len() / 2,
            plan.code.len() - 1,
        ] {
            plan.code[at] ^= 1;
            assert!(!valid(&plan, &image, mappings), "executable byte {at}");
            plan.code[at] ^= 1;
        }
        for (at, bit) in [
            (546, 4),
            (561, 32),
            (576, 1),
            (577, 1),
            (580, 1),
            (584, 16),
            (588, 16),
            (591, 128),
        ] {
            image.draws[1][at] ^= bit;
            assert!(!valid(&plan, &image, mappings), "RSD byte {at}");
            image.draws[1][at] ^= bit;
        }
        let mut high = mappings;
        high[2].gpu_va += 1 << 32;
        assert!(!valid(&plan, &image, high));
        let mut truncated = mappings;
        truncated[2].size = p.code().len().next_power_of_two() as u64;
        assert!(truncated[2].size < (plan.code.len() as u64));
        assert!(!valid(&plan, &image, truncated));
        assert!(valid(&plan, &image, mappings));
    }
}

#[test]
fn shared_blend_binary_returns_to_each_callers_actual_next_clause() {
    let a = program(
        "#version 330 core\nlayout(location=0)out vec4 a;layout(location=7)out vec4 b;void main(){a=vec4(0.5);b=vec4(1.0);}",
    );
    let b = program(
        "#version 330 core\nlayout(location=0)out vec4 a;layout(location=7)out vec4 b;void main(){a=vec4(0.75);b=vec4(0.25);}",
    );
    let draws = [draw(&a), draw(&b), draw(&a)];
    let mode = SampleMode::Layered4;
    let mappings = maps(mode);
    let primary = mappings[4];
    let mut frame = Frame {
        extent: INPUT.size,
        count: 8,
        slots: [None; 8],
    };
    let plane = Plane {
        layout: crate::StorageLayout::Linear,
        mapping: primary,
        offset: 0,
        stride: 256,
        bgra: false,
        opaque: false,
        format: crate::TargetFormat::Rgba8,
        clear: INPUT.clear,
    };
    frame.slots[0] = Some(plane);
    frame.slots[7] = Some(Plane {
        mapping: Mapping {
            handle: 6,
            generation: 6,
            reservation: 6,
            gpu_va: 0x07000000,
            ..primary
        },
        bgra: true,
        ..plane
    });
    let mut equations = [BlendMode::Logic(LogicOp::Nor); 8];
    equations[0] = arithmetic(Factor::OneMinusDstAlpha, 0.375);
    let route = frame.routes(0x81, [15; 8], equations);
    let batch = Batch {
        frame,
        extra: vec![],
        polygons: Default::default(),
        routes: vec![route; 3],
    };
    let mut plan = Plan::new(&draws).unwrap();
    plan.mode = mode;
    plan.mrt = Some(&batch);
    plan.link_blends().unwrap();
    let mut image = plan.encode(BASE, 0x809).unwrap();
    assert!(valid(&plan, &image, mappings));
    let pc = word(&image.draws[0], 588);
    assert_eq!(
        u64::from(pc),
        BASE.code + (a.code().len() + b.code().len()) as u64
    );
    for (i, g) in image.draws.iter().enumerate() {
        let p = draws[i].program;
        let continuation = BASE.code + plan.offsets[i] + p.blend_return(0) as u64;
        assert!(p.blend_return(0) > p.fragment_entry());
        assert_eq!(u64::from(word(g, 584)), continuation);
        assert_eq!(word(g, 588), pc);
        for slot in 1..7 {
            assert_eq!(ptr(g, 584 + 16 * slot), 3);
        }
        assert_eq!(word(g, 584 + 7 * 16), 0);
        assert!(word(g, 588 + 7 * 16) > pc);
    }
    let swapped = word(&image.draws[1], 584);
    image.draws[0][584..588].copy_from_slice(&swapped.to_le_bytes());
    assert!(!valid(&plan, &image, mappings));
    let mut image = plan.encode(BASE, 0x809).unwrap();
    image.draws[0][588 + 7 * 16..592 + 7 * 16].copy_from_slice(&pc.to_le_bytes());
    assert!(!valid(&plan, &image, mappings));
}

#[test]
fn each_advanced_equation_links_in_one_executable_bo_and_requires_its_qualifier() {
    use crate::Advanced;
    let vertex=compile_shader(Shader::Vertex,
        "#version 320 es\nlayout(location=0) in vec2 position;void main(){gl_Position=vec4(position,0.,1.);}").unwrap();
    let create = |qualifier: &str| {
        let text = format!(
            "#version 320 es\nprecision highp float; {qualifier} layout(location=0) out vec4 color;void main(){{color=vec4(0.25);}}"
        );
        link(&vertex, &compile_shader(Shader::Fragment, &text).unwrap()).unwrap()
    };
    let none = create("");
    let hue = create("layout(blend_support_hsl_hue) out;");
    let all = create("layout(blend_support_all_equations) out;");
    let draws = [draw(&all); 15];
    for mode in [SampleMode::Single, SampleMode::Layered4] {
        let mut plan = Plan::new(&draws).unwrap();
        plan.mode = mode;
        for (i, eq) in Advanced::ALL.into_iter().enumerate() {
            let state = RasterState {
                blend: BlendMode::Advanced(eq),
                sample_mask: 9,
                ..Default::default()
            };
            let colors = blends::single(&state);
            assert!(blends::validate(&none, &colors, 1).is_err());
            assert_eq!(
                blends::validate(&hue, &colors, 1).is_ok(),
                eq == Advanced::HslHue
            );
            assert!(blends::validate(&all, &colors, 3).is_err());
            let mut wrong = [None; 8];
            wrong[1] = colors[0];
            assert!(blends::validate(&all, &wrong, 2).is_err());
            plan.states[i] = state;
        }
        plan.link_blends().unwrap();
        assert!(plan.code.len() <= all.code().len() + 15 * g31_bifrost::isa::blend::MAX_BYTES);
        let mut image = plan.encode(BASE, 0x809).unwrap();
        assert!(valid(&plan, &image, maps(mode)));
        let mut offset = all.code().len();
        for (i, g) in image.draws.iter().enumerate() {
            let bytes = g31_bifrost::isa::blend::compile(
                0,
                ColorState {
                    blend: plan.states[i].blend,
                    mask: 15,
                },
                crate::TargetFormat::Rgba8,
                false,
                mode != SampleMode::Single,
            )
            .unwrap();
            assert_eq!(word(g, 584), 0);
            assert_eq!(u64::from(word(g, 588)), BASE.code + offset as u64);
            assert_eq!(&plan.code[offset..offset + bytes.len()], bytes.as_slice());
            assert_eq!(word(g, 544) & (1 << 18) != 0, mode != SampleMode::Single);
            offset += bytes.len();
        }
        assert_eq!(offset, plan.code.len());
        // A PC that points at another valid but different mode is still invalid.
        let other = word(&image.draws[0], 588);
        image.draws[1][588..592].copy_from_slice(&other.to_le_bytes());
        assert!(!valid(&plan, &image, maps(mode)));
    }
}

#[test]
fn inactive_high_exports_do_not_require_a_second_advanced_target() {
    use crate::Advanced;
    let v=compile_shader(Shader::Vertex,
        "#version 320 es\nlayout(location=0)in vec2 position;void main(){gl_Position=vec4(position,0.,1.);}").unwrap();
    let f=compile_shader(Shader::Fragment,
        "#version 320 es\nprecision highp float;layout(blend_support_screen)out;layout(location=0)out vec4 a;layout(location=7)out vec4 b;void main(){a=vec4(0.25);b=vec4(0.5);}").unwrap();
    let program = link(&v, &f).unwrap();
    let draws = [draw(&program)];
    let mode = SampleMode::Layered4;
    let mappings = maps(mode);
    let mut frame = Frame {
        extent: INPUT.size,
        slots: [None; 8],
        count: 8,
    };
    frame.slots[0] = Some(Plane {
        layout: crate::StorageLayout::Linear,
        mapping: mappings[4],
        offset: 0,
        stride: 256,
        bgra: false,
        opaque: true,
        format: crate::TargetFormat::Rgba8,
        clear: INPUT.clear,
    });
    let route = frame.routes(
        program.output_mask(),
        [15; 8],
        [BlendMode::Advanced(Advanced::Screen); 8],
    );
    let batch = Batch {
        frame,
        routes: vec![route],
        extra: vec![],
        polygons: Default::default(),
    };
    let mut plan = Plan::new(&draws).unwrap();
    plan.mrt = Some(&batch);
    plan.mode = mode;
    plan.link_blends().unwrap();
    let mut image = plan.encode(BASE, 0x809).unwrap();
    assert!(valid(&plan, &image, mappings));
    // XR24/XB24 preserve the one in the tile's destination alpha even
    // when the user selected all four channels. Leave source alpha intact.
    assert_eq!(word(&image.fragment, 240) >> 24, 255);
    let bytes = g31_bifrost::isa::blend::compile(
        0,
        ColorState {
            blend: BlendMode::Advanced(Advanced::Screen),
            mask: 7,
        },
        crate::TargetFormat::Rgba8,
        false,
        true,
    )
    .unwrap();
    assert_eq!(plan.code[program.code().len()..], bytes);
    assert_eq!(word(&image.draws[0], 576) & (1 << 8), 0);
    assert!(program.blend_return(0) > program.fragment_entry());
    assert_eq!(
        u64::from(word(&image.draws[0], 584)),
        BASE.code + program.blend_return(0) as u64
    );
    assert_eq!(ptr(&image.draws[0], 584 + 16 * 7), 3);
    image.draws[0][584..588].fill(0);
    assert!(!valid(&plan, &image, mappings));
}

/// Release builds sort the programs of a batch by their numbers.
#[test]
fn the_programs_of_a_batch_can_be_in_any_order() {
    let other = "#version 330 core\nlayout(location=0) out vec4 a;layout(location=1) out vec4 b;void main(){a=vec4(0.5);b=vec4(0.25);}";
    let (first, second) = (plain(), program(other));
    assert_ne!(first.code(), second.code());
    let draws = [draw(&first), draw(&second), draw(&first)];
    let mut plan = Plan::new(&draws).unwrap();
    plan.link_blends().unwrap();
    let code = maps(SampleMode::Single)[2];
    plan.verify_code(code).unwrap();
    let (a, b) = (first.code(), second.code());
    plan.code = [b, a].concat();
    assert!(plan.verify_code(code).is_err());
    plan.offsets = vec![b.len() as u64, 0, b.len() as u64];
    plan.verify_code(code).unwrap();
    // Everything in the buffer belongs to a program.
    plan.code = [b, &[0; 16], a].concat();
    plan.offsets = vec![b.len() as u64 + 16, 0, b.len() as u64 + 16];
    assert!(plan.verify_code(code).is_err());
}

#[test]
fn secondary_source_requires_a_live_secondary_value_only_if_really_consumed() {
    let dual = program(
        "#version 330 core\nlayout(location=0) out vec4 a; layout(location=0,index=1) out vec4 b; void main(){a=vec4(0.25);b=vec4(0.5);}",
    );
    let simple = plain();
    let mut state = RasterState {
        blend: arithmetic(Factor::Src1Color, 0.75),
        ..Default::default()
    };
    let slots = blends::single(&state);
    assert!(blends::validate(&simple, &slots, 1).is_err());
    assert!(blends::validate(&dual, &slots, 3).is_err());
    assert!(blends::validate(&dual, &slots, 1).is_ok());
    let draws = [draw(&dual)];
    let mut plan = Plan::new(&draws).unwrap();
    plan.states[0] = state;
    plan.link_blends().unwrap();
    let image = plan.encode(BASE, 0x809).unwrap();
    assert!(valid(&plan, &image, maps(SampleMode::Single)));
    assert_eq!(word(&image.draws[0], 584), 0);
    state.blend = BlendMode::Replace;
    assert!(blends::validate(&dual, &blends::single(&state), 255).is_ok());
    state.blend = arithmetic(Factor::One, f32::NAN);
    assert!(blends::validate(&simple, &blends::single(&state), 1).is_err());
    state.blend = arithmetic(Factor::Src1Alpha, 0.1);
    state.color_mask = 0;
    assert!(blends::validate(&simple, &blends::single(&state), 255).is_ok());
}
