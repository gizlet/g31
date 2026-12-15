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
        mapping: primary,
        offset: 0,
        stride: 256,
        bgra: false,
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
