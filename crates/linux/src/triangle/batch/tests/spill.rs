use super::*;
use g31_compiler::graphics::{Stage, compile_general_shader, link};

pub(in crate::triangle::batch) fn pressure_program(extra: bool) -> Program {
    let vs_src = if extra {
        "#version 300 es\nin vec2 pos; in vec2 coord; out vec2 uv; void main(){ uv=coord; gl_Position=vec4(pos,0.0,1.0); }"
    } else {
        "#version 300 es\nin vec2 pos; out vec2 uv; void main(){ uv=pos; gl_Position=vec4(pos,0.0,1.0); }"
    };
    let vs = compile_general_shader(Stage::Vertex, vs_src).unwrap();
    let mut src = String::from(
        "#version 300 es\nprecision highp float; in vec2 uv; out vec4 col; void main(){\n",
    );
    for i in 0..96 {
        src.push_str(&format!("float v{i} = min(uv.x, {i}.25);\n"));
    }
    // Opposite recurrence orders keep both ends of the live set pinned
    // regardless of which chain the pressure scheduler visits first.
    src.push_str("float s = uv.y; float t = uv.x;\n");
    for i in 0..96 {
        src.push_str(&format!(
            "s = s * 0.75 + v{i}; t = t * 0.25 + v{};\n",
            95 - i
        ));
    }
    src.push_str("col = vec4(s,t,s,t); }");
    let fs = compile_general_shader(Stage::Fragment, &src).unwrap();
    let p = link(&vs, &fs).unwrap();
    assert!(p.fragment_config().tls_per_thread > 0);
    p
}

#[test]
fn fragment_tls_bounds_and_checked_job_references() {
    let p = pressure_program(false);
    let batch = [BatchDraw {
        program: &p,
        uniforms: &[],
        triangle: INPUT,
    }; 2];
    let mut plan = Plan::new(&batch).unwrap();
    let mut info = crate::submit::faults::fixture().info().clone();
    info.shader_present = 0b1001;
    info.thread_tls_alloc = 0;
    info.max_threads = 128;
    plan.prepare_tls(&info).unwrap();
    let stride = p
        .fragment_config()
        .tls_per_thread
        .max(16)
        .next_power_of_two();
    let alloc = plan.tls.unwrap().allocation();
    assert_eq!(alloc, 8192 + 4 * 128 * stride);
    let mut maps = map();
    maps[0].size = alloc.into();
    maps[2].size = plan.code.len().max(4096).next_power_of_two() as u64;
    let mut image = plan.encode(BASE, 0x809).unwrap();
    assert!(plan.graph(&image, maps).is_err());
    let mut short = maps;
    short[0].size -= 1;
    assert!(plan.bind_tls(&mut image, short[0]).is_err());
    plan.bind_tls(&mut image, maps[0]).unwrap();
    assert!(plan.bind_tls(&mut image, maps[0]).is_err());
    let at = triangle::TLS;
    for (i, bytes) in image.draws.iter().enumerate() {
        assert_eq!(
            ptr(bytes, 176),
            BASE.geometry + (i * GEOMETRY_BYTES + at) as u64
        );
        assert_eq!(ptr(bytes, 432), ptr(bytes, 176));
        assert_eq!(
            ptr(bytes, at),
            u64::from(stride.ilog2() - 4) | (31u64 << 32)
        );
        assert_eq!(ptr(bytes, at + 8), BASE.geometry + 8192);
    }
    let (space, vt, fs) = plan.graph(&image, maps).unwrap();
    assert_eq!(space.check(&vt).unwrap().handles(), &[1, 3, 4]);
    assert_eq!(space.check(&fs).unwrap().handles(), &[1, 2, 3, 4, 5]);
    assert!(plan.graph(&image, short).is_err());
    for field in [0, 4, 8, 16, 24] {
        image.draws[1][at + field] ^= 1;
        assert!(plan.graph(&image, maps).is_err());
        image.draws[1][at + field] ^= 1;
    }
    info.thread_tls_alloc = 256;
    plan.prepare_tls(&info).unwrap();
    assert_eq!(plan.tls.unwrap().allocation(), 8192 + 4 * 256 * stride);
    info.thread_tls_alloc = u64::from(u32::MAX);
    assert!(plan.prepare_tls(&info).is_err());
}
