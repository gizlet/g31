//! The count is the clamped number of whole texels in the view. A pure
//! query submits neither a table nor a pixel allocation.
use super::*;

fn compile(version: &str, globals: &str, body: &str) -> Program {
    let es = version == "320 es";
    let prefix = if es {
        "precision highp float;precision highp int;"
    } else {
        ""
    };
    let precision = if es { "highp" } else { "" };
    let vs = format!(
        "#version {version}\nin vec2 position;void main(){{gl_Position=vec4(position,0.0,1.0);}}"
    );
    let fs = format!(
        "#version {version}\n{prefix} uniform {precision} samplerBuffer src;
       {globals} out vec4 color;void main(){{{body}}}"
    );
    let (vs, fs) = if version == "140" {
        (compile_compat_vertex(&vs), compile_compat_fragment(&fs))
    } else {
        (
            compile_shader(Stage::Vertex, &vs),
            compile_sampled_fragment(&fs),
        )
    };
    link(&vs.unwrap(), &fs.unwrap()).unwrap()
}

fn sized_view(format: Format, count: u64) -> Prepared {
    let stride = u64::from(format.stride());
    let size = count * stride + stride - 1;
    View {
        gpu: BO,
        bytes: 128 + size,
        offset: 64,
        size,
        format,
    }
    .prepare(TABLE)
    .unwrap()
}
fn execute(
    p: &Program,
    view: &Prepared,
    values: &[f32],
    memory: &[u8],
) -> ([f32; 4], Option<usize>) {
    let job = draw(p, view, values);
    let (color, access) = decode::Memory {
        geometry: GEOM,
        shader: (CODE, p.code()),
        descriptor: (TABLE, view.descriptor()),
        data: (BO, memory),
    }
    .execute(&job);
    (color.map(f32::from_bits), access)
}
fn opcodes(p: &Program) -> impl Iterator<Item = (u32, u32)> + '_ {
    p.code()[p.fragment_entry()..p.code().len() - 112]
        .as_chunks::<16>()
        .0
        .iter()
        .map(|c| {
            let add = (word(c, 8) >> 2) & 0x1ffff | (word(c, 0) & 7) << 17;
            let msg = (word(c, 12) >> 22) & 31;
            (add, msg)
        })
}

fn extent(p: &Program, count: u32, values: &[f32]) -> [f32; 4] {
    let fp = p.push_for_extent([32; 2], values, 0, count).unwrap();
    let job = encode(p, values, &fp);
    let at = 1600 + 4 * usize::from(p.extent_slot().unwrap());
    assert_eq!(word(&job, at), count);
    let (out, read) = decode::Memory {
        geometry: GEOM,
        shader: (CODE, p.code()),
        descriptor: (0, &[]),
        data: (0, &[]),
    }
    .execute(&job);
    assert_eq!(read, None);
    out.map(f32::from_bits)
}

#[test]
fn query_is_a_live_sampler_and_signed_push_without_a_texture_read() {
    for version in ["140", "330 core", "320 es"] {
        let direct = compile(version, "", "color=vec4(float(textureSize(src)));");
        let alias = compile(
            version,
            "",
            "int width=textureSize(src);color=vec4(float(width));",
        );
        let qualified = compile(
            version,
            "",
            "highp int size=textureSize(src);color=vec4(float(size));",
        );
        assert_eq!(direct.code(), alias.code());
        assert_eq!(direct.code(), qualified.code());
        assert_eq!(direct.uniform_words(), 0);
        assert!(direct.uniforms().is_empty());
        assert_eq!(direct.sampler(), Some("src"));
        assert!(direct.buffer_sampler());
        assert!(direct.uses_uniform(Stage::Fragment, 0));
        assert!(!direct.uses_uniform(Stage::Vertex, 0));
        assert!(direct.size_only());
        assert!(!direct.needs_sampled_image());
        assert_eq!(direct.texel_count_slot(), None);
        assert_eq!(direct.extent_slot(), Some(0));
        assert_eq!(direct.fragment_push_pairs(), 1);
        assert_eq!(opcodes(&direct).filter(|&(op, _)| op == 0x3cbc4).count(), 4);
        assert!(!opcodes(&direct).any(|(_, msg)| matches!(msg, 1 | 2 | 3 | 5)));
        let code = direct.code().to_vec();
        for count in [1, 3, 257, 32768, 65535, 65536, 1] {
            let words = direct.push_for_extent([32; 2], &[], 0, count).unwrap();
            assert_eq!(words, [count, 0]);
            assert_eq!(extent(&direct, count, &[]), [count as f32; 4]);
            assert_eq!(direct.code(), code);
        }
        for bad in [0, 65537, u32::MAX] {
            assert!(direct.push_for_extent([32; 2], &[], 0, bad).is_err());
        }
        assert!(direct.push_for_extent([0; 2], &[], 0, 4).is_err());
        assert!(direct.push_for_extent([32; 2], &[0.], 0, 4).is_err());
        let real = sized_view(Format::Rgba8Unorm, 4);
        assert!(direct.push_for_buffer([32; 2], &[], 0, &real).is_err());
        assert!(
            direct
                .push_for_buffer_with_flat([32; 2], &[], 0, &real, 0, 0)
                .is_err()
        );
    }
}

#[test]
fn high_fau_lane_size_is_shared_among_queries_and_ordinary_float_operations() {
    let program = compile(
        "320 es",
        "uniform float scale;",
        "int whole=textureSize(src);highp int second=textureSize(src);
         float x=float(whole)*scale;
         color=vec4(x,float(second)+x,float(textureSize(src)),x+x);",
    );
    assert_eq!(program.uniform_words(), 1);
    assert_eq!(program.extent_slot(), Some(1));
    assert_eq!(program.fragment_push_pairs(), 1);
    assert_eq!(
        opcodes(&program).filter(|&(op, _)| op == 0x3cbc5).count(),
        4
    );
    assert_eq!(extent(&program, 6, &[0.25]), [1.5, 7.5, 6., 3.]);
}

#[test]
fn one_texel_fetch_and_texture_size_share_the_identical_checked_count() {
    for version in ["140", "330 core", "320 es"] {
        let p = compile(
            version,
            "layout(std140) uniform Select {int pick;};",
            "int n=textureSize(src);color=texelFetch(src,pick).bgra+float(n)*0.125;",
        );
        assert_eq!(p.uniform_words(), 1);
        assert_eq!(p.texel_count_slot(), Some(1));
        assert!(p.needs_sampled_image() && p.buffer_sampler() && !p.size_only());
        assert_eq!(p.extent_slot(), None);
        assert!(p.push_for_extent([32; 2], &[0.], 0, 4).is_err());
        assert_eq!(p.fragment_push_pairs(), 2);
        assert_eq!(opcodes(&p).filter(|&(op, _)| op == 0x3cbc5).count(), 4);
        assert_eq!(opcodes(&p).filter(|&(_, msg)| msg == 5).count(), 1);
        let mut memory = [0xa5; 128];
        memory[72..76].copy_from_slice(&[0, 255, 255, 0]);
        for count in [2, 3, 4] {
            let view = sized_view(Format::Rgba8Unorm, count);
            let bias = count as f32 * 0.125;
            let input = [f32::from_bits(2)];
            let (color, read) = execute(&p, &view, &input, &memory);
            if count == 2 {
                assert_eq!((color, read), ([bias; 4], Some(64)));
            } else {
                assert_eq!(
                    (color, read),
                    ([1. + bias, 1. + bias, bias, bias], Some(72))
                );
            }
            let mut stale = draw(&p, &view, &input);
            stale[1604] ^= 1;
            assert!(view.validate(&stale, GEOM, 1, view.descriptor()).is_err());
        }
    }
}

#[test]
fn an_unreachable_load_cannot_force_a_texel_allocation() {
    for version in ["140", "330 core", "320 es"] {
        let p = compile(
            version,
            "layout(std140) uniform Q {int pick;};",
            "vec4 dead=texelFetch(src,pick);color=vec4(float(textureSize(src)));",
        );
        assert_eq!(p.uniform_words(), 0);
        assert!(p.blocks().words.is_empty());
        assert!(p.size_only() && !p.needs_sampled_image() && p.buffer_sampler());
        assert_eq!(extent(&p, 57, &[]), [57.; 4]);
        let poly = p.polygon().unwrap();
        assert!(poly.raster().size_only() && !poly.raster().needs_sampled_image());
        assert_eq!(poly.raster().extent_slot(), p.extent_slot());
        assert!(!poly.capture().size_only());
        let live = pair(version, "pick");
        assert!(live.needs_sampled_image() && !live.size_only());
        assert!(live.push_for_extent([32; 2], &[0.], 0, 57).is_err());
    }
}

#[test]
fn ordinary_sampling_and_primitive_id_do_not_alias_the_extent() {
    let v = compile_shader(Stage::Vertex, include_str!("../shaders/sampled.vert")).unwrap();
    let f = compile_sampled_fragment(include_str!("../shaders/sampled.frag")).unwrap();
    let image = link(&v, &f).unwrap();
    assert!(image.needs_sampled_image() && !image.size_only() && !image.buffer_sampler());
    assert!(image.push_for_extent([32; 2], &[], 0, 3).is_err());
    let p = compile(
        "330 core",
        "",
        "color=vec4(float(textureSize(src))+float(gl_PrimitiveID));",
    );
    let push = p.push_for_extent([32; 2], &[], 9, 3).unwrap();
    assert_eq!(push, [3, 9f32.to_bits()]);
    let job = encode(&p, &[], &push);
    let (rgba, read) = decode::Memory {
        geometry: GEOM,
        shader: (CODE, p.code()),
        descriptor: (0, &[]),
        data: (0, &[]),
    }
    .execute(&job);
    assert_eq!(rgba.map(f32::from_bits), [12.; 4]);
    assert_eq!(read, None);
}

#[test]
fn invalid_dimension_arguments_undeclared_names_and_general_integer_uses_fail() {
    let shader = |body: &str| {
        format!("#version 330 core\nuniform samplerBuffer src;out vec4 c;void main(){{{body}}}")
    };
    for body in [
        "c=vec4(float(textureSize(src,0)));",
        "c=vec4(float(textureSize()));",
        "c=vec4(float(textureSize(other)));",
        "c=vec4(textureSize(src));",
        "c=vec4(float(textureSize(src).x));",
        "c=vec4(float(textureSize(src)+1));",
        "float n=textureSize(src);c=vec4(n);",
        "int n=textureSize(src);c=vec4(n);",
        "int n=textureSize(src);n=1;c=vec4(float(n));",
        "int n=textureSize(src);int n=textureSize(src);c=vec4(float(n));",
        "int n=textureSize(src);float n=0.0;c=vec4(float(n));",
        "int src=textureSize(src);c=vec4(float(src));",
        "int n=textureSize(src);c=vec4(float(n+1));",
        "int n=textureSize(src);c=texelFetch(src,n);",
        "c=vec4(float(n));int n=textureSize(src);",
    ] {
        assert!(compile_sampled_fragment(&shader(body)).is_err(), "{body}");
    }
    let valid = shader("c=vec4(float(textureSize(src)));");
    for bad in [
        valid.replace("samplerBuffer", "sampler2D"),
        valid.replace("330 core", "130"),
        valid.replace("330 core", "310 es\nprecision highp float;"),
        valid.replace("textureSize(src)", "textureSize(src,1)"),
    ] {
        assert!(compile_sampled_fragment(&bad).is_err(), "{bad}");
    }
    for (end, _) in valid.char_indices() {
        assert!(
            compile_sampled_fragment(&valid[..end]).is_err(),
            "truncated at {end}"
        );
    }
}

#[test]
fn changing_the_capture_policy_after_polygon_link_updates_the_cached_raster() {
    for version in ["140", "330 core", "320 es"] {
        let mut program = compile(version, "", "color=vec4(float(textureSize(src)));");
        let old = program.polygon().unwrap().raster();
        assert!(old.size_only());
        let slot = old.extent_slot().unwrap();
        let code = old.code().to_vec();
        let words = old.push_for_extent([16, 16], &[], 0, 7).unwrap();
        program.require_texel_storage();
        program.require_texel_storage();
        let raster = program.polygon().unwrap().raster();
        assert!(!raster.size_only());
        assert_eq!(raster.texel_count_slot(), Some(slot));
        assert_eq!(raster.code(), code);
        let view = sized_view(Format::Rgba8Unorm, 7);
        assert_eq!(
            raster.push_for_buffer([16, 16], &[], 0, &view).unwrap(),
            words
        );
    }
}
