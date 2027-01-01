//! Blits whose pixels need more than a place in a plane: those between the slices of a
//! volume, and those from all samples of an image.
use super::*;
use g31_compiler::graphics::{Stage, compile_general_shader};
use g31_linux::TexelClass;

/// The place of a texel leads from `map[0]` and `map[1]`, the size of the source is the
/// last one.
fn program(how: u32, class: TexelClass) -> io::Result<&'static Program> {
    static PROGRAMS: [OnceLock<Program>; 4] = [const { OnceLock::new() }; 4];
    const TEXEL: &str = "texelFetch(source, ivec3(ivec2(place.xy), 0), 0)";
    const MEAN: &str = "(texelFetch(source, ivec3(ivec2(place.xy), 0), 0)
                + texelFetch(source, ivec3(ivec2(place.xy), 1), 0)
                + texelFetch(source, ivec3(ivec2(place.xy), 2), 0)
                + texelFetch(source, ivec3(ivec2(place.xy), 3), 0)) * 0.25";
    let (index, letter, sampler, color) = match (how, class) {
        (abi::MIX_SLICES, TexelClass::Float) => {
            (0, "", "sampler3D", "texture(source, place / map[2].xyz)")
        }
        (abi::MIX_SAMPLES, TexelClass::Float) => (1, "", "sampler2DArray", MEAN),
        (abi::MIX_SAMPLES, TexelClass::Uint) => (2, "u", "sampler2DArray", TEXEL),
        (abi::MIX_SAMPLES, TexelClass::Sint) => (3, "i", "sampler2DArray", TEXEL),
        _ => return Err(refused!()),
    };
    let cell = &PROGRAMS[index];
    if let Some(program) = cell.get() {
        return Ok(program);
    }
    let source = format!(
        "#version 300 es
        precision highp float;
        precision highp int;
        uniform highp {letter}{sampler} source;
        uniform vec4 map[3];
        out highp {letter}vec4 color;
        void main() {{
            vec3 place = vec3(gl_FragCoord.xy * map[0].xy, 0.0) + map[1].xyz;
            color = {color};
        }}"
    );
    const VERTEX: &str = "#version 300 es
        layout(location = 0) in vec2 position;
        void main() { gl_Position = vec4(position, 0.0, 1.0); }";
    let compile = |stage, source| compile_general_shader(stage, source).map_err(io::Error::other);
    let mut vertex = compile(Stage::Vertex, VERTEX)?;
    let mut fragment = compile(Stage::Fragment, &source)?;
    fragment.require_fp32_blend();
    if !cfg!(any(test, debug_assertions)) {
        vertex.enable_fast_opt();
        fragment.enable_fast_opt();
    }
    let program = link(&vertex, &fragment).map_err(io::Error::other)?;
    Ok(cell.get_or_init(|| program))
}

pub(crate) unsafe extern "C" fn mix_vk_image(session: Handle, mix: *const abi::Mix) -> i32 {
    if session.is_null() || !session.cast::<VkSession>().is_aligned() {
        return -1;
    }
    // SAFETY: the caller keeps the session and the description for this call.
    let (s, Some(mix)) = (unsafe { (&*session.cast::<VkSession>(), mix.as_ref()) }) else {
        return -1;
    };
    s.outcome("a blit", s.attempt(|_| run(s, mix)))
}

fn run(session: &VkSession, mix: &abi::Mix) -> io::Result<()> {
    let to = &mix.target;
    let buffer = |bo: Handle| {
        let valid = !bo.is_null() && bo.cast::<Buffer>().is_aligned();
        // SAFETY: the caller keeps the memory of both images.
        valid
            .then(|| unsafe { &*bo.cast::<Buffer>() })
            .ok_or_else(|| refused!())
    };
    let (from_bo, to_bo) = (buffer(mix.source.bo)?, buffer(to.bo)?);
    let [x0, y0, x1, y1] = mix.rect;
    let size = [to.width, to.height];
    if x0 < 0 || y0 < 0 || x0 >= x1 || y0 >= y1 || x1 as u32 > size[0] || y1 as u32 > size[1] {
        return Err(refused!());
    }
    let format = targets::format(to.format).ok_or_else(|| unsupported!())?;
    let program = program(mix.how, format.class())?;
    let map = [
        mix.scale[0],
        mix.scale[1],
        0.,
        0.,
        mix.start[0],
        mix.start[1],
        mix.start[2],
        0.,
        mix.source.width as f32,
        mix.source.height as f32,
        mix.source.layer_count as f32,
        0.,
    ];
    let whole = [x0, y0, x1 - x0, y1 - y0] == [0, 0, size[0] as i32, size[1] as i32];
    let state = RasterState {
        scissor: (!whole).then_some([x0, y0, x1 - x0, y1 - y0]),
        ..RasterState::default()
    };

    let mut st = session.state.lock().unwrap_or_else(|e| e.into_inner());
    st.flush_pending_work(&session.pooled)?;
    st.throttle()?;
    let (from_res, to_res) = (from_bo.mapping().reservation, to_bo.mapping().reservation);
    st.wait_pending_transfer(from_res)?;
    st.wait_pending_transfer(to_res)?;
    let mut read = Vec::new();
    let source = std::slice::from_ref(&mix.source);
    let (device, budget) = (&session.device, &session.budget);
    let view = resolve_draw_texture(device, budget, &mut st, source, &mut read, None)?;
    let view = view.ok_or_else(|| refused!())?;
    to_bo.set_target_format(format);
    let old_writes = st.active_writes.len();
    let result = (|| {
        st.ensure_write(to_bo, true)?;
        st.try_hold_rt(from_bo);
        let mut waits = Vec::new();
        st.collect_waits(&[from_res], &[to_res], &mut waits);
        let waits: Vec<_> = waits.iter().collect();
        let blit = targets::Blit {
            device: &session.pooled,
            view: &view,
            color: MrtColor {
                target: ColorAttachment {
                    buffer: to_bo,
                    size,
                    stride: to.stride,
                    bgra: targets::blue_first(to.format),
                },
                opaque: false,
                format,
                offset: to.offset,
                load: match whole {
                    true => ColorLoad::Clear(ClearColor::default()),
                    false => ColorLoad::Keep,
                },
            },
            waits: &waits,
            writes: &st.active_writes,
        };
        blit.cover(program, &[(map, state)])
    })();
    match result {
        Ok(fence) => {
            st.record_rw_fence(fence, &[from_res], &[to_res]);
            Ok(())
        }
        Err(e) => {
            st.rollback_new_writes(old_writes);
            Err(e)
        }
    }
}
