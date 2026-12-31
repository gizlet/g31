//! CopyTexImage2D and CopyTexSubImage2D select only the read framebuffer.
//! The drawing framebuffer is relevant solely for preceding writes.
use super::*;
use crate::gl::texture::copy::{Job, Plan, Read};
use g31_abi::copy::Request as TexCopy;

fn select_source(c: &Binding, source: Side<'_>) -> Result<Read> {
    if !c.frames.read_color() {
        return Err(INVALID_OPERATION);
    }
    match source {
        Side::Default { color, .. } => {
            let format = gl_for_fourcc(color.format);
            Ok(Read::plane(color, format, true))
        }
        Side::Object(f) => {
            let (size, samples) = f.extent().ok_or(INVALID_FRAMEBUFFER)?;
            if samples != 0 {
                return Err(INVALID_OPERATION);
            }
            let attachment = f.read_attachment().ok_or(INVALID_OPERATION)?;
            if let Attachment::Texture(slot, level) = attachment {
                return Read::texture(slot, *level, size);
            }
            let plane = attachment.resolve(c.frames.device.as_ref().ok_or(INVALID_OPERATION)?)?;
            if plane.size != size || plane.samples != 0 {
                return Err(INVALID_FRAMEBUFFER);
            }
            let format = match attachment {
                Attachment::Buffer(image) => lock(image).image_format(),
                Attachment::Texture(..) => return Err(INVALID_FRAMEBUFFER),
            };
            Ok(Read::plane(plane, format, false))
        }
    }
}

fn region(
    area: texture::copy::Rect,
    src: [u32; 2],
    dst: [u32; 2],
    top_down: bool,
) -> Result<Region> {
    let endpoints = |[x, y]: [u32; 2]| [x, y, x + area.size[0], y + area.size[1]].map(|v| v as i32);
    Region::clip(
        Request {
            src: endpoints(area.src),
            dst: endpoints(area.dst),
            mask: COLOR,
            filter: 0x2600,
        },
        src,
        dst,
        top_down,
        false,
        None,
    )
    .ok_or(INVALID_OPERATION)
}

#[test]
fn default_and_offscreen_copies_visit_the_same_logical_texel_centers() {
    // Include narrow mip levels and non-power-of-two padded surfaces.
    for src in [[1, 1], [13, 17], [1023, 769], [16_384, 16_383]] {
        for top_down in [false, true] {
            for start in [[0, 0], src.map(|n| n / 3), src.map(|n| n - 1)] {
                let size = std::array::from_fn(|i| (src[i] - start[i]).min(17));
                let area = texture::copy::Rect {
                    src: start,
                    dst: [7, 13],
                    size,
                };
                let clipped = region(area, src, [30, 36], top_down).unwrap();
                assert_eq!(clipped.area, [7, 13, size[0] as i32, size[1] as i32]);
                for axis in 0..2 {
                    let a = clipped.uv[0][axis];
                    let b = clipped.uv[1 << axis][axis];
                    for i in 0..size[axis] {
                        let center = (i as f32 + 0.5) / size[axis] as f32;
                        let sample = ((a + (b - a) * center) * src[axis] as f32).floor() as u32;
                        let logical = start[axis] + i;
                        let physical = if axis == 1 && top_down {
                            src[axis] - 1 - logical
                        } else {
                            logical
                        };
                        assert_eq!(sample, physical);
                    }
                }
            }
        }
    }
}

fn submit(device: &Device, job: Job) -> Result<()> {
    if device.is_lost() {
        return Err(LOST);
    }
    let area = region(job.area, job.src.size, job.dst.size, job.top_down)?;
    let mut targets = Vec::new();
    targets.try_reserve_exact(1).map_err(|_| OUT_OF_MEMORY)?;
    targets.push(job.dst);
    let keep = transfer::Keep::Values;
    let mut copy =
        Copy::new(job.src, targets, area, keep, job.channels, false)?.swizzled(job.swizzle)?;
    if job.initialize {
        copy = copy.initialize_texture();
    }
    transfer::execute(device, Some(copy), None)
}

unsafe fn run(c: &mut Binding, req: TexCopy, target: *const Target) -> Result<()> {
    if c.legacy.in_begin() {
        return Err(INVALID_OPERATION);
    }
    req.validate()?;
    if vertex::lost(c) {
        return Err(LOST);
    }
    // Fast zero-wait coalescing GPU blit quad path for offscreen RGBA8
    // `glCopyTexSubImage2D` (e.g. PPSSPP bloom / framebuffer-to-texture copies).
    // Check before building `Plan` so steady-state copies avoid constructing
    // and immediately dropping an unused plan and relocking both textures.
    if !cfg!(any(test, debug_assertions))
        && req.sub
        && req.target == TEXTURE_2D
        && c.frames.read != 0
        && c.frames.read_color()
        && req.rect[0] >= 0
        && req.rect[1] >= 0
        && req.rect[2] > 0
        && req.rect[3] > 0
        && req.dst[0] >= 0
        && req.dst[1] >= 0
        && let Ok(f) = c.frames.frame(READ)
        && f.status() == COMPLETE
        && let Some(Attachment::Texture(src_slot, sl)) = f.read_attachment()
        && let Some((src_size, pre_sample)) = texture::copy_src_rgba8(src_slot, *sl)
        && i64::from(req.rect[0]) + i64::from(req.rect[2]) <= i64::from(src_size[0])
        && i64::from(req.rect[1]) + i64::from(req.rect[3]) <= i64::from(src_size[1])
        && let Ok(dst_slot) = c.textures.active(TEXTURE_2D)
        && let Some((dst_size, dst_local, dst_has_gpu, dst_format)) =
            texture::copy_dst_rgba8(dst_slot, req.level)
        && dst_local
        && let swizzle = texture::copied_channels(dst_format)
        && (pre_sample.is_some() || swizzle == [0, 1, 2, 3])
        && i64::from(req.dst[0]) + i64::from(req.rect[2]) <= i64::from(dst_size[0])
        && i64::from(req.dst[1]) + i64::from(req.rect[3]) <= i64::from(dst_size[1])
    {
        let src_slot = src_slot.clone();
        let sl = *sl;
        let dst_slot = dst_slot.clone();
        let pre_sample = pre_sample.map(|sample| sample.swizzled(swizzle));
        let area = Region::unit_copy(
            [req.rect[0], req.rect[1]],
            [req.dst[0], req.dst[1]],
            [req.rect[2], req.rect[3]],
            src_size,
        );
        if try_enqueue_tex_copy_pre(
            c,
            &src_slot,
            sl,
            dst_slot,
            req.level,
            dst_size,
            area,
            pre_sample,
            Some(dst_has_gpu),
            true,
        )? {
            return Ok(());
        }
    }
    let select = |c: &Binding| {
        // SAFETY: the vendor pins the current read image across this call.
        let side = unsafe { Side::select(&c.frames, READ, target) }?;
        Plan::new(c, req, select_source(c, side)?)
    };
    let mut plan = select(c)?;
    if plan.empty() {
        return Ok(());
    }
    // Direct core callers can still have a prior render-to-texture
    // writer even when the current draw framebuffer is clean.
    if c.inputs.copy_target.is_some() {
        vertex::flush_copy_target(c, false)?;
    }
    vertex::settle_producers(c)?;
    vertex::handoff::join(c)?;
    if vertex::has_work(c) {
        // The owner of a default draw surface must flush it first.
        if c.frames.draw == 0 {
            return Err(INVALID_OPERATION);
        }
        drop(plan);
        flush_current(c)?;
        plan = select(c)?;
    }
    plan.execute(c.frames.device.as_ref(), submit)
}

/// # Safety
/// The caller retains a valid default target descriptor and its BO
/// through return. A user framebuffer requires no vendor handle.
pub(in crate::gl) unsafe extern "C" fn invoke(req: TexCopy, target: *const Target) -> u32 {
    if !crate::gl::dispatch::valid_copy_owner() {
        return INVALID_OPERATION;
    }
    current(|c| {
        // SAFETY: synchronous call with the vendor's original descriptor.
        let result = unsafe { run(c, req, target) };
        if result == Err(LOST) {
            vertex::lose(c);
        }
        Ok(Some(result.err().unwrap_or(0)))
    })
    .unwrap_or(INVALID_OPERATION)
}

pub(in crate::gl) fn copy_fbo(c: &mut Binding, req: TexCopy) -> Result<()> {
    // SAFETY: no window system tokens are passed.
    let result = unsafe { run(c, req, null()) };
    if result == Err(LOST) {
        vertex::lose(c)
    }
    result
}

pub(in crate::gl) extern "C" fn direct(req: TexCopy) {
    // SAFETY: raw core calls have no window system read surface.
    let err = unsafe { invoke(req, null()) };
    if err != 0 {
        crate::gl::dispatch::record_error(err);
    }
}
pub(in crate::gl) extern "C" fn image(
    target: u32,
    level: i32,
    internal: u32,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    border: i32,
) {
    crate::gl::legacy::replay::copy(
        TexCopy {
            target,
            level,
            internal,
            border,
            rect: [x, y, w, h],
            dst: [0, 0],
            sub: false,
            layer: 0,
        },
        direct,
    )
}
pub(in crate::gl) extern "C" fn sub(
    target: u32,
    level: i32,
    dx: i32,
    dy: i32,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
) {
    let request = TexCopy::part(target, level, [dx, dy], [x, y, w, h]);
    crate::gl::legacy::replay::copy(request, direct)
}
pub(in crate::gl) extern "C" fn sub_of_layer(
    target: u32,
    level: i32,
    dx: i32,
    dy: i32,
    dz: i32,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
) {
    let request = TexCopy::part_of_layer(target, level, [dx, dy, dz], [x, y, w, h]);
    crate::gl::legacy::replay::copy(request, direct)
}
