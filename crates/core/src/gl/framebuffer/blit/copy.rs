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
        Side::Default { color, .. } => Ok(Read::plane(color, true)),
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
            Ok(Read::plane(plane, false))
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

fn submit(device: &Device, job: Job) -> Result<()> {
    if device.is_lost() {
        return Err(LOST);
    }
    let area = region(job.area, job.src.size, job.dst.size, job.top_down)?;
    let mut targets = Vec::new();
    targets.try_reserve_exact(1).map_err(|_| OUT_OF_MEMORY)?;
    targets.push(job.dst);
    let mut copy = Copy::new(job.src, targets, area, false, job.channels, false)?;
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
    let select = |c: &Binding| {
        // SAFETY: the vendor pins the current read image across this call.
        let side = unsafe { Side::select(&c.frames, READ, target) }?;
        Plan::new(c, req, select_source(c, side)?)
    };
    let mut plan = select(c)?;
    if plan.empty() {
        return Ok(());
    }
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

fn direct(req: TexCopy) {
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
    direct(TexCopy {
        target,
        level,
        internal,
        border,
        rect: [x, y, w, h],
        dst: [0, 0],
        sub: false,
    })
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
    direct(TexCopy {
        target,
        level,
        internal: 0,
        border: 0,
        rect: [x, y, w, h],
        dst: [dx, dy],
        sub: true,
    })
}
