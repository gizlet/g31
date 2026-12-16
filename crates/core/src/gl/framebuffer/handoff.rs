//! Optional framebuffer transition. Default surfaces, reads and explicit
//! synchronization points always use the existing vendor callbacks.
use super::*;
use g31_abi::{FRAME_DECLINED as DECLINE, INVALID_LAYOUT, NO_MEMORY};

fn transition(c: &mut Binding, target: u32, name: u32) -> Result<i32> {
    if !c.fbo_handoff
        || target != FBO
        || c.legacy.in_begin()
        || c.frames.draw != c.frames.read
        || c.frames.draw == name
    {
        return Ok(DECLINE);
    }
    if vertex::lost(c) {
        return Ok(-1);
    }
    if c.frames.draw == 0 {
        // There must be no default pass, marker or query to retire. Require
        // an existing FBO name so a failed allocation cannot change binding.
        if !vertex::handoff::pending(c)
            || vertex::has_work(c)
            || !matches!(c.frames.names.map.get(&name), Some(Some(_)))
        {
            return Ok(DECLINE);
        }
        vertex::handoff::ready(c, false)?;
    } else {
        if name != 0 || !vertex::handoff::eligible(c) {
            return Ok(DECLINE);
        }
        let f = c.frames.frame(DRAW)?;
        if f.samples() != 0
            || !matches!(f.draw_attachment(0),Some(Attachment::Texture(slot,level)) if texture::local_target(slot,*level))
        {
            return Ok(DECLINE);
        }
        // Storage and query completion can change the contents of these
        // planes. Resolve the new generation only after the previous one.
        vertex::handoff::prior(c)?;
        let (device, out) = c.frames.resolve(1)?;
        let status = vertex::handoff::submit(c, &device, &out.colors, out.depth.as_ref());
        if status != 0 {
            return Ok(status);
        }
    }
    c.frames.draw = name;
    c.frames.read = name;
    Ok(0)
}
pub(super) extern "C" fn try_bind(target: u32, name: u32) -> i32 {
    // Never interpret a missing binding as a successful switch.
    current(|c| {
        Ok(Some(match transition(c, target, name) {
            Ok(status) => status,
            Err(OUT_OF_MEMORY) => NO_MEMORY,
            Err(0x507) => {
                vertex::lose(c);
                -1
            }
            Err(_) => INVALID_LAYOUT,
        }))
    })
    .unwrap_or(DECLINE)
}
