//! Optional framebuffer transition. Default surfaces, reads and explicit
//! synchronization points always use the existing vendor callbacks.
use super::*;
use g31_abi::{FRAME_DECLINED as DECLINE, INVALID_LAYOUT, NO_MEMORY};

fn all_local_targets(f: &Frame, slots: u8) -> bool {
    f.samples() == 0
        && slots != 0
        && (0..8).all(|i| {
            slots & (1 << i) == 0
                || matches!(f.draw_attachment(i), Some(Attachment::Texture(slot, level)) if texture::local_target(slot, *level))
        })
}

fn flush_draw_async(c: &mut Binding) -> Result<i32> {
    if !vertex::handoff::eligible(c) {
        return Ok(DECLINE);
    }
    let slots = vertex::written_slots(c);
    let f = c.frames.frame(DRAW)?;
    if !all_local_targets(f, slots) {
        return Ok(DECLINE);
    }
    // Storage and query publication must precede plane resolution.
    // Only then can we compare actual color and depth reservations.
    vertex::handoff::prior(c)?;
    let (device, out) = match c.frames.resolve(slots) {
        Ok(view) => view,
        Err(error) => {
            // A concurrent completion can invalidate a shared plane
            // before its observer publishes the failure. Report that
            // loss before interpreting a failed attachment lookup.
            vertex::handoff::join(c)?;
            return Err(error);
        }
    };
    Ok(vertex::handoff::submit(
        c,
        &device,
        &out.colors,
        out.depth.as_ref(),
    ))
}

fn transition(c: &mut Binding, target: u32, name: u32) -> Result<i32> {
    if !cfg!(any(test, debug_assertions))
        && c.fbo_handoff != vertex::handoff::Mode::Off
        && !c.legacy.in_begin()
    {
        if target == g31_abi::FRAME_FLUSH_ASYNC {
            if c.frames.draw == 0 {
                if !vertex::has_work(c)
                    && !vertex::lost(c)
                    && vertex::handoff::storage_ready(c)?
                {
                    let _ = vertex::handoff::dispatch_batches(c);
                    vertex::handoff::ready(c, false)?;
                    return Ok(0);
                }
                if vertex::handoff::trace_pp_win() && vertex::handoff::pending(c) {
                    eprintln!("TR_SW_NO kind=flush_async draw=0 hw={} dlen={}", vertex::has_work(c), vertex::handoff::trace_dlen(c));
                }
                return Ok(DECLINE);
            }
            if vertex::lost(c) {
                return Ok(-1);
            }
            if !vertex::has_work(c) {
                vertex::handoff::ready(c, false)?;
                return Ok(0);
            }
            return flush_draw_async(c);
        }
        if target == READ {
            if vertex::lost(c) {
                return Ok(-1);
            }
            if name == 0 || matches!(c.frames.names.map.get(&name), Some(Some(_))) {
                c.frames.read = name;
                return Ok(0);
            }
            return Ok(DECLINE);
        }
        if matches!(target, FBO | DRAW) {
            if vertex::lost(c) {
                return Ok(-1);
            }
            if c.frames.draw == name {
                if target == FBO {
                    c.frames.read = name;
                }
                return Ok(0);
            }
            if c.frames.draw == 0 {
                if !vertex::handoff::pending(c)
                    || vertex::has_work(c)
                    || !matches!(c.frames.names.map.get(&name), Some(Some(_)))
                {
                    if vertex::handoff::trace_pp_win() && vertex::handoff::pending(c) {
                        eprintln!("TR_SW_NO kind=from0 to={name} hw={} dlen={}", vertex::has_work(c), vertex::handoff::trace_dlen(c));
                    }
                    return Ok(DECLINE);
                }
                vertex::handoff::ready(c, false)?;
            } else {
                let valid_target_fbo = name == 0
                    || (matches!(
                        c.fbo_handoff,
                        vertex::handoff::Mode::Pair | vertex::handoff::Mode::Batch
                    ) && matches!(c.frames.names.map.get(&name), Some(Some(_))));
                if !valid_target_fbo {
                    return Ok(DECLINE);
                }
                if !vertex::has_work(c) {
                    vertex::handoff::ready(c, false)?;
                } else {
                    let status = flush_draw_async(c)?;
                    if status != 0 {
                        if vertex::handoff::trace_pp_win() {
                            eprintln!("TR_SW_NO kind=from_fbo from={} to={name} st={status} hw={} dlen={}", c.frames.draw, vertex::has_work(c), vertex::handoff::trace_dlen(c));
                        }
                        return Ok(status);
                    }
                }
            }
            c.frames.draw = name;
            if target == FBO {
                c.frames.read = name;
            }
            return Ok(0);
        }
    }
    if c.fbo_handoff == vertex::handoff::Mode::Off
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
        let valid_target_fbo = name == 0
            || (matches!(
                c.fbo_handoff,
                vertex::handoff::Mode::Pair | vertex::handoff::Mode::Batch
            ) && matches!(c.frames.names.map.get(&name), Some(Some(_))));
        if !valid_target_fbo {
            return Ok(DECLINE);
        }
        if !vertex::handoff::eligible(c) {
            return Ok(DECLINE);
        }
        let f = c.frames.frame(DRAW)?;
        if f.samples() != 0
            || !matches!(f.draw_attachment(0),Some(Attachment::Texture(slot,level)) if texture::local_target(slot,*level))
        {
            return Ok(DECLINE);
        }
        // Storage and query publication must precede plane resolution.
        // Only then can we compare actual color and depth reservations.
        vertex::handoff::prior(c)?;
        let (device, out) = match c.frames.resolve(1) {
            Ok(view) => view,
            Err(error) => {
                // A concurrent completion can invalidate a shared plane
                // before its observer publishes the failure. Report that
                // loss before interpreting a failed attachment lookup.
                vertex::handoff::join(c)?;
                return Err(error);
            }
        };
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
