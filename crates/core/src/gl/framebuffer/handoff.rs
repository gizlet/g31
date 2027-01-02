//! Optional framebuffer transition. Default surfaces, reads and explicit
//! synchronization points always use the existing vendor callbacks.
use super::*;
use g31_abi::{FRAME_DECLINED as DECLINE, INVALID_LAYOUT, NO_MEMORY};

impl Frame {
    /// Texture-only Z target. A packed D24S8 image attached solely as depth
    /// has a hidden stencil aspect which a load-op reset must preserve.
    pub(super) fn local_depth_extent(&self) -> Option<[u32; 2]> {
        let Attachment::Texture(slot, level) = self.depth.as_ref()? else {
            return None;
        };
        if self.stencil.is_some() || self.attached() != 0 || !texture::local_target(slot, *level) {
            return None;
        }
        let (size, format) = texture::info(slot, *level)?;
        (!size.contains(&0)
            && matches!(
                texture::canonical_depth_format(format),
                DEPTH16 | DEPTH24 | DEPTH32F
            ))
        .then_some(size)
    }
}

impl Bindings {
    pub(in crate::gl) fn draw_name(&self) -> u32 {
        self.draw
    }

    pub(in crate::gl) fn local_depth_extent(&self) -> Option<[u32; 2]> {
        self.frame(DRAW).ok()?.local_depth_extent()
    }

    fn resolve_async(&self, writes: u8) -> Result<(Device, Output)> {
        if writes != 0 {
            return self.resolve(writes);
        }
        let device = self.device.as_ref().ok_or(INVALID_OPERATION)?;
        let output = self
            .frame(DRAW)?
            .resolve(device, writes, Some(&self.depth_only_color))?;
        Ok((device.clone(), output))
    }
}

fn all_local_targets(f: &Frame, slots: u8) -> bool {
    if slots == 0 {
        return f.local_depth_extent().is_some();
    }
    f.samples() == 0
        && (0..8).all(|i| {
            slots & (1 << i) == 0
                || matches!(f.draw_attachment(i), Some(Attachment::Texture(slot, level)) if texture::local_target(slot, *level))
        })
}

/// A private four-sample RGBA8 renderbuffer, unshared with any other
/// context, may leave its binding like a local texture target. Image leases
/// and the detached queue order it against earlier readers and later ones.
fn local_msaa_target(c: &Binding, f: &Frame, slots: u8) -> bool {
    let private = |a: Option<&Attachment>| {
        matches!(a, Some(Attachment::Buffer(_)))
            && a.and_then(Attachment::plane)
                .is_some_and(|plane| plane.buffer.private_image())
    };
    slots == 1
        && f.samples() == 4
        && f.attached() == 1
        && Arc::strong_count(&c.objects) == 2
        && matches!(f.draw_attachment(0), Some(Attachment::Buffer(rb)) if lock(rb).format == RGBA8)
        && private(f.draw_attachment(0))
        && (f.depth.is_none() || private(f.depth.as_ref()))
        && f.stencil
            .as_ref()
            .is_none_or(|s| f.depth.as_ref().is_some_and(|d| d.same_image(s)))
}

pub(super) fn flush_draw_async(c: &mut Binding) -> Result<i32> {
    flush_to(c, 0)
}
fn flush_to(c: &mut Binding, next: u32) -> Result<i32> {
    if c.inputs.copy_target.is_some() {
        match vertex::flush_copy_target(c, true) {
            // What was recorded for the framebuffer may stand behind it.
            Ok(()) if vertex::has_work(c) => (),
            Ok(()) => return Ok(0),
            Err(0x507) => return Ok(-1),
            Err(OUT_OF_MEMORY) => return Ok(NO_MEMORY),
            Err(_) => return Ok(DECLINE),
        }
    }
    if !vertex::handoff::eligible(c) {
        return Ok(DECLINE);
    }
    let slots = vertex::written_slots(c);
    if slots == 1 {
        let f = c.frames.frame(DRAW)?;
        if f.routes.map[0] == 0 && matches!(f.colors[0], Some(Attachment::Texture(_, _))) {
            vertex::handoff::prior_fbo(c)?;
            let device = c.frames.device.as_ref().ok_or(INVALID_OPERATION)?.clone();
            let out = match c.frames.frame(DRAW)?.resolve_local_single(&device) {
                Ok(Some(view)) => view,
                Ok(None) => return Ok(DECLINE),
                Err(error) => {
                    vertex::handoff::join(c)?;
                    return Err(error);
                }
            };
            return Ok(vertex::handoff::submit_switch(
                c,
                &device,
                &out.colors,
                out.depth.as_ref(),
                next,
            ));
        }
    }
    let f = c.frames.frame(DRAW)?;
    if !all_local_targets(f, slots) && !local_msaa_target(c, f, slots) {
        return Ok(DECLINE);
    }
    // Image and query publication must precede plane resolution.
    // Only then can we compare actual color and depth reservations.
    // Unrelated in-flight SSBO writes cannot change FBO attachments.
    vertex::handoff::prior_fbo(c)?;
    let (device, out) = match c.frames.resolve_async(slots) {
        Ok(view) => view,
        Err(error) => {
            // A concurrent completion can invalidate a shared plane
            // before its observer publishes the failure. Report that
            // loss before interpreting a failed attachment lookup.
            vertex::handoff::join(c)?;
            return Err(error);
        }
    };
    if slots == 0
        && out
            .depth
            .as_ref()
            .is_none_or(|p| p.buffer.is_imported() || p.buffer.file_id() != device.id())
    {
        return Ok(DECLINE);
    }
    Ok(vertex::handoff::submit_switch(
        c,
        &device,
        &out.colors,
        out.depth.as_ref(),
        next,
    ))
}

fn transition(c: &mut Binding, target: u32, name: u32) -> Result<i32> {
    if target == g31_abi::FRAME_END {
        // The pass can leave them in the tile buffer.
        c.inputs.discard_zs |=
            c.frames.draw == 0 && c.inputs.copy_target.is_none() && vertex::has_work(c);
        return Ok(DECLINE);
    }
    if !cfg!(any(test, debug_assertions))
        && c.fbo_handoff != vertex::handoff::Mode::Off
        && !c.legacy.in_begin()
    {
        if c.inputs.copy_target.is_some() {
            match vertex::flush_copy_target(c, true) {
                Ok(()) => {}
                Err(0x507) => return Ok(-1),
                Err(e) => return Err(e),
            }
        }
        if target == g31_abi::FRAME_FLUSH_ASYNC {
            vertex::handoff::dispatch_batches(c)?;
            // Jobs that wait for others have to start now. If they cannot, those who need
            // them find out.
            if let Some(device) = &c.frames.device {
                let _ = device.submit_chain();
            }
            if c.frames.draw == 0 {
                if !vertex::has_work(c) && !vertex::lost(c) && vertex::handoff::storage_ready(c)? {
                    let _ = vertex::handoff::dispatch_batches(c);
                    vertex::handoff::ready(c, false)?;
                    return Ok(0);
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
            if name == g31_abi::FRAME_WAITS && !vertex::handoff::pending(c) {
                // No other thread could be faster.
                return Ok(DECLINE);
            }
            return flush_draw_async(c);
        }
        if target == READ {
            if vertex::lost(c) {
                return Ok(-1);
            }
            if name == 0 || c.frames.prepare(name, c.client).is_ok() {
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
                    || c.frames.prepare(name, c.client).is_err()
                {
                    return Ok(DECLINE);
                }
                vertex::handoff::ready(c, false)?;
            } else {
                let valid_target_fbo = name == 0
                    || (matches!(
                        c.fbo_handoff,
                        vertex::handoff::Mode::Pair | vertex::handoff::Mode::Batch
                    ) && c.frames.prepare(name, c.client).is_ok());
                if !valid_target_fbo {
                    return Ok(DECLINE);
                }
                if !vertex::has_work(c) {
                    vertex::handoff::ready(c, false)?;
                } else {
                    let status = flush_to(c, name)?;
                    if status != 0 {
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
    within(|c| {
        if !matches!(target, g31_abi::FRAME_END | g31_abi::FRAME_FLUSH_ASYNC) {
            c.repeat.forget();
        }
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
