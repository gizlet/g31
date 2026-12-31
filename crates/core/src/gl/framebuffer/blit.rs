//! Validate the entire GL operation before acquiring writable images. A
//! resolve is a new read of the layered renderbuffer, never a state change
//! on the original attachment. Staging for a clipped resolve stays on-GPU.
pub(super) mod copy;
#[cfg(test)]
mod mip;
mod transfer;
use super::{region::Region, *};
use g31_abi::blit::{Request, Target};
use transfer::{Copy, Keep, LOST};
pub(in crate::gl) use transfer::{copy_bits, store_cleared_depth};

const COLOR: u32 = 0x4000;
const Z: u32 = 0x100;
const S: u32 = 0x400;
const RGB8: u32 = 0x8051;

#[derive(Clone, Copy, Debug)]
struct Info {
    size: [u32; 2],
    samples: u32,
    color: u32,
    depth: u32,
    stencil: bool,
    top_down: bool,
}

impl Info {
    // Shared attachments can be redefined without changing dimensions.
    // The plane must still store the format that was validated.
    fn check_color(self, fourcc: u32) -> Result<()> {
        let stored = gl_for_fourcc(fourcc);
        // An upload can keep the four bits per channel that no target has.
        if stored == gl_for_fourcc(stored_fourcc(self.color, self.samples)) || stored == self.color
        {
            Ok(())
        } else {
            Err(INVALID_FRAMEBUFFER)
        }
    }
}

/// The sized format of an image. Unsized ones store eight bits per channel.
fn sized(format: u32) -> u32 {
    match format {
        0x1908 => RGBA8,
        texture::RGB => RGB8,
        other => other,
    }
}

enum Side<'a> {
    Object(&'a Frame),
    Default {
        color: Plane,
        depth: Option<Plane>,
        top_down: bool,
    },
}
impl<'a> Side<'a> {
    /// # Safety
    /// A non-null default descriptor contains live, core-owned BO handles
    /// pinned by the EGL surface or GLX drawable guard for this call.
    unsafe fn select(frames: &'a Bindings, point: u32, default: *const Target) -> Result<Self> {
        if frames.id(point)? != 0 {
            let frame = frames.frame(point)?;
            if frame.status() != COMPLETE {
                return Err(INVALID_FRAMEBUFFER);
            }
            return Ok(Self::Object(frame));
        }
        // SAFETY: the selecting vendor retains the descriptor and tokens.
        let target = unsafe { default.as_ref() }.ok_or(INVALID_FRAMEBUFFER)?;
        let [w, h] = target.size;
        if !(1..=16384).contains(&w)
            || !(1..=16384).contains(&h)
            || !matches!(
                &target.format.to_le_bytes(),
                b"AB24" | b"XB24" | b"AR24" | b"XR24"
            )
        {
            return Err(INVALID_FRAMEBUFFER);
        }
        let plane = |token: Handle, stride: u32, format: u32| -> Result<Plane> {
            // SAFETY: the vendor never passes an application GL name here.
            let buffer = unsafe { token.cast::<Buffer>().as_ref() }.ok_or(INVALID_FRAMEBUFFER)?;
            if buffer.is_heap()
                || stride < w * 4
                || !stride.is_multiple_of(64)
                || u64::from(stride) * u64::from(h) > buffer.size()
            {
                return Err(INVALID_FRAMEBUFFER);
            }
            Ok(Plane {
                samples: 0,
                buffer: buffer.clone(),
                offset: 0,
                stride,
                size: target.size,
                format,
                initialized: Arc::default(),
            })
        };
        Ok(Self::Default {
            color: plane(target.storage, target.stride, target.format)?,
            depth: if target.depth.is_null() {
                None
            } else {
                Some(plane(target.depth, (w * 4).next_multiple_of(64), D24S8)?)
            },
            top_down: true,
        })
    }
    fn attachment(f: &Frame, slot: Option<usize>) -> Option<&Attachment> {
        match slot {
            Some(i) => f.draw_attachment(i),
            None => f.read_attachment(),
        }
    }
    fn info(&self, slot: Option<usize>) -> Result<Info> {
        match self {
            Self::Object(f) => {
                let (size, samples) = f.extent().ok_or(INVALID_FRAMEBUFFER)?;
                let color = match Self::attachment(f, slot) {
                    Some(Attachment::Texture(t, level)) => {
                        texture::info(t, *level).ok_or(INVALID_FRAMEBUFFER)?.1
                    }
                    Some(Attachment::Buffer(b)) => lock(b).image_format(),
                    None => 0,
                };
                Ok(Info {
                    size,
                    samples,
                    color: sized(color),
                    depth: f.depth.as_ref().map_or(0, Attachment::zs_format),
                    stencil: f.stencil.is_some(),
                    top_down: false,
                })
            }
            Self::Default {
                color,
                depth,
                top_down,
            } => Ok(Info {
                size: color.size,
                samples: 0,
                color: if color.opaque() { RGB8 } else { RGBA8 },
                depth: if depth.is_some() { D24S8 } else { 0 },
                stencil: depth.is_some(),
                top_down: *top_down,
            }),
        }
    }
    fn plane(&self, d: &Device, zs: bool, slot: Option<usize>, info: Info) -> Result<Plane> {
        let mut p = match self {
            Self::Default { color, depth, .. } => {
                if zs {
                    depth.as_ref().ok_or(INVALID_FRAMEBUFFER)?
                } else {
                    color
                }
            }
            .local(d)?,
            Self::Object(f) if zs => f
                .depth
                .as_ref()
                .or(f.stencil.as_ref())
                .ok_or(INVALID_FRAMEBUFFER)?
                .resolve_depth(d)?,
            Self::Object(f) => match Self::attachment(f, slot).ok_or(INVALID_FRAMEBUFFER)? {
                Attachment::Texture(t, level) if slot.is_none() => {
                    texture::blit_source(t, *level, d)?
                }
                attachment => attachment.resolve(d)?,
            },
        };
        // Recheck after resolving a shared object. Its backing can be
        // redefined by a different context between validation and use.
        if p.size != info.size || p.samples != info.samples {
            return Err(INVALID_FRAMEBUFFER);
        }
        if zs {
            // D24S8 uses little-endian Z24 in RGB and stencil in A. The
            // pass restore already uses this lossless raw-byte view.
            p.format = u32::from_le_bytes(*b"AB24");
        } else {
            info.check_color(p.format)?;
        }
        Ok(p)
    }
    fn same_image(&self, other: &Self, slot: Option<usize>) -> bool {
        match (self, other) {
            (Self::Object(a), Self::Object(b)) if slot.is_none() => {
                let left = a.depth.as_ref().or(a.stencil.as_ref());
                let right = b.depth.as_ref().or(b.stencil.as_ref());
                left.zip(right).is_some_and(|(x, y)| x.same_image(y))
            }
            (Self::Object(a), Self::Object(b)) => a
                .read_attachment()
                .zip(Self::attachment(b, slot))
                .is_some_and(|(x, y)| x.same_image(y)),
            _ => false,
        }
    }
}

fn extent(r: [i32; 4]) -> [u32; 2] {
    [r[0].abs_diff(r[2]), r[1].abs_diff(r[3])]
}

fn validate(client: Client, r: Request, src: Info, dst: Info) -> Result<(bool, u8)> {
    let color = r.mask & COLOR != 0;
    let depth = r.mask & Z != 0 && src.depth != 0 && dst.depth != 0;
    let stencil = r.mask & S != 0 && src.stencil && dst.stencil;
    if depth && src.depth != dst.depth {
        return Err(INVALID_OPERATION);
    }
    // Integers go to those of the same kind, one by one.
    let signed = |image: Info| texture::Integers::of(image.color).map(|i| i.signed);
    if color && (signed(src) != signed(dst) || signed(src).is_some() && r.filter != 0x2600) {
        return Err(INVALID_OPERATION);
    }
    if client == Client::Es {
        if dst.samples != 0
            || src.samples != 0 && (r.src != r.dst || color && src.color != dst.color)
        {
            return Err(INVALID_OPERATION);
        }
    } else if (src.samples != 0 || dst.samples != 0)
        && (extent(r.src) != extent(r.dst)
            || (src.samples != 0 && dst.samples != 0 && src.samples != dst.samples))
    {
        return Err(INVALID_OPERATION);
    }
    Ok((color, (u8::from(depth) * 7) | (u8::from(stencil) * 8)))
}

#[derive(Debug)]
struct Selection {
    src: Info,
    dst: Info,
    formats: [u32; 8],
    slots: u8,
    zs: u8,
    region: Region,
    linear: bool,
}

fn select(
    c: &Binding,
    mut request: Request,
    source: &Side<'_>,
    destination: &Side<'_>,
) -> Result<Option<Selection>> {
    let src = source.info(None)?;
    let slots = if request.mask & COLOR != 0 && c.frames.read_color() {
        c.frames.draw_slots()
    } else {
        0
    };
    if slots == 0 {
        request.mask &= !COLOR;
    }
    let first = if slots == 0 {
        0
    } else {
        slots.trailing_zeros() as usize
    };
    let dst = destination.info(Some(first))?;
    let (_, zs) = validate(c.client, request, src, dst)?;
    if zs != 0 && c.client == Client::Es && source.same_image(destination, None) {
        return Err(INVALID_OPERATION);
    }
    // Validate every draw location before allocating storage or issuing
    // any work. A late format or alias error cannot write an earlier slot.
    let mut formats = [0; 8];
    for (slot, format) in formats.iter_mut().enumerate() {
        if slots & (1 << slot) == 0 {
            continue;
        }
        let info = destination.info(Some(slot))?;
        if info.color == 0 || info.size != dst.size || info.samples != dst.samples {
            return Err(INVALID_FRAMEBUFFER);
        }
        validate(c.client, request, src, info)?;
        *format = info.color;
        if c.client == Client::Es && source.same_image(destination, Some(slot)) {
            return Err(INVALID_OPERATION);
        }
    }
    if slots == 0 && zs == 0 {
        return Ok(None);
    }
    let Some(region) = Region::clip(
        request,
        src.size,
        dst.size,
        src.top_down,
        dst.top_down,
        c.raster.scissor_box(),
    ) else {
        return Ok(None);
    };
    let linear = request.filter == 0x2601
        && src.samples == 0
        && dst.samples == 0
        && extent(request.src) != extent(request.dst);
    Ok(Some(Selection {
        src,
        dst,
        formats,
        slots,
        zs,
        region,
        linear,
    }))
}

fn perform(c: &Binding, request: Request, source: Side<'_>, destination: Side<'_>) -> Result<u32> {
    let Some(Selection {
        src,
        dst,
        formats,
        slots,
        zs,
        region,
        linear,
    }) = select(c, request, &source, &destination)?
    else {
        return Ok(0);
    };
    let d = c.frames.device.as_ref().ok_or(INVALID_OPERATION)?;
    if vertex::lost(c) || d.is_lost() {
        return Err(LOST);
    }
    let pooled = super::pooled_device(c);
    let d = pooled.as_ref().unwrap_or(d);
    let prepare = |depth: bool, channels: u8| {
        let a = source.plane(d, depth, None, src)?;
        let mut targets = Vec::new();
        let enabled = if depth { 1 } else { slots };
        targets
            .try_reserve_exact(enabled.count_ones() as usize)
            .map_err(|_| OUT_OF_MEMORY)?;
        for (index, color) in formats.into_iter().enumerate() {
            if enabled & (1 << index) == 0 {
                continue;
            }
            let b = destination.plane(d, depth, Some(index), Info { color, ..dst })?;
            // The levels of one texture can share a buffer.
            if a.buffer.handle() == b.buffer.handle()
                && a.offset == b.offset
                && c.client == Client::Es
            {
                return Err(INVALID_OPERATION);
            }
            targets.push(b);
        }
        let keep = match depth {
            true => Keep::Depth,
            false if converts_srgb(c.client) => Keep::Colors,
            false => Keep::Values,
        };
        Copy::new(a, targets, region, keep, channels, linear)
    };
    let rgba = (slots != 0).then(|| prepare(false, 15)).transpose()?;
    let packed = (zs != 0).then(|| prepare(true, zs)).transpose()?;
    transfer::execute(d, rgba, packed)?;
    Ok((if slots != 0 { COLOR } else { 0 })
        | (if zs & 7 != 0 { Z } else { 0 })
        | (if zs & 8 != 0 { S } else { 0 }))
}

/// OpenGL ES converts the colors of a blit from and to sRGB. OpenGL copies
/// their bytes unless GL_FRAMEBUFFER_SRGB is enabled, which it never is here.
fn converts_srgb(client: Client) -> bool {
    client == Client::Es
}

#[cold]
#[inline(never)]
fn init_deferred_blit_program(
    slot: &std::sync::OnceLock<Arc<g31_compiler::graphics::Program>>,
) -> Result<Arc<g31_compiler::graphics::Program>> {
    let mut vertex = g31_compiler::graphics::compile_uv_vertex(
        "#version 300 es\nlayout(location=0) in vec2 position; layout(location=1) in vec2 coords; out vec2 uv; void main(){uv=coords;gl_Position=vec4(position,0.0,1.0);}",
    )
    .map_err(|_| INVALID_OPERATION)?;
    let mut fragment = g31_compiler::graphics::compile_sampled_fragment(
        "#version 300 es\nprecision highp float; in vec2 uv; uniform highp sampler2D source; layout(location=0) out vec4 dst0; void main(){dst0=texture(source,uv);}",
    )
    .map_err(|_| INVALID_OPERATION)?;
    if !cfg!(any(test, debug_assertions)) {
        vertex.enable_fast_opt();
        fragment.enable_fast_opt();
    }
    let linked = g31_compiler::graphics::link(&vertex, &fragment).map_err(|_| INVALID_OPERATION)?;
    Ok(slot.get_or_init(|| Arc::new(linked)).clone())
}

#[inline]
fn deferred_blit_program() -> Result<Arc<g31_compiler::graphics::Program>> {
    static PROG: std::sync::OnceLock<Arc<g31_compiler::graphics::Program>> =
        std::sync::OnceLock::new();
    if let Some(p) = PROG.get() {
        return Ok(p.clone());
    }
    init_deferred_blit_program(&PROG)
}

fn full_resolve(request: Request, s: &Selection) -> bool {
    let [w, h] = s.src.size;
    let rect = [0, 0, w as i32, h as i32];
    request.mask == COLOR
        && request.filter == 0x2600
        && request.src == rect
        && request.dst == rect
        && s.region.area == rect
        && s.region.uv == [[0., 0.], [1., 0.], [0., 1.], [1., 1.]]
        && s.slots == 1
        && s.zs == 0
        && s.src.samples == 4
        && s.dst.samples == 0
        && s.dst.size == s.src.size
        && s.src.color == RGBA8
        && s.dst.color == RGBA8
}

/// Record the blit as a draw into the pass of its destination, a framebuffer
/// object or the default framebuffer that `window` describes.
///
/// # Safety
/// See `Side::select` for `window`.
unsafe fn try_defer_color_blit(
    c: &mut Binding,
    r: Request,
    window: *const Target,
) -> Result<Option<u32>> {
    if cfg!(any(test, debug_assertions))
        || c.fbo_handoff == vertex::handoff::Mode::Off
        || c.frames.read == 0
        || c.frames.draw == 0 && window.is_null()
        || c.frames.read == c.frames.draw
        || r.mask & (Z | S) != 0
        || !vertex::can_defer_blit(c)
    {
        return Ok(None);
    }
    let (selection, src_sample, dst_size) = {
        // SAFETY: the read side is a framebuffer object. The caller pins the
        // window while its size and format are read.
        let src = unsafe { Side::select(&c.frames, READ, std::ptr::null()) }?;
        let mut dst = unsafe { Side::select(&c.frames, DRAW, window) }?;
        if let Side::Default { top_down, .. } = &mut dst {
            // Draws use the coordinates of GL. The pass turns them over.
            *top_down = false;
        }
        let Some(sel) = select(c, r, &src, &dst)? else {
            return Ok(Some(0));
        };
        // The read FBO was submitted at the draw binding change. Capture
        // all four stored layers now, before any subsequent state change.
        if full_resolve(r, &sel)
            && c.client == Client::Es
            && Arc::strong_count(&c.objects) == 2
            && vertex::can_record_resolve(c)
            && let (Side::Object(rf), Side::Object(df)) = (&src, &dst)
            && matches!(rf.read_attachment(), Some(Attachment::Buffer(_)))
            && df.attached() == 1
            && matches!(df.draw_attachment(0), Some(Attachment::Texture(t, l)) if texture::local_target(t, *l))
            && let Some(device) = &c.frames.device
        {
            let plane = src.plane(device, false, None, sel.src)?;
            let dest = dst.plane(device, false, Some(0), sel.dst)?;
            if !dest.buffer.private_image()
                || dest.buffer.shares_image(&plane.buffer)
                || dest.bgra()
                || plane.bgra()
                || dest.opaque()
                || plane.opaque()
            {
                return Ok(None);
            }
            let attachment = g31_linux::ColorAttachment {
                buffer: &plane.buffer,
                size: plane.size,
                stride: plane.stride,
                bgra: false,
            };
            let Ok((program, offsets)) = device.color_resolve_inputs(attachment, plane.offset)
            else {
                return Ok(None);
            };
            if !vertex::handoff::storage_ready(c)? {
                return Ok(None);
            }
            let layers = offsets.map(|off| texture::color_layer(plane.clone(), off));
            vertex::enqueue_resolve(c, program, layers, plane.size)?;
            return Ok(Some(COLOR));
        }
        let srgb = [sel.src.color, sel.dst.color].contains(&SRGB8_ALPHA8);
        if sel.zs != 0
            || sel.slots != 1
            || sel.src.samples != 0
            || sel.dst.samples != 0
            // A draw always converts.
            || srgb && !converts_srgb(c.client)
            // Its program has half floats.
            || target_format_for_gl(sel.dst.color).has_wide_floats()
            || src.same_image(&dst, Some(0))
        {
            return Ok(None);
        }
        let Side::Object(rf) = src else {
            return Ok(None);
        };
        if let Side::Object(df) = dst
            && !df.draw_attachment(0).is_some_and(Attachment::is_local)
        {
            return Ok(None);
        }
        let (Some(device), Some(from)) = (&c.frames.device, rf.read_attachment()) else {
            return Ok(None);
        };
        let Some(sample) = from.sample(device, sel.linear, c.textures.utiled) else {
            return Ok(None);
        };
        let dst_size = sel.dst.size;
        (sel, sample, dst_size)
    };
    if !vertex::handoff::storage_ready(c)? {
        return Ok(None);
    }
    let program = deferred_blit_program()?;
    let full = selection.region.area == [0, 0, dst_size[0] as i32, dst_size[1] as i32];
    vertex::enqueue_blit_quad(
        c,
        program,
        src_sample,
        selection.region.area,
        selection.region.uv,
        full,
    )?;
    Ok(Some(COLOR))
}

/// # Safety
/// See Side::select. Both optional structures and every handle they contain
/// must remain live until the core has retired the last submitted job.
pub(super) unsafe extern "C" fn invoke(
    r: Request,
    read: *const Target,
    draw: *const Target,
    written: *mut u32,
) -> u32 {
    if !written.is_null() {
        // SAFETY: the optional output is one writable GLbitfield.
        unsafe {
            written.write_unaligned(0);
        }
    }
    let run = |c: &mut Binding| -> Result<u32> {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        r.validate()?;
        if r.mask == 0 {
            return Ok(0);
        }
        if vertex::lost(c) {
            return Err(LOST);
        }
        if c.inputs.copy_target.is_some() {
            vertex::flush_copy_target(c, false)?;
        }
        // SAFETY: the vendor pins the window through return.
        if let Some(mask) = unsafe { try_defer_color_blit(c, r, draw) }? {
            return Ok(mask);
        }
        if c.frames.draw == 0
            && c.frames.read != 0
            && (vertex::has_work(c) || vertex::handoff::pending(c))
        {
            // Only the vendor can flush the pass of a window. It comes back.
            return Err(g31_abi::FRAME_DECLINED as u32);
        }
        vertex::handoff::prior(c)?;
        vertex::handoff::join(c)?;
        if vertex::has_work(c) {
            // Bad or empty blits must not consume queued draws. Recheck
            // once more after the flush because attachments can be shared.
            {
                // SAFETY: the vendor pins both surface tokens through return.
                let src = unsafe { Side::select(&c.frames, READ, read) }?;
                let dst = unsafe { Side::select(&c.frames, DRAW, draw) }?;
                if select(c, r, &src, &dst)?.is_none() {
                    return Ok(0);
                }
            }
            if c.frames.draw == 0 {
                return Err(INVALID_OPERATION);
            }
            let (device, out) = c.frames.resolve(vertex::written_slots(c))?;
            match vertex::flush_bound(c, &device, &out.colors, out.depth.as_ref(), false) {
                0 => (),
                -1 => return Err(LOST),
                g31_abi::NO_MEMORY => return Err(OUT_OF_MEMORY),
                _ => return Err(INVALID_OPERATION),
            }
        }
        // SAFETY: the caller pins both surface buffers synchronously.
        let src = unsafe { Side::select(&c.frames, READ, read) }?;
        let dst = unsafe { Side::select(&c.frames, DRAW, draw) }?;
        if let Some((d, s)) = c.frames.default_zs_clear {
            if let Side::Default { depth: Some(z), .. } = &src {
                z.initialized.set_uniform_clear(d, s);
            }
            if let Side::Default { depth: Some(z), .. } = &dst {
                z.initialized.set_uniform_clear(d, s);
            }
        }
        perform(c, r, src, dst)
    };
    current(|c| {
        let code = match run(c) {
            Ok(mask) => {
                if (mask & S) != 0 {
                    c.frames.set_stencil_dirty(true);
                }
                if c.frames.default_bound() && (mask & (Z | S)) != 0 {
                    c.frames.default_zs_clear = None;
                }
                if !written.is_null() {
                    // SAFETY: publish only aspects whose final fences succeeded.
                    unsafe {
                        written.write_unaligned(mask);
                    }
                }
                0
            }
            Err(e) => e,
        };
        if code == LOST {
            vertex::lose(c);
        }
        Ok(Some(code))
    })
    .unwrap_or(INVALID_OPERATION)
}
pub(super) extern "C" fn command(
    x: i32,
    y: i32,
    r: i32,
    t: i32,
    dx: i32,
    dy: i32,
    dr: i32,
    dt: i32,
    mask: u32,
    filter: u32,
) {
    let request = Request {
        src: [x, y, r, t],
        dst: [dx, dy, dr, dt],
        mask,
        filter,
    };
    // SAFETY: the direct table entry has no implicit native surface.
    let result = unsafe { invoke(request, null(), null(), std::ptr::null_mut()) };
    if result != 0 {
        super::super::dispatch::record_error(result);
    }
}

enum CopyImageObj {
    Tex(Slot, i32),
    Rbo(Arc<Mutex<Renderbuffer>>),
}

fn copy_image_info(
    c: &Binding,
    name: u32,
    target: u32,
    level: i32,
) -> Result<(CopyImageObj, [u32; 2], u32, u32)> {
    if level < 0 {
        return Err(INVALID_VALUE);
    }
    match target {
        TEXTURE_2D => {
            let slot = lock(&c.objects)
                .textures
                .lookup(name)
                .map_err(|_| INVALID_VALUE)?;
            let (size, fmt) = texture::info(&slot, level).ok_or(INVALID_VALUE)?;
            let norm = match fmt {
                0x1908 => RGBA8,
                0x1907 => RGB8,
                other => other,
            };
            Ok((CopyImageObj::Tex(slot, level), size, norm, 0))
        }
        RBO => {
            if level != 0 {
                return Err(INVALID_VALUE);
            }
            let rbo = lock(&c.objects)
                .renderbuffers
                .0
                .map
                .get(&name)
                .and_then(Option::as_ref)
                .cloned()
                .ok_or(INVALID_VALUE)?;
            let guard = lock(&rbo);
            if guard.size.contains(&0) {
                return Err(INVALID_VALUE);
            }
            let (size, fmt, samples) = (guard.size, guard.image_format(), guard.samples);
            drop(guard);
            Ok((CopyImageObj::Rbo(rbo), size, fmt, samples))
        }
        _ => Err(INVALID_ENUM),
    }
}

/// Fast coalescing GPU quad path for 2D RGBA8 texture-to-texture copies
/// (shared by `glCopyImageSubData` and `glCopyTexSubImage2D`).
#[allow(clippy::too_many_arguments)]
pub(super) fn try_enqueue_tex_copy(
    c: &mut Binding,
    src_slot: &Slot,
    sl: i32,
    dst_slot: &Slot,
    dl: i32,
    dst_size: [u32; 2],
    region: Region,
) -> Result<bool> {
    if !texture::local_target(dst_slot, dl) {
        return Ok(false);
    }
    try_enqueue_tex_copy_pre(
        c,
        src_slot,
        sl,
        dst_slot.clone(),
        dl,
        dst_size,
        region,
        None,
        None,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn try_enqueue_tex_copy_pre(
    c: &mut Binding,
    src_slot: &Slot,
    sl: i32,
    dst_slot: Slot,
    dl: i32,
    dst_size: [u32; 2],
    region: Region,
    pre_sample: Option<texture::Sample>,
    pre_dst_has_gpu: Option<bool>,
    src_is_read_fbo: bool,
) -> Result<bool> {
    if cfg!(any(test, debug_assertions))
        || c.fbo_handoff == vertex::handoff::Mode::Off
        || !vertex::can_defer_blit(c)
        || (Arc::ptr_eq(src_slot, &dst_slot) && sl == dl)
    {
        return Ok(false);
    }
    if c.frames.device.is_none() {
        return Ok(false);
    }
    // Draws that stand behind the open copy may belong before this one.
    if c.inputs.has_aside() {
        vertex::flush_copy_target(c, true)?;
    }
    let same_copy_target = is_copy_target(c, &dst_slot, dl);
    // When `src_is_read_fbo` and `read == draw`, `src_slot` is attached to the
    // draw FBO, so `bound_as_draw0` (which requires `!f.colors.contains(src)`)
    // is guaranteed false without a HashMap lookup or `f.samples()` scan.
    let bound_as_draw0 = !same_copy_target
        && c.inputs.copy_target.is_none()
        && c.frames.draw != 0
        && !(src_is_read_fbo && c.frames.draw == c.frames.read)
        && c.frames.frame(DRAW).ok().is_some_and(|f| {
            f.samples() == 0
                && matches!(
                    f.draw_attachment(0),
                    Some(Attachment::Texture(dt, dlev))
                        if Arc::ptr_eq(dt, &dst_slot) && *dlev == dl
                )
                && !f.colors.iter().any(|a| {
                    matches!(
                        a,
                        Some(Attachment::Texture(t, l))
                            if Arc::ptr_eq(t, src_slot) && *l == sl
                    )
                })
        });
    let mut can_enqueue = same_copy_target || bound_as_draw0;
    let mut set_copy_target = false;
    if !can_enqueue {
        if c.inputs.copy_target.is_some() {
            vertex::flush_copy_target(c, true)?;
            can_enqueue = true;
            set_copy_target = true;
        } else if !vertex::has_work(c) {
            can_enqueue = true;
            set_copy_target = true;
        } else if c.frames.draw != 0 {
            match handoff::flush_draw_async(c)? {
                0 => {
                    can_enqueue = true;
                    set_copy_target = true;
                }
                -1 => return Err(LOST),
                g31_abi::NO_MEMORY => return Err(OUT_OF_MEMORY),
                g31_abi::FRAME_DECLINED => {
                    flush_current(c)?;
                    can_enqueue = true;
                    set_copy_target = true;
                }
                _ => return Err(INVALID_OPERATION),
            }
        }
    }
    if can_enqueue {
        let src_sample = match pre_sample {
            Some(s) => Some(s),
            None => texture::blit_sample(src_slot, sl, false, c.textures.utiled),
        };
        if let Some(sample) = src_sample
            && vertex::handoff::storage_ready(c)?
        {
            // Promote CPU-owned destination texture to a persistent GPU render
            // target BO once so repeated copies reuse the same BO with zero
            // per-copy BO allocation/destruction.
            let dst_has_gpu =
                pre_dst_has_gpu.unwrap_or_else(|| texture::has_gpu_storage(&dst_slot));
            if !dst_has_gpu {
                let device = c.frames.device.as_ref().ok_or(INVALID_OPERATION)?;
                let _ = texture::render_target(&dst_slot, dl, device)?;
            }
            let program = deferred_blit_program()?;
            if set_copy_target {
                c.inputs.copy_target = Some((dst_slot, dl));
            }
            let full = region.area == [0, 0, dst_size[0] as i32, dst_size[1] as i32];
            vertex::enqueue_blit_quad(c, program, sample, region.area, region.uv, full)?;
            return Ok(true);
        }
    }
    Ok(false)
}

pub(in crate::gl) fn is_copy_target(c: &Binding, slot: &Slot, level: i32) -> bool {
    let target = c.inputs.copy_target.as_ref();
    target.is_some_and(|(t, i)| Arc::ptr_eq(t, slot) && *i == level)
}

/// Whether draws into `level` can be recorded now, behind every pass that
/// uses its image `id`. Submits what is recorded already if that depends on
/// the present contents.
pub(in crate::gl) fn prepare_patch(
    c: &mut Binding,
    slot: &Slot,
    level: i32,
    id: u64,
) -> Result<bool> {
    if c.fbo_handoff == vertex::handoff::Mode::Off
        || c.frames.device.is_none()
        || !vertex::can_defer_blit(c)
    {
        return Ok(false);
    }
    // A long list of patches has to start on its way as well.
    if !is_copy_target(c, slot, level) || c.inputs.pending_draws() >= 256 {
        vertex::flush_copy_target(c, true)?;
    }
    let depends = |c: &Binding| -> Result<bool> {
        Ok(vertex::handoff::is_recorded(c, id) || super::draws_to(c, slot, Some(level))?)
    };
    if c.inputs.copy_target.is_none() && vertex::has_work(c) && depends(c)? {
        if c.frames.draw == 0 {
            // The pass of a window belongs to the vendor.
            return Ok(false);
        }
        match handoff::flush_draw_async(c)? {
            0 => (),
            -1 => return Err(LOST),
            g31_abi::NO_MEMORY => return Err(OUT_OF_MEMORY),
            _ => return Ok(false),
        }
    }
    vertex::handoff::storage_ready(c)
}

/// Draw `sample` over a part of `level`, after `prepare_patch`.
pub(in crate::gl) fn record_patch(
    c: &mut Binding,
    slot: &Slot,
    level: i32,
    sample: texture::Sample,
    at: [u32; 2],
    size: [u32; 2],
) -> Result<()> {
    let program = deferred_blit_program()?;
    if c.inputs.copy_target.is_none() {
        vertex::begin_copy_target(c, slot.clone(), level);
    }
    let area = [at[0], at[1], size[0], size[1]].map(|v| v as i32);
    let whole = [[0., 0.], [1., 0.], [0., 1.], [1., 1.]];
    let full = texture::info(slot, level).is_some_and(|(all, _)| all == size);
    let result = vertex::enqueue_blit_quad(c, program, sample, area, whole, full);
    // The pass of the framebuffer must not stay behind a copy without draws.
    if result.is_err() && c.inputs.pending_draws() == 0 {
        vertex::flush_copy_target(c, true)?;
    }
    result
}

/// glCopyImageSubData accepts two color formats when they are the same or
/// belong to one view class. It moves bits, so a copy between two of them has
/// to reinterpret its source, unless both have eight bits for each channel.
fn reinterprets(src: u32, dst: u32) -> Result<bool> {
    // A view class holds the formats of one texel size. The packed 16-bit
    // formats and the compressed ones belong to none of these.
    let class = |format| match format {
        R8 => Some(1),
        RG8 => Some(2),
        RGB8 | texture::SRGB8 => Some(3),
        RGBA8 | SRGB8_ALPHA8 => Some(4),
        _ => texture::client_bytes(format),
    };
    if src != dst && (class(src).is_none() || class(src) != class(dst)) {
        return Err(INVALID_OPERATION);
    }
    let bytes = |format| matches!(format, RGB8 | texture::SRGB8 | RGBA8 | SRGB8_ALPHA8);
    Ok(src != dst && !(bytes(src) && bytes(dst)))
}

#[allow(clippy::too_many_arguments)]
fn copy_image_inner(
    c: &mut Binding,
    src_name: u32,
    src_target: u32,
    src_level: i32,
    src_x: i32,
    src_y: i32,
    src_z: i32,
    dst_name: u32,
    dst_target: u32,
    dst_level: i32,
    dst_x: i32,
    dst_y: i32,
    dst_z: i32,
    width: i32,
    height: i32,
    depth: i32,
) -> Result<()> {
    if c.legacy.in_begin() {
        return Err(INVALID_OPERATION);
    }
    if width < 0
        || height < 0
        || depth < 0
        || src_x < 0
        || src_y < 0
        || src_z < 0
        || dst_x < 0
        || dst_y < 0
        || dst_z < 0
    {
        return Err(INVALID_VALUE);
    }
    let (src_obj, src_size, src_fmt, src_samples) =
        copy_image_info(c, src_name, src_target, src_level)?;
    let (dst_obj, dst_size, dst_fmt, dst_samples) =
        copy_image_info(c, dst_name, dst_target, dst_level)?;
    if src_samples != dst_samples {
        return Err(INVALID_OPERATION);
    }
    let src_depth = matches!(
        src_fmt,
        D24S8 | DEPTH16 | DEPTH24 | DEPTH32F | D32FS8 | STENCIL8
    );
    let dst_depth = matches!(
        dst_fmt,
        D24S8 | DEPTH16 | DEPTH24 | DEPTH32F | D32FS8 | STENCIL8
    );
    if src_depth != dst_depth {
        return Err(INVALID_OPERATION);
    }
    let reinterpret = !src_depth && reinterprets(src_fmt, dst_fmt)?;
    let in_bounds = |x: i32, y: i32, z: i32, w: i32, h: i32, d: i32, size: [u32; 2]| {
        z == 0
            && (d == 0 || d == 1)
            && (x as u64) + (w as u64) <= u64::from(size[0])
            && (y as u64) + (h as u64) <= u64::from(size[1])
    };
    if !in_bounds(src_x, src_y, src_z, width, height, depth, src_size)
        || !in_bounds(dst_x, dst_y, dst_z, width, height, depth, dst_size)
    {
        return Err(INVALID_VALUE);
    }
    if width == 0 || height == 0 || depth == 0 {
        return Ok(());
    }
    if vertex::lost(c) {
        return Err(LOST);
    }
    let req = Request {
        src: [src_x, src_y, src_x + width, src_y + height],
        dst: [dst_x, dst_y, dst_x + width, dst_y + height],
        mask: COLOR,
        filter: 0x2600,
    };
    let Some(region) = Region::clip(req, src_size, dst_size, false, false, None) else {
        return Ok(());
    };

    // Fast coalescing GPU quad path for 2D RGBA/RGBA8 texture-to-texture copies.
    if !src_depth
        && matches!(src_fmt, 0x1908 | RGBA8)
        && matches!(dst_fmt, 0x1908 | RGBA8)
        && let (CopyImageObj::Tex(src_slot, sl), CopyImageObj::Tex(dst_slot, dl)) =
            (&src_obj, &dst_obj)
        && try_enqueue_tex_copy(c, src_slot, *sl, dst_slot, *dl, dst_size, region)?
    {
        return Ok(());
    }

    // General synchronous fallback (RBOs, self-copies, non-RGBA8, depth, debug/test builds).
    if c.inputs.copy_target.is_some() {
        vertex::flush_copy_target(c, false)?;
    }
    vertex::handoff::prior(c)?;
    vertex::handoff::join(c)?;
    if vertex::has_work(c) && c.frames.draw != 0 {
        flush_current(c)?;
    }
    if c.frames.device.is_none()
        && !src_depth
        && let (CopyImageObj::Tex(s, sl), CopyImageObj::Tex(d, dl)) = (&src_obj, &dst_obj)
        && texture::cpu_copy_subrect(
            s,
            *sl,
            [src_x as u32, src_y as u32],
            d,
            *dl,
            [dst_x as u32, dst_y as u32],
            [width as u32, height as u32],
        )?
    {
        return Ok(());
    }
    let d = c.frames.device.as_ref().ok_or(INVALID_OPERATION)?;
    if d.is_lost() {
        return Err(LOST);
    }
    let pooled = super::pooled_device(c);
    let d = pooled.as_ref().unwrap_or(d);
    let src_plane = match &src_obj {
        CopyImageObj::Tex(slot, level) => {
            if src_depth {
                texture::depth_target(slot, *level, d)?
            } else {
                texture::blit_source(slot, *level, d)?
            }
        }
        CopyImageObj::Rbo(rbo) => {
            let att = Attachment::Buffer(rbo.clone());
            if src_depth {
                att.resolve_depth(d)?
            } else {
                att.resolve(d)?
            }
        }
    };
    let dst_plane = match &dst_obj {
        CopyImageObj::Tex(slot, level) => {
            if dst_depth {
                texture::depth_target(slot, *level, d)?
            } else {
                texture::render_target(slot, *level, d)?
            }
        }
        CopyImageObj::Rbo(rbo) => {
            let att = Attachment::Buffer(rbo.clone());
            if dst_depth {
                att.resolve_depth(d)?
            } else {
                att.resolve(d)?
            }
        }
    };
    let keep = match (src_depth, reinterpret) {
        (true, _) => Keep::Depth,
        (_, true) => Keep::Bits,
        _ => Keep::Values,
    };
    let copy = Copy::new(src_plane, vec![dst_plane], region, keep, 15, false)?;
    if src_depth {
        transfer::execute(d, None, Some(copy))
    } else {
        transfer::execute(d, Some(copy), None)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) extern "C" fn copy_image(
    src_name: u32,
    src_target: u32,
    src_level: i32,
    src_x: i32,
    src_y: i32,
    src_z: i32,
    dst_name: u32,
    dst_target: u32,
    dst_level: i32,
    dst_x: i32,
    dst_y: i32,
    dst_z: i32,
    width: i32,
    height: i32,
    depth: i32,
) {
    current(|c| {
        let res = copy_image_inner(
            c, src_name, src_target, src_level, src_x, src_y, src_z, dst_name, dst_target,
            dst_level, dst_x, dst_y, dst_z, width, height, depth,
        );
        if res == Err(LOST) {
            vertex::lose(c);
        }
        res
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    const FULL: [i32; 4] = [0, 0, 16, 16];
    #[test]
    fn image_copies_accept_the_formats_of_one_view_class() {
        for (a, b, expected) in [
            (RGBA8, RGBA8, Ok(false)),
            (RGBA8, SRGB8_ALPHA8, Ok(false)),
            (RGBA8, texture::R32UI, Ok(true)),
            (RGBA8, texture::RGB10_A2, Ok(true)),
            (RGBA8, texture::RG16F, Ok(true)),
            (texture::RG16F, texture::RG16F, Ok(false)),
            (texture::R32UI, texture::R32UI, Ok(false)),
            (texture::R32UI, texture::R32I, Ok(true)),
            (texture::RGBA16F, 0x823c, Ok(true)), // RG32UI
            (RGB8, texture::SRGB8, Ok(false)),
            (RGB8, 0x8d7d, Ok(true)), // RGB8UI
            (RGBA8, 0x8d7d, Err(INVALID_OPERATION)),
            (RGB565, RGB565, Ok(false)),
            (RGB8, RGBA8, Err(INVALID_OPERATION)),
            (RGB565, RG8, Err(INVALID_OPERATION)),
            (RGB565, RGBA4, Err(INVALID_OPERATION)),
            (R8, RG8, Err(INVALID_OPERATION)),
        ] {
            assert_eq!(reinterprets(a, b), expected, "{a:#x} -> {b:#x}");
            assert_eq!(reinterprets(b, a), expected, "{b:#x} -> {a:#x}");
        }
    }
    fn operation() -> Request {
        Request {
            src: FULL,
            dst: FULL,
            mask: COLOR | Z | S,
            filter: 0x2600,
        }
    }
    fn image(samples: u32) -> Info {
        Info {
            size: [16, 16],
            samples,
            color: RGBA8,
            depth: D24S8,
            stencil: true,
            top_down: false,
        }
    }
    #[test]
    fn only_a_complete_unscaled_single_color_resolve_can_start_a_draw_pass() {
        let request = Request {
            mask: COLOR,
            ..operation()
        };
        let mut selection = Selection {
            src: image(4),
            dst: image(0),
            slots: 1,
            zs: 0,
            formats: [RGBA8; 8],
            linear: false,
            region: Region::clip(request, [16; 2], [16; 2], false, false, None).unwrap(),
        };
        assert!(full_resolve(request, &selection));
        for r in [
            operation(),
            Request {
                src: [0, 16, 16, 0],
                ..request
            },
            Request {
                dst: [0, 0, 8, 8],
                ..request
            },
            Request {
                filter: 0x2601,
                ..request
            },
        ] {
            assert!(!full_resolve(r, &selection));
        }
        selection.slots = 3;
        assert!(!full_resolve(request, &selection));
        selection.slots = 1;
        selection.dst.samples = 4;
        assert!(!full_resolve(request, &selection));
        selection.dst.samples = 0;
        selection.src.samples = 0;
        assert!(!full_resolve(request, &selection));
        selection.src.samples = 4;
        selection.region.area = [0, 0, 16, 15];
        assert!(!full_resolve(request, &selection));
        selection.region.area = FULL;
        selection.region.uv[3][0] = 0.75;
        assert!(!full_resolve(request, &selection));
    }

    #[test]
    fn es_and_desktop_resolve_constraints_are_distinct() {
        let request = operation();
        for client in [Client::Es, Client::Desktop] {
            assert_eq!(
                validate(client, request, image(4), image(0)),
                Ok((true, 15))
            );
            let too_small = Request {
                dst: [0, 0, 8, 8],
                ..request
            };
            assert_eq!(
                validate(client, too_small, image(4), image(0)),
                Err(INVALID_OPERATION)
            );
            assert!(validate(client, too_small, image(0), image(0)).is_ok());
        }
        for (src, dst) in [(4, 4), (0, 4)] {
            assert!(validate(Client::Desktop, request, image(src), image(dst)).is_ok());
            assert_eq!(
                validate(Client::Es, request, image(src), image(dst)),
                Err(INVALID_OPERATION)
            );
        }
        for target in [[0, 16, 16, 0], [-1, 0, 15, 16]] {
            let moved = Request {
                dst: target,
                ..request
            };
            assert!(validate(Client::Desktop, moved, image(4), image(0)).is_ok());
            assert_eq!(
                validate(Client::Es, moved, image(4), image(0)),
                Err(INVALID_OPERATION)
            );
        }
        let rgb = Info {
            color: 0x8051,
            ..image(0)
        };
        assert_eq!(
            validate(Client::Es, request, image(4), rgb),
            Err(INVALID_OPERATION)
        );
        assert!(validate(Client::Es, request, image(0), rgb).is_ok());
        let huge = Request {
            src: [i32::MIN, 0, i32::MAX, 2],
            dst: [i32::MAX, 0, i32::MIN, 2],
            ..request
        };
        assert!(validate(Client::Desktop, huge, image(4), image(0)).is_ok());
    }
    #[test]
    fn xrgb_and_rgba_blits_recheck_each_selected_alpha_layout() {
        let request = Request {
            mask: COLOR,
            ..operation()
        };
        let rgba = image(0);
        for top_down in [false, true] {
            let rgb = Info {
                color: RGB8,
                top_down,
                ..rgba
            };
            for client in [Client::Desktop, Client::Es] {
                // Conversion between a single-sample RGB window or imported
                // image and an RGBA attachment is valid in both directions.
                assert_eq!(validate(client, request, rgb, rgba), Ok((true, 0)));
                assert_eq!(validate(client, request, rgba, rgb), Ok((true, 0)));
            }
            let region = Region::clip(request, rgb.size, rgba.size, top_down, false, None).unwrap();
            assert_eq!(region.uv[0][1], if top_down { 1. } else { 0. });
            assert_eq!(region.uv[3][1], if top_down { 0. } else { 1. });
            for code in [b"XR24", b"XB24"].map(|c| u32::from_le_bytes(*c)) {
                rgb.check_color(code).unwrap();
                assert_eq!(rgba.check_color(code), Err(INVALID_FRAMEBUFFER));
            }
            for code in [b"AR24", b"AB24"].map(|c| u32::from_le_bytes(*c)) {
                rgba.check_color(code).unwrap();
                assert_eq!(rgb.check_color(code), Err(INVALID_FRAMEBUFFER));
            }
        }
    }
    #[test]
    fn a_blit_accepts_the_planes_of_every_color_format() {
        let formats = [
            0x1908,
            texture::RGB,
            RGBA8,
            RGB8,
            R8,
            RG8,
            RGB565,
            RGBA4,
            RGB5_A1,
            SRGB8_ALPHA8,
            texture::RG16F,
            texture::RGBA16F,
        ];
        for format in formats {
            let info = Info {
                color: sized(format),
                ..image(0)
            };
            info.check_color(fourcc_for_gl(format)).unwrap();
            for other in formats {
                // These three keep eight bits for each of their channels.
                let plain = |f| matches!(sized(f), RGBA8 | RGBA4 | RGB5_A1);
                let same = sized(other) == sized(format) || plain(other) && plain(format);
                assert_eq!(
                    info.check_color(fourcc_for_gl(other)).is_ok(),
                    same,
                    "{format:#x} stored as {other:#x}"
                );
            }
        }
        // An uploaded texture can also keep its four bits per channel.
        let packed = Info {
            color: RGBA4,
            ..image(0)
        };
        packed.check_color(super::super::RGBA4_FOURCC).unwrap();
        assert!(image(0).check_color(super::super::RGBA4_FOURCC).is_err());
    }
    #[test]
    fn packed_depth_and_stencil_have_independent_write_masks() {
        let request = operation();
        let evaluate = |mask, src, dst| validate(Client::Es, Request { mask, ..request }, src, dst);
        let full = image(0);
        assert_eq!(evaluate(Z, full, full), Ok((false, 7)));
        assert_eq!(evaluate(S, full, full), Ok((false, 8)));
        assert_eq!(evaluate(S | COLOR, full, full), Ok((true, 8)));
        let depth = Info {
            depth: DEPTH24,
            stencil: false,
            ..full
        };
        assert_eq!(evaluate(Z, full, depth), Err(INVALID_OPERATION));
        assert_eq!(evaluate(S, full, depth), Ok((false, 0)));
        for absent in [
            Info {
                depth: 0,
                stencil: false,
                ..full
            },
            Info {
                depth: 0,
                stencil: true,
                ..full
            },
        ] {
            assert_eq!(evaluate(Z, absent, full), Ok((false, 0)));
        }
    }
    #[test]
    fn selected_read_attachment_broadcasts_to_sparse_draw_locations_and_zs_once() {
        // SAFETY: the resident context has no associated render device.
        // The generated arrays are pinned through all entry point calls.
        unsafe {
            let api = &*crate::gl::table();
            let token = (api.create)(0x30a2, std::ptr::null_mut());
            assert!(!token.is_null() && (api.bind)(token));
            let mut rb = [0; 5];
            let mut fb = [0; 2];
            generate::<false>(5, rb.as_mut_ptr());
            generate::<true>(2, fb.as_mut_ptr());
            for (name, frame, point) in [
                (rb[0], fb[0], COLOR0 + 3),
                (rb[1], fb[1], COLOR0 + 2),
                (rb[2], fb[1], COLOR0 + 7),
                (rb[3], fb[0], DEPTH_STENCIL),
                (rb[4], fb[1], DEPTH_STENCIL),
            ] {
                bind(FBO, frame);
                bind_renderbuffer(RBO, name);
                let format = if point == DEPTH_STENCIL { D24S8 } else { RGBA8 };
                renderbuffer_ms(RBO, 0, format, 16, 16);
                attach_buffer(FBO, point, RBO, name);
                routing::draw(0);
                routing::read(0);
                assert_eq!(check(FBO), COMPLETE);
            }
            bind(READ, fb[0]);
            routing::read(COLOR0 + 3);
            routing::draw_many(3, [COLOR0 + 7, 0, COLOR0 + 2].as_ptr());
            let selection = || {
                current(|c| {
                    let read = c.frames.frame(READ)?;
                    let draw = c.frames.frame(DRAW)?;
                    let name = |a: Option<&Attachment>| match a {
                        Some(Attachment::Buffer(b)) => Some(lock(b).name),
                        _ => None,
                    };
                    assert_eq!(name(draw.draw_attachment(0)), Some(rb[2]));
                    assert_eq!(name(draw.draw_attachment(2)), Some(rb[1]));
                    assert_eq!(
                        name(read.read_attachment()),
                        c.frames.read_color().then_some(rb[0])
                    );
                    select(c, operation(), &Side::Object(read), &Side::Object(draw))
                })
                .unwrap()
            };
            let both = selection();
            assert_eq!((both.slots, both.zs), (0b101, 15));
            assert_eq!(both.formats, [RGBA8, 0, RGBA8, 0, 0, 0, 0, 0]);
            routing::read(0);
            let zs = selection();
            assert_eq!((zs.slots, zs.zs), (0, 15));
            assert_eq!(zs.formats, [0; 8]);
            // Remove all colors: use the depth/stencil attachment's
            // dimensions, without looking up or resolving color zero.
            routing::draw(0);
            attach_buffer(READ, COLOR0 + 3, RBO, 0);
            for point in [COLOR0 + 2, COLOR0 + 7] {
                attach_buffer(DRAW, point, RBO, 0);
            }
            assert_eq!(check(DRAW), COMPLETE);
            assert_eq!(check(READ), COMPLETE);
            let ds = current(|c| {
                select(
                    c,
                    operation(),
                    &Side::Object(c.frames.frame(READ)?),
                    &Side::Object(c.frames.frame(DRAW)?),
                )
            })
            .unwrap();
            assert_eq!((ds.slots, ds.zs, ds.region.area), (0, 15, [0, 0, 16, 16]));
            assert!((api.unbind)(token));
            (api.destroy)(token);
        }
    }
    #[test]
    fn es_rejects_alias_in_last_draw_slot_before_flushing_an_earlier_one() {
        // SAFETY: both framebuffers and their renderbuffers remain live
        // through the calls. GL_NONE slots have no corresponding image.
        unsafe {
            let api = &*crate::gl::table();
            let token = (api.create)(0x30a0, std::ptr::null_mut());
            assert!(!token.is_null() && (api.bind)(token));
            let mut rb = [0; 2];
            let mut fb = [0; 2];
            generate::<false>(2, rb.as_mut_ptr());
            generate::<true>(2, fb.as_mut_ptr());
            for i in 0..2 {
                bind(FBO, fb[i]);
                bind_renderbuffer(RBO, rb[i]);
                renderbuffer_ms(RBO, 0, RGBA8, 16, 16);
                attach_buffer(FBO, COLOR0, RBO, rb[i]);
            }
            bind(READ, fb[0]);
            attach_buffer(DRAW, COLOR0 + 7, RBO, rb[0]);
            routing::draw_many(8, [COLOR0, 0, 0, 0, 0, 0, 0, COLOR0 + 7].as_ptr());
            let validation = || {
                current(|c| {
                    let read = Side::Object(c.frames.frame(READ)?);
                    let draw = Side::Object(c.frames.frame(DRAW)?);
                    Ok(Some(
                        select(c, operation(), &read, &draw).map(|s| s.unwrap().slots),
                    ))
                })
                .unwrap()
            };
            assert_eq!(validation(), Err(INVALID_OPERATION));
            assert_eq!((api.clear_mask)(COLOR, 0x1234_5678), 0);
            let mut written = u32::MAX;
            assert_eq!(
                invoke(operation(), null(), null(), &mut written),
                INVALID_OPERATION
            );
            assert_eq!(written, 0);
            assert!((api.pending)());
            routing::draw_many(1, &COLOR0);
            assert_eq!(validation(), Ok(1));
            assert!((api.unbind)(token));
            (api.destroy)(token);
        }
    }
    #[test]
    fn invalid_or_empty_operations_preserve_pending_bindings_and_the_output_mask() {
        // SAFETY: this private context owns its handles and output words
        // through unbind. No physical device is associated.
        unsafe {
            let api = &*crate::gl::table();
            let token = (api.create)(0x30a0, std::ptr::null_mut());
            assert!(!token.is_null() && (api.bind)(token));
            let mut rbo = [0; 2];
            let mut fbo = [0; 2];
            generate::<false>(2, rbo.as_mut_ptr());
            generate::<true>(2, fbo.as_mut_ptr());
            for i in 0..2 {
                bind_renderbuffer(RBO, rbo[i]);
                renderbuffer_ms(RBO, if i == 0 { 4 } else { 0 }, RGBA8, 16, 16);
                bind(FBO, fbo[i]);
                attach_buffer(FBO, COLOR0, RBO, rbo[i]);
                assert_eq!(check(FBO), COMPLETE);
            }
            bind(READ, fbo[0]);
            let req = operation();
            let call = |q| {
                let mut written = u32::MAX;
                let status = invoke(q, null(), null(), &mut written);
                assert_eq!(written, 0);
                status
            };
            assert_eq!(call(Request { mask: 0, ..req }), 0);
            assert_eq!(call(Request { mask: 1, ..req }), INVALID_VALUE);
            assert_eq!(
                call(Request {
                    filter: 0x2601,
                    ..req
                }),
                INVALID_OPERATION
            );
            assert_eq!(call(Request { filter: 0, ..req }), INVALID_ENUM);
            assert_eq!(call(Request { mask: Z | S, ..req }), 0);
            assert_eq!(
                call(Request {
                    src: [20, 0, 36, 16],
                    dst: [20, 0, 36, 16],
                    ..req
                }),
                0
            );
            assert_eq!(call(req), INVALID_OPERATION);
            let none = 0;
            routing::draw_many(1, &none);
            assert_eq!(call(req), 0);
            routing::draw_many(1, &COLOR0);
            bind(READ, fbo[1]);
            assert_eq!(call(req), INVALID_OPERATION);
            attach_buffer(DRAW, COLOR0, RBO, 0);
            assert_eq!(call(req), INVALID_FRAMEBUFFER);
            assert!((api.unbind)(token));
            (api.destroy)(token);
        }
    }

    #[test]
    fn copy_image_sub_data_copies_owned_rgba8_subrects_and_validates_bounds() {
        let api = unsafe { &*crate::gl::dispatch::table() };
        unsafe {
            let token = (api.create)(0x30a0, std::ptr::null_mut());
            assert!(!token.is_null() && (api.bind)(token));
            let err = std::mem::transmute::<*const c_void, extern "C" fn() -> u32>((api.get_proc)(
                c"glGetError".as_ptr(),
            ));
            for sym in [
                c"glCopyImageSubData",
                c"glCopyImageSubDataEXT",
                c"glCopyImageSubDataOES",
                c"glFramebufferFetchBarrierEXT",
            ] {
                assert!(!(api.get_proc)(sym.as_ptr()).is_null(), "missing {sym:?}");
            }
            let gen_tex =
                std::mem::transmute::<*const c_void, unsafe extern "C" fn(i32, *mut u32)>((api
                    .get_proc)(
                    c"glGenTextures".as_ptr(),
                ));
            let bind_tex = std::mem::transmute::<*const c_void, extern "C" fn(u32, u32)>((api
                .get_proc)(
                c"glBindTexture".as_ptr(),
            ));
            let tex_img = std::mem::transmute::<
                *const c_void,
                unsafe extern "C" fn(u32, i32, i32, i32, i32, i32, u32, u32, *const c_void),
            >((api.get_proc)(c"glTexImage2D".as_ptr()));
            let mut tex = [0u32; 2];
            gen_tex(2, tex.as_mut_ptr());
            let mut src_px = [0u8; 4 * 4 * 4];
            for y in 0..4usize {
                for x in 0..4usize {
                    let i = (y * 4 + x) * 4;
                    src_px[i..i + 4].copy_from_slice(&[x as u8 * 50, y as u8 * 60, 99, 255]);
                }
            }
            let dst_px = [10u8; 4 * 4 * 4];
            bind_tex(TEXTURE_2D, tex[0]);
            tex_img(
                TEXTURE_2D,
                0,
                RGBA8 as i32,
                4,
                4,
                0,
                0x1908,
                0x1401,
                src_px.as_ptr().cast(),
            );
            bind_tex(TEXTURE_2D, tex[1]);
            tex_img(
                TEXTURE_2D,
                0,
                RGBA8 as i32,
                4,
                4,
                0,
                0x1908,
                0x1401,
                dst_px.as_ptr().cast(),
            );
            assert_eq!(err(), 0);
            // Out-of-bounds rejected with INVALID_VALUE.
            copy_image(
                tex[0], TEXTURE_2D, 0, 3, 0, 0, tex[1], TEXTURE_2D, 0, 0, 0, 0, 2, 2, 1,
            );
            assert_eq!(err(), INVALID_VALUE);
            // Valid 2x2 subrect copy (1,1) -> (2,2).
            copy_image(
                tex[0], TEXTURE_2D, 0, 1, 1, 0, tex[1], TEXTURE_2D, 0, 2, 2, 0, 2, 2, 1,
            );
            assert_eq!(err(), 0);
            assert!((api.unbind)(token));
            (api.destroy)(token);
        }
    }
}
