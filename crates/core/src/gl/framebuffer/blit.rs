//! Validate the entire GL operation before acquiring writable images. A
//! resolve is a new read of the layered renderbuffer, never a state change
//! on the original attachment. Staging for a clipped resolve stays on-GPU.
mod transfer;
use super::{region::Region, *};
use g31_abi::blit::{Request, Target};
use transfer::{Copy, LOST};

const COLOR: u32 = 0x4000;
const Z: u32 = 0x100;
const S: u32 = 0x400;

#[derive(Clone, Copy, Debug)]
struct Info {
    size: [u32; 2],
    samples: u32,
    color: u32,
    depth: u32,
    stencil: bool,
    top_down: bool,
}

enum Side<'a> {
    Object(&'a Frame),
    Default { color: Plane, depth: Option<Plane> },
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
        })
    }
    fn info(&self) -> Result<Info> {
        match self {
            Self::Object(f) => {
                let attachment = f.color.as_ref().ok_or(INVALID_FRAMEBUFFER)?;
                let (size, samples) = attachment.color_extent().ok_or(INVALID_FRAMEBUFFER)?;
                let color = match attachment {
                    Attachment::Texture(t) => texture::info(t).ok_or(INVALID_FRAMEBUFFER)?.1,
                    Attachment::Buffer(b) => lock(b).image_format(),
                };
                Ok(Info {
                    size,
                    samples,
                    color: if color == 0x1908 { RGBA8 } else { color },
                    depth: f.depth.as_ref().map_or(0, |b| lock(b).format),
                    stencil: f.stencil.is_some(),
                    top_down: false,
                })
            }
            Self::Default { color, depth } => Ok(Info {
                size: color.size,
                samples: 0,
                color: if color.format.to_le_bytes()[0] == b'X' {
                    0x8051
                } else {
                    RGBA8
                },
                depth: if depth.is_some() { D24S8 } else { 0 },
                stencil: depth.is_some(),
                top_down: true,
            }),
        }
    }
    fn plane(&self, d: &Device, zs: bool, writing: bool, info: Info) -> Result<Plane> {
        let mut p = match self {
            Self::Default { color, depth } => {
                if zs {
                    depth.as_ref().ok_or(INVALID_FRAMEBUFFER)?
                } else {
                    color
                }
            }
            .local(d)?,
            Self::Object(f) if zs => {
                let object = f
                    .depth
                    .as_ref()
                    .or(f.stencil.as_ref())
                    .ok_or(INVALID_FRAMEBUFFER)?;
                Attachment::Buffer(object.clone()).resolve(d)?
            }
            Self::Object(f) => match f.color.as_ref().ok_or(INVALID_FRAMEBUFFER)? {
                Attachment::Texture(t) if !writing => texture::blit_source(t, d)?,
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
        }
        Ok(p)
    }
    fn same_image(&self, other: &Self, zs: bool) -> bool {
        match (self, other) {
            (Self::Object(a), Self::Object(b)) if zs => {
                let left = a.depth.as_ref().or(a.stencil.as_ref());
                let right = b.depth.as_ref().or(b.stencil.as_ref());
                left.zip(right).is_some_and(|(x, y)| Arc::ptr_eq(x, y))
            }
            (Self::Object(a), Self::Object(b)) => match (&a.color, &b.color) {
                (Some(Attachment::Texture(x)), Some(Attachment::Texture(y))) => Arc::ptr_eq(x, y),
                (Some(Attachment::Buffer(x)), Some(Attachment::Buffer(y))) => Arc::ptr_eq(x, y),
                _ => false,
            },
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

fn perform(
    c: &Binding,
    mut request: Request,
    source: Side<'_>,
    destination: Side<'_>,
) -> Result<u32> {
    let src = source.info()?;
    let dst = destination.info()?;
    if !c.frames.read_color() || !c.frames.draw_color() {
        request.mask &= !COLOR;
    }
    let (color, zs) = validate(c.client, request, src, dst)?;
    if c.client == Client::Es
        && ((color && source.same_image(&destination, false))
            || (zs != 0 && source.same_image(&destination, true)))
    {
        return Err(INVALID_OPERATION);
    }
    if !color && zs == 0 {
        return Ok(0);
    }
    let Some(region) = Region::clip(
        request,
        src.size,
        dst.size,
        src.top_down,
        dst.top_down,
        c.raster.scissor_box(),
    ) else {
        return Ok(0);
    };
    let d = c.frames.device.as_ref().ok_or(INVALID_OPERATION)?;
    if vertex::lost(c) || d.is_lost() {
        return Err(LOST);
    }
    let prepare = |is_depth: bool, channels: u8| {
        let a = source.plane(d, is_depth, false, src)?;
        let b = destination.plane(d, is_depth, true, dst)?;
        let alias = a.buffer.handle() == b.buffer.handle();
        if alias && c.client == Client::Es {
            return Err(INVALID_OPERATION);
        }
        let linear = request.filter == 0x2601
            && src.samples == 0
            && dst.samples == 0
            && extent(request.src) != extent(request.dst);
        Copy::prepare(d, a, b, region, is_depth, channels, linear)
    };
    let rgba = color.then(|| prepare(false, 15)).transpose()?;
    let packed = (zs != 0).then(|| prepare(true, zs)).transpose()?;
    transfer::execute(d, rgba.as_ref(), packed.as_ref())?;
    Ok((if color { COLOR } else { 0 })
        | (if zs & 7 != 0 { Z } else { 0 })
        | (if zs & 8 != 0 { S } else { 0 }))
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
        if vertex::has_work(c) {
            if c.frames.draw == 0 {
                return Err(INVALID_OPERATION);
            }
            let (device, out) = c.frames.resolve(DRAW)?;
            match vertex::flush_bound(c, &device, &out.color, out.depth.as_ref(), false) {
                0 => (),
                -1 => return Err(LOST),
                g31_abi::NO_MEMORY => return Err(OUT_OF_MEMORY),
                _ => return Err(INVALID_OPERATION),
            }
        }
        // SAFETY: the caller pins both surface buffers synchronously.
        let src = unsafe { Side::select(&c.frames, READ, read) }?;
        let dst = unsafe { Side::select(&c.frames, DRAW, draw) }?;
        perform(c, r, src, dst)
    };
    current(|c| {
        let code = match run(c) {
            Ok(mask) => {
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

#[cfg(test)]
mod tests {
    use super::*;
    const FULL: [i32; 4] = [0, 0, 16, 16];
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
}
