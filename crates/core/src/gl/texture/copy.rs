//! Capture the read image and destination generation before starting a
//! framebuffer copy. Pixel store state and buffer bindings do not apply.
use super::*;
use g31_abi::copy::Request;

#[cfg(test)]
mod tests;

pub(in crate::gl) struct Read {
    image: Arc<Level>,
    /// What the program calls the format of the image. A renderbuffer can have
    /// room for more colors.
    format: u32,
    top_down: bool,
}
impl Read {
    pub fn texture(slot: &Slot, level: i32, size: [u32; 2]) -> Result<Self> {
        let image = lock(slot).at(level as usize).cloned().ok_or(0x506u32)?;
        if !image.renderable() || image.size != size {
            return Err(0x506);
        }
        Ok(Self::new(image, false))
    }

    fn new(image: Arc<Level>, top_down: bool) -> Self {
        Self {
            format: image.internal,
            image,
            top_down,
        }
    }

    pub fn plane(plane: Plane, format: u32, top_down: bool) -> Self {
        let internal = super::super::framebuffer::gl_for_fourcc(plane.format);
        let image = Arc::new(Level::new(plane.size, internal, Source::Rendered(plane)));
        Self {
            image,
            format,
            top_down,
        }
    }
}

/// Whether ES allows a new level of this format for a copy of colors with that
/// one. Both have the same kind of numbers. A sized format has to have the same
/// bits for all components that both have, and an unsized one has none for ten
/// bits.
fn defines(internal: u32, from: u32) -> bool {
    use super::super::framebuffer::query;
    if query::component_type(internal) != query::component_type(from) {
        return false;
    }
    if matches!(
        internal,
        RED | RG | RGB | RGBA | ALPHA | LUMINANCE | LUMINANCE_ALPHA
    ) {
        return from != RGB10_A2;
    }
    let bits = |format| query::bits(format).unwrap_or_default();
    let mut pairs = bits(internal).into_iter().zip(bits(from));
    pairs.all(|(new, old)| new == 0 || old == 0 || new == old)
}

/// Intersection in logical, lower-left coordinates. Clip the source only
/// after validating the original destination. Never add two GLints in i32.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gl) struct Rect {
    pub src: [u32; 2],
    pub dst: [u32; 2],
    pub size: [u32; 2],
}
impl Rect {
    fn clip(r: Request, extent: [u32; 2]) -> Option<Self> {
        let mut rect = Self {
            src: [0; 2],
            dst: r.dst.map(|n| n as u32),
            size: [0; 2],
        };
        for (i, &bound) in extent.iter().enumerate() {
            let lo = i64::from(r.rect[i]);
            let hi = (lo + i64::from(r.rect[i + 2])).min(i64::from(bound));
            let start = lo.max(0);
            if start >= hi {
                return None;
            }
            rect.src[i] = start as u32;
            rect.dst[i] += (start - lo) as u32;
            rect.size[i] = (hi - start) as u32;
        }
        Some(rect)
    }
    pub fn covers(&self, size: [u32; 2]) -> bool {
        self.dst == [0; 2] && self.size == size
    }
}

pub(in crate::gl) struct Job {
    pub src: Plane,
    pub top_down: bool,
    pub dst: Plane,
    pub area: Rect,
    pub channels: u8,
    /// Where the written channels come from.
    pub swizzle: [u8; 4],
    pub initialize: bool,
}

pub(in crate::gl) struct Plan {
    req: Request,
    slot: Slot,
    previous: Option<Arc<Level>>,
    budget: Arc<AtomicUsize>,
    size: [u32; 2],
    internal: u32,
    read: Read,
    area: Option<Rect>,
}

/// The texture with the image that a copy writes to.
pub(in crate::gl) fn destination(c: &Binding, req: &Request) -> Result<Slot> {
    match req.layer() {
        Some(layer) => layers::written(c, req.target, req.level, layer.into()),
        None => c.textures.image_target(req.target).cloned(),
    }
}

impl Plan {
    pub fn new(c: &Binding, req: Request, read: Read) -> Result<Self> {
        req.validate()?;
        let slot = destination(c, &req)?;
        let (immutable, previous) = {
            let tex = lock(&slot);
            (tex.immutable, tex.at(req.level as usize).cloned())
        };
        let extent = [req.rect[2] as u32, req.rect[3] as u32];
        if is_face(req.target) && !req.sub && extent[0] != extent[1] {
            return Err(INVALID_VALUE);
        }
        let (size, internal) = if req.sub {
            let old = previous.as_ref().ok_or(INVALID_OPERATION)?;
            // Depth and other formats kept as uploaded cannot store its colors.
            if old.block().is_some()
                || is_depth_format(old.internal)
                || is_extended_format(old.internal) && !takes_copies(old.internal)
            {
                return Err(INVALID_OPERATION);
            }
            if (0..2).any(|i| req.dst[i] as u32 + extent[i] > old.size[i]) {
                return Err(INVALID_VALUE);
            }
            (old.size, old.internal)
        } else {
            if immutable {
                return Err(INVALID_OPERATION);
            }
            match req.internal {
                RED | RG | RGB | RGBA | R8 | RG8 | RGB8 | RGBA8 | SRGB8 | SRGB8_ALPHA8 | RGB565
                | RGBA4 | RGB5_A1 => (),
                ALPHA | LUMINANCE | LUMINANCE_ALPHA if c.client == Client::Es => (),
                internal if takes_copies(internal) => (),
                RGB9_E5 | 0x1902 | 0x84f9 | 0x81a5..=0x81a7 | 0x88f0 | 0x8cac | 0x8cad => {
                    return Err(INVALID_OPERATION);
                }
                _ => return Err(INVALID_ENUM),
            }
            // ES 3.2 section 8.6 requires matching color encoding on
            // definition. A subimage keeps the existing storage encoding.
            if c.client == Client::Es && matches!(req.internal, SRGB8 | SRGB8_ALPHA8) {
                return Err(INVALID_OPERATION);
            }
            (extent, req.internal)
        };
        // A new level needs integers of the same kind and size as those of the
        // framebuffer. A part of a level takes the nearest ones that it has.
        let suits = match (Integers::of(internal), Integers::of(read.image.internal)) {
            (Some(new), Some(old)) => {
                let known = ..usize::from(new.channels);
                req.sub || new.signed == old.signed && new.bits()[known] == old.bits()[known]
            }
            (new, old) => new.is_none() && old.is_none(),
        };
        let es = c.client == Client::Es;
        if !suits
            || es && components(internal) > read.image.channels()
            || es && !req.sub && !defines(internal, read.format)
        {
            return Err(INVALID_OPERATION);
        }
        let budget = lock(&c.objects).textures.budget.clone();
        let area = Rect::clip(req, read.image.size);
        Ok(Self {
            req,
            slot,
            previous,
            budget,
            size,
            internal,
            read,
            area,
        })
    }

    pub fn empty(&self) -> bool {
        self.req.sub && self.area.is_none()
    }

    fn preserved(&self, area: Rect) -> Option<&Level> {
        self.previous
            .as_deref()
            .filter(|_| self.req.sub && !area.covers(self.size))
    }

    // Both images already have host storage. Keep these exact bytes in
    // that domain until a draw needs them, including encoded sRGB values.
    fn host(&self, src: &Pixels, area: Rect) -> Result<Pixels> {
        let mut out = blank(&self.budget, self.size, self.internal)?;
        out.written = true;
        if let Some(old) = self.preserved(area) {
            let Source::Owned(store) = &old.source else {
                return Err(INVALID_OPERATION);
            };
            out.bytes.copy_from_slice(&store.bytes);
        }
        let legacy = legacy_color(self.internal);
        // The old formats have a value for each of the four bytes.
        let count = if legacy {
            4
        } else {
            components(self.internal) as usize
        };
        let width = area.size[0] as usize;
        let formats = [self.read.image.internal, self.internal];
        let [src_bpp, dst_bpp] = formats.map(|format| native_bpp(format).unwrap_or(4));
        let raw = formats.map(|format| native_bpp(format).map(|_| format));
        let integers = formats.map(Integers::of);
        for i in 0..area.size[1] {
            let source =
                ((area.src[1] + i) * self.read.image.size[0] + area.src[0]) as usize * src_bpp;
            let target = ((area.dst[1] + i) * self.size[0] + area.dst[0]) as usize * dst_bpp;
            let from = &src.bytes[source..source + width * src_bpp];
            let to = &mut out.bytes[target..target + width * dst_bpp];
            if raw[0] != raw[1] {
                match integers {
                    [Some(old), Some(new)] => new.convert(from, old, to),
                    _ => convert(from, self.read.image.internal, to, self.internal),
                }
            } else if count == 4 || raw[0].is_some() {
                to.copy_from_slice(from);
            } else {
                for (dst, src) in to
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(from.as_chunks::<4>().0)
                {
                    dst[..count].copy_from_slice(&src[..count]);
                }
            }
            if legacy {
                let from = copied_channels(self.internal);
                for texel in to.as_chunks_mut::<4>().0 {
                    let [r, g, b, a] = *texel;
                    *texel = from.map(|i| [r, g, b, a, 0, 255][usize::from(i)]);
                }
            }
        }
        Ok(out)
    }

    fn stage(&self, device: &Device, area: Rect) -> Result<Job> {
        // Default RGBX/BGRX buffers have already been validated by the
        // surface owner.
        let src = match &self.read.image.source {
            Source::Rendered(p) => p.local(device)?,
            _ => image_plane(&self.read.image, device, false)?,
        };
        let mut initialize = true;
        let dst = if let Some(Source::External(image)) = self
            .previous
            .as_deref()
            .filter(|_| self.req.sub)
            .map(|v| &v.source)
        {
            // A subimage update of an EGL image must preserve its sibling.
            initialize = false;
            Plane::imported(image)?.local(device)?
        } else {
            // An sRGB level takes the stored bytes as they are. Its plane
            // starts to encode colors after this copy, see `execute`.
            let srgb = matches!(self.internal, SRGB8 | SRGB8_ALPHA8);
            let layout = if srgb { RGBA8 } else { self.internal };
            let tiled = allow_tiled(self.internal);
            let dst = Plane::texture_for_format(device, self.size, layout, &self.budget, tiled)?;
            if let Some(old) = self.preserved(area) {
                seed(device, old, &dst)?;
                initialize = false;
            }
            dst
        };
        Ok(Job {
            src,
            dst,
            top_down: self.read.top_down,
            area,
            channels: if legacy_color(self.internal) {
                15
            } else {
                (1 << components(self.internal)) - 1
            },
            swizzle: copied_channels(self.internal),
            initialize,
        })
    }

    pub fn execute(
        self,
        device: Option<&Device>,
        submit: impl FnOnce(&Device, Job) -> Result<()>,
    ) -> Result<()> {
        let source = match self.area {
            None if self.req.sub => return Ok(()),
            None => Source::Owned(blank(&self.budget, self.size, self.internal)?),
            Some(area) => {
                if let Source::Owned(pixels) = &self.read.image.source
                    && (!self.req.sub
                        || self
                            .previous
                            .as_ref()
                            .is_some_and(|p| matches!(p.source, Source::Owned(_))))
                {
                    Source::Owned(self.host(pixels, area)?)
                } else if only_on_host(self.internal) {
                    let read = in_host_memory(&self.read.image, &self.budget)?;
                    let Source::Owned(pixels) = &read.source else {
                        return Err(INVALID_OPERATION);
                    };
                    Source::Owned(self.host(pixels, area)?)
                } else {
                    let device = device.ok_or(INVALID_OPERATION)?;
                    let job = self.stage(device, area)?;
                    let dst = job.dst.clone();
                    submit(device, job)?;
                    if self.req.sub
                        && self
                            .previous
                            .as_ref()
                            .is_some_and(|p| matches!(p.source, Source::External(_)))
                    {
                        return Ok(());
                    }
                    Source::Rendered(if self.internal == SRGB8_ALPHA8 {
                        dst.into_srgb()
                    } else {
                        dst
                    })
                }
            }
        };
        self.publish(source)
    }

    fn publish(self, source: Source) -> Result<()> {
        // Recheck the destination after waiting without a shared-object lock.
        // Another context may have replaced even an identically sized level.
        let mut tex = lock(&self.slot);
        if !self.req.sub && tex.immutable {
            return Err(INVALID_OPERATION);
        }
        let image = tex.at_mut(self.req.level)?;
        match (image.as_ref(), self.previous.as_ref()) {
            (None, None) => (),
            (Some(new), Some(old)) if Arc::ptr_eq(new, old) => (),
            _ => return Err(INVALID_OPERATION),
        }
        *image = Some(Arc::new(Level::new(self.size, self.internal, source)));
        tex.plane_budget = Some(self.budget);
        tex.touch();
        super::super::framebuffer::invalidate_completeness();
        Ok(())
    }
}

/// Store one row of colors in a level whose components have another type.
/// Only a level of floats keeps values outside [0, 1].
pub(super) fn convert(from: &[u8], source: u32, to: &mut [u8], internal: u32) {
    let bpp = |format| native_bpp(format).unwrap_or(4);
    let count = components(internal) as usize;
    let texels = from.chunks_exact(bpp(source));
    for (src, dst) in texels.zip(to.chunks_exact_mut(bpp(internal))) {
        let color = if let Some(floats) = Floats::of(source) {
            floats.load(src)
        } else if source == RGB10_A2 {
            let parts = ten::split(u32::from_le_bytes(std::array::from_fn(|i| src[i])));
            std::array::from_fn(|i| parts[i] as f32 / ten::MOST[i] as f32)
        } else {
            std::array::from_fn(|i| f32::from(src[i]) / 255.0)
        };
        if let Some(floats) = Floats::of(internal) {
            floats.store(color, dst);
        } else if internal == RGB10_A2 {
            let scaled = |i: usize| color[i].clamp(0.0, 1.0) * ten::MOST[i] as f32 + 0.5;
            let texel = ten::join(std::array::from_fn(|i| scaled(i) as u32));
            dst.copy_from_slice(&texel.to_le_bytes());
        } else {
            for (byte, value) in dst[..count].iter_mut().zip(color) {
                *byte = (value.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
        }
    }
}

pub(super) fn seed(device: &Device, old: &Level, dst: &Plane) -> Result<()> {
    let view = |from| super::super::framebuffer::copy_view(from, dst.format).to_le_bytes();
    match &old.source {
        Source::Owned(pixels) if dst.buffer.is_afbc() => {
            let (temp_bo, temp_stride) =
                device.allocate_color(old.size).map_err(|_| OUT_OF_MEMORY)?;
            temp_bo
                .write_rows(0, temp_stride, old.size[0] * 4, &pixels.bytes)
                .map_err(|_| INVALID_OPERATION)?;
            let src = g31_linux::ColorAttachment {
                buffer: &temp_bo,
                stride: temp_stride,
                size: old.size,
                bgra: false,
            };
            let target = g31_linux::ColorAttachment {
                buffer: &dst.buffer,
                stride: dst.stride,
                size: dst.size,
                bgra: dst.bgra(),
            };
            device
                .snapshot_color(src, 0, view(u32::from_le_bytes(*b"AB24")), target)
                .map_err(|_| INVALID_OPERATION)?
                .wait(std::time::Duration::from_secs(5))
                .map_err(|_| 0x507u32)
        }
        Source::Owned(pixels) => {
            dst.write_linear_rect([0, 0], old.size, &texels::pack(dst.format, &pixels.bytes))
        }
        Source::Rendered(existing) if in_raw_plane(old.internal) => {
            super::super::framebuffer::copy_bits(device, &existing.local(device)?, dst)
        }
        Source::Rendered(existing) => {
            let src = existing.local(device)?;
            fn attachment(p: &Plane) -> g31_linux::ColorAttachment<'_> {
                g31_linux::ColorAttachment {
                    buffer: &p.buffer,
                    stride: p.stride,
                    size: p.size,
                    bgra: p.bgra(),
                }
            }
            device
                .snapshot_color(
                    attachment(&src),
                    src.offset,
                    view(src.format),
                    attachment(dst),
                )
                .map_err(|_| INVALID_OPERATION)?
                .wait(std::time::Duration::from_secs(5))
                .map_err(|_| 0x507u32)
        }
        _ => Err(INVALID_OPERATION),
    }
}
