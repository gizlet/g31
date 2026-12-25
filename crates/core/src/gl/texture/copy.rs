//! Capture the read image and destination generation before starting a
//! framebuffer copy. Pixel store state and buffer bindings do not apply.
use super::*;
use g31_abi::copy::Request;

#[cfg(test)]
mod tests;
mod word;

pub(in crate::gl) struct Read {
    image: Arc<Level>,
    top_down: bool,
}
impl Read {
    pub fn texture(slot: &Slot, level: i32, size: [u32; 2]) -> Result<Self> {
        let image = lock(slot).at(level as usize).cloned().ok_or(0x506u32)?;
        if !image.color_attachment() || image.size != size {
            return Err(0x506);
        }
        // The source category is checked together with the destination.
        // A complete integer attachment can feed a matching integer view.
        Ok(Self {
            image,
            top_down: false,
        })
    }

    pub fn plane(plane: Plane, top_down: bool) -> Self {
        let internal = if plane.opaque() { RGB8 } else { RGBA8 };
        let image = Arc::new(Level::new(plane.size, internal, Source::Rendered(plane)));
        Self { image, top_down }
    }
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

impl Plan {
    pub fn new(c: &Binding, req: Request, read: Read) -> Result<Self> {
        req.validate()?;
        let slot = c.textures.active(req.target)?.clone();
        let (immutable, previous) = {
            let tex = lock(&slot);
            (tex.immutable, tex.at(req.level as usize).cloned())
        };
        let extent = [req.rect[2] as u32, req.rect[3] as u32];
        let (size, internal) = if req.sub {
            let old = previous.as_ref().ok_or(INVALID_OPERATION)?;
            // Legacy luminance and alpha do not use the contiguous
            // red-first mask assumed by this framebuffer transfer.
            if old.block().is_some() || legacy_color(old.internal) {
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
                RED | RG | RGB | RGBA | R8 | RG8 | RGB8 | RGBA8 | SRGB8 | SRGB8_ALPHA8 => (),
                R32I | R32UI if c.client == Client::Es => (),
                R32I
                | R32UI
                | 0x8c3d
                | 0x1902
                | 0x84f9
                | 0x81a5..=0x81a7
                | 0x88f0
                | 0x8cac
                | 0x8cad => {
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
        // Redefinition needs matching integer formats. Subimages retain
        // the destination format and clamp to its representable range.
        let ty = word_type(internal);
        let src_ty = word_type(read.image.internal);
        if ty.is_some() != src_ty.is_some()
            || (!req.sub && ty != src_ty)
            || ty.is_some() && c.client != Client::Es
            || c.client == Client::Es && components(internal) > read.image.channels()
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
        if word_type(self.internal).is_some() {
            word::rows(
                src,
                self.read.image.size[0],
                &mut out,
                self.size[0],
                area,
                self.conversion(),
            );
            return Ok(out);
        }
        let count = components(self.internal) as usize;
        let row = area.size[0] as usize * 4;
        for i in 0..area.size[1] {
            let source = ((area.src[1] + i) * self.read.image.size[0] + area.src[0]) as usize * 4;
            let target = ((area.dst[1] + i) * self.size[0] + area.dst[0]) as usize * 4;
            let from = &src.bytes[source..source + row];
            let to = &mut out.bytes[target..target + row];
            if count == 4 {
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
        }
        Ok(out)
    }

    fn stage(&self, device: &Device, area: Rect) -> Result<Job> {
        // Default RGBX/BGRX buffers have already been validated by the
        // surface owner. They are valid read sources even though an RGB
        // texture is not a renderable texture attachment in this profile.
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
            let allow_tiled = !matches!(self.internal, SRGB8 | SRGB8_ALPHA8)
                && word_type(self.internal).is_none();
            let dst = Plane::texture_with_layout(device, self.size, &self.budget, allow_tiled)?;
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
            channels: (1 << components(self.internal)) - 1,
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
            Some(area) if word_type(self.internal).is_some() => self.words(device, area)?,
            Some(area) => {
                if let Source::Owned(pixels) = &self.read.image.source
                    && (!self.req.sub
                        || self
                            .previous
                            .as_ref()
                            .is_some_and(|p| matches!(p.source, Source::Owned(_))))
                {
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
                    Source::Rendered(dst)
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
        tex.chain = None;
        super::super::framebuffer::invalidate_completeness();
        Ok(())
    }
}

pub(super) fn seed(device: &Device, old: &Level, dst: &Plane) -> Result<()> {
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
                .snapshot_color(src, 0, target)
                .map_err(|_| INVALID_OPERATION)?
                .wait(std::time::Duration::from_secs(5))
                .map_err(|_| 0x507u32)
        }
        Source::Owned(pixels) => {
            let bpp = dst.bpp();
            if bpp == 1 && pixels.bytes.len() == (old.size[0] as usize) * (old.size[1] as usize) * 4
            {
                let mut packed =
                    Vec::with_capacity((old.size[0] as usize) * (old.size[1] as usize));
                for p in pixels.bytes.as_chunks::<4>().0 {
                    packed.push(p[0]);
                }
                dst.write_linear_rect([0, 0], old.size, &packed)
            } else if bpp == 2
                && pixels.bytes.len() == (old.size[0] as usize) * (old.size[1] as usize) * 4
            {
                let mut packed =
                    Vec::with_capacity((old.size[0] as usize) * (old.size[1] as usize) * 2);
                for p in pixels.bytes.as_chunks::<4>().0 {
                    packed.extend_from_slice(&p[..2]);
                }
                dst.write_linear_rect([0, 0], old.size, &packed)
            } else {
                dst.write_linear_rect([0, 0], old.size, &pixels.bytes)
            }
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
                .snapshot_color(attachment(&src), src.offset, attachment(dst))
                .map_err(|_| INVALID_OPERATION)?
                .wait(std::time::Duration::from_secs(5))
                .map_err(|_| 0x507u32)
        }
        _ => Err(INVALID_OPERATION),
    }
}
