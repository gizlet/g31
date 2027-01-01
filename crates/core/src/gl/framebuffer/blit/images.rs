//! glCopyImageSubData: copies between textures and renderbuffers. They keep all bits,
//! also between formats with texels of the same size, and between the blocks of a
//! compressed format and texels as large as those.
use super::*;
use texture::given;

/// A level of one layer, side or slice, or a renderbuffer.
#[derive(Clone)]
enum Image {
    Texture(Slot, i32),
    Buffer(Shared),
}

/// The images on one side of a copy.
struct Side {
    images: Vec<Image>,
    size: [u32; 2],
    format: u32,
    samples: u32,
    /// The texels of a block.
    block: [u32; 2],
}

/// The arguments for one side: an object, a level of it and the first texel.
#[derive(Clone, Copy)]
struct Place {
    name: u32,
    target: u32,
    level: i32,
    at: [i32; 3],
}

impl Side {
    /// `changes` says that the copy writes these images.
    fn new(c: &Binding, place: Place, count: i32, changes: bool) -> Result<Self> {
        let Place {
            name,
            target,
            level,
            at: [_, _, z],
        } = place;
        if target != RBO {
            let slot = lock(&c.objects).textures.lookup(name);
            let slot = slot.map_err(|_| INVALID_VALUE)?;
            let found = given::images(&slot, target, level, [z, count], changes)?;
            let image = |slot| Image::Texture(slot, level);
            return Ok(Self {
                images: found.slots.into_iter().map(image).collect(),
                size: found.size,
                format: sized(found.format),
                samples: found.samples,
                block: given::block(found.format).0,
            });
        }
        let buffer = {
            let objects = lock(&c.objects);
            let buffer = objects.renderbuffers.0.map.get(&name);
            buffer.cloned().flatten().ok_or(INVALID_VALUE)?
        };
        if level != 0 || z < 0 || count < 0 || z + count > 1 {
            return Err(INVALID_VALUE);
        }
        let (size, format, samples) = {
            let buffer = lock(&buffer);
            (buffer.size, buffer.image_format(), buffer.samples)
        };
        if size.contains(&0) {
            return Err(INVALID_VALUE);
        }
        Ok(Self {
            images: vec![Image::Buffer(buffer); count as usize],
            size,
            format,
            samples,
            block: [1; 2],
        })
    }
}

/// Where a copy reads and writes, in texels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Area {
    from: [u32; 2],
    read: [u32; 2],
    to: [u32; 2],
    written: [u32; 2],
}

impl Area {
    /// The size is that of the texels to read. A compressed image has blocks, and one
    /// of them becomes a texel of another image or the other way round.
    fn new(from: [i32; 2], to: [i32; 2], size: [i32; 2], src: &Side, dst: &Side) -> Result<Self> {
        let mut area = Self {
            from: [0; 2],
            read: [0; 2],
            to: [0; 2],
            written: [0; 2],
        };
        for i in 0..2 {
            let value = |n: i32| u32::try_from(n).map_err(|_| INVALID_VALUE);
            let (from, to, size) = (value(from[i])?, value(to[i])?, value(size[i])?);
            let (unit, room) = (src.block[i], src.size[i]);
            let end = from.checked_add(size).filter(|&end| end <= room);
            let end = end.ok_or(INVALID_VALUE)?;
            // The last block can reach beyond the image.
            if !from.is_multiple_of(unit) || !size.is_multiple_of(unit) && end != room {
                return Err(INVALID_VALUE);
            }
            let blocks = size.div_ceil(unit);
            let (unit, room) = (dst.block[i], dst.size[i]);
            if !to.is_multiple_of(unit) || to / unit + blocks > room.div_ceil(unit) {
                return Err(INVALID_VALUE);
            }
            area.from[i] = from;
            area.read[i] = size;
            area.to[i] = to;
            area.written[i] = (blocks * unit).min(room - to);
        }
        Ok(area)
    }
}

fn is_depth(format: u32) -> bool {
    matches!(
        format,
        D24S8 | DEPTH16 | DEPTH24 | DEPTH32F | D32FS8 | STENCIL8
    )
}

/// What a copy by the GPU keeps. Two formats with eight bits in each channel have the
/// same values if they have the same bits.
fn kept(src: u32, dst: u32) -> Keep {
    let bytes = |format| matches!(format, RGB8 | texture::SRGB8 | RGBA8 | SRGB8_ALPHA8);
    match src {
        _ if is_depth(src) => Keep::Depth,
        _ if src == dst || bytes(src) && bytes(dst) => Keep::Values,
        _ => Keep::Bits,
    }
}

impl Image {
    fn plane(&self, device: &Device, depth: bool, written: bool) -> Result<Plane> {
        match self {
            Self::Texture(slot, level) if depth => texture::depth_target(slot, *level, device),
            Self::Texture(slot, level) if written => texture::render_target(slot, *level, device),
            Self::Texture(slot, level) => texture::blit_source(slot, *level, device),
            Self::Buffer(buffer) => {
                let image = Attachment::Buffer(buffer.clone());
                match depth {
                    true => image.resolve_depth(device),
                    false => image.resolve(device),
                }
            }
        }
    }
    fn takes_passes(&self) -> bool {
        match self {
            Self::Texture(slot, level) => given::takes_passes(slot, *level),
            Self::Buffer(_) => true,
        }
    }
    fn is_on_host(&self) -> bool {
        match self {
            Self::Texture(slot, level) => given::is_on_host(slot, *level),
            Self::Buffer(_) => false,
        }
    }
}

/// Both images have texels of one size and can be drawn to.
fn copy_by_pass(
    c: &mut Binding,
    (src, from): (&Image, [u32; 2]),
    (dst, to): (&Image, [u32; 2]),
    size: [u32; 2],
    keep: Keep,
) -> Result<()> {
    if c.inputs.copy_target.is_some() {
        vertex::flush_copy_target(c, false)?;
    }
    vertex::handoff::prior(c)?;
    vertex::handoff::join(c)?;
    if vertex::has_work(c) && c.frames.draw != 0 {
        flush_current(c)?;
    }
    let pooled = super::super::pooled_device(c);
    let device = pooled.as_ref().or(c.frames.device.as_ref());
    let device = device.ok_or(INVALID_OPERATION)?;
    if device.is_lost() {
        return Err(LOST);
    }
    let depth = matches!(keep, Keep::Depth);
    let source = src.plane(device, depth, false)?;
    let target = dst.plane(device, depth, true)?;
    let request = request(from, to, size);
    let region = Region::clip(request, source.size, target.size, false, false, None);
    let Some(region) = region else {
        return Ok(());
    };
    let copy = Copy::new(source, vec![target], region, keep, 15, false)?;
    match depth {
        true => transfer::execute(device, None, Some(copy)),
        false => transfer::execute(device, Some(copy), None),
    }
}

fn request(from: [u32; 2], to: [u32; 2], size: [u32; 2]) -> Request {
    let rect = |at: [u32; 2]| {
        let [x, y] = at;
        [x, y, x + size[0], y + size[1]].map(|n| n as i32)
    };
    Request {
        src: rect(from),
        dst: rect(to),
        mask: COLOR,
        filter: 0x2600,
    }
}

/// The CPU copies the bits. An image that only the GPU reaches has another one between.
fn copy_on_host(
    c: &mut Binding,
    (src, src_format): (&Image, u32),
    (dst, dst_format): (&Image, u32),
    area: Area,
) -> Result<()> {
    let start = [0; 2];
    let texels = match src {
        Image::Texture(slot, level) => {
            before_change(c, slot, Some(*level), ChangeMode::ReadBase)?;
            given::read(slot, *level, area.from, area.read)?
        }
        Image::Buffer(_) => {
            let between = given::between(c, area.read, src_format)?;
            let copy = Image::Texture(between.clone(), 0);
            copy_by_pass(c, (src, area.from), (&copy, start), area.read, Keep::Values)?;
            given::read(&between, 0, start, area.read)?
        }
    };
    match dst {
        Image::Texture(slot, level) => {
            given::write(c, slot, *level, area.to, area.written, &texels)
        }
        Image::Buffer(_) => {
            let between = given::between(c, area.written, dst_format)?;
            given::write(c, &between, 0, start, area.written, &texels)?;
            let copy = Image::Texture(between, 0);
            copy_by_pass(
                c,
                (&copy, start),
                (dst, area.to),
                area.written,
                Keep::Values,
            )
        }
    }
}

fn copy_images(c: &mut Binding, src: Place, dst: Place, [w, h, count]: [i32; 3]) -> Result<()> {
    if c.legacy.in_begin() {
        return Err(INVALID_OPERATION);
    }
    let flat = |place: Place| [place.at[0], place.at[1]];
    let from = Side::new(c, src, count, false)?;
    let to = Side::new(c, dst, count, true)?;
    let area = Area::new(flat(src), flat(dst), [w, h], &from, &to)?;
    if !given::are_alike(from.format, to.format) || from.samples != to.samples {
        return Err(INVALID_OPERATION);
    }
    if area.read.contains(&0) {
        return Ok(());
    }
    if vertex::lost(c) {
        return Err(LOST);
    }
    let layered = |place: Place| !matches!(place.target, RBO | TEXTURE_2D);
    let layered = layered(src) || layered(dst);
    let depth = is_depth(from.format);
    for (image, target) in from.images.iter().zip(&to.images) {
        let on_host = image.is_on_host() && target.is_on_host();
        // Copies between two textures with RGBA8 can stand between draws.
        if from.format == RGBA8
            && to.format == RGBA8
            && !(layered && on_host)
            && let (Image::Texture(slot, level), Image::Texture(into, to_level)) = (image, target)
        {
            let request = request(area.from, area.to, area.read);
            let region = Region::clip(request, from.size, to.size, false, false, None);
            if let Some(region) = region
                && try_enqueue_tex_copy(c, slot, *level, into, *to_level, to.size, region)?
            {
                continue;
            }
        }
        let by_pass = image.takes_passes() && target.takes_passes();
        if depth || by_pass && !on_host && c.frames.device.is_some() {
            let keep = kept(from.format, to.format);
            copy_by_pass(c, (image, area.from), (target, area.to), area.read, keep)?;
        } else {
            copy_on_host(c, (image, from.format), (target, to.format), area)?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(in crate::gl::framebuffer) extern "C" fn copy(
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
        let src = Place {
            name: src_name,
            target: src_target,
            level: src_level,
            at: [src_x, src_y, src_z],
        };
        let dst = Place {
            name: dst_name,
            target: dst_target,
            level: dst_level,
            at: [dst_x, dst_y, dst_z],
        };
        let result = copy_images(c, src, dst, [width, height, depth]);
        if result == Err(LOST) {
            vertex::lose(c);
        }
        result
    });
}
