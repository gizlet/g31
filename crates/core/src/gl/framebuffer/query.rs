//! User framebuffer queries inspect bindings without resolving a render
//! target, allocating storage, waiting for draws or reading any pixels.
//! ES 3.2 §§9.2.3, 9.2.6 and GL 3.3 Core §§6.1.12–6.1.13.
use super::*;

#[cfg(test)]
mod tests;

const OBJECT_TYPE: u32 = 0x8cd0;
const OBJECT_NAME: u32 = 0x8cd1;
const TEXTURE_LEVEL: u32 = 0x8cd2;
const CUBE_FACE: u32 = 0x8cd3;
const TEXTURE_LAYER: u32 = 0x8cd4;
const LAYERED: u32 = 0x8da7;
const ENCODING: u32 = 0x8210;
const COMPONENT_TYPE: u32 = 0x8211;
const RED_SIZE: u32 = 0x8212;
const STENCIL_SIZE: u32 = 0x8217;
const COLOR8: u32 = COLOR0 + 8;
const COLOR31: u32 = COLOR0 + 31;
const TEXTURE: u32 = 0x1702;
const LINEAR: u32 = 0x2601;
const SRGB: u32 = 0x8c40;
const SRGB8: u32 = 0x8c41;
const SRGB8_ALPHA8: u32 = 0x8c43;
const RGB8: u32 = 0x8051;
const RGBA: u32 = 0x1908;
const RGBA4: u32 = 0x8056;
const UNORM: u32 = 0x8c17;

const RB_WIDTH: u32 = 0x8d42;
const RB_HEIGHT: u32 = 0x8d43;
const RB_FORMAT: u32 = 0x8d44;
const RB_SAMPLES: u32 = 0x8cab;
const RB_RED: u32 = 0x8d50;
const RB_STENCIL: u32 = 0x8d55;

/// Bits of red, green, blue, alpha, depth and stencil.
// Bits refer to the specified image, including a packed depth/stencil
// image queried through either attachment point. An unallocated object
// retains its identity but has no components.
pub(in crate::gl) fn bits(format: u32) -> Result<[u32; 6]> {
    Ok(match format {
        0 => [0; 6],
        0x1903 | 0x8229 => [8, 0, 0, 0, 0, 0],
        0x8227 | 0x822b => [8, 8, 0, 0, 0, 0],
        0x1907 | RGB8 | SRGB8 => [8, 8, 8, 0, 0, 0],
        RGB565 => [5, 6, 5, 0, 0, 0],
        RGBA4 => [4, 4, 4, 4, 0, 0],
        RGB5_A1 => [5, 5, 5, 1, 0, 0],
        texture::RGB10_A2 => [10, 10, 10, 2, 0, 0],
        RGBA | RGBA8 | SRGB8_ALPHA8 => [8, 8, 8, 8, 0, 0],
        DEPTH16 => [0, 0, 0, 0, 16, 0],
        DEPTH24 => [0, 0, 0, 0, 24, 0],
        STENCIL8 => [0, 0, 0, 0, 0, 8],
        D24S8 => [0, 0, 0, 0, 24, 8],
        texture::DEPTH_COMPONENT => [0, 0, 0, 0, 24, 0],
        texture::DEPTH_STENCIL => [0, 0, 0, 0, 24, 8],
        DEPTH32F => [0, 0, 0, 0, 32, 0],
        D32FS8 => [0, 0, 0, 0, 32, 8],
        _ => {
            let floats = texture::Floats::of(format).map(texture::Floats::bits);
            let known = floats.or_else(|| {
                let integers = texture::Integers::of(format)?;
                let mut bits = integers.bits();
                bits[integers.channels.into()..].fill(0);
                Some(bits)
            });
            let [r, g, b, a] = known.ok_or(INVALID_OPERATION)?;
            [r, g, b, a, 0, 0]
        }
    })
}

/// What kind of numbers the components are.
pub(in crate::gl) fn component_type(format: u32) -> u32 {
    const FLOAT: u32 = 0x1406;
    if let Some(floats) = texture::Floats::of(format) {
        return if floats.signed() { 0x8f9c } else { FLOAT };
    }
    match format {
        0 => 0,
        DEPTH32F | D32FS8 => FLOAT,
        _ => match texture::Integers::of(format) {
            Some(integers) if integers.signed => 0x1404,
            Some(_) => 0x1405,
            None => UNORM,
        },
    }
}

impl Renderbuffer {
    pub(super) fn image_format(&self) -> u32 {
        // XR24/XB24 use four bytes of storage but have no alpha channel.
        if self.format == RGBA8 && self.plane.as_ref().is_some_and(Plane::opaque) {
            RGB8
        } else {
            self.format
        }
    }
}

impl Bindings {
    /// Bits of red, green, blue, alpha, depth or stencil of the framebuffer
    /// that draws go to.
    pub(in crate::gl) fn bits(&self, component: u32) -> Result<u32> {
        let i = component as usize;
        if self.default_bound() {
            let zs = if self.default_zs { [24, 8] } else { [0; 2] };
            return Ok([8, 8, 8, 8, zs[0], zs[1]][i]);
        }
        let frame = self.frame(DRAW)?;
        let point = match i {
            0..=3 => (COLOR0..=COLOR7).find(|p| frame.colors[(p - COLOR0) as usize].is_some()),
            4 => Some(DEPTH),
            _ => Some(STENCIL),
        };
        let image = point.map(|p| Attached::at(frame, p)).transpose()?.flatten();
        image.map_or(Ok(0), |image| Ok(bits(image.format)?[i]))
    }
}

struct Attached {
    kind: u32,
    name: u32,
    /// Which image of the texture.
    place: texture::Place,
    format: u32,
    level: u32,
}
impl Attached {
    fn buffer(shared: &Shared) -> Self {
        let b = lock(shared);
        Self {
            kind: if b.texture { TEXTURE } else { RBO },
            name: b.name,
            place: texture::Place::Alone,
            format: b.image_format(),
            level: 0,
        }
    }

    fn at(frame: &Frame, point: u32) -> Result<Option<Self>> {
        let from_att = |att: &Attachment| match att {
            Attachment::Buffer(b) => Self::buffer(b),
            Attachment::Texture(t, level) => Self {
                kind: TEXTURE,
                name: texture::name(t),
                place: texture::place(t),
                format: texture::info(t, *level).map_or(0, |(_, format)| format),
                level: *level as u32,
            },
        };
        Ok(match point {
            COLOR0..=COLOR7 => frame.colors[(point - COLOR0) as usize]
                .as_ref()
                .map(from_att),
            DEPTH => frame.depth.as_ref().map(from_att),
            STENCIL => frame.stencil.as_ref().map(from_att),
            DEPTH_STENCIL => match (&frame.depth, &frame.stencil) {
                (None, None) => None,
                (Some(d), Some(s)) if d.same_image(s) => Some(from_att(d)),
                _ => return Err(INVALID_OPERATION),
            },
            COLOR8..=COLOR31 => return Err(INVALID_OPERATION),
            _ => return Err(INVALID_ENUM),
        })
    }
}

/// A buffer of the window, which has no name.
fn describe_default(c: &Binding, point: u32, pname: u32) -> Result<u32> {
    const BACK: u32 = 0x0405;
    const DEFAULT: u32 = 0x8218;
    let first = match point {
        BACK => 0,
        0x1801 => 4,
        0x1802 => 5,
        COLOR0..=COLOR31 | DEPTH | STENCIL | DEPTH_STENCIL => return Err(INVALID_OPERATION),
        _ => return Err(INVALID_ENUM),
    };
    let present = first == 0 || c.frames.default_zs;
    Ok(match pname {
        OBJECT_TYPE if present => DEFAULT,
        OBJECT_TYPE => 0,
        OBJECT_NAME => return Err(INVALID_ENUM),
        _ if !present => return Err(INVALID_OPERATION),
        RED_SIZE..=STENCIL_SIZE => match (first, pname - RED_SIZE) {
            (0, 0..=3) | (5, 5) => 8,
            (4, 4) => 24,
            _ => 0,
        },
        COMPONENT_TYPE => UNORM,
        ENCODING => LINEAR,
        _ => return Err(INVALID_ENUM),
    })
}

fn describe(c: &Binding, target: u32, point: u32, pname: u32) -> Result<u32> {
    if c.client == Client::Es && c.frames.id(target)? == 0 {
        return describe_default(c, point, pname);
    }
    // A default surface has no Frame record. Its native format, sample
    // count and read/draw availability cannot be inferred from a user FBO.
    let frame = c.frames.frame(target)?;
    if !matches!(
        pname,
        OBJECT_TYPE
            | OBJECT_NAME
            | TEXTURE_LEVEL
            | CUBE_FACE
            | TEXTURE_LAYER
            | LAYERED
            | ENCODING
            | COMPONENT_TYPE
            | RED_SIZE..=STENCIL_SIZE
    ) || pname == LAYERED && c.compatibility
    {
        return Err(INVALID_ENUM);
    }
    let Some(image) = Attached::at(frame, point)? else {
        return match pname {
            OBJECT_TYPE | OBJECT_NAME => Ok(0),
            _ => Err(INVALID_OPERATION),
        };
    };
    Ok(match pname {
        OBJECT_TYPE => image.kind,
        OBJECT_NAME => image.name,
        TEXTURE_LEVEL if image.kind == TEXTURE => image.level,
        CUBE_FACE if image.kind == TEXTURE => match image.place {
            texture::Place::Side(target) => target,
            _ => 0,
        },
        TEXTURE_LAYER if image.kind == TEXTURE => match image.place {
            texture::Place::Layer(layer) => layer,
            _ => 0,
        },
        LAYERED if image.kind == TEXTURE => 0,
        RED_SIZE..=STENCIL_SIZE => bits(image.format)?[(pname - RED_SIZE) as usize],
        COMPONENT_TYPE if point == DEPTH_STENCIL => return Err(INVALID_OPERATION),
        COMPONENT_TYPE => component_type(image.format),
        ENCODING
            if (COLOR0..=COLOR7).contains(&point)
                && matches!(image.format, SRGB8 | SRGB8_ALPHA8) =>
        {
            SRGB
        }
        ENCODING => LINEAR,
        _ => return Err(INVALID_ENUM),
    })
}

unsafe fn publish(c: &Binding, out: *mut i32, query: impl FnOnce() -> Result<u32>) -> Result<()> {
    if c.legacy.in_begin() {
        return Err(INVALID_OPERATION);
    }
    if out.is_null() {
        return Err(INVALID_VALUE);
    }
    let value = query()?;
    // SAFETY: the caller supplied one writable GLint. Leave it untouched on error.
    unsafe { out.write_unaligned(value as i32) };
    Ok(())
}

pub(super) unsafe extern "C" fn attachment(target: u32, point: u32, pname: u32, out: *mut i32) {
    // SAFETY: the application owns the output slot until the call returns.
    current(|c| unsafe { publish(c, out, || describe(c, target, point, pname)) })
}

pub(super) unsafe extern "C" fn renderbuffer(target: u32, pname: u32, out: *mut i32) {
    // SAFETY: the application owns the output slot until the call returns.
    current(|c| unsafe {
        publish(c, out, || {
            if target != RBO {
                return Err(INVALID_ENUM);
            }
            let (_, object) = c.frames.buffer.as_ref().ok_or(INVALID_OPERATION)?;
            let b = lock(object);
            Ok(match pname {
                RB_WIDTH => b.size[0],
                RB_HEIGHT => b.size[1],
                // Initial values in ES 3.2 table 21.17 and GL 3.3 table 6.26.
                RB_FORMAT if b.format == 0 && c.client == Client::Es => RGBA4,
                RB_FORMAT if b.format == 0 => RGBA,
                RB_FORMAT => b.image_format(),
                RB_SAMPLES => b.samples,
                RB_RED..=RB_STENCIL => bits(b.image_format())?[(pname - RB_RED) as usize],
                _ => return Err(INVALID_ENUM),
            })
        })
    })
}
