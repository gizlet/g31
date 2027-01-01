//! The names that OpenGL ES 2.0 and its extensions have for formats and types. A format
//! that says only which channels there are gets the bits that the type of the texels has.
use super::*;

const HALF_FLOAT_OES: u32 = 0x8d61;
const SRGB: u32 = 0x8c40;
const SRGB_ALPHA: u32 = 0x8c42;

/// Half floats had another number before the core knew them.
pub(in crate::gl) fn type_of(client: Client, ty: u32) -> u32 {
    match ty {
        HALF_FLOAT_OES if client == Client::Es => HALF_FLOAT,
        _ => ty,
    }
}

/// The layout and the type of given texels, as the core calls them.
pub(in crate::gl) fn texels(client: Client, format: u32, ty: u32) -> [u32; 2] {
    if client != Client::Es {
        return [format, ty];
    }
    let format = match format {
        SRGB => RGB,
        SRGB_ALPHA => RGBA,
        _ => format,
    };
    [format, type_of(client, ty)]
}

/// The same with the format of the level that they define, which comes first.
pub(super) fn level(client: Client, internal: u32, format: u32, ty: u32) -> [u32; 3] {
    let [layout, plain] = texels(client, format, ty);
    let sized = match (internal, ty) {
        _ if client != Client::Es => internal,
        // These have to have the same name in both places.
        (SRGB, _) if format == SRGB => SRGB8,
        (SRGB_ALPHA, _) if format == SRGB_ALPHA => SRGB8_ALPHA8,
        (_, FLOAT) => match internal {
            RED => R32F,
            RG => RG32F,
            RGB => RGB32F,
            RGBA => RGBA32F,
            ALPHA => ALPHA32F,
            LUMINANCE => LUMINANCE32F,
            LUMINANCE_ALPHA => LUMINANCE_ALPHA32F,
            _ => internal,
        },
        (_, HALF_FLOAT_OES) => match internal {
            RED => R16F,
            RG => RG16F,
            RGB => RGB16F,
            RGBA => RGBA16F,
            ALPHA => ALPHA16F,
            LUMINANCE => LUMINANCE16F,
            LUMINANCE_ALPHA => LUMINANCE_ALPHA16F,
            _ => internal,
        },
        _ => internal,
    };
    // Only such a level has texels in sRGB.
    let layout = if layout != format && !matches!(sized, SRGB8 | SRGB8_ALPHA8) {
        format
    } else {
        layout
    };
    [sized, layout, plain]
}

#[test]
fn a_format_without_a_size_gets_it_from_the_type() {
    let es = |internal, format, ty| level(Client::Es, internal, format, ty);
    assert_eq!(es(RGBA, RGBA, U8), [RGBA, RGBA, U8]);
    assert_eq!(es(RGBA, RGBA, FLOAT), [RGBA32F, RGBA, FLOAT]);
    assert_eq!(
        es(LUMINANCE, LUMINANCE, HALF_FLOAT_OES),
        [LUMINANCE16F, LUMINANCE, HALF_FLOAT]
    );
    // The type of the core has nothing to do with the older formats.
    assert_eq!(es(RGBA, RGBA, HALF_FLOAT), [RGBA, RGBA, HALF_FLOAT]);
    assert_eq!(
        es(RGBA16F, RGBA, HALF_FLOAT_OES),
        [RGBA16F, RGBA, HALF_FLOAT]
    );
    assert_eq!(es(SRGB_ALPHA, SRGB_ALPHA, U8), [SRGB8_ALPHA8, RGBA, U8]);
    assert_eq!(es(RGBA8, SRGB_ALPHA, U8), [RGBA8, SRGB_ALPHA, U8]);
    assert_eq!(es(SRGB_ALPHA, RGBA, U8), [SRGB_ALPHA, RGBA, U8]);
    assert_eq!(
        level(Client::Desktop, RGBA, RGBA, FLOAT),
        [RGBA, RGBA, FLOAT]
    );
    assert_eq!(texels(Client::Es, SRGB, HALF_FLOAT_OES), [RGB, HALF_FLOAT]);
}
