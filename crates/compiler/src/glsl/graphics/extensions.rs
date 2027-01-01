//! The extensions that a shader of OpenGL ES can ask for.

/// A part of the language that is only there for shaders which ask for it. What the other
/// extensions bring has names of its own, and is always there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Feature {
    /// `layout(blend_support_multiply) out;`
    BlendEquations,
    /// Integers become floats where one is needed, and signed ones unsigned.
    Conversions,
    /// Changes of texels that no other thread can come between.
    ImageAtomics,
    /// A second color of the same target, for blending.
    SecondColor,
    /// Textures whose texels are those of a buffer.
    TextureBuffers,
}

const KNOWN: &[(&str, Option<Feature>)] = &[
    ("GL_EXT_blend_func_extended", Some(Feature::SecondColor)),
    ("GL_EXT_conservative_depth", None),
    ("GL_EXT_draw_buffers", None),
    ("GL_EXT_draw_instanced", None),
    ("GL_EXT_frag_depth", None),
    ("GL_EXT_separate_shader_objects", None),
    ("GL_EXT_shader_framebuffer_fetch", None),
    ("GL_EXT_shader_framebuffer_fetch_non_coherent", None),
    (
        "GL_EXT_shader_implicit_conversions",
        Some(Feature::Conversions),
    ),
    ("GL_EXT_shader_integer_mix", None),
    ("GL_EXT_shader_io_blocks", None),
    ("GL_EXT_shader_texture_lod", None),
    ("GL_EXT_shadow_samplers", None),
    ("GL_EXT_texture_buffer", Some(Feature::TextureBuffers)),
    (
        "GL_KHR_blend_equation_advanced",
        Some(Feature::BlendEquations),
    ),
    ("GL_NV_draw_buffers", None),
    ("GL_OES_shader_image_atomic", Some(Feature::ImageAtomics)),
    ("GL_OES_shader_io_blocks", None),
    ("GL_OES_standard_derivatives", None),
    ("GL_OES_texture_3D", None),
    ("GL_OES_texture_buffer", Some(Feature::TextureBuffers)),
];

/// The names of all of them.
pub fn extensions() -> impl Iterator<Item = &'static str> {
    KNOWN.iter().map(|(name, _)| *name)
}

/// What a shader has asked for so far, one bit for each feature.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Extensions(u8);

impl Extensions {
    pub fn has(self, feature: Feature) -> bool {
        self.0 >> feature as u8 & 1 != 0
    }

    /// `#extension name : enable`, or the opposite. False for a name that is not known.
    pub fn switch(&mut self, name: &str, on: bool) -> bool {
        if name == "all" {
            if !on {
                self.0 = 0;
            }
            return true;
        }
        let Some((_, feature)) = KNOWN.iter().find(|(known, _)| *known == name) else {
            return false;
        };
        if let Some(feature) = *feature {
            self.0 = self.0 & !(1 << feature as u8) | u8::from(on) << feature as u8;
        }
        true
    }
}

/// Whether shaders find a macro with this name.
pub(super) fn is_known(name: &str) -> bool {
    KNOWN.iter().any(|(known, _)| *known == name)
}
