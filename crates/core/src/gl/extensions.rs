//! The extensions that a context offers. Most of them gave older versions something that
//! the core has today, so that nothing here but their names, and second names for some
//! commands in `g31_abi::commands`, tells of them.
use super::objects::{Binding, Client};
use g31_linux::BlockFormat;
use std::{
    ffi::{CStr, CString},
    sync::OnceLock,
};

const ES: &[&CStr] = &[
    c"GL_ANGLE_texture_compression_dxt3",
    c"GL_ANGLE_texture_compression_dxt5",
    c"GL_APPLE_sync",
    c"GL_APPLE_texture_max_level",
    c"GL_EXT_blend_func_extended",
    c"GL_EXT_blend_minmax",
    c"GL_EXT_color_buffer_float",
    c"GL_EXT_color_buffer_half_float",
    c"GL_EXT_compressed_ETC1_RGB8_sub_texture",
    c"GL_EXT_conservative_depth",
    c"GL_EXT_copy_image",
    c"GL_EXT_debug_label",
    c"GL_EXT_discard_framebuffer",
    c"GL_EXT_draw_buffers",
    c"GL_EXT_draw_buffers_indexed",
    c"GL_EXT_draw_elements_base_vertex",
    c"GL_EXT_draw_instanced",
    c"GL_EXT_float_blend",
    c"GL_EXT_frag_depth",
    c"GL_EXT_instanced_arrays",
    c"GL_EXT_map_buffer_range",
    c"GL_EXT_multi_draw_arrays",
    c"GL_EXT_occlusion_query_boolean",
    c"GL_EXT_primitive_bounding_box",
    c"GL_EXT_read_format_bgra",
    c"GL_EXT_render_snorm",
    c"GL_EXT_robustness",
    c"GL_EXT_sRGB",
    c"GL_EXT_separate_shader_objects",
    c"GL_EXT_shader_framebuffer_fetch",
    c"GL_EXT_shader_framebuffer_fetch_non_coherent",
    c"GL_EXT_shader_implicit_conversions",
    c"GL_EXT_shader_integer_mix",
    c"GL_EXT_shader_io_blocks",
    c"GL_EXT_shader_texture_lod",
    c"GL_EXT_shadow_samplers",
    c"GL_EXT_texture_border_clamp",
    c"GL_EXT_texture_buffer",
    c"GL_EXT_texture_compression_dxt1",
    c"GL_EXT_texture_compression_rgtc",
    c"GL_EXT_texture_compression_s3tc",
    c"GL_EXT_texture_compression_s3tc_srgb",
    c"GL_EXT_texture_filter_anisotropic",
    c"GL_EXT_texture_format_BGRA8888",
    c"GL_EXT_texture_mirror_clamp_to_edge",
    c"GL_EXT_texture_norm16",
    c"GL_EXT_texture_rg",
    c"GL_EXT_texture_sRGB_R8",
    c"GL_EXT_texture_sRGB_RG8",
    c"GL_EXT_texture_sRGB_decode",
    c"GL_EXT_texture_storage",
    c"GL_EXT_texture_type_2_10_10_10_REV",
    c"GL_EXT_unpack_subimage",
    c"GL_KHR_blend_equation_advanced",
    c"GL_KHR_blend_equation_advanced_coherent",
    c"GL_KHR_context_flush_control",
    c"GL_KHR_debug",
    c"GL_KHR_no_error",
    c"GL_KHR_parallel_shader_compile",
    c"GL_KHR_robust_buffer_access_behavior",
    c"GL_KHR_robustness",
    c"GL_NV_draw_buffers",
    c"GL_NV_fbo_color_attachments",
    c"GL_NV_generate_mipmap_sRGB",
    c"GL_NV_pack_subimage",
    c"GL_NV_pixel_buffer_object",
    c"GL_NV_read_buffer",
    c"GL_OES_EGL_image",
    c"GL_OES_EGL_sync",
    c"GL_OES_compressed_ETC1_RGB8_texture",
    c"GL_OES_copy_image",
    c"GL_OES_depth24",
    c"GL_OES_depth_texture",
    c"GL_OES_depth_texture_cube_map",
    c"GL_OES_draw_buffers_indexed",
    c"GL_OES_draw_elements_base_vertex",
    c"GL_OES_element_index_uint",
    c"GL_OES_fbo_render_mipmap",
    c"GL_OES_mapbuffer",
    c"GL_OES_packed_depth_stencil",
    c"GL_OES_primitive_bounding_box",
    c"GL_OES_required_internalformat",
    c"GL_OES_rgb8_rgba8",
    c"GL_OES_shader_image_atomic",
    c"GL_OES_shader_io_blocks",
    c"GL_OES_standard_derivatives",
    c"GL_OES_stencil8",
    c"GL_OES_surfaceless_context",
    c"GL_OES_texture_3D",
    c"GL_OES_texture_border_clamp",
    c"GL_OES_texture_buffer",
    c"GL_OES_texture_float",
    c"GL_OES_texture_float_linear",
    c"GL_OES_texture_half_float",
    c"GL_OES_texture_half_float_linear",
    c"GL_OES_texture_npot",
    c"GL_OES_vertex_array_object",
    c"GL_OES_vertex_half_float",
];

const DESKTOP: &[&CStr] = &[
    c"GL_ANGLE_texture_compression_dxt3",
    c"GL_ANGLE_texture_compression_dxt5",
    c"GL_EXT_shader_framebuffer_fetch",
    c"GL_EXT_shader_framebuffer_fetch_non_coherent",
    c"GL_EXT_texture_compression_dxt1",
    c"GL_EXT_texture_compression_s3tc",
    c"GL_EXT_texture_filter_anisotropic",
    c"GL_KHR_debug",
    c"GL_OES_EGL_image",
];

/// Textures that the GPU reads as they are, or that are not worth having. Each name stands
/// for all blocks of a kind, which are in the hardware together.
const NATIVE: [(&CStr, BlockFormat); 2] = [
    (
        c"GL_KHR_texture_compression_astc_ldr",
        BlockFormat::Astc {
            width: 4,
            height: 4,
        },
    ),
    (c"GL_EXT_texture_compression_bptc", BlockFormat::Bc7),
];

/// The same names one by one and as the one string that older programs read.
pub(super) struct List {
    pub names: Vec<&'static CStr>,
    pub joined: CString,
}

impl List {
    fn new(names: &[&'static CStr], blocks: [bool; 2]) -> Self {
        let blocks = NATIVE.iter().zip(blocks).filter(|(_, there)| *there);
        let blocks = blocks.map(|((name, _), _)| *name);
        let names: Vec<_> = names.iter().copied().chain(blocks).collect();
        let bytes: Vec<_> = names.iter().map(|name| name.to_bytes()).collect();
        let joined = CString::new(bytes.join(&b' ')).expect("names have no zeros in them");
        Self { names, joined }
    }
}

pub(super) fn of(c: &Binding) -> &'static List {
    let device = c.frames.device.as_ref();
    let has = |blocks| {
        device.is_some_and(|device| {
            [false, true].into_iter().all(|srgb| {
                let support = device.info().block_support(blocks, srgb);
                support.sampled && support.filterable
            })
        })
    };
    list(c.client, NATIVE.map(|(_, blocks)| has(blocks)))
}

fn list(client: Client, blocks: [bool; 2]) -> &'static List {
    static LISTS: [OnceLock<List>; 5] = [const { OnceLock::new() }; 5];
    let [astc, bptc] = blocks.map(usize::from);
    match client {
        Client::Es => LISTS[astc + 2 * bptc].get_or_init(|| List::new(ES, blocks)),
        Client::Desktop => LISTS[4].get_or_init(|| List::new(DESKTOP, [false; 2])),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_forms_of_the_list_have_the_same_names() {
        for i in 0..8 {
            let [astc, bptc, es] = [0, 1, 2].map(|bit| i >> bit & 1 != 0);
            let client = if es { Client::Es } else { Client::Desktop };
            let List { names, joined } = list(client, [astc, bptc]);
            let words = joined.to_bytes().split(|&b| b == b' ');
            assert!(words.eq(names.iter().map(|name| name.to_bytes())));
            let found = NATIVE.map(|(name, _)| names.contains(&name));
            assert_eq!(found, [astc && es, bptc && es]);
        }
        for names in [ES, DESKTOP] {
            assert!(names.is_sorted_by(|a, b| a < b));
        }
    }

    #[test]
    fn what_shaders_can_ask_for_is_in_the_list() {
        for name in g31_compiler::graphics::extensions() {
            let listed = ES.iter().any(|known| known.to_bytes() == name.as_bytes());
            assert!(listed, "{name}");
        }
    }

    #[test]
    fn second_names_find_the_commands_of_the_core() {
        // These belong to the window system.
        let elsewhere = |name: &CStr| {
            name.to_bytes().ends_with(b"Sync")
                || name.to_bytes().ends_with(b"PtrLabel")
                || name == c"glGetSynciv"
                || name == c"glReadnPixels"
        };
        // SAFETY: the table is a static, and the names end with a zero.
        let find = |name: &CStr| unsafe { ((*crate::gl::table()).get_proc)(name.as_ptr()) };
        for (second, core) in g31_abi::commands::second_names() {
            let second = CString::new(second).unwrap();
            assert_eq!(find(&second), find(core));
            assert_eq!(find(core).is_null(), elsewhere(core), "{core:?}");
        }
    }
}
