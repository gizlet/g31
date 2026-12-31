//! Compiler tests covering every SPIR-V / GLSL gap required by PPSSPP 2.0 Vulkan.
use g31_compiler::graphics::{
    SamplerKind, Stage, compile_general_shader, link, link_spirv_general,
};

/// Check the translated source. Release builds do not keep it, and the rest
/// of each test applies to them as well.
macro_rules! assert_source {
    ($($check:tt)+) => {
        if cfg!(debug_assertions) {
            assert!($($check)+);
        }
    };
}

struct Spv {
    words: Vec<u32>,
    next_id: u32,
}

impl Spv {
    fn new() -> Self {
        Self {
            words: vec![0x0723_0203, 0x0001_0000, 0, 0, 0],
            next_id: 1,
        }
    }

    fn id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn op(&mut self, code: u16, args: &[u32]) {
        self.words
            .push((((args.len() + 1) as u32) << 16) | u32::from(code));
        self.words.extend_from_slice(args);
    }

    fn op_str(&mut self, code: u16, prefix: &[u32], s: &str, suffix: &[u32]) {
        let mut s_words = Vec::new();
        let bytes = s.as_bytes();
        let mut i = 0;
        loop {
            let mut w = 0u32;
            for b in 0..4 {
                let idx = i + b;
                if idx < bytes.len() {
                    w |= u32::from(bytes[idx]) << (b * 8);
                }
            }
            s_words.push(w);
            if i + 4 > bytes.len() {
                break;
            }
            i += 4;
        }
        let mut all = Vec::with_capacity(prefix.len() + s_words.len() + suffix.len());
        all.extend_from_slice(prefix);
        all.extend_from_slice(&s_words);
        all.extend_from_slice(suffix);
        self.op(code, &all);
    }

    fn finish(mut self) -> Vec<u32> {
        self.words[3] = self.next_id;
        self.words
    }
}

/// Minimal passthrough vertex shader:
/// `layout(location=0) in vec4 a0; layout(location=0) out vec4 v0; gl_Position = a0; v0 = a0;`
fn passthrough_vs() -> Vec<u32> {
    let mut s = Spv::new();
    let main_id = s.id();
    let ty_void = s.id();
    let ty_fn = s.id();
    let ty_f32 = s.id();
    let ty_vec4 = s.id();
    let ty_ptr_in = s.id();
    let ty_ptr_out = s.id();
    let v_in = s.id();
    let v_pos = s.id();
    let v_out = s.id();
    let lbl = s.id();
    let val = s.id();

    s.op(17, &[1]); // Capability Shader
    s.op(14, &[0, 1]); // MemoryModel Logical GLSL450
    s.op_str(15, &[0, main_id], "main", &[v_in, v_pos, v_out]);
    s.op(71, &[v_in, 30, 0]); // Location 0
    s.op(71, &[v_pos, 11, 0]); // BuiltIn Position
    s.op(71, &[v_out, 30, 0]); // Location 0

    s.op(19, &[ty_void]);
    s.op(33, &[ty_fn, ty_void]);
    s.op(22, &[ty_f32, 32]);
    s.op(23, &[ty_vec4, ty_f32, 4]);
    s.op(32, &[ty_ptr_in, 1, ty_vec4]);
    s.op(32, &[ty_ptr_out, 3, ty_vec4]);
    s.op(59, &[ty_ptr_in, v_in, 1]);
    s.op(59, &[ty_ptr_out, v_pos, 3]);
    s.op(59, &[ty_ptr_out, v_out, 3]);

    s.op(54, &[ty_void, main_id, 0, ty_fn]);
    s.op(248, &[lbl]);
    s.op(61, &[ty_vec4, val, v_in]);
    s.op(62, &[v_pos, val]);
    s.op(62, &[v_out, val]);
    s.op(253, &[]);
    s.op(56, &[]);
    s.finish()
}

/// Minimal fragment shader outputting `v0` to location 0.
fn passthrough_fs() -> Vec<u32> {
    let mut s = Spv::new();
    let main_id = s.id();
    let ty_void = s.id();
    let ty_fn = s.id();
    let ty_f32 = s.id();
    let ty_vec4 = s.id();
    let ty_ptr_in = s.id();
    let ty_ptr_out = s.id();
    let v_in = s.id();
    let v_out = s.id();
    let lbl = s.id();
    let val = s.id();

    s.op(17, &[1]);
    s.op(14, &[0, 1]);
    s.op_str(15, &[4, main_id], "main", &[v_in, v_out]);
    s.op(16, &[main_id, 7]); // OriginUpperLeft
    s.op(71, &[v_in, 30, 0]);
    s.op(71, &[v_out, 30, 0]);

    s.op(19, &[ty_void]);
    s.op(33, &[ty_fn, ty_void]);
    s.op(22, &[ty_f32, 32]);
    s.op(23, &[ty_vec4, ty_f32, 4]);
    s.op(32, &[ty_ptr_in, 1, ty_vec4]);
    s.op(32, &[ty_ptr_out, 3, ty_vec4]);
    s.op(59, &[ty_ptr_in, v_in, 1]);
    s.op(59, &[ty_ptr_out, v_out, 3]);

    s.op(54, &[ty_void, main_id, 0, ty_fn]);
    s.op(248, &[lbl]);
    s.op(61, &[ty_vec4, val, v_in]);
    s.op(62, &[v_out, val]);
    s.op(253, &[]);
    s.op(56, &[]);
    s.finish()
}

// ============================================================================
// 1. P0-2: COMBINED_IMAGE_SAMPLER (PPSSPP thin3d UI with 3 combined samplers)
// ============================================================================

#[test]
fn combined_image_samplers_thin3d_three_bindings() {
    for bindings in [[0u32, 1, 2], [1, 2, 3]] {
        let mut s = Spv::new();
        let main_id = s.id();
        let ty_void = s.id();
        let ty_fn = s.id();
        let ty_f32 = s.id();
        let ty_vec2 = s.id();
        let ty_vec4 = s.id();
        let ty_img = s.id();
        let ty_si = s.id();
        let ty_ptr_uc = s.id();
        let ty_ptr_in = s.id();
        let ty_ptr_out = s.id();
        let v_in = s.id();
        let v_out = s.id();
        let samplers = [s.id(), s.id(), s.id()];
        let lbl = s.id();
        let in_v = s.id();
        let uv = s.id();
        let loaded = [s.id(), s.id(), s.id()];
        let texs = [s.id(), s.id(), s.id()];
        let sum01 = s.id();
        let sum012 = s.id();

        s.op(17, &[1]);
        s.op(14, &[0, 1]);
        s.op_str(15, &[4, main_id], "main", &[v_in, v_out]);
        s.op(16, &[main_id, 7]);
        s.op(71, &[v_in, 30, 0]);
        s.op(71, &[v_out, 30, 0]);
        for (&var, &b) in samplers.iter().zip(&bindings) {
            s.op(71, &[var, 34, 0]); // DescriptorSet 0
            s.op(71, &[var, 33, b]); // Binding b
        }

        s.op(19, &[ty_void]);
        s.op(33, &[ty_fn, ty_void]);
        s.op(22, &[ty_f32, 32]);
        s.op(23, &[ty_vec2, ty_f32, 2]);
        s.op(23, &[ty_vec4, ty_f32, 4]);
        s.op(25, &[ty_img, ty_f32, 1, 0, 0, 0, 1, 0]); // 2D sampled image
        s.op(27, &[ty_si, ty_img]); // OpTypeSampledImage
        s.op(32, &[ty_ptr_uc, 0, ty_si]);
        s.op(32, &[ty_ptr_in, 1, ty_vec4]);
        s.op(32, &[ty_ptr_out, 3, ty_vec4]);
        s.op(59, &[ty_ptr_in, v_in, 1]);
        s.op(59, &[ty_ptr_out, v_out, 3]);
        for &var in &samplers {
            s.op(59, &[ty_ptr_uc, var, 0]);
        }

        s.op(54, &[ty_void, main_id, 0, ty_fn]);
        s.op(248, &[lbl]);
        s.op(61, &[ty_vec4, in_v, v_in]);
        s.op(79, &[ty_vec2, uv, in_v, in_v, 0, 1]);
        for i in 0..3 {
            s.op(61, &[ty_si, loaded[i], samplers[i]]);
            s.op(87, &[ty_vec4, texs[i], loaded[i], uv]);
        }
        s.op(129, &[ty_vec4, sum01, texs[0], texs[1]]);
        s.op(129, &[ty_vec4, sum012, sum01, texs[2]]);
        s.op(62, &[v_out, sum012]);
        s.op(253, &[]);
        s.op(56, &[]);

        let sp = link_spirv_general(&passthrough_vs(), "main", &s.finish(), "main").unwrap();
        assert_eq!(sp.samplers.len(), 3);
        let got: Vec<(u32, u32, u32, u32, bool, SamplerKind)> = sp
            .samplers
            .iter()
            .map(|x| {
                (
                    x.img_set,
                    x.img_binding,
                    x.smp_set,
                    x.smp_binding,
                    x.has_sampler,
                    x.kind,
                )
            })
            .collect();
        let expected: Vec<_> = bindings
            .iter()
            .map(|&b| (0, b, 0, b, true, SamplerKind::Tex2D))
            .collect();
        assert_eq!(got, expected);
    }
}

// ============================================================================
// 2. P0-9: Non-square matrices (PPSSPP 3D VS with vec4 * mat3x4 + all shapes +
//    ColMajor vs RowMajor + MatrixStride + dynamic bone array)
// ============================================================================

#[test]
fn ppsspp_3d_vertex_shader_ubo_mat3x4_and_dynamic_bones() {
    // Mirrors PPSSPP UB_VS_FS_Base:
    //   mat4 u_proj      @ offset 0   (64 bytes)
    //   mat3x4 u_view    @ offset 64  (48 bytes, ColMajor, MatrixStride 16)
    //   mat3x4 u_world   @ offset 112 (48 bytes, ColMajor, MatrixStride 16)
    //   mat3x4 u_texmtx  @ offset 160 (48 bytes, ColMajor, MatrixStride 16)
    //   mat3x4 u_bone[8] @ offset 208 (ArrayStride 48 -> 384 bytes; total 592 bytes = 37 vec4)
    let mut s = Spv::new();
    let main_id = s.id();
    let ty_void = s.id();
    let ty_fn = s.id();
    let ty_f32 = s.id();
    let ty_i32 = s.id();
    let ty_u32 = s.id();
    let ty_vec3 = s.id();
    let ty_vec4 = s.id();
    let ty_mat4 = s.id();
    let ty_mat3x4 = s.id();
    let c_8 = s.id();
    let ty_bone_arr = s.id();
    let ty_ubo_st = s.id();
    let ty_ptr_ubo = s.id();
    let ty_ptr_mat4 = s.id();
    let ty_ptr_mat3x4 = s.id();
    let ty_ptr_in = s.id();
    let ty_ptr_out = s.id();
    let v_ubo = s.id();
    let v_in = s.id();
    let v_pos = s.id();
    let v_out = s.id();
    let c_0 = s.id();
    let c_1 = s.id();
    let c_2 = s.id();
    let c_3 = s.id();
    let c_4 = s.id();
    let c_f1 = s.id();
    let lbl = s.id();

    s.op(17, &[1]);
    s.op(14, &[0, 1]);
    s.op_str(15, &[0, main_id], "main", &[v_in, v_pos, v_out]);
    s.op(71, &[v_in, 30, 0]);
    s.op(71, &[v_pos, 11, 0]);
    s.op(71, &[v_out, 30, 0]);
    s.op(71, &[v_ubo, 34, 0]);
    s.op(71, &[v_ubo, 33, 0]);
    s.op(71, &[ty_ubo_st, 2]); // Block
    s.op(71, &[ty_bone_arr, 6, 48]); // ArrayStride 48
    // Member decorations:
    for (m, off) in [(0, 0), (1, 64), (2, 112), (3, 160), (4, 208)] {
        s.op(72, &[ty_ubo_st, m, 35, off]); // Offset
        s.op(72, &[ty_ubo_st, m, 5]); // ColMajor
        s.op(72, &[ty_ubo_st, m, 7, 16]); // MatrixStride 16
    }

    s.op(19, &[ty_void]);
    s.op(33, &[ty_fn, ty_void]);
    s.op(22, &[ty_f32, 32]);
    s.op(21, &[ty_i32, 32, 1]);
    s.op(21, &[ty_u32, 32, 0]);
    s.op(23, &[ty_vec3, ty_f32, 3]);
    s.op(23, &[ty_vec4, ty_f32, 4]);
    s.op(24, &[ty_mat4, ty_vec4, 4]);
    s.op(24, &[ty_mat3x4, ty_vec4, 3]);
    s.op(43, &[ty_u32, c_8, 8]);
    s.op(28, &[ty_bone_arr, ty_mat3x4, c_8]);
    s.op(
        30,
        &[
            ty_ubo_st,
            ty_mat4,
            ty_mat3x4,
            ty_mat3x4,
            ty_mat3x4,
            ty_bone_arr,
        ],
    );
    s.op(32, &[ty_ptr_ubo, 2, ty_ubo_st]);
    s.op(32, &[ty_ptr_mat4, 2, ty_mat4]);
    s.op(32, &[ty_ptr_mat3x4, 2, ty_mat3x4]);
    s.op(32, &[ty_ptr_in, 1, ty_vec4]);
    s.op(32, &[ty_ptr_out, 3, ty_vec4]);
    s.op(59, &[ty_ptr_ubo, v_ubo, 2]);
    s.op(59, &[ty_ptr_in, v_in, 1]);
    s.op(59, &[ty_ptr_out, v_pos, 3]);
    s.op(59, &[ty_ptr_out, v_out, 3]);
    s.op(43, &[ty_i32, c_0, 0]);
    s.op(43, &[ty_i32, c_1, 1]);
    s.op(43, &[ty_i32, c_2, 2]);
    s.op(43, &[ty_i32, c_3, 3]);
    s.op(43, &[ty_i32, c_4, 4]);
    s.op(43, &[ty_f32, c_f1, 1.0f32.to_bits()]);

    s.op(54, &[ty_void, main_id, 0, ty_fn]);
    s.op(248, &[lbl]);
    let in_v = s.id();
    let in_w = s.id();
    let bone_idx = s.id();
    let p_bone = s.id();
    let m_bone = s.id();
    let skinned = s.id();
    let sk4 = s.id();
    let p_world = s.id();
    let m_world = s.id();
    let world_p = s.id();
    let world4 = s.id();
    let p_view = s.id();
    let m_view = s.id();
    let view_p = s.id();
    let view4 = s.id();
    let p_proj = s.id();
    let m_proj = s.id();
    let clip = s.id();
    let p_tex = s.id();
    let m_tex = s.id();
    let tex_p = s.id();
    let out4 = s.id();
    let sk_x = s.id();
    let sk_y = s.id();
    let sk_z = s.id();
    let wp_x = s.id();
    let wp_y = s.id();
    let wp_z = s.id();
    let vp_x = s.id();
    let vp_y = s.id();
    let vp_z = s.id();
    let tp_x = s.id();
    let tp_y = s.id();
    let tp_z = s.id();

    s.op(61, &[ty_vec4, in_v, v_in]);
    s.op(81, &[ty_f32, in_w, in_v, 3]);
    s.op(110, &[ty_i32, bone_idx, in_w]); // ConvertFToS
    // Dynamic bone matrix load + vec4 * mat3x4 -> vec3
    s.op(65, &[ty_ptr_mat3x4, p_bone, v_ubo, c_4, bone_idx]);
    s.op(61, &[ty_mat3x4, m_bone, p_bone]);
    s.op(144, &[ty_vec3, skinned, in_v, m_bone]);
    s.op(81, &[ty_f32, sk_x, skinned, 0]);
    s.op(81, &[ty_f32, sk_y, skinned, 1]);
    s.op(81, &[ty_f32, sk_z, skinned, 2]);
    s.op(80, &[ty_vec4, sk4, sk_x, sk_y, sk_z, c_f1]);
    // world
    s.op(65, &[ty_ptr_mat3x4, p_world, v_ubo, c_2]);
    s.op(61, &[ty_mat3x4, m_world, p_world]);
    s.op(144, &[ty_vec3, world_p, sk4, m_world]);
    s.op(81, &[ty_f32, wp_x, world_p, 0]);
    s.op(81, &[ty_f32, wp_y, world_p, 1]);
    s.op(81, &[ty_f32, wp_z, world_p, 2]);
    s.op(80, &[ty_vec4, world4, wp_x, wp_y, wp_z, c_f1]);
    // view
    s.op(65, &[ty_ptr_mat3x4, p_view, v_ubo, c_1]);
    s.op(61, &[ty_mat3x4, m_view, p_view]);
    s.op(144, &[ty_vec3, view_p, world4, m_view]);
    s.op(81, &[ty_f32, vp_x, view_p, 0]);
    s.op(81, &[ty_f32, vp_y, view_p, 1]);
    s.op(81, &[ty_f32, vp_z, view_p, 2]);
    s.op(80, &[ty_vec4, view4, vp_x, vp_y, vp_z, c_f1]);
    // proj * view4
    s.op(65, &[ty_ptr_mat4, p_proj, v_ubo, c_0]);
    s.op(61, &[ty_mat4, m_proj, p_proj]);
    s.op(145, &[ty_vec4, clip, m_proj, view4]);
    // texmtx
    s.op(65, &[ty_ptr_mat3x4, p_tex, v_ubo, c_3]);
    s.op(61, &[ty_mat3x4, m_tex, p_tex]);
    s.op(144, &[ty_vec3, tex_p, in_v, m_tex]);
    s.op(81, &[ty_f32, tp_x, tex_p, 0]);
    s.op(81, &[ty_f32, tp_y, tex_p, 1]);
    s.op(81, &[ty_f32, tp_z, tex_p, 2]);
    s.op(80, &[ty_vec4, out4, tp_x, tp_y, tp_z, c_f1]);

    s.op(62, &[v_pos, clip]);
    s.op(62, &[v_out, out4]);
    s.op(253, &[]);
    s.op(56, &[]);

    let sp = link_spirv_general(&s.finish(), "main", &passthrough_fs(), "main").unwrap();
    assert_source!(!sp.vertex_glsl.contains("mat3x4"));
    assert_source!(sp.vertex_glsl.contains("struct _M3x4"));
    assert_source!(sp.vertex_glsl.contains("dot("));
    assert!(!sp.uniform_copies.is_empty());
}

#[test]
fn nonsquare_matrices_all_shapes_row_major_and_ops() {
    // Tests RowMajor mat3x4 (4 vec4 slots = 64 bytes), ColMajor mat4x3, mat2x3,
    // mat2x4, mat3x2 (MatrixStride 8), mat4x2, plus OpMatrixTimesVector,
    // OpMatrixTimesMatrix, OpMatrixTimesScalar, OpTranspose, OpOuterProduct,
    // OpCompositeConstruct/Extract/Insert, and local non-square OpAccessChain.
    let mut s = Spv::new();
    let main_id = s.id();
    let ty_void = s.id();
    let ty_fn = s.id();
    let ty_f32 = s.id();
    let ty_i32 = s.id();
    let ty_v2 = s.id();
    let ty_v3 = s.id();
    let ty_v4 = s.id();
    let ty_m3 = s.id();
    let ty_m3x4 = s.id();
    let ty_m4x3 = s.id();
    let ty_m2x3 = s.id();
    let ty_m2x4 = s.id();
    let ty_m3x2 = s.id();
    let ty_m4x2 = s.id();
    let ty_ubo_st = s.id();
    let ty_ptr_ubo = s.id();
    let ty_ptr_m3x4 = s.id();
    let ty_ptr_m4x3 = s.id();
    let ty_ptr_m2x3 = s.id();
    let ty_ptr_m2x4 = s.id();
    let ty_ptr_m3x2 = s.id();
    let ty_ptr_m4x2 = s.id();
    let ty_ptr_fn_m3x4 = s.id();
    let ty_ptr_fn_v4 = s.id();
    let ty_ptr_in = s.id();
    let ty_ptr_out = s.id();
    let v_ubo = s.id();
    let v_in = s.id();
    let v_out = s.id();
    let c_0 = s.id();
    let c_1 = s.id();
    let c_2 = s.id();
    let c_3 = s.id();
    let c_4 = s.id();
    let c_5 = s.id();
    let c_half = s.id();
    let lbl = s.id();
    let l_mat = s.id();

    s.op(17, &[1]);
    s.op(14, &[0, 1]);
    s.op_str(15, &[4, main_id], "main", &[v_in, v_out]);
    s.op(16, &[main_id, 7]);
    s.op(71, &[v_in, 30, 0]);
    s.op(71, &[v_out, 30, 0]);
    s.op(71, &[v_ubo, 34, 0]);
    s.op(71, &[v_ubo, 33, 0]);
    s.op(71, &[ty_ubo_st, 2]); // Block

    // Member 0: RowMajor mat3x4 @ offset 0, MatrixStride 16 (4 rows * 16 = 64 bytes)
    s.op(72, &[ty_ubo_st, 0, 35, 0]);
    s.op(72, &[ty_ubo_st, 0, 4]); // RowMajor!
    s.op(72, &[ty_ubo_st, 0, 7, 16]);
    // Member 1: ColMajor mat4x3 @ offset 64, MatrixStride 16 (4 cols * 16 = 64 bytes)
    s.op(72, &[ty_ubo_st, 1, 35, 64]);
    s.op(72, &[ty_ubo_st, 1, 5]); // ColMajor
    s.op(72, &[ty_ubo_st, 1, 7, 16]);
    // Member 2: ColMajor mat2x3 @ offset 128, MatrixStride 16 (32 bytes)
    s.op(72, &[ty_ubo_st, 2, 35, 128]);
    s.op(72, &[ty_ubo_st, 2, 5]);
    s.op(72, &[ty_ubo_st, 2, 7, 16]);
    // Member 3: ColMajor mat2x4 @ offset 160, MatrixStride 16 (32 bytes)
    s.op(72, &[ty_ubo_st, 3, 35, 160]);
    s.op(72, &[ty_ubo_st, 3, 5]);
    s.op(72, &[ty_ubo_st, 3, 7, 16]);
    // Member 4: ColMajor mat3x2 @ offset 192, MatrixStride 8 (24 bytes packed!)
    s.op(72, &[ty_ubo_st, 4, 35, 192]);
    s.op(72, &[ty_ubo_st, 4, 5]);
    s.op(72, &[ty_ubo_st, 4, 7, 8]);
    // Member 5: ColMajor mat4x2 @ offset 224, MatrixStride 16 (64 bytes)
    s.op(72, &[ty_ubo_st, 5, 35, 224]);
    s.op(72, &[ty_ubo_st, 5, 5]);
    s.op(72, &[ty_ubo_st, 5, 7, 16]);

    s.op(19, &[ty_void]);
    s.op(33, &[ty_fn, ty_void]);
    s.op(22, &[ty_f32, 32]);
    s.op(21, &[ty_i32, 32, 1]);
    s.op(23, &[ty_v2, ty_f32, 2]);
    s.op(23, &[ty_v3, ty_f32, 3]);
    s.op(23, &[ty_v4, ty_f32, 4]);
    s.op(24, &[ty_m3, ty_v3, 3]);
    s.op(24, &[ty_m3x4, ty_v4, 3]);
    s.op(24, &[ty_m4x3, ty_v3, 4]);
    s.op(24, &[ty_m2x3, ty_v3, 2]);
    s.op(24, &[ty_m2x4, ty_v4, 2]);
    s.op(24, &[ty_m3x2, ty_v2, 3]);
    s.op(24, &[ty_m4x2, ty_v2, 4]);
    s.op(
        30,
        &[
            ty_ubo_st, ty_m3x4, ty_m4x3, ty_m2x3, ty_m2x4, ty_m3x2, ty_m4x2,
        ],
    );
    s.op(32, &[ty_ptr_ubo, 2, ty_ubo_st]);
    s.op(32, &[ty_ptr_m3x4, 2, ty_m3x4]);
    s.op(32, &[ty_ptr_m4x3, 2, ty_m4x3]);
    s.op(32, &[ty_ptr_m2x3, 2, ty_m2x3]);
    s.op(32, &[ty_ptr_m2x4, 2, ty_m2x4]);
    s.op(32, &[ty_ptr_m3x2, 2, ty_m3x2]);
    s.op(32, &[ty_ptr_m4x2, 2, ty_m4x2]);
    s.op(32, &[ty_ptr_fn_m3x4, 7, ty_m3x4]);
    s.op(32, &[ty_ptr_fn_v4, 7, ty_v4]);
    s.op(32, &[ty_ptr_in, 1, ty_v4]);
    s.op(32, &[ty_ptr_out, 3, ty_v4]);
    s.op(59, &[ty_ptr_ubo, v_ubo, 2]);
    s.op(59, &[ty_ptr_in, v_in, 1]);
    s.op(59, &[ty_ptr_out, v_out, 3]);
    for (cid, val) in [(c_0, 0), (c_1, 1), (c_2, 2), (c_3, 3), (c_4, 4), (c_5, 5)] {
        s.op(43, &[ty_i32, cid, val]);
    }
    s.op(43, &[ty_f32, c_half, 0.5f32.to_bits()]);

    s.op(54, &[ty_void, main_id, 0, ty_fn]);
    s.op(248, &[lbl]);
    s.op(59, &[ty_ptr_fn_m3x4, l_mat, 7]); // Function local mat3x4

    let in_v = s.id();
    let v2 = s.id();
    let v3 = s.id();
    s.op(61, &[ty_v4, in_v, v_in]);
    s.op(79, &[ty_v2, v2, in_v, in_v, 0, 1]);
    s.op(79, &[ty_v3, v3, in_v, in_v, 0, 1, 2]);

    // Load all 6 non-square shapes from UBO
    let (p0, m0) = (s.id(), s.id());
    let (p1, m1) = (s.id(), s.id());
    let (p2, m2) = (s.id(), s.id());
    let (p3, m3) = (s.id(), s.id());
    let (p4, m4) = (s.id(), s.id());
    let (p5, m5) = (s.id(), s.id());
    s.op(65, &[ty_ptr_m3x4, p0, v_ubo, c_0]);
    s.op(61, &[ty_m3x4, m0, p0]);
    s.op(65, &[ty_ptr_m4x3, p1, v_ubo, c_1]);
    s.op(61, &[ty_m4x3, m1, p1]);
    s.op(65, &[ty_ptr_m2x3, p2, v_ubo, c_2]);
    s.op(61, &[ty_m2x3, m2, p2]);
    s.op(65, &[ty_ptr_m2x4, p3, v_ubo, c_3]);
    s.op(61, &[ty_m2x4, m3, p3]);
    s.op(65, &[ty_ptr_m3x2, p4, v_ubo, c_4]);
    s.op(61, &[ty_m3x2, m4, p4]);
    s.op(65, &[ty_ptr_m4x2, p5, v_ubo, c_5]);
    s.op(61, &[ty_m4x2, m5, p5]);

    // Store to local mat3x4, OpAccessChain column 1, OpLoad it, OpCompositeInsert col 0
    let p_col1 = s.id();
    let col1 = s.id();
    let m0_ins = s.id();
    let m0_scaled = s.id();
    s.op(62, &[l_mat, m0]);
    s.op(65, &[ty_ptr_fn_v4, p_col1, l_mat, c_1]);
    s.op(61, &[ty_v4, col1, p_col1]);
    s.op(82, &[ty_m3x4, m0_ins, col1, m0, 0]);
    s.op(143, &[ty_m3x4, m0_scaled, m0_ins, c_half]); // OpMatrixTimesScalar

    // OpMatrixTimesMatrix: mat4x3 (4 cols of vec3) * mat3x4 (3 cols of vec4) -> mat3 (3 cols of vec3)!
    let prod_m3 = s.id();
    let r_v3_a = s.id();
    s.op(146, &[ty_m3, prod_m3, m1, m0_scaled]);
    s.op(145, &[ty_v3, r_v3_a, prod_m3, v3]);

    // OpTranspose: mat3x4 -> mat4x3, OpMatrixTimesVector: mat4x3 * vec4 -> vec3
    let tr_m4x3 = s.id();
    let r_v3_b = s.id();
    s.op(84, &[ty_m4x3, tr_m4x3, m0]);
    s.op(145, &[ty_v3, r_v3_b, tr_m4x3, in_v]);

    // OpMatrixTimesVector on mat2x4 * vec2 -> vec4, mat2x3 * vec2 -> vec3
    let r_v4_a = s.id();
    let r_v3_c = s.id();
    s.op(145, &[ty_v4, r_v4_a, m3, v2]);
    s.op(145, &[ty_v3, r_v3_c, m2, v2]);

    // OpVectorTimesMatrix on vec2 * mat3x2 -> vec3, vec2 * mat4x2 -> vec4
    let r_v3_d = s.id();
    let r_v4_b = s.id();
    s.op(144, &[ty_v3, r_v3_d, v2, m4]);
    s.op(144, &[ty_v4, r_v4_b, v2, m5]);

    // OpOuterProduct: vec4 x vec3 -> mat3x4, then extract col 2
    let op_mat = s.id();
    let op_col2 = s.id();
    s.op(147, &[ty_m3x4, op_mat, in_v, v3]);
    s.op(81, &[ty_v4, op_col2, op_mat, 2]);

    // Combine all results into v_out so nothing is DCE'd
    let sum3_1 = s.id();
    let sum3_2 = s.id();
    let sum3_3 = s.id();
    let sum3_x = s.id();
    let sum3_y = s.id();
    let sum3_z = s.id();
    let sum3_v4 = s.id();
    let sum4_1 = s.id();
    let sum4_2 = s.id();
    let final_v4 = s.id();
    s.op(129, &[ty_v3, sum3_1, r_v3_a, r_v3_b]);
    s.op(129, &[ty_v3, sum3_2, r_v3_c, r_v3_d]);
    s.op(129, &[ty_v3, sum3_3, sum3_1, sum3_2]);
    s.op(81, &[ty_f32, sum3_x, sum3_3, 0]);
    s.op(81, &[ty_f32, sum3_y, sum3_3, 1]);
    s.op(81, &[ty_f32, sum3_z, sum3_3, 2]);
    s.op(80, &[ty_v4, sum3_v4, sum3_x, sum3_y, sum3_z, c_half]);
    s.op(129, &[ty_v4, sum4_1, r_v4_a, r_v4_b]);
    s.op(129, &[ty_v4, sum4_2, sum4_1, op_col2]);
    s.op(129, &[ty_v4, final_v4, sum4_2, sum3_v4]);
    s.op(62, &[v_out, final_v4]);
    s.op(253, &[]);
    s.op(56, &[]);

    let sp = link_spirv_general(&passthrough_vs(), "main", &s.finish(), "main").unwrap();
    // RowMajor mat3x4 at offset 0 must gather columns across rows 0..3 (offsets 0, 16, 32, 48).
    assert_source!(
        sp.fragment_glsl
            .contains("vec4(_u0_0[0].x, _u0_0[1].x, _u0_0[2].x, _u0_0[3].x)"),
        "expected RowMajor mat3x4 col0 gather, got:\n{}",
        sp.fragment_glsl
    );
    // ColMajor mat3x2 at offset 192 (vec4 slot 12) with MatrixStride 8 packs col0=.xy, col1=.zw, col2=slot13.xy.
    assert_source!(
        sp.fragment_glsl
            .contains("_M3x2(_u0_0[12].xy, _u0_0[12].zw, _u0_0[13].xy)"),
        "expected MatrixStride 8 mat3x2 layout, got:\n{}",
        sp.fragment_glsl
    );
    for shape in ["_M3x4", "_M4x3", "_M2x3", "_M2x4", "_M3x2", "_M4x2"] {
        assert_source!(
            sp.fragment_glsl.contains(&format!("struct {shape}")),
            "missing {shape}"
        );
    }
}

// ============================================================================
// 3. P0-10: OpPhi (short-circuit &&/||, nested ?:, loop induction + parallel swap)
// ============================================================================

#[test]
fn spirv_opphi_short_circuit_and_loop_parallel_swap() {
    let mut s = Spv::new();
    let main_id = s.id();
    let ty_void = s.id();
    let ty_fn = s.id();
    let ty_bool = s.id();
    let ty_f32 = s.id();
    let ty_i32 = s.id();
    let ty_vec4 = s.id();
    let ty_ptr_in = s.id();
    let ty_ptr_out = s.id();
    let v_in = s.id();
    let v_out = s.id();
    let c_false = s.id();
    let c_0 = s.id();
    let c_1 = s.id();
    let c_4 = s.id();
    let c_f0 = s.id();
    let c_f1 = s.id();
    let c_f2 = s.id();

    let lbl_entry = s.id();
    let lbl_rhs = s.id();
    let lbl_and_merge = s.id();
    let lbl_loop_hdr = s.id();
    let lbl_loop_body = s.id();
    let lbl_loop_cont = s.id();
    let lbl_loop_merge = s.id();

    s.op(17, &[1]);
    s.op(14, &[0, 1]);
    s.op_str(15, &[4, main_id], "main", &[v_in, v_out]);
    s.op(16, &[main_id, 7]);
    s.op(71, &[v_in, 30, 0]);
    s.op(71, &[v_out, 30, 0]);

    s.op(19, &[ty_void]);
    s.op(33, &[ty_fn, ty_void]);
    s.op(20, &[ty_bool]);
    s.op(22, &[ty_f32, 32]);
    s.op(21, &[ty_i32, 32, 1]);
    s.op(23, &[ty_vec4, ty_f32, 4]);
    s.op(32, &[ty_ptr_in, 1, ty_vec4]);
    s.op(32, &[ty_ptr_out, 3, ty_vec4]);
    s.op(59, &[ty_ptr_in, v_in, 1]);
    s.op(59, &[ty_ptr_out, v_out, 3]);
    s.op(42, &[ty_bool, c_false]);
    s.op(43, &[ty_i32, c_0, 0]);
    s.op(43, &[ty_i32, c_1, 1]);
    s.op(43, &[ty_i32, c_4, 4]);
    s.op(43, &[ty_f32, c_f0, 0.0f32.to_bits()]);
    s.op(43, &[ty_f32, c_f1, 1.0f32.to_bits()]);
    s.op(43, &[ty_f32, c_f2, 2.0f32.to_bits()]);

    let in_v = s.id();
    let vx = s.id();
    let vy = s.id();
    let cond_a = s.id();
    let cond_b = s.id();
    let phi_and = s.id();
    let phi_i = s.id();
    let phi_a = s.id();
    let phi_b = s.id();
    let loop_cmp = s.id();
    let i_next = s.id();
    let sel_f = s.id();
    let out_v = s.id();

    s.op(54, &[ty_void, main_id, 0, ty_fn]);
    // Entry: short-circuit `(vx > 0.0) && (vy > 0.0)`
    s.op(248, &[lbl_entry]);
    s.op(61, &[ty_vec4, in_v, v_in]);
    s.op(81, &[ty_f32, vx, in_v, 0]);
    s.op(81, &[ty_f32, vy, in_v, 1]);
    s.op(186, &[ty_bool, cond_a, vx, c_f0]); // FOrdGreaterThan
    s.op(247, &[lbl_and_merge, 0]); // OpSelectionMerge
    s.op(250, &[cond_a, lbl_rhs, lbl_and_merge]);

    s.op(248, &[lbl_rhs]);
    s.op(186, &[ty_bool, cond_b, vy, c_f0]);
    s.op(249, &[lbl_and_merge]);

    s.op(248, &[lbl_and_merge]);
    s.op(
        245,
        &[ty_bool, phi_and, c_false, lbl_entry, cond_b, lbl_rhs],
    );
    s.op(249, &[lbl_loop_hdr]);

    // Loop header with induction phi_i + parallel swap (phi_a <-> phi_b) and direct BrCond!
    s.op(248, &[lbl_loop_hdr]);
    s.op(
        245,
        &[ty_i32, phi_i, c_0, lbl_and_merge, i_next, lbl_loop_cont],
    );
    s.op(
        245,
        &[ty_f32, phi_a, vx, lbl_and_merge, phi_b, lbl_loop_cont],
    );
    s.op(
        245,
        &[ty_f32, phi_b, vy, lbl_and_merge, phi_a, lbl_loop_cont],
    );
    s.op(177, &[ty_bool, loop_cmp, phi_i, c_4]); // SLessThan
    s.op(246, &[lbl_loop_merge, lbl_loop_cont, 0]); // OpLoopMerge
    s.op(250, &[loop_cmp, lbl_loop_body, lbl_loop_merge]);

    s.op(248, &[lbl_loop_body]);
    s.op(249, &[lbl_loop_cont]);

    s.op(248, &[lbl_loop_cont]);
    s.op(128, &[ty_i32, i_next, phi_i, c_1]);
    s.op(249, &[lbl_loop_hdr]);

    s.op(248, &[lbl_loop_merge]);
    s.op(169, &[ty_f32, sel_f, phi_and, c_f1, c_f2]);
    s.op(80, &[ty_vec4, out_v, phi_a, phi_b, sel_f, c_f1]);
    s.op(62, &[v_out, out_v]);
    s.op(253, &[]);
    s.op(56, &[]);

    let sp = link_spirv_general(&passthrough_vs(), "main", &s.finish(), "main").unwrap();
    // Parallel copy swap on back-edge MUST allocate temporary `_pt` variables!
    assert_source!(
        sp.fragment_glsl.contains("_pt"),
        "expected parallel-copy temp for swapped OpPhi pair, got:\n{}",
        sp.fragment_glsl
    );
    // Short-circuit false edge must emit `else` setting phi to false!
    assert_source!(
        sp.fragment_glsl.contains("} else {\n"),
        "expected else branch for short-circuit OpPhi edge, got:\n{}",
        sp.fragment_glsl
    );
}

// ============================================================================
// 4. P0-11 & P1-6: OpImageSampleProjImplicitLod (91), ExplicitLod (92), Bias (0x1)
// ============================================================================

#[test]
fn spirv_projective_sampling_and_lod_bias() {
    let mut s = Spv::new();
    let main_id = s.id();
    let ty_void = s.id();
    let ty_fn = s.id();
    let ty_f32 = s.id();
    let ty_vec2 = s.id();
    let ty_vec3 = s.id();
    let ty_vec4 = s.id();
    let ty_img2d = s.id();
    let ty_si2d = s.id();
    let ty_ptr_uc = s.id();
    let ty_ptr_in = s.id();
    let ty_ptr_out = s.id();
    let v_in = s.id();
    let v_out = s.id();
    let v_tex = s.id();
    let c_bias = s.id();
    let c_lod = s.id();
    let lbl = s.id();

    s.op(17, &[1]);
    s.op(14, &[0, 1]);
    s.op_str(15, &[4, main_id], "main", &[v_in, v_out]);
    s.op(16, &[main_id, 7]);
    s.op(71, &[v_in, 30, 0]);
    s.op(71, &[v_out, 30, 0]);
    s.op(71, &[v_tex, 34, 0]);
    s.op(71, &[v_tex, 33, 0]);

    s.op(19, &[ty_void]);
    s.op(33, &[ty_fn, ty_void]);
    s.op(22, &[ty_f32, 32]);
    s.op(23, &[ty_vec2, ty_f32, 2]);
    s.op(23, &[ty_vec3, ty_f32, 3]);
    s.op(23, &[ty_vec4, ty_f32, 4]);
    s.op(25, &[ty_img2d, ty_f32, 1, 0, 0, 0, 1, 0]);
    s.op(27, &[ty_si2d, ty_img2d]);
    s.op(32, &[ty_ptr_uc, 0, ty_si2d]);
    s.op(32, &[ty_ptr_in, 1, ty_vec4]);
    s.op(32, &[ty_ptr_out, 3, ty_vec4]);
    s.op(59, &[ty_ptr_uc, v_tex, 0]);
    s.op(59, &[ty_ptr_in, v_in, 1]);
    s.op(59, &[ty_ptr_out, v_out, 3]);
    s.op(43, &[ty_f32, c_bias, (-0.5f32).to_bits()]);
    s.op(43, &[ty_f32, c_lod, 1.0f32.to_bits()]);

    let in_v = s.id();
    let uv2 = s.id();
    let uv3 = s.id();
    let si = s.id();
    let t_bias = s.id();
    let t_proj3 = s.id();
    let t_proj4_bias = s.id();
    let t_proj_lod = s.id();
    let dx = s.id();
    let dy = s.id();
    let t_proj_grad = s.id();
    let s1 = s.id();
    let s2 = s.id();
    let s3 = s.id();
    let s4 = s.id();

    s.op(54, &[ty_void, main_id, 0, ty_fn]);
    s.op(248, &[lbl]);
    s.op(61, &[ty_vec4, in_v, v_in]);
    s.op(79, &[ty_vec2, uv2, in_v, in_v, 0, 1]);
    s.op(79, &[ty_vec3, uv3, in_v, in_v, 0, 1, 2]);
    s.op(61, &[ty_si2d, si, v_tex]);
    // OpImageSampleImplicitLod (87) with Bias (0x1)
    s.op(87, &[ty_vec4, t_bias, si, uv2, 0x1, c_bias]);
    // OpImageSampleProjImplicitLod (91) with vec3 (xy / z)
    s.op(91, &[ty_vec4, t_proj3, si, uv3]);
    // The same with vec4 and Bias (0x1). What is behind the divisor is not used.
    s.op(91, &[ty_vec4, t_proj4_bias, si, in_v, 0x1, c_bias]);
    // OpImageSampleProjExplicitLod (92) with Lod (0x2)
    s.op(92, &[ty_vec4, t_proj_lod, si, uv3, 0x2, c_lod]);
    // OpImageSampleProjExplicitLod (92) with Grad (0x4)
    s.op(207, &[ty_vec2, dx, uv2]);
    s.op(208, &[ty_vec2, dy, uv2]);
    s.op(92, &[ty_vec4, t_proj_grad, si, uv3, 0x4, dx, dy]);

    s.op(129, &[ty_vec4, s1, t_bias, t_proj3]);
    s.op(129, &[ty_vec4, s2, s1, t_proj4_bias]);
    s.op(129, &[ty_vec4, s3, s2, t_proj_lod]);
    s.op(129, &[ty_vec4, s4, s3, t_proj_grad]);
    s.op(62, &[v_out, s4]);
    s.op(253, &[]);
    s.op(56, &[]);

    let sp = link_spirv_general(&passthrough_vs(), "main", &s.finish(), "main").unwrap();
    assert_source!(sp.fragment_glsl.contains(".xy / ("));
    assert_source!(sp.fragment_glsl.contains(".z"));
    assert_source!(!sp.fragment_glsl.contains(".w"));
    assert_source!(sp.fragment_glsl.contains("textureLod("));
    assert_source!(sp.fragment_glsl.contains("textureGrad("));
    assert_source!(sp.fragment_glsl.contains("(-0.5)"));
}

// ============================================================================
// 5. P0-12: BuiltIn 22 (FragDepth) + DepthUnchanged (OpExecutionMode ... 16)
// ============================================================================

fn build_frag_depth_shader(
    depth_unchanged: bool,
    from_frag_coord_z: bool,
    via_composite_extract: bool,
) -> Vec<u32> {
    let mut s = Spv::new();
    let main_id = s.id();
    let ty_void = s.id();
    let ty_fn = s.id();
    let ty_bool = s.id();
    let ty_f32 = s.id();
    let ty_u32 = s.id();
    let ty_vec4 = s.id();
    let ty_ptr_in_v4 = s.id();
    let ty_ptr_in_f = s.id();
    let ty_ptr_out_v4 = s.id();
    let ty_ptr_out_f = s.id();
    let v_in = s.id();
    let v_fc = s.id();
    let v_out = s.id();
    let v_depth = s.id();
    let c_2 = s.id();
    let c_half = s.id();
    let lbl_entry = s.id();
    let lbl_kill = s.id();
    let lbl_keep = s.id();

    s.op(17, &[1]);
    s.op(14, &[0, 1]);
    s.op_str(15, &[4, main_id], "main", &[v_in, v_fc, v_out, v_depth]);
    s.op(16, &[main_id, 7]); // OriginUpperLeft
    s.op(16, &[main_id, 12]); // DepthReplacing
    if depth_unchanged {
        s.op(16, &[main_id, 16]); // DepthUnchanged (SPIR-V ExecutionMode 16)
    }
    s.op(71, &[v_in, 30, 0]);
    s.op(71, &[v_fc, 11, 15]); // BuiltIn FragCoord
    s.op(71, &[v_out, 30, 0]);
    s.op(71, &[v_depth, 11, 22]); // BuiltIn FragDepth

    s.op(19, &[ty_void]);
    s.op(33, &[ty_fn, ty_void]);
    s.op(20, &[ty_bool]);
    s.op(22, &[ty_f32, 32]);
    s.op(21, &[ty_u32, 32, 0]);
    s.op(23, &[ty_vec4, ty_f32, 4]);
    s.op(32, &[ty_ptr_in_v4, 1, ty_vec4]);
    s.op(32, &[ty_ptr_in_f, 1, ty_f32]);
    s.op(32, &[ty_ptr_out_v4, 3, ty_vec4]);
    s.op(32, &[ty_ptr_out_f, 3, ty_f32]);
    s.op(59, &[ty_ptr_in_v4, v_in, 1]);
    s.op(59, &[ty_ptr_in_v4, v_fc, 1]);
    s.op(59, &[ty_ptr_out_v4, v_out, 3]);
    s.op(59, &[ty_ptr_out_f, v_depth, 3]);
    s.op(43, &[ty_u32, c_2, 2]);
    s.op(43, &[ty_f32, c_half, 0.5f32.to_bits()]);

    let in_v = s.id();
    let alpha = s.id();
    let cond = s.id();

    s.op(54, &[ty_void, main_id, 0, ty_fn]);
    s.op(248, &[lbl_entry]);
    s.op(61, &[ty_vec4, in_v, v_in]);
    s.op(81, &[ty_f32, alpha, in_v, 3]);
    s.op(184, &[ty_bool, cond, alpha, c_half]); // FOrdLessThan
    s.op(247, &[lbl_keep, 0]);
    s.op(250, &[cond, lbl_kill, lbl_keep]);

    s.op(248, &[lbl_kill]);
    s.op(252, &[]); // OpKill (discard)

    s.op(248, &[lbl_keep]);
    let z_val = if from_frag_coord_z {
        if via_composite_extract {
            let fc_v = s.id();
            let z = s.id();
            s.op(61, &[ty_vec4, fc_v, v_fc]);
            s.op(81, &[ty_f32, z, fc_v, 2]);
            z
        } else {
            let p_z = s.id();
            let z = s.id();
            s.op(65, &[ty_ptr_in_f, p_z, v_fc, c_2]);
            s.op(61, &[ty_f32, z, p_z]);
            z
        }
    } else {
        let r = s.id();
        s.op(81, &[ty_f32, r, in_v, 0]);
        r
    };
    s.op(62, &[v_depth, z_val]);
    s.op(62, &[v_out, in_v]);
    s.op(253, &[]);
    s.op(56, &[]);
    s.finish()
}

#[test]
fn spirv_frag_depth_elided_only_for_depth_unchanged_frag_coord_z() {
    let vs = passthrough_vs();

    // PPSSPP discard workaround (AccessChain gl_FragCoord[2] + DepthUnchanged): elided!
    let sp1 = link_spirv_general(
        &vs,
        "main",
        &build_frag_depth_shader(true, true, false),
        "main",
    )
    .unwrap();
    assert!(sp1.program.may_discard());
    assert!(
        !sp1.program.writes_depth(),
        "gl_FragDepth = gl_FragCoord.z under DepthUnchanged must be elided"
    );
    assert_source!(!sp1.fragment_glsl.contains("gl_FragDepth ="));

    // Same via OpLoad + OpCompositeExtract 2: also elided!
    let sp2 = link_spirv_general(
        &vs,
        "main",
        &build_frag_depth_shader(true, true, true),
        "main",
    )
    .unwrap();
    assert!(sp2.program.may_discard());
    assert!(!sp2.program.writes_depth());
    assert_source!(!sp2.fragment_glsl.contains("gl_FragDepth ="));

    // Genuine gl_FragDepth = v.r (e.g. Draw2D depth decode): MUST emit gl_FragDepth write!
    let sp3 = link_spirv_general(
        &vs,
        "main",
        &build_frag_depth_shader(false, false, false),
        "main",
    )
    .unwrap();
    assert!(sp3.program.writes_depth());
    assert_source!(sp3.fragment_glsl.contains("gl_FragDepth ="));

    // Genuine gl_FragDepth = v.r even if DepthUnchanged is present: still emitted!
    let sp4 = link_spirv_general(
        &vs,
        "main",
        &build_frag_depth_shader(true, false, false),
        "main",
    )
    .unwrap();
    assert!(sp4.program.writes_depth());
    assert_source!(sp4.fragment_glsl.contains("gl_FragDepth ="));

    // Without DepthUnchanged, gl_FragDepth = gl_FragCoord.z is NOT elided.
    let sp5 = link_spirv_general(
        &vs,
        "main",
        &build_frag_depth_shader(false, true, false),
        "main",
    )
    .unwrap();
    assert!(sp5.program.writes_depth());
}

// ============================================================================
// 6. P1-1: OpImage (100) + texelFetch(sampler2DArray, ivec3, lod) + Array Bias/Lod
// ============================================================================

#[test]
fn spirv_opimage_and_texelfetch_sampler2darray() {
    let mut s = Spv::new();
    let main_id = s.id();
    let ty_void = s.id();
    let ty_fn = s.id();
    let ty_f32 = s.id();
    let ty_i32 = s.id();
    let ty_ivec3 = s.id();
    let ty_vec3 = s.id();
    let ty_vec4 = s.id();
    let ty_img_arr = s.id();
    let ty_si_arr = s.id();
    let ty_ptr_uc = s.id();
    let ty_ptr_in = s.id();
    let ty_ptr_out = s.id();
    let v_tex = s.id();
    let v_in = s.id();
    let v_out = s.id();
    let c_0 = s.id();
    let c_f_bias = s.id();
    let lbl = s.id();

    s.op(17, &[1]);
    s.op(14, &[0, 1]);
    s.op_str(15, &[4, main_id], "main", &[v_in, v_out]);
    s.op(16, &[main_id, 7]);
    s.op(71, &[v_in, 30, 0]);
    s.op(71, &[v_out, 30, 0]);
    s.op(71, &[v_tex, 34, 0]);
    s.op(71, &[v_tex, 33, 2]);

    s.op(19, &[ty_void]);
    s.op(33, &[ty_fn, ty_void]);
    s.op(22, &[ty_f32, 32]);
    s.op(21, &[ty_i32, 32, 1]);
    s.op(23, &[ty_ivec3, ty_i32, 3]);
    s.op(23, &[ty_vec3, ty_f32, 3]);
    s.op(23, &[ty_vec4, ty_f32, 4]);
    // OpTypeImage: Dim=2D (1), Depth=0, Arrayed=1, MS=0, Sampled=1, Format=0
    s.op(25, &[ty_img_arr, ty_f32, 1, 0, 1, 0, 1, 0]);
    s.op(27, &[ty_si_arr, ty_img_arr]);
    s.op(32, &[ty_ptr_uc, 0, ty_si_arr]);
    s.op(32, &[ty_ptr_in, 1, ty_vec4]);
    s.op(32, &[ty_ptr_out, 3, ty_vec4]);
    s.op(59, &[ty_ptr_uc, v_tex, 0]);
    s.op(59, &[ty_ptr_in, v_in, 1]);
    s.op(59, &[ty_ptr_out, v_out, 3]);
    s.op(43, &[ty_i32, c_0, 0]);
    s.op(43, &[ty_f32, c_f_bias, 0.25f32.to_bits()]);

    let in_v = s.id();
    let v3 = s.id();
    let iv3 = s.id();
    let si = s.id();
    let img = s.id();
    let fetched = s.id();
    let sampled_bias = s.id();
    let sum = s.id();

    s.op(54, &[ty_void, main_id, 0, ty_fn]);
    s.op(248, &[lbl]);
    s.op(61, &[ty_vec4, in_v, v_in]);
    s.op(79, &[ty_vec3, v3, in_v, in_v, 0, 1, 2]);
    s.op(110, &[ty_ivec3, iv3, v3]); // ConvertFToS
    s.op(61, &[ty_si_arr, si, v_tex]);
    // OpImage (100) unwraps SampledImage -> Image, then OpImageFetch with ivec3 + Lod 0
    s.op(100, &[ty_img_arr, img, si]);
    s.op(95, &[ty_vec4, fetched, img, iv3, 0x2, c_0]);
    // Also exercise texture(sampler2DArray, vec3, bias) on the same combined sampler
    s.op(87, &[ty_vec4, sampled_bias, si, v3, 0x1, c_f_bias]);
    s.op(129, &[ty_vec4, sum, fetched, sampled_bias]);
    s.op(62, &[v_out, sum]);
    s.op(253, &[]);
    s.op(56, &[]);

    let sp = link_spirv_general(&passthrough_vs(), "main", &s.finish(), "main").unwrap();
    assert_eq!(sp.samplers.len(), 2);
    assert!(
        sp.samplers
            .iter()
            .all(|x| x.kind == SamplerKind::Tex2DArray)
    );
    assert!(
        sp.samplers
            .iter()
            .any(|x| !x.has_sampler && x.img_binding == 2)
    );
    assert!(
        sp.samplers
            .iter()
            .any(|x| x.has_sampler && x.img_binding == 2 && x.smp_binding == 2)
    );
    assert_source!(sp.fragment_glsl.contains("texelFetch("));

    // Also test GLSL direct compilation for dynamic & literal layer/lod on sampler2DArray
    let vs_glsl =
        "#version 300 es\nin vec3 p; out vec3 uv; void main(){uv=p; gl_Position=vec4(p,1.0);}";
    let fs_glsl = "#version 300 es\nprecision highp float; precision highp int; precision highp sampler2DArray;\
        in vec3 uv; uniform sampler2DArray arr; uniform int u_lod; uniform float u_bias; out vec4 c;\
        void main(){\
            vec4 a = texelFetch(arr, ivec3(int(uv.x), int(uv.y), 0), 0);\
            vec4 b = texelFetch(arr, ivec3(int(uv.x), int(uv.y), int(uv.z)), u_lod);\
            vec4 d = textureLod(arr, uv, u_bias);\
            c = a + b + d;\
        }";
    let v = compile_general_shader(Stage::Vertex, vs_glsl).unwrap();
    let f = compile_general_shader(Stage::Fragment, fs_glsl).unwrap();
    let p = link(&v, &f).unwrap();
    assert_eq!(p.sampler_kind(0), SamplerKind::Tex2DArray);

    // Reject wrong coord width (ivec2 on sampler2DArray)
    let bad = fs_glsl.replace(
        "ivec3(int(uv.x), int(uv.y), 0)",
        "ivec2(int(uv.x), int(uv.y))",
    );
    assert!(compile_general_shader(Stage::Fragment, &bad).is_err());
}

// ============================================================================
// 7. P1-2: OpSwitch (251) (multi-literal, fallthrough, default, OpPhi, inside loop)
// ============================================================================

#[test]
fn spirv_opswitch_multi_literal_fallthrough_and_phi() {
    let mut s = Spv::new();
    let main_id = s.id();
    let ty_void = s.id();
    let ty_fn = s.id();
    let ty_f32 = s.id();
    let ty_i32 = s.id();
    let ty_vec4 = s.id();
    let ty_ptr_in = s.id();
    let ty_ptr_out = s.id();
    let ty_ptr_fn_f = s.id();
    let v_in = s.id();
    let v_out = s.id();
    let l_acc = s.id();
    let c_f0 = s.id();
    let c_f1 = s.id();
    let c_f2 = s.id();
    let c_f3 = s.id();
    let c_f4 = s.id();

    let lbl_entry = s.id();
    let lbl_c12 = s.id();
    let lbl_c3 = s.id();
    let lbl_c4 = s.id();
    let lbl_def = s.id();
    let lbl_merge = s.id();

    s.op(17, &[1]);
    s.op(14, &[0, 1]);
    s.op_str(15, &[4, main_id], "main", &[v_in, v_out]);
    s.op(16, &[main_id, 7]);
    s.op(71, &[v_in, 30, 0]);
    s.op(71, &[v_out, 30, 0]);

    s.op(19, &[ty_void]);
    s.op(33, &[ty_fn, ty_void]);
    s.op(22, &[ty_f32, 32]);
    s.op(21, &[ty_i32, 32, 1]);
    s.op(23, &[ty_vec4, ty_f32, 4]);
    s.op(32, &[ty_ptr_in, 1, ty_vec4]);
    s.op(32, &[ty_ptr_out, 3, ty_vec4]);
    s.op(32, &[ty_ptr_fn_f, 7, ty_f32]);
    s.op(59, &[ty_ptr_in, v_in, 1]);
    s.op(59, &[ty_ptr_out, v_out, 3]);
    s.op(43, &[ty_f32, c_f0, 0.0f32.to_bits()]);
    s.op(43, &[ty_f32, c_f1, 1.0f32.to_bits()]);
    s.op(43, &[ty_f32, c_f2, 2.0f32.to_bits()]);
    s.op(43, &[ty_f32, c_f3, 3.0f32.to_bits()]);
    s.op(43, &[ty_f32, c_f4, 4.0f32.to_bits()]);

    let in_v = s.id();
    let vx = s.id();
    let sel = s.id();
    let acc_old = s.id();
    let acc_add = s.id();
    let phi_r = s.id();
    let acc_fin = s.id();
    let out_v = s.id();

    s.op(54, &[ty_void, main_id, 0, ty_fn]);
    s.op(248, &[lbl_entry]);
    s.op(59, &[ty_ptr_fn_f, l_acc, 7, c_f0]);
    s.op(61, &[ty_vec4, in_v, v_in]);
    s.op(81, &[ty_f32, vx, in_v, 0]);
    s.op(110, &[ty_i32, sel, vx]); // int(vx)
    s.op(247, &[lbl_merge, 0]); // OpSelectionMerge
    // case -1, 1, 2 -> lbl_c12; case 3 -> lbl_c3 (falls through to lbl_c4);
    // case 4 -> lbl_c4; case 5 -> lbl_merge (empty break); default -> lbl_def
    s.op(
        251,
        &[
            sel,
            lbl_def,
            (-1i32) as u32,
            lbl_c12,
            1,
            lbl_c12,
            2,
            lbl_c12,
            3,
            lbl_c3,
            4,
            lbl_c4,
            5,
            lbl_merge,
        ],
    );

    s.op(248, &[lbl_c12]);
    s.op(62, &[l_acc, c_f1]);
    s.op(249, &[lbl_merge]);

    // Fallthrough case 3 -> case 4!
    s.op(248, &[lbl_c3]);
    s.op(62, &[l_acc, c_f2]);
    s.op(249, &[lbl_c4]);

    s.op(248, &[lbl_c4]);
    s.op(61, &[ty_f32, acc_old, l_acc]);
    s.op(129, &[ty_f32, acc_add, acc_old, c_f3]);
    s.op(62, &[l_acc, acc_add]);
    s.op(249, &[lbl_merge]);

    s.op(248, &[lbl_def]);
    s.op(62, &[l_acc, c_f4]);
    s.op(249, &[lbl_merge]);

    s.op(248, &[lbl_merge]);
    s.op(
        245,
        &[
            ty_f32, phi_r, c_f1, lbl_c12, c_f3, lbl_c4, c_f4, lbl_def, c_f0, lbl_entry,
        ],
    );
    s.op(61, &[ty_f32, acc_fin, l_acc]);
    s.op(80, &[ty_vec4, out_v, acc_fin, phi_r, c_f0, c_f1]);
    s.op(62, &[v_out, out_v]);
    s.op(253, &[]);
    s.op(56, &[]);

    let sp = link_spirv_general(&passthrough_vs(), "main", &s.finish(), "main").unwrap();
    // Multi-literal group (-1, 1, 2) must be combined with ||.
    assert_source!(
        sp.fragment_glsl.contains("== (-1)) || (") && sp.fragment_glsl.contains("== 2)"),
        "expected grouped multi-literal condition, got:\n{}",
        sp.fragment_glsl
    );
    // Empty case 5 targeting merge must still have its own `else if (... == 5)` arm before `else`!
    assert_source!(
        sp.fragment_glsl.contains("== 5)"),
        "expected case 5 arm before default, got:\n{}",
        sp.fragment_glsl
    );
}

// ============================================================================
// 8. P1-3: OpImageQuerySizeLod (103) / OpImageQuerySize (104) (`textureSize`)
// ============================================================================

#[test]
fn spirv_texture_size_lod_and_array() {
    let mut s = Spv::new();
    let main_id = s.id();
    let ty_void = s.id();
    let ty_fn = s.id();
    let ty_f32 = s.id();
    let ty_i32 = s.id();
    let ty_ivec2 = s.id();
    let ty_ivec3 = s.id();
    let ty_vec2 = s.id();
    let ty_vec3 = s.id();
    let ty_vec4 = s.id();
    let ty_img2d = s.id();
    let ty_si2d = s.id();
    let ty_img_arr = s.id();
    let ty_si_arr = s.id();
    let ty_ptr_uc2d = s.id();
    let ty_ptr_uc_arr = s.id();
    let ty_ptr_in = s.id();
    let ty_ptr_out = s.id();
    let v_t2d = s.id();
    let v_tarr = s.id();
    let v_in = s.id();
    let v_out = s.id();
    let c_0 = s.id();
    let c_1 = s.id();
    let lbl = s.id();

    s.op(17, &[1]);
    s.op(14, &[0, 1]);
    s.op_str(15, &[4, main_id], "main", &[v_in, v_out]);
    s.op(16, &[main_id, 7]);
    s.op(71, &[v_in, 30, 0]);
    s.op(71, &[v_out, 30, 0]);
    s.op(71, &[v_t2d, 34, 0]);
    s.op(71, &[v_t2d, 33, 1]);
    s.op(71, &[v_tarr, 34, 0]);
    s.op(71, &[v_tarr, 33, 2]);

    s.op(19, &[ty_void]);
    s.op(33, &[ty_fn, ty_void]);
    s.op(22, &[ty_f32, 32]);
    s.op(21, &[ty_i32, 32, 1]);
    s.op(23, &[ty_ivec2, ty_i32, 2]);
    s.op(23, &[ty_ivec3, ty_i32, 3]);
    s.op(23, &[ty_vec2, ty_f32, 2]);
    s.op(23, &[ty_vec3, ty_f32, 3]);
    s.op(23, &[ty_vec4, ty_f32, 4]);
    s.op(25, &[ty_img2d, ty_f32, 1, 0, 0, 0, 1, 0]);
    s.op(27, &[ty_si2d, ty_img2d]);
    s.op(25, &[ty_img_arr, ty_f32, 1, 0, 1, 0, 1, 0]);
    s.op(27, &[ty_si_arr, ty_img_arr]);
    s.op(32, &[ty_ptr_uc2d, 0, ty_si2d]);
    s.op(32, &[ty_ptr_uc_arr, 0, ty_si_arr]);
    s.op(32, &[ty_ptr_in, 1, ty_vec4]);
    s.op(32, &[ty_ptr_out, 3, ty_vec4]);
    s.op(59, &[ty_ptr_uc2d, v_t2d, 0]);
    s.op(59, &[ty_ptr_uc_arr, v_tarr, 0]);
    s.op(59, &[ty_ptr_in, v_in, 1]);
    s.op(59, &[ty_ptr_out, v_out, 3]);
    s.op(43, &[ty_i32, c_0, 0]);
    s.op(43, &[ty_i32, c_1, 1]);

    let in_v = s.id();
    let si2d = s.id();
    let img2d = s.id();
    let sz2d_0 = s.id();
    let sz2d_nolod = s.id();
    let si_arr = s.id();
    let img_arr = s.id();
    let sz_arr_1 = s.id();
    let f_sz2d = s.id();
    let f_sz2d_nl = s.id();
    let f_sz_arr = s.id();
    let uv = s.id();
    let tex2d = s.id();
    let f_sum2 = s.id();
    let x0 = s.id();
    let y0 = s.id();
    let a0 = s.id();
    let a2 = s.id();
    let sz_v4 = s.id();
    let out_v = s.id();

    s.op(54, &[ty_void, main_id, 0, ty_fn]);
    s.op(248, &[lbl]);
    s.op(61, &[ty_vec4, in_v, v_in]);
    s.op(61, &[ty_si2d, si2d, v_t2d]);
    s.op(100, &[ty_img2d, img2d, si2d]);
    s.op(103, &[ty_ivec2, sz2d_0, img2d, c_0]); // OpImageQuerySizeLod lod=0
    s.op(104, &[ty_ivec2, sz2d_nolod, img2d]); // OpImageQuerySize
    s.op(61, &[ty_si_arr, si_arr, v_tarr]);
    s.op(100, &[ty_img_arr, img_arr, si_arr]);
    s.op(103, &[ty_ivec3, sz_arr_1, img_arr, c_1]); // OpImageQuerySizeLod lod=1 on 2DArray

    s.op(111, &[ty_vec2, f_sz2d, sz2d_0]);
    s.op(111, &[ty_vec2, f_sz2d_nl, sz2d_nolod]);
    s.op(111, &[ty_vec3, f_sz_arr, sz_arr_1]);
    s.op(129, &[ty_vec2, f_sum2, f_sz2d, f_sz2d_nl]);
    s.op(79, &[ty_vec2, uv, in_v, in_v, 0, 1]);
    s.op(87, &[ty_vec4, tex2d, si2d, uv]);
    s.op(81, &[ty_f32, x0, f_sum2, 0]);
    s.op(81, &[ty_f32, y0, f_sum2, 1]);
    s.op(81, &[ty_f32, a0, f_sz_arr, 0]);
    s.op(81, &[ty_f32, a2, f_sz_arr, 2]);
    s.op(80, &[ty_vec4, sz_v4, x0, y0, a0, a2]);
    s.op(129, &[ty_vec4, out_v, tex2d, sz_v4]);
    s.op(62, &[v_out, out_v]);
    s.op(253, &[]);
    s.op(56, &[]);

    let sp = link_spirv_general(&passthrough_vs(), "main", &s.finish(), "main").unwrap();
    assert_eq!(sp.texture_sizes.len(), 2);
    assert_eq!(
        (sp.texture_sizes[0].img_set, sp.texture_sizes[0].img_binding),
        (0, 1)
    );
    assert_eq!(
        (sp.texture_sizes[1].img_set, sp.texture_sizes[1].img_binding),
        (0, 2)
    );
    // On Tex2DArray with lod=1, x and y shift by lod=1, while z (layer count) does NOT shift!
    assert_source!(
        sp.fragment_glsl
            .contains("ivec3(max(1, int(_ts0_2.x >> uint(1))), max(1, int(_ts0_2.y >> uint(1))), int(_ts0_2.z))"),
        "expected Tex2DArray z layer count unshifted, got:\n{}",
        sp.fragment_glsl
    );
}

// ============================================================================
// 9. Audit opcodes: BitField{UExtract,SExtract,Insert}, IsNan/IsInf, GLSL.std.450
//    (Trunc, Ceil, Radians, Degrees, Tan, Fma, Pack/Unpack, Reflect, NMin/Max),
//    OpVectorExtractDynamic/InsertDynamic, OpUndef, OpDemoteToHelperInvocation
// ============================================================================

#[test]
fn spirv_bitfield_pack_isnan_and_extra_glsl450_opcodes() {
    let mut s = Spv::new();
    let ext = s.id();
    let main_id = s.id();
    let ty_void = s.id();
    let ty_fn = s.id();
    let ty_bool = s.id();
    let ty_f32 = s.id();
    let ty_i32 = s.id();
    let ty_u32 = s.id();
    let ty_vec2 = s.id();
    let ty_vec4 = s.id();
    let ty_uvec2 = s.id();
    let ty_ptr_in = s.id();
    let ty_ptr_out = s.id();
    let v_in = s.id();
    let v_out = s.id();
    let c_4 = s.id();
    let c_8 = s.id();
    let c_f0 = s.id();
    let c_f1 = s.id();
    let c_undef = s.id();
    let lbl = s.id();

    s.op(17, &[1]);
    s.op_str(11, &[ext], "GLSL.std.450", &[]);
    s.op(14, &[0, 1]);
    s.op_str(15, &[4, main_id], "main", &[v_in, v_out]);
    s.op(16, &[main_id, 7]);
    s.op(71, &[v_in, 30, 0]);
    s.op(71, &[v_out, 30, 0]);

    s.op(19, &[ty_void]);
    s.op(33, &[ty_fn, ty_void]);
    s.op(20, &[ty_bool]);
    s.op(22, &[ty_f32, 32]);
    s.op(21, &[ty_i32, 32, 1]);
    s.op(21, &[ty_u32, 32, 0]);
    s.op(23, &[ty_vec2, ty_f32, 2]);
    s.op(23, &[ty_vec4, ty_f32, 4]);
    s.op(23, &[ty_uvec2, ty_u32, 2]);
    s.op(32, &[ty_ptr_in, 1, ty_vec4]);
    s.op(32, &[ty_ptr_out, 3, ty_vec4]);
    s.op(59, &[ty_ptr_in, v_in, 1]);
    s.op(59, &[ty_ptr_out, v_out, 3]);
    s.op(43, &[ty_i32, c_4, 4]);
    s.op(43, &[ty_i32, c_8, 8]);
    s.op(43, &[ty_f32, c_f0, 0.0f32.to_bits()]);
    s.op(43, &[ty_f32, c_f1, 1.0f32.to_bits()]);
    s.op(1, &[ty_f32, c_undef]); // OpUndef

    let in_v = s.id();
    let vx = s.id();
    let vy = s.id();
    let ux = s.id();
    let uy = s.id();
    let ix = s.id();
    let bf_u = s.id();
    let bf_s = s.id();
    let bf_i = s.id();
    let bf_u_dyn = s.id();
    let uv2_u = s.id();
    let bf_vec = s.id();
    let pk_unorm = s.id();
    let up_unorm = s.id();
    let pk_snorm = s.id();
    let up_snorm = s.id();
    let up_2x16 = s.id();
    let tr = s.id();
    let cl = s.id();
    let rd = s.id();
    let dg = s.id();
    let tn = s.id();
    let fm = s.id();
    let rf = s.id();
    let nan_b = s.id();
    let inf_b = s.id();
    let nan_or_inf = s.id();
    let dyn_lane = s.id();
    let dyn_ins = s.id();
    let sel_f = s.id();
    let f_bf = s.id();
    let sum_a = s.id();
    let sum_b = s.id();
    let sum_c = s.id();
    let out_v = s.id();

    s.op(54, &[ty_void, main_id, 0, ty_fn]);
    s.op(248, &[lbl]);
    s.op(61, &[ty_vec4, in_v, v_in]);
    s.op(81, &[ty_f32, vx, in_v, 0]);
    s.op(81, &[ty_f32, vy, in_v, 1]);
    s.op(124, &[ty_u32, ux, vx]); // Bitcast float -> uint
    s.op(124, &[ty_u32, uy, vy]);
    s.op(124, &[ty_i32, ix, vx]);
    // Bitfield extract (const + dynamic + vector) and insert
    s.op(203, &[ty_u32, bf_u, ux, c_4, c_8]);
    s.op(202, &[ty_i32, bf_s, ix, c_4, c_8]);
    s.op(201, &[ty_u32, bf_i, bf_u, uy, c_8, c_4]);
    s.op(203, &[ty_u32, bf_u_dyn, bf_i, ix, c_4]);
    s.op(80, &[ty_uvec2, uv2_u, ux, uy]);
    s.op(203, &[ty_uvec2, bf_vec, uv2_u, c_4, c_4]);
    // Pack/Unorm/Snorm + UnpackUnorm2x16
    s.op(12, &[ty_u32, pk_unorm, ext, 55, in_v]);
    s.op(12, &[ty_vec4, up_unorm, ext, 64, pk_unorm]);
    s.op(12, &[ty_u32, pk_snorm, ext, 54, up_unorm]);
    s.op(12, &[ty_vec4, up_snorm, ext, 63, pk_snorm]);
    s.op(12, &[ty_vec2, up_2x16, ext, 61, bf_u_dyn]);
    // Trunc, Ceil, Radians, Degrees, Tan, Fma, Reflect
    s.op(12, &[ty_f32, tr, ext, 3, vx]);
    s.op(12, &[ty_f32, cl, ext, 9, tr]);
    s.op(12, &[ty_f32, rd, ext, 11, cl]);
    s.op(12, &[ty_f32, dg, ext, 12, rd]);
    s.op(12, &[ty_f32, tn, ext, 15, dg]);
    s.op(12, &[ty_f32, fm, ext, 50, tn, vy, c_undef]);
    s.op(12, &[ty_vec2, rf, ext, 71, up_2x16, up_2x16]);
    // OpIsNan, OpIsInf, OpVectorExtractDynamic, OpVectorInsertDynamic
    s.op(156, &[ty_bool, nan_b, fm]);
    s.op(157, &[ty_bool, inf_b, fm]);
    s.op(166, &[ty_bool, nan_or_inf, nan_b, inf_b]);
    s.op(169, &[ty_f32, sel_f, nan_or_inf, c_f0, fm]);
    s.op(77, &[ty_f32, dyn_lane, rf, bf_s]);
    s.op(78, &[ty_vec4, dyn_ins, up_snorm, dyn_lane, bf_s]);
    s.op(112, &[ty_f32, f_bf, bf_u_dyn]);
    let bf_v0 = s.id();
    let f_bfv0 = s.id();
    s.op(81, &[ty_u32, bf_v0, bf_vec, 0]);
    s.op(112, &[ty_f32, f_bfv0, bf_v0]);
    s.op(129, &[ty_f32, sum_a, sel_f, f_bf]);
    s.op(129, &[ty_f32, sum_b, sum_a, f_bfv0]);
    s.op(80, &[ty_vec4, sum_c, sum_b, sum_b, sum_b, c_f1]);
    s.op(129, &[ty_vec4, out_v, dyn_ins, sum_c]);
    s.op(62, &[v_out, out_v]);
    s.op(253, &[]);
    s.op(56, &[]);

    let sp = link_spirv_general(&passthrough_vs(), "main", &s.finish(), "main").unwrap();
    assert!(!sp.program.code().is_empty());
}

#[test]
fn spirv_opphi_short_circuit_or_nested_ternary_and_switch_in_loop() {
    // Exercises:
    // - Short-circuit `||` (`t_lbl == merge`, `f_lbl == rhs`, `OpPhi` true on entry edge)
    // - Nested `?:` using nested `OpSelectionMerge` + `OpPhi`
    // - `OpSwitch` inside a `while` loop with switch-break, loop-break, loop-continue,
    //   and `OpPhi` on loop merge + loop continue blocks
    // - Loop header whose non-phi load is also used inside the loop body
    let mut s = Spv::new();
    let main_id = s.id();
    let ty_void = s.id();
    let ty_fn = s.id();
    let ty_bool = s.id();
    let ty_f32 = s.id();
    let ty_i32 = s.id();
    let ty_u32 = s.id();
    let ty_vec4 = s.id();
    let ty_ptr_in = s.id();
    let ty_ptr_out = s.id();
    let ty_ptr_fn_i = s.id();
    let v_in = s.id();
    let v_out = s.id();
    let l_idx = s.id();
    let c_true = s.id();
    let c_0 = s.id();
    let c_1 = s.id();
    let c_3 = s.id();
    let c_f0 = s.id();
    let c_f1 = s.id();
    let c_f2 = s.id();
    let c_f3 = s.id();

    let lbl_entry = s.id();
    let lbl_or_rhs = s.id();
    let lbl_or_merge = s.id();
    let lbl_tern_t = s.id();
    let lbl_tern_t1 = s.id();
    let lbl_tern_t2 = s.id();
    let lbl_tern_t_merge = s.id();
    let lbl_tern_f = s.id();
    let lbl_tern_merge = s.id();
    let lbl_loop_hdr = s.id();
    let lbl_loop_body = s.id();
    let lbl_sw_c0 = s.id();
    let lbl_sw_c1 = s.id();
    let lbl_sw_c2 = s.id();
    let lbl_sw_def = s.id();
    let lbl_sw_merge = s.id();
    let lbl_loop_cont = s.id();
    let lbl_loop_merge = s.id();

    s.op(17, &[1]);
    s.op(14, &[0, 1]);
    s.op_str(15, &[4, main_id], "main", &[v_in, v_out]);
    s.op(16, &[main_id, 7]);
    s.op(71, &[v_in, 30, 0]);
    s.op(71, &[v_out, 30, 0]);

    s.op(19, &[ty_void]);
    s.op(33, &[ty_fn, ty_void]);
    s.op(20, &[ty_bool]);
    s.op(22, &[ty_f32, 32]);
    s.op(21, &[ty_i32, 32, 1]);
    s.op(21, &[ty_u32, 32, 0]);
    s.op(23, &[ty_vec4, ty_f32, 4]);
    s.op(32, &[ty_ptr_in, 1, ty_vec4]);
    s.op(32, &[ty_ptr_out, 3, ty_vec4]);
    s.op(32, &[ty_ptr_fn_i, 7, ty_i32]);
    s.op(59, &[ty_ptr_in, v_in, 1]);
    s.op(59, &[ty_ptr_out, v_out, 3]);
    s.op(41, &[ty_bool, c_true]);
    s.op(43, &[ty_i32, c_0, 0]);
    s.op(43, &[ty_i32, c_1, 1]);
    s.op(43, &[ty_i32, c_3, 3]);
    s.op(43, &[ty_f32, c_f0, 0.0f32.to_bits()]);
    s.op(43, &[ty_f32, c_f1, 1.0f32.to_bits()]);
    s.op(43, &[ty_f32, c_f2, 2.0f32.to_bits()]);
    s.op(43, &[ty_f32, c_f3, 3.0f32.to_bits()]);

    let in_v = s.id();
    let vx = s.id();
    let vy = s.id();
    let vz = s.id();
    let ca = s.id();
    let cb = s.id();
    let phi_or = s.id();
    let cc = s.id();
    let phi_inner = s.id();
    let phi_outer = s.id();
    let phi_acc = s.id();
    let cur_idx = s.id();
    let loop_cmp = s.id();
    let sel_u = s.id();
    let acc_c0 = s.id();
    let acc_def = s.id();
    let phi_cont_acc = s.id();
    let idx_next = s.id();
    let phi_exit = s.id();
    let out_v = s.id();

    s.op(54, &[ty_void, main_id, 0, ty_fn]);
    // Entry: short-circuit `(vx > 0.0) || (vy > 0.0)`
    s.op(248, &[lbl_entry]);
    s.op(59, &[ty_ptr_fn_i, l_idx, 7, c_0]);
    s.op(61, &[ty_vec4, in_v, v_in]);
    s.op(81, &[ty_f32, vx, in_v, 0]);
    s.op(81, &[ty_f32, vy, in_v, 1]);
    s.op(81, &[ty_f32, vz, in_v, 2]);
    s.op(186, &[ty_bool, ca, vx, c_f0]);
    s.op(247, &[lbl_or_merge, 0]);
    s.op(250, &[ca, lbl_or_merge, lbl_or_rhs]);

    s.op(248, &[lbl_or_rhs]);
    s.op(186, &[ty_bool, cb, vy, c_f0]);
    s.op(249, &[lbl_or_merge]);

    // Nested ternary via OpPhi: phi_or ? ((vz > 0.0) ? 1.0 : 2.0) : 3.0
    s.op(248, &[lbl_or_merge]);
    s.op(245, &[ty_bool, phi_or, c_true, lbl_entry, cb, lbl_or_rhs]);
    s.op(247, &[lbl_tern_merge, 0]);
    s.op(250, &[phi_or, lbl_tern_t, lbl_tern_f]);

    s.op(248, &[lbl_tern_t]);
    s.op(186, &[ty_bool, cc, vz, c_f0]);
    s.op(247, &[lbl_tern_t_merge, 0]);
    s.op(250, &[cc, lbl_tern_t1, lbl_tern_t2]);

    s.op(248, &[lbl_tern_t1]);
    s.op(249, &[lbl_tern_t_merge]);
    s.op(248, &[lbl_tern_t2]);
    s.op(249, &[lbl_tern_t_merge]);

    s.op(248, &[lbl_tern_t_merge]);
    s.op(
        245,
        &[ty_f32, phi_inner, c_f1, lbl_tern_t1, c_f2, lbl_tern_t2],
    );
    s.op(249, &[lbl_tern_merge]);

    s.op(248, &[lbl_tern_f]);
    s.op(249, &[lbl_tern_merge]);

    s.op(248, &[lbl_tern_merge]);
    s.op(
        245,
        &[
            ty_f32,
            phi_outer,
            phi_inner,
            lbl_tern_t_merge,
            c_f3,
            lbl_tern_f,
        ],
    );
    s.op(249, &[lbl_loop_hdr]);

    // Loop header loads `cur_idx` (ALSO used in loop body!) and branches to body/merge
    s.op(248, &[lbl_loop_hdr]);
    s.op(
        245,
        &[
            ty_f32,
            phi_acc,
            phi_outer,
            lbl_tern_merge,
            phi_cont_acc,
            lbl_loop_cont,
        ],
    );
    s.op(61, &[ty_i32, cur_idx, l_idx]);
    s.op(177, &[ty_bool, loop_cmp, cur_idx, c_3]);
    s.op(246, &[lbl_loop_merge, lbl_loop_cont, 0]);
    s.op(250, &[loop_cmp, lbl_loop_body, lbl_loop_merge]);

    // Loop body: unsigned switch on uint(cur_idx)
    s.op(248, &[lbl_loop_body]);
    s.op(124, &[ty_u32, sel_u, cur_idx]);
    s.op(247, &[lbl_sw_merge, 0]);
    s.op(
        251,
        &[sel_u, lbl_sw_def, 0, lbl_sw_c0, 1, lbl_sw_c1, 2, lbl_sw_c2],
    );

    // case 0: switch break -> lbl_sw_merge
    s.op(248, &[lbl_sw_c0]);
    s.op(129, &[ty_f32, acc_c0, phi_acc, c_f1]);
    s.op(249, &[lbl_sw_merge]);

    // case 1: loop continue -> lbl_loop_cont
    s.op(248, &[lbl_sw_c1]);
    s.op(249, &[lbl_loop_cont]);

    // case 2: loop break -> lbl_loop_merge
    s.op(248, &[lbl_sw_c2]);
    s.op(249, &[lbl_loop_merge]);

    // default -> lbl_sw_merge
    s.op(248, &[lbl_sw_def]);
    s.op(129, &[ty_f32, acc_def, phi_acc, c_f2]);
    s.op(249, &[lbl_sw_merge]);

    // sw_merge -> loop_cont
    let phi_sw = s.id();
    s.op(248, &[lbl_sw_merge]);
    s.op(
        245,
        &[ty_f32, phi_sw, acc_c0, lbl_sw_c0, acc_def, lbl_sw_def],
    );
    s.op(249, &[lbl_loop_cont]);

    // loop_cont merges sw_merge and case 1 continue!
    s.op(248, &[lbl_loop_cont]);
    s.op(
        245,
        &[
            ty_f32,
            phi_cont_acc,
            phi_sw,
            lbl_sw_merge,
            phi_acc,
            lbl_sw_c1,
        ],
    );
    s.op(128, &[ty_i32, idx_next, cur_idx, c_1]);
    s.op(62, &[l_idx, idx_next]);
    s.op(249, &[lbl_loop_hdr]);

    // loop_merge merges header exit and case 2 break!
    s.op(248, &[lbl_loop_merge]);
    s.op(
        245,
        &[ty_f32, phi_exit, phi_acc, lbl_loop_hdr, c_f3, lbl_sw_c2],
    );
    s.op(80, &[ty_vec4, out_v, phi_exit, phi_outer, c_f0, c_f1]);
    s.op(62, &[v_out, out_v]);
    s.op(253, &[]);
    s.op(56, &[]);

    let sp = link_spirv_general(&passthrough_vs(), "main", &s.finish(), "main").unwrap();
    assert_source!(sp.fragment_glsl.contains("== 0u)"));
    assert_source!(sp.fragment_glsl.contains("continue;"));
    assert_source!(sp.fragment_glsl.contains("break;"));
}

#[test]
fn spirv_projective_3d_and_shadow_dref() {
    let mut s = Spv::new();
    let main_id = s.id();
    let ty_void = s.id();
    let ty_fn = s.id();
    let ty_f32 = s.id();
    let ty_vec4 = s.id();
    let ty_img3d = s.id();
    let ty_si3d = s.id();
    let ty_img2d = s.id();
    let ty_si2d = s.id();
    let ty_ptr_uc3d = s.id();
    let ty_ptr_uc2d = s.id();
    let ty_ptr_in = s.id();
    let ty_ptr_out = s.id();
    let v_t3d = s.id();
    let v_sh = s.id();
    let v_in = s.id();
    let v_out = s.id();
    let c_ref = s.id();
    let lbl = s.id();

    s.op(17, &[1]);
    s.op(14, &[0, 1]);
    s.op_str(15, &[4, main_id], "main", &[v_in, v_out]);
    s.op(16, &[main_id, 7]);
    s.op(71, &[v_in, 30, 0]);
    s.op(71, &[v_out, 30, 0]);
    s.op(71, &[v_t3d, 34, 0]);
    s.op(71, &[v_t3d, 33, 0]);
    s.op(71, &[v_sh, 34, 0]);
    s.op(71, &[v_sh, 33, 1]);

    s.op(19, &[ty_void]);
    s.op(33, &[ty_fn, ty_void]);
    s.op(22, &[ty_f32, 32]);
    s.op(23, &[ty_vec4, ty_f32, 4]);
    s.op(25, &[ty_img3d, ty_f32, 2, 0, 0, 0, 1, 0]); // 3D
    s.op(27, &[ty_si3d, ty_img3d]);
    s.op(25, &[ty_img2d, ty_f32, 1, 1, 0, 0, 1, 0]); // 2D depth
    s.op(27, &[ty_si2d, ty_img2d]);
    s.op(32, &[ty_ptr_uc3d, 0, ty_si3d]);
    s.op(32, &[ty_ptr_uc2d, 0, ty_si2d]);
    s.op(32, &[ty_ptr_in, 1, ty_vec4]);
    s.op(32, &[ty_ptr_out, 3, ty_vec4]);
    s.op(59, &[ty_ptr_uc3d, v_t3d, 0]);
    s.op(59, &[ty_ptr_uc2d, v_sh, 0]);
    s.op(59, &[ty_ptr_in, v_in, 1]);
    s.op(59, &[ty_ptr_out, v_out, 3]);
    s.op(43, &[ty_f32, c_ref, 0.5f32.to_bits()]);

    let in_v = s.id();
    let si3 = s.id();
    let si2 = s.id();
    let r3 = s.id();
    let rs = s.id();
    let rsv4 = s.id();
    let out_v = s.id();

    s.op(54, &[ty_void, main_id, 0, ty_fn]);
    s.op(248, &[lbl]);
    s.op(61, &[ty_vec4, in_v, v_in]);
    s.op(61, &[ty_si3d, si3, v_t3d]);
    s.op(61, &[ty_si2d, si2, v_sh]);
    // 3D projective: xyz / w
    s.op(91, &[ty_vec4, r3, si3, in_v]);
    // 2D shadow projective dref (93): xy / w and ref / w
    s.op(93, &[ty_f32, rs, si2, in_v, c_ref]);
    s.op(80, &[ty_vec4, rsv4, rs, rs, rs, rs]);
    s.op(129, &[ty_vec4, out_v, r3, rsv4]);
    s.op(62, &[v_out, out_v]);
    s.op(253, &[]);
    s.op(56, &[]);

    let sp = link_spirv_general(&passthrough_vs(), "main", &s.finish(), "main").unwrap();
    assert_eq!(sp.samplers.len(), 2);
    assert_eq!(sp.samplers[0].kind, SamplerKind::Tex3D);
    assert_eq!(sp.samplers[1].kind, SamplerKind::Tex2DShadow);
    assert_source!(sp.fragment_glsl.contains(".xyz / ("));
}

#[test]
fn spirv_int_loop_header_emits_while_condition() {
    // Regression test for `try_emit_pure_cond`: signed integer `OpLoad` + `OpSLessThan`
    // in a loop header must lower to `while (... < ...)` instead of `while (true)`.
    let mut s = Spv::new();
    let main_id = s.id();
    let ty_void = s.id();
    let ty_fn = s.id();
    let ty_bool = s.id();
    let ty_i32 = s.id();
    let ty_f32 = s.id();
    let ty_vec4 = s.id();
    let ty_ptr_in = s.id();
    let ty_ptr_out = s.id();
    let ty_ptr_fn_i32 = s.id();
    let ty_ptr_fn_f32 = s.id();
    let v_in = s.id();
    let v_out = s.id();
    let c0 = s.id();
    let c1 = s.id();
    let c16 = s.id();
    let cf0 = s.id();
    let cf1 = s.id();
    let var_i = s.id();
    let var_acc = s.id();
    let lbl_entry = s.id();
    let lbl_hdr = s.id();
    let lbl_body = s.id();
    let lbl_cont = s.id();
    let lbl_merge = s.id();
    let ld_i = s.id();
    let cmp = s.id();
    let ld_acc = s.id();
    let add_acc = s.id();
    let ld_i2 = s.id();
    let next_i = s.id();
    let fin_acc = s.id();
    let out_v = s.id();

    s.op(17, &[1]); // Capability Shader
    s.op(14, &[0, 1]); // MemoryModel Logical GLSL450
    s.op_str(15, &[4, main_id], "main", &[v_in, v_out]);
    s.op(16, &[main_id, 7]); // OriginUpperLeft
    s.op(71, &[v_in, 30, 0]);
    s.op(71, &[v_out, 30, 0]);

    s.op(19, &[ty_void]);
    s.op(33, &[ty_fn, ty_void]);
    s.op(20, &[ty_bool]);
    s.op(21, &[ty_i32, 32, 1]);
    s.op(22, &[ty_f32, 32]);
    s.op(23, &[ty_vec4, ty_f32, 4]);
    s.op(32, &[ty_ptr_in, 1, ty_vec4]);
    s.op(32, &[ty_ptr_out, 3, ty_vec4]);
    s.op(32, &[ty_ptr_fn_i32, 7, ty_i32]);
    s.op(32, &[ty_ptr_fn_f32, 7, ty_f32]);
    s.op(59, &[ty_ptr_in, v_in, 1]);
    s.op(59, &[ty_ptr_out, v_out, 3]);
    s.op(43, &[ty_i32, c0, 0]);
    s.op(43, &[ty_i32, c1, 1]);
    s.op(43, &[ty_i32, c16, 16]);
    s.op(43, &[ty_f32, cf0, 0.0f32.to_bits()]);
    s.op(43, &[ty_f32, cf1, 0.05f32.to_bits()]);

    s.op(54, &[ty_void, main_id, 0, ty_fn]);
    s.op(248, &[lbl_entry]);
    s.op(59, &[ty_ptr_fn_i32, var_i, 7]);
    s.op(59, &[ty_ptr_fn_f32, var_acc, 7]);
    s.op(62, &[var_i, c0]);
    s.op(62, &[var_acc, cf0]);
    s.op(249, &[lbl_hdr]);

    s.op(248, &[lbl_hdr]);
    s.op(61, &[ty_i32, ld_i, var_i]);
    s.op(177, &[ty_bool, cmp, ld_i, c16]); // OpSLessThan
    s.op(246, &[lbl_merge, lbl_cont, 0]); // OpLoopMerge
    s.op(250, &[cmp, lbl_body, lbl_merge]); // OpBranchConditional

    s.op(248, &[lbl_body]);
    s.op(61, &[ty_f32, ld_acc, var_acc]);
    s.op(129, &[ty_f32, add_acc, ld_acc, cf1]);
    s.op(62, &[var_acc, add_acc]);
    s.op(249, &[lbl_cont]);

    s.op(248, &[lbl_cont]);
    s.op(61, &[ty_i32, ld_i2, var_i]);
    s.op(128, &[ty_i32, next_i, ld_i2, c1]); // OpIAdd
    s.op(62, &[var_i, next_i]);
    s.op(249, &[lbl_hdr]);

    s.op(248, &[lbl_merge]);
    s.op(61, &[ty_f32, fin_acc, var_acc]);
    s.op(80, &[ty_vec4, out_v, fin_acc, fin_acc, fin_acc, cf1]);
    s.op(62, &[v_out, out_v]);
    s.op(253, &[]);
    s.op(56, &[]);

    let sp = link_spirv_general(&passthrough_vs(), "main", &s.finish(), "main").unwrap();
    assert_source!(
        sp.fragment_glsl.contains("while (") && !sp.fragment_glsl.contains("while (true)"),
        "expected pure integer while-condition, got:\n{}",
        sp.fragment_glsl
    );
}
