// Extensions of OpenGL ES: names, shaders for older versions, formats, borders, messages,
// and textures with the texels of a buffer. A part of glcheck.c.
static int offers(const char *name) {
    const char *all = (const char *)glGetString(GL_EXTENSIONS);
    size_t n = strlen(name);
    for (const char *at = all; (at = strstr(at, name)); at += n)
        if ((at == all || at[-1] == ' ') && (at[n] == ' ' || !at[n])) return 1;
    return 0;
}
static void need(const char *name) {
    if (!offers(name)) skip("no %s", name);
}
#define COMMAND(type, name) type name = (type)eglGetProcAddress(#name); if (!name) fail("no command " #name), finish()

// What engines ask for before they take the better of two paths.
static void extension_names(int arg) {
    (void)arg;
    static const char *const names[] = {
        "GL_EXT_blend_minmax", "GL_EXT_color_buffer_half_float", "GL_EXT_discard_framebuffer", "GL_EXT_instanced_arrays",
        "GL_EXT_read_format_bgra", "GL_EXT_robustness", "GL_EXT_separate_shader_objects", "GL_EXT_shader_framebuffer_fetch",
        "GL_EXT_texture_border_clamp", "GL_EXT_texture_buffer", "GL_EXT_texture_filter_anisotropic", "GL_EXT_texture_format_BGRA8888",
        "GL_EXT_texture_rg", "GL_EXT_texture_storage", "GL_EXT_unpack_subimage", "GL_KHR_blend_equation_advanced", "GL_KHR_debug",
        "GL_OES_EGL_image", "GL_OES_depth24", "GL_OES_depth_texture", "GL_OES_depth_texture_cube_map", "GL_OES_element_index_uint",
        "GL_OES_fbo_render_mipmap", "GL_OES_mapbuffer", "GL_OES_packed_depth_stencil", "GL_OES_rgb8_rgba8", "GL_OES_standard_derivatives",
        "GL_OES_texture_3D", "GL_OES_texture_float", "GL_OES_texture_float_linear", "GL_OES_texture_half_float",
        "GL_OES_texture_half_float_linear", "GL_OES_texture_npot", "GL_OES_vertex_array_object",
    };
    for (size_t i = 0; i < sizeof names / sizeof *names; i++)
        if (!offers(names[i])) fail("%s is missing", names[i]);
}

// ---------------------------------------------------------------- shaders

#define RIGHT "vec4(0.2, 0.6, 0.4, 1.0)"
#define WRONG "vec4(1.0, 0.0, 0.0, 1.0)"
static const char OLD_VS[] = "attribute vec2 p;\nuniform vec4 rect;\nuniform float z;\nvarying vec2 at;\n"
                             "void main() { at = p; gl_Position = vec4(mix(rect.xy, rect.zw, p), z, 1.0); }\n";
static const char NEW_VS[] = "#version 310 es\nlayout(location = 0) in vec2 p;\nuniform vec4 rect;\nuniform float z;\n"
                             "void main() { gl_Position = vec4(mix(rect.xy, rect.zw, p), z, 1.0); }\n";
static const struct { const char *name, *needs, *vs, *fs; } old_shaders[] = {
    {"derivatives", "GL_OES_standard_derivatives", OLD_VS,
     "#ifdef GL_OES_standard_derivatives\n#extension GL_OES_standard_derivatives : enable\n#endif\nprecision highp float;\nvarying vec2 at;\n"
     "void main() {\n    gl_FragColor = " WRONG ";\n#ifdef GL_OES_standard_derivatives\n"
     "    if (abs(dFdx(at.x) * 64.0 - 1.0) < 0.01 && abs(fwidth(at.y) * 64.0 - 1.0) < 0.01) gl_FragColor = " RIGHT ";\n#endif\n}\n"},
    {"depth", "GL_EXT_frag_depth", OLD_VS,
     "#extension GL_EXT_frag_depth : require\nvoid main() { gl_FragDepthEXT = 0.5; gl_FragColor = " RIGHT "; }\n"},
    {"lod", "GL_EXT_shader_texture_lod", OLD_VS,
     "#extension GL_EXT_shader_texture_lod : require\nprecision highp float;\nvarying vec2 at;\nuniform sampler2D picture;\n"
     "void main() { gl_FragColor = texture2DLodEXT(picture, at, 1.0); }\n"},
    {"shadow", "GL_EXT_shadow_samplers", OLD_VS,
     "#extension GL_EXT_shadow_samplers : require\nprecision highp float;\nvarying vec2 at;\nuniform highp sampler2DShadow depths;\n"
     "void main() {\n    bool near = shadow2DEXT(depths, vec3(at, 0.25)) > 0.5, far = shadow2DEXT(depths, vec3(at, 0.75)) > 0.5;\n"
     "    gl_FragColor = near && !far ? " RIGHT " : " WRONG ";\n}\n"},
    {"volume", "GL_OES_texture_3D", OLD_VS,
     "#extension GL_OES_texture_3D : require\nprecision highp float;\nvarying vec2 at;\nuniform highp sampler3D volume;\n"
     "void main() { gl_FragColor = texture3D(volume, vec3(at, 0.75)); }\n"},
    {"instances", "GL_EXT_draw_instanced",
     "#extension GL_EXT_draw_instanced : require\nattribute vec2 p;\n"
     "void main() { gl_Position = vec4((p.x + float(gl_InstanceIDEXT)) / 2.0 - 1.0, p.y * 2.0 - 1.0, 0.0, 1.0); }\n",
     "void main() { gl_FragColor = " RIGHT "; }\n"},
    {"conversions", "GL_EXT_shader_implicit_conversions", NEW_VS,
     "#version 310 es\n#extension GL_EXT_shader_implicit_conversions : require\nprecision highp float;\nprecision highp int;\nout vec4 o;\n"
     "uint twice(uint x) { return x * 2u; }\n"
     "void main() {\n    float one = 1;\n    vec2 pair = ivec2(1, 2);\n    uint four = twice(2);\n    pair += 1;\n"
     "    o = one == 1.0 && pair == vec2(2, 3) && four == 4u && 3 / 2.0 == 1.5 ? " RIGHT " : " WRONG ";\n}\n"},
    {"mix", "GL_EXT_shader_integer_mix", RECT_VS,
     "#version 300 es\n#extension GL_EXT_shader_integer_mix : require\nprecision highp float;\nprecision highp int;\nout vec4 o;\n"
     "void main() {\n    ivec2 at = ivec2(gl_FragCoord.xy);\n    bvec2 odd = equal(at & 1, ivec2(1));\n"
     "    o = mix(at, at + 1, odd) % 2 == ivec2(0) ? " RIGHT " : " WRONG ";\n}\n"},
};
enum { OLD_SHADERS = sizeof old_shaders / sizeof *old_shaders, OLD_INSTANCES = 5 };

static void old_shader(int i) {
    static struct target t;
    need(old_shaders[i].needs);
    if (!make(&t, RGBA8, depth_buffer())) return;
    GLuint p = program(old_shaders[i].vs, old_shaders[i].fs), names[3];
    static unsigned char texels[2][16][4];
    static const float half[16] = {.5f, .5f, .5f, .5f, .5f, .5f, .5f, .5f, .5f, .5f, .5f, .5f, .5f, .5f, .5f, .5f};
    for (int k = 0; k < 16; k++) {
        static const unsigned char red[4] = {255, 0, 0, 255}, right[4] = {51, 153, 102, 255};
        memcpy(texels[0][k], red, 4), memcpy(texels[1][k], right, 4);
    }
    glGenTextures(3, names);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, names[0]);
    for (int l = 0; l < 3; l++) glTexImage2D(GL_TEXTURE_2D, l, GL_RGBA, 4 >> l, 4 >> l, 0, GL_RGBA, GL_UNSIGNED_BYTE, texels[l == 1]);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
    glActiveTexture(GL_TEXTURE2);
    glBindTexture(GL_TEXTURE_2D, names[1]);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT32F, 4, 4, 0, GL_DEPTH_COMPONENT, GL_FLOAT, half);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
    glActiveTexture(GL_TEXTURE3);
    glBindTexture(GL_TEXTURE_3D, names[2]);
    COMMAND(PFNGLTEXIMAGE3DOESPROC, glTexImage3DOES);
    glTexImage3DOES(GL_TEXTURE_3D, 0, GL_RGBA, 4, 4, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, texels);
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    no_error("the textures");
    clear(&t, D, .6f);
    glUseProgram(p);
    glUniform1i(glGetUniformLocation(p, "picture"), 1);
    glUniform1i(glGetUniformLocation(p, "depths"), 2);
    glUniform1i(glGetUniformLocation(p, "volume"), 3);
    glEnable(GL_DEPTH_TEST);
    if (i == OLD_INSTANCES) {
        COMMAND(PFNGLDRAWARRAYSINSTANCEDEXTPROC, glDrawArraysInstancedEXT);
        glBindVertexArray(unit_square());
        glDrawArraysInstancedEXT(GL_TRIANGLE_STRIP, 0, 4, 4);
    } else draw_rect(p, 0, 0, W, H, strcmp(old_shaders[i].name, "depth") ? 0 : .9f);
    glDisable(GL_DEPTH_TEST);
    put(&t, 0, 0, W, H, A);
    check(&t, old_shaders[i].name);
}

static void several_draws(int arg) {
    int elements = arg & 1, empty = arg & 2; // one without vertices in between
    static struct target t;
    need("GL_EXT_multi_draw_arrays");
    COMMAND(PFNGLMULTIDRAWARRAYSEXTPROC, glMultiDrawArraysEXT);
    COMMAND(PFNGLMULTIDRAWELEMENTSEXTPROC, glMultiDrawElementsEXT);
    if (!make(&t, RGBA8, 0)) return;
    clear(&t, D, -1);
    GLuint p = program("#version 300 es\nvoid main() {\n    vec2 at = vec2(gl_VertexID & 1, gl_VertexID >> 1 & 1) + vec2(gl_VertexID >> 2, 0);\n"
                       "    gl_Position = vec4(at * vec2(0.25, 1.0) - 1.0, 0.0, 1.0);\n}\n", "#version 300 es\nout lowp vec4 o;\nvoid main() { o = " RIGHT "; }\n");
    static const GLint first[] = {4, 4, 24};
    const GLsizei counts[] = {4, empty ? 0 : 4, 4};
    static const uint16_t list[] = {4, 5, 6, 7, 24, 25, 26, 27};
    GLuint vao, b;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &b);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, b);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof list, list, GL_STATIC_DRAW);
    glUseProgram(p);
    const void *const at[] = {0, 0, (const void *)8};
    if (elements) glMultiDrawElementsEXT(GL_TRIANGLE_STRIP, counts, GL_UNSIGNED_SHORT, at, 3);
    else glMultiDrawArraysEXT(GL_TRIANGLE_STRIP, first, counts, 3);
    no_error("several draws in one call");
    put(&t, 8, 0, 16, 32, A);
    put(&t, 48, 0, 56, 32, A);
    check(&t, "the first and the last of the draws");
}

// Equations of GL_KHR_blend_equation_advanced with opaque colors, where the formula of the
// equation is all there is.
static const struct { const char *name; GLenum equation; } advanced[] = {
    {"multiply", GL_MULTIPLY_KHR}, {"screen", GL_SCREEN_KHR}, {"darken", GL_DARKEN_KHR}, {"lighten", GL_LIGHTEN_KHR},
    {"difference", GL_DIFFERENCE_KHR}, {"exclusion", GL_EXCLUSION_KHR},
};
enum { ADVANCED = sizeof advanced / sizeof *advanced };
static void advanced_blending(int i) {
    static struct target t;
    char fs[300];
    need("GL_KHR_blend_equation_advanced");
    COMMAND(PFNGLBLENDBARRIERKHRPROC, glBlendBarrierKHR);
    if (!make(&t, RGBA8, 0)) return;
    clear(&t, B, -1);
    snprintf(fs, sizeof fs, "#version 310 es\n#extension GL_KHR_blend_equation_advanced : require\nprecision highp float;\n"
             "layout(blend_support_%s) out;\nout vec4 o;\nvoid main() { o = " RIGHT "; }\n", advanced[i].name);
    GLuint p = program(NEW_VS, fs);
    glEnable(GL_BLEND);
    glBlendEquation(advanced[i].equation);
    glBlendBarrierKHR();
    draw_rect(p, 8, 8, 48, 40, 0);
    no_error("an advanced equation");
    glDisable(GL_BLEND);
    color c = {0, 0, 0, 1};
    for (int k = 0; k < 3; k++) {
        float s = A[k], d = B[k];
        c[k] = (const float[]){s * d, s + d - s * d, fminf(s, d), fmaxf(s, d), fabsf(s - d), s + d - 2 * s * d}[i];
    }
    put(&t, 8, 8, 48, 40, c);
    check_blended(&t, 1, advanced[i].name);
}

// ---------------------------------------------------------------- formats

// Negative numbers if the format has them. Shaders show them without the sign.
static const struct { const char *name, *needs; GLenum internal, format, type; int parts, sign, srgb, renders; } more_formats[] = {
    {"rgba-float", "GL_OES_texture_float", GL_RGBA, GL_RGBA, GL_FLOAT, 4, 1, 0, 0},
    {"rgb-float", "GL_OES_texture_float", GL_RGB, GL_RGB, GL_FLOAT, 3, 1, 0, 0},
    {"rgba-half", "GL_OES_texture_half_float", GL_RGBA, GL_RGBA, GL_HALF_FLOAT_OES, 4, 1, 0, 0},
    {"red-half", "GL_EXT_texture_rg", GL_RED, GL_RED, GL_HALF_FLOAT_OES, 1, 1, 0, 0},
    {"r16", "GL_EXT_texture_norm16", GL_R16_EXT, GL_RED, GL_UNSIGNED_SHORT, 1, 0, 0, 1},
    {"rg16", "GL_EXT_texture_norm16", GL_RG16_EXT, GL_RG, GL_UNSIGNED_SHORT, 2, 0, 0, 1},
    {"rgb16", "GL_EXT_texture_norm16", GL_RGB16_EXT, GL_RGB, GL_UNSIGNED_SHORT, 3, 0, 0, 0},
    {"rgba16", "GL_EXT_texture_norm16", GL_RGBA16_EXT, GL_RGBA, GL_UNSIGNED_SHORT, 4, 0, 0, 1},
    {"r16-snorm", "GL_EXT_texture_norm16", GL_R16_SNORM_EXT, GL_RED, GL_SHORT, 1, 1, 0, 0},
    {"rg16-snorm", "GL_EXT_texture_norm16", GL_RG16_SNORM_EXT, GL_RG, GL_SHORT, 2, 1, 0, 0},
    {"rgba16-snorm", "GL_EXT_texture_norm16", GL_RGBA16_SNORM_EXT, GL_RGBA, GL_SHORT, 4, 1, 0, 0},
    {"sr8", "GL_EXT_texture_sRGB_R8", GL_SR8_EXT, GL_RED, GL_UNSIGNED_BYTE, 1, 0, 1, 0},
    {"srg8", "GL_EXT_texture_sRGB_RG8", GL_SRG8_EXT, GL_RG, GL_UNSIGNED_BYTE, 2, 0, 1, 0},
    {"srgb-alpha", "GL_EXT_sRGB", GL_SRGB_ALPHA_EXT, GL_SRGB_ALPHA_EXT, GL_UNSIGNED_BYTE, 4, 0, 1, 0},
};
enum { MORE_FORMATS = sizeof more_formats / sizeof *more_formats };

static int stored_number(GLenum type, float v, unsigned char *to) {
    uint16_t half;
    int e;
    float m = frexpf(fabsf(v), &e);
    switch (type) {
    case GL_FLOAT: memcpy(to, &v, 4); return 4;
    case GL_UNSIGNED_BYTE: *to = (unsigned char)lroundf(v * 255); return 1;
    case GL_UNSIGNED_SHORT: half = (uint16_t)lroundf(v * 65535); break;
    case GL_SHORT: half = (uint16_t)(int16_t)lroundf(v * 32767); break;
    default: half = (uint16_t)((v < 0) << 15 | (e + 14) << 10 | (int)((m * 2 - 1) * 1024)); // a half float
    }
    memcpy(to, &half, 2);
    return 2;
}

static void more_format(int i) {
    static struct target t;
    static struct format f;
    static unsigned char data[W * H * 16];
    need(more_formats[i].needs);
    f = (struct format){more_formats[i].name, more_formats[i].internal, more_formats[i].format, more_formats[i].type, more_formats[i].parts, 1, 0, 0};
    unsigned char *to = data;
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            const float *c = palette[(x / 8 + y / 8) & 3];
            memcpy(t.want[y][x], c, sizeof(color));
            for (int k = 0; k < f.parts; k++) {
                float v = more_formats[i].srgb && k < 3 ? to_srgb(c[k]) : c[k];
                to += stored_number(f.type, more_formats[i].sign ? -v : v, to);
            }
        }
    t.f = &f;
    glGenTextures(1, &t.tex);
    glBindTexture(GL_TEXTURE_2D, t.tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, (GLint)f.internal, W, H, 0, f.format, f.type, data);
    no_error("glTexImage2D");
    GLuint p = program(RECT_VS, "#version 300 es\nprecision highp float;\nuniform highp sampler2D t;\nout vec4 o;\n"
                                "void main() { o = abs(texelFetch(t, ivec2(gl_FragCoord.xy), 0)); }\n");
    if (f.srgb) f.tol = 2;
    look(&t, p, 0, "after the upload");
    if (!more_formats[i].renders) return;
    t.fbo = framebuffer(t.tex, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) fail("cannot be rendered to");
    rect(&t, 10, 10, 50, 40, 0, C);
    check(&t, "after a draw");
}

// Blocks with a single color each.
static const struct { const char *name, *needs; GLenum format; int bytes, srgb; } more_blocks[] = {
    {"dxt1", "GL_EXT_texture_compression_dxt1", GL_COMPRESSED_RGB_S3TC_DXT1_EXT, 8, 0},
    {"dxt3", "GL_EXT_texture_compression_s3tc", GL_COMPRESSED_RGBA_S3TC_DXT3_EXT, 16, 0},
    {"dxt5", "GL_EXT_texture_compression_s3tc", GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, 16, 0},
    {"dxt1-srgb", "GL_EXT_texture_compression_s3tc_srgb", GL_COMPRESSED_SRGB_S3TC_DXT1_EXT, 8, 1},
    {"rgtc1", "GL_EXT_texture_compression_rgtc", GL_COMPRESSED_RED_RGTC1_EXT, 8, 0},
    {"rgtc2", "GL_EXT_texture_compression_rgtc", GL_COMPRESSED_RED_GREEN_RGTC2_EXT, 16, 0},
    {"bptc", "GL_EXT_texture_compression_bptc", GL_COMPRESSED_RGBA_BPTC_UNORM_EXT, 16, 0},
};
enum { MORE_BLOCKS = sizeof more_blocks / sizeof *more_blocks };

static void block_bits(unsigned char *block, int *at, int bits, unsigned value) {
    for (int k = 0; k < bits; k++, ++*at) block[*at / 8] |= (unsigned char)((value >> k & 1) << *at % 8);
}
static void more_block(int i) {
    static struct target t;
    static unsigned char data[16 * 16 * 16];
    static struct format f;
    need(more_blocks[i].needs);
    int bytes = more_blocks[i].bytes, channels = i == 4 ? 1 : i == 5 ? 2 : 0;
    f = (struct format){more_blocks[i].name, 0, 0, 0, channels ? channels : 4, i == 6 || channels ? 1 : 6, 0, 0};
    t.f = &f;
    for (int by = 0; by < 16; by++)
        for (int bx = 0; bx < 16; bx++) {
            unsigned char *block = data + bytes * (16 * by + bx);
            const float *c = palette[(bx + by) & 3];
            float v[3];
            for (int k = 0; k < 3; k++) v[k] = more_blocks[i].srgb ? to_srgb(c[k]) : c[k];
            int at = 0;
            if (channels) {
                for (int k = 0; k < channels; k++) block[8 * k] = block[8 * k + 1] = (unsigned char)lroundf(v[k] * 255);
            } else if (i == 6) { // the mode with one pair of colors
                block_bits(block, &at, 7, 64);
                for (int k = 0; k < 4; k++) for (int end = 0; end < 2; end++) block_bits(block, &at, 7, k < 3 ? (unsigned)lroundf(v[k] * 255) >> 1 : 127);
                block_bits(block, &at, 2, 3);
            } else {
                unsigned word = (unsigned)lroundf(v[0] * 31) << 11 | (unsigned)lroundf(v[1] * 63) << 5 | (unsigned)lroundf(v[2] * 31);
                if (bytes == 16) memset(block, 255, i == 1 ? 8 : 2), block += 8;
                block[0] = block[2] = (unsigned char)word, block[1] = block[3] = (unsigned char)(word >> 8);
            }
            put(&t, 4 * bx, 4 * by, 4 * bx + 4, 4 * by + 4, c);
        }
    glGenTextures(1, &t.tex);
    glBindTexture(GL_TEXTURE_2D, t.tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glCompressedTexImage2D(GL_TEXTURE_2D, 0, more_blocks[i].format, W, H, 0, 256 * bytes, data);
    no_error("glCompressedTexImage2D");
    check(&t, "blocks of one color");
}

// ---------------------------------------------------------------- samplers

enum { E_BYTES, E_HALVES, E_SIGNED, E_UNSIGNED, E_ONCE, E_DECODE, E_SAMPLERS };
static const char *const sampler_kinds[] = {"border-bytes", "border-halves", "border-signed", "border-unsigned", "mirror-once", "decode"};
static void sampler_state(int kind) {
    static struct target t;
    static unsigned char bytes[4][4];
    static int32_t words[4][4];
    need(kind == E_ONCE ? "GL_EXT_texture_mirror_clamp_to_edge" : kind == E_DECODE ? "GL_EXT_texture_sRGB_decode" : "GL_EXT_texture_border_clamp");
    COMMAND(PFNGLTEXPARAMETERIIVEXTPROC, glTexParameterIivEXT);
    COMMAND(PFNGLTEXPARAMETERIUIVEXTPROC, glTexParameterIuivEXT);
    COMMAND(PFNGLTEXPARAMETERFVPROC, glTexParameterfv);
    if (!make(&t, RGBA8, 0)) return;
    clear(&t, D, -1);
    for (int k = 0; k < 4; k++)
        for (int c = 0; c < 4; c++) bytes[k][c] = (unsigned char)lroundf(palette[k][c] * 255), words[k][c] = bytes[k][c] * (kind == E_SIGNED ? -1 : 1);
    GLuint tex;
    glActiveTexture(GL_TEXTURE0);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    static const GLenum internals[] = {GL_RGBA8, GL_RGBA16F, GL_RGBA32I, GL_RGBA32UI, GL_RGBA8, GL_SRGB8_ALPHA8};
    int whole = kind == E_SIGNED || kind == E_UNSIGNED;
    if (whole) glTexImage2D(GL_TEXTURE_2D, 0, (GLint)internals[kind], 2, 2, 0, GL_RGBA_INTEGER, kind == E_SIGNED ? GL_INT : GL_UNSIGNED_INT, words);
    else if (kind == E_HALVES) {
        static float numbers[4][4];
        for (int k = 0; k < 16; k++) numbers[k / 4][k % 4] = palette[k / 4][k % 4];
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, 2, 2, 0, GL_RGBA, GL_FLOAT, numbers);
    } else glTexImage2D(GL_TEXTURE_2D, 0, (GLint)internals[kind], 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, bytes);
    GLint wrap = kind == E_ONCE ? GL_MIRROR_CLAMP_TO_EDGE_EXT : kind == E_DECODE ? GL_CLAMP_TO_EDGE : GL_CLAMP_TO_BORDER_EXT;
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, wrap);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, wrap);
    // Above one only if the texels can be.
    const color border = {kind == E_HALVES ? 3 : 0.4f, 0.2f, 0.8f, 1};
    const GLint numbers[4] = {-70000, 102, -204, 255};
    const GLuint naturals[4] = {70000, 102, 204, 255};
    if (kind == E_SIGNED) glTexParameterIivEXT(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR_EXT, numbers);
    else if (kind == E_UNSIGNED) glTexParameterIuivEXT(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR_EXT, naturals);
    else if (wrap == GL_CLAMP_TO_BORDER_EXT) glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR_EXT, border);
    else if (kind == E_DECODE) glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SRGB_DECODE_EXT, GL_SKIP_DECODE_EXT);
    no_error("the state of the sampler");
    char fs[500];
    snprintf(fs, sizeof fs, "#version 300 es\nprecision highp float;\nuniform highp %ssampler2D t;\nout vec4 o;\n"
             "void main() {\n    vec4 c = vec4(texture(t, gl_FragCoord.xy / 16.0 - 2.0))%s;\n    o = vec4(c.r > 2.0 ? c.r / 7.5 : c.r, c.gba);\n}\n",
             kind == E_SIGNED ? "i" : kind == E_UNSIGNED ? "u" : "", whole ? (kind == E_SIGNED ? " / vec4(-255.0, 255.0, -255.0, 255.0)" : " / 255.0") : "");
    GLuint p = program(RECT_VS, fs);
    draw_rect(p, 0, 0, W, H, 0);
    no_error("the draw");
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            int tx = (int)floorf((x + .5f) / 8 - 4), ty = (int)floorf((y + .5f) / 8 - 4), inside = tx >= 0 && tx < 2 && ty >= 0 && ty < 2;
            color c = {whole ? 1 : .4f, whole ? .4f : .2f, .8f, 1};
            if (kind >= E_ONCE || inside) {
                int ax = tx < 0 ? -1 - tx : tx, ay = ty < 0 ? -1 - ty : ty;
                if (kind != E_ONCE) ax = tx < 0 ? 0 : tx, ay = ty < 0 ? 0 : ty;
                memcpy(c, palette[(ax > 1 ? 1 : ax) + 2 * (ay > 1 ? 1 : ay)], sizeof c);
                // Negative numbers stay so in red and blue only, and green below zero is black.
                if (kind == E_SIGNED) c[1] = 0, c[3] = 0;
            }
            put(&t, x, y, x + 1, y + 1, c);
        }
    check(&t, sampler_kinds[kind]);
}

// ---------------------------------------------------------------- messages

static struct { int calls; GLenum source, type, severity; GLuint id; char text[200]; } heard;
static void GL_APIENTRY hear(GLenum source, GLenum type, GLuint id, GLenum severity, GLsizei length, const GLchar *text, const void *user) {
    if (user != &heard) fail("another pointer for the callback");
    if (length != (GLsizei)strlen(text)) fail("a length of %d for a message with %zu bytes", length, strlen(text));
    heard.calls++, heard.source = source, heard.type = type, heard.id = id, heard.severity = severity;
    snprintf(heard.text, sizeof heard.text, "%s", text);
}

static void messages(int arg) {
    (void)arg;
    need("GL_KHR_debug");
    COMMAND(PFNGLDEBUGMESSAGECALLBACKKHRPROC, glDebugMessageCallbackKHR);
    COMMAND(PFNGLDEBUGMESSAGEINSERTKHRPROC, glDebugMessageInsertKHR);
    COMMAND(PFNGLDEBUGMESSAGECONTROLKHRPROC, glDebugMessageControlKHR);
    COMMAND(PFNGLPUSHDEBUGGROUPKHRPROC, glPushDebugGroupKHR);
    COMMAND(PFNGLPOPDEBUGGROUPKHRPROC, glPopDebugGroupKHR);
    COMMAND(PFNGLOBJECTLABELKHRPROC, glObjectLabelKHR);
    COMMAND(PFNGLGETOBJECTLABELKHRPROC, glGetObjectLabelKHR);
    glEnable(GL_DEBUG_OUTPUT_KHR);
    glEnable(GL_DEBUG_OUTPUT_SYNCHRONOUS_KHR);
    glDebugMessageCallbackKHR(hear, &heard);
    no_error("the callback");
    heard.calls = 0;
    glEnable(0x1234);
    if (heard.calls != 1 || heard.type != GL_DEBUG_TYPE_ERROR_KHR || heard.source != GL_DEBUG_SOURCE_API_KHR) fail("%d messages, type 0x%x, for an error", heard.calls, heard.type);
    if (glGetError() != GL_INVALID_ENUM) fail("the error itself is gone");
    heard.calls = 0;
    glDebugMessageInsertKHR(GL_DEBUG_SOURCE_APPLICATION_KHR, GL_DEBUG_TYPE_OTHER_KHR, 42, GL_DEBUG_SEVERITY_HIGH_KHR, -1, "hello");
    if (heard.calls != 1 || heard.id != 42 || strcmp(heard.text, "hello")) fail("%d messages, \"%s\", for one of the program", heard.calls, heard.text);
    glPushDebugGroupKHR(GL_DEBUG_SOURCE_APPLICATION_KHR, 7, -1, "a group");
    if (heard.type != GL_DEBUG_TYPE_PUSH_GROUP_KHR || strcmp(heard.text, "a group")) fail("\"%s\" for a group", heard.text);
    const GLuint id = 42;
    glDebugMessageControlKHR(GL_DEBUG_SOURCE_APPLICATION_KHR, GL_DEBUG_TYPE_OTHER_KHR, GL_DONT_CARE, 1, &id, GL_FALSE);
    heard.calls = 0;
    glDebugMessageInsertKHR(GL_DEBUG_SOURCE_APPLICATION_KHR, GL_DEBUG_TYPE_OTHER_KHR, 42, GL_DEBUG_SEVERITY_HIGH_KHR, -1, "not this");
    if (heard.calls) fail("a message that is turned off");
    glPopDebugGroupKHR();
    if (heard.type != GL_DEBUG_TYPE_POP_GROUP_KHR) fail("no message for the end of the group");
    heard.calls = 0;
    glDebugMessageInsertKHR(GL_DEBUG_SOURCE_APPLICATION_KHR, GL_DEBUG_TYPE_OTHER_KHR, 42, GL_DEBUG_SEVERITY_HIGH_KHR, -1, "again");
    if (heard.calls != 1) fail("the filter outlives its group");
    GLuint b;
    char label[20] = "";
    GLsizei n = 0;
    glGenBuffers(1, &b);
    glBindBuffer(GL_ARRAY_BUFFER, b);
    glObjectLabelKHR(GL_BUFFER_KHR, b, -1, "a buffer with a name");
    glGetObjectLabelKHR(GL_BUFFER_KHR, b, 9, &n, label);
    if (n != 8 || strcmp(label, "a buffer")) fail("the label \"%s\" with %d bytes", label, n);
    no_error("messages and labels");
    glDisable(GL_DEBUG_OUTPUT_KHR);
}

// ---------------------------------------------------------------- buffers as textures

static const struct { const char *name; GLenum internal; int words; const char *sampler, *scale, *image; } texel_kinds[] = {
    {"rgba8", GL_RGBA8, 1, "samplerBuffer", "", "rgba8"},
    {"rgba32f", GL_RGBA32F, 4, "samplerBuffer", "", "rgba32f"},
    {"rgba8ui", GL_RGBA8UI, 1, "usamplerBuffer", " / 255.0", "rgba8ui"},
    {"rgba32i", GL_RGBA32I, 4, "isamplerBuffer", " / -255.0", "rgba32i"},
};
enum { TEXEL_KINDS = sizeof texel_kinds / sizeof *texel_kinds, TEXELS_PIXEL = 0, TEXELS_VERTEX, TEXELS_RANGE, TEXELS_KERNEL, TEXELS_WAYS };
static const char *const texel_ways[] = {"pixel", "vertex", "range", "kernel"};

static void fill_texels(int kind, unsigned char *to, int i, const float *c) {
    for (int k = 0; k < 4; k++) {
        int32_t v = (int32_t)lroundf(c[k] * 255);
        if (texel_kinds[kind].words == 1) to[4 * i + k] = (unsigned char)v;
        else if (kind == 1) memcpy(to + 16 * i + 4 * k, &c[k], 4);
        else v = -v, memcpy(to + 16 * i + 4 * k, &v, 4);
    }
}

static void buffer_texels(int arg) {
    int kind = arg % TEXEL_KINDS, way = arg / TEXEL_KINDS, bytes = 4 * texel_kinds[kind].words, start = 0;
    static struct target t;
    static unsigned char data[2][W * H * 16];
    char vs[700], fs[700];
    need("GL_EXT_texture_buffer");
    COMMAND(PFNGLTEXBUFFEREXTPROC, glTexBufferEXT);
    COMMAND(PFNGLTEXBUFFERRANGEEXTPROC, glTexBufferRangeEXT);
    if (!make(&t, RGBA8, 0)) return;
    clear(&t, D, -1);
    // Each of the four by four tiles has a color, in the second round another one.
    for (int round = 0; round < 2; round++)
        for (int i = 0; i < W * H; i++) fill_texels(kind, data[round], i, palette[((way == TEXELS_VERTEX ? i : i % W / 16 + i / W / 16) + round) & 3]);
    const char *sampler = texel_kinds[kind].sampler, *scale = texel_kinds[kind].scale;
    GLuint buffer, tex, other, source, kernel = 0;
    glGenBuffers(1, &buffer);
    glGenBuffers(1, &source);
    glBindBuffer(GL_TEXTURE_BUFFER_EXT, buffer);
    if (way == TEXELS_RANGE) glGetIntegerv(GL_TEXTURE_BUFFER_OFFSET_ALIGNMENT_EXT, &start), start *= 3;
    glBufferData(GL_TEXTURE_BUFFER_EXT, start + W * H * bytes, 0, GL_DYNAMIC_DRAW);
    glGenTextures(1, &tex);
    glGenTextures(1, &other);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_BUFFER_EXT, tex);
    if (start) glTexBufferRangeEXT(GL_TEXTURE_BUFFER_EXT, texel_kinds[kind].internal, buffer, start, W * H * bytes);
    else glTexBufferEXT(GL_TEXTURE_BUFFER_EXT, texel_kinds[kind].internal, buffer);
    no_error("a texture with a buffer");
    // Sixteen instances with a color each, or one with texels for all pixels.
    static const char HEAD[] = "#version 310 es\n#extension GL_EXT_texture_buffer : require\nprecision highp float;\n";
    snprintf(vs, sizeof vs, "%slayout(location = 0) in vec2 p;\nuniform highp %s t;\nflat out vec4 c;\n"
             "void main() {\n    c = vec4(texelFetch(t, gl_InstanceID))%s;\n"
             "    vec2 at = (p * %s + vec2(gl_InstanceID & 3, gl_InstanceID >> 2)) / 4.0;\n    gl_Position = vec4(at * 2.0 - 1.0, 0.0, 1.0);\n}\n",
             HEAD, sampler, scale, way == TEXELS_VERTEX ? "1.0" : "4.0");
    if (way == TEXELS_VERTEX) snprintf(fs, sizeof fs, "%sflat in vec4 c;\nout vec4 o;\nvoid main() { o = c; }\n", HEAD);
    else snprintf(fs, sizeof fs, "%suniform highp %s t;\nflat in vec4 c;\nout vec4 o;\n"
                  "void main() {\n    ivec2 at = ivec2(gl_FragCoord.xy);\n    o = vec4(texelFetch(t, at.x + 64 * at.y))%s;\n}\n", HEAD, sampler, scale);
    GLuint p = program(vs, fs);
    if (way == TEXELS_KERNEL) {
        char cs[700];
        snprintf(cs, sizeof cs, "%slayout(local_size_x = 64) in;\nuniform highp %s from;\nlayout(%s, binding = 2) writeonly uniform highp %simageBuffer to;\n"
                 "void main() {\n    int i = int(gl_GlobalInvocationID.x);\n    if (textureSize(from) == imageSize(to)) imageStore(to, i, texelFetch(from, i));\n}\n",
                 HEAD, sampler, texel_kinds[kind].image, kind == 2 ? "u" : kind == 3 ? "i" : "");
        kernel = stage_program(GL_COMPUTE_SHADER, cs);
    }
    for (int round = 0; round < 2; round++) {
        if (kernel) { // by a dispatch, from another buffer
            glBindBuffer(GL_TEXTURE_BUFFER_EXT, source);
            glBufferData(GL_TEXTURE_BUFFER_EXT, W * H * bytes, data[round], GL_STATIC_DRAW);
            glBindTexture(GL_TEXTURE_BUFFER_EXT, other);
            glTexBufferEXT(GL_TEXTURE_BUFFER_EXT, texel_kinds[kind].internal, source);
            glBindImageTexture(2, tex, 0, GL_FALSE, 0, GL_WRITE_ONLY, texel_kinds[kind].internal);
            glUseProgram(kernel);
            glDispatchCompute(W * H / 64, 1, 1);
            glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
            glBindTexture(GL_TEXTURE_BUFFER_EXT, tex);
            no_error("a dispatch that stores texels");
        } else {
            glBindBuffer(GL_TEXTURE_BUFFER_EXT, buffer);
            glBufferSubData(GL_TEXTURE_BUFFER_EXT, start, W * H * bytes, data[round]);
        }
        glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
        glViewport(0, 0, W, H);
        glUseProgram(p);
        glBindVertexArray(unit_square());
        glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, way == TEXELS_VERTEX ? 16 : 1);
        no_error("a draw that reads texels of a buffer");
        for (int i = 0; i < 16; i++) {
            int x = 16 * (i & 3), y = 16 * (i >> 2);
            put(&t, x, y, x + 16, y + 16, palette[((way == TEXELS_VERTEX ? i : (i & 3) + (i >> 2)) + round) & 3]);
        }
        check(&t, round ? "other texels" : "the texels");
    }
}

static void add_extensions(void) {
    add(extension_names, 0, "extension-names");
    for (int i = 0; i < OLD_SHADERS; i++) add(old_shader, i, "extension-shader-%s", old_shaders[i].name);
    for (int i = 0; i < 4; i++) add(several_draws, i, "extension-draws-%s%s", i & 1 ? "elements" : "arrays", i & 2 ? "-empty" : "");
    for (int i = 0; i < ADVANCED; i++) add(advanced_blending, i, "extension-blend-%s", advanced[i].name);
    for (int i = 0; i < MORE_FORMATS; i++) add(more_format, i, "extension-format-%s", more_formats[i].name);
    for (int i = 0; i < MORE_BLOCKS; i++) add(more_block, i, "extension-block-%s", more_blocks[i].name);
    for (int i = 0; i < E_SAMPLERS; i++) add(sampler_state, i, "extension-%s", sampler_kinds[i]);
    add(messages, 0, "extension-messages");
    for (int i = 0; i < TEXEL_KINDS * TEXELS_WAYS; i++) add(buffer_texels, i, "texels-%s-%s", texel_ways[i / TEXEL_KINDS], texel_kinds[i % TEXEL_KINDS].name);
}
