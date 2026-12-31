// Images of floats, a part of glcheck.c. The numbers are ones that the format has,
// so that all of their bits have to come back. The model keeps these bits.

struct floats {
    const char *name;
    GLenum internal, format, type;
    int parts, fraction, sign; // numbers in a texel, bits of a fraction, and whether there are negative ones
};
// Passes draw to the first ones.
static const struct floats float_formats[] = {
    {"r16f", GL_R16F, GL_RED, GL_HALF_FLOAT, 1, 10, 1},
    {"rg16f", GL_RG16F, GL_RG, GL_HALF_FLOAT, 2, 10, 1},
    {"rgba16f", GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT, 4, 10, 1},
    {"r32f", GL_R32F, GL_RED, GL_FLOAT, 1, 23, 1},
    {"rg32f", GL_RG32F, GL_RG, GL_FLOAT, 2, 23, 1},
    {"rgba32f", GL_RGBA32F, GL_RGBA, GL_FLOAT, 4, 23, 1},
    {"r11g11b10f", GL_R11F_G11F_B10F, GL_RGB, GL_UNSIGNED_INT_10F_11F_11F_REV, 3, 5, 0},
    {"rgb16f", GL_RGB16F, GL_RGB, GL_HALF_FLOAT, 3, 10, 1},
    {"rgb32f", GL_RGB32F, GL_RGB, GL_FLOAT, 3, 23, 1},
    {"rgb9e5", GL_RGB9_E5, GL_RGB, GL_UNSIGNED_INT_5_9_9_9_REV, 3, 8, 0},
};
enum { FLOATS = sizeof float_formats / sizeof *float_formats, FLOAT_TARGETS = 7, RGBA32F_TARGET = 5 };
#define ONE_BITS 0x3f800000u

static float as_float(uint32_t bits) {
    float v;
    memcpy(&v, &bits, 4);
    return v;
}
// A number from 2^-8 to 2^8 with as many bits as the format has. Shaders do the same.
static uint32_t float_of(const struct floats *f, uint32_t v) {
    uint32_t known = 0x7fffffu >> (23 - f->fraction) << (23 - f->fraction);
    return (v & known) | ((v >> 23 & 15) + 119) << 23 | (f->sign ? v & 0x80000000u : 0);
}
static void any_floats(const struct floats *f, numbers n) {
    uint32_t e = whole_next() & 15;
    for (int i = 0; i < 4; i++) {
        uint32_t v = whole_next();
        if (f->type == GL_UNSIGNED_INT_5_9_9_9_REV) n[i] = bits_of(ldexpf(v >> 23, (int)e - 14)); // one exponent for all
        else n[i] = v >> 27 == 3 ? 0 : float_of(f, v);
        if (i >= f->parts) n[i] = i == 3 ? ONE_BITS : 0;
    }
}
static uint32_t half_of(uint32_t bits) { // of a number that a half float has
    return bits == 0 ? 0 : (bits >> 16 & 0x8000) | ((bits & 0x7fffffff) - (112u << 23)) >> 13;
}
static int float_size(const struct floats *f, GLenum type) { return type == GL_FLOAT ? 4 * f->parts : type == GL_HALF_FLOAT ? 2 * f->parts : 4; }
static void float_store(const struct floats *f, GLenum type, const numbers n, void *to) { // as the program has them
    uint32_t v = 0;
    if (type == GL_FLOAT) memcpy(to, n, 4 * f->parts);
    else if (type == GL_HALF_FLOAT) for (int i = 0; i < f->parts; i++) memcpy((char *)to + 2 * i, &(uint16_t){half_of(n[i])}, 2);
    else if (type == GL_UNSIGNED_INT_10F_11F_11F_REV) v = half_of(n[0]) >> 4 | half_of(n[1]) >> 4 << 11 | half_of(n[2]) >> 5 << 22;
    else {
        float most = fmaxf(as_float(n[0]), fmaxf(as_float(n[1]), as_float(n[2])));
        int e = most > 0 ? ilogbf(most) + 1 : -15;
        for (int i = 0; i < 3; i++) v |= (uint32_t)ldexpf(as_float(n[i]), 9 - e) << 9 * i;
        v |= (uint32_t)(e + 15) << 27;
    }
    if (float_size(f, type) == 4 && type != GL_FLOAT && type != GL_HALF_FLOAT) memcpy(to, &v, 4);
}
static unsigned char *any_float_texels(const struct floats *f, GLenum type, int w, int h, numbers *n) {
    int size = float_size(f, type);
    unsigned char *data = malloc(w * h * size);
    for (int i = 0; i < w * h; i++) any_floats(f, n[i]), float_store(f, type, n[i], data + i * size);
    return data;
}
static void same_floats(int w, int h, const numbers *want, const numbers *got, const char *when) {
    for (int i = 0; i < w * h; i++)
        for (int k = 0; k < 4; k++)
            if (want[i][k] != got[i][k] && as_float(want[i][k]) != as_float(got[i][k])) // zeros have two forms
                fail("%s, number %d of texel %d,%d is %.9g instead of %.9g", when, k, i % w, i / w, as_float(got[i][k]), as_float(want[i][k]));
}
static GLuint float_target(const struct floats *f) { // W * H texels in a framebuffer, both bound
    GLuint t = whole_texture(GL_TEXTURE_2D), fbo;
    glTexStorage2D(GL_TEXTURE_2D, 1, f->internal, W, H);
    fbo = framebuffer(t, 0);
    no_error("creating the target");
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) fail("a framebuffer with %s is incomplete", f->name);
    glViewport(0, 0, W, H);
    return fbo;
}
// What a shader finds with this lookup, see `looked_up`.
static void floats_found(const char *sampler, const char *lookup, int k, int w, int h, numbers *out) {
    static GLuint p, fbo;
    static char known[900];
    char text[900];
    if (!fbo) {
        GLint bound;
        glGetIntegerv(GL_TEXTURE_BINDING_2D, &bound);
        fbo = whole_target(&wholes[RGBA32UI]);
        glBindTexture(GL_TEXTURE_2D, bound);
    }
    snprintf(text, sizeof text, "#version 300 es\nprecision highp float;\nprecision highp int;\nuniform highp sampler%s t;\nuniform int k;\nout uvec4 o;\nvoid main() {\n"
             "  ivec2 p = ivec2(gl_FragCoord.xy);\n  vec2 a = (vec2(p) + 0.5) / float(textureSize(t, 0).x) * 2.0 - 1.0; // from -1 to 1\n"
             "  o = floatBitsToUint(%s);\n}\n", sampler, lookup);
    if (strcmp(text, known)) p = program(RECT_VS, strcpy(known, text));
    glUseProgram(p);
    glUniform1i(glGetUniformLocation(p, "k"), k);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glViewport(0, 0, W, H);
    draw_rect(p, 0, 0, w, h, 0);
    glReadPixels(0, 0, w, h, GL_RGBA_INTEGER, GL_UNSIGNED_INT, out);
    no_error("looking at the texture");
}
static void check_float_texture(GLuint t, int w, int h, const char *when) {
    glBindTexture(GL_TEXTURE_2D, t);
    floats_found("2D", FETCH, 0, w, h, whole_got);
    same_floats(w, h, whole_want, whole_got, when);
}
// What glReadPixels finds in the bound framebuffer, in both forms that a program can ask for.
static void check_float_pixels(const struct floats *f, const char *when) {
    static unsigned char own[W * H * 16];
    GLint format = 0, type = 0;
    glReadPixels(0, 0, W, H, GL_RGBA, GL_FLOAT, whole_got);
    no_error("glReadPixels");
    same_floats(W, H, whole_want, whole_got, when);
    glGetIntegerv(GL_IMPLEMENTATION_COLOR_READ_FORMAT, &format);
    glGetIntegerv(GL_IMPLEMENTATION_COLOR_READ_TYPE, &type);
    no_error("asking for the format to read");
    if ((GLenum)format != f->format || (GLenum)type != f->type) return; // another one is fine, too
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, W, H, format, type, own);
    glPixelStorei(GL_PACK_ALIGNMENT, 4);
    no_error("glReadPixels with the format of the driver");
    for (int i = 0; i < W * H; i++) {
        unsigned char want[16];
        int size = float_size(f, f->type);
        float_store(f, f->type, whole_want[i], want);
        if (memcmp(want, own + i * size, size)) fail("%s, texel %d,%d is wrong as the driver wants it read", when, i % W, i / W);
    }
}

// Textures that programs upload.
enum { FU_DEFINED, FU_FLOATS, FU_HALVES, FU_PARTS, FU_ARRAY, FU_VOLUME, FU_CUBE, FU_WAYS };
static const char *const float_uploads[] = {"defined", "asfloats", "ashalves", "parts", "array", "volume", "cube"};
static void float_uploaded(int arg) {
    const struct floats *f = &float_formats[arg / FU_WAYS];
    int way = arg % FU_WAYS, w = 37, h = 21;
    GLenum type = way == FU_FLOATS ? GL_FLOAT : way == FU_HALVES ? GL_HALF_FLOAT : f->type;
    if (type == GL_HALF_FLOAT && f->type == GL_FLOAT) skip("it takes no half floats");
    whole_seed = arg;
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    if (way < FU_ARRAY) {
        GLuint t = whole_texture(GL_TEXTURE_2D);
        unsigned char *data = any_float_texels(f, type, w, h, whole_want);
        glTexImage2D(GL_TEXTURE_2D, 0, f->internal, w, h, 0, f->format, type, data);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        no_error("glTexImage2D");
        for (int round = 0; round < 3 && way != FU_DEFINED; round++) { // before the first draw, and after it
            int x = 3 + 5 * round, y = 2 + 3 * round, pw = 11 + round, ph = 7;
            static numbers part[W * H];
            if (round) check_float_texture(t, w, h, "after a part has changed");
            unsigned char *some = any_float_texels(f, type, pw, ph, part);
            glTexSubImage2D(GL_TEXTURE_2D, 0, x, y, pw, ph, f->format, type, some);
            no_error("glTexSubImage2D");
            for (int i = 0; i < pw * ph; i++) memcpy(whole_want[(y + i / pw) * w + x + i % pw], part[i], sizeof *part);
            free(some);
        }
        check_float_texture(t, w, h, "in the texture");
        free(data);
        return;
    }
    enum { SIDE = 17, IMAGES = 6 };
    static numbers image[IMAGES][SIDE * SIDE];
    GLenum target = way == FU_ARRAY ? GL_TEXTURE_2D_ARRAY : way == FU_VOLUME ? GL_TEXTURE_3D : GL_TEXTURE_CUBE_MAP;
    whole_texture(target);
    if (way != FU_CUBE) glTexStorage3D(target, 1, f->internal, SIDE, SIDE, IMAGES);
    for (int i = 0; i < IMAGES; i++) {
        unsigned char *data = any_float_texels(f, type, SIDE, SIDE, image[i]);
        if (way == FU_CUBE) glTexImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + i, 0, f->internal, SIDE, SIDE, 0, f->format, type, data);
        else glTexSubImage3D(target, 0, 0, 0, i, SIDE, SIDE, 1, f->format, type, data);
        free(data);
    }
    glTexParameteri(target, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    no_error("uploading the images");
    for (int i = 0; i < IMAGES; i++) {
        if (way == FU_CUBE)
            floats_found("Cube", "texture(t, k == 0 ? vec3(1, -a.y, -a.x) : k == 1 ? vec3(-1, -a.y, a.x) : k == 2 ? vec3(a.x, 1, a.y) : k == 3 ? vec3(a.x, -1, -a.y) : "
                         "k == 4 ? vec3(a.x, -a.y, 1) : vec3(-a.x, -a.y, -1))", i, SIDE, SIDE, whole_got);
        else floats_found(way == FU_ARRAY ? "2DArray" : "3D", "texelFetch(t, ivec3(p, k), 0)", i, SIDE, SIDE, whole_got);
        same_floats(SIDE, SIDE, image[i], whole_got, "in one of the images");
    }
}

// A program that draws other numbers in each pixel. The model does the same.
static GLuint float_drawer(const struct floats *f) {
    static const char *const outs[] = {"", "float", "vec2", "vec3", "vec4"};
    char text[800];
    snprintf(text, sizeof text, "#version 300 es\nprecision highp float;\nprecision highp int;\nuniform uint salt;\nout highp %s o;\n"
             "void main() {\n  uint k = uint(gl_FragCoord.x) + 64u * uint(gl_FragCoord.y) + salt;\n"
             "  uvec4 v = (uvec4(k) * uvec4(2654435761u, 805459861u, 3266489917u, 668265263u)) ^ 0x35u;\n"
             "  v = v & 0x%xu | ((v >> 23 & 15u) + 119u) << 23 | v & 0x%xu;\n  o = %s(uintBitsToFloat(v));\n}\n",
             outs[f->parts], 0x7fffffu >> (23 - f->fraction) << (23 - f->fraction), f->sign ? 0x80000000u : 0, outs[f->parts]);
    return program(RECT_VS, text);
}
static void draw_floats(const struct floats *f, GLuint p, uint32_t salt, int x0, int y0, int x1, int y1, int mask) {
    static const uint32_t factors[4] = {2654435761u, 805459861u, 3266489917u, 668265263u};
    glUseProgram(p);
    glUniform1ui(glGetUniformLocation(p, "salt"), salt);
    glColorMask(mask & 1, mask >> 1 & 1, mask >> 2 & 1, mask >> 3 & 1);
    draw_rect(p, x0, y0, x1, y1, 0);
    glColorMask(1, 1, 1, 1);
    for (int y = y0; y < y1; y++) for (int x = x0; x < x1; x++) for (int i = 0; i < f->parts; i++)
        if (mask >> i & 1) whole_want[y * W + x][i] = float_of(f, (uint32_t)(x + 64 * y + salt) * factors[i] ^ 0x35u);
}
static void clear_floats(const struct floats *f, int x0, int y0, int x1, int y1, int mask, int state) {
    numbers n;
    float c[4];
    any_floats(f, n);
    memcpy(c, n, sizeof c);
    glEnable(GL_SCISSOR_TEST);
    glScissor(x0, y0, x1 - x0, y1 - y0);
    glColorMask(mask & 1, mask >> 1 & 1, mask >> 2 & 1, mask >> 3 & 1);
    if (state) glClearColor(c[0], c[1], c[2], c[3]), glClear(GL_COLOR_BUFFER_BIT);
    else glClearBufferfv(GL_COLOR, 0, c);
    glColorMask(1, 1, 1, 1);
    glDisable(GL_SCISSOR_TEST);
    for (int y = y0; y < y1; y++) for (int x = x0; x < x1; x++)
        for (int i = 0; i < f->parts; i++) if (mask >> i & 1) whole_want[y * W + x][i] = n[i];
}

// Targets of passes.
enum { FD_DRAWN, FD_RENDERBUFFER, FD_KEPT, FD_MASKED, FD_CLEARED, FD_PATCHED, FD_COPIED, FD_DEFINED, FD_BLITTED, FD_BITS, FD_BLENDED, FD_SEVERAL, FD_WAYS };
static const char *const float_draws[] = {"drawn", "renderbuffer", "kept", "masked", "cleared", "patched", "copied", "defined", "blitted", "bits", "blended", "several"};
static void float_drawn(int arg) {
    const struct floats *f = &float_formats[arg / FD_WAYS];
    static numbers drawn[W * H];
    int way = arg % FD_WAYS;
    const char *extensions = (const char *)glGetString(GL_EXTENSIONS);
    if (!strstr(extensions, "GL_EXT_color_buffer_float")) skip("no GL_EXT_color_buffer_float");
    if (way == FD_BLENDED && f->fraction == 23 && !strstr(extensions, "GL_EXT_float_blend")) skip("no GL_EXT_float_blend");
    GLuint fbo, p = float_drawer(f), t = 0;
    whole_seed = arg;
    for (int i = 0; i < W * H; i++) memcpy(whole_want[i], (numbers){0, 0, 0, ONE_BITS}, sizeof *whole_want);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    if (way == FD_RENDERBUFFER) {
        GLuint r;
        glGenRenderbuffers(1, &r);
        glBindRenderbuffer(GL_RENDERBUFFER, r);
        glRenderbufferStorage(GL_RENDERBUFFER, f->internal, W, H);
        glGenFramebuffers(1, &fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, r);
        glViewport(0, 0, W, H);
        no_error("creating the renderbuffer");
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) fail("the framebuffer is incomplete");
    } else {
        GLint bound;
        fbo = float_target(f);
        glGetIntegerv(GL_TEXTURE_BINDING_2D, &bound);
        t = bound;
    }
    if (way != FD_BLENDED) draw_floats(f, p, 0, 0, 0, W, H, 15);
    memcpy(drawn, whole_want, sizeof drawn);
    switch (way) {
    case FD_KEPT: // later passes draw into a part
        for (int i = 0; i < 3; i++) {
            if (i) glFlush();
            else check_float_pixels(f, "after the first pass");
            draw_floats(f, p, 1000 * (i + 1), 5 + 9 * i, 3 * i, 30 + 9 * i, 40 + 3 * i, 15);
        }
        break;
    case FD_MASKED: // some of the numbers
        for (int i = 0; i < 6; i++) draw_floats(f, p, 77 * (i + 1), 10 * i, 4, 10 * i + 14, 60, (const int[]){1, 2, 5, 10, 14, 8}[i]);
        break;
    case FD_CLEARED:
        clear_floats(f, 0, 0, W, H, 15, 0);
        check_float_pixels(f, "after a clear");
        clear_floats(f, 0, 0, W, H, 15, 1);
        draw_floats(f, p, 5, 0, 0, W / 2, H, 15);
        for (int i = 0; i < 6; i++) clear_floats(f, 7 * i, 5 * i, 7 * i + 20, 5 * i + 13, i < 3 ? 15 : i == 3 ? 1 : i == 4 ? 10 : 7, i & 1);
        break;
    case FD_PATCHED: // the program changes what a pass has drawn
        for (int i = 0; i < 2; i++) {
            static numbers part[W * H];
            int x = 9 * i + 2, y = 11 * i + 5, w = 23 + i, h = 19;
            GLenum type = i ? f->type : GL_FLOAT;
            unsigned char *data = any_float_texels(f, type, w, h, part);
            glBindTexture(GL_TEXTURE_2D, t);
            glTexSubImage2D(GL_TEXTURE_2D, 0, x, y, w, h, f->format, type, data);
            no_error("glTexSubImage2D");
            for (int k = 0; k < w * h; k++) memcpy(whole_want[(y + k / w) * W + x + k % w], part[k], sizeof *part);
            free(data);
            if (!i) check_float_texture(t, W, H, "after the first change");
            glBindFramebuffer(GL_FRAMEBUFFER, fbo);
            glViewport(0, 0, W, H);
        }
        draw_floats(f, p, 31, 40, 40, 60, 60, 15);
        break;
    case FD_COPIED: case FD_DEFINED: // into textures that have at least as many bits, or just as many if they are new
        for (int i = 0; i < FLOATS; i++) {
            const struct floats *to = &float_formats[i];
            if (to->parts > f->parts || to->fraction < f->fraction || to->sign < f->sign || to->internal == GL_RGB9_E5) continue;
            GLuint other = whole_texture(GL_TEXTURE_2D);
            glBindFramebuffer(GL_FRAMEBUFFER, fbo);
            if (way == FD_DEFINED) {
                glCopyTexImage2D(GL_TEXTURE_2D, 0, to->internal, 0, 0, W, H, 0);
                if (to->fraction != f->fraction) {
                    GLenum e = glGetError();
                    if (e != GL_INVALID_OPERATION) fail("a copy as %s gives GL error 0x%x", to->name, e);
                    continue;
                }
                for (int k = 0; k < W * H; k++) for (int j = 0; j < 4; j++) whole_want[k][j] = j < to->parts ? drawn[k][j] : j == 3 ? ONE_BITS : 0;
            } else {
                unsigned char *data = any_float_texels(to, to->type, W, H, whole_want);
                glTexImage2D(GL_TEXTURE_2D, 0, to->internal, W, H, 0, to->format, to->type, data);
                free(data);
                glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 5, 9, 12, 3, 40, 50);
                for (int k = 0; k < 40 * 50; k++) memcpy(whole_want[(9 + k / 40) * W + 5 + k % 40], drawn[(3 + k / 40) * W + 12 + k % 40], 4 * to->parts);
            }
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            char when[60];
            snprintf(when, sizeof when, "copied into %s", to->name);
            no_error(when);
            check_float_texture(other, W, H, when);
        }
        return;
    case FD_BLITTED: // turned over and larger
        for (int i = 0; i < FLOAT_TARGETS; i++) {
            const struct floats *to = &float_formats[i];
            if (to->fraction < f->fraction || to->sign < f->sign) continue;
            GLuint other = float_target(to), q = float_drawer(to);
            for (int k = 0; k < W * H; k++) memcpy(whole_want[k], (numbers){0, 0, 0, ONE_BITS}, sizeof *whole_want);
            draw_floats(to, q, 3, 0, 0, W, H, 15);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, other);
            glBlitFramebuffer(4, 6, 24, 26, 50, 2, 10, 42, GL_COLOR_BUFFER_BIT, GL_NEAREST);
            no_error("glBlitFramebuffer");
            for (int k = 0; k < 40 * 40; k++) memcpy(whole_want[(2 + k / 40) * W + 10 + k % 40], drawn[(6 + k / 40 / 2) * W + 23 - k % 40 / 2], 4 * to->parts);
            char when[60];
            snprintf(when, sizeof when, "in %s", to->name);
            glBindFramebuffer(GL_FRAMEBUFFER, other);
            check_float_pixels(to, when);
        }
        return;
    case FD_BITS: { // glCopyImageSubData into integers with texels of the same size
        PFNGLCOPYIMAGESUBDATAPROC copy_image = (PFNGLCOPYIMAGESUBDATAPROC)eglGetProcAddress("glCopyImageSubData");
        if (!copy_image) copy_image = (PFNGLCOPYIMAGESUBDATAPROC)eglGetProcAddress("glCopyImageSubDataEXT");
        if (!copy_image) skip("no glCopyImageSubData");
        for (int i = 0; i < WHOLE_TARGETS; i++) {
            const struct whole *to = &wholes[i];
            if (whole_size(to) != float_size(f, f->type)) continue;
            GLint other;
            whole_target(to);
            glGetIntegerv(GL_TEXTURE_BINDING_2D, &other);
            unsigned char *data = any_texels(to, W, H, 0, whole_want);
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, W, H, to->format, to->type, data);
            free(data);
            copy_image(t, GL_TEXTURE_2D, 0, 3, 7, 0, other, GL_TEXTURE_2D, 0, 20, 1, 0, 33, 44, 1);
            no_error("glCopyImageSubData");
            for (int k = 0; k < 33 * 44; k++) {
                unsigned char bytes[16];
                numbers n = {0, 0, 0, 1};
                uint32_t packed;
                float_store(f, f->type, drawn[(7 + k / 33) * W + 3 + k % 33], bytes);
                memcpy(&packed, bytes, 4);
                for (int j = 0; j < to->parts; j++) {
                    uint32_t v = 0;
                    if (to->bits == 10) v = packed >> 10 * j;
                    else memcpy(&v, bytes + j * to->bits / 8, to->bits / 8);
                    n[j] = fitting(to, j, v);
                }
                memcpy(whole_want[(1 + k / 33) * W + 20 + k % 33], n, sizeof n);
            }
            char when[60];
            snprintf(when, sizeof when, "the bits in %s", to->name);
            check_texture(to, other, W, H, when);
        }
        return;
    }
    case FD_BLENDED: { // small numbers, whose sums and halves need no rounding
        static const color first = {3.5f, 2, .75f, 1}, next = {1.5f, 1, 3.25f, .5f};
        for (int i = 0; i < W * H; i++) for (int k = 0; k < 4; k++) whole_want[i][k] = bits_of(k < f->parts ? first[k] : k == 3 ? 1 : 0);
        glClearBufferfv(GL_COLOR, 0, first);
        glEnable(GL_BLEND);
        for (int i = 0; i < 3; i++) {
            int x0 = 20 * i, x1 = x0 + 24; // parts of the last ones on top of the ones before
            glBlendFunc(i == 1 ? GL_SRC_ALPHA : GL_ONE, i == 1 ? GL_ONE_MINUS_SRC_ALPHA : GL_ONE);
            if (i == 2) glBlendEquation(f->sign ? GL_FUNC_REVERSE_SUBTRACT : GL_FUNC_ADD);
            flat(next, x0, 8, x1, 56, 0);
            for (int y = 8; y < 56; y++) for (int x = x0; x < x1 && x < W; x++) for (int k = 0; k < f->parts; k++) {
                float old = as_float(whole_want[y * W + x][k]);
                whole_want[y * W + x][k] = bits_of(i == 1 ? next[k] / 2 + old / 2 : i == 2 && f->sign ? old - next[k] : old + next[k]);
            }
        }
        glBlendEquation(GL_FUNC_ADD);
        glDisable(GL_BLEND);
        break;
    }
    case FD_SEVERAL: { // beside bytes, integers and other floats
        static struct target t8;
        static numbers other[W * H];
        t8.f = &formats[RGBA8];
        GLuint q, more[3] = {texture(GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE), whole_texture(GL_TEXTURE_2D), whole_texture(GL_TEXTURE_2D)};
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA16F, W, H);
        glBindTexture(GL_TEXTURE_2D, more[1]);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32UI, W, H);
        for (int i = 0; i < 3; i++) glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1 + i, GL_TEXTURE_2D, more[i], 0);
        glDrawBuffers(4, (const GLenum[]){GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1, GL_COLOR_ATTACHMENT2, GL_COLOR_ATTACHMENT3});
        no_error("adding targets");
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) fail("the framebuffer is incomplete");
        glClearBufferfv(GL_COLOR, 1, A);
        glClearBufferuiv(GL_COLOR, 2, (const GLuint[4]){7});
        glClearBufferfv(GL_COLOR, 3, (const float[4]){4, 0, 0, 1});
        q = program(RECT_VS, "#version 300 es\nprecision highp float;\nprecision highp int;\nuniform vec4 color;\n"
                             "layout(location = 0) out vec4 a;\nlayout(location = 1) out vec4 b;\nlayout(location = 2) out uint c;\nlayout(location = 3) out vec4 d;\n"
                             "void main() { a = vec4(1.0 / 1024.0, 3.0, 0.25, 2.0) * (1.0 + 1.0 / 32.0); b = color; c = uint(gl_FragCoord.x); d = vec4(gl_FragCoord.xy, 0.5, 1.0); }\n");
        glUseProgram(q);
        glUniform4fv(glGetUniformLocation(q, "color"), 1, B);
        draw_rect(q, 10, 20, 50, 60, 0);
        no_error("drawing");
        put(&t8, 0, 0, W, H, A);
        put(&t8, 10, 20, 50, 60, B);
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
            int in = x >= 10 && x < 50 && y >= 20 && y < 60, k = y * W + x;
            const float own[4] = {1 / 1024.f * 33 / 32, 99 / 32.f, 33 / 128.f, 33 / 16.f};
            for (int i = 0; i < f->parts && in; i++) whole_want[k][i] = bits_of(own[i]);
            memcpy(other[k], (numbers){in ? x : 7, 0, 0, 1}, sizeof *other);
        }
        glReadBuffer(GL_COLOR_ATTACHMENT2);
        glReadPixels(0, 0, W, H, GL_RGBA_INTEGER, GL_UNSIGNED_INT, whole_got);
        no_error("reading the integers");
        same_numbers(W, H, other, whole_got, "in the integers");
        glReadBuffer(GL_COLOR_ATTACHMENT3);
        glReadPixels(0, 0, W, H, GL_RGBA, GL_FLOAT, whole_got);
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
            int in = x >= 10 && x < 50 && y >= 20 && y < 60;
            const float want[4] = {in ? x + .5f : 4, in ? y + .5f : 0, in ? .5f : 0, 1};
            memcpy(other[y * W + x], want, sizeof want);
        }
        same_floats(W, H, other, whole_got, "in the other floats");
        glReadBuffer(GL_COLOR_ATTACHMENT0);
        t8.tex = more[0];
        check(&t8, "in the bytes");
        break;
    }
    }
    no_error("drawing");
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    check_float_pixels(f, "in the target");
    if (t) check_float_texture(t, W, H, "in the texture");
}

// Mipmaps, of numbers whose averages are exact: uploaded and drawn.
static void float_levels(int arg) {
    const struct floats *f = &float_formats[arg / 2];
    static numbers level[W * H];
    GLint t;
    if (arg % 2 && !strstr((const char *)glGetString(GL_EXTENSIONS), "GL_EXT_color_buffer_float")) skip("no GL_EXT_color_buffer_float");
    whole_texture(GL_TEXTURE_2D);
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &t);
    glTexStorage2D(GL_TEXTURE_2D, 4, f->internal, 32, 16);
    no_error("creating the texture");
    if (arg % 2) {
        GLuint p = program(RECT_VS, "#version 300 es\nprecision highp float;\nout vec4 o;\nvoid main() { o = vec4(floor(gl_FragCoord.xy), 8.0, 4.0); }\n");
        framebuffer(t, 0);
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) fail("the framebuffer is incomplete");
        glViewport(0, 0, W, H);
        draw_rect(p, 0, 0, 32, 16, 0);
    } else {
        float data[16 * 32][4];
        float *to = data[0];
        for (int i = 0; i < 16 * 32; i++) for (int k = 0; k < f->parts; k++) *to++ = (const float[]){i % 32, i / 32, 8, 4}[k];
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 32, 16, f->format, GL_FLOAT, data);
    }
    no_error("filling the texture");
    glGenerateMipmap(GL_TEXTURE_2D);
    GLenum e = glGetError();
    const char *extensions = (const char *)glGetString(GL_EXTENSIONS);
    int half = f->internal == GL_RGB16F && strstr(extensions, "GL_EXT_color_buffer_half_float");
    if (!half && (arg / 2 >= FLOAT_TARGETS || (f->fraction == 23 && !strstr(extensions, "GL_OES_texture_float_linear")))) {
        if (e != GL_INVALID_OPERATION) fail("glGenerateMipmap gives GL error 0x%x", e);
        return;
    }
    if (e) fail("glGenerateMipmap gives GL error 0x%x", e);
    for (int i = 0; i < 4; i++) {
        int w = 32 >> i, h = 16 >> i;
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            float mean = ((1 << i) - 1) / 2.f; // of the places in a square
            const float v[4] = {(x << i) + mean, (y << i) + mean, 8, 4};
            for (int k = 0; k < 4; k++) level[y * w + x][k] = bits_of(k < f->parts ? v[k] : k == 3 ? 1 : 0);
        }
        glBindTexture(GL_TEXTURE_2D, t);
        floats_found("2D", FETCH, i, w, h, whole_got);
        char when[30];
        snprintf(when, sizeof when, "in level %d", i);
        same_floats(w, h, level, whole_got, when);
    }
}

// Linear filters, between large and small numbers and such with a sign.
static void float_filtered(int arg) {
    const struct floats *f = &float_formats[arg];
    enum { SIDE = 8 };
    float data[SIDE * SIDE][4], *to = data[0], number[SIDE * SIDE][4], most = f->fraction == 23 ? 3e6f : 3e4f;
    if (f->fraction == 23 && !strstr((const char *)glGetString(GL_EXTENSIONS), "GL_OES_texture_float_linear")) skip("no GL_OES_texture_float_linear");
    for (int i = 0; i < SIDE * SIDE; i++) for (int k = 0; k < 4; k++) {
        float v = (const float[]){most * (i * 37 % 64) / 64, i * 11 % 64, (i * 23 % 64) / 1024.f, i % 2}[k];
        number[i][k] = k >= f->parts ? k == 3 : f->sign && i % 3 == 0 ? -v : v;
        if (k < f->parts) *to++ = number[i][k];
    }
    whole_texture(GL_TEXTURE_2D);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, f->internal, SIDE, SIDE, 0, f->format, GL_FLOAT, data);
    no_error("creating the texture");
    floats_found("2D", "textureLod(t, (0.5 + vec2(p) * 0.109375) / 8.0, 0.0)", 0, W, H, whole_got);
    for (int i = 0; i < W * H; i++) for (int k = 0; k < 4; k++) {
        float x = i % W * 0.109375f, y = i / W * 0.109375f, u = x - floorf(x), v = y - floorf(y), limits[4] = {most, 64, 1 / 16.f, 1};
        int at = (int)y * SIDE + (int)x;
        float above = number[at][k] * (1 - u) + number[at + 1][k] * u, below = number[at + SIDE][k] * (1 - u) + number[at + SIDE + 1][k] * u;
        float want = above * (1 - v) + below * v, got = as_float(whole_got[i][k]), off = limits[k] / (f->fraction < 8 ? 20 : 60);
        if (f->internal == GL_RGB9_E5) off = most / 60; // the largest number says what the others can be
        if (!(fabsf(want - got) <= off)) fail("part %d of texel %d,%d is %.9g instead of %.9g", k, i % W, i / W, got, want);
    }
}

// What programs learn about the formats.
static void float_state(int arg) {
    (void)arg;
    static const int bits[FLOATS][4] = {{16}, {16, 16}, {16, 16, 16, 16}, {32}, {32, 32}, {32, 32, 32, 32}, {11, 11, 10}, {16, 16, 16}, {32, 32, 32}, {9, 9, 9}};
    int targets = strstr((const char *)glGetString(GL_EXTENSIONS), "GL_EXT_color_buffer_float") != 0;
    for (int i = 0; i < FLOATS; i++) {
        const struct floats *f = &float_formats[i];
        GLint v, t;
        whole_texture(GL_TEXTURE_2D);
        glTexStorage2D(GL_TEXTURE_2D, 1, f->internal, 8, 8);
        for (int k = 0; k < 4; k++) {
            glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_RED_SIZE + k, &v);
            if (v != bits[i][k]) fail("%s has %d bits for part %d", f->name, v, k);
            glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_RED_TYPE + k, &v);
            if (v != (k < f->parts ? GL_FLOAT : GL_NONE)) fail("%s has numbers of type 0x%x", f->name, v);
        }
        glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_SHARED_SIZE, &v);
        if (v != (f->internal == GL_RGB9_E5 ? 5 : 0)) fail("%s has %d bits for all parts", f->name, v);
        glGetIntegerv(GL_TEXTURE_BINDING_2D, &t);
        framebuffer(t, 0);
        int complete = glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
        if (i < FLOAT_TARGETS && complete != targets) fail("a framebuffer with %s is %scomplete", f->name, complete ? "" : "in");
        if (!complete) continue;
        glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_COMPONENT_TYPE, &v);
        if (v != GL_FLOAT) fail("a target with %s has numbers of type 0x%x", f->name, v);
        no_error(f->name);
    }
    no_error("the formats");
}

static void add_floats(void) {
    for (int i = 0; i < FLOATS * FU_WAYS; i++) add(float_uploaded, i, "floats-%s-%s", float_formats[i / FU_WAYS].name, float_uploads[i % FU_WAYS]);
    for (int i = 0; i < FLOAT_TARGETS * FD_WAYS; i++) add(float_drawn, i, "floats-%s-%s", float_formats[i / FD_WAYS].name, float_draws[i % FD_WAYS]);
    for (int i = 0; i < 2 * FLOATS; i++)
        if (i / 2 < FLOAT_TARGETS || i % 2 == 0) add(float_levels, i, "floats-%s-levels%s", float_formats[i / 2].name, i % 2 ? "-drawn" : "");
    for (int i = 0; i < FLOATS; i++) add(float_filtered, i, "floats-%s-filtered", float_formats[i].name);
    add(float_state, 0, "floats-state");
}
