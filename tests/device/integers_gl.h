// Images of integers, a part of glcheck.c. A model on the CPU has the four numbers
// that a shader finds in each texel. All of them are 32 bits here, with a sign for
// the formats that have one.

struct whole {
    const char *name;
    GLenum internal, format, type;
    int parts, bits, sign; // numbers in a texel, and bits of each
};
#define EACH_SIZE(X, parts, name, NAME, FORMAT) \
    X(name "8i", NAME##8I, FORMAT, GL_BYTE, parts, 8, 1) X(name "8ui", NAME##8UI, FORMAT, GL_UNSIGNED_BYTE, parts, 8, 0) \
    X(name "16i", NAME##16I, FORMAT, GL_SHORT, parts, 16, 1) X(name "16ui", NAME##16UI, FORMAT, GL_UNSIGNED_SHORT, parts, 16, 0) \
    X(name "32i", NAME##32I, FORMAT, GL_INT, parts, 32, 1) X(name "32ui", NAME##32UI, FORMAT, GL_UNSIGNED_INT, parts, 32, 0)
#define ONE_WHOLE(name, internal, format, type, parts, bits, sign) {name, internal, format, type, parts, bits, sign},
// Passes draw to the first ones, but not to those with three numbers.
static const struct whole wholes[] = {
    EACH_SIZE(ONE_WHOLE, 1, "r", GL_R, GL_RED_INTEGER)
    EACH_SIZE(ONE_WHOLE, 2, "rg", GL_RG, GL_RG_INTEGER)
    EACH_SIZE(ONE_WHOLE, 4, "rgba", GL_RGBA, GL_RGBA_INTEGER)
    {"rgb10a2ui", GL_RGB10_A2UI, GL_RGBA_INTEGER, GL_UNSIGNED_INT_2_10_10_10_REV, 4, 10, 0},
    EACH_SIZE(ONE_WHOLE, 3, "rgb", GL_RGB, GL_RGB_INTEGER)
};
enum { WHOLES = sizeof wholes / sizeof *wholes, WHOLE_TARGETS = 19, R32UI = 5, RGBA8UI = 13, RGBA32I = 16, RGBA32UI = 17 };
typedef uint32_t numbers[4];

static unsigned whole_seed;
static uint32_t whole_next(void) {
    whole_seed = whole_seed * 1664525u + 1013904223u;
    return whole_seed ^ whole_seed >> 16;
}
static int bits_in(const struct whole *f, int part) { return f->bits == 10 && part == 3 ? 2 : f->bits; }
static uint32_t fitting(const struct whole *f, int part, uint32_t v) { // its lowest bits
    int bits = bits_in(f, part);
    if (part >= f->parts) return part == 3;
    return f->sign ? (uint32_t)((int32_t)(v << (32 - bits)) >> (32 - bits)) : bits == 32 ? v : v & ((1u << bits) - 1);
}
static uint32_t nearest(const struct whole *f, int part, uint32_t v) { // the number that the format has instead
    int bits = bits_in(f, part);
    if (part >= f->parts) return part == 3;
    if (bits == 32) return v;
    if (!f->sign) return v >> bits ? (1u << bits) - 1 : v;
    int32_t most = (1 << (bits - 1)) - 1, n = (int32_t)v;
    return (uint32_t)(n > most ? most : n < -most - 1 ? -most - 1 : n);
}
static void any_numbers(const struct whole *f, numbers n) { // now and then the limits
    for (int i = 0; i < 4; i++) {
        uint32_t v = whole_next(), top = 1u << (bits_in(f, i) - 1);
        v = v >> 28 == 0 ? 0 : v >> 28 == 1 ? ~0u : v >> 28 == 2 ? top : v >> 28 == 3 ? top - 1 : v;
        n[i] = fitting(f, i, v);
    }
}
static int whole_size(const struct whole *f) { return f->bits == 10 ? 4 : f->parts * f->bits / 8; }
static void whole_store(const struct whole *f, const numbers n, void *to) { // as the program has them
    uint32_t packed = n[0] | n[1] << 10 | n[2] << 20 | n[3] << 30;
    if (f->bits == 10) memcpy(to, &packed, 4);
    else for (int i = 0; i < f->parts; i++) memcpy((char *)to + i * f->bits / 8, &n[i], f->bits / 8);
}
// Random numbers for w * h texels, and what the program uploads with `gap` bytes behind each row.
static unsigned char *any_texels(const struct whole *f, int w, int h, int gap, numbers *n) {
    int size = whole_size(f), pitch = w * size + gap;
    unsigned char *data = malloc(pitch * h + 16);
    memset(data, 0x5a, pitch * h + 16);
    for (int i = 0; i < w * h; i++) {
        any_numbers(f, n[i]);
        whole_store(f, n[i], data + i / w * pitch + i % w * size);
    }
    return data;
}
static void same_numbers(int w, int h, const numbers *want, const numbers *got, const char *when) {
    for (int i = 0; i < w * h; i++)
        if (memcmp(want[i], got[i], sizeof *want))
            fail("%s, texel %d,%d is %d %d %d %d instead of %d %d %d %d", when, i % w, i / w, (int)got[i][0], (int)got[i][1], (int)got[i][2], (int)got[i][3],
                 (int)want[i][0], (int)want[i][1], (int)want[i][2], (int)want[i][3]);
}
static GLuint whole_texture(GLenum target) {
    GLuint t;
    glGenTextures(1, &t);
    glBindTexture(target, t);
    glTexParameteri(target, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
    glTexParameteri(target, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(target, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(target, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    return t;
}
static GLuint whole_target(const struct whole *f) { // W * H texels in a framebuffer, both bound
    GLuint t = whole_texture(GL_TEXTURE_2D), fbo;
    glTexStorage2D(GL_TEXTURE_2D, 1, f->internal, W, H);
    fbo = framebuffer(t, 0);
    no_error("creating the target");
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) fail("a framebuffer with %s is incomplete", f->name);
    glViewport(0, 0, W, H);
    return fbo;
}
// What a shader finds with this lookup in the bound texture, in w * h pixels. There,
// `p` is the pixel, `a` the place on the side of a cube, and `k` this number.
static void looked_up(const struct whole *f, const char *sampler, const char *lookup, int k, int w, int h, numbers *out) {
    static GLuint p, fbo;
    static char known[900];
    char text[900];
    if (!fbo) {
        GLint bound;
        glGetIntegerv(GL_TEXTURE_BINDING_2D, &bound);
        fbo = whole_target(&wholes[RGBA32UI]);
        glBindTexture(GL_TEXTURE_2D, bound);
    }
    snprintf(text, sizeof text, "#version 300 es\nprecision highp float;\nprecision highp int;\nuniform highp %csampler%s t;\nuniform int k;\nout uvec4 o;\nvoid main() {\n"
             "  ivec2 p = ivec2(gl_FragCoord.xy);\n  vec2 a = (vec2(p) + 0.5) / float(textureSize(t, 0).x) * 2.0 - 1.0; // from -1 to 1\n"
             "  o = uvec4(%s);\n}\n", f->sign ? 'i' : 'u', sampler, lookup);
    if (strcmp(text, known)) p = program(RECT_VS, strcpy(known, text));
    glUseProgram(p);
    glUniform1i(glGetUniformLocation(p, "k"), k);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glViewport(0, 0, W, H);
    draw_rect(p, 0, 0, w, h, 0);
    glReadPixels(0, 0, w, h, GL_RGBA_INTEGER, GL_UNSIGNED_INT, out);
    no_error("looking at the texture");
}
static numbers whole_want[W * H], whole_got[W * H];
static const char FETCH[] = "texelFetch(t, p, k)";
static void check_texture(const struct whole *f, GLuint t, int w, int h, const char *when) {
    glBindTexture(GL_TEXTURE_2D, t);
    looked_up(f, "2D", FETCH, 0, w, h, whole_got);
    same_numbers(w, h, whole_want, whole_got, when);
}
// What glReadPixels finds in the bound framebuffer, in both forms that a program can ask for.
static void check_pixels(const struct whole *f, int w, int h, const char *when) {
    static unsigned char own[W * H * 16];
    GLint format = 0, type = 0;
    glReadPixels(0, 0, w, h, GL_RGBA_INTEGER, f->sign ? GL_INT : GL_UNSIGNED_INT, whole_got);
    no_error("glReadPixels");
    same_numbers(w, h, whole_want, whole_got, when);
    glGetIntegerv(GL_IMPLEMENTATION_COLOR_READ_FORMAT, &format);
    glGetIntegerv(GL_IMPLEMENTATION_COLOR_READ_TYPE, &type);
    no_error("asking for the format to read");
    if ((GLenum)format != f->format || (GLenum)type != f->type) return; // another one is fine, too
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, w, h, format, type, own);
    glPixelStorei(GL_PACK_ALIGNMENT, 4);
    no_error("glReadPixels with the format of the driver");
    for (int i = 0; i < w * h; i++) {
        unsigned char want[16];
        whole_store(f, whole_want[i], want);
        if (memcmp(want, own + i * whole_size(f), whole_size(f))) fail("%s, texel %d,%d is wrong as the driver wants it read", when, i % w, i / w);
    }
}

// Textures that programs upload.
enum { WU_DEFINED, WU_PARTS, WU_BUFFER, WU_LEVELS, WU_ARRAY, WU_VOLUME, WU_CUBE, WU_WAYS };
static const char *const whole_uploads[] = {"defined", "parts", "buffer", "levels", "array", "volume", "cube"};
static void whole_uploaded(int arg) {
    const struct whole *f = &wholes[arg / WU_WAYS];
    int way = arg % WU_WAYS, w = 37, h = 21, size = whole_size(f);
    whole_seed = arg;
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    if (way == WU_DEFINED || way == WU_PARTS) {
        GLuint t = whole_texture(GL_TEXTURE_2D);
        unsigned char *data = any_texels(f, w, h, 0, whole_want);
        glTexImage2D(GL_TEXTURE_2D, 0, f->internal, w, h, 0, f->format, f->type, data);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        no_error("glTexImage2D");
        if (way == WU_PARTS) { // before the first draw, and after it
            for (int round = 0; round < 3; round++) {
                int x = 3 + 5 * round, y = 2 + 3 * round, pw = 11 + round, ph = 7;
                static numbers part[W * H];
                if (round) check_texture(f, t, w, h, "after a part has changed");
                unsigned char *some = any_texels(f, pw + 4, ph, 0, part); // the first four of a row are skipped
                glPixelStorei(GL_UNPACK_ROW_LENGTH, pw + 4);
                glPixelStorei(GL_UNPACK_SKIP_PIXELS, 4);
                glTexSubImage2D(GL_TEXTURE_2D, 0, x, y, pw, ph, f->format, f->type, some);
                glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
                glPixelStorei(GL_UNPACK_SKIP_PIXELS, 0);
                no_error("glTexSubImage2D");
                for (int i = 0; i < pw * ph; i++) memcpy(whole_want[(y + i / pw) * w + x + i % pw], part[i / pw * (pw + 4) + 4 + i % pw], sizeof *part);
                free(some);
            }
        }
        check_texture(f, t, w, h, "in the texture");
        free(data);
    } else if (way == WU_BUFFER) { // with an offset, which numbers of this type have to be able to have
        int number = f->bits == 10 ? 4 : f->bits / 8;
        GLuint t = whole_texture(GL_TEXTURE_2D), b;
        unsigned char *data = any_texels(f, w, h, 0, whole_want);
        glGenBuffers(1, &b);
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, b);
        glBufferData(GL_PIXEL_UNPACK_BUFFER, w * h * size + 64, 0, GL_STATIC_DRAW);
        glBufferSubData(GL_PIXEL_UNPACK_BUFFER, 3 * number, w * h * size, data);
        glTexStorage2D(GL_TEXTURE_2D, 1, f->internal, w, h);
        no_error("creating the texture");
        if (number > 1) {
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, f->format, f->type, (void *)(size_t)(3 * number + 1));
            GLenum e = glGetError();
            if (e != GL_INVALID_OPERATION) fail("an odd offset gives GL error 0x%x", e);
        }
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, f->format, f->type, (void *)(size_t)(3 * number));
        no_error("glTexSubImage2D");
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
        check_texture(f, t, w, h, "in the texture");
        free(data);
    } else if (way == WU_LEVELS) {
        static numbers level[4][W * H];
        whole_texture(GL_TEXTURE_2D);
        glTexStorage2D(GL_TEXTURE_2D, 4, f->internal, 40, 24);
        for (int i = 0; i < 4; i++) {
            unsigned char *data = any_texels(f, 40 >> i, 24 >> i, 0, level[i]);
            glTexSubImage2D(GL_TEXTURE_2D, i, 0, 0, 40 >> i, 24 >> i, f->format, f->type, data);
            free(data);
        }
        no_error("uploading the levels");
        for (int i = 0; i < 4; i++) {
            looked_up(f, "2D", FETCH, i, 40 >> i, 24 >> i, whole_got);
            same_numbers(40 >> i, 24 >> i, level[i], whole_got, "with texelFetch");
            looked_up(f, "2D", "textureLod(t, (vec2(p) + 0.5) / vec2(textureSize(t, k)), float(k) + 0.2)", i, 40 >> i, 24 >> i, whole_got);
            same_numbers(40 >> i, 24 >> i, level[i], whole_got, "with textureLod");
        }
    } else { // several images
        enum { SIDE = 17, IMAGES = 6 };
        static numbers image[IMAGES][SIDE * SIDE];
        GLenum target = way == WU_ARRAY ? GL_TEXTURE_2D_ARRAY : way == WU_VOLUME ? GL_TEXTURE_3D : GL_TEXTURE_CUBE_MAP;
        whole_texture(target);
        if (way != WU_CUBE) glTexStorage3D(target, 1, f->internal, SIDE, SIDE, IMAGES);
        for (int i = 0; i < IMAGES; i++) {
            unsigned char *data = any_texels(f, SIDE, SIDE, 0, image[i]);
            if (way == WU_CUBE) glTexImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + i, 0, f->internal, SIDE, SIDE, 0, f->format, f->type, data);
            else glTexSubImage3D(target, 0, 0, 0, i, SIDE, SIDE, 1, f->format, f->type, data);
            free(data);
        }
        glTexParameteri(target, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        no_error("uploading the images");
        for (int i = 0; i < IMAGES; i++) {
            if (way == WU_CUBE)
                looked_up(f, "Cube", "texture(t, k == 0 ? vec3(1, -a.y, -a.x) : k == 1 ? vec3(-1, -a.y, a.x) : k == 2 ? vec3(a.x, 1, a.y) : k == 3 ? vec3(a.x, -1, -a.y) : "
                          "k == 4 ? vec3(a.x, -a.y, 1) : vec3(-a.x, -a.y, -1))", i, SIDE, SIDE, whole_got);
            else looked_up(f, way == WU_ARRAY ? "2DArray" : "3D", "texelFetch(t, ivec3(p, k), 0)", i, SIDE, SIDE, whole_got);
            same_numbers(SIDE, SIDE, image[i], whole_got, "in one of the images");
        }
    }
}

// A program that draws other numbers in each pixel, all in the range of the
// format unless `wide`. The model does the same.
static GLuint whole_drawer(const struct whole *f, int wide) {
    static const char *const types[2][5] = {{"", "uint", "uvec2", "uvec3", "uvec4"}, {"", "int", "ivec2", "ivec3", "ivec4"}};
    const char *out = types[f->sign][f->parts];
    int shift = wide ? 0 : 32 - f->bits, last = wide ? 0 : 32 - bits_in(f, 3);
    char text[700];
    snprintf(text, sizeof text, "#version 300 es\nprecision highp float;\nprecision highp int;\nuniform uint salt;\nout highp %s o;\n"
             "void main() {\n  uint k = uint(gl_FragCoord.x) + 64u * uint(gl_FragCoord.y) + salt;\n"
             "  uvec4 v = (uvec4(k) * uvec4(2654435761u, 805459861u, 3266489917u, 668265263u)) ^ 0x35u;\n  o = %s(%s(v) >> ivec4(%d, %d, %d, %d));\n}\n",
             out, out, types[f->sign][4], shift, shift, shift, last);
    return program(RECT_VS, text);
}
static void drawn_numbers(const struct whole *f, int wide, uint32_t salt, int x, int y, numbers n) {
    static const uint32_t factors[4] = {2654435761u, 805459861u, 3266489917u, 668265263u};
    for (int i = 0; i < 4; i++) {
        uint32_t v = (uint32_t)(x + 64 * y + salt) * factors[i] ^ 0x35u;
        int shift = 32 - bits_in(f, i);
        n[i] = i >= f->parts ? i == 3 : wide ? nearest(f, i, v) : f->sign ? (uint32_t)((int32_t)v >> shift) : v >> shift;
    }
}
static void draw_numbers(const struct whole *f, GLuint p, int wide, uint32_t salt, int x0, int y0, int x1, int y1, int mask) {
    glUseProgram(p);
    glUniform1ui(glGetUniformLocation(p, "salt"), salt);
    glColorMask(mask & 1, mask >> 1 & 1, mask >> 2 & 1, mask >> 3 & 1);
    draw_rect(p, x0, y0, x1, y1, 0);
    glColorMask(1, 1, 1, 1);
    for (int y = y0; y < y1; y++) for (int x = x0; x < x1; x++) {
        numbers n;
        drawn_numbers(f, wide, salt, x, y, n);
        for (int i = 0; i < 4; i++) if (mask >> i & 1) whole_want[y * W + x][i] = n[i];
    }
}

// Targets of passes.
enum { WD_DRAWN, WD_RENDERBUFFER, WD_KEPT, WD_MASKED, WD_CLEARED, WD_PATCHED, WD_COPIED, WD_BLITTED, WD_BITS, WD_LIMITS, WD_WAYS };
static const char *const whole_draws[] = {"drawn", "renderbuffer", "kept", "masked", "cleared", "patched", "copied", "blitted", "bits", "limits"};
static void clear_numbers(const struct whole *f, const numbers n, int x0, int y0, int x1, int y1, int mask) {
    glEnable(GL_SCISSOR_TEST);
    glScissor(x0, y0, x1 - x0, y1 - y0);
    glColorMask(mask & 1, mask >> 1 & 1, mask >> 2 & 1, mask >> 3 & 1);
    if (f->sign) glClearBufferiv(GL_COLOR, 0, (const GLint *)n);
    else glClearBufferuiv(GL_COLOR, 0, n);
    glColorMask(1, 1, 1, 1);
    glDisable(GL_SCISSOR_TEST);
    for (int y = y0; y < y1; y++) for (int x = x0; x < x1; x++)
        for (int i = 0; i < 4; i++) if (mask >> i & 1) whole_want[y * W + x][i] = nearest(f, i, n[i]);
}
static void whole_drawn(int arg) {
    const struct whole *f = &wholes[arg / WD_WAYS];
    int way = arg % WD_WAYS;
    GLuint fbo, p, t = 0;
    whole_seed = arg;
    if (way == WD_RENDERBUFFER) {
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
        fbo = whole_target(f);
        glGetIntegerv(GL_TEXTURE_BINDING_2D, &bound);
        t = bound;
    }
    p = whole_drawer(f, way == WD_LIMITS);
    draw_numbers(f, p, way == WD_LIMITS, 0, 0, 0, W, H, 15);
    switch (way) {
    case WD_KEPT: // later passes draw into a part
        for (int i = 0; i < 3; i++) {
            if (i) glFlush();
            else check_pixels(f, W, H, "after the first pass");
            draw_numbers(f, p, 0, 1000 * (i + 1), 5 + 9 * i, 3 * i, 30 + 9 * i, 40 + 3 * i, 15);
        }
        break;
    case WD_MASKED: // some of the numbers. Blending has no effect on them
        glEnable(GL_BLEND);
        glBlendFunc(GL_ONE, GL_ONE);
        for (int i = 0; i < 6; i++) draw_numbers(f, p, 0, 77 * (i + 1), 10 * i, 4, 10 * i + 14, 60, (const int[]){1, 2, 5, 10, 14, 8}[i]);
        glDisable(GL_BLEND);
        break;
    case WD_CLEARED: {
        numbers n;
        any_numbers(f, n);
        for (int i = f->parts; i < 4; i++) n[i] = 99; // what no target has
        if (f->sign) glClearBufferiv(GL_COLOR, 0, (const GLint *)n);
        else glClearBufferuiv(GL_COLOR, 0, n);
        for (int i = 0; i < W * H; i++) for (int k = 0; k < 4; k++) whole_want[i][k] = nearest(f, k, n[k]);
        check_pixels(f, W, H, "after a clear");
        draw_numbers(f, p, 0, 5, 0, 0, W / 2, H, 15);
        for (int i = 0; i < 6; i++) {
            any_numbers(f, n);
            clear_numbers(f, n, 7 * i, 5 * i, 7 * i + 20, 5 * i + 13, i < 3 ? 15 : i == 3 ? 1 : i == 4 ? 10 : 7);
        }
        break;
    }
    case WD_PATCHED: { // the program changes what a pass has drawn
        static numbers part[W * H];
        for (int i = 0; i < 2; i++) {
            int x = 9 * i + 2, y = 11 * i + 5, w = 23 + i, h = 19;
            unsigned char *data = any_texels(f, w, h, 0, part);
            glBindTexture(GL_TEXTURE_2D, t);
            glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
            glTexSubImage2D(GL_TEXTURE_2D, 0, x, y, w, h, f->format, f->type, data);
            no_error("glTexSubImage2D");
            for (int k = 0; k < w * h; k++) memcpy(whole_want[(y + k / w) * W + x + k % w], part[k], sizeof *part);
            free(data);
            if (!i) check_texture(f, t, W, H, "after the first change");
            glBindFramebuffer(GL_FRAMEBUFFER, fbo);
            glViewport(0, 0, W, H);
        }
        draw_numbers(f, p, 0, 31, 40, 40, 60, 60, 15);
        break;
    }
    case WD_COPIED: { // into textures of all formats with the same kind of numbers, and not more of them
        static numbers drawn[W * H];
        memcpy(drawn, whole_want, sizeof drawn);
        for (int i = 0; i < WHOLES; i++) {
            const struct whole *to = &wholes[i];
            if (to->sign != f->sign || to->parts > f->parts) continue;
            GLuint other = whole_texture(GL_TEXTURE_2D);
            unsigned char *data = any_texels(to, W, H, 0, whole_want);
            glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
            glTexImage2D(GL_TEXTURE_2D, 0, to->internal, W, H, 0, to->format, to->type, data);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            glBindFramebuffer(GL_FRAMEBUFFER, fbo);
            glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 5, 9, 12, 3, 40, 50);
            no_error("glCopyTexSubImage2D");
            for (int k = 0; k < 40 * 50; k++)
                for (int j = 0; j < to->parts; j++) whole_want[(9 + k / 40) * W + 5 + k % 40][j] = nearest(to, j, drawn[(3 + k / 40) * W + 12 + k % 40][j]);
            char when[60];
            snprintf(when, sizeof when, "copied into %s", to->name);
            check_texture(to, other, W, H, when);
            free(data);
            // A new texture takes numbers of the same size only.
            glBindFramebuffer(GL_FRAMEBUFFER, fbo);
            whole_texture(GL_TEXTURE_2D);
            glCopyTexImage2D(GL_TEXTURE_2D, 0, to->internal, 0, 0, W, H, 0);
            GLenum e = glGetError();
            if (to->bits == f->bits ? e : !e) fail("glCopyTexImage2D with %s gives GL error 0x%x", to->name, e);
        }
        return;
    }
    case WD_BLITTED: { // turned over and larger, in formats with the same kind of numbers
        static numbers drawn[W * H];
        memcpy(drawn, whole_want, sizeof drawn);
        for (int i = 0; i < WHOLE_TARGETS; i++) {
            const struct whole *to = &wholes[i];
            if (to->sign != f->sign) continue;
            GLuint other = whole_target(to), q = whole_drawer(to, 0);
            draw_numbers(to, q, 0, 3, 0, 0, W, H, 15);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, other);
            glBlitFramebuffer(4, 6, 24, 26, 50, 2, 10, 42, GL_COLOR_BUFFER_BIT, GL_NEAREST);
            no_error("glBlitFramebuffer");
            for (int k = 0; k < 40 * 40; k++)
                for (int j = 0; j < 4; j++) {
                    uint32_t v = drawn[(6 + k / 40 / 2) * W + 23 - k % 40 / 2][j];
                    whole_want[(2 + k / 40) * W + 10 + k % 40][j] = nearest(to, j, v);
                }
            char when[60];
            snprintf(when, sizeof when, "in %s", to->name);
            glBindFramebuffer(GL_FRAMEBUFFER, other);
            check_pixels(to, W, H, when);
        }
        return;
    }
    case WD_BITS: { // glCopyImageSubData into another format with texels of the same size
        PFNGLCOPYIMAGESUBDATAPROC copy_image = (PFNGLCOPYIMAGESUBDATAPROC)eglGetProcAddress("glCopyImageSubData");
        if (!copy_image) copy_image = (PFNGLCOPYIMAGESUBDATAPROC)eglGetProcAddress("glCopyImageSubDataEXT");
        if (!copy_image) skip("no glCopyImageSubData");
        static numbers drawn[W * H];
        memcpy(drawn, whole_want, sizeof drawn);
        for (int i = 0; i < WHOLE_TARGETS; i++) {
            const struct whole *to = &wholes[i];
            if (whole_size(to) != whole_size(f)) continue;
            GLint other;
            glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
            whole_target(to);
            glGetIntegerv(GL_TEXTURE_BINDING_2D, &other);
            unsigned char *data = any_texels(to, W, H, 0, whole_want);
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, W, H, to->format, to->type, data);
            copy_image(t, GL_TEXTURE_2D, 0, 3, 7, 0, other, GL_TEXTURE_2D, 0, 20, 1, 0, 33, 44, 1);
            no_error("glCopyImageSubData");
            for (int k = 0; k < 33 * 44; k++) {
                unsigned char bytes[16];
                numbers n = {0, 0, 0, 1};
                whole_store(f, drawn[(7 + k / 33) * W + 3 + k % 33], bytes);
                uint32_t packed;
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
            free(data);
        }
        return;
    }
    }
    no_error("drawing");
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    check_pixels(f, W, H, "in the target");
    if (t) check_texture(f, t, W, H, "in the texture");
}

// Several targets of different kinds, as a program has them that finds out what
// lies under a pointer: the picture, a number for each thing, and something else.
static void whole_mixture(int cleared) {
    static struct target t;
    static numbers ids[W * H], more[W * H];
    const struct whole *f = &wholes[R32UI], *g = &wholes[14]; // rgba16i
    if (!make(&t, RGBA8, depth_buffer())) return;
    GLuint names[2];
    for (int i = 0; i < 2; i++) {
        names[i] = whole_texture(GL_TEXTURE_2D);
        glTexStorage2D(GL_TEXTURE_2D, 1, (i ? g : f)->internal, W, H);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1 + i, GL_TEXTURE_2D, names[i], 0);
    }
    glDrawBuffers(3, (const GLenum[]){GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1, GL_COLOR_ATTACHMENT2});
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) fail("the framebuffer is incomplete");
    GLuint p = program(RECT_VS, "#version 300 es\nprecision highp float;\nprecision highp int;\nuniform vec4 color;\nuniform uint id;\n"
                                "layout(location = 0) out vec4 a;\nlayout(location = 1) out uint b;\nlayout(location = 2) out ivec4 c;\n"
                                "void main() { a = color; b = id; c = ivec4(id, -int(id), int(gl_FragCoord.x), 7); }\n");
    glViewport(0, 0, W, H);
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_BLEND); // of the picture only
    glBlendFunc(GL_ONE, GL_ONE);
    for (int round = 0; round < 3; round++) {
        static const GLuint none[4] = {0xffffffffu, 1, 2, 3};
        static const GLint few[4] = {-5, -6, 32767, -32768};
        if (!round || cleared) {
            glClearBufferfv(GL_COLOR, 0, A);
            glClearBufferuiv(GL_COLOR, 1, none);
            glClearBufferiv(GL_COLOR, 2, few);
            glClearBufferfi(GL_DEPTH_STENCIL, 0, 1, 0);
            put(&t, 0, 0, W, H, A);
            for (int i = 0; i < W * H; i++) {
                memcpy(ids[i], (numbers){none[0], 0, 0, 1}, sizeof *ids);
                memcpy(more[i], (numbers){-5, -6, 32767, -32768}, sizeof *more);
            }
        } else {
            glFlush();
            glClear(GL_DEPTH_BUFFER_BIT);
        }
        static float depth[W * H];
        for (int i = 0; i < W * H; i++) depth[i] = 1;
        for (int i = 0; i < 6; i++) {
            int x0 = (i * 23 + round * 7) % 40, y0 = (i * 11 + round) % 40;
            float z = (i * 5 + round) % 6 / 8.f;
            uint32_t id = 10000 * round + 31 * i + 1;
            const color c = {.1f, 0, .1f, 0};
            glUseProgram(p);
            glUniform4fv(glGetUniformLocation(p, "color"), 1, c);
            glUniform1ui(glGetUniformLocation(p, "id"), id);
            draw_rect(p, x0, y0, x0 + 24, y0 + 24, z);
            for (int y = y0; y < y0 + 24; y++) for (int x = x0; x < x0 + 24; x++) {
                int k = y * W + x;
                if (z / 2 + .5f > depth[k]) continue;
                depth[k] = z / 2 + .5f;
                for (int j = 0; j < 4; j++) t.want[y][x][j] = fminf(1, t.want[y][x][j] + c[j]);
                ids[k][0] = id;
                memcpy(more[k], (numbers){id, -id, x, 7}, sizeof *more);
            }
        }
        no_error("drawing");
    }
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
    for (int i = 0; i < 2; i++) {
        glReadBuffer(GL_COLOR_ATTACHMENT1 + i);
        glReadPixels(0, 0, W, H, GL_RGBA_INTEGER, i ? GL_INT : GL_UNSIGNED_INT, whole_got);
        no_error("reading the numbers");
        same_numbers(W, H, i ? more : ids, whole_got, i ? "in the other target" : "in the target for the things");
    }
    glReadBuffer(GL_COLOR_ATTACHMENT0);
    check_blended(&t, 6, "in the picture");
}

// A texture that does not suit the filters gives 0, 0, 0, 1. With Mesa, the last
// one is a float.
static void whole_incomplete(int arg) {
    static const GLenum filters[][2] = {{GL_LINEAR, GL_NEAREST}, {GL_NEAREST, GL_LINEAR}, {GL_NEAREST_MIPMAP_LINEAR, GL_NEAREST}, {GL_LINEAR_MIPMAP_NEAREST, GL_NEAREST}};
    static const char *const samplers[] = {"2D", "2DArray", "3D", "Cube"};
    static const GLenum targets[] = {GL_TEXTURE_2D, GL_TEXTURE_2D_ARRAY, GL_TEXTURE_3D, GL_TEXTURE_CUBE_MAP};
    const struct whole *f = &wholes[arg % 2 ? RGBA32I : RGBA8UI];
    GLenum target = targets[arg / 2];
    numbers want[4];
    whole_texture(target);
    if (target == GL_TEXTURE_2D || target == GL_TEXTURE_CUBE_MAP) glTexStorage2D(target, 2, f->internal, 8, 8);
    else glTexStorage3D(target, 2, f->internal, 8, 8, 8);
    for (int i = 0; i < 4; i++) memcpy(want[i], (numbers){0, 0, 0, 1}, sizeof *want);
    for (int i = 0; i < 5; i++) { // none at all in the end
        glTexParameteri(target, GL_TEXTURE_MIN_FILTER, filters[i % 4][0]);
        glTexParameteri(target, GL_TEXTURE_MAG_FILTER, filters[i % 4][1]);
        if (i == 4) glBindTexture(target, 0);
        looked_up(f, samplers[arg / 2], arg / 2 ? "texture(t, vec3(0.4))" : "texture(t, vec2(0.4))", 0, 2, 2, whole_got);
        for (int k = 0; k < 4; k++) if (whole_got[k][3] == bits_of(1)) whole_got[k][3] = 1;
        same_numbers(2, 2, want, whole_got, i == 4 ? "without a texture" : "with a filter for colors");
    }
}

// Shaders of vertices, and compute shaders.
static void whole_stages(int compute) {
    static const uint16_t places[4][2] = {{1, 1}, {3, 0}, {0, 2}, {2, 3}};
    if (compute) {
        const struct whole *f = &wholes[RGBA8UI];
        whole_texture(GL_TEXTURE_2D);
        unsigned char *data = any_texels(f, 32, 32, 0, whole_want);
        glTexImage2D(GL_TEXTURE_2D, 0, f->internal, 32, 32, 0, f->format, f->type, data);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        GLuint b = storage(0, 4 * 32 * 32, 0);
        kernel("#version 310 es\nlayout(local_size_x = 8, local_size_y = 4) in;\nuniform highp usampler2D t;\n"
               "layout(std430, binding = 0) writeonly buffer Out { uvec4 o[]; };\n"
               "void main() { ivec2 p = ivec2(gl_GlobalInvocationID.xy); o[p.y * 32 + p.x] = texelFetch(t, p, 0) + uvec4(textureSize(t, 0), 0, 0); }\n");
        dispatch(4, 8, 1);
        const uint32_t *got = look_into(b, 0, 4 * 32 * 32);
        for (int i = 0; i < 32 * 32; i++) whole_want[i][0] += 32, whole_want[i][1] += 32;
        if (got) same_numbers(32, 32, whole_want, (const numbers *)got, "in the buffer");
        look_away();
        free(data);
        return;
    }
    static struct target t;
    if (!make(&t, RGBA8, 0)) return;
    clear(&t, A, -1);
    whole_texture(GL_TEXTURE_2D);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RG16UI, 4, 1, 0, GL_RG_INTEGER, GL_UNSIGNED_SHORT, places);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    GLuint p = program("#version 300 es\nlayout(location = 0) in vec2 p;\nuniform highp usampler2D t;\n"
                       "void main() { uvec2 at = texelFetch(t, ivec2(gl_InstanceID, 0), 0).xy; gl_Position = vec4((vec2(at) + p) / 2.0 - 1.0, 0.0, 1.0); }\n",
                       "#version 300 es\nprecision highp float;\nout vec4 o;\nvoid main() { o = vec4(0.8, 0.2, 0.6, 1.0); }\n");
    glUseProgram(p);
    glBindVertexArray(unit_square());
    glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, 4);
    for (int i = 0; i < 4; i++) put(&t, 16 * places[i][0], 16 * places[i][1], 16 * places[i][0] + 16, 16 * places[i][1] + 16, B);
    check(&t, "with places from a texture");
}

// What programs learn about the formats, and which calls are errors.
static void whole_state(int arg) {
    (void)arg;
    for (int i = 0; i < WHOLES; i++) {
        const struct whole *f = &wholes[i];
        GLint v;
        whole_texture(GL_TEXTURE_2D);
        glTexStorage2D(GL_TEXTURE_2D, 1, f->internal, 8, 8);
        for (int k = 0; k < 4; k++) {
            glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_RED_SIZE + k, &v);
            if (v != (k < f->parts ? bits_in(f, k) : 0)) fail("%s has %d bits for part %d", f->name, v, k);
            glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_RED_TYPE + k, &v);
            if (v != (k < f->parts ? f->sign ? GL_INT : GL_UNSIGNED_INT : GL_NONE)) fail("%s has numbers of type 0x%x", f->name, v);
        }
        glGenerateMipmap(GL_TEXTURE_2D);
        GLenum e = glGetError();
        if (e != GL_INVALID_OPERATION) fail("mipmaps of %s give GL error 0x%x", f->name, e);
        GLint bound;
        glGetIntegerv(GL_TEXTURE_BINDING_2D, &bound);
        framebuffer(bound, 0);
        int complete = glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
        if (complete != (i < WHOLE_TARGETS)) fail("a framebuffer with %s is %scomplete", f->name, complete ? "" : "in");
        if (!complete) continue;
        glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_COMPONENT_TYPE, &v);
        if (v != (f->sign ? GL_INT : GL_UNSIGNED_INT)) fail("a target with %s has numbers of type 0x%x", f->name, v);
        static unsigned char bytes[16 * 64];
        struct { GLenum format, type; } wrong[] = {{GL_RGBA, GL_UNSIGNED_BYTE}, {GL_RGBA_INTEGER, f->sign ? GL_UNSIGNED_INT : GL_INT}, {GL_RGBA, GL_FLOAT}};
        for (int k = 0; k < 3; k++) {
            glReadPixels(0, 0, 8, 8, wrong[k].format, wrong[k].type, bytes);
            e = glGetError();
            if (e != GL_INVALID_OPERATION) fail("reading %s as 0x%x, 0x%x gives GL error 0x%x", f->name, wrong[k].format, wrong[k].type, e);
        }
        no_error(f->name);
    }
    // Blits between different kinds of numbers, and with another filter.
    GLuint kinds[3] = {whole_target(&wholes[RGBA8UI]), whole_target(&wholes[RGBA32I]), framebuffer(texture(GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE), 0)};
    for (int i = 0; i < 9; i++) {
        glBindFramebuffer(GL_READ_FRAMEBUFFER, kinds[i / 3]);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, kinds[i % 3]);
        if (i / 3 != i % 3) {
            glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
            GLenum e = glGetError();
            if (e != GL_INVALID_OPERATION) fail("a blit from kind %d to %d gives GL error 0x%x", i / 3, i % 3, e);
        }
    }
    GLuint same = whole_target(&wholes[RGBA8UI]);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, kinds[0]);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, same);
    glBlitFramebuffer(0, 0, W, H, 0, 0, W / 2, H, GL_COLOR_BUFFER_BIT, GL_LINEAR);
    GLenum e = glGetError();
    if (e != GL_INVALID_OPERATION) fail("a linear blit gives GL error 0x%x", e);
    // The types of the uniforms.
    static const struct { const char *type; GLenum type_enum; } uniforms[] = {
        {"isampler2D", GL_INT_SAMPLER_2D}, {"usampler2D", GL_UNSIGNED_INT_SAMPLER_2D}, {"isampler3D", GL_INT_SAMPLER_3D}, {"usampler3D", GL_UNSIGNED_INT_SAMPLER_3D},
        {"isamplerCube", GL_INT_SAMPLER_CUBE}, {"usamplerCube", GL_UNSIGNED_INT_SAMPLER_CUBE},
        {"isampler2DArray", GL_INT_SAMPLER_2D_ARRAY}, {"usampler2DArray", GL_UNSIGNED_INT_SAMPLER_2D_ARRAY}};
    for (int i = 0; i < 8; i++) {
        char text[300], name[8];
        GLint size;
        GLenum type = 0;
        snprintf(text, sizeof text, "#version 300 es\nprecision highp float;\nuniform highp %s t;\nout vec4 o;\nvoid main() { o = vec4(texture(t, vec%d(0.5))); }\n", uniforms[i].type, i < 2 ? 2 : 3);
        GLuint p = program("#version 300 es\nvoid main() { gl_Position = vec4(0.0); }\n", text);
        glGetActiveUniform(p, 0, sizeof name, 0, &size, &type, name);
        if (type != uniforms[i].type_enum) fail("%s has type 0x%x", uniforms[i].type, type);
    }
    no_error("the types");
}

// A shader changes a texture as an image, others sample it, and passes draw to it.
static void whole_images(int arg) {
    (void)arg;
    const struct whole *f = &wholes[R32UI];
    GLint t;
    GLuint fbo = whole_target(f), p = whole_drawer(f, 0);
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &t);
    draw_numbers(f, p, 0, 9, 0, 0, W, H, 15);
    GLuint k = kernel("#version 310 es\n#extension GL_OES_shader_image_atomic : enable\nlayout(local_size_x = 1) in;\nlayout(r32ui, binding = 0) uniform highp uimage2D i;\n"
                      "void main() { imageAtomicAdd(i, ivec2(3, 5), 7u); }\n");
    glBindImageTexture(0, t, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI);
    for (int i = 0; i < 2; i++) {
        glUseProgram(k);
        dispatch(1, 1, 1);
        whole_want[5 * W + 3][0] += 7;
        glBindTexture(GL_TEXTURE_2D, t);
        check_texture(f, t, W, H, "after the dispatch");
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glViewport(0, 0, W, H);
        check_pixels(f, W, H, "after the dispatch, in the framebuffer");
        draw_numbers(f, p, 0, 200, 10, 10, 30, 30, 15);
    }
    check_pixels(f, W, H, "after another draw");
}

static void add_integers(void) {
    for (int i = 0; i < WHOLES * WU_WAYS; i++) add(whole_uploaded, i, "intimage-%s-%s", wholes[i / WU_WAYS].name, whole_uploads[i % WU_WAYS]);
    for (int i = 0; i < WHOLE_TARGETS * WD_WAYS; i++) add(whole_drawn, i, "intimage-%s-%s", wholes[i / WD_WAYS].name, whole_draws[i % WD_WAYS]);
    add(whole_mixture, 0, "intimage-mixed-kept");
    add(whole_mixture, 1, "intimage-mixed-cleared");
    for (int i = 0; i < 8; i++) add(whole_incomplete, i, "intimage-incomplete-%s-%s", (const char *[]){"flat", "array", "volume", "cube"}[i / 2], i % 2 ? "signed" : "unsigned");
    add(whole_stages, 0, "intimage-vertex");
    add(whole_stages, 1, "intimage-compute");
    add(whole_state, 0, "intimage-state");
    add(whole_images, 0, "intimage-atomic");
}
