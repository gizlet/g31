// Targets whose numbers go from -1 to 1 in bytes, a part of glcheck.c. The model
// has these bytes: -127 stands for -1.

typedef signed char bytes4[4];
static const struct { const char *name; GLenum internal, format; int parts; } signed_formats[] = {
    {"r8snorm", GL_R8_SNORM, GL_RED, 1},
    {"rg8snorm", GL_RG8_SNORM, GL_RG, 2},
    {"rgba8snorm", GL_RGBA8_SNORM, GL_RGBA, 4},
    {"rgb8snorm", GL_RGB8_SNORM, GL_RGB, 3}, // no target
};
enum { SIGNED = 4, SIGNED_TARGETS = 3 };
static bytes4 signed_want[W * H], signed_got[W * H], signed_drawn[W * H];

static void same_bytes(int w, int h, int off, const char *when) {
    for (int i = 0; i < w * h; i++)
        for (int k = 0; k < 4; k++)
            if (abs(signed_want[i][k] - signed_got[i][k]) > off)
                fail("%s, part %d of texel %d,%d is %d instead of %d", when, k, i % w, i / w, signed_got[i][k], signed_want[i][k]);
}
static signed char to_byte(float v) { return lroundf(fmaxf(-1, fminf(v, 1)) * 127); }
static void set_bytes(int i, int parts, const float *c) {
    for (int k = 0; k < 4; k++) signed_want[i][k] = k < parts ? to_byte(c[k]) : k == 3 ? 127 : 0;
}
static GLuint signed_target(int f) { // W * H texels in a framebuffer, both bound
    GLuint t = whole_texture(GL_TEXTURE_2D), fbo;
    glTexStorage2D(GL_TEXTURE_2D, 1, signed_formats[f].internal, W, H);
    fbo = framebuffer(t, 0);
    no_error("creating the target");
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) fail("a framebuffer with %s is incomplete", signed_formats[f].name);
    glViewport(0, 0, W, H);
    return fbo;
}
static void read_bytes(int off, const char *when) { // of the bound framebuffer
    glReadPixels(0, 0, W, H, GL_RGBA, GL_BYTE, signed_got);
    no_error("glReadPixels");
    same_bytes(W, H, off, when);
}
static void look_at_bytes(GLuint t, int level, int w, int h, int off, const char *when) {
    static numbers found[W * H];
    glBindTexture(GL_TEXTURE_2D, t);
    floats_found("2D", FETCH, level, w, h, found);
    for (int i = 0; i < w * h; i++) for (int k = 0; k < 4; k++) {
        float v = as_float(found[i][k]) * 127;
        signed_got[i][k] = lroundf(v);
        if (fabsf(v - signed_got[i][k]) > 0.01f || v < -127.01f) fail("%s, part %d of texel %d,%d is %g / 127", when, k, i % w, i / w, v);
    }
    same_bytes(w, h, off, when);
}
static void draw_bytes(int f, int salt, int x0, int y0, int x1, int y1, int mask) { // all numbers that there are
    static GLuint p;
    if (!p) p = program(RECT_VS, "#version 300 es\nprecision highp float;\nprecision highp int;\nuniform int salt;\nout vec4 o;\nvoid main() {\n"
                                 "  int k = int(gl_FragCoord.x) * 7 + int(gl_FragCoord.y) * 61 + salt;\n  o = vec4((ivec4(k) * ivec4(1, 3, 5, 11)) % 255 - 127) / 127.0;\n}\n");
    glUseProgram(p);
    glUniform1i(glGetUniformLocation(p, "salt"), salt);
    glColorMask(mask & 1, mask >> 1 & 1, mask >> 2 & 1, mask >> 3 & 1);
    draw_rect(p, x0, y0, x1, y1, 0);
    glColorMask(1, 1, 1, 1);
    for (int y = y0; y < y1; y++) for (int x = x0; x < x1; x++) for (int i = 0; i < signed_formats[f].parts; i++)
        if (mask >> i & 1) signed_want[y * W + x][i] = (x * 7 + y * 61 + salt) * (const int[]){1, 3, 5, 11}[i] % 255 - 127;
}
static void clear_bytes(int f, const float *c, int x0, int y0, int x1, int y1, int mask, int state) {
    glEnable(GL_SCISSOR_TEST);
    glScissor(x0, y0, x1 - x0, y1 - y0);
    glColorMask(mask & 1, mask >> 1 & 1, mask >> 2 & 1, mask >> 3 & 1);
    if (state) glClearColor(c[0], c[1], c[2], c[3]), glClear(GL_COLOR_BUFFER_BIT);
    else glClearBufferfv(GL_COLOR, 0, c);
    glColorMask(1, 1, 1, 1);
    glDisable(GL_SCISSOR_TEST);
    for (int y = y0; y < y1; y++) for (int x = x0; x < x1; x++)
        for (int i = 0; i < signed_formats[f].parts; i++) if (mask >> i & 1) signed_want[y * W + x][i] = to_byte(c[i]);
}

enum { SD_DRAWN, SD_RENDERBUFFER, SD_KEPT, SD_MASKED, SD_CLEARED, SD_LIMITED, SD_PATCHED, SD_COPIED, SD_DEFINED, SD_BLITTED, SD_BITS, SD_LEVELS, SD_SEVERAL, SD_WAYS };
static const char *const signed_draws[] = {"drawn", "renderbuffer", "kept", "masked", "cleared", "limited", "patched", "copied", "defined", "blitted", "bits", "levels", "several"};
static void signed_drawn_to(int arg) {
    int f = arg / SD_WAYS, way = arg % SD_WAYS, parts = signed_formats[f].parts;
    GLenum format = signed_formats[f].format;
    GLuint fbo, t = 0;
    if (!strstr((const char *)glGetString(GL_EXTENSIONS), "GL_EXT_render_snorm")) skip("no GL_EXT_render_snorm");
    whole_seed = arg;
    for (int i = 0; i < W * H; i++) set_bytes(i, 0, NULL);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    if (way == SD_RENDERBUFFER) {
        GLuint r;
        glGenRenderbuffers(1, &r);
        glBindRenderbuffer(GL_RENDERBUFFER, r);
        glRenderbufferStorage(GL_RENDERBUFFER, signed_formats[f].internal, W, H);
        glGenFramebuffers(1, &fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, r);
        glViewport(0, 0, W, H);
        no_error("creating the renderbuffer");
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) fail("the framebuffer is incomplete");
    } else {
        GLint bound;
        fbo = signed_target(f);
        glGetIntegerv(GL_TEXTURE_BINDING_2D, &bound);
        t = bound;
    }
    draw_bytes(f, 0, 0, 0, W, H, 15);
    memcpy(signed_drawn, signed_want, sizeof signed_drawn);
    switch (way) {
    case SD_KEPT: // later passes draw into a part
        for (int i = 0; i < 3; i++) {
            if (i) glFlush();
            else read_bytes(0, "after the first pass");
            draw_bytes(f, 100 * (i + 1), 5 + 9 * i, 3 * i, 30 + 9 * i, 40 + 3 * i, 15);
        }
        break;
    case SD_MASKED:
        for (int i = 0; i < 6; i++) draw_bytes(f, 77 * (i + 1), 10 * i, 4, 10 * i + 14, 60, (const int[]){1, 2, 5, 10, 14, 8}[i]);
        break;
    case SD_CLEARED: {
        static const color all = {-1, .25f, -.75f, .1f}, more = {.5f, -7, 7, -.01f}; // two are beyond the limits
        clear_bytes(f, all, 0, 0, W, H, 15, 0);
        read_bytes(0, "after a clear");
        clear_bytes(f, more, 0, 0, W, H, 15, 1);
        draw_bytes(f, 5, 0, 0, W / 2, H, 15);
        for (int i = 0; i < 6; i++) clear_bytes(f, i & 2 ? all : more, 7 * i, 5 * i, 7 * i + 20, 5 * i + 13, i < 3 ? 15 : i == 3 ? 1 : i == 4 ? 10 : 7, i & 1);
        break;
    }
    case SD_LIMITED: { // colors that the format does not have
        static const color beyond = {-3, 1.5f, 100, -1.01f};
        flat(beyond, 8, 8, 40, 40, 0);
        for (int i = 0; i < 32 * 32; i++) set_bytes((8 + i / 32) * W + 8 + i % 32, parts, beyond);
        break;
    }
    case SD_PATCHED: // the program changes what a pass has drawn
        for (int i = 0; i < 2; i++) {
            int x = 9 * i + 2, y = 11 * i + 5, w = 23 + i, h = 19;
            signed char *data = malloc(w * h * parts);
            for (int k = 0; k < w * h * parts; k++) signed_want[(y + k / parts / w) * W + x + k / parts % w][k % parts] = data[k] = whole_next() % 255 - 127;
            glBindTexture(GL_TEXTURE_2D, t);
            glTexSubImage2D(GL_TEXTURE_2D, 0, x, y, w, h, format, GL_BYTE, data);
            no_error("glTexSubImage2D");
            free(data);
            if (!i) look_at_bytes(t, 0, W, H, 0, "after the first change");
            glBindFramebuffer(GL_FRAMEBUFFER, fbo);
            glViewport(0, 0, W, H);
        }
        draw_bytes(f, 31, 40, 40, 60, 60, 15);
        break;
    case SD_COPIED: case SD_DEFINED:
        for (int i = 0; i < SIGNED; i++) {
            int to = signed_formats[i].parts;
            if (to > parts) continue;
            GLuint other = whole_texture(GL_TEXTURE_2D);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            glBindFramebuffer(GL_FRAMEBUFFER, fbo);
            if (way == SD_DEFINED) {
                glCopyTexImage2D(GL_TEXTURE_2D, 0, signed_formats[i].internal, 0, 0, W, H, 0);
                for (int k = 0; k < W * H; k++) for (int j = 0; j < 4; j++) signed_want[k][j] = j < to ? signed_drawn[k][j] : j == 3 ? 127 : 0;
            } else {
                signed char *data = malloc(W * H * to);
                for (int k = 0; k < W * H; k++) set_bytes(k, 0, NULL);
                for (int k = 0; k < W * H * to; k++) signed_want[k / to][k % to] = data[k] = whole_next() % 255 - 127;
                glTexImage2D(GL_TEXTURE_2D, 0, signed_formats[i].internal, W, H, 0, signed_formats[i].format, GL_BYTE, data);
                free(data);
                glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 5, 9, 12, 3, 40, 50);
                for (int k = 0; k < 40 * 50; k++) memcpy(signed_want[(9 + k / 40) * W + 5 + k % 40], signed_drawn[(3 + k / 40) * W + 12 + k % 40], to);
            }
            char when[60];
            snprintf(when, sizeof when, "copied into %s", signed_formats[i].name);
            no_error(when);
            look_at_bytes(other, 0, W, H, 0, when);
        }
        if (way == SD_DEFINED && parts == 4) { // new levels need the same kind of numbers
            static const GLenum others[] = {GL_RGBA8, GL_RGBA, GL_RGB, GL_RGBA8I, GL_RGBA16F};
            for (int i = 0; i < 5; i++) {
                whole_texture(GL_TEXTURE_2D);
                glCopyTexImage2D(GL_TEXTURE_2D, 0, others[i], 0, 0, W, H, 0);
                GLenum e = glGetError();
                if (e != GL_INVALID_OPERATION) fail("a copy as 0x%x gives GL error 0x%x", others[i], e);
            }
        }
        return;
    case SD_BLITTED: // turned over and larger, into all targets with a sign, and into bytes and back
        for (int i = 0; i < SIGNED_TARGETS; i++) {
            int to = signed_formats[i].parts;
            GLuint other = signed_target(i);
            for (int k = 0; k < W * H; k++) set_bytes(k, 0, NULL);
            draw_bytes(i, 3, 0, 0, W, H, 15);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, other);
            glBlitFramebuffer(4, 6, 24, 26, 50, 2, 10, 42, GL_COLOR_BUFFER_BIT, GL_NEAREST);
            no_error("glBlitFramebuffer");
            for (int k = 0; k < 40 * 40; k++) memcpy(signed_want[(2 + k / 40) * W + 10 + k % 40], signed_drawn[(6 + k / 40 / 2) * W + 23 - k % 40 / 2], to);
            glBindFramebuffer(GL_FRAMEBUFFER, other);
            char when[60];
            snprintf(when, sizeof when, "in %s", signed_formats[i].name);
            read_bytes(0, when);
        }
        {
            static unsigned char bytes[W * H][4];
            GLuint small = framebuffer(texture(GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE), 0);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
            glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
            glBindFramebuffer(GL_FRAMEBUFFER, small);
            glReadPixels(0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, bytes);
            no_error("reading bytes without a sign");
            for (int i = 0; i < W * H * 4; i++) {
                int k = i % 4, old = signed_drawn[i / 4][k], want = old < 0 ? 0 : lroundf(old * 255 / 127.f);
                if (abs(bytes[i / 4][k] - want) > 1) fail("part %d of texel %d,%d without a sign is %d instead of %d", k, i / 4 % W, i / 4 / W, bytes[i / 4][k], want);
                signed_want[i / 4][k] = k < parts ? lroundf(want * 127 / 255.f) : k == 3 ? 127 : 0;
            }
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbo);
            glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
            glBindFramebuffer(GL_FRAMEBUFFER, fbo);
            read_bytes(1, "after the way back");
        }
        return;
    case SD_BITS: { // glCopyImageSubData into integers and bytes
        PFNGLCOPYIMAGESUBDATAPROC copy_image = (PFNGLCOPYIMAGESUBDATAPROC)eglGetProcAddress("glCopyImageSubData");
        if (!copy_image) copy_image = (PFNGLCOPYIMAGESUBDATAPROC)eglGetProcAddress("glCopyImageSubDataEXT");
        if (!copy_image) skip("no glCopyImageSubData");
        static const GLenum whole[] = {GL_R8I, GL_RG8I, GL_RGBA8I};
        static GLint got[W * H][4];
        GLuint other = whole_texture(GL_TEXTURE_2D);
        glTexStorage2D(GL_TEXTURE_2D, 1, whole[f], W, H);
        framebuffer(other, 0);
        glClearBufferiv(GL_COLOR, 0, (const GLint[4]){1, 2, 3, 4});
        copy_image(t, GL_TEXTURE_2D, 0, 3, 7, 0, other, GL_TEXTURE_2D, 0, 20, 1, 0, 33, 44, 1);
        no_error("glCopyImageSubData");
        glReadPixels(0, 0, W, H, GL_RGBA_INTEGER, GL_INT, got);
        no_error("reading the integers");
        for (int i = 0; i < W * H; i++) {
            int x = i % W - 20, y = i / W - 1, in = x >= 0 && x < 33 && y >= 0 && y < 44;
            for (int k = 0; k < 4; k++) {
                int want = k >= parts ? k == 3 : in ? signed_drawn[(y + 7) * W + x + 3][k] : k + 1;
                if (got[i][k] != want) fail("integer %d of texel %d,%d is %d instead of %d", k, i % W, i / W, got[i][k], want);
            }
        }
        return;
    }
    case SD_LEVELS: { // mipmaps of what a pass has drawn, whose averages have to be close
        static float mean[W * H][4];
        GLuint own = whole_texture(GL_TEXTURE_2D);
        glTexStorage2D(GL_TEXTURE_2D, 5, signed_formats[f].internal, W, H);
        framebuffer(own, 0);
        draw_bytes(f, 0, 0, 0, W, H, 15);
        glGenerateMipmap(GL_TEXTURE_2D);
        no_error("glGenerateMipmap");
        for (int i = 0; i < W * H; i++) for (int k = 0; k < 4; k++) mean[i][k] = signed_drawn[i][k];
        for (int l = 0; l < 5; l++) {
            int w = W >> l, h = H >> l;
            char when[30];
            for (int i = 0; i < w * h; i++) for (int k = 0; k < 4; k++) signed_want[i][k] = lroundf(mean[i][k]);
            snprintf(when, sizeof when, "in level %d", l);
            look_at_bytes(own, l, w, h, l, when);
            for (int i = 0; i < w * h / 4; i++) for (int k = 0; k < 4; k++) {
                int at = i / (w / 2) * 2 * w + i % (w / 2) * 2;
                mean[i][k] = (mean[at][k] + mean[at + 1][k] + mean[at + w][k] + mean[at + w + 1][k]) / 4;
            }
        }
        return;
    }
    case SD_SEVERAL: { // beside bytes without a sign
        static struct target t8;
        t8.f = &formats[RGBA8];
        GLuint q, more = texture(GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE);
        static const color own = {-.5f, 1, -1, .75f};
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, more, 0);
        glDrawBuffers(2, (const GLenum[]){GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1});
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) fail("the framebuffer is incomplete");
        glClearBufferfv(GL_COLOR, 1, A);
        q = program(RECT_VS, "#version 300 es\nprecision highp float;\nuniform vec4 color;\nlayout(location = 0) out vec4 a;\nlayout(location = 1) out vec4 b;\n"
                             "void main() { a = vec4(-0.5, 1.0, -1.0, 0.75); b = color; }\n");
        glUseProgram(q);
        glUniform4fv(glGetUniformLocation(q, "color"), 1, B);
        draw_rect(q, 10, 20, 50, 60, 0);
        no_error("drawing");
        put(&t8, 0, 0, W, H, A);
        put(&t8, 10, 20, 50, 60, B);
        for (int i = 0; i < 40 * 40; i++) set_bytes((20 + i / 40) * W + 10 + i % 40, parts, own);
        t8.tex = more;
        glBindTexture(GL_TEXTURE_2D, more);
        check(&t8, "in the bytes without a sign");
        break;
    }
    }
    no_error("drawing");
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    read_bytes(0, "in the target");
    if (t) look_at_bytes(t, 0, W, H, 0, "in the texture");
}

// Blending limits the colors of the program, the constant and the sum, but not the
// factors: one minus a color of -1 is two.
static float signed_factor(GLenum f, int k, const float *src, const float *dst, const float *c) {
    float v[4] = {src[k], src[3], dst[k], dst[3]};
    switch (f) {
    case GL_ZERO: return 0;
    case GL_ONE: return 1;
    case GL_SRC_COLOR: return v[0];
    case GL_ONE_MINUS_SRC_COLOR: return 1 - v[0];
    case GL_SRC_ALPHA: return v[1];
    case GL_ONE_MINUS_SRC_ALPHA: return 1 - v[1];
    case GL_DST_COLOR: return v[2];
    case GL_ONE_MINUS_DST_COLOR: return 1 - v[2];
    case GL_DST_ALPHA: return v[3];
    case GL_ONE_MINUS_DST_ALPHA: return 1 - v[3];
    case GL_CONSTANT_COLOR: return c[k];
    case GL_ONE_MINUS_CONSTANT_COLOR: return 1 - c[k];
    case GL_CONSTANT_ALPHA: return c[3];
    case GL_ONE_MINUS_CONSTANT_ALPHA: return 1 - c[3];
    default: return k == 3 ? 1 : fminf(v[1], 1 - v[3]);
    }
}
static void signed_blended(int arg) {
    static const GLenum factors[] = {GL_ZERO, GL_ONE, GL_SRC_COLOR, GL_ONE_MINUS_SRC_COLOR, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_DST_COLOR, GL_ONE_MINUS_DST_COLOR,
                                     GL_DST_ALPHA, GL_ONE_MINUS_DST_ALPHA, GL_CONSTANT_COLOR, GL_ONE_MINUS_CONSTANT_COLOR, GL_CONSTANT_ALPHA, GL_ONE_MINUS_CONSTANT_ALPHA, GL_SRC_ALPHA_SATURATE};
    static const GLenum equations[] = {GL_FUNC_ADD, GL_FUNC_SUBTRACT, GL_FUNC_REVERSE_SUBTRACT, GL_MIN, GL_MAX};
    static const color sources[] = {{.5f, -.25f, 1, .5f}, {-1, 3, -2, -.5f}, {.75f, -.75f, .125f, 1.5f}}, constant = {-1.5f, .5f, -.25f, .75f};
    enum { SIDE = 8, SQUARES = (W / SIDE) * (H / SIDE), COUNT = sizeof factors / sizeof *factors };
    int f = arg / 5, parts = signed_formats[f].parts;
    if (!strstr((const char *)glGetString(GL_EXTENSIONS), "GL_EXT_render_snorm")) skip("no GL_EXT_render_snorm");
    float held[4], limited[4];
    signed_target(f);
    for (int k = 0; k < 4; k++) held[k] = fmaxf(-1, fminf(constant[k], 1));
    for (int first = 0; first < COUNT * COUNT; first += SQUARES) {
        glDisable(GL_BLEND);
        draw_bytes(f, first, 0, 0, W, H, 15);
        for (int i = 0; i < W * H; i++) for (int k = parts; k < 4; k++) signed_want[i][k] = k == 3 ? 127 : 0;
        glEnable(GL_BLEND);
        glBlendEquation(equations[arg % 5]);
        glBlendColor(constant[0], constant[1], constant[2], constant[3]);
        for (int i = first; i < first + SQUARES && i < COUNT * COUNT; i++) {
            GLenum s = factors[i / COUNT], d = factors[i % COUNT];
            const float *src = sources[i % 3];
            int x0 = i % (W / SIDE) * SIDE, y0 = (i - first) / (W / SIDE) * SIDE;
            for (int k = 0; k < 4; k++) limited[k] = fmaxf(-1, fminf(src[k], 1));
            glBlendFuncSeparate(s, d, d, s);
            flat(src, x0, y0, x0 + SIDE, y0 + SIDE, 0);
            for (int y = y0; y < y0 + SIDE; y++) for (int x = x0; x < x0 + SIDE; x++) {
                float old[4], c[4];
                for (int k = 0; k < 4; k++) old[k] = signed_want[y * W + x][k] / 127.f;
                for (int k = 0; k < 4; k++) {
                    float a = limited[k] * signed_factor(k == 3 ? d : s, k, limited, old, held), b = old[k] * signed_factor(k == 3 ? s : d, k, limited, old, held);
                    switch (arg % 5) {
                    case 0: c[k] = a + b; break;
                    case 1: c[k] = a - b; break;
                    case 2: c[k] = b - a; break;
                    case 3: c[k] = fminf(limited[k], old[k]); break;
                    default: c[k] = fmaxf(limited[k], old[k]);
                    }
                }
                set_bytes(y * W + x, parts, c);
            }
        }
        glBlendEquation(GL_FUNC_ADD);
        glDisable(GL_BLEND);
        no_error("blending");
        char when[40];
        snprintf(when, sizeof when, "in the pairs of factors from %d", first);
        read_bytes(1, when);
    }
}

// What programs learn about the formats.
static void signed_state(int arg) {
    (void)arg;
    int targets = strstr((const char *)glGetString(GL_EXTENSIONS), "GL_EXT_render_snorm") != 0;
    for (int i = 0; i < SIGNED; i++) {
        GLint v, t;
        whole_texture(GL_TEXTURE_2D);
        glTexStorage2D(GL_TEXTURE_2D, 2, signed_formats[i].internal, 8, 8);
        for (int k = 0; k < 4; k++) {
            int known = k < signed_formats[i].parts;
            glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_RED_SIZE + k, &v);
            if (v != (known ? 8 : 0)) fail("%s has %d bits for part %d", signed_formats[i].name, v, k);
            glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_RED_TYPE + k, &v);
            if (v != (known ? GL_SIGNED_NORMALIZED : GL_NONE)) fail("%s has numbers of type 0x%x", signed_formats[i].name, v);
        }
        glGetIntegerv(GL_TEXTURE_BINDING_2D, &t);
        glGenerateMipmap(GL_TEXTURE_2D);
        GLenum e = glGetError(), want = targets && i < SIGNED_TARGETS ? GL_NO_ERROR : GL_INVALID_OPERATION;
        if (e != want) fail("glGenerateMipmap with %s gives GL error 0x%x", signed_formats[i].name, e);
        framebuffer(t, 0);
        int complete = glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
        if (i < SIGNED_TARGETS && complete != targets) fail("a framebuffer with %s is %scomplete", signed_formats[i].name, complete ? "" : "in");
        if (!complete) continue;
        glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_COMPONENT_TYPE, &v);
        if (v != GL_SIGNED_NORMALIZED) fail("a target with %s has numbers of type 0x%x", signed_formats[i].name, v);
        glGetIntegerv(GL_IMPLEMENTATION_COLOR_READ_TYPE, &v);
        if (v != GL_BYTE) fail("a target with %s has type 0x%x to read", signed_formats[i].name, v);
        no_error(signed_formats[i].name);
    }
    no_error("the formats");
}

static void add_signed(void) {
    static const char *const equations[] = {"add", "subtract", "reverse", "min", "max"};
    for (int i = 0; i < SIGNED_TARGETS * SD_WAYS; i++) add(signed_drawn_to, i, "signed-%s-%s", signed_formats[i / SD_WAYS].name, signed_draws[i % SD_WAYS]);
    for (int i = 0; i < SIGNED_TARGETS * 5; i++) add(signed_blended, i, "signed-%s-blend-%s", signed_formats[i / 5].name, equations[i % 5]);
    add(signed_state, 0, "signed-state");
}
