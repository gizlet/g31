// Depths as floats, and depths from a pixel buffer. A part of glcheck.c.
enum { ZF_TEXTURE, ZF_LAYER, ZF_SIDE, ZF_BUFFER, ZF_SAMPLES, ZF_KINDS };
static const char *const zf_kinds[] = {"texture", "layer", "side", "buffer", "samples"};
static float zf_depth[H][W];
static int zf_stencil[H][W];

static const char ZF_VS[] = "#version 310 es\nlayout(location = 0) in vec2 p;\nuniform vec4 rect;\nuniform float z;\n"
                            "void main() { gl_Position = vec4(mix(rect.xy, rect.zw, p), z, 1.0); }\n";

// What a texture has, bit for bit: the depth, and the stencil if there is one.
static void zf_look(GLuint tex, GLenum target, int stencil, const char *when) {
    static GLuint out, fbo;
    static uint32_t got[H][W];
    static const char *const kinds[] = {"sampler2D", "sampler2DArray", "samplerCube"};
    int kind = target == GL_TEXTURE_2D_ARRAY ? 1 : target == GL_TEXTURE_CUBE_MAP ? 2 : 0;
    if (!out) out = texture(GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE), fbo = framebuffer(out, 0);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_STENCIL_TEST);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glViewport(0, 0, W, H);
    for (int part = 0; part <= stencil; part++) {
        char fs[900];
        snprintf(fs, sizeof fs,
                 "#version 310 es\nprecision highp float;\nprecision highp int;\nuniform highp %s%s t;\nout vec4 o;\n"
                 "void main() {\n    vec2 at = gl_FragCoord.xy / 64.0;\n    uint v = %s(texture(t, %s).r);\n"
                 "    o = vec4(v & 255u, v >> 8 & 255u, v >> 16 & 255u, v >> 24) / 255.0;\n}\n",
                 part ? "u" : "", kinds[kind], part ? "" : "floatBitsToUint",
                 kind == 1 ? "vec3(at, 2.0)" : kind == 2 ? "vec3(2.0 * at.x - 1.0, 1.0 - 2.0 * at.y, 1.0)" : "at");
        GLuint p = program(ZF_VS, fs);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(target, tex);
        if (stencil) glTexParameteri(target, GL_DEPTH_STENCIL_TEXTURE_MODE, part ? GL_STENCIL_INDEX : GL_DEPTH_COMPONENT);
        glDisable(GL_BLEND);
        draw_rect(p, 0, 0, W, H, 0);
        memset(got, 0x77, sizeof got);
        glReadPixels(0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, got);
        no_error(when);
        int wrong = 0, fx = 0, fy = 0;
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                uint32_t want = (uint32_t)zf_stencil[y][x];
                if (!part) memcpy(&want, &zf_depth[y][x], 4);
                if (got[y][x] != want && !wrong++) fx = x, fy = y;
            }
        float z;
        memcpy(&z, &got[fy][fx], 4);
        if (wrong && part) fail("%s, the stencil of %d texels is wrong, first at %d,%d: %u instead of %d", when, wrong, fx, fy, got[fy][fx], zf_stencil[fy][fx]);
        if (wrong) fail("%s, the depth of %d texels is wrong, first at %d,%d: %.9g instead of %.9g", when, wrong, fx, fy, z, zf_depth[fy][fx]);
    }
}

static GLuint zf_texture(GLenum target, GLenum internal) {
    GLuint tex;
    glGenTextures(1, &tex);
    glBindTexture(target, tex);
    if (target == GL_TEXTURE_2D_ARRAY) glTexStorage3D(target, 1, internal, W, H, 3);
    else glTexStorage2D(target, 1, internal, W, H);
    glTexParameteri(target, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(target, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    return tex;
}

// Draw a rectangle that writes its own depth where it is nearer than what is there.
static void zf_rect(struct target *t, int x0, int y0, int x1, int y1, float z, const color c, int mark) {
    static GLuint p;
    if (!p)
        p = program(ZF_VS, "#version 310 es\nprecision highp float;\nuniform float depth;\nuniform vec4 color;\nout vec4 o;\n"
                           "void main() { gl_FragDepth = depth; o = color; }\n");
    glUseProgram(p);
    glUniform1f(glGetUniformLocation(p, "depth"), z);
    glUniform4fv(glGetUniformLocation(p, "color"), 1, c);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glEnable(GL_STENCIL_TEST);
    glStencilFunc(GL_ALWAYS, mark, 255);
    glStencilOp(GL_KEEP, GL_KEEP, GL_REPLACE);
    draw_rect(p, x0, y0, x1, y1, 0);
    for (int y = y0; y < y1; y++)
        for (int x = x0; x < x1; x++)
            if (z < zf_depth[y][x]) zf_depth[y][x] = z, zf_stencil[y][x] = mark, memcpy(t->want[y][x], c, sizeof(color));
}

static void float_depth(int arg) {
    int kind = arg % ZF_KINDS, stencil = arg / ZF_KINDS;
    GLenum internal = stencil ? GL_DEPTH32F_STENCIL8 : GL_DEPTH_COMPONENT32F;
    GLenum point = stencil ? GL_DEPTH_STENCIL_ATTACHMENT : GL_DEPTH_ATTACHMENT;
    GLenum target = kind == ZF_LAYER ? GL_TEXTURE_2D_ARRAY : kind == ZF_SIDE ? GL_TEXTURE_CUBE_MAP : GL_TEXTURE_2D;
    static struct target t;
    GLuint fbo, tex = 0, names[2];
    if (!make(&t, RGBA8, 0)) return;
    fbo = t.fbo;
    if (kind < ZF_BUFFER) {
        tex = zf_texture(target, internal);
        if (kind == ZF_LAYER) glFramebufferTextureLayer(GL_FRAMEBUFFER, point, tex, 0, 2);
        else glFramebufferTexture2D(GL_FRAMEBUFFER, point, kind == ZF_SIDE ? GL_TEXTURE_CUBE_MAP_POSITIVE_Z : GL_TEXTURE_2D, tex, 0);
    } else {
        glGenRenderbuffers(2, names);
        if (kind == ZF_SAMPLES) {
            glGenFramebuffers(1, &fbo);
            glBindFramebuffer(GL_FRAMEBUFFER, fbo);
            glBindRenderbuffer(GL_RENDERBUFFER, names[0]);
            glRenderbufferStorageMultisample(GL_RENDERBUFFER, 4, GL_RGBA8, W, H);
            glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, names[0]);
        }
        glBindRenderbuffer(GL_RENDERBUFFER, names[1]);
        if (kind == ZF_SAMPLES) glRenderbufferStorageMultisample(GL_RENDERBUFFER, 4, internal, W, H);
        else glRenderbufferStorage(GL_RENDERBUFFER, internal, W, H);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, point, GL_RENDERBUFFER, names[1]);
    }
    no_error("an image with floats as depths");
    GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (status != GL_FRAMEBUFFER_COMPLETE) fail("status 0x%x of the framebuffer", status);
    // Half of the smallest step of 24 bits, or less, lies between these.
    float near = nextafterf(.1f, 0), far = nextafterf(.1f, 1);
    glViewport(0, 0, W, H);
    glClearColor(A[0], A[1], A[2], A[3]);
    glClearDepthf(.7f);
    glClearStencil(7);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    put(&t, 0, 0, W, H, A);
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) zf_depth[y][x] = .7f, zf_stencil[y][x] = 7;
    zf_rect(&t, 4, 4, 40, 40, .1f, B, 100);
    glFlush();
    zf_rect(&t, 20, 20, 60, 60, near, C, 200); // before all of them
    zf_rect(&t, 0, 30, 30, 62, far, D, 33);    // behind both
    glFlush();
    zf_rect(&t, 50, 0, 64, 64, 1e-20f, B, 255);
    if (stencil) { // only where the first one is left, and one more there
        glDepthFunc(GL_ALWAYS);
        glDepthMask(GL_FALSE);
        glStencilFunc(GL_EQUAL, 100, 255);
        glStencilOp(GL_KEEP, GL_KEEP, GL_INCR);
        flat(A, 0, 0, W, 16, 0);
        glDepthMask(GL_TRUE);
        for (int y = 0; y < 16; y++)
            for (int x = 0; x < W; x++)
                if (zf_stencil[y][x] == 100) zf_stencil[y][x] = 101, memcpy(t.want[y][x], A, sizeof(color));
    }
    glDisable(GL_STENCIL_TEST);
    glDisable(GL_DEPTH_TEST);
    no_error("passes with floats as depths");
    if (kind == ZF_SAMPLES) {
        glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, t.fbo);
        glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        no_error("glBlitFramebuffer of the colors");
    }
    check(&t, "the colors");
    if (kind >= ZF_BUFFER) { // no draw can read it, so copy it to a texture
        GLuint copy;
        tex = zf_texture(GL_TEXTURE_2D, internal);
        glGenFramebuffers(1, &copy);
        glBindFramebuffer(GL_FRAMEBUFFER, copy);
        glFramebufferTexture2D(GL_FRAMEBUFFER, point, GL_TEXTURE_2D, tex, 0);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
        glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_DEPTH_BUFFER_BIT | (stencil ? GL_STENCIL_BUFFER_BIT : 0), GL_NEAREST);
        no_error("glBlitFramebuffer of the depths");
    }
    zf_look(tex, target, stencil, "after the passes");
}

// Blits of a part of the depths, of the stencil alone, and to another size.
static void float_depth_blit(int stencil) {
    GLenum internal = stencil ? GL_DEPTH32F_STENCIL8 : GL_DEPTH_COMPONENT32F;
    GLenum point = stencil ? GL_DEPTH_STENCIL_ATTACHMENT : GL_DEPTH_ATTACHMENT;
    GLuint tex[2], fbo[2];
    glGenFramebuffers(2, fbo);
    for (int i = 0; i < 2; i++) {
        tex[i] = zf_texture(GL_TEXTURE_2D, internal);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo[i]);
        glFramebufferTexture2D(GL_FRAMEBUFFER, point, GL_TEXTURE_2D, tex[i], 0);
        glViewport(0, 0, W, H);
        glClearDepthf(i ? .3f : .6f);
        glClearStencil(i ? 9 : 77);
        glClear(GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, fbo[0]);
    static struct target unused;
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) zf_depth[y][x] = .6f, zf_stencil[y][x] = 77;
    zf_rect(&unused, 8, 8, 40, 24, .1f, A, 5);
    glDisable(GL_STENCIL_TEST);
    glDisable(GL_DEPTH_TEST);
    static float from[H][W];
    static int marks[H][W];
    memcpy(from, zf_depth, sizeof from);
    memcpy(marks, zf_stencil, sizeof marks);
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) zf_depth[y][x] = .3f, zf_stencil[y][x] = 9;
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo[0]);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbo[1]);
    static const int areas[][8] = {{0, 0, 32, 32, 20, 28, 52, 60}, {0, 0, 32, 16, 0, 0, 64, 32}, {4, 4, 28, 28, 36, 32, 60, 56}};
    static const GLbitfield masks[] = {GL_DEPTH_BUFFER_BIT, GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT, GL_STENCIL_BUFFER_BIT};
    for (int i = 0; i < 2 + stencil; i++) {
        const int *a = areas[i];
        GLbitfield mask = stencil ? masks[i] : GL_DEPTH_BUFFER_BIT;
        glBlitFramebuffer(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], mask, GL_NEAREST);
        no_error("glBlitFramebuffer");
        int scale = (a[6] - a[4]) / (a[2] - a[0]);
        for (int y = a[5]; y < a[7]; y++)
            for (int x = a[4]; x < a[6]; x++) {
                int sx = a[0] + (x - a[4]) / scale, sy = a[1] + (y - a[5]) / scale;
                if (mask & GL_DEPTH_BUFFER_BIT) zf_depth[y][x] = from[sy][sx];
                if (mask & GL_STENCIL_BUFFER_BIT) zf_stencil[y][x] = marks[sy][sx];
            }
        zf_look(tex[1], GL_TEXTURE_2D, stencil, i ? i == 1 ? "a larger part" : "only the stencil" : "a part");
        glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo[0]);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbo[1]);
    }
}

// Comparisons that a depth of 24 bits cannot tell from each other.
static void float_depth_shadow(int arg) {
    int kind = arg % 3, stencil = arg / 3;
    static const char *const kinds[] = {"sampler2DShadow", "sampler2DArrayShadow", "samplerCubeShadow"};
    static const GLenum targets[] = {GL_TEXTURE_2D, GL_TEXTURE_2D_ARRAY, GL_TEXTURE_CUBE_MAP};
    static const char *const places[] = {"vec3(at, z)", "vec4(at, 2.0, z)", "vec4(2.0 * at.x - 1.0, 1.0 - 2.0 * at.y, 1.0, z)"};
    static struct target out;
    static struct { float z; uint32_t stencil; } both[H][W];
    static float texels[H][W];
    char fs[900];
    GLenum target = targets[kind], format = stencil ? GL_DEPTH_STENCIL : GL_DEPTH_COMPONENT, type = stencil ? GL_FLOAT_32_UNSIGNED_INT_24_8_REV : GL_FLOAT;
    if (!make(&out, RGBA8, 0)) return;
    glViewport(0, 0, W, H);
    snprintf(fs, sizeof fs,
             "#version 310 es\nprecision highp float;\nprecision highp int;\nuniform highp %s t;\nuniform uint more;\nuniform float most;\nout vec4 o;\n"
             "void main() {\n    vec2 at = gl_FragCoord.xy / 64.0;\n    uvec2 texel = uvec2(gl_FragCoord.xy);\n"
             "    float z = most > 0.0 ? most : uintBitsToFloat(0x3e800000u + texel.x + 64u * texel.y + more);\n    o = vec4(texture(t, %s), 0.0, 0.0, 1.0);\n}\n",
             kinds[kind], places[kind]);
    GLuint p = program(ZF_VS, fs), tex = zf_texture(target, stencil ? GL_DEPTH32F_STENCIL8 : GL_DEPTH_COMPONENT32F);
    for (uint32_t i = 0; i < W * H; i++) {
        uint32_t bits = 0x3e800000u + i;
        memcpy(&texels[i / W][i % W], &bits, 4);
    }
    glTexParameteri(target, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
    static const struct { GLenum how; uint32_t more; float most; int found; const char *name; } ways[] = {
        {GL_EQUAL, 0, 0, 1, "the same numbers"}, {GL_EQUAL, 1, 0, 0, "the next numbers"}, {GL_LESS, 0xffffffffu, 0, 1, "the numbers before"},
        {GL_LESS, 0, 0, 0, "less than the same"}, {GL_GREATER, 1, 0, 1, "greater by one step"},
        {GL_LEQUAL, 0, 1.5f, 0, "a number above one"},
    };
    for (int i = 0; i < (int)(sizeof ways / sizeof *ways); i++) {
        glBindTexture(target, tex);
        if (ways[i].most > 0) for (int k = 0; k < W * H; k++) texels[k / W][k % W] = 1;
        for (int k = 0; k < W * H; k++) both[k / W][k % W].z = texels[k / W][k % W], both[k / W][k % W].stencil = (uint32_t)k & 255;
        const void *from = stencil ? (const void *)both : texels;
        if (kind == 1) glTexSubImage3D(target, 0, 0, 0, 2, W, H, 1, format, type, from);
        else glTexSubImage2D(kind ? GL_TEXTURE_CUBE_MAP_POSITIVE_Z : target, 0, 0, 0, W, H, format, type, from);
        glTexParameteri(target, GL_TEXTURE_COMPARE_FUNC, (GLint)ways[i].how);
        glUseProgram(p);
        glUniform1ui(glGetUniformLocation(p, "more"), ways[i].more);
        glUniform1f(glGetUniformLocation(p, "most"), ways[i].most);
        glBindFramebuffer(GL_FRAMEBUFFER, out.fbo);
        draw_rect(p, 0, 0, W, H, 0);
        no_error("a comparison with floats");
        const color c = {(float)ways[i].found, 0, 0, 1};
        put(&out, 0, 0, W, H, c);
        check(&out, ways[i].name);
    }
}

// Texels from a pixel buffer, with other bytes around them.
static const struct { GLenum internal, format, type; int bytes; const char *name; } zf_uploads[] = {
    {GL_DEPTH_COMPONENT16, GL_DEPTH_COMPONENT, GL_UNSIGNED_SHORT, 2, "16"},
    {GL_DEPTH_COMPONENT24, GL_DEPTH_COMPONENT, GL_UNSIGNED_INT, 4, "24"},
    {GL_DEPTH_COMPONENT32F, GL_DEPTH_COMPONENT, GL_FLOAT, 4, "32f"},
    {GL_DEPTH24_STENCIL8, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, 4, "24-8"},
    {GL_DEPTH32F_STENCIL8, GL_DEPTH_STENCIL, GL_FLOAT_32_UNSIGNED_INT_24_8_REV, 8, "32f-8"},
};
enum { ZF_UPLOADS = sizeof zf_uploads / sizeof *zf_uploads };

static void depth_upload(int arg) {
    int buffer = arg / ZF_UPLOADS, i = arg % ZF_UPLOADS, bytes = zf_uploads[i].bytes, stencil = i > 2, exact = i == 2 || i == 4;
    enum { ROW = W + 6, X = 3, Y = 2 };
    static unsigned char data[8 * (ROW * (H + Y) + 1)];
    memset(data, 0x5a, sizeof data);
    int start = buffer ? 8 : 0;
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            unsigned char *to = data + start + bytes * (ROW * (y + Y) + x + X);
            float z = (float)(y * W + x) / (W * H - 1);
            if (exact) z *= .1f;
            uint32_t mark = (uint32_t)(x * 3 + y) & 255, word;
            uint16_t half = (uint16_t)lroundf(z * 65535);
            zf_depth[y][x] = z, zf_stencil[y][x] = (int)mark;
            if (i == 0) memcpy(to, &half, 2), zf_depth[y][x] = (float)half / 65535;
            else if (exact) memcpy(to, &z, 4), memcpy(to + 4, &mark, i == 4 ? 4 : 0);
            else {
                uint32_t fixed = (uint32_t)llround((double)z * 16777215);
                word = fixed << 8 | (i == 3 ? mark : fixed >> 16);
                memcpy(to, &word, 4), zf_depth[y][x] = (float)((double)fixed / 16777215);
            }
        }
    GLuint tex, pbo;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    if (buffer) {
        glGenBuffers(1, &pbo);
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
        glBufferData(GL_PIXEL_UNPACK_BUFFER, sizeof data, data, GL_STATIC_DRAW);
    }
    const void *from = buffer ? (const void *)(uintptr_t)start : data;
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, ROW);
    glPixelStorei(GL_UNPACK_SKIP_PIXELS, X);
    glPixelStorei(GL_UNPACK_SKIP_ROWS, Y);
    glTexImage2D(GL_TEXTURE_2D, 0, (GLint)zf_uploads[i].internal, W, H, 0, zf_uploads[i].format, zf_uploads[i].type, from);
    no_error("glTexImage2D");
    // A part of it again, from another place.
    glPixelStorei(GL_UNPACK_SKIP_PIXELS, X + 7);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 20, 30, 16, 8, zf_uploads[i].format, zf_uploads[i].type, from);
    no_error("glTexSubImage2D");
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
    glPixelStorei(GL_UNPACK_SKIP_PIXELS, 0);
    glPixelStorei(GL_UNPACK_SKIP_ROWS, 0);
    for (int y = 0; y < 8; y++)
        for (int x = 0; x < 16; x++) zf_depth[30 + y][20 + x] = zf_depth[y][7 + x], zf_stencil[30 + y][20 + x] = zf_stencil[y][7 + x];
    if (exact) return zf_look(tex, GL_TEXTURE_2D, stencil, "after the uploads");
    static struct target out;
    if (!make(&out, RGBA8, 0)) return;
    glViewport(0, 0, W, H);
    GLuint p = program(ZF_VS, "#version 310 es\nprecision highp float;\nuniform highp sampler2D t;\nout vec4 o;\n"
                              "void main() { float z = texelFetch(t, ivec2(gl_FragCoord.xy), 0).r; o = vec4(z, fract(z * 32.0), 0.0, 1.0); }\n");
    glBindTexture(GL_TEXTURE_2D, tex);
    draw_rect(p, 0, 0, W, H, 0);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            float z = zf_depth[y][x];
            const color c = {z, z * 32 - floorf(z * 32), 0, 1};
            put(&out, x, y, x + 1, y + 1, c);
        }
    check(&out, "after the uploads");
}

// Passes that have a depth texture and nothing else. A picture shows a part of its texels after
// each of them.
enum { SP_CLEARED, SP_KEPT, SP_PARTS, SP_HOLES, SP_COLORS, SP_EMPTY, SP_WAYS };
static const char *const sp_ways[] = {"cleared", "kept", "parts", "holes", "colors", "empty"};
static void shadow_passes(int arg) {
    enum { STEP = 3, SIDE = STEP * W };
    int how = arg % SP_WAYS;
    static float depth[SIDE][SIDE];
    static struct target t, aside;
    GLuint z, fbo;
    GLenum none = GL_NONE;
    if (!make(&t, RGBA8, 0) || !make(&aside, RGBA8, 0)) return;
    clear(&aside, B, -1);
    glGenTextures(1, &z);
    glBindTexture(GL_TEXTURE_2D, z);
    glTexStorage2D(GL_TEXTURE_2D, 1, arg < SP_WAYS ? GL_DEPTH_COMPONENT24 : GL_DEPTH_COMPONENT16, SIDE, SIDE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, z, 0);
    glDrawBuffers(1, &none);
    GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (status != GL_FRAMEBUFFER_COMPLETE) fail("status 0x%x of the framebuffer", status);
    GLuint p = program(RECT_VS, how == SP_HOLES ? "#version 300 es\nvoid main() { if (((int(gl_FragCoord.x) >> 2) + (int(gl_FragCoord.y) >> 2)) % 2 == 0) discard; }\n"
                              : how == SP_COLORS ? "#version 300 es\nprecision highp float;\nuniform sampler2D s;\nout vec4 o;\nvoid main() { o = texture(s, gl_FragCoord.xy / 192.0); }\n"
                                                 : "#version 300 es\nvoid main() {}\n");
    GLuint look = program(RECT_VS, "#version 300 es\nprecision highp float;\nuniform highp sampler2D t;\nout vec4 o;\n"
                                   "void main() { o = vec4(texelFetch(t, ivec2(gl_FragCoord.xy) * 3 + 1, 0).r); }\n");
    for (int n = 0; n < 24; n++) {
        // The rectangles of each pass are in a quarter of the image, if it draws in parts.
        int parts = how == SP_PARTS, side = parts ? SIDE / 2 : SIDE, left = parts ? n % 2 * side : 0, top = parts ? n / 2 % 2 * side : 0;
        float back = .95f - (float)(n % 5) / 20;
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glViewport(left, top, side, side);
        glScissor(left, top, side, side);
        glEnable(GL_DEPTH_TEST), glDepthFunc(GL_LESS);
        glClearDepthf(back);
        if (parts) glEnable(GL_SCISSOR_TEST);
        if (!n || how == SP_CLEARED || how == SP_COLORS || how == SP_EMPTY || (parts && n % 8 < 4)) {
            // The first one is for all of them.
            if (!n) glDisable(GL_SCISSOR_TEST);
            glClear(GL_DEPTH_BUFFER_BIT);
            for (int y = n ? top : 0; y < (n ? top + side : SIDE); y++)
                for (int x = n ? left : 0; x < (n ? left + side : SIDE); x++) depth[y][x] = back;
            if (!n && parts) glEnable(GL_SCISSOR_TEST);
        }
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, aside.tex);
        for (int i = 0; i < 3 && how != SP_EMPTY; i++) {
            int x0 = (n * 10 + i * 22) % 44, y0 = (n * 6 + i * 14) % 44, x1 = x0 + 20, y1 = y0 + 18;
            float at = .8f - (float)((n * 3 + i) % 64) / 100;
            draw_rect(p, x0, y0, x1, y1, at * 2 - 1);
            for (int y = top + y0 * side / H; y < top + y1 * side / H; y++)
                for (int x = left + x0 * side / W; x < left + x1 * side / W; x++)
                    if (at < depth[y][x] && (how != SP_HOLES || ((x >> 2) + (y >> 2)) % 2)) depth[y][x] = at;
        }
        glDisable(GL_SCISSOR_TEST);
        glDisable(GL_DEPTH_TEST);
        no_error("a pass with a depth texture");
        glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
        glViewport(0, 0, W, H);
        glBindTexture(GL_TEXTURE_2D, z);
        draw_rect(look, 0, 0, W, H, 0);
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
                for (int k = 0; k < 4; k++) t.want[y][x][k] = depth[y * STEP + 1][x * STEP + 1];
        if (n % 3) continue; // several passes on their way at a time
        char when[20];
        snprintf(when, sizeof when, "after pass %d", n);
        check(&t, when);
    }
    check(&t, "in the end");
}

static void add_depths(void) {
    for (int i = 0; i < 2 * ZF_KINDS; i++) add(float_depth, i, "float-depth-%s%s", zf_kinds[i % ZF_KINDS], i < ZF_KINDS ? "" : "-stencil");
    for (int i = 0; i < 2; i++) add(float_depth_blit, i, "float-depth-blit%s", i ? "-stencil" : "");
    for (int i = 0; i < 6; i++) add(float_depth_shadow, i, "float-depth-shadow-%s%s", i % 3 ? i % 3 == 1 ? "array" : "cube" : "2d", i < 3 ? "" : "-stencil");
    for (int i = 0; i < 2 * SP_WAYS; i++) add(shadow_passes, i, "shadow-pass-%s%s", sp_ways[i % SP_WAYS], i < SP_WAYS ? "" : "-16");
    for (int i = 0; i < 2 * ZF_UPLOADS; i++) add(depth_upload, i, "depth-upload-%s%s", zf_uploads[i % ZF_UPLOADS].name, i < ZF_UPLOADS ? "" : "-buffer");
}
