// glCopyImageSubData from images that a pass has drawn, between all kinds of images. A
// part of glcheck.c.
enum { CO_FLAT, CO_ARRAY, CO_CUBE, CO_VOLUME, CO_BUFFER, CO_KINDS };
static const char *const copied_kinds[] = {"flat", "array", "cube", "volume", "buffer"};
static const struct { GLenum internal; const char *name, *type; } copied_formats[] = {
    {GL_RGBA8, "rgba8", ""}, {GL_R32UI, "r32ui", "u"}, {GL_RGB9_E5, "rgb9e5", ""},
};
enum { CO_FORMATS = sizeof copied_formats / sizeof *copied_formats };

struct copied {
    int kind, layer;
    GLuint name;
    GLenum target;
};
static struct copied copied_new(int kind, GLenum internal) {
    static const GLenum targets[] = {GL_TEXTURE_2D, GL_TEXTURE_2D_ARRAY, GL_TEXTURE_CUBE_MAP, GL_TEXTURE_3D, GL_RENDERBUFFER};
    static const int layers[] = {0, 2, 4, 5, 0};
    struct copied c = {kind, layers[kind], 0, targets[kind]};
    if (kind == CO_BUFFER) {
        glGenRenderbuffers(1, &c.name);
        glBindRenderbuffer(GL_RENDERBUFFER, c.name);
        glRenderbufferStorage(GL_RENDERBUFFER, internal, W, H);
    } else {
        glGenTextures(1, &c.name);
        glBindTexture(c.target, c.name);
        glTexParameteri(c.target, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(c.target, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        if (kind == CO_ARRAY || kind == CO_VOLUME) glTexStorage3D(c.target, 1, internal, W, H, 6);
        else glTexStorage2D(c.target, 1, internal, W, H);
    }
    no_error("an image to copy");
    return c;
}
static void copied_attach(const struct copied *c) {
    if (c->kind == CO_BUFFER) glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, c->name);
    else if (c->kind == CO_ARRAY || c->kind == CO_VOLUME) glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, c->name, 0, c->layer);
    else glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, c->kind == CO_CUBE ? GL_TEXTURE_CUBE_MAP_POSITIVE_X + (GLenum)c->layer : GL_TEXTURE_2D, c->name, 0);
}

static void image_copy(int arg) {
    int from = arg % CO_KINDS, to = arg / CO_KINDS % CO_KINDS, format = arg / CO_KINDS / CO_KINDS;
    PFNGLCOPYIMAGESUBDATAPROC copy = (PFNGLCOPYIMAGESUBDATAPROC)eglGetProcAddress("glCopyImageSubData");
    if (!copy) copy = (PFNGLCOPYIMAGESUBDATAPROC)eglGetProcAddress("glCopyImageSubDataEXT");
    if (!copy) skip("no glCopyImageSubData");
    static struct target out;
    if (!make(&out, RGBA8, 0)) return;
    struct copied a = copied_new(from, GL_RGBA8), b = copied_new(to, copied_formats[format].internal);
    GLuint fbo;
    glGenFramebuffers(1, &fbo);
    glViewport(0, 0, W, H);
    // What another format makes of these bits: small numbers, and three floats that are 0, 1/2 and 1.
    static const color texels[2] = {{0, 0, 128 / 255.f, 1}, {51 / 255.f, 102 / 255.f, 153 / 255.f, 1}};
    for (int round = 0; round < 2; round++) {
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        copied_attach(&a);
        glClearColor(texels[round][0], texels[round][1], texels[round][2], texels[round][3]);
        glClear(GL_COLOR_BUFFER_BIT);
        flat(texels[!round], 8, 16, 40, 48, 0);
        // All of it at first, then a part of it to another place.
        int part = round;
        if (part) copy(a.name, a.target, 0, 4, 12, a.layer, b.name, b.target, 0, 20, 8, b.layer, 24, 40, 1);
        else copy(a.name, a.target, 0, 0, 0, a.layer, b.name, b.target, 0, 0, 0, b.layer, W, H, 1);
        no_error("glCopyImageSubData");
        int unit[2][4];
        for (int i = 0; i < 2; i++) for (int k = 0; k < 4; k++) unit[i][k] = (int)(texels[i][k] * 255 + .5f);
        static int which[H][W];
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                int sx = part ? x - 16 : x, sy = part ? y + 4 : y;
                if (part && (x < 20 || x >= 44 || y < 8 || y >= 48)) continue;
                which[y][x] = sx >= 8 && sx < 40 && sy >= 16 && sy < 48 ? !round : round;
            }
        if (to == CO_BUFFER) { // read the bits back
            glBindFramebuffer(GL_FRAMEBUFFER, fbo);
            copied_attach(&b);
            if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) skip("cannot be read back");
            static unsigned char got[H][W][16];
            int step = format == 1 ? 16 : 4;
            glReadPixels(0, 0, W, H, format == 1 ? GL_RGBA_INTEGER : GL_RGBA, format == 1 ? GL_UNSIGNED_INT : GL_UNSIGNED_BYTE, got);
            no_error("reading the copy");
            int wrong = 0;
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++) {
                    unsigned char *at = (unsigned char *)got + (y * W + x) * step;
                    for (int k = 0; k < 4; k++) wrong += at[k] != unit[which[y][x]][k];
                }
            if (wrong) fail("%d bytes of the copy are wrong in round %d", wrong, round);
            continue;
        }
        static const char *const samplers[] = {"sampler2D", "sampler2DArray", "samplerCube", "sampler3D"};
        static const char *const places[] = {"at", "vec3(at, 2.0)", "vec3(2.0 * at.x - 1.0, 1.0 - 2.0 * at.y, 1.0)", "vec3(at, 5.5 / 6.0)"};
        static const char *const looks[] = {
            "o = texture(t, AT);",
            "uint v = texture(t, AT).r; o = vec4(v & 255u, v >> 8 & 255u, v >> 16 & 255u, v >> 24) / 255.0;",
            "o = vec4(texture(t, AT).rgb, 1.0);",
        };
        char fs[900];
        snprintf(fs, sizeof fs, "#version 300 es\nprecision highp float; precision highp int;\nuniform highp %s%s t;\nout vec4 o;\n#define AT %s\nvoid main() { vec2 at = gl_FragCoord.xy / 64.0; %s }\n",
                 copied_formats[format].type, samplers[to], places[to], looks[format]);
        GLuint p = program("#version 300 es\nlayout(location = 0) in vec2 p;\nuniform vec4 rect;\nuniform float z;\nvoid main() { gl_Position = vec4(mix(rect.xy, rect.zw, p), z, 1.0); }\n", fs);
        glBindFramebuffer(GL_FRAMEBUFFER, out.fbo);
        glBindTexture(b.target, b.name);
        draw_rect(p, 0, 0, W, H, 0);
        color seen[2];
        for (int i = 0; i < 2; i++) {
            memcpy(seen[i], texels[i], sizeof(color));
            if (format == 2) { // nine bits each and five for the exponent
                uint32_t bits = (uint32_t)(unit[i][0] | unit[i][1] << 8 | unit[i][2] << 16) | (uint32_t)unit[i][3] << 24;
                float scale = ldexpf(1, (int)(bits >> 27) - 24);
                for (int k = 0; k < 3; k++) seen[i][k] = fminf(1, (float)(bits >> 9 * k & 511) * scale);
                seen[i][3] = 1;
            }
        }
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) put(&out, x, y, x + 1, y + 1, seen[which[y][x]]);
        glActiveTexture(GL_TEXTURE0);
        check(&out, round ? "a part of it" : "all of it");
    }
}

static void add_copies(void) {
    for (int i = 0; i < CO_KINDS * CO_KINDS * CO_FORMATS; i++) {
        int to = i / CO_KINDS % CO_KINDS, format = i / CO_KINDS / CO_KINDS;
        if (to == CO_BUFFER && format == 2) continue; // no buffer has this format
        add(image_copy, i, "image-copy-%s-%s-%s", copied_kinds[i % CO_KINDS], copied_kinds[to], copied_formats[format].name);
    }
}
