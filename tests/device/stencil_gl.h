// Lookups in the stencil of textures in OpenGL ES 3.1, a part of glcheck.c.
enum { S_DRAWN, S_CLEARED, S_UPLOADED, S_LAYER, S_SAMPLES, S_WAYS };
static const char *const stencil_ways[] = {"drawn", "cleared", "uploaded", "layer", "samples"};

static void draw_stencil(int x0, int y0, int x1, int y1, int value) {
    glEnable(GL_STENCIL_TEST);
    glStencilOp(GL_KEEP, GL_KEEP, GL_REPLACE);
    glStencilFunc(GL_ALWAYS, value, 255);
    flat(C, x0, y0, x1, y1, -.5f);
    glDisable(GL_STENCIL_TEST);
}

static void stencil_lookup(int way) {
    static const char *const from[] = {
        [S_DRAWN] = "uniform highp usampler2D s; uniform highp sampler2D d;\n#define AT(t) texelFetch(t, at, 0)\n",
        [S_LAYER] = "uniform highp usampler2DArray s; uniform highp sampler2DArray d;\n#define AT(t) texelFetch(t, ivec3(at, 1), 0)\n",
        [S_SAMPLES] = "uniform highp usampler2DMS s; uniform highp sampler2DMS d;\n#define AT(t) texelFetch(t, at, 2)\n",
    };
    static struct target t, out;
    static uint32_t texels[W * H];
    int kind = way < S_LAYER ? S_DRAWN : way;
    GLenum target = kind == S_LAYER ? GL_TEXTURE_2D_ARRAY : kind == S_SAMPLES ? GL_TEXTURE_2D_MULTISAMPLE : GL_TEXTURE_2D;
    char fs[2][700];
    for (int i = 0; i < 2; i++)
        snprintf(fs[i], sizeof fs[i], "#version 310 es\nprecision highp float;\nprecision highp int;\n%sout vec4 o;\nvoid main() { ivec2 at = ivec2(gl_FragCoord.xy); %s }\n", from[kind],
                 i ? "o = vec4(AT(d).r, 0.0, 0.0, 1.0);" : "uvec4 v = AT(s); o = vec4(v) / vec4(255.0, 255.0, 255.0, 1.0);");
    const char *vs = "#version 310 es\nlayout(location = 0) in vec2 p;\nuniform vec4 rect;\nuniform float z;\nvoid main() { gl_Position = vec4(mix(rect.xy, rect.zw, p), z, 1.0); }\n";
    GLuint stencil = program(vs, fs[0]), depth = program(vs, fs[1]), tex;
    if (!make(&t, RGBA8, 0) || !make(&out, RGBA8, 0)) return;
    glViewport(0, 0, W, H);
    if (kind == S_SAMPLES) {
        GLuint names[2];
        t.fbo = samples_target(1, GL_RGBA8, GL_DEPTH24_STENCIL8, names);
        tex = names[1];
    } else {
        glGenTextures(1, &tex);
        glBindTexture(target, tex);
        if (kind == S_LAYER) glTexStorage3D(target, 1, GL_DEPTH24_STENCIL8, W, H, 3);
        else glTexStorage2D(target, 1, GL_DEPTH24_STENCIL8, W, H);
        glTexParameteri(target, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(target, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
        if (kind == S_LAYER) glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, tex, 0, 1);
        else glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, target, tex, 0);
    }
    no_error("a texture with depth and stencil");
    int other = 7;
    if (way == S_UPLOADED) {
        for (int i = 0; i < W * H; i++) texels[i] = 0x40000000u | (uint32_t)(i % W * 4); // a depth of a quarter
        glTexSubImage2D(target, 0, 0, 0, W, H, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, texels);
        for (int x = 0; x < W; x++) {
            const color c = {(float)(x * 4) / 255, 0, 0, 1};
            put(&out, x, 0, x + 1, H, c);
        }
    } else {
        glClearDepthf(.75f), glClearStencil(other);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
        const color c = {(float)other / 255, 0, 0, 1}, d = {200 / 255.f, 0, 0, 1};
        put(&out, 0, 0, W, H, c);
        if (way != S_CLEARED) {
            glEnable(GL_DEPTH_TEST);
            glDepthFunc(GL_ALWAYS);
            draw_stencil(8, 8, 40, 30, 200);
            glDisable(GL_DEPTH_TEST);
            put(&out, 8, 8, 40, 30, d);
        }
    }
    GLint mode = 0;
    for (int round = 0; round < 3; round++) {
        glBindTexture(target, tex);
        glTexParameteri(target, GL_DEPTH_STENCIL_TEXTURE_MODE, round == 1 ? GL_DEPTH_COMPONENT : GL_STENCIL_INDEX);
        glGetTexParameteriv(target, GL_DEPTH_STENCIL_TEXTURE_MODE, &mode);
        if (mode != (round == 1 ? GL_DEPTH_COMPONENT : GL_STENCIL_INDEX)) fail("the mode is 0x%x", mode);
        if (round == 1) { // the other part of the same texels
            const color far = {way == S_UPLOADED ? .25f : .75f, 0, 0, 1}, near = {.25f, 0, 0, 1};
            put(&out, 0, 0, W, H, far);
            if (way != S_UPLOADED && way != S_CLEARED) put(&out, 8, 8, 40, 30, near);
        } else if (round == 2 && way != S_UPLOADED) { // a pass changes it between two lookups
            glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
            draw_stencil(0, 0, W, 20, 99);
            const color first = {99 / 255.f, 0, 0, 1}, c = {(float)other / 255, 0, 0, 1}, d = {200 / 255.f, 0, 0, 1};
            put(&out, 0, 0, W, H, c);
            if (way != S_CLEARED) put(&out, 8, 8, 40, 30, d);
            put(&out, 0, 0, W, 20, first);
        } else if (round == 2) for (int x = 0; x < W; x++) {
            const color c = {(float)(x * 4) / 255, 0, 0, 1};
            put(&out, x, 0, x + 1, H, c);
        }
        glBindFramebuffer(GL_FRAMEBUFFER, out.fbo);
        glUseProgram(round == 1 ? depth : stencil);
        glBindTexture(target, tex);
        draw_rect(round == 1 ? depth : stencil, 0, 0, W, H, 0);
        no_error("a lookup in depth or stencil");
        check(&out, round == 1 ? "depth" : round ? "stencil after another pass" : "stencil");
    }
}

static void add_stencils(void) {
    for (int i = 0; i < S_WAYS; i++) add(stencil_lookup, i, "stencil-lookup-%s", stencil_ways[i]);
}
