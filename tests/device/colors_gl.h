// Fragment shaders with many colors of their own, a part of glcheck.c. Each color takes
// registers that the others need, too, and more of them if a shader blends it.
static void own_colors(int arg) {
    int count = 3 + arg % 2, lanes = 1 + arg / 2 % 4, blend = arg / 8;
    static struct target t[4];
    GLuint fbo;
    GLenum all[4];
    char vs[900], fs[1200];
    static const char *const types[] = {"float", "vec2", "vec3", "vec4"};
    int v = snprintf(vs, sizeof vs, "#version 300 es\nlayout(location = 0) in vec2 p;\nuniform vec4 rect;\nuniform float z;\n");
    int f = snprintf(fs, sizeof fs, "#version 300 es\nprecision highp float;\n");
    for (int i = 0; i < count; i++) {
        if (!make(&t[i], RGBA8, 0)) return;
        clear(&t[i], A, -1);
        all[i] = GL_COLOR_ATTACHMENT0 + (GLenum)i;
        v += snprintf(vs + v, sizeof vs - (size_t)v, "out %s v%d;\n", types[lanes - 1], i);
        f += snprintf(fs + f, sizeof fs - (size_t)f, "in %s v%d;\nlayout(location = %d) out %s o%d;\n", types[lanes - 1], i, i, types[lanes - 1], i);
    }
    v += snprintf(vs + v, sizeof vs - (size_t)v, "void main() {\n");
    f += snprintf(fs + f, sizeof fs - (size_t)f, "void main() {\n");
    for (int i = 0; i < count; i++) {
        v += snprintf(vs + v, sizeof vs - (size_t)v, "    v%d = %s(vec4(%d.0, %d.0, %d.0, %d.0) / 255.0);\n", i, types[lanes - 1], 40 * i + 5, 40 * i + 20, 40 * i + 90, 40 * i + 130);
        f += snprintf(fs + f, sizeof fs - (size_t)f, "    o%d = v%d;\n", i, i);
    }
    snprintf(vs + v, sizeof vs - (size_t)v, "    gl_Position = vec4(mix(rect.xy, rect.zw, p), z, 1.0);\n}\n");
    snprintf(fs + f, sizeof fs - (size_t)f, "}\n");
    GLuint p = program(vs, fs);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    for (int i = 0; i < count; i++) glFramebufferTexture2D(GL_FRAMEBUFFER, all[i], GL_TEXTURE_2D, t[i].tex, 0);
    glDrawBuffers(count, all);
    glViewport(0, 0, W, H);
    // The equation keeps the larger number, so that the colors stay the same.
    if (blend) glEnable(GL_BLEND), glBlendEquation(GL_MAX);
    glColorMask(1, lanes > 1, lanes > 2, lanes > 3);
    glClear(GL_COLOR_BUFFER_BIT);
    draw_rect(p, 8, 8, 56, 40, 0);
    glColorMask(1, 1, 1, 1);
    glDisable(GL_BLEND), glBlendEquation(GL_FUNC_ADD);
    no_error("several colors");
    for (int i = 0; i < count; i++) {
        color c;
        memcpy(c, A, sizeof c);
        for (int k = 0; k < lanes; k++) {
            static const int first[] = {5, 20, 90, 130};
            float own = (float)(40 * i + first[k]) / 255;
            c[k] = blend && A[k] > own ? A[k] : own;
        }
        put(&t[i], 8, 8, 56, 40, c);
        char what[20];
        snprintf(what, sizeof what, "color %d", i);
        check_blended(&t[i], 1, what);
    }
}

static void add_colors(void) {
    static const char *const types[] = {"float", "vec2", "vec3", "vec4"};
    for (int i = 0; i < 16; i++) add(own_colors, i, "owncolors-%d-%s%s", 3 + i % 2, types[i / 2 % 4], i / 8 ? "-blended" : "");
}
