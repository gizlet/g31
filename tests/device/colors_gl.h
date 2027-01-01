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

// So many colors make the tiles of a pass smaller than the blocks of compressed images. Each
// pass draws into a part and leaves the rest alone, the depths as well.
static void kept_colors(int arg) {
    int count = arg % 10, depths = arg / 10;
    static struct target t[8], aside;
    GLenum all[8];
    GLuint fbo;
    char fs[900];
    int f = snprintf(fs, sizeof fs, "#version 300 es\nprecision highp float;\nuniform vec4 color[%d];\n", count);
    for (int i = 0; i < count; i++) {
        if (!make(&t[i], RGBA8, 0)) return;
        clear(&t[i], palette[i % 4], -1);
        all[i] = GL_COLOR_ATTACHMENT0 + (GLenum)i;
        f += snprintf(fs + f, sizeof fs - (size_t)f, "layout(location = %d) out vec4 o%d;\n", i, i);
    }
    f += snprintf(fs + f, sizeof fs - (size_t)f, "void main() {\n");
    for (int i = 0; i < count; i++) f += snprintf(fs + f, sizeof fs - (size_t)f, "    o%d = color[%d];\n", i, i);
    snprintf(fs + f, sizeof fs - (size_t)f, "}\n");
    GLuint p = program(RECT_VS, fs);
    if (!make(&aside, RGBA8, 0)) return;
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    for (int i = 0; i < count; i++) glFramebufferTexture2D(GL_FRAMEBUFFER, all[i], GL_TEXTURE_2D, t[i].tex, 0);
    if (depths) {
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, depth_buffer());
        glEnable(GL_DEPTH_TEST), glDepthFunc(GL_LESS);
        glClearDepthf(1), glClear(GL_DEPTH_BUFFER_BIT);
    }
    glDrawBuffers(count, all);
    static unsigned char drawn[H][W];
    for (int n = 0; n <= 24; n++) {
        // The last one covers all that is left, if there are depths to tell.
        int last = n == 24, x0 = last ? 0 : n * 13 % 44, y0 = last ? 0 : n * 7 % 46, x1 = last ? W : x0 + 20, y1 = last ? H : y0 + 18;
        float colors[8][4];
        if (last && !depths) break;
        for (int i = 0; i < count; i++) memcpy(colors[i], palette[(n + i) % 4], sizeof colors[i]);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glViewport(0, 0, W, H);
        glUseProgram(p);
        glUniform4fv(glGetUniformLocation(p, "color"), count, colors[0]);
        draw_rect(p, x0, y0, x1, y1, last ? .9f : .5f - (float)n / 64);
        for (int y = y0; y < y1; y++)
            for (int x = x0; x < x1; x++) {
                if (last && drawn[y][x]) continue;
                drawn[y][x] = 1;
                for (int i = 0; i < count; i++) memcpy(t[i].want[y][x], colors[i], sizeof(color));
            }
        clear(&aside, palette[n % 4], -1);
        glFlush();
    }
    no_error("passes with many colors");
    glDisable(GL_DEPTH_TEST);
    for (int i = 0; i < count; i++) {
        char what[20];
        snprintf(what, sizeof what, "color %d", i);
        check(&t[i], what);
    }
}

static void add_colors(void) {
    static const char *const types[] = {"float", "vec2", "vec3", "vec4"};
    for (int i = 0; i < 16; i++) add(own_colors, i, "owncolors-%d-%s%s", 3 + i % 2, types[i / 2 % 4], i / 8 ? "-blended" : "");
    for (int i = 0; i < 10; i++) add(kept_colors, i % 5 + 4 + i / 5 * 10, "keptcolors-%d%s", i % 5 + 4, i / 5 ? "-depth" : "");
}
