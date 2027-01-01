// Large textures that stay the same for a while, which the driver may then keep in another form,
// until the program changes them. A part of glcheck.c.
enum { SETTLED_W = 203, SETTLED_H = 138, SETTLED_PASSES = 14 };
static const struct settled { const char *name; GLenum internal, format; int parts; } settled_kinds[] = {
    {"rgba8", GL_RGBA8, GL_RGBA, 4}, {"rgb8", GL_RGB8, GL_RGB, 3}, {"srgb8a8", GL_SRGB8_ALPHA8, GL_RGBA, 4}, {"rg8", GL_RG8, GL_RG, 2},
};
static const char *const settled_looks[] = {"smooth", "cells", "noise"};
enum { SETTLED_KINDS = sizeof settled_kinds / sizeof *settled_kinds, SETTLED_LOOKS = 3 };

static void settled_texel(int look, int x, int y, int seed, unsigned char c[4]) {
    uint32_t n = (uint32_t)(x + 1) * 2654435761u ^ (uint32_t)(y + 7 + seed) * 2246822519u;
    n ^= n >> 15, n *= 3266489917u, n ^= n >> 13;
    for (int i = 0; i < 4; i++)
        c[i] = (unsigned char)(look == 2 ? (int)(n >> 8 * i & 255) : look == 1 ? (x / 24 * 41 + y / 17 * 67 + i * 50 + seed) : x / (i + 1) + y / 2 + 30 * i + seed);
}
// What a rectangle of the texture becomes.
static void settled_fill(const struct settled *k, unsigned char (*want)[SETTLED_W][4], int look, int seed, int x0, int y0, int x1, int y1, int whole) {
    unsigned char *part = malloc((size_t)((x1 - x0) * (y1 - y0) * 4)), *p = part;
    for (int y = y0; y < y1; y++)
        for (int x = x0; x < x1; x++) {
            settled_texel(look, x, y, seed, want[y][x]);
            for (int i = 0; i < k->parts; i++) *p++ = want[y][x][i];
        }
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    if (whole) glTexImage2D(GL_TEXTURE_2D, 0, (GLint)k->internal, SETTLED_W, SETTLED_H, 0, k->format, GL_UNSIGNED_BYTE, part);
    else glTexSubImage2D(GL_TEXTURE_2D, 0, x0, y0, x1 - x0, y1 - y0, k->format, GL_UNSIGNED_BYTE, part);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    free(part);
}
// Every texel, one after the other and with a sampler.
static void settled_look(const struct settled *k, GLuint p, unsigned char (*want)[SETTLED_W][4], const char *when) {
    static unsigned char got[H][W][4];
    for (int y0 = 0; y0 < SETTLED_H; y0 += H)
        for (int x0 = 0; x0 < SETTLED_W; x0 += W) {
            glUseProgram(p);
            glUniform2f(glGetUniformLocation(p, "at"), (float)x0, (float)y0);
            draw_rect(p, 0, 0, W, H, 0);
            glReadPixels(0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, got);
            for (int i = 0; i < W * H; i++) {
                int x = x0 + i % W, y = y0 + i / W, bad = 0;
                if (x >= SETTLED_W || y >= SETTLED_H) continue;
                for (int j = 0; j < 4; j++) {
                    float w = j < k->parts ? want[y][x][j] / 255.f : j == 3;
                    if (k->internal == GL_SRGB8_ALPHA8 && j < 3) w = to_linear(w);
                    bad |= fabsf(got[i / W][i % W][j] - w * 255) > 1.01f;
                }
                if (bad) {
                    const unsigned char *g = got[i / W][i % W], *w = want[y][x];
                    fail("%s: texel %d,%d shows %d %d %d %d and is %d %d %d %d", when, x, y, g[0], g[1], g[2], g[3], w[0], w[1], w[2], w[3]);
                    return;
                }
            }
        }
    no_error(when);
}
static void settled_passes(GLuint p) { // for some time
    for (int i = 0; i < SETTLED_PASSES; i++) {
        glClear(GL_COLOR_BUFFER_BIT);
        draw_rect(p, 0, 0, W, H, 0);
        glFinish();
        usleep(25000);
    }
}
static void settled(int arg) {
    const struct settled *k = &settled_kinds[arg % SETTLED_KINDS];
    int look = arg / SETTLED_KINDS;
    static unsigned char want[SETTLED_H][SETTLED_W][4];
    static struct target t;
    if (!make(&t, RGBA8, 0)) return;
    GLuint tex, samplers[2];
    glGenTextures(1, &tex);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    settled_fill(k, want, look, 0, 0, 0, SETTLED_W, SETTLED_H, 1);
    glGenSamplers(2, samplers); // both find the middle of each texel
    for (int i = 0; i < 2; i++) {
        glSamplerParameteri(samplers[i], GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glSamplerParameteri(samplers[i], GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glSamplerParameteri(samplers[i], GL_TEXTURE_WRAP_S, i ? GL_REPEAT : GL_CLAMP_TO_EDGE);
    }
    GLuint p = program(RECT_VS, "#version 300 es\nprecision highp float;\nuniform highp sampler2D t;\nuniform vec2 at;\nout vec4 o;\nvoid main() {\n"
                                "    vec2 place = gl_FragCoord.xy + at;\n    vec2 size = vec2(textureSize(t, 0));\n    if (any(greaterThan(place, size))) discard;\n"
                                "    o = mod(gl_FragCoord.x, 2.0) < 1.0 ? texelFetch(t, ivec2(place), 0) : textureLod(t, place / size, 0.0);\n}\n");
    glUseProgram(p);
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    glViewport(0, 0, W, H);
    glDisable(GL_DEPTH_TEST);
    for (int round = 0; round < 4 && !failures; round++) {
        static const char *const when[] = {"new", "with another part", "with two other parts", "with other texels"};
        char text[80];
        if (round == 1) settled_fill(k, want, look, 90, 70, 33, 121, 90, 0);
        if (round == 2) settled_fill(k, want, look, 33, 0, 100, 60, SETTLED_H, 0), settled_fill(k, want, look, 20, 130, 0, SETTLED_W, 9, 0);
        if (round == 3) settled_fill(k, want, look, 140, 0, 0, SETTLED_W, SETTLED_H, 1);
        for (int late = 0; late < 2; late++) {
            snprintf(text, sizeof text, "%s, %s", when[round], late ? "after some time" : "at once");
            glBindSampler(0, samplers[late]);
            settled_look(k, p, want, text);
            if (!late) settled_passes(p);
        }
    }
    glBindSampler(0, samplers[0]);
    settled_look(k, p, want, "in the end");
}

static void add_settled(void) {
    for (int i = 0; i < SETTLED_KINDS * SETTLED_LOOKS; i++) add(settled, i, "settled-%s-%s", settled_kinds[i % SETTLED_KINDS].name, settled_looks[i / SETTLED_KINDS]);
}
